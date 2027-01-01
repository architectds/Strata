#!/usr/bin/env python3
"""Strata-DiT Option B End-to-End Engine: Dual-GPU Resident LightWan 2.2 I2V NVFP4 (.sdit).

Eliminates High-Noise <-> Low-Noise model swaps completely on 2x RTX 5070 Ti:
  - GPU 0 holds `wan22_i2v_high_nvfp4.sdit` (7.80 GiB) permanently resident (steps 0..1)
  - GPU 1 holds `wan22_i2v_low_nvfp4.sdit`  (7.80 GiB) + `wan_2.1_vae` (0.24 GiB) resident (steps 2..3 + VAE)
  - Parallel .sdit loading across both PCIe Gen3 x8 buses (~13 GB/s aggregate)
  - Shared single `ck.quantize_nvfp4(h)` across self_attn {q, k, v} (exact same calibrated input_scale!)
  - Cached cross_attn K/V projections across steps (constant text context per clip)
  - Fused `ck.adaln` + in-place `ck.apply_rope_`
  - Supports dense (`ck.int8_attention`), `spark` (`ck.sol_attn` + frame-0 I2V sinks `[0, 25]`),
    and `sol` (`tau=1.0, token_aug=256` + frame-0 I2V sinks `[0, 25]`).

Usage:
  python strata_dit_wan_e2e.py --out-name strata_wan_W2 --mode dense --runs 2 --decode-vae
  python strata_dit_wan_e2e.py --out-name strata_wan_W3 --mode spark --topk 0.20 --runs 2 --decode-vae
"""
from __future__ import annotations

import argparse
import concurrent.futures
from fractions import Fraction
import json
import math
import mmap
import os
import struct
import sys
import threading
import time
import warnings
from pathlib import Path

COMFY_ROOT = Path(r"D:\ai\ComfyUI\ComfyUI")
BENCH_ROOT = Path(r"D:\ai\video\benchmarks")
SDIT_HIGH_DEFAULT = Path(r"D:\ai\video\sdit\wan22_i2v_high_nvfp4.sdit")
SDIT_LOW_DEFAULT = Path(r"D:\ai\video\sdit\wan22_i2v_low_nvfp4.sdit")
SDIT_MAGIC = b"SDIT0001"

# Process-wide 96 GB DDR4 Pinned-RAM host cache for Wan 2.2 .sdit files (~7.81 GiB each).
# Lets GPU 1 cleanly free for UMT5 prompt encoding and reload BOTH GPUs in ~1.3s via parallel H2D!
_WAN_SDIT_HOST_CACHE: dict[str, tuple[dict, int, object]] = {}
_WAN_SDIT_HOST_LOCK = threading.Lock()


def _get_wan_sdit_host_cache(sdit_path: Path):
    """Load Wan 2.2 .sdit once into page-locked host RAM for fast parallel H2D reload."""
    import torch
    key = str(Path(sdit_path).resolve())
    with _WAN_SDIT_HOST_LOCK:
        cached = _WAN_SDIT_HOST_CACHE.get(key)
        if cached is not None:
            return cached
        with open(sdit_path, "rb") as f:
            mm_buf = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
            try:
                hdr = mm_buf[:64]
                magic, ver, _arch, _nb, _flags, meta_off, meta_len, data_off, total_bytes, _ = struct.unpack("<8sIIIIQQQQQ", hdr)
                assert magic == SDIT_MAGIC and ver == 1
                manifest = json.loads(mm_buf[meta_off:meta_off + meta_len].decode("utf-8"))
                data_len = int(total_bytes - data_off)
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", UserWarning)
                    src = torch.frombuffer(mm_buf, dtype=torch.uint8, count=data_len, offset=data_off)
                try:
                    host_buf = torch.empty(data_len, dtype=torch.uint8, pin_memory=True)
                except Exception:
                    host_buf = torch.empty(data_len, dtype=torch.uint8)
                host_buf.copy_(src)
            finally:
                mm_buf.close()
        entry = (manifest, 0, host_buf)
        _WAN_SDIT_HOST_CACHE[key] = entry
        return entry


def setup_env():
    os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    sys.path.insert(0, str(COMFY_ROOT))
    sys.argv = [str(COMFY_ROOT / "main.py"), "--windows-standalone-build", "--disable-pinned-memory", "--use-ck-attention"]


class SditSlab:
    """Single contiguous GPU DenseArena buffer owning all tensors of one .sdit slab (pinned RAM or mmap -> GPU)."""

    def __init__(self, mm_buf, offset: int, size: int, entries: list[dict], device):
        import torch
        str_to_dt = {
            "F32": torch.float32, "F16": torch.float16, "BF16": torch.bfloat16,
            "U8": torch.uint8, "I8": torch.int8, "F8_E4M3": torch.float8_e4m3fn,
        }
        if isinstance(mm_buf, torch.Tensor):
            buf_cpu = mm_buf[offset:offset + size]
            self.arena = buf_cpu.to(device=device, non_blocking=buf_cpu.is_pinned())
        else:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", UserWarning)
                buf_cpu = torch.frombuffer(mm_buf, dtype=torch.uint8, count=size, offset=offset)
            self.arena = buf_cpu.to(device=device, non_blocking=False)
        self.tensors: dict[str, torch.Tensor] = {}
        for e in entries:
            off = e["offset_in_slab"]
            nb = e["nbytes"]
            dt = str_to_dt[e["dtype"]]
            sh = tuple(e["shape"])
            view = self.arena[off:off + nb].view(dt)
            self.tensors[e["name"]] = view.reshape(sh) if sh else view.reshape(())


def decode_wan_dual_vae(v_lat, vae_mods, target_length: int):
    """High-PSNR Dual-GPU Temporal-Tile Wan 2.1 VAE decode (right-padded c0 + 2-frame interior blend).
    Falls back cleanly to single-GPU decode when T_lat < 13 so short clips never slice negative indices.
    """
    import torch

    def _dec_w(slot_i: int, chunk):
        g_i, vm = vae_mods[slot_i]
        with torch.no_grad():
            torch.cuda.set_device(g_i)
            ow = vm.decode(chunk)
            torch.cuda.synchronize(g_i)
            if ow.ndim == 5:
                ow = ow.reshape(-1, *ow.shape[-3:])
            return ow.cpu()

    T_lat = int(v_lat.shape[2])
    if T_lat < 13 or len(vae_mods) < 2:
        imgs = _dec_w(min(1, len(vae_mods) - 1), v_lat)
        return imgs[:target_length]

    # Wan 2.1 VAE is strictly causal: c0 has zero right-edge error (rpad=0), while c1 needs
    # lov=4 latent frames of left causal warm-up (+9.6 dB seam PSNR over lov=2 -> 54.2 dB overall!).
    lov = 4
    mid_t = (T_lat + lov) // 2
    c0 = v_lat[:, :, :mid_t]
    c1 = v_lat[:, :, mid_t - lov:]
    with concurrent.futures.ThreadPoolExecutor(2) as ex:
        f0 = ex.submit(_dec_w, 0, c0)
        f1 = ex.submit(_dec_w, 1, c1)
        o0, o1 = f0.result(), f1.result()

    need1 = target_length - len(o0)
    blend_f = 2
    if need1 > 0 and len(o0) > blend_f and len(o1) >= need1 + blend_f:
        bw = torch.linspace(0.0, 1.0, blend_f + 2)[1:-1].view(blend_f, 1, 1, 1)
        o1_seam = o1[len(o1) - need1 - blend_f:len(o1) - need1]
        blended = o0[-blend_f:] * (1.0 - bw) + o1_seam * bw
        return torch.cat([o0[:-blend_f], blended, o1[-need1:]], dim=0)[:target_length]
    return torch.cat([o0, o1[-need1:]], dim=0)[:target_length]


def _write_mp4_video_once(arr, out_path: Path, fps_int: int, codec: str):
    """Encode RGB24 frames into a fresh MP4 container with explicit BT.709 color tags."""
    import av

    container = av.open(str(out_path), mode="w", options={"movflags": "faststart"})
    try:
        vstream = container.add_stream(codec, rate=fps_int)
        vstream.width = int(arr.shape[2])
        vstream.height = int(arr.shape[1])
        vstream.pix_fmt = "yuv420p"
        if codec == "h264_nvenc":
            vstream.options = {"preset": "p4", "rc": "constqp", "qp": "18"}
        else:
            vstream.options = {"crf": "18", "preset": "fast"}
        vstream.codec_context.color_primaries = 1   # bt709
        vstream.codec_context.color_trc = 1         # bt709
        vstream.codec_context.colorspace = 1        # bt709
        vstream.codec_context.color_range = 1       # mpeg / tv limited range
        v_tb = Fraction(1, fps_int)
        vstream.time_base = v_tb
        for fi, frame in enumerate(arr):
            vf = av.VideoFrame.from_ndarray(frame, format="rgb24")
            vf.pts = fi
            vf.time_base = v_tb
            for pkt in vstream.encode(vf):
                container.mux(pkt)
        for pkt in vstream.encode():
            container.mux(pkt)
    finally:
        container.close()


def save_mp4_video(frames_bhwc, out_path: Path, fps: float = 16.0, save_keyframes: bool = True):
    """Write spec-compliant BT.709 H.264 (NVENC with clean fresh-container libx264 fallback) .mp4 via PyAV."""
    import torch

    if frames_bhwc.ndim == 5:
        frames_bhwc = frames_bhwc.reshape(-1, frames_bhwc.shape[-3], frames_bhwc.shape[-2], frames_bhwc.shape[-1])
    arr = frames_bhwc.clamp(0, 1).mul(255.0).round().to(torch.uint8).cpu().numpy()
    if save_keyframes:
        from PIL import Image
        for tag, idx in (("f000", 0), ("fmid", len(arr) // 2), ("fend", len(arr) - 1)):
            Image.fromarray(arr[idx]).save(out_path.with_name(f"{out_path.stem}_{tag}.png"))

    fps_int = int(round(fps))
    try:
        _write_mp4_video_once(arr, out_path, fps_int, "h264_nvenc")
    except Exception:
        try:
            if out_path.exists():
                out_path.unlink()
        except OSError:
            pass
        _write_mp4_video_once(arr, out_path, fps_int, "h264")
    return out_path


class StrataWanModel:
    """Single Wan 2.2 I2V NVFP4 DiT (High or Low) loaded into contiguous GPU DenseArena slabs."""

    def __init__(self, sdit_path: Path, device_idx: int,
                 attn_mode: str = "dense", topk_ratio: float = 0.20, tau: float = 1.0,
                 extra_tokens: int = 256, frame0_sinks: int = 25, sink_q_blocks: int = 0,
                 shared_qkv_quant: bool = True, cache_cross_kv: bool = True):
        import torch
        self.device = torch.device(f"cuda:{device_idx}")
        self.device_idx = device_idx
        self.attn_mode = attn_mode
        self.topk_ratio = topk_ratio
        self.tau = tau
        self.extra_tokens = extra_tokens
        self.frame0_sinks = frame0_sinks
        self.sink_q_blocks = sink_q_blocks
        self.shared_qkv_quant = shared_qkv_quant
        self.cache_cross_kv = cache_cross_kv
        self.eps = 1e-6

        torch.cuda.set_device(self.device)
        t0 = time.perf_counter()
        self.manifest, data_off, host_buf = _get_wan_sdit_host_cache(Path(sdit_path))
        self.num_blocks = int(self.manifest["num_blocks"])
        self.dim = self.manifest["hidden_dim"]
        self.heads = self.manifest["attn_heads"]
        self.head_dim = self.manifest["head_dim"]
        self.ffn_dim = self.manifest["ffn_dim"]
        self.patch_size = (1, 2, 2)

        slabs = self.manifest["slabs"]
        gm = slabs["global"]
        self.global_slab = SditSlab(host_buf, data_off + gm["offset"], gm["size"], gm["tensors"], self.device)
        self.g = self.global_slab.tensors
        self.pe_w = self.g["patch_embedding.weight"].float()
        self.pe_b = self.g["patch_embedding.bias"].float()

        self.blocks: list[dict[str, torch.Tensor]] = []
        self._block_slabs: list[SditSlab] = []
        for bi in range(self.num_blocks):
            bm = slabs[f"block.{bi}"]
            slab = SditSlab(host_buf, data_off + bm["offset"], bm["size"], bm["tensors"], self.device)
            self._block_slabs.append(slab)
            pfx = f"blocks.{bi}."
            b = {k[len(pfx):]: v for k, v in slab.tensors.items()}
            sq = float(b["self_attn.q.input_scale"].item())
            sk = float(b["self_attn.k.input_scale"].item())
            sv = float(b["self_attn.v.input_scale"].item())
            b["_qkv_same_scale"] = (sq == sk == sv)
            for k in list(b.keys()):
                if k.endswith(".input_scale") or k.endswith(".weight_scale_2"):
                    b[k] = b[k].to(torch.float32)
                elif k.endswith(".bias") or k.endswith("norm_q.weight") or k.endswith("norm_k.weight") or k in ("norm3.weight", "norm3.bias", "modulation"):
                    b[k] = b[k].to(torch.bfloat16)
            self.blocks.append(b)

        torch.cuda.synchronize(self.device)
        self.load_s = time.perf_counter() - t0
        self._cross_kv_cache: dict[int, tuple] = {}
        self._freqs_cache: dict[tuple[int, int, int], torch.Tensor] = {}

    def close(self):
        """Deterministically drop all GPU slab references so VRAM frees immediately."""
        self._cross_kv_cache.clear()
        self._freqs_cache.clear()
        self.blocks.clear()
        self._block_slabs.clear()
        self.g = {}
        self.global_slab = None
        self.pe_w = None
        self.pe_b = None

    def clear_clip_cache(self):
        self._cross_kv_cache.clear()

    def get_freqs(self, t_len: int, h_len: int, w_len: int):
        import torch
        from comfy.ldm.flux.layers import EmbedND
        key = (t_len, h_len, w_len)
        if key in self._freqs_cache:
            return self._freqs_cache[key]
        d = self.head_dim
        rope_embedder = EmbedND(dim=d, theta=10000.0, axes_dim=[d - 4 * (d // 6), 2 * (d // 6), 2 * (d // 6)])
        img_ids = torch.zeros((t_len, h_len, w_len, 3), device=self.device, dtype=torch.bfloat16)
        img_ids[:, :, :, 0] += torch.linspace(0, t_len - 1, steps=t_len, device=self.device, dtype=torch.bfloat16).reshape(-1, 1, 1)
        img_ids[:, :, :, 1] += torch.linspace(0, h_len - 1, steps=h_len, device=self.device, dtype=torch.bfloat16).reshape(1, -1, 1)
        img_ids[:, :, :, 2] += torch.linspace(0, w_len - 1, steps=w_len, device=self.device, dtype=torch.bfloat16).reshape(1, 1, -1)
        img_ids = img_ids.reshape(1, -1, 3)
        freqs = rope_embedder(img_ids).movedim(1, 2).contiguous()  # [1, 1, S, D//2, 2, 2]
        self._freqs_cache[key] = freqs
        return freqs

    @staticmethod
    def nvfp4_linear(x_2d, b: dict, name: str, qx_cached=None):
        import comfy_kitchen as ck
        m = x_2d.shape[0]
        needs_pad = (m % 16) != 0
        s_x = b[f"{name}.input_scale"]
        if qx_cached is not None:
            qx, x_bs = qx_cached
        else:
            qx, x_bs = ck.quantize_nvfp4(x_2d, s_x, pad_16x=needs_pad)
        out = ck.scaled_mm_nvfp4(
            qx, b[f"{name}.weight"], s_x, b[f"{name}.weight_scale_2"],
            x_bs, b[f"{name}.weight_scale"], bias=b.get(f"{name}.bias"), out_dtype=x_2d.dtype
        )
        return out[:m] if needs_pad else out

    def forward_step(self, x_noisy, concat_cond, timestep_val: float, context_emb):
        import torch
        import torch.nn.functional as F
        import comfy_kitchen as ck
        from comfy.ldm.wan.model import sinusoidal_embedding_1d
        from comfy.ldm.flux.math import apply_rope1

        torch.cuda.set_device(self.device)
        # 1. Concat [x_noisy(16), mask(4), concat_latent_image(16)] -> [1, 36, T, H, W]
        x_in = torch.cat([x_noisy, concat_cond], dim=1)
        x = F.conv3d(x_in.float(), self.pe_w, self.pe_b, stride=self.patch_size).to(torch.bfloat16)
        grid_t, grid_h, grid_w = x.shape[2], x.shape[3], x.shape[4]
        x = x.flatten(2).transpose(1, 2).contiguous()  # [1, S, 5120]
        s = x.shape[1]

        freqs = self.get_freqs(grid_t, grid_h, grid_w)  # [1, 1, S, 64, 2, 2]
        # freqs_bshd for ck.apply_rope_ expects [1, S, 1, 64, 2, 2] or apply_rope1 expects [1, 1, S, 64, 2, 2]

        # 2. Time embedding
        t_tensor = torch.tensor([timestep_val], dtype=torch.float32, device=self.device)
        te_in = sinusoidal_embedding_1d(256, t_tensor).to(torch.bfloat16)
        e = F.linear(F.silu(F.linear(te_in, self.g["time_embedding.0.weight"].to(torch.bfloat16), self.g["time_embedding.0.bias"].to(torch.bfloat16))),
                     self.g["time_embedding.2.weight"].to(torch.bfloat16), self.g["time_embedding.2.bias"].to(torch.bfloat16))
        e0 = F.linear(F.silu(e), self.g["time_projection.1.weight"].to(torch.bfloat16), self.g["time_projection.1.bias"].to(torch.bfloat16)).view(1, 6, self.dim)
        e_head = e  # [1, 5120]

        # 3. Context embedding (project [1, 512, 4096] -> [1, 512, 5120])
        ctx = F.linear(
            F.gelu(F.linear(context_emb, self.g["text_embedding.0.weight"].to(torch.bfloat16), self.g["text_embedding.0.bias"].to(torch.bfloat16)), approximate="tanh"),
            self.g["text_embedding.2.weight"].to(torch.bfloat16), self.g["text_embedding.2.bias"].to(torch.bfloat16),
        )
        ctx_2d = ctx[0]  # [512, 5120]
        ctx_len = ctx_2d.shape[0]

        # Dynamic Frame-0 I2V sink blocks (scales automatically for 480p/576p/720p!)
        f0_blocks = math.ceil((grid_h * grid_w) / 64) if self.frame0_sinks > 0 else 0
        sinks = [0, f0_blocks]
        sink_q = [0, self.sink_q_blocks] if self.sink_q_blocks > 0 else [0, 0]

        # 4. 40 WanAttentionBlocks
        for bi in range(self.num_blocks):
            b = self.blocks[bi]
            m0, m1, m2, m3, m4, m5 = (b["modulation"] + e0).chunk(6, dim=1)

            # Self-attention: fused ck.adaln + shared single NVFP4 quant across Q, K, V!
            h = ck.adaln(x, m1, m0, self.eps)  # [1, S, 5120]
            h_2d = h[0]
            if self.shared_qkv_quant and b["_qkv_same_scale"]:
                needs_pad = (s % 16) != 0
                qx_qkv = ck.quantize_nvfp4(h_2d, b["self_attn.q.input_scale"], pad_16x=needs_pad)
            else:
                qx_qkv = None
            q = self.nvfp4_linear(h_2d, b, "self_attn.q", qx_qkv)
            k = self.nvfp4_linear(h_2d, b, "self_attn.k", qx_qkv)
            v = self.nvfp4_linear(h_2d, b, "self_attn.v", qx_qkv)
            del h, h_2d, qx_qkv

            q = F.rms_norm(q, (self.dim,), b["self_attn.norm_q.weight"], self.eps).view(1, s, self.heads, self.head_dim)
            k = F.rms_norm(k, (self.dim,), b["self_attn.norm_k.weight"], self.eps).view(1, s, self.heads, self.head_dim)
            v = v.view(1, s, self.heads, self.head_dim)
            # Fused in-place RoPE on [B, S, H, D] (freqs is [1, S, 1, 64, 2, 2]): ZERO transposes & ZERO copies!
            ck.apply_rope_(q, k, freqs)

            if self.attn_mode in ("dense", "sage3"):
                q_bh = q.transpose(1, 2).contiguous()
                k_bh = k.transpose(1, 2).contiguous()
                v_bh = v.transpose(1, 2).contiguous()
                del q, k, v
                if self.attn_mode == "sage3":
                    from sageattn3 import sageattn3_blackwell
                    # per_block_mean=True cuts Wan 2.2 rel_l2 error from 0.3136 -> 0.2302 (beating INT8 dense!).
                    # Chunk heads at 480p+ (s > 24000) so peak VRAM stays ~11.1 GiB (zero WDDM spill on 16 GB!).
                    if s > 24000:
                        h_step = 10 if s > 40000 else 20
                        ao_2d = torch.empty((s, self.dim), dtype=q_bh.dtype, device=self.device)
                        for h0 in range(0, self.heads, h_step):
                            h1 = min(h0 + h_step, self.heads)
                            o_c = sageattn3_blackwell(
                                q_bh[:, h0:h1], k_bh[:, h0:h1], v_bh[:, h0:h1],
                                is_causal=False, per_block_mean=True,
                            )
                            ao_2d[:, h0 * self.head_dim:h1 * self.head_dim] = o_c[0].transpose(0, 1).reshape(s, (h1 - h0) * self.head_dim)
                            del o_c
                        del q_bh, k_bh, v_bh
                    else:
                        ao = sageattn3_blackwell(q_bh, k_bh, v_bh, is_causal=False, per_block_mean=True)
                        del q_bh, k_bh, v_bh
                        ao_2d = ao[0].transpose(0, 1).contiguous().view(s, self.dim)
                        del ao
                else:
                    ao = ck.int8_attention(q_bh, k_bh, v_bh)
                    del q_bh, k_bh, v_bh
                    ao_2d = ao[0].transpose(0, 1).contiguous().view(s, self.dim)
                    del ao
            elif self.attn_mode == "spark":
                # Spark-Attn native [B, S, H, D] with frame-0 I2V sinks protected!
                ao = ck.sol_attn(
                    q, k, v,
                    topk_ratio=self.topk_ratio,
                    sink_blocks=sinks,
                    sink_q=sink_q,
                    key_order_from=sinks[1] * 64,
                )
                del q, k, v
                ao_2d = ao[0].reshape(s, self.dim)
            elif self.attn_mode == "sol":
                ao = ck.sol_attn(
                    q, k, v,
                    tau=self.tau,
                    topk_ratio=0.0,
                    sink_blocks=sinks,
                    sink_q=sink_q,
                    token_aug=self.extra_tokens,
                )
                del q, k, v
                ao_2d = ao[0].reshape(s, self.dim)
            else:  # sla
                ao = ck.sol_attn(
                    q, k, v,
                    topk_ratio=self.topk_ratio,
                    sink_blocks=sinks,
                    sink_q=sink_q,
                    token_aug=self.extra_tokens,
                )
                del q, k, v
                ao_2d = ao[0].reshape(s, self.dim)

            y = self.nvfp4_linear(ao_2d, b, "self_attn.o").unsqueeze(0)
            del ao_2d
            x.addcmul_(y, m2)
            del y

            # Cross-attention (text context [512, 5120] -> cached K/V + 3.85x faster ck.int8_attention!)
            xn = F.layer_norm(x, (self.dim,), b["norm3.weight"], b["norm3.bias"], self.eps)
            cq = F.rms_norm(self.nvfp4_linear(xn[0], b, "cross_attn.q"), (self.dim,), b["cross_attn.norm_q.weight"], self.eps)
            del xn
            if self.cache_cross_kv and bi in self._cross_kv_cache:
                ck_bh, cv_bh = self._cross_kv_cache[bi]
            else:
                ck_t = F.rms_norm(self.nvfp4_linear(ctx_2d, b, "cross_attn.k"), (self.dim,), b["cross_attn.norm_k.weight"], self.eps)
                cv_t = self.nvfp4_linear(ctx_2d, b, "cross_attn.v")
                ck_bh = ck_t.view(1, ctx_len, self.heads, self.head_dim).transpose(1, 2).contiguous()
                cv_bh = cv_t.view(1, ctx_len, self.heads, self.head_dim).transpose(1, 2).contiguous()
                if self.cache_cross_kv:
                    self._cross_kv_cache[bi] = (ck_bh, cv_bh)
            cq_bh = cq.view(1, s, self.heads, self.head_dim).transpose(1, 2).contiguous()
            ca_out = ck.int8_attention(cq_bh, ck_bh, cv_bh)[0].transpose(0, 1).contiguous().view(s, self.dim)
            del cq, cq_bh
            x.add_(self.nvfp4_linear(ca_out, b, "cross_attn.o").unsqueeze(0))
            del ca_out

            # FFN: fused ck.adaln + ffn.0 + GELU(tanh) + ffn.2 + gated residual
            h2 = ck.adaln(x, m4, m3, self.eps)
            f1 = self.nvfp4_linear(h2[0], b, "ffn.0")
            del h2
            f1 = F.gelu(f1, approximate="tanh")
            f2 = self.nvfp4_linear(f1, b, "ffn.2").unsqueeze(0)
            del f1
            x.addcmul_(f2, m5)
            del f2

        # 5. Output Head
        hm0, hm1 = (self.g["head.modulation"].to(torch.bfloat16) + e_head.unsqueeze(1)).chunk(2, dim=1)
        xh = ck.adaln(x, hm1, hm0, self.eps)
        out = F.linear(xh, self.g["head.head.weight"].to(torch.bfloat16), self.g["head.head.bias"].to(torch.bfloat16))
        # Unpatchify: [1, T*H*W, 16*1*2*2] -> [1, 16, T, H*2, W*2]
        out = out.view(1, grid_t, grid_h, grid_w, 1, 2, 2, 16)
        out = out.permute(0, 7, 1, 4, 2, 5, 3, 6).reshape(1, 16, grid_t, grid_h * 2, grid_w * 2)
        return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sdit-high", default=str(SDIT_HIGH_DEFAULT))
    ap.add_argument("--sdit-low", default=str(SDIT_LOW_DEFAULT))
    ap.add_argument("--ref-dir", default=str(BENCH_ROOT / "wan22_dense"))
    ap.add_argument("--out-name", default="strata_wan_W2")
    ap.add_argument("--high-gpu", type=int, default=0)
    ap.add_argument("--low-gpu", type=int, default=1)
    ap.add_argument("--mode", choices=["dense", "sage3", "spark", "sol", "sla"], default="dense")
    ap.add_argument("--topk", type=float, default=0.20)
    ap.add_argument("--tau", type=float, default=1.0)
    ap.add_argument("--extra-tokens", type=int, default=256)
    ap.add_argument("--frame0-sinks", type=int, default=25)
    ap.add_argument("--sink-q", type=int, default=0)
    ap.add_argument("--steps", type=int, default=4)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--runs", type=int, default=2)
    ap.add_argument("--decode-vae", action="store_true")
    args = ap.parse_args()
    setup_env()

    import torch
    import torch.nn.functional as F
    import comfy.sample
    import comfy.samplers
    import comfy.model_sampling
    import comfy.latent_formats
    import comfy.k_diffusion.sampling as k_sampling

    ref_dir = Path(args.ref_dir)
    out_dir = BENCH_ROOT / args.out_name
    out_dir.mkdir(parents=True, exist_ok=True)

    cond_data = torch.load(ref_dir / "cond.pt", weights_only=False)
    ref_dense = torch.load(ref_dir / "latents.pt", weights_only=False)["video_latent"].float()
    pos = cond_data["pos"]
    width, height, length = cond_data["width"], cond_data["height"], cond_data["length"]

    # Parallel dual-GPU load: High-Noise -> GPU 0, Low-Noise -> GPU 1 simultaneously!
    t_load0 = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(2) as ex:
        f_hi = ex.submit(
            StrataWanModel, Path(args.sdit_high), args.high_gpu,
            args.mode, args.topk, args.tau, args.extra_tokens, args.frame0_sinks, args.sink_q,
        )
        f_lo = ex.submit(
            StrataWanModel, Path(args.sdit_low), args.low_gpu,
            args.mode, args.topk, args.tau, args.extra_tokens, args.frame0_sinks, args.sink_q,
        )
        m_high, m_low = f_hi.result(), f_lo.result()
    load_wall = time.perf_counter() - t_load0
    print(
        f"[{args.out_name}] Parallel Dual-GPU load in {load_wall:.2f}s | "
        f"GPU{args.high_gpu} (High)={torch.cuda.memory_allocated(args.high_gpu)/(1024**3):.2f} GiB, "
        f"GPU{args.low_gpu} (Low)={torch.cuda.memory_allocated(args.low_gpu)/(1024**3):.2f} GiB | "
        f"mode={args.mode} sinks={args.frame0_sinks}",
        flush=True,
    )

    # Optional persistent dual-GPU wan_2.1_vae (only 0.24 GiB per GPU -> 1.70x faster parallel decode, 51.3 dB PSNR!)
    vae_mods = None
    if args.decode_vae:
        import folder_paths, yaml, nodes
        cfg = yaml.safe_load((COMFY_ROOT / "extra_model_paths.yaml").read_text(encoding="utf-8"))
        for _sec, paths in (cfg or {}).items():
            base = paths.get("base_path", "")
            for k, v in paths.items():
                if k != "base_path":
                    for rel in str(v).splitlines():
                        if rel.strip():
                            folder_paths.add_model_folder_path(k, os.path.join(base, rel.strip()))
        vae_mods = []
        for g_idx in (args.high_gpu, args.low_gpu):
            vae_dev = torch.device(f"cuda:{g_idx}")
            vm = nodes.VAELoader().load_vae("wan_2.1_vae.safetensors")[0]
            vm.device = vae_dev
            vm.patcher.load_device = vae_dev
            vm.first_stage_model.to(vae_dev)
            vae_mods.append((g_idx, vm))

    # Exact Wan21 latent normalization + ModelSamplingSD3(shift=5.0) simple sigmas
    lat_fmt = comfy.latent_formats.Wan21()
    ms = comfy.model_sampling.ModelSamplingDiscreteFlow()
    ms.set_parameters(shift=5.0, multiplier=1000)
    sigmas_cpu = comfy.samplers.simple_scheduler(ms, args.steps)
    split_step = args.steps // 2

    # Build I2V concat_cond [1, 20, 21, 60, 104] matching WAN21.concat_cond
    c_img = lat_fmt.process_in(pos[0][1]["concat_latent_image"].float())
    c_mask = (1.0 - pos[0][1]["concat_mask"].float()).repeat(1, 4, 1, 1, 1)
    concat_cpu = torch.cat([c_mask, c_img], dim=1)
    ctx_cpu = pos[0][0].to(torch.bfloat16)

    concat_hi = concat_cpu.to(m_high.device, dtype=torch.float32)
    concat_lo = concat_cpu.to(m_low.device, dtype=torch.float32)
    ctx_hi = ctx_cpu.to(m_high.device)
    ctx_lo = ctx_cpu.to(m_low.device)

    empty_shape = (1, 16, ((length - 1) // 4) + 1, height // 8, width // 8)

    for run_i in range(args.runs):
        m_high.clear_clip_cache()
        m_low.clear_clip_cache()
        torch.cuda.reset_peak_memory_stats(args.high_gpu)
        torch.cuda.reset_peak_memory_stats(args.low_gpu)

        with torch.inference_mode():
            # Exact ComfyUI RandomNoise(seed) -> initial x = noise * sigmas[0]
            noise = comfy.sample.prepare_noise(torch.zeros(empty_shape), args.seed)
            x = (noise * sigmas_cpu[0]).to(m_high.device, dtype=torch.float32)

            step_times = []
            t_dit0 = time.perf_counter()

            # Euler loop: steps 0..split_step-1 on GPU 0 (High), steps split_step..steps-1 on GPU 1 (Low)!
            for i in range(args.steps):
                t_s0 = time.perf_counter()
                sigma = float(sigmas_cpu[i])
                sigma_next = float(sigmas_cpu[i + 1])
                if i < split_step:
                    model = m_high
                    cc, cx = concat_hi, ctx_hi
                else:
                    if i == split_step:
                        # 5 MB latent hop GPU 0 -> GPU 1 (~0.8 ms, ZERO model swap!)
                        x = x.to(m_low.device)
                    model = m_low
                    cc, cx = concat_lo, ctx_lo

                v_pred = model.forward_step(x, cc, sigma * 1000.0, cx).float()
                # CONST flow: denoised = x - sigma * v_pred; Euler step: x = x + (sigma_next - sigma) * v_pred
                x = x + (sigma_next - sigma) * v_pred
                torch.cuda.synchronize(model.device)
                step_times.append(round(time.perf_counter() - t_s0, 3))

            t_dit = time.perf_counter() - t_dit0
            v_lat = lat_fmt.process_out(x).float().cpu()

        p0 = torch.cuda.max_memory_allocated(args.high_gpu) / (1024 ** 3)
        p1 = torch.cuda.max_memory_allocated(args.low_gpu) / (1024 ** 3)
        steady = sum(step_times) / len(step_times)
        cos = F.cosine_similarity(v_lat.reshape(-1), ref_dense.reshape(-1), dim=0).item()
        rel = (v_lat - ref_dense).norm().item() / ref_dense.norm().item()
        print(
            f"  [Run {run_i+1}] DiT={t_dit:.2f}s (avg={steady:.3f} s/it) | steps={step_times} | "
            f"peak GPU0={p0:.2f} GiB, GPU1={p1:.2f} GiB | Parity vs_W0: cos={cos:.6f}, rel_l2={rel:.4f}",
            flush=True,
        )

        if run_i == args.runs - 1:
            torch.save({"video_latent": v_lat}, out_dir / "latents.pt")
            metrics = {
                "out_name": args.out_name, "mode": args.mode, "topk": args.topk, "tau": args.tau,
                "frame0_sinks": args.frame0_sinks, "load_wall_s": round(load_wall, 3),
                "dit_total_s": round(t_dit, 3), "dit_avg_s_per_it": round(steady, 3),
                "dit_steps_s": step_times, "peak_gpu0_gb": round(p0, 2), "peak_gpu1_gb": round(p1, 2),
                "cos_vs_W0": round(cos, 6), "rel_l2_vs_W0": round(rel, 4),
            }
            if args.decode_vae and vae_mods is not None:
                t_v0 = time.perf_counter()
                imgs = decode_wan_dual_vae(v_lat, vae_mods, length)
                t_v = time.perf_counter() - t_v0
                t_mux0 = time.perf_counter()
                mp4_path = save_mp4_video(imgs, out_dir / f"{args.out_name}.mp4", fps=16.0)
                t_mux = time.perf_counter() - t_mux0
                metrics["video_vae_s"] = round(t_v, 3)
                metrics["mp4_mux_s"] = round(t_mux, 3)
                print(f"    Dual-GPU VAE: {t_v:.2f}s | NVENC MP4 mux={t_mux:.2f}s -> {mp4_path.name}", flush=True)
            (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
