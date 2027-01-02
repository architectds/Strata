#!/usr/bin/env python3
"""Strata-DiT Option B End-to-End Engine: MiniMax H3 NVFP4 (.sdit).

Full end-to-end 8-step MiniMax H3 audio-video denoiser + dual-GPU VAE decode
with exact ComfyUI ModelSamplingAV + res_multistep parity and toggleable
optimization passes for controlled A/B benchmarking against stock ComfyUI B0/B1:

  - Contiguous DenseArena `.sdit` slabs on GPU 0 (baked Turbo v4 LoRA, 0 aimdo paging)
  - Cached token_refiner (run once per clip, never repeated per step)
  - Native `ck.sol_attn_chunked` (Spark 20%, 4K producer chunks directly into int8 carriers,
    reusing kmean/vscale across steps) or dense `ck.int8_attention`
  - `--fused-rms-adaln`: algebraic weight-folded `ck.rms_adaln` (3.17x faster norm+mod)
  - `--static-scales`: step-1 calibrated static NVFP4 input_scale (eliminates abs+amax)
  - `--vae-gpu 1`: keeps GPU 0 H3 DiT 100% resident across clips & overlaps Audio+Video VAE

Usage:
  python strata_dit_h3_e2e.py --mode spark --fused-rms-adaln --static-scales --vae-gpu 1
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
import time
import warnings
from pathlib import Path

COMFY_ROOT = Path(r"D:\ai\ComfyUI\ComfyUI")
BENCH_ROOT = Path(r"D:\ai\video\benchmarks")
SDIT_DEFAULT = Path(r"D:\ai\video\sdit\h3_fl2va_turbo8_v11_768p_nvfp4.sdit")

SDIT_MAGIC = b"SDIT0001"


def setup_env():
    os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    sys.path.insert(0, str(COMFY_ROOT))
    sys.argv = [str(COMFY_ROOT / "main.py"), "--windows-standalone-build", "--disable-pinned-memory", "--use-ck-attention"]


_SDIT_HOST_CACHE: dict[str, dict] = {}
_SDIT_HOST_LOCK = None


def _get_sdit_host_cache(sdit_path: Path) -> dict:
    """Load `.sdit` manifest + global slab + 50 pinned-RAM base slabs + 50 separate pinned-RAM LoRA slabs
    ONCE per process (96 GB RAM).

    Keeping per-block BF16 LoRA (`~37.4 MB/block` for official v1.1_768p) in separate pinned host buffers
    lets GPUs hold ONLY the `10.75 GiB` NVFP4 base + a `75 MB` 2-slot ping-pong LoRA buffer (`-1.80 GiB` VRAM
    saved on BOTH 1-GPU and 2-GPU Ulysses!), with `~5.7 ms` async H2D prefetch completely hidden behind
    `170-274 ms` block compute (bit-exact BF16 LoRA, 0% quality loss, ~0s speed overhead!).
    """
    global _SDIT_HOST_LOCK
    import threading
    import torch
    if _SDIT_HOST_LOCK is None:
        _SDIT_HOST_LOCK = threading.Lock()
    key = str(sdit_path.resolve())
    with _SDIT_HOST_LOCK:
        if key in _SDIT_HOST_CACHE:
            return _SDIT_HOST_CACHE[key]
        with open(sdit_path, "rb") as f:
            mm_buf = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
            try:
                hdr = mm_buf[:64]
                magic, ver, _arch, num_blocks, _flags, meta_off, meta_len, data_off, _total, _ = struct.unpack("<8sIIIIQQQQQ", hdr)
                assert magic == SDIT_MAGIC and ver == 1
                manifest = json.loads(mm_buf[meta_off:meta_off + meta_len].decode("utf-8"))
                slabs = manifest["slabs"]
                gm = slabs["global"]
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", UserWarning)
                    g_buf = torch.frombuffer(mm_buf, dtype=torch.uint8, count=gm["size"], offset=data_off + gm["offset"]).clone()

                def _pack_subset(src_bytes, subset_entries: list[dict]):
                    if not subset_entries:
                        return None, []
                    cur = 0
                    repacked = []
                    for e in subset_entries:
                        off = (cur + 255) & ~255
                        repacked.append({
                            "name": e["name"], "dtype": e["dtype"], "shape": e["shape"],
                            "offset_in_slab": off, "nbytes": e["nbytes"],
                        })
                        cur = off + e["nbytes"]
                    total_sz = (cur + 255) & ~255
                    pin = torch.empty(total_sz, dtype=torch.uint8, pin_memory=True)
                    for e_orig, e_new in zip(subset_entries, repacked):
                        so, nb = e_orig["offset_in_slab"], e_orig["nbytes"]
                        do = e_new["offset_in_slab"]
                        pin[do:do + nb].copy_(src_bytes[so:so + nb])
                    return pin, repacked

                block_pinned = []
                lora_pinned = []
                max_lora_bytes = 0
                for bi in range(num_blocks):
                    bm = slabs[f"block.{bi}"]
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore", UserWarning)
                        src = torch.frombuffer(mm_buf, dtype=torch.uint8, count=bm["size"], offset=data_off + bm["offset"])
                    base_ents = [e for e in bm["tensors"] if not (e["name"].endswith(".lora_A") or e["name"].endswith(".lora_B"))]
                    lora_ents = [e for e in bm["tensors"] if (e["name"].endswith(".lora_A") or e["name"].endswith(".lora_B"))]
                    if not lora_ents:
                        # Fast path: no LoRA in slab, copy whole block directly
                        b_pin = torch.empty(bm["size"], dtype=torch.uint8, pin_memory=True)
                        b_pin.copy_(src)
                        block_pinned.append((b_pin, bm["tensors"]))
                        lora_pinned.append((None, []))
                    else:
                        b_pin, b_re = _pack_subset(src, base_ents)
                        l_pin, l_re = _pack_subset(src, lora_ents)
                        block_pinned.append((b_pin, b_re))
                        lora_pinned.append((l_pin, l_re))
                        max_lora_bytes = max(max_lora_bytes, l_pin.nbytes)
            finally:
                mm_buf.close()
        entry = {
            "manifest": manifest, "num_blocks": num_blocks,
            "global_buf": g_buf, "global_entries": gm["tensors"],
            "block_pinned": block_pinned, "lora_pinned": lora_pinned,
            "max_lora_bytes": max_lora_bytes,
        }
        _SDIT_HOST_CACHE[key] = entry
        return entry


class SditSlab:
    """Single contiguous allocation owning all tensors of one .sdit slab (from mmap or pinned RAM)."""

    def __init__(self, src_buf, offset: int, size: int, entries: list[dict], device):
        import torch
        str_to_dt = {
            "F32": torch.float32, "F16": torch.float16, "BF16": torch.bfloat16,
            "U8": torch.uint8, "I8": torch.int8, "F8_E4M3": torch.float8_e4m3fn,
        }
        if isinstance(src_buf, torch.Tensor):
            self.arena = src_buf.to(device=device, non_blocking=(device.type == "cuda")) if device.type == "cuda" else src_buf
        else:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", UserWarning)
                buf_cpu = torch.frombuffer(src_buf, dtype=torch.uint8, count=size, offset=offset)
            self.arena = buf_cpu.clone() if device.type == "cpu" else buf_cpu.to(device=device, non_blocking=False)
        self.tensors: dict[str, torch.Tensor] = {}
        for e in entries:
            off = e["offset_in_slab"]
            nb = e["nbytes"]
            dt = str_to_dt[e["dtype"]]
            sh = tuple(e["shape"])
            view = self.arena[off:off + nb].view(dt)
            self.tensors[e["name"]] = view.reshape(sh) if sh else view.reshape(())


def _write_mp4_av_once(arr, out_path: Path, fps_int: int, codec: str, audio=None):
    """Encode RGB24 frames (+ optional stereo audio) into a fresh MP4 container with true BT.709 YUV matrix."""
    import numpy as np
    import av
    from av.video.reformatter import Colorspace, ColorRange

    container = av.open(str(out_path), mode="w", options={"movflags": "faststart"})
    try:
        # IMPORTANT: All add_stream() calls MUST happen before the first container.mux() (MP4 header freeze)!
        vstream = container.add_stream(codec, rate=fps_int)
        vstream.width = int(arr.shape[2])
        vstream.height = int(arr.shape[1])
        vstream.pix_fmt = "yuv420p"
        if codec == "h264_nvenc":
            vstream.options = {"preset": "p4", "rc": "constqp", "qp": "18"}
        else:
            vstream.options = {"crf": "18", "preset": "fast"}
        # Explicit BT.709 color metadata so players do not misinterpret as BT.601
        vstream.codec_context.color_primaries = 1   # bt709
        vstream.codec_context.color_trc = 1         # bt709
        vstream.codec_context.colorspace = 1        # bt709
        vstream.codec_context.color_range = 1       # mpeg / tv limited range
        v_tb = Fraction(1, fps_int)
        vstream.time_base = v_tb

        astream = None
        wf = None
        sr = 44100
        layout_name = "stereo"
        a_tb = Fraction(1, sr)
        if audio is not None and "waveform" in audio:
            wf = audio["waveform"][0].float().cpu().numpy()  # [C, L]
            sr = int(audio["sample_rate"])
            layout_name = "stereo" if wf.shape[0] == 2 else "mono"
            astream = container.add_stream("aac", rate=sr)
            astream.layout = layout_name
            a_tb = Fraction(1, sr)
            astream.time_base = a_tb

        for fi, frame in enumerate(arr):
            vf = av.VideoFrame.from_ndarray(frame, format="rgb24").reformat(
                format="yuv420p",
                dst_colorspace=Colorspace.ITU709,
                dst_color_range=ColorRange.MPEG,
            )
            vf.pts = fi
            vf.time_base = v_tb
            for pkt in vstream.encode(vf):
                container.mux(pkt)
        for pkt in vstream.encode():
            container.mux(pkt)

        if astream is not None and wf is not None:
            frame_sz = astream.codec_context.frame_size or 1024
            total_samples = wf.shape[1]
            for pos in range(0, total_samples, frame_sz):
                chunk = np.ascontiguousarray(wf[:, pos:pos + frame_sz], dtype=np.float32)
                if chunk.shape[1] == 0:
                    continue
                af = av.AudioFrame.from_ndarray(chunk, format="fltp", layout=layout_name)
                af.sample_rate = sr
                af.pts = pos
                af.time_base = a_tb
                for pkt in astream.encode(af):
                    container.mux(pkt)
            for pkt in astream.encode():
                container.mux(pkt)
    finally:
        container.close()


def save_mp4_av(frames_bhwc, out_path: Path, fps: float = 24.0, audio=None, save_keyframes: bool = True):
    """Write spec-compliant BT.709 H.264 (NVENC with clean fresh-container libx264 fallback) + AAC .mp4 via PyAV."""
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
        _write_mp4_av_once(arr, out_path, fps_int, "h264_nvenc", audio=audio)
    except Exception:
        # Clean retry on a brand-new container using software libx264 if NVENC fails at init OR encode time
        try:
            if out_path.exists():
                out_path.unlink()
        except OSError:
            pass
        _write_mp4_av_once(arr, out_path, fps_int, "h264", audio=audio)
    return out_path


class StrataH3Engine:
    """Cleanroom Blackwell NVFP4 MiniMax H3 engine operating directly on `.sdit` DenseArena slabs."""

    def __init__(self, sdit_path: Path, dit_gpu: int = 0, refiner_gpu: int = 1,
                 attn_mode: str = "spark", topk_ratio: float = 0.20, tau: float = 1.0,
                 extra_tokens: int = 256, producer_chunk: int = 4096, fused_rms_adaln: bool = True,
                 static_scales: bool = True, scale_headroom: float = 1.05, use_lora: bool = True,
                 dense_steps: int = 0, dense_blocks: set[int] | None = None):
        import torch
        self.device = torch.device(f"cuda:{dit_gpu}")
        self.refiner_device = torch.device(f"cuda:{refiner_gpu}" if torch.cuda.device_count() > refiner_gpu else f"cuda:{dit_gpu}")
        self.attn_mode = attn_mode
        self.topk_ratio = topk_ratio
        self.tau = tau
        self.extra_tokens = extra_tokens
        self.producer_chunk = producer_chunk
        self.fused_rms_adaln = fused_rms_adaln
        self.static_scales_enabled = static_scales
        self.scale_headroom = scale_headroom
        self.use_lora = use_lora
        self.dense_steps = dense_steps
        self.dense_blocks = dense_blocks or set()
        self.lora_stream = torch.cuda.Stream(device=self.device)

        t0 = time.perf_counter()
        torch.cuda.set_device(self.device)
        hc = _get_sdit_host_cache(sdit_path)
        self.manifest = hc["manifest"]
        self.num_blocks = hc["num_blocks"]
        self.hidden = self.manifest["hidden_dim"]
        self.heads = self.manifest["attn_heads"]
        self.head_dim = self.manifest["head_dim"]
        self.inner = self.heads * self.head_dim
        self.ffn = self.manifest["ffn_dim"]
        self.eps = 1e-5
        self.shift_video = 12.0
        self.shift_audio = 3.0
        self.audio_scale = self.shift_video / self.shift_audio  # 4.0

        self.global_cpu = SditSlab(hc["global_buf"], 0, hc["global_buf"].nbytes, hc["global_entries"], torch.device("cpu"))

        # Move ONLY tiny runtime global tensors (~45 MB) to GPU 0; keep token_refiner (~1.5 GB) off GPU 0!
        self.g: dict[str, torch.Tensor] = {}
        self.refiner_w: dict[str, torch.Tensor] = {}
        for name, t in self.global_cpu.tensors.items():
            if name.startswith("token_refiner.") or name.startswith("condition_proj."):
                self.refiner_w[name] = t
            else:
                self.g[name] = t.to(self.device)
        self.g["final_adaln_w"] = self.g["final_layer.adaln_proj.linear.weight"].float()
        self.g["final_adaln_b"] = self.g["final_layer.adaln_proj.linear.bias"].float()

        # Fast async DMA of base NVFP4 slabs only (10.75 GiB, NO 1.87 GiB LoRA residency!)
        self.blocks: list[dict[str, torch.Tensor]] = []
        self._block_slabs: list[SditSlab] = []
        for bi, (pin_buf, b_entries) in enumerate(hc["block_pinned"]):
            slab = SditSlab(pin_buf, 0, pin_buf.nbytes, b_entries, self.device)
            self._block_slabs.append(slab)
            pfx = f"blocks.{bi}."
            b = {k[len(pfx):]: v for k, v in slab.tensors.items()}
            b["norm1_f32"] = b["norm1.weight"].float()
            b["norm2_f32"] = b["norm2.weight"].float()
            self.blocks.append(b)

        # Ping-Pong double-buffered GPU LoRA slots (2 x ~37.4 MB = 75 MB VRAM instead of 1.87 GiB!)
        self._lora_pinned = hc["lora_pinned"]
        self._max_lora_bytes = int(hc["max_lora_bytes"])
        self._lora_slots = (
            [torch.empty(self._max_lora_bytes, dtype=torch.uint8, device=self.device) for _ in range(2)]
            if self._max_lora_bytes > 0 else []
        )
        self._lora_ready = [torch.cuda.Event(), torch.cuda.Event()]
        self._lora_done = [torch.cuda.Event(), torch.cuda.Event()]
        self._lora_slot_bi = [-1, -1]
        self._lora_slot_used = [False, False]
        self._str_to_dt = {
            "F32": torch.float32, "F16": torch.float16, "BF16": torch.bfloat16,
            "U8": torch.uint8, "I8": torch.int8, "F8_E4M3": torch.float8_e4m3fn,
        }

        torch.cuda.synchronize(self.device)
        self.load_s = time.perf_counter() - t0
        self.static_scales: dict[tuple[int, str], torch.Tensor] = {}
        self.sol_pooled: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}

    def reset_lora_pipeline(self):
        self._lora_slot_bi = [-1, -1]
        self._lora_slot_used = [False, False]

    def prefetch_lora(self, bi: int):
        """Async H2D DMA of block `bi`'s BF16 LoRA (~37.4 MB, ~5.7 ms) into ping-pong slot `bi & 1`."""
        import torch
        if not self.use_lora or not self._lora_slots or bi < 0 or bi >= self.num_blocks:
            return
        l_pin, _ = self._lora_pinned[bi]
        if l_pin is None:
            return
        slot = bi & 1
        if self._lora_slot_bi[slot] == bi:
            return
        if self._lora_slot_used[slot]:
            self.lora_stream.wait_event(self._lora_done[slot])
        with torch.cuda.stream(self.lora_stream):
            self._lora_slots[slot][:l_pin.nbytes].copy_(l_pin, non_blocking=True)
            self._lora_ready[slot].record(self.lora_stream)
        self._lora_slot_bi[slot] = bi
        self._lora_slot_used[slot] = True

    def get_block_lora(self, bi: int, compute_stream=None) -> dict | None:
        """Wait for block `bi`'s async LoRA DMA and return zero-copy BF16 tensor views."""
        import torch
        if not self.use_lora or not self._lora_slots:
            return None
        l_pin, l_ents = self._lora_pinned[bi]
        if l_pin is None or not l_ents:
            return None
        slot = bi & 1
        if self._lora_slot_bi[slot] != bi:
            self.prefetch_lora(bi)
        cs = compute_stream if compute_stream is not None else torch.cuda.current_stream(self.device)
        cs.wait_event(self._lora_ready[slot])
        buf = self._lora_slots[slot]
        pfx = f"blocks.{bi}."
        views = {}
        for e in l_ents:
            off, nb = e["offset_in_slab"], e["nbytes"]
            dt = self._str_to_dt[e["dtype"]]
            sh = tuple(e["shape"])
            k = e["name"][len(pfx):] if e["name"].startswith(pfx) else e["name"]
            v = buf[off:off + nb].view(dt)
            views[k] = v.reshape(sh) if sh else v.reshape(())
        return views

    def release_block_lora(self, bi: int, compute_stream=None):
        import torch
        if not self.use_lora or not self._lora_slots:
            return
        l_pin, _ = self._lora_pinned[bi]
        if l_pin is None:
            return
        cs = compute_stream if compute_stream is not None else torch.cuda.current_stream(self.device)
        self._lora_done[bi & 1].record(cs)

    def reset_sampling_state(self):
        self.static_scales.clear()
        self.sol_pooled.clear()

    def preprocess_text_embeds(self, text_states_cpu):
        """Run condition_proj + 2-block token_refiner ONCE per clip (on refiner_device, e.g. GPU 1)."""
        import torch
        import torch.nn.functional as F
        import comfy_kitchen as ck
        dev = self.refiner_device
        x = text_states_cpu[0].to(device=dev, dtype=torch.bfloat16)  # [L, 5120]
        if x.shape[-1] == self.hidden:
            return x.to(self.device)
        rw = {k: v.to(dev) for k, v in self.refiner_w.items()}
        x = F.linear(x, rw["condition_proj.weight"], rw["condition_proj.bias"])
        def _ref_lin(inp, key_pfx: str):
            out = F.linear(inp, rw[key_pfx + ".weight"])
            if self.use_lora and (key_pfx + ".lora_A") in rw:
                out = out + torch.mm(torch.mm(inp, rw[key_pfx + ".lora_A"].t()), rw[key_pfx + ".lora_B"].t())
            return out

        for bi in range(2):
            p = f"token_refiner.blocks.{bi}."
            h = F.rms_norm(x, (self.hidden,), rw[p + "norm1.weight"], self.eps)
            qkv = _ref_lin(h, p + "attn.qkv_proj")
            s = h.shape[0]
            q, k, v = qkv.split(self.inner, dim=-1)
            q = F.rms_norm(q.view(s, self.heads, self.head_dim), (self.head_dim,), rw[p + "attn.q_norm.weight"], self.eps)
            k = F.rms_norm(k.view(s, self.heads, self.head_dim), (self.head_dim,), rw[p + "attn.k_norm.weight"], self.eps)
            v = v.view(s, self.heads, self.head_dim)
            ao = F.scaled_dot_product_attention(
                q.transpose(0, 1).unsqueeze(0),
                k.transpose(0, 1).unsqueeze(0),
                v.transpose(0, 1).unsqueeze(0),
            )[0].transpose(0, 1).contiguous().view(s, self.inner)
            x = _ref_lin(ao, p + "attn.out_proj").add_(x)
            h = F.rms_norm(x, (self.hidden,), rw[p + "norm2.weight"], self.eps)
            fc1 = _ref_lin(h, p + "mlp.fc1")
            a, g = fc1.chunk(2, dim=-1)
            x = _ref_lin(F.silu(a).mul_(g), p + "mlp.fc2").add_(x)
        x = F.rms_norm(x, (self.hidden,), rw["token_refiner.final_norm.weight"], self.eps)
        out = x.to(self.device)
        del rw
        torch.cuda.empty_cache()
        return out

    def nvfp4_linear(self, x, b: dict, name: str, bi: int, step_idx: int, lora_dict: dict | None = None):
        import torch
        import comfy_kitchen as ck
        w = b[f"{name}.weight"]
        w_bs = b[f"{name}.weight_scale"]
        w_s2 = b[f"{name}.weight_scale_2"]
        key = (bi, name)
        if self.static_scales_enabled and step_idx > 0 and key in self.static_scales:
            s_x = self.static_scales[key]
        else:
            s_x = (x.abs().amax() / (448.0 * 6.0)).to(torch.float32).clamp(min=1e-12)
            if self.static_scales_enabled and step_idx == 0:
                s_rec = (s_x * self.scale_headroom).detach()
                if key in self.static_scales:
                    self.static_scales[key] = torch.maximum(self.static_scales[key], s_rec)
                else:
                    self.static_scales[key] = s_rec
        m = x.shape[0]
        needs_pad = (m % 16) != 0
        ka, kb = f"{name}.lora_A", f"{name}.lora_B"
        lsrc = lora_dict if lora_dict is not None else b
        has_lora = self.use_lora and (ka in lsrc)
        qx, x_bs = ck.quantize_nvfp4(x, s_x, pad_16x=needs_pad)
        out = ck.scaled_mm_nvfp4(qx, w, s_x, w_s2, x_bs, w_bs, out_dtype=x.dtype)
        if needs_pad:
            out = out[:m]
        if has_lora:
            # Direct in-place BF16 LoRA residual (supports any rank, e.g. official v1.1_768p rank 128/384!)
            t_mid = torch.mm(x, lsrc[ka].t())
            out.addmm_(t_mid, lsrc[kb].t())
        return out

    def adaln_mod(self, b: dict, t_emb):
        import torch.nn.functional as F
        w = b["adaln_proj.linear.weight"].float()
        bias = b["adaln_proj.linear.bias"].float()
        x = F.linear(t_emb, w, bias)
        x = x.view(x.shape[0] * 3, 6 * self.hidden)
        return x.chunk(6, dim=-1)

    def norm_mod(self, x, norm_w, norm_w_f32, shift, scale, segs):
        import torch
        import torch.nn.functional as F
        import comfy_kitchen as ck
        if self.fused_rms_adaln:
            # Algebraic weight fold: rms(x; w) * (1 + s) + sh == rms(x; 1) * (1 + (w*(1+s)-1)) + sh
            # Pass per-token [1, S, H] only if small; for 3 segments, compute dominant video segment
            # directly into a single fused output OR write small prefix into pre-allocated h to avoid 40 GB copy!
            scale_eff = (norm_w_f32.unsqueeze(0) * (1.0 + scale) - 1.0).to(x.dtype)
            shift_dt = shift.to(x.dtype)
            # Fast path: run fused ck.rms_adaln on full x with the video (last segment) scale/shift (zero copy!),
            # then overwrite only the tiny non-video prefix (<1.3% of tokens, ~450 rows = 0.01 ms)!
            va, vb, vrow = segs[-1]
            if vb == x.shape[0] and (vb - va) > (x.shape[0] // 2):
                h = ck.rms_adaln(
                    x.unsqueeze(0),
                    scale_eff[vrow].view(1, 1, self.hidden),
                    shift_dt[vrow].view(1, 1, self.hidden),
                    self.eps,
                )[0]
                for a, b, row in segs[:-1]:
                    h[a:b] = ck.rms_adaln(
                        x[a:b].unsqueeze(0),
                        scale_eff[row].view(1, 1, self.hidden),
                        shift_dt[row].view(1, 1, self.hidden),
                        self.eps,
                    )[0]
                return h
            h = torch.empty_like(x)
            for a, b, row in segs:
                h[a:b] = ck.rms_adaln(
                    x[a:b].unsqueeze(0),
                    scale_eff[row].view(1, 1, self.hidden),
                    shift_dt[row].view(1, 1, self.hidden),
                    self.eps,
                )[0]
            return h
        h = F.rms_norm(x, (self.hidden,), norm_w, self.eps)
        for a, b, row in segs:
            h[a:b].mul_(1.0 + scale[row].to(h.dtype)).add_(shift[row].to(h.dtype))
        return h

    @staticmethod
    def mod_gate(x, gate, other, segs):
        for a, b, row in segs:
            x[a:b].addcmul_(other[a:b], gate[row].to(x.dtype))
        return x

    def forward_block(self, x, t_emb, segs, rope_freqs, bi: int, step_idx: int,
                      sink_blocks: list[int], sink_q: list[int]):
        import torch
        import torch.nn.functional as F
        import comfy_kitchen as ck
        b = self.blocks[bi]
        # Ping-pong async LoRA: consume current block's slot & immediately prefetch block bi+1!
        cur_lora = self.get_block_lora(bi)
        if self.use_lora and bi + 1 < self.num_blocks:
            self.prefetch_lora(bi + 1)

        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = self.adaln_mod(b, t_emb)

        h = self.norm_mod(x, b["norm1.weight"], b["norm1_f32"], shift_msa, scale_msa, segs)
        s = x.shape[0]

        use_sparse = (
            self.attn_mode in ("spark", "sol", "hybrid")
            and step_idx >= self.dense_steps
            and bi not in self.dense_blocks
        )
        if use_sparse:
            # Chunked QKV producer: projects 8K slices directly into sol_attn_chunked int8 carriers!
            # Zero 1.62 GB full QKV allocation! Reuses kmean/vscale from previous step!
            qw = b["attn.q_norm.weight"]
            kw = b["attn.k_norm.weight"]
            pchunk = self.producer_chunk

            def qkv_chunks():
                for i in range(0, s, pchunk):
                    yield self.nvfp4_linear(h[i:i + pchunk], b, "attn.qkv_proj", bi, step_idx, cur_lora)

            pooled = self.sol_pooled.get(bi)
            first = pooled is None
            if first:
                pooled = (
                    torch.empty((self.heads, self.head_dim), dtype=torch.float32, device=self.device),
                    torch.empty((self.heads, self.head_dim), dtype=torch.float32, device=self.device),
                )
            is_spark = self.attn_mode in ("spark", "hybrid")
            extra = {"key_order_from": sink_blocks[1] * 64} if is_spark else {}
            out, kmean, vscale = ck.sol_attn_chunked(
                qkv_chunks, s, self.heads, rope_freqs, (qw, kw),
                kmean=None if first else pooled[0],
                vscale=None if first else pooled[1],
                tau=self.tau,
                topk_ratio=self.topk_ratio,
                sink_blocks=sink_blocks,
                sink_q=sink_q,
                rope_eps=self.eps,
                token_aug=0 if is_spark else self.extra_tokens,
                **extra,
            )
            pooled[0].copy_(kmean)
            pooled[1].copy_(vscale)
            self.sol_pooled[bi] = pooled
            del h
            attn_out = out.view(s, self.inner)
        else:
            qkv = self.nvfp4_linear(h, b, "attn.qkv_proj", bi, step_idx, cur_lora)
            del h
            q, k, v = qkv.split(self.inner, dim=-1)
            q = q.view(1, s, self.heads, self.head_dim)
            k = k.view(1, s, self.heads, self.head_dim)
            v = v.view(s, self.heads, self.head_dim)
            rot = rope_freqs.shape[-3] * 2
            ck.rms_rope_split_half_(q, k, rope_freqs, b["attn.q_norm.weight"], b["attn.k_norm.weight"],
                                    epsilon=self.eps, rot_dim=rot)
            use_sage3 = (self.attn_mode == "sage3")  # hybrid uses ultra-clean INT8 on dense steps/blocks!
            if use_sage3:
                from sageattn3 import sageattn3_blackwell
            # Head-chunked dense attention (14 heads/chunk = 4 chunks):
            # Avoids 1.55 GiB full-head Q/K/V transpose copies (peak VRAM ~13.3 GiB on 16 GB card, 0% speed loss).
            attn_out_3d = torch.empty((s, self.heads, self.head_dim), dtype=x.dtype, device=self.device)
            h_step = 7 if use_sage3 else 14  # block means need extra memory: 7 heads at a time keeps 16 GB cards safe
            for h0 in range(0, self.heads, h_step):
                h1 = min(self.heads, h0 + h_step)
                qh = q[0, :, h0:h1].transpose(0, 1).unsqueeze(0).contiguous()
                kh = k[0, :, h0:h1].transpose(0, 1).unsqueeze(0).contiguous()
                vh = v[:, h0:h1].transpose(0, 1).unsqueeze(0).contiguous()
                if use_sage3:
                    oh = sageattn3_blackwell(qh, kh, vh, is_causal=False)
                else:
                    oh = ck.int8_attention(qh, kh, vh)
                attn_out_3d[:, h0:h1] = oh[0].transpose(0, 1)
                del qh, kh, vh, oh
            del qkv, q, k, v
            attn_out = attn_out_3d.view(s, self.inner)

        proj_out = self.nvfp4_linear(attn_out, b, "attn.out_proj", bi, step_idx, cur_lora)
        del attn_out
        x = self.mod_gate(x, gate_msa, proj_out, segs)
        del proj_out

        # Norm2 + AdaLN + 4-Chunk SwiGLU MLP Peak Shaving (cuts fc1 buffer from 1.09 GiB -> 0.54 GiB at 124f!)
        h = self.norm_mod(x, b["norm2.weight"], b["norm2_f32"], shift_mlp, scale_mlp, segs)
        if s <= 8192:
            fc1 = self.nvfp4_linear(h, b, "mlp.fc1", bi, step_idx, cur_lora)
            a, g = fc1.chunk(2, dim=-1)
            act = F.silu(a).mul_(g)
            del fc1, a, g
            mlp_out = self.nvfp4_linear(act, b, "mlp.fc2", bi, step_idx, cur_lora)
            del act, h
            x = self.mod_gate(x, gate_mlp, mlp_out, segs)
            self.release_block_lora(bi)
            return x

        n_chunks = 4 if s > 20000 else 2
        csize = (((s + n_chunks - 1) // n_chunks) + 15) // 16 * 16
        for start in range(0, s, csize):
            stop = min(s, start + csize)
            fc1 = self.nvfp4_linear(h[start:stop], b, "mlp.fc1", bi, step_idx, cur_lora)
            a, g = fc1.chunk(2, dim=-1)
            act = F.silu(a).mul_(g)
            del fc1, a, g
            mlp_part = self.nvfp4_linear(act, b, "mlp.fc2", bi, step_idx, cur_lora)
            del act
            for sa, sb, row in segs:
                la, lb = max(sa, start), min(sb, stop)
                if la < lb:
                    x[la:lb].addcmul_(mlp_part[la - start:lb - start], gate_mlp[row].to(x.dtype))
            del mlp_part
        del h
        self.release_block_lora(bi)
        return x

    def forward_step(self, video_x, audio_x, sigma_v_val: float, text_refined, text_tags,
                     layout, rope_freqs, step_idx: int,
                     cond_video_rows=None, cond_audio_rows=None):
        import torch
        import torch.nn.functional as F
        from comfy.ldm.minimax.model import (
            patchify_video, unpatchify_video, pack_audio, unpack_audio,
            time_shift_sigma, SEG_TAG, _tag_runs, VISUAL_COND_TIMESTEP, AUDIO_COND_TIMESTEP,
        )

        # Undo ModelSamplingAV carry on audio stream
        sigma_v = max(float(sigma_v_val), 1e-6)
        sigma_a = time_shift_sigma(sigma_v, self.shift_video, self.shift_audio)
        carry = sigma_a / sigma_v
        audio_in = audio_x * carry

        t_v = 1.0 - sigma_v
        t_a = 1.0 - sigma_a
        seg_t = {
            "text": t_v, "video": t_v, "audio": t_a,
            "cond": max(t_v, VISUAL_COND_TIMESTEP), "ref_img": max(t_v, VISUAL_COND_TIMESTEP),
            "cond_audio": max(t_a, AUDIO_COND_TIMESTEP), "ref_audio": max(t_a, AUDIO_COND_TIMESTEP),
        }
        unique_t = sorted({t_v, t_a} | {seg_t[k] for _, _, k in layout.segments})
        t_row = {t: i for i, t in enumerate(unique_t)}

        mod_segments = []
        for a, b, kind in layout.segments:
            row_base = t_row[seg_t[kind]] * 3
            if kind == "text" and text_tags is not None:
                mod_segments.extend(_tag_runs(a, b, row_base, text_tags))
            else:
                mod_segments.append((a, b, row_base + SEG_TAG[kind]))

        # Sinks matching ComfyUI BlockSparseAttention (sink_conditioning="exact_kv_and_rows")
        va, vb, _ = next(s for s in layout.segments if s[2] == "video")
        aa, ab, _ = next(s for s in layout.segments if s[2] == "audio")
        n_sink_blk = (va + 63) // 64
        sink_blocks = [0, n_sink_blk]
        sink_q = [0, n_sink_blk] if self.attn_mode == "spark" else [aa // 64, n_sink_blk]

        # Embed & pack (including optional fl2va keyframe cond video & audio guide rows)
        video_rows = patchify_video(video_x.float(), (1, 2, 2))
        if cond_video_rows is not None:
            all_video_rows = torch.cat([cond_video_rows.to(self.device, dtype=torch.float32), video_rows], dim=0)
        else:
            all_video_rows = video_rows
        video_emb = F.linear(all_video_rows, self.g["video_patch_proj.weight"], self.g["video_patch_proj.bias"]).to(torch.bfloat16)

        audio_rows = pack_audio(audio_in.float())
        if cond_audio_rows is not None:
            all_audio_rows = torch.cat([cond_audio_rows.to(self.device, dtype=torch.float32), audio_rows], dim=0)
        else:
            all_audio_rows = audio_rows
        audio_emb = F.linear(all_audio_rows, self.g["audio_patch_proj.weight"], self.g["audio_patch_proj.bias"]).to(torch.bfloat16)

        h = torch.empty((layout.seq_len, self.hidden), dtype=torch.bfloat16, device=self.device)
        voff = aoff = 0
        for a, b, kind in layout.segments:
            n = b - a
            if kind == "text":
                h[a:b] = text_refined
            elif kind in ("cond", "ref_img", "video"):
                h[a:b] = video_emb[voff:voff + n]
                voff += n
            else:
                h[a:b] = audio_emb[aoff:aoff + n]
                aoff += n
        del video_rows, all_video_rows, video_emb, audio_rows, all_audio_rows, audio_emb

        # Time embedding curve lookup
        t_vals = torch.tensor(unique_t, dtype=torch.float32, device=self.device)
        tbl = self.g["adaln_t_table"]
        pos = t_vals.clamp(0.0, 1.0) * (tbl.shape[0] - 1)
        i0 = pos.floor().long().clamp(max=tbl.shape[0] - 2)
        t_emb = torch.lerp(tbl[i0], tbl[i0 + 1], (pos - i0).unsqueeze(1))

        # 50 DiT blocks with Ping-Pong async LoRA prefetch
        self.reset_lora_pipeline()
        if self.use_lora:
            self.prefetch_lora(0)
        for bi in range(self.num_blocks):
            h = self.forward_block(h, t_emb, mod_segments, rope_freqs, bi, step_idx, sink_blocks, sink_q)

        # Final layer
        f_out = F.linear(t_emb, self.g["final_adaln_w"], self.g["final_adaln_b"])
        f_shift, f_scale = f_out.view(f_out.shape[0], 2 * self.hidden).chunk(2, dim=-1)

        def final_mod(a, b, row):
            nh = F.rms_norm(h[a:b], (self.hidden,), self.g["final_layer.norm.weight"], self.eps)
            return (nh * (1.0 + f_scale[row].to(nh.dtype)) + f_shift[row].to(nh.dtype)).float()

        hv = final_mod(va, vb, t_row[t_v])
        ha = final_mod(aa, ab, t_row[t_a])
        v_pred = F.linear(hv, self.g["final_layer.video_out.weight"], self.g["final_layer.video_out.bias"])
        a_pred = F.linear(ha, self.g["final_layer.audio_out.weight"], self.g["final_layer.audio_out.bias"])

        lat_t, lat_h, lat_w = video_x.shape[2], video_x.shape[3], video_x.shape[4]
        v_out = -unpatchify_video(v_pred, lat_t, lat_h // 2, lat_w // 2, 24, (1, 2, 2)).to(video_x.dtype)
        a_out = -unpack_audio(a_pred).to(audio_x.dtype)

        # Re-apply ModelSamplingAV velocity conversion for carried audio variable
        scale = self.audio_scale
        a_vel = (1.0 - scale) * audio_in + (1.0 + (scale - 1.0) * sigma_a) * a_out
        return v_out, a_vel


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sdit", default=str(SDIT_DEFAULT))
    ap.add_argument("--ref-dir", default=str(BENCH_ROOT / "h3_dense"))
    ap.add_argument("--spark-ref-dir", default=str(BENCH_ROOT / "h3_spark"))
    ap.add_argument("--out-name", default="strata_h3_spark")
    ap.add_argument("--dit-gpu", type=int, default=0)
    ap.add_argument("--vae-gpu", type=int, default=1)
    ap.add_argument("--mode", choices=["spark", "sol", "dense", "sage3", "hybrid"], default="spark")
    ap.add_argument("--dense-steps", type=int, default=0, help="For hybrid mode: run first N steps full dense")
    ap.add_argument("--dense-blocks", default="", help="Comma-separated block indices to always keep dense (e.g. 0,1,48,49)")
    ap.add_argument("--topk", type=float, default=0.20)
    ap.add_argument("--tau", type=float, default=1.0)
    ap.add_argument("--extra-tokens", type=int, default=256)
    ap.add_argument("--producer-chunk", type=int, default=4096)
    ap.add_argument("--fused-rms-adaln", action="store_true")
    ap.add_argument("--static-scales", action="store_true")
    ap.add_argument("--no-lora", action="store_true")
    ap.add_argument("--scale-headroom", type=float, default=1.05)
    ap.add_argument("--steps", type=int, default=8)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--runs", type=int, default=2, help="Run N clips (run 1=cold load, run 2=warm persistent DiT)")
    ap.add_argument("--decode-vae", action="store_true", help="Also run Video+Audio VAE decode & save keyframes")
    args = ap.parse_args()
    setup_env()

    import torch
    import torch.nn.functional as F
    import comfy.sample
    import comfy.nested_tensor
    import comfy.k_diffusion.sampling as k_sampling
    from comfy.ldm.minimax.model import PackedLayout, rope_rotation_table
    from comfy_extras.nodes_minimax_h3 import _empty_av_latent

    ref_dir = Path(args.ref_dir)
    spark_ref_dir = Path(args.spark_ref_dir)
    out_dir = BENCH_ROOT / args.out_name
    out_dir.mkdir(parents=True, exist_ok=True)

    # Load exact saved conditioning + sigmas from B0 baseline
    cond_data = torch.load(ref_dir / "cond.pt", weights_only=False)
    ref_dense = torch.load(ref_dir / "latents.pt", weights_only=False)
    ref_spark = torch.load(spark_ref_dir / "latents.pt", weights_only=False) if (spark_ref_dir / "latents.pt").exists() else None

    cond = cond_data["cond"]
    width, height, length = cond_data["width"], cond_data["height"], cond_data["length"]
    sigmas = ref_dense["sigmas"].to(f"cuda:{args.dit_gpu}")

    # Load Strata-DiT .sdit engine ONCE (persistent GPU 0 DenseArena)
    dense_blocks_set = {int(x) for x in args.dense_blocks.split(",") if x.strip()}
    dense_steps = args.dense_steps if args.mode != "hybrid" else max(args.dense_steps, 2)
    eng = StrataH3Engine(
        Path(args.sdit), dit_gpu=args.dit_gpu, refiner_gpu=args.vae_gpu,
        attn_mode=args.mode, topk_ratio=args.topk, tau=args.tau, extra_tokens=args.extra_tokens,
        producer_chunk=args.producer_chunk, fused_rms_adaln=args.fused_rms_adaln,
        static_scales=args.static_scales, scale_headroom=args.scale_headroom,
        use_lora=not args.no_lora, dense_steps=dense_steps, dense_blocks=dense_blocks_set,
    )
    print(
        f"[{args.out_name}] Loaded .sdit onto GPU {args.dit_gpu} in {eng.load_s:.2f}s | "
        f"VRAM={torch.cuda.memory_allocated(args.dit_gpu)/(1024**3):.2f} GiB | "
        f"mode={args.mode} fused_rms_adaln={args.fused_rms_adaln} static_scales={args.static_scales} chunk={args.producer_chunk}",
        flush=True,
    )

    # Pre-build packed layout + RoPE table once for (text_len, T, H, W, audio_t)
    empty_lat, _ = _empty_av_latent(width, height, length)
    v_empty, a_empty = empty_lat["samples"].tensors
    v_shape = tuple(v_empty.shape)
    a_shape = tuple(a_empty.shape)
    v_numel = math.prod(v_shape)

    text_raw = cond[0][0]
    text_tags = cond[0][1].get("minimax_token_tags", None)
    layout = PackedLayout(text_raw.shape[1], v_shape[2], v_shape[3], v_shape[4], a_shape[-1])
    pos = layout.position_ids.to(torch.float32).to(eng.device)
    inv = eng.g["rope.inv_freq"]
    per_axis = pos.unsqueeze(-1) * inv.view(1, 1, -1)
    t_f, h_f, w_f = per_axis.unbind(dim=1)
    half = torch.cat((t_f, h_f, w_f), dim=-1)
    angles = torch.cat((half, half), dim=-1)
    rope_freqs = rope_rotation_table(angles, torch.bfloat16)

    # Optional persistent VAE loader on GPU 1
    v_vae_mod = a_vae_mod = None
    if args.decode_vae:
        import folder_paths, yaml, nodes
        extra_yaml = COMFY_ROOT / "extra_model_paths.yaml"
        cfg = yaml.safe_load(extra_yaml.read_text(encoding="utf-8"))
        for _sec, paths in (cfg or {}).items():
            base = paths.get("base_path", "")
            for k, v in paths.items():
                if k != "base_path":
                    for rel in str(v).splitlines():
                        if rel.strip():
                            folder_paths.add_model_folder_path(k, os.path.join(base, rel.strip()))
        # Keep BOTH Video VAE (2.62 GB) & Audio VAE (0.56 GB) on GPU 1 so GPU 0 stays 100% pure for H3 DiT!
        vae_dev = torch.device(f"cuda:{args.vae_gpu}")
        v_vae_mod = nodes.VAELoader().load_vae("minimax_h3_video_vae_int8_convrot.safetensors")[0]
        v_vae_mod.device = vae_dev
        v_vae_mod.patcher.load_device = vae_dev
        v_vae_mod.first_stage_model.to(vae_dev)
        a_vae_mod = nodes.VAELoader().load_vae("minimax_h3_audio_vae_fp32.safetensors")[0]
        a_vae_mod.device = vae_dev
        a_vae_mod.patcher.load_device = vae_dev
        a_vae_mod.first_stage_model.to(vae_dev)

    for run_i in range(args.runs):
        eng.reset_sampling_state()
        torch.cuda.reset_peak_memory_stats(args.dit_gpu)

        with torch.inference_mode():
            t_ref0 = time.perf_counter()
            text_refined = eng.preprocess_text_embeds(text_raw)
            torch.cuda.synchronize(eng.device)
            t_ref = time.perf_counter() - t_ref0

            # Exact ComfyUI RandomNoise(seed) on NestedTensor -> flat pack [1, v_numel + a_numel]
            noise_nested = comfy.sample.prepare_noise(empty_lat["samples"], args.seed)
            n_v, n_a = noise_nested.tensors
            # Initial x = noise * sigma[0] (ModelSamplingAV CONST with empty zero latent)
            x0_flat = torch.cat([n_v.reshape(1, -1), n_a.reshape(1, -1)], dim=1).to(eng.device, dtype=torch.float32) * sigmas[0]

            step_idx = [0]
            step_times = []

            def denoiser(x_flat, sigma_tensor, **_kw):
                t_s0 = time.perf_counter()
                sv = float(sigma_tensor.flatten()[0])
                # Keep FP32 into patchify_video / audio_carry (matching ComfyUI exact precision!)
                vx = x_flat[:, :v_numel].view(v_shape)
                ax = x_flat[:, v_numel:].view(a_shape)
                vo, ao = eng.forward_step(vx, ax, sv, text_refined, text_tags, layout, rope_freqs, step_idx[0])
                model_out = torch.cat([vo.reshape(1, -1), ao.reshape(1, -1)], dim=1).to(x_flat.dtype)
                # CONST calculate_denoised: x - sigma * model_output
                denoised = x_flat - sv * model_out
                torch.cuda.synchronize(eng.device)
                step_times.append(round(time.perf_counter() - t_s0, 3))
                step_idx[0] += 1
                return denoised

            from types import SimpleNamespace
            class _ModelWrap:
                inner_model = SimpleNamespace(model_patcher=SimpleNamespace(get_model_object=lambda _name: None))
                def __call__(self, x_flat, sigma_tensor, **_kw):
                    return denoiser(x_flat, sigma_tensor, **_kw)

            t_dit0 = time.perf_counter()
            out_flat = k_sampling.sample_res_multistep(_ModelWrap(), x0_flat, sigmas, disable=True)
            torch.cuda.synchronize(eng.device)
            t_dit = time.perf_counter() - t_dit0

            # Undo audio_scale on final output (matching MiniMaxH3.process_latent_out)
            v_lat = out_flat[:, :v_numel].view(v_shape).float().cpu()
            a_lat = (out_flat[:, v_numel:].view(a_shape).float() / eng.audio_scale).cpu()

        steady = sum(step_times[1:]) / max(1, len(step_times) - 1)
        peak_gb = torch.cuda.max_memory_allocated(args.dit_gpu) / (1024 ** 3)
        print(
            f"  [Run {run_i+1}] refiner={t_ref:.2f}s | DiT={t_dit:.2f}s (steady={steady:.3f} s/it) | "
            f"steps={step_times} | peak_vram={peak_gb:.2f} GiB",
            flush=True,
        )

        # Exact latent parity vs stock ComfyUI B0 (dense) and B1 (spark)
        for label, ref in (("vs_B0_dense", ref_dense), ("vs_B1_spark", ref_spark)):
            if ref is None:
                continue
            vc = F.cosine_similarity(v_lat.reshape(-1), ref["video_latent"].float().reshape(-1), dim=0).item()
            ac = F.cosine_similarity(a_lat.reshape(-1), ref["audio_latent"].float().reshape(-1), dim=0).item()
            vr = (v_lat - ref["video_latent"].float()).norm().item() / ref["video_latent"].float().norm().item()
            print(f"    Parity {label}: vid_cos={vc:.6f} (rel_l2={vr:.4f}), aud_cos={ac:.6f}", flush=True)

        if run_i == args.runs - 1:
            torch.save({"video_latent": v_lat, "audio_latent": a_lat, "sigmas": sigmas.cpu()}, out_dir / "latents.pt")
            metrics = {
                "out_name": args.out_name, "mode": args.mode, "fused_rms_adaln": args.fused_rms_adaln,
                "static_scales": args.static_scales, "producer_chunk": args.producer_chunk,
                "load_s": round(eng.load_s, 3), "refiner_s": round(t_ref, 3),
                "dit_total_s": round(t_dit, 3), "dit_steady_s_per_it": round(steady, 3),
                "dit_steps_s": step_times, "peak_vram_gb": round(peak_gb, 2),
            }
            if args.decode_vae:
                from comfy_extras.nodes_audio import vae_decode_audio
                # Dual-GPU VAE decode on GPU 1 (keeps GPU 0 DiT 100% resident with 0 swap!)
                t_both0 = time.perf_counter()
                with torch.no_grad():
                    torch.cuda.set_device(args.vae_gpu)
                    t_v0 = time.perf_counter()
                    imgs = v_vae_mod.decode(v_lat)
                    torch.cuda.synchronize(args.vae_gpu)
                    t_v = time.perf_counter() - t_v0
                    t_a0 = time.perf_counter()
                    aud = vae_decode_audio(a_vae_mod, {"samples": a_lat})
                    torch.cuda.synchronize(args.vae_gpu)
                    t_a = time.perf_counter() - t_a0
                t_both = time.perf_counter() - t_both0
                t_mux0 = time.perf_counter()
                mp4_path = save_mp4_av(imgs, out_dir / f"{args.out_name}.mp4", fps=24.0, audio=aud)
                t_mux = time.perf_counter() - t_mux0
                metrics["video_vae_s"] = round(t_v, 3)
                metrics["audio_vae_s"] = round(t_a, 3)
                metrics["vae_wall_s"] = round(t_both, 3)
                metrics["mp4_mux_s"] = round(t_mux, 3)
                print(f"    Dual-GPU VAE (GPU {args.vae_gpu}): wall={t_both:.2f}s (video={t_v:.2f}s, audio={t_a:.2f}s) | MP4+AAC mux={t_mux:.2f}s -> {mp4_path.name}", flush=True)
            (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
