#!/usr/bin/env python3
"""Strata-DiT Option B Prototype: MiniMax H3 NVFP4 Engine (1-GPU & 2-GPU Pipelined-Ulysses).

Loads a 256B-aligned `.sdit` v1 block-slab pack (with baked Turbo v4 LoRA) into contiguous
DenseArena slabs on 1 or 2 Blackwell RTX 5070 Tis.
  - Zero runtime LoRA patches (baked into NVFP4)
  - Optional static calibrated `input_scale` (eliminates 497 ms/step dynamic abs+amax)
  - 2-Chunk Pipelined Ulysses Sequence Parallelism across GPU 0 & GPU 1 with pre-allocated
    pinned host staging buffers (overlaps full-duplex QKV/Out exchange with ck.int8_attention)
  - Built-in single-block and full-50-block numerical parity check (1-GPU vs 2-GPU)
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import struct
import threading
import time
from pathlib import Path

import torch
import torch.nn.functional as F
import comfy_kitchen as ck

SDIT_MAGIC = b"SDIT0001"
STR_TO_DTYPE = {
    "F32": torch.float32,
    "F16": torch.float16,
    "BF16": torch.bfloat16,
    "U8": torch.uint8,
    "I8": torch.int8,
    "F8_E4M3": torch.float8_e4m3fn,
}


class SditSlab:
    """Contiguous GPU DenseArena buffer owning all tensors of one slab (0 allocator fragmentation)."""

    def __init__(self, raw_bytes: bytes, entries: list[dict], device: torch.device):
        # Single contiguous device allocation for the entire slab
        buf_cpu = torch.frombuffer(bytearray(raw_bytes), dtype=torch.uint8)
        self.arena = buf_cpu.to(device=device, non_blocking=False)
        self.tensors: dict[str, torch.Tensor] = {}
        for e in entries:
            off = e["offset_in_slab"]
            nb = e["nbytes"]
            dt = STR_TO_DTYPE[e["dtype"]]
            sh = tuple(e["shape"])
            view = self.arena[off:off + nb].view(dt)
            self.tensors[e["name"]] = view.reshape(sh) if sh else view.reshape(())


class SditH3Model:
    """Loads `.sdit` v1 MiniMax H3 NVFP4 blocks onto a single GPU."""

    def __init__(self, sdit_path: Path, device: torch.device, max_blocks: int | None = None):
        self.device = device
        with open(sdit_path, "rb") as f:
            hdr = f.read(64)
            magic, ver, arch, num_blocks, flags, meta_off, meta_len, data_off, total_bytes, _ = struct.unpack(
                "<8sIIIIQQQQQ", hdr
            )
            assert magic == SDIT_MAGIC and ver == 1, f"Invalid .sdit header: {magic} v{ver}"
            f.seek(meta_off)
            self.manifest = json.loads(f.read(meta_len).decode("utf-8"))
            self.num_blocks = min(num_blocks, max_blocks) if max_blocks else num_blocks
            self.hidden = self.manifest["hidden_dim"]
            self.heads = self.manifest["attn_heads"]
            self.head_dim = self.manifest["head_dim"]
            self.inner = self.heads * self.head_dim
            self.ffn = self.manifest["ffn_dim"]
            self.eps = 1e-5

            slabs = self.manifest["slabs"]
            # Keep global slab (token_refiner / embedders / final_layer ~1.6 GB) on CPU during 50-block DiT loop
            gm = slabs["global"]
            f.seek(data_off + gm["offset"])
            self.global_slab = SditSlab(f.read(gm["size"]), gm["tensors"], torch.device("cpu"))

            # Load per-block slabs contiguously into GPU DenseArena (~10.9 GB for 50 blocks)
            self.blocks: list[dict[str, torch.Tensor]] = []
            self._block_slabs: list[SditSlab] = []
            for bi in range(self.num_blocks):
                bm = slabs[f"block.{bi}"]
                f.seek(data_off + bm["offset"])
                slab = SditSlab(f.read(bm["size"]), bm["tensors"], device)
                self._block_slabs.append(slab)
                pfx = f"blocks.{bi}."
                b = {k[len(pfx):]: v for k, v in slab.tensors.items()}
                self.blocks.append(b)

        # Optional per-block per-linear static input_scale cache (populated via calibrate)
        self.static_scales: dict[tuple[int, str], torch.Tensor] = {}

    def nvfp4_linear(self, x: torch.Tensor, b: dict[str, torch.Tensor], name: str, bi: int,
                     use_static_scale: bool = False, record_scale: bool = False) -> torch.Tensor:
        w = b[f"{name}.weight"]
        w_bs = b[f"{name}.weight_scale"]
        w_s2 = b[f"{name}.weight_scale_2"]

        key = (bi, name)
        if use_static_scale and key in self.static_scales:
            s_x = self.static_scales[key]
        else:
            s_x = (x.abs().amax() / (448.0 * 6.0)).to(torch.float32).clamp(min=1e-12)
            if record_scale:
                self.static_scales[key] = s_x.detach().clone()

        qx, x_bs = ck.quantize_nvfp4(x, s_x, pad_16x=True)
        return ck.scaled_mm_nvfp4(qx, w, s_x, w_s2, x_bs, w_bs, out_dtype=x.dtype)[:x.shape[0]]

    def adaln_mod(self, b: dict[str, torch.Tensor], t_emb: torch.Tensor):
        # Curve-form pruned H3: apply_silu=False, fp32 linear (tiny [2, 8] -> [2, 96768])
        w = b["adaln_proj.linear.weight"].float()
        bias = b["adaln_proj.linear.bias"].float()
        x = F.linear(t_emb, w, bias)
        x = x.view(x.shape[0] * 3, 6 * self.hidden)
        return x.chunk(6, dim=-1)

    @staticmethod
    def mod_scale_shift(h: torch.Tensor, shift: torch.Tensor, scale: torch.Tensor, segs: list[tuple[int, int, int]]):
        for a, b, row in segs:
            h[a:b].mul_(1.0 + scale[row].to(h.dtype)).add_(shift[row].to(h.dtype))
        return h

    @staticmethod
    def mod_gate(x: torch.Tensor, gate: torch.Tensor, other: torch.Tensor, segs: list[tuple[int, int, int]]):
        for a, b, row in segs:
            x[a:b].addcmul_(other[a:b], gate[row].to(x.dtype))
        return x

    def run_mlp(self, h: torch.Tensor, b: dict[str, torch.Tensor], bi: int,
                use_static: bool = False, record_scale: bool = False) -> torch.Tensor:
        # Chunk at 8192 tokens (matching ComfyUI MLP_CHUNK_TOKENS) to cap peak VRAM
        if h.shape[0] <= 8192:
            fc1 = self.nvfp4_linear(h, b, "mlp.fc1", bi, use_static, record_scale)
            a, g = fc1.chunk(2, dim=-1)
            act = F.silu(a) * g
            return self.nvfp4_linear(act, b, "mlp.fc2", bi, use_static, record_scale)
        for hs in h.tensor_split(2):
            fc1 = self.nvfp4_linear(hs, b, "mlp.fc1", bi, use_static, record_scale)
            a, g = fc1.chunk(2, dim=-1)
            act = F.silu(a) * g
            del fc1, a, g
            hs.copy_(self.nvfp4_linear(act, b, "mlp.fc2", bi, use_static, record_scale))
            del act
        return h

    def forward_block_1gpu(self, x: torch.Tensor, t_emb: torch.Tensor, segs: list[tuple[int, int, int]],
                           rope_freqs: torch.Tensor, bi: int,
                           use_static: bool = False, record_scale: bool = False,
                           attn_mode: str = "int8", sol_topk: float = 0.20, sol_spark: bool = False) -> torch.Tensor:
        b = self.blocks[bi]
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = self.adaln_mod(b, t_emb)

        # Norm1 + AdaLN + QKV
        h = F.rms_norm(x, (self.hidden,), b["norm1.weight"], self.eps)
        h = self.mod_scale_shift(h, shift_msa, scale_msa, segs)
        qkv = self.nvfp4_linear(h, b, "attn.qkv_proj", bi, use_static, record_scale)
        del h
        s = x.shape[0]
        q, k, v = qkv.split(self.inner, dim=-1)
        q = q.view(1, s, self.heads, self.head_dim)
        k = k.view(1, s, self.heads, self.head_dim)
        v = v.view(1, s, self.heads, self.head_dim)

        rot = rope_freqs.shape[-3] * 2
        ck.rms_rope_split_half_(q, k, rope_freqs, b["attn.q_norm.weight"], b["attn.k_norm.weight"],
                                epsilon=self.eps, rot_dim=rot)
        if attn_mode == "sol":
            # Native (B, T, H, D) layout; free qkv before sol_attn and chunk heads (28+28) to keep workspace ~450 MB
            qc, kc, vc = q.contiguous(), k.contiguous(), v.contiguous()
            del qkv, q, k, v
            kw = dict(topk_ratio=sol_topk, sink_blocks=[0, 8], sink_q=[0, 8])
            if sol_spark:
                kw["key_order_from"] = 512
            attn_out = torch.empty((1, s, self.heads, self.head_dim), dtype=qc.dtype, device=qc.device)
            hh = self.heads // 2
            attn_out[:, :, :hh] = ck.sol_attn(qc[:, :, :hh].contiguous(), kc[:, :, :hh].contiguous(), vc[:, :, :hh].contiguous(), **kw)
            attn_out[:, :, hh:] = ck.sol_attn(qc[:, :, hh:].contiguous(), kc[:, :, hh:].contiguous(), vc[:, :, hh:].contiguous(), **kw)
            del qc, kc, vc
            attn_out = attn_out[0].reshape(s, self.inner)
        else:
            # ck.int8_attention expects [B, H, S, D]
            q_h = q[0].transpose(0, 1).unsqueeze(0).contiguous()
            k_h = k[0].transpose(0, 1).unsqueeze(0).contiguous()
            v_h = v[0].transpose(0, 1).unsqueeze(0).contiguous()
            del qkv, q, k, v
            attn_out = ck.int8_attention(q_h, k_h, v_h)
            del q_h, k_h, v_h
            attn_out = attn_out[0].transpose(0, 1).contiguous().view(s, self.inner)
        proj_out = self.nvfp4_linear(attn_out, b, "attn.out_proj", bi, use_static, record_scale)
        del attn_out
        x = self.mod_gate(x, gate_msa, proj_out, segs)
        del proj_out

        # Norm2 + AdaLN + MLP
        h = F.rms_norm(x, (self.hidden,), b["norm2.weight"], self.eps)
        h = self.mod_scale_shift(h, shift_mlp, scale_mlp, segs)
        mlp_out = self.run_mlp(h, b, bi, use_static, record_scale)
        return self.mod_gate(x, gate_mlp, mlp_out, segs)


class DualGpuUlyssesH3:
    """2× RTX 5070 Ti Pipelined-Ulysses Sequence Parallel H3 NVFP4 Engine.

    Splits sequence S -> (S0, S1) across GPU 0 and GPU 1:
      - All GEMMs, Norms, AdaLN, RoPE, SwiGLU run locally on S/2 tokens (2.0x speedup, 0 comm)
      - Attention splits H=56 heads -> GPU 0 runs heads [0..27], GPU 1 runs heads [28..55],
        pipelined in `num_chunks` (default 2: 14 heads/chunk) over pre-allocated pinned host RAM
        so full-duplex QKV/Out exchange overlaps behind ck.int8_attention!
    """

    def __init__(self, sdit_path: Path, seq_len: int, max_blocks: int | None = None,
                 num_chunks: int = 2, fp8_comm: bool = False):
        self.d0 = torch.device("cuda:0")
        self.d1 = torch.device("cuda:1")
        self.num_chunks = num_chunks
        self.fp8_comm = fp8_comm

        # Load models in parallel on both GPUs
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
            f0 = ex.submit(SditH3Model, sdit_path, self.d0, max_blocks)
            f1 = ex.submit(SditH3Model, sdit_path, self.d1, max_blocks)
            self.m0, self.m1 = f0.result(), f1.result()

        self.H = self.m0.heads
        self.H_half = self.H // 2
        self.D = self.m0.head_dim
        assert self.H_half % num_chunks == 0
        self.Hc = self.H_half // num_chunks

        self.seq_len = seq_len
        self.s0 = (seq_len + 1) // 2
        self.s1 = seq_len - self.s0

        # Dedicated compute + full-duplex D2H and H2D streams per GPU
        self.comp_s0 = torch.cuda.Stream(device=self.d0)
        self.d2h_s0 = torch.cuda.Stream(device=self.d0)
        self.h2d_s0 = torch.cuda.Stream(device=self.d0)
        self.comp_s1 = torch.cuda.Stream(device=self.d1)
        self.d2h_s1 = torch.cuda.Stream(device=self.d1)
        self.h2d_s1 = torch.cuda.Stream(device=self.d1)

        # Pre-allocated pinned host staging buffers for pipelined Ulysses exchange
        comm_dtype = torch.float8_e4m3fn if fp8_comm else torch.bfloat16
        self.comm_dtype = comm_dtype
        # QKV exchange: [num_chunks, 3, Hc, S_part, D]
        self.pin_qkv_0to1 = [torch.empty((3, self.Hc, self.s0, self.D), dtype=comm_dtype, pin_memory=True) for _ in range(num_chunks)]
        self.pin_qkv_1to0 = [torch.empty((3, self.Hc, self.s1, self.D), dtype=comm_dtype, pin_memory=True) for _ in range(num_chunks)]
        # Per-chunk pinned FP8 scales (eliminates .item() default-stream GPU sync stalls!)
        self.pin_qkv_scale_0to1 = [torch.empty((3,), dtype=torch.float32, pin_memory=True) for _ in range(num_chunks)]
        self.pin_qkv_scale_1to0 = [torch.empty((3,), dtype=torch.float32, pin_memory=True) for _ in range(num_chunks)]
        # Output exchange: [num_chunks, Hc, S_part, D]
        self.pin_out_0to1 = [torch.empty((self.Hc, self.s1, self.D), dtype=comm_dtype, pin_memory=True) for _ in range(num_chunks)]
        self.pin_out_1to0 = [torch.empty((self.Hc, self.s0, self.D), dtype=comm_dtype, pin_memory=True) for _ in range(num_chunks)]
        self.pin_out_scale_0to1 = [torch.empty((1,), dtype=torch.float32, pin_memory=True) for _ in range(num_chunks)]
        self.pin_out_scale_1to0 = [torch.empty((1,), dtype=torch.float32, pin_memory=True) for _ in range(num_chunks)]

        # Pre-allocated contiguous GPU staging buffers:
        #   - num_chunks send buffers (203 MB total in FP8) so comp_s NEVER stalls waiting on d2h_s!
        #   - double-buffered (nbuf=2) receive/assemble buffers to keep peak VRAM < 14.5 GB
        self.nbuf = min(2, num_chunks)
        self.gpu0_qkv_full = [torch.empty((3, self.Hc, self.seq_len, self.D), dtype=torch.bfloat16, device=self.d0) for _ in range(self.nbuf)]
        self.gpu1_qkv_full = [torch.empty((3, self.Hc, self.seq_len, self.D), dtype=torch.bfloat16, device=self.d1) for _ in range(self.nbuf)]
        self.gpu0_qkv_recv = [torch.empty((3, self.Hc, self.s1, self.D), dtype=comm_dtype, device=self.d0) for _ in range(self.nbuf)]
        self.gpu1_qkv_recv = [torch.empty((3, self.Hc, self.s0, self.D), dtype=comm_dtype, device=self.d1) for _ in range(self.nbuf)]
        self.gpu0_qkv_send = [torch.empty((3, self.Hc, self.s0, self.D), dtype=comm_dtype, device=self.d0) for _ in range(num_chunks)]
        self.gpu1_qkv_send = [torch.empty((3, self.Hc, self.s1, self.D), dtype=comm_dtype, device=self.d1) for _ in range(num_chunks)]
        self.gpu0_qkv_scale_gpu = [torch.empty((3,), dtype=torch.float32, device=self.d0) for _ in range(num_chunks)]
        self.gpu1_qkv_scale_gpu = [torch.empty((3,), dtype=torch.float32, device=self.d1) for _ in range(num_chunks)]
        self.gpu0_out_recv = [torch.empty((self.Hc, self.s0, self.D), dtype=comm_dtype, device=self.d0) for _ in range(num_chunks)]
        self.gpu1_out_recv = [torch.empty((self.Hc, self.s1, self.D), dtype=comm_dtype, device=self.d1) for _ in range(num_chunks)]
        self.gpu0_out_send = [torch.empty((self.Hc, self.s1, self.D), dtype=comm_dtype, device=self.d0) for _ in range(num_chunks)]
        self.gpu1_out_send = [torch.empty((self.Hc, self.s0, self.D), dtype=comm_dtype, device=self.d1) for _ in range(num_chunks)]
        self.gpu0_out_scale_gpu = [torch.empty((1,), dtype=torch.float32, device=self.d0) for _ in range(num_chunks)]
        self.gpu1_out_scale_gpu = [torch.empty((1,), dtype=torch.float32, device=self.d1) for _ in range(num_chunks)]

        self._pool = concurrent.futures.ThreadPoolExecutor(max_workers=2)

    @staticmethod
    def slice_segments(segs: list[tuple[int, int, int]], start: int, end: int) -> list[tuple[int, int, int]]:
        out = []
        for a, b, row in segs:
            la = max(a, start)
            lb = min(b, end)
            if la < lb:
                out.append((la - start, lb - start, row))
        return out

    def forward_blocks(self, x_full_gpu0: torch.Tensor, t_emb_0: torch.Tensor,
                       segs: list[tuple[int, int, int]], rope_0: torch.Tensor,
                       use_static: bool = False, record_scale: bool = False,
                       profile_timing: bool = False) -> torch.Tensor:
        s0, s1 = self.s0, self.s1
        segs0 = self.slice_segments(segs, 0, s0)
        segs1 = self.slice_segments(segs, s0, self.seq_len)

        # Scatter input x (accept CPU or GPU tensor so GPU0 doesn't hold a redundant full copy!)
        x0 = x_full_gpu0[:s0].to(self.d0, non_blocking=False).contiguous()
        x1 = x_full_gpu0[s0:].to(self.d1, non_blocking=False).contiguous()
        t_emb_0 = t_emb_0.to(self.d0)
        t_emb_1 = t_emb_0.to(self.d1)
        rope0 = rope_0[:, :s0].to(self.d0).contiguous()
        rope1 = rope_0[:, s0:].to(self.d1).contiguous()

        rot = rope0.shape[-3] * 2
        H, Hh, Hc, D = self.H, self.H_half, self.Hc, self.D

        bar_qkv_d2h = threading.Barrier(2)
        bar_out_d2h = threading.Barrier(2)
        timings = [{}, {}]

        def worker(rank: int):
            nonlocal x0, x1
            dev = self.d0 if rank == 0 else self.d1
            m = self.m0 if rank == 0 else self.m1
            comp_s = self.comp_s0 if rank == 0 else self.comp_s1
            d2h_s = self.d2h_s0 if rank == 0 else self.d2h_s1
            h2d_s = self.h2d_s0 if rank == 0 else self.h2d_s1
            x = x0 if rank == 0 else x1
            t_emb = t_emb_0 if rank == 0 else t_emb_1
            lsegs = segs0 if rank == 0 else segs1
            lrope = rope0 if rank == 0 else rope1
            s_loc = s0 if rank == 0 else s1

            pin_send_qkv = self.pin_qkv_0to1 if rank == 0 else self.pin_qkv_1to0
            pin_recv_qkv = self.pin_qkv_1to0 if rank == 0 else self.pin_qkv_0to1
            pin_sscale_qkv = self.pin_qkv_scale_0to1 if rank == 0 else self.pin_qkv_scale_1to0
            pin_rscale_qkv = self.pin_qkv_scale_1to0 if rank == 0 else self.pin_qkv_scale_0to1
            pin_send_out = self.pin_out_0to1 if rank == 0 else self.pin_out_1to0
            pin_recv_out = self.pin_out_1to0 if rank == 0 else self.pin_out_0to1
            pin_sscale_out = self.pin_out_scale_0to1 if rank == 0 else self.pin_out_scale_1to0
            pin_rscale_out = self.pin_out_scale_1to0 if rank == 0 else self.pin_out_scale_0to1

            gpu_qkv_full = self.gpu0_qkv_full if rank == 0 else self.gpu1_qkv_full
            gpu_qkv_recv = self.gpu0_qkv_recv if rank == 0 else self.gpu1_qkv_recv
            gpu_qkv_send = self.gpu0_qkv_send if rank == 0 else self.gpu1_qkv_send
            gpu_qkv_scale = self.gpu0_qkv_scale_gpu if rank == 0 else self.gpu1_qkv_scale_gpu
            gpu_out_recv = self.gpu0_out_recv if rank == 0 else self.gpu1_out_recv
            gpu_out_send = self.gpu0_out_send if rank == 0 else self.gpu1_out_send
            gpu_out_scale = self.gpu0_out_scale_gpu if rank == 0 else self.gpu1_out_scale_gpu

            own_h0 = 0 if rank == 0 else Hh
            send_h0 = Hh if rank == 0 else 0

            torch.cuda.set_device(dev)
            acc_t = {"qkv": 0.0, "comm_qkv_wait": 0.0, "attn_loop": 0.0, "comm_out_wait": 0.0, "mlp": 0.0}

            for bi in range(m.num_blocks):
                b = m.blocks[bi]
                t_b0 = time.perf_counter()
                with torch.cuda.stream(comp_s):
                    shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = m.adaln_mod(b, t_emb)
                    h = F.rms_norm(x, (m.hidden,), b["norm1.weight"], m.eps)
                    h = m.mod_scale_shift(h, shift_msa, scale_msa, lsegs)
                    qkv = m.nvfp4_linear(h, b, "attn.qkv_proj", bi, use_static, record_scale)
                    del h
                    q, k, v = qkv.split(m.inner, dim=-1)
                    q = q.view(1, s_loc, H, D)
                    k = k.view(1, s_loc, H, D)
                    v = v.view(s_loc, H, D)
                    ck.rms_rope_split_half_(q, k, lrope, b["attn.q_norm.weight"], b["attn.k_norm.weight"],
                                            epsilon=m.eps, rot_dim=rot)
                    qh = q[0].transpose(0, 1).contiguous()
                    kh = k[0].transpose(0, 1).contiguous()
                    vh = v.transpose(0, 1).contiguous()
                    del qkv, q, k, v
                    attn_local = torch.empty((H, s_loc, D), dtype=torch.bfloat16, device=dev)

                # Pack ALL num_chunks peer QKV buffers on comp_s WITHOUT ever stalling on d2h_s!
                ev_qkv_d2h = []
                for c in range(self.num_chunks):
                    hs = send_h0 + c * Hc
                    he = hs + Hc
                    with torch.cuda.stream(comp_s):
                        buf = gpu_qkv_send[c]
                        if self.fp8_comm:
                            sq = qh[hs:he].abs().amax().clamp(min=1e-6) / 400.0
                            sk = kh[hs:he].abs().amax().clamp(min=1e-6) / 400.0
                            sv = vh[hs:he].abs().amax().clamp(min=1e-6) / 400.0
                            buf[0].copy_((qh[hs:he] / sq).to(torch.float8_e4m3fn))
                            buf[1].copy_((kh[hs:he] / sk).to(torch.float8_e4m3fn))
                            buf[2].copy_((vh[hs:he] / sv).to(torch.float8_e4m3fn))
                            gpu_qkv_scale[c][0] = sq
                            gpu_qkv_scale[c][1] = sk
                            gpu_qkv_scale[c][2] = sv
                        else:
                            buf[0].copy_(qh[hs:he])
                            buf[1].copy_(kh[hs:he])
                            buf[2].copy_(vh[hs:he])
                        ev_pack = comp_s.record_event()
                    d2h_s.wait_event(ev_pack)
                    with torch.cuda.stream(d2h_s):
                        pin_send_qkv[c].copy_(buf, non_blocking=True)
                        if self.fp8_comm:
                            pin_sscale_qkv[c].copy_(gpu_qkv_scale[c], non_blocking=True)
                        ev_qkv_d2h.append(d2h_s.record_event())

                if profile_timing:
                    comp_s.synchronize()
                    acc_t["qkv"] += time.perf_counter() - t_b0

                t_a0 = time.perf_counter()
                ev_out_d2h = []
                ev_buf_free = [None] * self.nbuf

                # Phase 1: Queue ALL QKV H2D + Attn + Out D2H without EVER waiting on attention completion!
                # GPU comp_s gets a continuous back-to-back queue of all num_chunks attention kernels!
                for c in range(self.num_chunks):
                    slot = c % self.nbuf
                    ho = own_h0 + c * Hc
                    heo = ho + Hc

                    tw0 = time.perf_counter()
                    ev_qkv_d2h[c].synchronize()
                    bar_qkv_d2h.wait()
                    acc_t["comm_qkv_wait"] += time.perf_counter() - tw0

                    if ev_buf_free[slot] is not None:
                        h2d_s.wait_event(ev_buf_free[slot])
                    with torch.cuda.stream(h2d_s):
                        gpu_qkv_recv[slot].copy_(pin_recv_qkv[c], non_blocking=True)
                        ev_h2d_done = h2d_s.record_event()

                    comp_s.wait_event(ev_h2d_done)
                    with torch.cuda.stream(comp_s):
                        full = gpu_qkv_full[slot]
                        if self.fp8_comm:
                            rsq = float(pin_rscale_qkv[c][0])
                            rsk = float(pin_rscale_qkv[c][1])
                            rsv = float(pin_rscale_qkv[c][2])
                            r0 = gpu_qkv_recv[slot][0].to(torch.bfloat16).mul_(rsq)
                            r1 = gpu_qkv_recv[slot][1].to(torch.bfloat16).mul_(rsk)
                            r2 = gpu_qkv_recv[slot][2].to(torch.bfloat16).mul_(rsv)
                            if rank == 0:
                                full[0, :, :s0].copy_(qh[ho:heo]); full[0, :, s0:].copy_(r0)
                                full[1, :, :s0].copy_(kh[ho:heo]); full[1, :, s0:].copy_(r1)
                                full[2, :, :s0].copy_(vh[ho:heo]); full[2, :, s0:].copy_(r2)
                            else:
                                full[0, :, :s0].copy_(r0); full[0, :, s0:].copy_(qh[ho:heo])
                                full[1, :, :s0].copy_(r1); full[1, :, s0:].copy_(kh[ho:heo])
                                full[2, :, :s0].copy_(r2); full[2, :, s0:].copy_(vh[ho:heo])
                            del r0, r1, r2
                        else:
                            recv = gpu_qkv_recv[slot]
                            if rank == 0:
                                full[0, :, :s0].copy_(qh[ho:heo])
                                full[1, :, :s0].copy_(kh[ho:heo])
                                full[2, :, :s0].copy_(vh[ho:heo])
                                full[:, :, s0:].copy_(recv)
                            else:
                                full[:, :, :s0].copy_(recv)
                                full[0, :, s0:].copy_(qh[ho:heo])
                                full[1, :, s0:].copy_(kh[ho:heo])
                                full[2, :, s0:].copy_(vh[ho:heo])
                        ev_buf_free[slot] = comp_s.record_event()

                        oc = ck.int8_attention(full[0].unsqueeze(0), full[1].unsqueeze(0), full[2].unsqueeze(0))[0]
                        obuf = gpu_out_send[c]
                        if rank == 0:
                            attn_local[ho:heo].copy_(oc[:, :s0])
                            peer_src = oc[:, s0:]
                        else:
                            attn_local[ho:heo].copy_(oc[:, s0:])
                            peer_src = oc[:, :s0]
                        if self.fp8_comm:
                            so = peer_src.abs().amax().clamp(min=1e-6) / 400.0
                            obuf.copy_((peer_src / so).to(torch.float8_e4m3fn))
                            gpu_out_scale[c][0] = so
                        else:
                            obuf.copy_(peer_src)
                        del oc
                        ev_oc_ready = comp_s.record_event()

                    d2h_s.wait_event(ev_oc_ready)
                    with torch.cuda.stream(d2h_s):
                        pin_send_out[c].copy_(obuf, non_blocking=True)
                        if self.fp8_comm:
                            pin_sscale_out[c].copy_(gpu_out_scale[c], non_blocking=True)
                        ev_out_d2h.append(d2h_s.record_event())

                acc_t["attn_loop"] += time.perf_counter() - t_a0

                # Phase 2: While comp_s executes the queued attention chunks, receive Out chunks into
                # dedicated gpu_out_recv[0..C-1] on h2d_s, then scatter ALL at once before out_proj!
                t_ow0 = time.perf_counter()
                ev_out_h2d = []
                for c in range(self.num_chunks):
                    ev_out_d2h[c].synchronize()
                    bar_out_d2h.wait()
                    with torch.cuda.stream(h2d_s):
                        gpu_out_recv[c].copy_(pin_recv_out[c], non_blocking=True)
                        ev_out_h2d.append(h2d_s.record_event())

                for c in range(self.num_chunks):
                    hs = send_h0 + c * Hc
                    comp_s.wait_event(ev_out_h2d[c])
                    with torch.cuda.stream(comp_s):
                        if self.fp8_comm:
                            so_val = float(pin_rscale_out[c][0])
                            attn_local[hs:hs + Hc].copy_(gpu_out_recv[c].to(torch.bfloat16).mul_(so_val))
                        else:
                            attn_local[hs:hs + Hc].copy_(gpu_out_recv[c])
                acc_t["comm_out_wait"] += time.perf_counter() - t_ow0

                t_m0 = time.perf_counter()
                with torch.cuda.stream(comp_s):
                    del qh, kh, vh
                    attn_flat = attn_local.transpose(0, 1).contiguous().view(s_loc, m.inner)
                    del attn_local
                    proj_out = m.nvfp4_linear(attn_flat, b, "attn.out_proj", bi, use_static, record_scale)
                    del attn_flat
                    x = m.mod_gate(x, gate_msa, proj_out, lsegs)
                    del proj_out

                    h = F.rms_norm(x, (m.hidden,), b["norm2.weight"], m.eps)
                    h = m.mod_scale_shift(h, shift_mlp, scale_mlp, lsegs)
                    mlp_out = m.run_mlp(h, b, bi, use_static, record_scale)
                    x = m.mod_gate(x, gate_mlp, mlp_out, lsegs)
                if profile_timing:
                    comp_s.synchronize()
                    acc_t["mlp"] += time.perf_counter() - t_m0

            comp_s.synchronize()
            d2h_s.synchronize()
            h2d_s.synchronize()
            timings[rank] = acc_t
            if rank == 0:
                x0 = x
            else:
                x1 = x

        f0 = self._pool.submit(worker, 0)
        f1 = self._pool.submit(worker, 1)
        f0.result()
        f1.result()

        if profile_timing:
            for r in (0, 1):
                t = timings[r]
                print(f"    [rank {r} timing] qkv={t['qkv']:.2f}s  qkv_wait={t['comm_qkv_wait']:.2f}s  "
                      f"attn_loop={t['attn_loop']:.2f}s  out_wait={t['comm_out_wait']:.2f}s  mlp={t['mlp']:.2f}s  "
                      f"peak_vram={torch.cuda.max_memory_allocated(r)/1e9:.2f} GB")

        out = torch.empty((self.seq_len, self.m0.hidden), dtype=torch.bfloat16, device="cpu")
        out[:s0].copy_(x0.cpu())
        out[s0:].copy_(x1.cpu())
        return out


def make_synthetic_h3_inputs(seq_len: int, device: torch.device, global_tensors: dict[str, torch.Tensor] | None = None,
                             hidden: int = 5376, seed: int = 42):
    gen = torch.Generator(device="cpu").manual_seed(seed)
    x = (torch.randn((seq_len, hidden), generator=gen, dtype=torch.float32) * 0.5).to(device=device, dtype=torch.bfloat16)
    if global_tensors and "adaln_t_table" in global_tensors:
        tbl = global_tensors["adaln_t_table"].float()
        t_emb = torch.stack([tbl[500], tbl[500]], dim=0).to(device)
    else:
        t_emb = (torch.randn((2, 8), generator=gen, dtype=torch.float32) * 0.1).to(device)
    # Realistic 3-segment layout: text (41), audio (414), video (rest)
    segs = [(0, 41, 1), (41, 455, 5), (455, seq_len, 0)]
    # Synthetic split-half rope rotation table [1, S, 1, 48, 2, 2]
    ang = torch.randn((seq_len, 48), generator=gen, dtype=torch.float32) * 0.1
    c, s = torch.cos(ang), torch.sin(ang)
    rope = torch.stack([c, -s, s, c], dim=-1).reshape(1, seq_len, 1, 48, 2, 2).to(device=device, dtype=torch.bfloat16)
    return x, t_emb, segs, rope


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sdit", default=r"D:\ai\video\sdit\h3_fl2va_turbo4_nvfp4.sdit")
    ap.add_argument("--seq-len", type=int, default=37751, help="37751 = H3 1344x768 124f packed tokens")
    ap.add_argument("--blocks", type=int, default=50)
    ap.add_argument("--chunks", type=int, default=2)
    ap.add_argument("--fp8-comm", action="store_true")
    ap.add_argument("--attn", choices=["int8", "sol"], default="int8")
    ap.add_argument("--sol-topk", type=float, default=0.20)
    ap.add_argument("--sol-spark", action="store_true")
    ap.add_argument("--parity-blocks", type=int, default=4, help="Run 1-GPU vs 2-GPU numerical parity on N blocks first")
    ap.add_argument("--bench-1gpu", action="store_true")
    ap.add_argument("--bench-2gpu", action="store_true")
    args = ap.parse_args()

    sdit = Path(args.sdit)
    d0 = torch.device("cuda:0")

    if args.parity_blocks > 0:
        print(f"=== Numerical Parity Check ({args.parity_blocks} blocks, seq_len={args.seq_len}, fp8_comm={args.fp8_comm}) ===")
        # 1-GPU reference (record shared static scales so 1-GPU vs 2-GPU use identical quant scales!)
        m1 = SditH3Model(sdit, d0, max_blocks=args.parity_blocks)
        x, t_emb, segs, rope = make_synthetic_h3_inputs(args.seq_len, d0, m1.global_slab.tensors)
        y1 = x.clone()
        for bi in range(args.parity_blocks):
            y1 = m1.forward_block_1gpu(y1, t_emb, segs, rope, bi, use_static=False, record_scale=True)
        torch.cuda.synchronize(d0)
        y1_cpu = y1.float().cpu()
        shared_scales = {k: v.cpu() for k, v in m1.static_scales.items()}
        del m1, y1
        torch.cuda.empty_cache()

        # 2-GPU Ulysses with identical shared static scales (tests exact attention/comm parity)
        eng = DualGpuUlyssesH3(sdit, args.seq_len, max_blocks=args.parity_blocks, num_chunks=args.chunks, fp8_comm=args.fp8_comm)
        eng.m0.static_scales = {k: v.to(eng.d0) for k, v in shared_scales.items()}
        eng.m1.static_scales = {k: v.to(eng.d1) for k, v in shared_scales.items()}
        y2_exact = eng.forward_blocks(x.clone(), t_emb, segs, rope, use_static=True).float().cpu()
        diff_e = (y1_cpu - y2_exact).abs()
        rel_e = diff_e.norm() / y1_cpu.norm().clamp(min=1e-12)
        cos_e = F.cosine_similarity(y1_cpu.double().reshape(-1), y2_exact.double().reshape(-1), dim=0).item()
        print(f"  [shared scale] y_absmax={y1_cpu.abs().max().item():.3f} | max_abs={diff_e.max().item():.5f}, "
              f"mean_abs={diff_e.mean().item():.6f}, rel_l2={rel_e.item():.6f}, cos_sim={cos_e:.7f}")

        # 2-GPU Ulysses with independent per-GPU dynamic scales
        y2_dyn = eng.forward_blocks(x.clone(), t_emb, segs, rope, use_static=False).float().cpu()
        diff_d = (y1_cpu - y2_dyn).abs()
        rel_d = diff_d.norm() / y1_cpu.norm().clamp(min=1e-12)
        cos_d = F.cosine_similarity(y1_cpu.double().reshape(-1), y2_dyn.double().reshape(-1), dim=0).item()
        print(f"  [per-GPU dyn ] y_absmax={y1_cpu.abs().max().item():.3f} | max_abs={diff_d.max().item():.5f}, "
              f"mean_abs={diff_d.mean().item():.6f}, rel_l2={rel_d.item():.6f}, cos_sim={cos_d:.7f}")
        del eng, y1_cpu, y2_exact, y2_dyn
        torch.cuda.empty_cache()

    if args.bench_1gpu:
        print(f"\n=== 1-GPU Strata-DiT Benchmark ({args.blocks} blocks, seq_len={args.seq_len}) ===")
        t0 = time.perf_counter()
        m1 = SditH3Model(sdit, d0, max_blocks=args.blocks)
        torch.cuda.synchronize(d0)
        x, t_emb, segs, rope = make_synthetic_h3_inputs(args.seq_len, d0, m1.global_slab.tensors)
        print(f"  Load .sdit ({args.blocks} blocks) into DenseArena: {time.perf_counter()-t0:.2f}s | "
              f"VRAM alloc={torch.cuda.memory_allocated(d0)/1e9:.2f} GB")

        # Step 0: calibrate static scales + warmup
        t0 = time.perf_counter()
        y = x.clone()
        for bi in range(args.blocks):
            y = m1.forward_block_1gpu(y, t_emb, segs, rope, bi, use_static=False, record_scale=True,
                                      attn_mode=args.attn, sol_topk=args.sol_topk, sol_spark=args.sol_spark)
        torch.cuda.synchronize(d0)
        print(f"  1-GPU step 1 ({args.attn}, dynamic scale + calibrate): {time.perf_counter()-t0:.2f}s")

        # Step 1: warm with static scales (0 abs+amax!)
        t0 = time.perf_counter()
        y = x.clone()
        for bi in range(args.blocks):
            y = m1.forward_block_1gpu(y, t_emb, segs, rope, bi, use_static=True,
                                      attn_mode=args.attn, sol_topk=args.sol_topk, sol_spark=args.sol_spark)
        torch.cuda.synchronize(d0)
        print(f"  1-GPU step 2 ({args.attn}, static scale, warm):        {time.perf_counter()-t0:.2f}s")
        del m1, y
        torch.cuda.empty_cache()

    if args.bench_2gpu:
        print(f"\n=== 2-GPU Pipelined-Ulysses Strata-DiT Benchmark ({args.blocks} blocks, seq_len={args.seq_len}, chunks={args.chunks}, fp8_comm={args.fp8_comm}) ===")
        t0 = time.perf_counter()
        eng = DualGpuUlyssesH3(sdit, args.seq_len, max_blocks=args.blocks, num_chunks=args.chunks, fp8_comm=args.fp8_comm)
        torch.cuda.synchronize(0); torch.cuda.synchronize(1)
        # Keep initial input x/rope on CPU so GPU0 stays identical to GPU1 VRAM!
        x_cpu, t_emb_cpu, segs, rope_cpu = make_synthetic_h3_inputs(args.seq_len, torch.device("cpu"), eng.m0.global_slab.tensors)
        print(f"  Parallel load .sdit onto GPU0+GPU1: {time.perf_counter()-t0:.2f}s | "
              f"GPU0={torch.cuda.memory_allocated(0)/1e9:.2f} GB, GPU1={torch.cuda.memory_allocated(1)/1e9:.2f} GB")

        # Step 1: calibrate static scales + warmup
        torch.cuda.reset_peak_memory_stats(0); torch.cuda.reset_peak_memory_stats(1)
        t0 = time.perf_counter()
        _ = eng.forward_blocks(x_cpu, t_emb_cpu, segs, rope_cpu, use_static=False, record_scale=True)
        print(f"  2-GPU step 1 (dynamic scale + calibrate): {time.perf_counter()-t0:.2f}s")

        # Step 2 (no sync) & Step 3 (per-phase breakdown)
        t0 = time.perf_counter()
        _ = eng.forward_blocks(x_cpu, t_emb_cpu, segs, rope_cpu, use_static=True, profile_timing=False)
        print(f"  2-GPU step 2 (static scale, warm):        {time.perf_counter()-t0:.2f}s | "
              f"peak GPU0={torch.cuda.max_memory_allocated(0)/1e9:.2f} GB, GPU1={torch.cuda.max_memory_allocated(1)/1e9:.2f} GB")

        t0 = time.perf_counter()
        _ = eng.forward_blocks(x_cpu, t_emb_cpu, segs, rope_cpu, use_static=True, profile_timing=True)
        print(f"  2-GPU step 3 (with phase sync profile):   {time.perf_counter()-t0:.2f}s")


if __name__ == "__main__":
    main()
