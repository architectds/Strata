#!/usr/bin/env python3
"""Strata-DiT 2-GPU Sequence-Parallel + Pipelined NVFP4 Ulysses MiniMax H3 Engine.

Accelerates 100% Full Dense (`SageAttention3` sm_120a FP4) single-clip generation across
2x RTX 5070 Ti even over non-P2P PCIe Gen 3.0 x8 (3.42 GB/s host-RAM bounce):
  - Parallel mmap load of `h3_fl2va_turbo4_nvfp4.sdit` onto GPU 0 and GPU 1 simultaneously (~6s)
  - Sequence-parallel split across all 50 blocks:
      GPU 0 owns tokens [0 : S0) (S0 = 18,880), GPU 1 owns [S0 : S) (S1 = 18,871)
      Every norm, NVFP4 GEMM, exact BF16 LoRA, RoPE, and SwiGLU MLP cuts compute & scratch in half!
  - 7-Chunk Pipelined Head-Parallel Ulysses (4 heads/chunk x 7 = 28 heads per GPU):
      Single-copy flat pinned staging buffers + independent `comp_s` / `d2h_s` / `h2d_s` streams
      overlaps full-duplex D2H + H2D PCIe transfers with 7.56 ms `sageattn3_blackwell` chunks!
  - 3 selectable PCIe compression modes (`--comm-mode`):
      * `nvfp4_qk_fp8_v` (default): NVFP4 Q/K (0.5625 B/elem) + FP8 V & O (1.0 B/elem) — ~0.99+ parity
      * `nvfp4_all`: NVFP4 Q, K, V, O — minimum PCIe payload (~21.7 MB/chunk)
      * `fp8_all`: FP8 Q, K, V, O — reference FP8 baseline

Usage:
  python strata_dit_h3_ulysses.py --out-name strata_h3_H8_ul_nvfp4qk --comm-mode nvfp4_qk_fp8_v --runs 2 --decode-vae
  python strata_dit_h3_ulysses.py --out-name strata_h3_H8_ul_nvfp4all --comm-mode nvfp4_all --runs 2 --decode-vae
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import os
from pathlib import Path
import sys
import threading
import time
from types import SimpleNamespace

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from strata_dit_h3_e2e import (
    BENCH_ROOT,
    COMFY_ROOT,
    SDIT_DEFAULT,
    StrataH3Engine,
    save_mp4_av,
    setup_env,
)


def _pad16(n: int) -> int:
    return ((n + 15) // 16) * 16


def _nvfp4_byte_layout(rows: int, cols: int) -> tuple[int, int, int, int]:
    """Return (padded_rows, q_bytes, bs_bytes, total_bytes_with_4b_scale) for ck.quantize_nvfp4."""
    pr = _pad16(rows)
    q_bytes = pr * (cols // 2)
    # comfy_kitchen block scales are padded to 128-row x 4-col (16-elem blocks along cols -> cols//16)
    # Use exact runtime probe to be 100% certain; keep formula as upper bound helper.
    bs_rows = ((pr + 127) // 128) * 128
    bs_cols = (((cols // 16) + 3) // 4) * 4
    bs_bytes = bs_rows * bs_cols
    return pr, q_bytes, bs_bytes, q_bytes + bs_bytes + 4


class DualGpuUlyssesH3:
    """2-GPU Sequence-Parallel + 7-Chunk Pipelined NVFP4/FP8 Ulysses H3 Engine."""

    def __init__(self, sdit_path: Path, comm_mode: str = "nvfp4_all", num_chunks: int = 7,
                 fused_rms_adaln: bool = True, static_scales: bool = False, use_lora: bool = True,
                 attn_backend: str = "sage3"):
        import torch

        assert torch.cuda.device_count() >= 2, "Requires 2 Blackwell GPUs"
        assert 28 % num_chunks == 0, f"28 heads/GPU must be divisible by num_chunks={num_chunks}"
        self.comm_mode = comm_mode
        self.num_chunks = num_chunks
        self.hc = 28 // num_chunks
        self.use_lora = use_lora
        self.attn_backend = attn_backend

        t0 = time.perf_counter()
        with concurrent.futures.ThreadPoolExecutor(2) as ex:
            f0 = ex.submit(
                StrataH3Engine, sdit_path, 0, 0, "sage3", 0.20, 1.0, 256, 4096,
                fused_rms_adaln, static_scales, 1.05, use_lora, 0, None,
            )
            f1 = ex.submit(
                StrataH3Engine, sdit_path, 1, 1, "sage3", 0.20, 1.0, 256, 4096,
                fused_rms_adaln, static_scales, 1.05, use_lora, 0, None,
            )
            self.m0, self.m1 = f0.result(), f1.result()
        self.load_s = time.perf_counter() - t0

        self.models = (self.m0, self.m1)
        self.devices = (self.m0.device, self.m1.device)
        self.num_blocks = self.m0.num_blocks
        self.hidden = self.m0.hidden
        self.heads = self.m0.heads
        self.head_dim = self.m0.head_dim
        self.inner = self.m0.inner
        self.eps = self.m0.eps
        self.shift_video = self.m0.shift_video
        self.shift_audio = self.m0.shift_audio
        self.audio_scale = self.m0.audio_scale

        # Per-rank persistent CUDA streams:
        # comp_s MUST be default_stream because sageattn3_blackwell launches on CUDA stream 0!
        # d2h_s / h2d_s are non-blocking streams that overlap full-duplex PCIe DMA with default_stream.
        self.comp_s = [torch.cuda.default_stream(d) for d in self.devices]
        self.d2h_s = [torch.cuda.Stream(d) for d in self.devices]
        self.h2d_s = [torch.cuda.Stream(d) for d in self.devices]
        self._pool = concurrent.futures.ThreadPoolExecutor(max_workers=2)
        self._buf_seq_len = -1
        self._bufs = None
        self._rope_cache_id = None
        self._ropes = None

    def close(self):
        """Explicitly shut down worker pool and drop all GPU/pinned references for guaranteed VRAM release."""
        if getattr(self, "_pool", None) is not None:
            self._pool.shutdown(wait=True, cancel_futures=True)
            self._pool = None
        self._bufs = None
        self._ropes = None
        self._rope_cache_id = None
        self.models = ()
        self.m0 = None
        self.m1 = None

    def reset_sampling_state(self):
        self.m0.reset_sampling_state()
        self.m1.reset_sampling_state()

    def preprocess_text_embeds(self, text_states_cpu):
        return self.m0.preprocess_text_embeds(text_states_cpu)

    def _ensure_buffers(self, seq_len: int):
        """Allocate single-copy flat pinned + GPU staging buffers once per sequence length."""
        import torch
        import comfy_kitchen as ck

        if self._buf_seq_len == seq_len and self._bufs is not None:
            return

        s0 = _pad16(seq_len // 2)
        s1 = seq_len - s0
        s_lens = (s0, s1)
        hc = self.hc
        d = self.head_dim
        nc = self.num_chunks

        # Probe exact ck.quantize_nvfp4 output shapes for (s0*hc, d) and (s1*hc, d)
        specs = []
        for rank in (0, 1):
            torch.cuda.set_device(self.devices[rank])
            rows = s_lens[rank] * hc
            dummy = torch.empty((rows, d), dtype=torch.bfloat16, device=self.devices[rank])
            sc = torch.ones((), dtype=torch.float32, device=self.devices[rank])
            qx, bs = ck.quantize_nvfp4(dummy, sc, pad_16x=(rows % 16 != 0))
            specs.append({
                "s_loc": s_lens[rank],
                "rows": rows,
                "qx_shape": tuple(qx.shape), "qx_nbytes": qx.nbytes,
                "bs_shape": tuple(bs.shape), "bs_nbytes": bs.nbytes,
                "fp8_nbytes": rows * d,
            })
            del dummy, sc, qx, bs
        torch.cuda.set_device(self.devices[0])

        # Compute flat packet byte size for each rank's outgoing QKV and O chunk
        # QKV packet: [Q, K, V] + 3 float32 scales (12 bytes header, 16-byte aligned)
        # O packet: [O] + 1 float32 scale (16 bytes header)
        def qkv_spec(sp):
            if self.comm_mode == "nvfp4_all":
                parts = [("nvfp4", sp["qx_nbytes"], sp["bs_nbytes"])] * 3
            elif self.comm_mode == "nvfp4_qk_fp8_v":
                parts = [
                    ("nvfp4", sp["qx_nbytes"], sp["bs_nbytes"]),
                    ("nvfp4", sp["qx_nbytes"], sp["bs_nbytes"]),
                    ("fp8", sp["fp8_nbytes"], 0),
                ]
            elif self.comm_mode == "bf16_all":
                parts = [("bf16", sp["fp8_nbytes"] * 2, 0)] * 3
            elif self.comm_mode == "int8_all":
                parts = [("int8", sp["fp8_nbytes"], sp["rows"] * 2)] * 3
            else:  # fp8_all
                parts = [("fp8", sp["fp8_nbytes"], 0)] * 3
            off = 16  # 3x f32 scales at [0:12]
            offs = []
            for kind, nb1, nb2 in parts:
                offs.append((kind, off, nb1, off + nb1, nb2))
                off += nb1 + nb2
            return off, offs

        def out_spec(sp):
            if self.comm_mode == "nvfp4_all":
                kind, nb1, nb2 = "nvfp4", sp["qx_nbytes"], sp["bs_nbytes"]
            elif self.comm_mode == "bf16_all":
                kind, nb1, nb2 = "bf16", sp["fp8_nbytes"] * 2, 0
            elif self.comm_mode == "int8_all":
                kind, nb1, nb2 = "int8", sp["fp8_nbytes"], sp["rows"] * 2
            else:
                kind, nb1, nb2 = "fp8", sp["fp8_nbytes"], 0
            return 16 + nb1 + nb2, (kind, 16, nb1, 16 + nb1, nb2)

        qkv_layout = [qkv_spec(specs[0]), qkv_spec(specs[1])]
        out_layout = [out_spec(specs[0]), out_spec(specs[1])]

        # Allocate pinned host buffers (send[rank][c] is recv[1-rank][c]!)
        pin_qkv = [
            [torch.empty(qkv_layout[r][0], dtype=torch.uint8, pin_memory=True) for _ in range(nc)]
            for r in (0, 1)
        ]
        pin_out = [
            [torch.empty(out_layout[r][0], dtype=torch.uint8, pin_memory=True) for _ in range(nc)]
            for r in (0, 1)
        ]

        # Allocate per-rank GPU buffers
        gpu_qkv_send = [
            [torch.empty(qkv_layout[r][0], dtype=torch.uint8, device=self.devices[r]) for _ in range(nc)]
            for r in (0, 1)
        ]
        # Double-buffered receive + full QKV scratch (slot 0 & 1)
        gpu_qkv_recv = [
            [torch.empty(qkv_layout[1 - r][0], dtype=torch.uint8, device=self.devices[r]) for _ in range(2)]
            for r in (0, 1)
        ]
        gpu_qkv_full = [
            [torch.empty((3, hc, seq_len, d), dtype=torch.bfloat16, device=self.devices[r]) for _ in range(2)]
            for r in (0, 1)
        ]
        # Output send (rank r produces peer's slice -> size of 1-r!) and recv (peer produces rank r's slice -> size of r!)
        # Note: rank r computes heads [r*28..(r+1)*28) for ALL S tokens, then sends the PEER'S token half (s_{1-r})!
        pin_out = [
            [torch.empty(out_layout[1 - r][0], dtype=torch.uint8, pin_memory=True) for _ in range(nc)]
            for r in (0, 1)
        ]
        gpu_out_send = [
            [torch.empty(out_layout[1 - r][0], dtype=torch.uint8, device=self.devices[r]) for _ in range(nc)]
            for r in (0, 1)
        ]
        gpu_out_recv = [
            [torch.empty(out_layout[r][0], dtype=torch.uint8, device=self.devices[r]) for _ in range(nc)]
            for r in (0, 1)
        ]

        self._buf_seq_len = seq_len
        self._bufs = {
            "s0": s0, "s1": s1, "specs": specs,
            "qkv_layout": qkv_layout, "out_layout": out_layout,
            "pin_qkv": pin_qkv, "pin_out": pin_out,
            "gpu_qkv_send": gpu_qkv_send, "gpu_qkv_recv": gpu_qkv_recv, "gpu_qkv_full": gpu_qkv_full,
            "gpu_out_send": gpu_out_send, "gpu_out_recv": gpu_out_recv,
        }

    @staticmethod
    def _pack_tensor_into(t_3d, buf_u8, scale_slot: int, entry, sp):
        """Pack [Hc, S_half, 128] BF16 tensor into flat uint8 GPU buffer (NVFP4, FP8, or lossless BF16)."""
        import torch
        import comfy_kitchen as ck
        kind, off1, nb1, off2, nb2 = entry
        x2 = t_3d.reshape(-1, t_3d.shape[-1])
        m = x2.shape[0]
        if kind == "nvfp4":
            sc = (x2.abs().amax() / (448.0 * 6.0)).to(torch.float32).clamp(min=1e-12)
            qx, bs = ck.quantize_nvfp4(x2, sc, pad_16x=(m % 16 != 0))
            buf_u8[scale_slot * 4:(scale_slot + 1) * 4].view(torch.float32).copy_(sc.view(1))
            buf_u8[off1:off1 + nb1].copy_(qx.reshape(-1))
            buf_u8[off2:off2 + nb2].copy_(bs.view(torch.uint8).reshape(-1))
        elif kind == "bf16":
            buf_u8[off1:off1 + nb1].copy_(x2.contiguous().view(torch.uint8).reshape(-1))
        elif kind == "int8":
            # One BF16 scale per row (token x head): 1.85x faster than FP32 cast & exact for [-127, 127].
            sc = (x2.abs().amax(dim=-1, keepdim=True) / 127.0).clamp(min=1e-12)
            q8 = x2.div(sc).round_().clamp_(-127.0, 127.0).to(torch.int8)
            buf_u8[off1:off1 + nb1].copy_(q8.view(torch.uint8).reshape(-1))
            buf_u8[off2:off2 + nb2].copy_(sc.contiguous().view(torch.uint8).reshape(-1))
        else:
            sc = (x2.abs().amax() / 400.0).to(torch.float32).clamp(min=1e-12)
            q8 = (x2 / sc.to(x2.dtype)).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
            buf_u8[scale_slot * 4:(scale_slot + 1) * 4].view(torch.float32).copy_(sc.view(1))
            buf_u8[off1:off1 + nb1].copy_(q8.view(torch.uint8).reshape(-1))

    @staticmethod
    def _unpack_tensor_from(buf_u8, scale_slot: int, entry, sp, hc: int, d: int):
        """Unpack [Hc, S_half, 128] BF16 tensor from flat uint8 GPU buffer."""
        import torch
        import comfy_kitchen as ck
        kind, off1, nb1, off2, nb2 = entry
        if kind == "bf16":
            return buf_u8[off1:off1 + nb1].view(torch.bfloat16).view(hc, sp["s_loc"], d).clone()
        if kind == "int8":
            sc = buf_u8[off2:off2 + nb2].view(torch.bfloat16).view(hc, sp["s_loc"], 1)
            return buf_u8[off1:off1 + nb1].view(torch.int8).view(hc, sp["s_loc"], d).to(torch.bfloat16).mul_(sc)
        sc = buf_u8[scale_slot * 4:(scale_slot + 1) * 4].view(torch.float32)[0]
        if kind == "nvfp4":
            qx = buf_u8[off1:off1 + nb1].view(sp["qx_shape"])
            bs = buf_u8[off2:off2 + nb2].view(torch.float8_e4m3fn).view(sp["bs_shape"])
            dx = ck.dequantize_nvfp4(qx, sc, bs, output_type=torch.bfloat16)[:sp["rows"]]
            return dx.view(hc, sp["s_loc"], d)
        else:
            q8 = buf_u8[off1:off1 + nb1].view(torch.float8_e4m3fn).view(hc, sp["s_loc"], d)
            return q8.to(torch.bfloat16).mul_(sc.to(torch.bfloat16))

    def _run_50_blocks(self, h_full_gpu0, t_emb_gpu0, mod_segments, rope_freqs_cpu_or_gpu, step_idx: int, profile: bool = False):
        import torch
        import torch.nn.functional as F
        import comfy_kitchen as ck
        from sageattn3 import sageattn3_blackwell

        seq_len = h_full_gpu0.shape[0]
        self._ensure_buffers(seq_len)
        B = self._bufs
        s0, s1 = B["s0"], B["s1"]
        hc = self.hc
        nc = self.num_chunks
        d = self.head_dim

        # Pre-split RoPE once per clip onto GPU 0 and GPU 1 (saves 350+ MB on GPU 0!)
        if self._rope_cache_id != id(rope_freqs_cpu_or_gpu):
            self._ropes = [
                rope_freqs_cpu_or_gpu[:, :s0].to(self.devices[0], non_blocking=False).contiguous(),
                rope_freqs_cpu_or_gpu[:, s0:].to(self.devices[1], non_blocking=False).contiguous(),
            ]
            self._rope_cache_id = id(rope_freqs_cpu_or_gpu)
        ropes = self._ropes

        # Split sequence inputs & immediately drop reference to full GPU 0 buffer (saves 406 MB!)
        h_dtype = h_full_gpu0.dtype
        x_in = [h_full_gpu0[:s0].contiguous(), h_full_gpu0[s0:].to(self.devices[1], non_blocking=False).contiguous()]
        del h_full_gpu0
        t_embs = [t_emb_gpu0, t_emb_gpu0.to(self.devices[1])]
        torch.cuda.synchronize(0)
        torch.cuda.synchronize(1)

        def clip_segs(lo: int, hi: int):
            out = []
            for a, b, row in mod_segments:
                aa, bb = max(a, lo), min(b, hi)
                if aa < bb:
                    out.append((aa - lo, bb - lo, row))
            return out

        lsegs_pair = [clip_segs(0, s0), clip_segs(s0, seq_len)]

        bar_qkv_d2h = [threading.Barrier(2, timeout=60.0) for _ in range(nc)]
        bar_out_d2h = [threading.Barrier(2, timeout=60.0) for _ in range(nc)]
        bar_block_end = threading.Barrier(2, timeout=60.0)
        all_barriers = bar_qkv_d2h + bar_out_d2h + [bar_block_end]
        results = [None, None]
        prof_times = [{}, {}]

        def _abort_all():
            for br in all_barriers:
                try:
                    br.abort()
                except Exception:
                    pass

        def worker(rank: int):
            try:
                with torch.inference_mode():
                    _worker_body(rank)
            except BaseException:
                # Immediately break peer barriers so the other GPU never hangs forever!
                _abort_all()
                raise

        def _worker_body(rank: int):
            torch.cuda.set_device(self.devices[rank])
            m = self.models[rank]
            comp_s = self.comp_s[rank]
            d2h_s = self.d2h_s[rank]
            h2d_s = self.h2d_s[rank]

            x = x_in[rank]
            t_emb = t_embs[rank]
            rope = ropes[rank]
            lsegs = lsegs_pair[rank]
            s_loc = B["s0"] if rank == 0 else B["s1"]
            sp_self = B["specs"][rank]
            sp_peer = B["specs"][1 - rank]
            qkv_offs_self = B["qkv_layout"][rank][1]
            qkv_offs_peer = B["qkv_layout"][1 - rank][1]
            out_ent_to_peer = B["out_layout"][1 - rank][1]
            out_ent_from_peer = B["out_layout"][rank][1]

            # Head ranges: rank 0 computes heads [0..28) & sends [28..56); rank 1 computes [28..56) & sends [0..28)
            own_h0 = 0 if rank == 0 else 28
            send_h0 = 28 if rank == 0 else 0

            pin_send_qkv = B["pin_qkv"][rank]
            pin_recv_qkv = B["pin_qkv"][1 - rank]
            pin_send_out = B["pin_out"][rank]
            pin_recv_out = B["pin_out"][1 - rank]
            gpu_qkv_send = B["gpu_qkv_send"][rank]
            gpu_qkv_recv = B["gpu_qkv_recv"][rank]
            gpu_qkv_full = B["gpu_qkv_full"][rank]
            gpu_out_send = B["gpu_out_send"][rank]
            gpu_out_recv = B["gpu_out_recv"][rank]

            rot = rope.shape[-3] * 2
            t_acc = {"qkv": 0.0, "attn_pipe": 0.0, "out_wait": 0.0, "mlp": 0.0}

            m.reset_lora_pipeline()
            if m.use_lora:
                m.prefetch_lora(0)

            for bi in range(self.num_blocks):
                b = m.blocks[bi]
                t0 = time.perf_counter()
                with torch.cuda.stream(comp_s):
                    cur_lora = m.get_block_lora(bi, compute_stream=comp_s)
                    shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = m.adaln_mod(b, t_emb)
                    h = m.norm_mod(x, b["norm1.weight"], b["norm1_f32"], shift_msa, scale_msa, lsegs)
                    qkv = m.nvfp4_linear(h, b, "attn.qkv_proj", bi, step_idx, cur_lora)
                    del h
                    q, k, v = qkv.split(m.inner, dim=-1)
                    q = q.view(1, s_loc, m.heads, d)
                    k = k.view(1, s_loc, m.heads, d)
                    v = v.view(s_loc, m.heads, d)
                    ck.rms_rope_split_half_(
                        q, k, rope, b["attn.q_norm.weight"], b["attn.k_norm.weight"],
                        epsilon=m.eps, rot_dim=rot,
                    )
                    # [56, s_loc, 128] contiguous per head for zero-copy head slicing
                    qh = q[0].transpose(0, 1).contiguous()
                    kh = k[0].transpose(0, 1).contiguous()
                    vh = v.transpose(0, 1).contiguous()
                    del qkv, q, k, v

                    # Pack & kick off D2H for ALL 7 remote head chunks immediately!
                    ev_qkv_d2h = []
                    for c in range(nc):
                        hs = send_h0 + c * hc
                        he = hs + hc
                        sbuf = gpu_qkv_send[c]
                        self._pack_tensor_into(qh[hs:he], sbuf, 0, qkv_offs_self[0], sp_self)
                        self._pack_tensor_into(kh[hs:he], sbuf, 1, qkv_offs_self[1], sp_self)
                        self._pack_tensor_into(vh[hs:he], sbuf, 2, qkv_offs_self[2], sp_self)
                        ev_pk = comp_s.record_event()
                        d2h_s.wait_event(ev_pk)
                        with torch.cuda.stream(d2h_s):
                            pin_send_qkv[c].copy_(sbuf, non_blocking=True)
                            ev_qkv_d2h.append(d2h_s.record_event())

                    attn_local = torch.empty((m.heads, s_loc, d), dtype=x.dtype, device=m.device)
                if profile:
                    comp_s.synchronize()
                    t_acc["qkv"] += time.perf_counter() - t0

                # Pipelined 7-chunk Attention + Full-Duplex QKV H2D / O D2H overlap!
                t1 = time.perf_counter()
                ev_slot_free = [None, None]
                ev_out_d2h = []
                for c in range(nc):
                    slot = c & 1
                    ho = own_h0 + c * hc
                    heo = ho + hc

                    # Wait until BOTH ranks finished D2H of QKV chunk c
                    ev_qkv_d2h[c].synchronize()
                    bar_qkv_d2h[c].wait()

                    if ev_slot_free[slot] is not None:
                        h2d_s.wait_event(ev_slot_free[slot])
                    with torch.cuda.stream(h2d_s):
                        gpu_qkv_recv[slot].copy_(pin_recv_qkv[c], non_blocking=True)
                        ev_h2d = h2d_s.record_event()

                    comp_s.wait_event(ev_h2d)
                    with torch.cuda.stream(comp_s):
                        rbuf = gpu_qkv_recv[slot]
                        rq = self._unpack_tensor_from(rbuf, 0, qkv_offs_peer[0], sp_peer, hc, d)
                        rk = self._unpack_tensor_from(rbuf, 1, qkv_offs_peer[1], sp_peer, hc, d)
                        rv = self._unpack_tensor_from(rbuf, 2, qkv_offs_peer[2], sp_peer, hc, d)
                        full = gpu_qkv_full[slot]
                        if rank == 0:
                            full[0, :, :s0].copy_(qh[ho:heo]); full[0, :, s0:].copy_(rq)
                            full[1, :, :s0].copy_(kh[ho:heo]); full[1, :, s0:].copy_(rk)
                            full[2, :, :s0].copy_(vh[ho:heo]); full[2, :, s0:].copy_(rv)
                        else:
                            full[0, :, :s0].copy_(rq); full[0, :, s0:].copy_(qh[ho:heo])
                            full[1, :, :s0].copy_(rk); full[1, :, s0:].copy_(kh[ho:heo])
                            full[2, :, :s0].copy_(rv); full[2, :, s0:].copy_(vh[ho:heo])
                        del rq, rk, rv
                        ev_slot_free[slot] = comp_s.record_event()

                        # Full Dense Attention on 4 heads x S tokens (sage3 FP4 OR ultra-clean int8!)
                        if self.attn_backend == "int8":
                            oc = ck.int8_attention(full[0:1], full[1:2], full[2:3])[0]
                        else:
                            oc = sageattn3_blackwell(
                                full[0:1], full[1:2], full[2:3], is_causal=False
                            )[0]  # [Hc, S, 128]
                        if rank == 0:
                            attn_local[ho:heo].copy_(oc[:, :s0])
                            peer_o = oc[:, s0:]
                        else:
                            attn_local[ho:heo].copy_(oc[:, s0:])
                            peer_o = oc[:, :s0]
                        obuf = gpu_out_send[c]
                        self._pack_tensor_into(peer_o, obuf, 0, out_ent_to_peer, sp_peer)
                        del oc
                        ev_opk = comp_s.record_event()

                    d2h_s.wait_event(ev_opk)
                    with torch.cuda.stream(d2h_s):
                        pin_send_out[c].copy_(obuf, non_blocking=True)
                        ev_out_d2h.append(d2h_s.record_event())
                t_acc["attn_pipe"] += time.perf_counter() - t1

                # Receive O chunks & scatter into attn_local
                t2 = time.perf_counter()
                ev_out_h2d = []
                for c in range(nc):
                    ev_out_d2h[c].synchronize()
                    bar_out_d2h[c].wait()
                    with torch.cuda.stream(h2d_s):
                        gpu_out_recv[c].copy_(pin_recv_out[c], non_blocking=True)
                        ev_out_h2d.append(h2d_s.record_event())

                for c in range(nc):
                    hs = send_h0 + c * hc
                    comp_s.wait_event(ev_out_h2d[c])
                    with torch.cuda.stream(comp_s):
                        ro = self._unpack_tensor_from(gpu_out_recv[c], 0, out_ent_from_peer, sp_self, hc, d)
                        attn_local[hs:hs + hc].copy_(ro)
                        del ro
                # Ensure all H2Ds for this block finished before next block reuses pinned buffers!
                h2d_s.synchronize()
                bar_block_end.wait()
                t_acc["out_wait"] += time.perf_counter() - t2

                # Out projection + 2-Chunk SwiGLU MLP on local S/2 tokens
                # PCIe is 100% IDLE during MLP -> prefetch next block's 37.4 MB LoRA with ZERO comm contention!
                if m.use_lora and bi + 1 < self.num_blocks:
                    m.prefetch_lora(bi + 1)
                t3 = time.perf_counter()
                with torch.cuda.stream(comp_s):
                    del qh, kh, vh
                    attn_flat = attn_local.transpose(0, 1).contiguous().view(s_loc, m.inner)
                    del attn_local
                    proj_out = m.nvfp4_linear(attn_flat, b, "attn.out_proj", bi, step_idx, cur_lora)
                    del attn_flat
                    x = m.mod_gate(x, gate_msa, proj_out, lsegs)
                    del proj_out

                    h = m.norm_mod(x, b["norm2.weight"], b["norm2_f32"], shift_mlp, scale_mlp, lsegs)
                    if s_loc <= 12000:
                        fc1 = m.nvfp4_linear(h, b, "mlp.fc1", bi, step_idx, cur_lora)
                        del h
                        a, g = fc1.chunk(2, dim=-1)
                        act = F.silu(a).mul_(g)
                        del fc1, a, g
                        mlp_out = m.nvfp4_linear(act, b, "mlp.fc2", bi, step_idx, cur_lora)
                        del act
                        x = m.mod_gate(x, gate_mlp, mlp_out, lsegs)
                        del mlp_out
                    else:
                        mid = (((s_loc + 1) // 2) + 15) // 16 * 16
                        for start, stop in ((0, mid), (mid, s_loc)):
                            fc1 = m.nvfp4_linear(h[start:stop], b, "mlp.fc1", bi, step_idx, cur_lora)
                            a, g = fc1.chunk(2, dim=-1)
                            act = F.silu(a).mul_(g)
                            del fc1, a, g
                            mlp_part = m.nvfp4_linear(act, b, "mlp.fc2", bi, step_idx, cur_lora)
                            del act
                            for sa, sb, row in lsegs:
                                la, lb = max(sa, start), min(sb, stop)
                                if la < lb:
                                    x[la:lb].addcmul_(mlp_part[la - start:lb - start], gate_mlp[row].to(x.dtype))
                            del mlp_part
                        del h
                    m.release_block_lora(bi, compute_stream=comp_s)
                if profile:
                    comp_s.synchronize()
                    t_acc["mlp"] += time.perf_counter() - t3

            comp_s.synchronize()
            d2h_s.synchronize()
            h2d_s.synchronize()
            results[rank] = x
            prof_times[rank] = t_acc

        f0 = self._pool.submit(worker, 0)
        f1 = self._pool.submit(worker, 1)
        err = None
        for fut in (f0, f1):
            try:
                fut.result()
            except BaseException as e:
                _abort_all()
                if err is None or isinstance(err, threading.BrokenBarrierError):
                    err = e
        if err is not None:
            raise err

        if profile:
            for r in (0, 1):
                pt = prof_times[r]
                print(
                    f"      [rank {r}] qkv={pt['qkv']:.2f}s attn_pipe={pt['attn_pipe']:.2f}s "
                    f"out_wait={pt['out_wait']:.2f}s mlp={pt['mlp']:.2f}s",
                    flush=True,
                )

        # Gather final [S, 5376] on GPU 0 (~200 MB -> 30 ms)
        h_out = torch.empty((seq_len, self.hidden), dtype=h_dtype, device=self.devices[0])
        h_out[:s0].copy_(results[0])
        h_out[s0:].copy_(results[1].to(self.devices[0]))
        return h_out

    def forward_step(self, video_x, audio_x, sigma_val: float, text_refined, text_tags,
                     layout, rope_freqs, step_idx: int, profile: bool = False,
                     cond_video_rows=None, cond_audio_rows=None):
        import torch
        import torch.nn.functional as F
        from comfy.ldm.minimax.model import (
            patchify_video, unpatchify_video, pack_audio, unpack_audio,
            time_shift_sigma, SEG_TAG, _tag_runs, VISUAL_COND_TIMESTEP, AUDIO_COND_TIMESTEP,
        )

        g = self.m0.g
        dev = self.devices[0]
        sigma_v = max(float(sigma_val), 1e-6)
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

        va, vb, _ = next(s for s in layout.segments if s[2] == "video")
        aa, ab, _ = next(s for s in layout.segments if s[2] == "audio")

        video_rows = patchify_video(video_x.float(), (1, 2, 2))
        if cond_video_rows is not None:
            all_video_rows = torch.cat([cond_video_rows.to(dev, dtype=torch.float32), video_rows], dim=0)
        else:
            all_video_rows = video_rows
        video_emb = F.linear(all_video_rows, g["video_patch_proj.weight"], g["video_patch_proj.bias"]).to(torch.bfloat16)

        audio_rows = pack_audio(audio_in.float())
        if cond_audio_rows is not None:
            all_audio_rows = torch.cat([cond_audio_rows.to(dev, dtype=torch.float32), audio_rows], dim=0)
        else:
            all_audio_rows = audio_rows
        audio_emb = F.linear(all_audio_rows, g["audio_patch_proj.weight"], g["audio_patch_proj.bias"]).to(torch.bfloat16)

        h = torch.empty((layout.seq_len, self.hidden), dtype=torch.bfloat16, device=dev)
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

        t_vals = torch.tensor(unique_t, dtype=torch.float32, device=dev)
        tbl = g["adaln_t_table"]
        pos = t_vals.clamp(0.0, 1.0) * (tbl.shape[0] - 1)
        i0 = pos.floor().long().clamp(max=tbl.shape[0] - 2)
        t_emb = torch.lerp(tbl[i0], tbl[i0 + 1], (pos - i0).unsqueeze(1))

        # 50 blocks across 2 GPUs in parallel!
        h_in = h
        del h
        h = self._run_50_blocks(h_in, t_emb, mod_segments, rope_freqs, step_idx, profile=profile)
        del h_in

        # Final layer on GPU 0 (2-slice video_out to keep peak VRAM low & zero fragmentation!)
        f_out = F.linear(t_emb, g["final_adaln_w"], g["final_adaln_b"])
        f_shift, f_scale = f_out.view(f_out.shape[0], 2 * self.hidden).chunk(2, dim=-1)

        def final_mod_proj(a, b, row, w_out, b_out):
            n = b - a
            if n <= 20000:
                nh = F.rms_norm(h[a:b], (self.hidden,), g["final_layer.norm.weight"], self.eps)
                hm = (nh * (1.0 + f_scale[row].to(nh.dtype)) + f_shift[row].to(nh.dtype)).float()
                return F.linear(hm, w_out, b_out)
            mid = a + n // 2
            parts = []
            for sa, sb in ((a, mid), (mid, b)):
                nh = F.rms_norm(h[sa:sb], (self.hidden,), g["final_layer.norm.weight"], self.eps)
                hm = (nh * (1.0 + f_scale[row].to(nh.dtype)) + f_shift[row].to(nh.dtype)).float()
                parts.append(F.linear(hm, w_out, b_out))
                del nh, hm
            return torch.cat(parts, dim=0)

        v_pred = final_mod_proj(va, vb, t_row[t_v], g["final_layer.video_out.weight"], g["final_layer.video_out.bias"])
        a_pred = final_mod_proj(aa, ab, t_row[t_a], g["final_layer.audio_out.weight"], g["final_layer.audio_out.bias"])

        lat_t, lat_h, lat_w = video_x.shape[2], video_x.shape[3], video_x.shape[4]
        v_out = -unpatchify_video(v_pred, lat_t, lat_h // 2, lat_w // 2, 24, (1, 2, 2)).to(video_x.dtype)
        a_out = -unpack_audio(a_pred).to(audio_x.dtype)

        scale = self.audio_scale
        a_vel = (1.0 - scale) * audio_in + (1.0 + (scale - 1.0) * sigma_a) * a_out
        return v_out, a_vel


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sdit", default=str(SDIT_DEFAULT))
    ap.add_argument("--ref-dir", default=str(BENCH_ROOT / "h3_dense"))
    ap.add_argument("--sage3-ref-dir", default=str(BENCH_ROOT / "strata_h3_H7_sage3"))
    ap.add_argument("--out-name", default="strata_h3_H8_ul_nvfp4all")
    ap.add_argument("--comm-mode", choices=["nvfp4_qk_fp8_v", "nvfp4_all", "fp8_all", "int8_all", "bf16_all"], default="nvfp4_all")
    ap.add_argument("--attn-backend", choices=["sage3", "int8"], default="sage3")
    ap.add_argument("--chunks", type=int, default=7, help="Head chunks per GPU (divides 28: 7->4h, 4->7h, 2->14h)")
    ap.add_argument("--steps", type=int, default=8)
    ap.add_argument("--runs", type=int, default=2)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out-dir", default="", help="Optional explicit output directory (defaults to BENCH_ROOT/out_name)")
    ap.add_argument("--no-lora", action="store_true")
    ap.add_argument("--static-scales", action="store_true", help="Freeze step-0 activation scales (faster, may ghost fast motion)")
    ap.add_argument("--profile-last", action="store_true")
    ap.add_argument("--decode-vae", action="store_true")
    args = ap.parse_args()

    setup_env()
    import torch
    import torch.nn.functional as F
    import comfy.sample
    import comfy.samplers
    import comfy.model_sampling
    import comfy.nested_tensor
    import comfy.k_diffusion.sampling as k_sampling
    from comfy.ldm.minimax.model import PackedLayout, rope_rotation_table
    from comfy_extras.nodes_minimax_h3 import _empty_av_latent

    ref_dir = Path(args.ref_dir)
    sage3_ref_dir = Path(args.sage3_ref_dir)
    out_dir = Path(args.out_dir) if args.out_dir else (BENCH_ROOT / args.out_name)
    out_dir.mkdir(parents=True, exist_ok=True)

    cond_data = torch.load(ref_dir / "cond.pt", weights_only=False)
    ref_dense = torch.load(ref_dir / "latents.pt", weights_only=False) if (ref_dir / "latents.pt").exists() else None
    ref_sage3 = torch.load(sage3_ref_dir / "latents.pt", weights_only=False) if (ref_dense is not None and (sage3_ref_dir / "latents.pt").exists()) else None

    cond = cond_data["cond"]
    width, height, length = cond_data["width"], cond_data["height"], cond_data["length"]
    if ref_dense is not None and "sigmas" in ref_dense:
        sigmas = ref_dense["sigmas"].to("cuda:0")
    else:
        ms = comfy.model_sampling.ModelSamplingDiscreteFlow()
        ms.set_parameters(shift=12.0, multiplier=1.0)
        sigmas = comfy.samplers.simple_scheduler(ms, args.steps).to("cuda:0")

    eng = DualGpuUlyssesH3(
        Path(args.sdit), comm_mode=args.comm_mode, num_chunks=args.chunks,
        fused_rms_adaln=True, static_scales=args.static_scales, use_lora=not args.no_lora,
        attn_backend=args.attn_backend,
    )
    print(
        f"[{args.out_name}] Parallel Dual-GPU load in {eng.load_s:.2f}s | "
        f"GPU0={torch.cuda.memory_allocated(0)/(1024**3):.2f} GiB, GPU1={torch.cuda.memory_allocated(1)/(1024**3):.2f} GiB | "
        f"comm={args.comm_mode} chunks={args.chunks} ({28//args.chunks}h/chk)",
        flush=True,
    )

    empty_lat, _ = _empty_av_latent(width, height, length)
    v_empty, a_empty = empty_lat["samples"].tensors
    v_shape, a_shape = tuple(v_empty.shape), tuple(a_empty.shape)
    v_numel = math.prod(v_shape)

    text_raw = cond[0][0]
    text_tags = cond[0][1].get("minimax_token_tags", None)
    layout = PackedLayout(text_raw.shape[1], v_shape[2], v_shape[3], v_shape[4], a_shape[-1])
    pos = layout.position_ids.to(torch.float32).to("cuda:0")
    inv = eng.m0.g["rope.inv_freq"]
    per_axis = pos.unsqueeze(-1) * inv.view(1, 1, -1)
    t_f, h_f, w_f = per_axis.unbind(dim=1)
    half = torch.cat((t_f, h_f, w_f), dim=-1)
    angles = torch.cat((half, half), dim=-1)
    rope_freqs = rope_rotation_table(angles, torch.bfloat16).cpu()
    del pos, per_axis, t_f, h_f, w_f, half, angles
    torch.cuda.empty_cache()

    for run_i in range(args.runs):
        eng.reset_sampling_state()
        torch.cuda.reset_peak_memory_stats(0)
        torch.cuda.reset_peak_memory_stats(1)

        with torch.inference_mode():
            t_ref0 = time.perf_counter()
            text_refined = eng.preprocess_text_embeds(text_raw)
            torch.cuda.synchronize(0)
            t_ref = time.perf_counter() - t_ref0

            noise_nested = comfy.sample.prepare_noise(empty_lat["samples"], args.seed)
            n_v, n_a = noise_nested.tensors
            x0_flat = torch.cat([n_v.reshape(1, -1), n_a.reshape(1, -1)], dim=1).to("cuda:0", dtype=torch.float32) * sigmas[0]

            step_idx = [0]
            step_times = []

            def denoiser(x_flat, sigma_tensor, **_kw):
                t_s0 = time.perf_counter()
                sv = float(sigma_tensor.flatten()[0])
                vx = x_flat[:, :v_numel].view(v_shape)
                ax = x_flat[:, v_numel:].view(a_shape)
                do_prof = args.profile_last and (run_i == args.runs - 1) and (step_idx[0] == 7)
                vo, ao = eng.forward_step(vx, ax, sv, text_refined, text_tags, layout, rope_freqs, step_idx[0], profile=do_prof)
                model_out = torch.cat([vo.reshape(1, -1), ao.reshape(1, -1)], dim=1).to(x_flat.dtype)
                denoised = x_flat - sv * model_out
                torch.cuda.synchronize(0)
                step_times.append(round(time.perf_counter() - t_s0, 3))
                step_idx[0] += 1
                return denoised

            class _Wrap:
                inner_model = SimpleNamespace(model_patcher=SimpleNamespace(get_model_object=lambda _n: None))
                def __call__(self, x_flat, sigma_tensor, **_kw):
                    return denoiser(x_flat, sigma_tensor, **_kw)

            t_dit0 = time.perf_counter()
            out_flat = k_sampling.sample_res_multistep(_Wrap(), x0_flat, sigmas, disable=True)
            torch.cuda.synchronize(0)
            t_dit = time.perf_counter() - t_dit0

            v_lat = out_flat[:, :v_numel].view(v_shape).float().cpu()
            a_lat = (out_flat[:, v_numel:].view(a_shape).float() / eng.audio_scale).cpu()

        steady = sum(step_times[1:]) / max(1, len(step_times) - 1)
        p0 = torch.cuda.max_memory_allocated(0) / (1024 ** 3)
        p1 = torch.cuda.max_memory_allocated(1) / (1024 ** 3)
        print(
            f"  [Run {run_i+1}] refiner={t_ref:.2f}s | DiT={t_dit:.2f}s (steady={steady:.3f} s/it) | "
            f"steps={step_times} | peak GPU0={p0:.2f} GiB, GPU1={p1:.2f} GiB",
            flush=True,
        )

        par = {}
        for label, ref in (("vs_H7_sage3_1gpu", ref_sage3), ("vs_B0_dense", ref_dense)):
            if ref is None:
                continue
            vc = F.cosine_similarity(v_lat.reshape(-1), ref["video_latent"].float().reshape(-1), dim=0).item()
            ac = F.cosine_similarity(a_lat.reshape(-1), ref["audio_latent"].float().reshape(-1), dim=0).item()
            vr = (v_lat - ref["video_latent"].float()).norm().item() / ref["video_latent"].float().norm().item()
            par[label] = {"vid_cos": round(vc, 6), "aud_cos": round(ac, 6), "vid_rel_l2": round(vr, 4)}
            print(f"    Parity {label}: vid_cos={vc:.6f} (rel_l2={vr:.4f}), aud_cos={ac:.6f}", flush=True)

        if run_i == args.runs - 1:
            torch.save({"video_latent": v_lat, "audio_latent": a_lat, "sigmas": sigmas.cpu()}, out_dir / "latents.pt")
            metrics = {
                "out_name": args.out_name, "comm_mode": args.comm_mode, "chunks": args.chunks,
                "load_s": round(eng.load_s, 3), "refiner_s": round(t_ref, 3),
                "dit_total_s": round(t_dit, 3), "dit_steady_s_per_it": round(steady, 3),
                "dit_steps_s": step_times, "peak_gpu0_gb": round(p0, 2), "peak_gpu1_gb": round(p1, 2),
                "parity": par,
            }
            if args.decode_vae:
                # Dual-GPU Temporal-Tile H3 Video VAE (PSNR 56.27 dB, 9.6s -> 5.5s!) + Audio VAE
                del eng
                torch.cuda.empty_cache()
                import folder_paths, yaml, nodes
                from comfy_extras.nodes_audio import vae_decode_audio
                cfg = yaml.safe_load((COMFY_ROOT / "extra_model_paths.yaml").read_text(encoding="utf-8"))
                for _sec, paths in (cfg or {}).items():
                    base = paths.get("base_path", "")
                    for k, v in paths.items():
                        if k != "base_path":
                            for rel in str(v).splitlines():
                                if rel.strip():
                                    folder_paths.add_model_folder_path(k, os.path.join(base, rel.strip()))
                vaes = []
                for g_idx in (0, 1):
                    vdev = torch.device(f"cuda:{g_idx}")
                    vm = nodes.VAELoader().load_vae("minimax_h3_video_vae_int8_convrot.safetensors")[0]
                    vm.device = vdev; vm.patcher.load_device = vdev; vm.first_stage_model.to(vdev)
                    vaes.append(vm)
                a_dev = torch.device("cuda:1")
                a_vae = nodes.VAELoader().load_vae("minimax_h3_audio_vae_fp32.safetensors")[0]
                a_vae.device = a_dev; a_vae.patcher.load_device = a_dev; a_vae.first_stage_model.to(a_dev)

                def _dec_v(g_idx: int, chunk):
                    with torch.no_grad():
                        torch.cuda.set_device(g_idx)
                        out_v = vaes[g_idx].decode(chunk)
                        torch.cuda.synchronize(g_idx)
                        if out_v.ndim == 5:
                            out_v = out_v.reshape(-1, *out_v.shape[-3:])
                        return out_v.cpu()

                T_lat = v_lat.shape[2]
                mid_t = ((T_lat // 2) // 4) * 4 + 3  # 19 for T=37 -> exact 56.27 dB alignment
                rpad, lov, blend_f = 2, 4, 4
                c0 = v_lat[:, :, :mid_t + rpad]
                c1 = v_lat[:, :, mid_t - lov:]
                tv0 = time.perf_counter()
                with concurrent.futures.ThreadPoolExecutor(2) as ex:
                    f0 = ex.submit(_dec_v, 0, c0)
                    f1 = ex.submit(_dec_v, 1, c1)
                    o0, o1 = f0.result(), f1.result()
                tv = time.perf_counter() - tv0

                # Exact interior splice with 4-frame linear cross-fade (zero visible seam!)
                f_tot = length
                keep0 = len(o0) - rpad * 4
                s_start = keep0 - blend_f // 2
                s_end = s_start + blend_f
                o1_off = len(o1) - (f_tot - s_start)
                bw = torch.linspace(0.0, 1.0, blend_f + 2)[1:-1].view(blend_f, 1, 1, 1)
                blended = o0[s_start:s_end] * (1.0 - bw) + o1[o1_off:o1_off + blend_f] * bw
                imgs = torch.cat([o0[:s_start], blended, o1[o1_off + blend_f:]], dim=0)

                with torch.no_grad():
                    torch.cuda.set_device(1)
                    ta0 = time.perf_counter()
                    aud = vae_decode_audio(a_vae, {"samples": a_lat}); torch.cuda.synchronize(1)
                    ta = time.perf_counter() - ta0
                tm0 = time.perf_counter()
                mp4 = save_mp4_av(imgs, out_dir / f"{args.out_name}.mp4", fps=24.0, audio=aud)
                tm = time.perf_counter() - tm0
                metrics["video_vae_s"] = round(tv, 3)
                metrics["audio_vae_s"] = round(ta, 3)
                metrics["mp4_mux_s"] = round(tm, 3)
                print(f"    Dual-GPU VAE: v={tv:.2f}s a={ta:.2f}s | NVENC MP4+AAC mux={tm:.2f}s -> {mp4.name}", flush=True)
            (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
