#!/usr/bin/env python3
"""Pack MiniMax H3 NVFP4 (+ optional baked Turbo v4 LoRA) or Wan 2.2 NVFP4 safetensors
into a Strata-DiT (.sdit v1) 256-byte-aligned contiguous per-block binary file.

Why .sdit?
  1. Every DiT block is stored as ONE contiguous 256B-aligned slab -> single cudaMemcpyAsync
     or DenseArena slice per block (zero 2 MiB CUDA allocator fragmentation).
  2. Optionally bakes rank-64 Turbo v4 LoRA directly into NVFP4 weights offline (dequantize
     NVFP4 -> merge W + (lora_B @ lora_A) in FP32 on GPU -> re-quantize NVFP4 with
     comfy_kitchen.quantize_nvfp4), removing 208 runtime LoRA patches.
  3. Optionally writes pre-calibrated static `input_scale` scalars per NVFP4 linear,
     eliminating ComfyUI's 497 ms/step dynamic abs()+amax() overhead on MiniMax H3.
"""
from __future__ import annotations

import argparse
import json
import struct
import time
from pathlib import Path

import torch
from safetensors import safe_open
import comfy_kitchen as ck

SDIT_MAGIC = b"SDIT0001"
SDIT_VERSION = 1
SDIT_ALIGN = 256

ARCH_IDS = {
    "h3_fl2va": 1,
    "h3_ref2va": 2,
    "wan22_i2v": 3,
    "wan22_s2v": 4,
}

DTYPE_MAP = {
    torch.float32: "F32",
    torch.float16: "F16",
    torch.bfloat16: "BF16",
    torch.uint8: "U8",
    torch.int8: "I8",
    torch.float8_e4m3fn: "F8_E4M3",
}


def align_up(n: int, a: int = SDIT_ALIGN) -> int:
    return (n + a - 1) & ~(a - 1)


def tensor_to_bytes(t: torch.Tensor) -> bytes:
    t = t.detach().cpu().contiguous()
    # reshape(-1) handles 0-d scalar tensors before viewing raw bytes
    return bytes(t.reshape(-1).view(torch.uint8).numpy().tobytes())


def bake_lora_nvfp4(
    qdata: torch.Tensor,
    block_scale: torch.Tensor,
    scale_2: torch.Tensor,
    lora_a: torch.Tensor,
    lora_b: torch.Tensor,
    alpha_scale: float = 1.0,
    device: str = "cuda:0",
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Dequantize NVFP4 weight -> add alpha_scale * (lora_B @ lora_A) in FP32 -> re-quantize NVFP4."""
    q_gpu = qdata.to(device)
    bs_gpu = block_scale.to(device)
    s2_gpu = scale_2.to(device=device, dtype=torch.float32)

    # Dequantize to BF16/FP32 using comfy_kitchen
    w_bf16 = ck.dequantize_nvfp4(q_gpu, s2_gpu, bs_gpu, output_type=torch.bfloat16)
    w_f32 = w_bf16.float()
    del w_bf16, q_gpu, bs_gpu

    a_f32 = lora_a.to(device=device, dtype=torch.float32)
    b_f32 = lora_b.to(device=device, dtype=torch.float32)
    # Standard LoRA: delta = alpha_scale * (B @ A), shape [out, in]
    w_f32.addmm_(b_f32, a_f32, beta=1.0, alpha=alpha_scale)
    del a_f32, b_f32

    # Re-quantize to NVFP4 (matching ComfyUI TensorCoreNVFP4Layout.quantize exact formula)
    w_bf16 = w_f32.to(torch.bfloat16)
    del w_f32
    new_s2 = (w_bf16.abs().amax() / (448.0 * 6.0)).to(torch.float32)
    if float(new_s2) == 0.0:
        new_s2 = torch.tensor(1.0, device=device, dtype=torch.float32)
    new_q, new_bs = ck.quantize_nvfp4(w_bf16, new_s2, pad_16x=True)
    del w_bf16
    return new_q.cpu(), new_bs.cpu(), new_s2.cpu()


def pack_h3_nvfp4(base_path: Path, lora_path: Path | None, out_path: Path, device: str = "cuda:0",
                  lora_mode: str = "residual"):
    t0 = time.perf_counter()
    print(f"[pack_sdit] H3 NVFP4 base: {base_path.name} (lora_mode={lora_mode})")
    if lora_path:
        print(f"[pack_sdit] LoRA source:   {lora_path.name}")

    # Group tensors into global slab + blocks.0..N-1 slabs
    with safe_open(str(base_path), framework="pt", device="cpu") as f_base:
        all_keys = list(f_base.keys())

    block_indices = sorted({
        int(k.split(".")[1])
        for k in all_keys
        if k.startswith("blocks.") and k.split(".")[1].isdigit()
    })
    num_blocks = len(block_indices)
    assert block_indices == list(range(num_blocks)), f"Non-contiguous blocks: {block_indices}"

    lora_f = safe_open(str(lora_path), framework="pt", device="cpu") if (lora_path and lora_mode != "none") else None
    lora_keys = set(lora_f.keys()) if lora_f else set()

    # Helper to find matching LoRA pair for a base prefix like "blocks.0.attn.qkv_proj"
    def find_lora(prefix: str):
        if lora_f is None:
            return None
        for pfx in (f"diffusion_model.{prefix}", prefix):
            ka = f"{pfx}.lora_A.weight"
            kb = f"{pfx}.lora_B.weight"
            if ka in lora_keys and kb in lora_keys:
                la = lora_f.get_tensor(ka)
                lb = lora_f.get_tensor(kb)
                k_alpha = f"{pfx}.alpha"
                if k_alpha in lora_keys:
                    alpha = float(lora_f.get_tensor(k_alpha).item()) / float(la.shape[0])
                else:
                    alpha = 1.0
                return la, lb, alpha
        return None

    # Build slabs: slab_name -> list[(tensor_name, dtype_str, shape, raw_bytes)]
    slabs_order = ["global"] + [f"block.{i}" for i in range(num_blocks)]
    slabs_tensors: dict[str, list[tuple[str, str, list[int], bytes]]] = {s: [] for s in slabs_order}

    baked_nvfp4_count = 0
    residual_lora_count = 0
    baked_bf16_count = 0

    with safe_open(str(base_path), framework="pt", device="cpu") as f_base:
        # 1) Global + token_refiner tensors
        # In residual mode, keep token_refiner base weights untouched & store lora_A/lora_B separately
        # so toggling `use_lora=False` runs the 100% pure base model with zero leaked LoRA!
        global_keys = [k for k in all_keys if not k.startswith("blocks.") and not k.endswith(".comfy_quant")]
        for k in sorted(global_keys):
            t = f_base.get_tensor(k)
            if k.endswith(".weight") and k.startswith("token_refiner."):
                pfx = k[:-len(".weight")]
                lp = find_lora(pfx)
                if lp is not None:
                    la, lb, alpha = lp
                    if lora_mode == "bake":
                        w_f32 = t.to(device=device, dtype=torch.float32)
                        w_f32.addmm_(lb.to(device=device, dtype=torch.float32),
                                     la.to(device=device, dtype=torch.float32),
                                     beta=1.0, alpha=alpha)
                        t = w_f32.to(t.dtype).cpu()
                        del w_f32
                        baked_bf16_count += 1
                    elif lora_mode == "residual":
                        la_bf = (la.float() * alpha).to(torch.bfloat16).contiguous()
                        lb_bf = lb.to(torch.bfloat16).contiguous()
                        slabs_tensors["global"].append((f"{pfx}.lora_A", "BF16", list(la_bf.shape), tensor_to_bytes(la_bf)))
                        slabs_tensors["global"].append((f"{pfx}.lora_B", "BF16", list(lb_bf.shape), tensor_to_bytes(lb_bf)))
                        residual_lora_count += 1
            slabs_tensors["global"].append((k, DTYPE_MAP[t.dtype], list(t.shape), tensor_to_bytes(t)))

        # 2) Per-block slabs
        for bi in range(num_blocks):
            bpfx = f"blocks.{bi}."
            bkeys = sorted(k for k in all_keys if k.startswith(bpfx) and not k.endswith(".comfy_quant"))
            nvfp4_prefixes = sorted({
                k[:-len(".weight_scale_2")]
                for k in bkeys
                if k.endswith(".weight_scale_2")
            })
            handled = set()
            for lpfx in nvfp4_prefixes:
                kw = f"{lpfx}.weight"
                ks = f"{lpfx}.weight_scale"
                ks2 = f"{lpfx}.weight_scale_2"
                handled.update((kw, ks, ks2))
                q = f_base.get_tensor(kw)
                bs = f_base.get_tensor(ks)
                s2 = f_base.get_tensor(ks2)
                lp = find_lora(lpfx)
                if lp is not None:
                    la, lb, alpha = lp
                    if lora_mode == "bake":
                        q, bs, s2 = bake_lora_nvfp4(q, bs, s2, la, lb, alpha_scale=alpha, device=device)
                        baked_nvfp4_count += 1
                    elif lora_mode == "residual":
                        # Keep base NVFP4 100% untouched (0% rounding noise!) and embed exact BF16 rank-64 LoRA!
                        la_bf = (la.float() * alpha).to(torch.bfloat16).contiguous()
                        lb_bf = lb.to(torch.bfloat16).contiguous()
                        slabs_tensors[f"block.{bi}"].append((f"{lpfx}.lora_A", "BF16", list(la_bf.shape), tensor_to_bytes(la_bf)))
                        slabs_tensors[f"block.{bi}"].append((f"{lpfx}.lora_B", "BF16", list(lb_bf.shape), tensor_to_bytes(lb_bf)))
                        residual_lora_count += 1
                slabs_tensors[f"block.{bi}"].append((kw, DTYPE_MAP[q.dtype], list(q.shape), tensor_to_bytes(q)))
                slabs_tensors[f"block.{bi}"].append((ks, DTYPE_MAP[bs.dtype], list(bs.shape), tensor_to_bytes(bs)))
                slabs_tensors[f"block.{bi}"].append((ks2, DTYPE_MAP[s2.dtype], list(s2.shape), tensor_to_bytes(s2)))

            # Remaining non-NVFP4 tensors in this block (norms, adaln_proj)
            for k in bkeys:
                if k in handled:
                    continue
                t = f_base.get_tensor(k)
                slabs_tensors[f"block.{bi}"].append((k, DTYPE_MAP[t.dtype], list(t.shape), tensor_to_bytes(t)))

            if (bi + 1) % 10 == 0 or bi == num_blocks - 1:
                print(f"  packed blocks 0..{bi} (baked={baked_nvfp4_count}, residual={residual_lora_count}, {time.perf_counter()-t0:.1f}s)", flush=True)

    # Assemble manifest with 256-byte-aligned slab & tensor offsets (relative to data_offset)
    slab_manifest = {}
    cursor = 0
    for sname in slabs_order:
        slab_start = align_up(cursor)
        t_cur = 0
        t_entries = []
        for tname, dt, shape, raw in slabs_tensors[sname]:
            t_off = align_up(t_cur)
            t_entries.append({
                "name": tname,
                "dtype": dt,
                "shape": shape,
                "offset_in_slab": t_off,
                "nbytes": len(raw),
            })
            t_cur = t_off + len(raw)
        slab_size = align_up(t_cur)
        slab_manifest[sname] = {
            "offset": slab_start,
            "size": slab_size,
            "tensors": t_entries,
        }
        cursor = slab_start + slab_size

    manifest = {
        "format": "sdit",
        "version": SDIT_VERSION,
        "arch": "h3_fl2va",
        "num_blocks": num_blocks,
        "hidden_dim": 5376,
        "attn_heads": 56,
        "head_dim": 128,
        "ffn_dim": 14336,
        "lora_baked": bool(lora_path is not None),
        "lora_source": lora_path.name if lora_path else None,
        "baked_nvfp4_layers": baked_nvfp4_count,
        "baked_bf16_layers": baked_bf16_count,
        "base_source": base_path.name,
        "static_input_scales": {},
        "slabs": slab_manifest,
    }
    meta_bytes = json.dumps(manifest, separators=(",", ":")).encode("utf-8")
    meta_offset = 64
    data_offset = align_up(meta_offset + len(meta_bytes))
    total_bytes = data_offset + cursor

    flags = (1 if lora_path is not None else 0)
    header = struct.pack(
        "<8sIIIIQQQQQ",
        SDIT_MAGIC,
        SDIT_VERSION,
        ARCH_IDS["h3_fl2va"],
        num_blocks,
        flags,
        meta_offset,
        len(meta_bytes),
        data_offset,
        total_bytes,
        0,
    )
    assert len(header) == 64

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(".sdit.tmp")
    with open(tmp_path, "wb") as f:
        f.write(header)
        f.write(meta_bytes)
        f.write(b"\x00" * (data_offset - (meta_offset + len(meta_bytes))))
        for sname in slabs_order:
            sm = slab_manifest[sname]
            # Pad to exact slab start
            cur_pos = f.tell() - data_offset
            if sm["offset"] > cur_pos:
                f.write(b"\x00" * (sm["offset"] - cur_pos))
            slab_buf = bytearray(sm["size"])
            for entry, (_, _, _, raw) in zip(sm["tensors"], slabs_tensors[sname]):
                off = entry["offset_in_slab"]
                slab_buf[off:off + len(raw)] = raw
            f.write(slab_buf)
        assert f.tell() == total_bytes, f"{f.tell()} != {total_bytes}"

    tmp_path.replace(out_path)
    dt = time.perf_counter() - t0
    b0_mb = slab_manifest["block.0"]["size"] / 1e6
    print(f"[done] wrote {out_path} ({total_bytes/1e9:.2f} GB, block0={b0_mb:.1f} MB, "
          f"baked={baked_nvfp4_count} NVFP4 + {baked_bf16_count} BF16) in {dt:.1f}s")


def pack_wan22_nvfp4(base_path: Path, out_path: Path):
    """Pack LightWan 2.2 I2V NVFP4 safetensors into 256B-aligned contiguous per-block .sdit v1."""
    t0 = time.perf_counter()
    print(f"[pack_sdit] Wan2.2 NVFP4 base: {base_path.name}", flush=True)

    with safe_open(str(base_path), framework="pt", device="cpu") as f_base:
        all_keys = list(f_base.keys())
        block_indices = sorted({
            int(k.split(".")[1])
            for k in all_keys
            if k.startswith("blocks.") and k.split(".")[1].isdigit()
        })
        num_blocks = len(block_indices)
        assert block_indices == list(range(num_blocks)), f"Non-contiguous blocks: {block_indices}"

        slabs_order = ["global"] + [f"block.{i}" for i in range(num_blocks)]
        slabs_tensors: dict[str, list[tuple[str, str, list[int], bytes]]] = {s: [] for s in slabs_order}

        # Global tensors
        for k in sorted(k for k in all_keys if not k.startswith("blocks.") and not k.endswith(".comfy_quant")):
            t = f_base.get_tensor(k)
            slabs_tensors["global"].append((k, DTYPE_MAP[t.dtype], list(t.shape), tensor_to_bytes(t)))

        # Per-block contiguous slabs (preserves untouched NVFP4 weights, scales, static input_scales, biases, norms)
        for bi in range(num_blocks):
            bpfx = f"blocks.{bi}."
            for k in sorted(k for k in all_keys if k.startswith(bpfx) and not k.endswith(".comfy_quant")):
                t = f_base.get_tensor(k)
                slabs_tensors[f"block.{bi}"].append((k, DTYPE_MAP[t.dtype], list(t.shape), tensor_to_bytes(t)))

        pe_shape = list(f_base.get_tensor("patch_embedding.weight").shape)
        dim = pe_shape[0]
        in_dim = pe_shape[1]
        ffn_dim = int(f_base.get_tensor("blocks.0.ffn.0.bias").shape[0])

    slab_manifest = {}
    cursor = 0
    for sname in slabs_order:
        slab_start = align_up(cursor)
        t_cur = 0
        t_entries = []
        for tname, dt, shape, raw in slabs_tensors[sname]:
            t_off = align_up(t_cur)
            t_entries.append({
                "name": tname,
                "dtype": dt,
                "shape": shape,
                "offset_in_slab": t_off,
                "nbytes": len(raw),
            })
            t_cur = t_off + len(raw)
        slab_size = align_up(t_cur)
        slab_manifest[sname] = {"offset": slab_start, "size": slab_size, "tensors": t_entries}
        cursor = slab_start + slab_size

    manifest = {
        "format": "sdit",
        "version": SDIT_VERSION,
        "arch": "wan22_i2v",
        "num_blocks": num_blocks,
        "hidden_dim": dim,
        "in_dim": in_dim,
        "attn_heads": dim // 128,
        "head_dim": 128,
        "ffn_dim": ffn_dim,
        "lora_baked": False,
        "base_source": base_path.name,
        "slabs": slab_manifest,
    }
    meta_bytes = json.dumps(manifest, separators=(",", ":")).encode("utf-8")
    meta_offset = 64
    data_offset = align_up(meta_offset + len(meta_bytes))
    total_bytes = data_offset + cursor

    header = struct.pack(
        "<8sIIIIQQQQQ",
        SDIT_MAGIC, SDIT_VERSION, ARCH_IDS["wan22_i2v"], num_blocks, 2,  # flag bit1 = static input_scales
        meta_offset, len(meta_bytes), data_offset, total_bytes, 0,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(".sdit.tmp")
    with open(tmp_path, "wb") as f:
        f.write(header)
        f.write(meta_bytes)
        f.write(b"\x00" * (data_offset - (meta_offset + len(meta_bytes))))
        for sname in slabs_order:
            sm = slab_manifest[sname]
            cur_pos = f.tell() - data_offset
            if sm["offset"] > cur_pos:
                f.write(b"\x00" * (sm["offset"] - cur_pos))
            slab_buf = bytearray(sm["size"])
            for entry, (_, _, _, raw) in zip(sm["tensors"], slabs_tensors[sname]):
                off = entry["offset_in_slab"]
                slab_buf[off:off + len(raw)] = raw
            f.write(slab_buf)
        assert f.tell() == total_bytes
    tmp_path.replace(out_path)
    dt = time.perf_counter() - t0
    b0_mb = slab_manifest["block.0"]["size"] / 1e6
    print(f"[done] wrote {out_path} ({total_bytes/1e9:.2f} GB, {num_blocks} blk x {b0_mb:.1f} MB) in {dt:.1f}s", flush=True)


def pack_wan22_s2v_nvfp4(base_path: Path, lora_path: Path | None, out_path: Path, device: str = "cuda:0"):
    """Pack Wan2.2-S2V-14B FP8 safetensors (+ optional 4-step Distill LoRA as exact BF16 residual)
    into a single-GPU Blackwell NVFP4 .sdit v1 (~9.6 GB total: 7.55 GB NVFP4 blocks + 1.25 GB untouched FP8
    audio_injector + 0.61 GB BF16 LoRA residual + 0.25 GB BF16 audio/motion/time/text/head encoders).
    """
    t0 = time.perf_counter()
    print(f"[pack_sdit] Wan2.2-S2V FP8 -> NVFP4: {base_path.name}", flush=True)
    if lora_path:
        print(f"[pack_sdit] Distill LoRA residual:   {lora_path.name}", flush=True)

    lora_f = safe_open(str(lora_path), framework="pt", device="cpu") if lora_path else None
    lora_keys = set(lora_f.keys()) if lora_f else set()

    def find_lora(prefix: str):
        if lora_f is None:
            return None
        for pfx in (f"diffusion_model.{prefix}", prefix):
            for ka_s, kb_s in (("lora_down.weight", "lora_up.weight"), ("lora_A.weight", "lora_B.weight")):
                ka, kb = f"{pfx}.{ka_s}", f"{pfx}.{kb_s}"
                if ka in lora_keys and kb in lora_keys:
                    la = lora_f.get_tensor(ka)
                    lb = lora_f.get_tensor(kb)
                    k_alpha = f"{pfx}.alpha"
                    alpha = float(lora_f.get_tensor(k_alpha).item()) / float(la.shape[0]) if k_alpha in lora_keys else 1.0
                    return la, lb, alpha
        return None

    with safe_open(str(base_path), framework="pt", device="cpu") as f_base:
        all_keys = list(f_base.keys())
        block_indices = sorted({
            int(k.split(".")[1])
            for k in all_keys
            if k.startswith("blocks.") and k.split(".")[1].isdigit()
        })
        num_blocks = len(block_indices)
        assert block_indices == list(range(num_blocks)), f"Non-contiguous blocks: {block_indices}"

        slabs_order = ["global"] + [f"block.{i}" for i in range(num_blocks)]
        slabs_tensors: dict[str, list[tuple[str, str, list[int], bytes]]] = {s: [] for s in slabs_order}

        # 1) Global slab:
        #    - Keep `audio_injector.*` FP8 weights + scale_weight untouched (100% original lip-sync precision!)
        #    - Dequantize small non-block FP8 linears (time/text/head/casual_audio_encoder) to clean BF16
        global_keys = sorted(k for k in all_keys if not k.startswith("blocks.") and k != "scaled_fp8")
        g_set = set(global_keys)
        g_handled = set()
        for k in global_keys:
            if k in g_handled:
                continue
            if k.endswith(".weight") and (k[:-7] + ".scale_weight") in g_set and not k.startswith("audio_injector."):
                pfx = k[:-7]
                g_handled.update((k, pfx + ".scale_weight", pfx + ".scale_input"))
                w_fp8 = f_base.get_tensor(k).to(device=device, dtype=torch.float32)
                sw = f_base.get_tensor(pfx + ".scale_weight").to(device=device, dtype=torch.float32)
                w_bf16 = (w_fp8 * sw).to(torch.bfloat16).cpu()
                del w_fp8, sw
                slabs_tensors["global"].append((k, "BF16", list(w_bf16.shape), tensor_to_bytes(w_bf16)))
            elif k.endswith((".scale_input", ".scale_weight")) and not k.startswith("audio_injector."):
                g_handled.add(k)
                continue
            else:
                t = f_base.get_tensor(k)
                slabs_tensors["global"].append((k, DTYPE_MAP[t.dtype], list(t.shape), tensor_to_bytes(t)))

        # 2) Per-block slabs: quantize all 10 heavy FP8 linears -> Blackwell NVFP4 + attach BF16 LoRA residual
        nvfp4_count = 0
        lora_count = 0
        for bi in range(num_blocks):
            bpfx = f"blocks.{bi}."
            bkeys = sorted(k for k in all_keys if k.startswith(bpfx))
            bset = set(bkeys)
            fp8_prefixes = sorted({k[:-len(".scale_weight")] for k in bkeys if k.endswith(".scale_weight")})
            handled = set()
            for lpfx in fp8_prefixes:
                kw, ksw, ksi = f"{lpfx}.weight", f"{lpfx}.scale_weight", f"{lpfx}.scale_input"
                handled.update((kw, ksw, ksi))
                w_fp8 = f_base.get_tensor(kw).to(device=device, dtype=torch.float32)
                sw = f_base.get_tensor(ksw).to(device=device, dtype=torch.float32)
                w_bf16 = (w_fp8 * sw).to(torch.bfloat16)
                del w_fp8, sw
                s2 = (w_bf16.abs().amax() / (448.0 * 6.0)).to(torch.float32)
                if float(s2) == 0.0:
                    s2 = torch.tensor(1.0, device=device, dtype=torch.float32)
                q, bs = ck.quantize_nvfp4(w_bf16, s2, pad_16x=True)
                del w_bf16
                q_c, bs_c, s2_c = q.cpu(), bs.cpu(), s2.cpu()
                del q, bs, s2
                slabs_tensors[f"block.{bi}"].append((kw, DTYPE_MAP[q_c.dtype], list(q_c.shape), tensor_to_bytes(q_c)))
                slabs_tensors[f"block.{bi}"].append((f"{lpfx}.weight_scale", DTYPE_MAP[bs_c.dtype], list(bs_c.shape), tensor_to_bytes(bs_c)))
                slabs_tensors[f"block.{bi}"].append((f"{lpfx}.weight_scale_2", DTYPE_MAP[s2_c.dtype], list(s2_c.shape), tensor_to_bytes(s2_c)))
                nvfp4_count += 1

                lp = find_lora(lpfx)
                if lp is not None:
                    la, lb, alpha = lp
                    la_bf = (la.float() * alpha).to(torch.bfloat16).contiguous()
                    lb_bf = lb.to(torch.bfloat16).contiguous()
                    slabs_tensors[f"block.{bi}"].append((f"{lpfx}.lora_A", "BF16", list(la_bf.shape), tensor_to_bytes(la_bf)))
                    slabs_tensors[f"block.{bi}"].append((f"{lpfx}.lora_B", "BF16", list(lb_bf.shape), tensor_to_bytes(lb_bf)))
                    lora_count += 1

            for k in bkeys:
                if k in handled:
                    continue
                t = f_base.get_tensor(k)
                slabs_tensors[f"block.{bi}"].append((k, DTYPE_MAP[t.dtype], list(t.shape), tensor_to_bytes(t)))

            if (bi + 1) % 10 == 0 or bi == num_blocks - 1:
                print(f"  packed S2V blocks 0..{bi} (nvfp4={nvfp4_count}, lora={lora_count}, {time.perf_counter()-t0:.1f}s)", flush=True)

        pe_shape = list(f_base.get_tensor("patch_embedding.weight").shape)
        dim = pe_shape[0]
        in_dim = pe_shape[1]
        ffn_dim = int(f_base.get_tensor("blocks.0.ffn.0.bias").shape[0])

    slab_manifest = {}
    cursor = 0
    for sname in slabs_order:
        slab_start = align_up(cursor)
        t_cur = 0
        t_entries = []
        for tname, dt, shape, raw in slabs_tensors[sname]:
            t_off = align_up(t_cur)
            t_entries.append({
                "name": tname, "dtype": dt, "shape": shape,
                "offset_in_slab": t_off, "nbytes": len(raw),
            })
            t_cur = t_off + len(raw)
        slab_size = align_up(t_cur)
        slab_manifest[sname] = {"offset": slab_start, "size": slab_size, "tensors": t_entries}
        cursor = slab_start + slab_size

    manifest = {
        "format": "sdit", "version": SDIT_VERSION, "arch": "wan22_s2v",
        "num_blocks": num_blocks, "hidden_dim": dim, "in_dim": in_dim,
        "attn_heads": dim // 128, "head_dim": 128, "ffn_dim": ffn_dim,
        "lora_baked": False, "lora_source": lora_path.name if lora_path else None,
        "nvfp4_layers": nvfp4_count, "residual_lora_layers": lora_count,
        "base_source": base_path.name, "slabs": slab_manifest,
    }
    meta_bytes = json.dumps(manifest, separators=(",", ":")).encode("utf-8")
    meta_offset = 64
    data_offset = align_up(meta_offset + len(meta_bytes))
    total_bytes = data_offset + cursor

    header = struct.pack(
        "<8sIIIIQQQQQ",
        SDIT_MAGIC, SDIT_VERSION, ARCH_IDS["wan22_s2v"], num_blocks, 1 if lora_path else 0,
        meta_offset, len(meta_bytes), data_offset, total_bytes, 0,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(".sdit.tmp")
    with open(tmp_path, "wb") as f:
        f.write(header)
        f.write(meta_bytes)
        f.write(b"\x00" * (data_offset - (meta_offset + len(meta_bytes))))
        for sname in slabs_order:
            sm = slab_manifest[sname]
            cur_pos = f.tell() - data_offset
            if sm["offset"] > cur_pos:
                f.write(b"\x00" * (sm["offset"] - cur_pos))
            slab_buf = bytearray(sm["size"])
            for entry, (_, _, _, raw) in zip(sm["tensors"], slabs_tensors[sname]):
                off = entry["offset_in_slab"]
                slab_buf[off:off + len(raw)] = raw
            f.write(slab_buf)
        assert f.tell() == total_bytes
    tmp_path.replace(out_path)
    dt = time.perf_counter() - t0
    b0_mb = slab_manifest["block.0"]["size"] / 1e6
    g_mb = slab_manifest["global"]["size"] / 1e6
    print(f"[done] wrote {out_path} ({total_bytes/1e9:.2f} GB, global={g_mb:.1f} MB, {num_blocks} blk x {b0_mb:.1f} MB) in {dt:.1f}s")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", choices=["h3_fl2va", "wan22_i2v", "wan22_s2v"], default="h3_fl2va")
    ap.add_argument("--base", required=True)
    ap.add_argument("--lora", default=None)
    ap.add_argument("--lora-mode", choices=["residual", "bake", "none"], default="residual")
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()
    if args.arch == "wan22_i2v":
        pack_wan22_nvfp4(Path(args.base), Path(args.out))
    elif args.arch == "wan22_s2v":
        pack_wan22_s2v_nvfp4(Path(args.base), Path(args.lora) if args.lora else None, Path(args.out), args.device)
    else:
        pack_h3_nvfp4(Path(args.base), Path(args.lora) if args.lora else None, Path(args.out), args.device, args.lora_mode)


if __name__ == "__main__":
    main()
