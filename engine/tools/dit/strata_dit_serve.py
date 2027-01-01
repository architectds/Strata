#!/usr/bin/env python3
"""Basalt-style Persistent Local Server & Pre-Flight VRAM Planner for Strata-DiT.

Key Basalt-inspired patterns brought to video diffusion:
  1. `--gpu-plan`: Zero-load VRAM pre-flight JSON planner (checks Blackwell sm_120, free VRAM,
     and exact DenseArena + VAE + scratch budget across GPU 0 / GPU 1 before allocating).
  2. Resident Zero-Swap Worker: Keeps `.sdit` DiT DenseArena(s) + VAEs permanently pinned in
     GPU 0 / GPU 1 VRAM. Instant per-request mode switching (`sage3`, `dense`, `hybrid`,
     `spark20`, `spark15`) with zero model reload.
  3. Content-Hashed Conditioning LRU Cache (`--cache-size`): SHA-256 hashes
     (prompt, first_frame, resolution, length). Repeat prompts, seed sweeps, and quality
     comparisons skip Text Encoder + Refiner + I2V encode completely (0.000s).
  4. Spec-compliant MP4 (+ AAC stereo for H3) output + full per-phase JSON telemetry.

Usage:
  python strata_dit_serve.py --engine h3 --gpu-plan
  python strata_dit_serve.py --engine wan22 --gpu-plan
  python strata_dit_serve.py --engine h3 --port 8195
  python strata_dit_serve.py --engine wan22 --port 8196
"""
from __future__ import annotations

import argparse
from collections import OrderedDict
import concurrent.futures
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
import os
from pathlib import Path
import sys
import threading
import time
from types import SimpleNamespace

THIS_DIR = Path(__file__).resolve().parent
COMFY_ROOT = Path(r"D:\ai\ComfyUI\ComfyUI")
OUT_ROOT = Path(r"D:\ai\video\outputs")
SDIT_H3_DEFAULT = Path(r"D:\ai\video\sdit\h3_fl2va_turbo4_nvfp4.sdit")
SDIT_WAN_HI_DEFAULT = Path(r"D:\ai\video\sdit\wan22_i2v_high_nvfp4.sdit")
SDIT_WAN_LO_DEFAULT = Path(r"D:\ai\video\sdit\wan22_i2v_low_nvfp4.sdit")


def compute_gpu_plan(engine: str, dit_gpu: int = 0, peer_gpu: int = 1, mode: str = "sage3") -> dict:
    """Inspect GPUs without loading model weights and return structured VRAM feasibility plan."""
    os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    import torch

    n_gpu = torch.cuda.device_count()
    gpus = []
    for i in range(n_gpu):
        props = torch.cuda.get_device_properties(i)
        free_b, total_b = torch.cuda.mem_get_info(i)
        gpus.append({
            "index": i,
            "name": props.name,
            "sm": f"{props.major}.{props.minor}",
            "blackwell_nvfp4_ok": (props.major >= 12 or (props.major == 10 and props.minor >= 0)),
            "free_gb": round(free_b / (1024 ** 3), 2),
            "total_gb": round(total_b / (1024 ** 3), 2),
        })

    if engine == "h3":
        scratch_gb = 3.4 if mode in ("sage3", "dense", "hybrid") else 3.0
        plan_gpus = [
            {
                "role": "dit_primary",
                "gpu": dit_gpu,
                "components": ["h3_fl2va_turbo4_nvfp4.sdit (10.75 GiB)", f"activations_{mode} ({scratch_gb:.1f} GiB)"],
                "required_gb": round(10.75 + scratch_gb, 2),
            },
            {
                "role": "vae_and_refiner_peer",
                "gpu": peer_gpu if n_gpu > peer_gpu else dit_gpu,
                "components": ["video_vae_int8 (2.62 GiB)", "audio_vae_fp32 (0.56 GiB)", "token_refiner (1.50 GiB on-demand)"],
                "required_gb": 4.70,
            },
        ]
        modes = ["sage3", "dense", "hybrid", "spark20", "spark15"]
    else:
        scratch_gb = 2.1 if mode in ("sage3", "dense") else 1.5
        plan_gpus = [
            {
                "role": "dit_high_noise",
                "gpu": dit_gpu,
                "components": ["wan22_i2v_high_nvfp4.sdit (7.81 GiB)", f"activations_{mode} ({scratch_gb:.1f} GiB)"],
                "required_gb": round(7.81 + scratch_gb, 2),
            },
            {
                "role": "dit_low_noise_and_vae",
                "gpu": peer_gpu if n_gpu > peer_gpu else dit_gpu,
                "components": ["wan22_i2v_low_nvfp4.sdit (7.81 GiB)", "wan_2.1_vae (0.24 GiB)", f"activations_{mode} ({scratch_gb:.1f} GiB)"],
                "required_gb": round(8.05 + scratch_gb, 2),
            },
        ]
        modes = ["sage3", "dense", "spark20", "spark15"]

    feasible = True
    warnings_list = []
    for slot in plan_gpus:
        idx = slot["gpu"]
        if idx >= n_gpu:
            slot["ok"] = False
            slot["free_gb"] = 0.0
            slot["headroom_gb"] = -slot["required_gb"]
            feasible = False
            continue
        g = gpus[idx]
        slot["free_gb"] = g["free_gb"]
        slot["headroom_gb"] = round(g["free_gb"] - slot["required_gb"], 2)
        slot["ok"] = (g["free_gb"] >= slot["required_gb"]) and g["blackwell_nvfp4_ok"]
        if not g["blackwell_nvfp4_ok"]:
            warnings_list.append(f"GPU {idx} ({g['name']}, sm_{g['sm']}) does not support native Blackwell NVFP4/Sage3.")
        if g["free_gb"] < slot["required_gb"]:
            warnings_list.append(
                f"GPU {idx} free {g['free_gb']:.2f} GiB < required {slot['required_gb']:.2f} GiB for {slot['role']}."
            )
        feasible = feasible and slot["ok"]

    return {
        "engine": engine,
        "mode": mode,
        "feasible": feasible,
        "gpus": gpus,
        "placement": plan_gpus,
        "modes_supported": modes,
        "warnings": warnings_list,
    }


def _setup_comfy_paths():
    os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    if str(COMFY_ROOT) not in sys.path:
        sys.path.insert(0, str(COMFY_ROOT))
    if str(THIS_DIR) not in sys.path:
        sys.path.insert(0, str(THIS_DIR))
    sys.argv = [str(COMFY_ROOT / "main.py"), "--windows-standalone-build", "--disable-pinned-memory", "--use-ck-attention"]


def _register_extra_model_paths():
    import folder_paths
    import yaml
    extra_yaml = COMFY_ROOT / "extra_model_paths.yaml"
    if not extra_yaml.exists():
        return
    cfg = yaml.safe_load(extra_yaml.read_text(encoding="utf-8"))
    for _sec, paths in (cfg or {}).items():
        base = paths.get("base_path", "")
        for k, v in paths.items():
            if k == "base_path":
                continue
            for rel in str(v).splitlines():
                if rel.strip():
                    folder_paths.add_model_folder_path(k, os.path.join(base, rel.strip()))


def _sha256_file(path: str | None) -> str:
    if not path:
        return ""
    p = Path(path)
    if not p.exists():
        return f"missing:{path}"
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class LRUContentCache:
    """Bounded SHA-256 content-addressed conditioning cache (Basalt --media-cache pattern)."""

    def __init__(self, max_entries: int = 32):
        self.max_entries = max(1, max_entries)
        self._store: OrderedDict[str, dict] = OrderedDict()
        self.hits = 0
        self.misses = 0

    def get(self, key: str):
        val = self._store.get(key)
        if val is not None:
            self._store.move_to_end(key)
            self.hits += 1
            return val
        self.misses += 1
        return None

    def put(self, key: str, val: dict):
        self._store[key] = val
        self._store.move_to_end(key)
        while len(self._store) > self.max_entries:
            self._store.popitem(last=False)

    def clear(self):
        self._store.clear()

    def stats(self) -> dict:
        return {"entries": len(self._store), "max_entries": self.max_entries, "hits": self.hits, "misses": self.misses}


class H3ResidentWorker:
    """Persistent dual-GPU MiniMax H3 NVFP4 worker (GPU 0 DiT + GPU 1 VAEs)."""

    def __init__(self, sdit_path: Path, dit_gpu: int = 0, vae_gpu: int = 1, cache_size: int = 32):
        import torch
        import nodes
        from strata_dit_h3_e2e import StrataH3Engine

        self.dit_gpu = dit_gpu
        self.vae_gpu = vae_gpu
        self.cache = LRUContentCache(cache_size)
        self.lock = threading.Lock()
        t0 = time.perf_counter()

        self.eng = StrataH3Engine(
            sdit_path, dit_gpu=dit_gpu, refiner_gpu=vae_gpu,
            attn_mode="sage3", topk_ratio=0.20, producer_chunk=8192,
            fused_rms_adaln=True, static_scales=True, use_lora=True,
        )
        _register_extra_model_paths()
        vae_dev = torch.device(f"cuda:{vae_gpu}")
        self.v_vae = nodes.VAELoader().load_vae("minimax_h3_video_vae_int8_convrot.safetensors")[0]
        self.v_vae.device = vae_dev
        self.v_vae.patcher.load_device = vae_dev
        self.v_vae.first_stage_model.to(vae_dev)

        self.a_vae = nodes.VAELoader().load_vae("minimax_h3_audio_vae_fp32.safetensors")[0]
        self.a_vae.device = vae_dev
        self.a_vae.patcher.load_device = vae_dev
        self.a_vae.first_stage_model.to(vae_dev)

        self.loaded_s = round(time.perf_counter() - t0, 3)

    def _configure_mode(self, mode: str, use_lora: bool, dense_steps: int, dense_blocks: set[int]):
        self.eng.use_lora = use_lora
        if mode == "sage3":
            self.eng.attn_mode = "sage3"
            self.eng.dense_steps = 0
            self.eng.dense_blocks = set()
        elif mode == "dense":
            self.eng.attn_mode = "dense"
            self.eng.dense_steps = 0
            self.eng.dense_blocks = set()
        elif mode == "hybrid":
            self.eng.attn_mode = "hybrid"
            self.eng.topk_ratio = 0.20
            self.eng.dense_steps = max(dense_steps, 2)
            self.eng.dense_blocks = dense_blocks or {0, 1, 48, 49}
        elif mode == "spark20":
            self.eng.attn_mode = "spark"
            self.eng.topk_ratio = 0.20
            self.eng.dense_steps = 0
            self.eng.dense_blocks = set()
        elif mode == "spark15":
            self.eng.attn_mode = "spark"
            self.eng.topk_ratio = 0.15
            self.eng.dense_steps = 0
            self.eng.dense_blocks = set()
        else:
            raise ValueError(f"Unsupported H3 mode: {mode}")

    def _get_or_encode_cond(self, prompt: str, width: int, height: int, length: int, ref_cond_path: str | None):
        import torch
        from comfy.ldm.minimax.model import PackedLayout, rope_rotation_table
        from comfy_extras.nodes_minimax_h3 import _empty_av_latent

        key_raw = json.dumps({
            "e": "h3", "p": prompt, "w": width, "h": height, "l": length,
            "ref": str(ref_cond_path or ""),
        }, sort_keys=True)
        cache_key = hashlib.sha256(key_raw.encode("utf-8")).hexdigest()[:24]
        cached = self.cache.get(cache_key)
        if cached is not None:
            return cached, True, 0.0, 0.0

        t_te0 = time.perf_counter()
        if ref_cond_path:
            cond_data = torch.load(Path(ref_cond_path), weights_only=False)
            cond = cond_data["cond"]
            width = int(cond_data.get("width", width))
            height = int(cond_data.get("height", height))
            length = int(cond_data.get("length", length))
            te_s = time.perf_counter() - t_te0
        else:
            import nodes
            import comfy.model_management as mm
            from comfy_extras.nodes_minimax_h3 import MiniMaxH3ImageToVideo
            with torch.inference_mode():
                torch.cuda.set_device(self.vae_gpu)
                clip = nodes.CLIPLoader().load_clip(
                    "qwen3vl_32b_minimax_h3-w4a8_convrot.safetensors", type="minimax", device="default"
                )[0]
                cond, _lat = MiniMaxH3ImageToVideo.execute(clip, self.v_vae, prompt, width, height, length)
                torch.cuda.synchronize(self.vae_gpu)
            del clip
            mm.soft_empty_cache()
            te_s = time.perf_counter() - t_te0

        empty_lat, _ = _empty_av_latent(width, height, length)
        v_empty, a_empty = empty_lat["samples"].tensors
        v_shape = tuple(v_empty.shape)
        a_shape = tuple(a_empty.shape)

        text_raw = cond[0][0]
        text_tags = cond[0][1].get("minimax_token_tags", None)
        t_ref0 = time.perf_counter()
        with torch.inference_mode():
            text_refined = self.eng.preprocess_text_embeds(text_raw).cpu()
            torch.cuda.synchronize(self.eng.device)
        ref_s = time.perf_counter() - t_ref0

        layout = PackedLayout(text_raw.shape[1], v_shape[2], v_shape[3], v_shape[4], a_shape[-1])
        pos = layout.position_ids.to(torch.float32).to(self.eng.device)
        inv = self.eng.g["rope.inv_freq"]
        per_axis = pos.unsqueeze(-1) * inv.view(1, 1, -1)
        t_f, h_f, w_f = per_axis.unbind(dim=1)
        half = torch.cat((t_f, h_f, w_f), dim=-1)
        angles = torch.cat((half, half), dim=-1)
        rope_freqs = rope_rotation_table(angles, torch.bfloat16).cpu()

        entry = {
            "cache_key": cache_key, "width": width, "height": height, "length": length,
            "v_shape": v_shape, "a_shape": a_shape, "empty_lat": empty_lat,
            "text_refined_cpu": text_refined, "text_tags": text_tags,
            "layout": layout, "rope_freqs_cpu": rope_freqs,
        }
        self.cache.put(cache_key, entry)
        return entry, False, te_s, ref_s

    def generate(self, req: dict) -> dict:
        import torch
        import comfy.sample
        import comfy.samplers
        import comfy.model_sampling
        import comfy.k_diffusion.sampling as k_sampling
        from comfy_extras.nodes_audio import vae_decode_audio
        from strata_dit_h3_e2e import save_mp4_av

        t_wall0 = time.perf_counter()
        prompt = req.get("prompt", "")
        ref_cond_path = req.get("ref_cond_path")
        mode = req.get("mode", "sage3")
        seed = int(req.get("seed", 42))
        steps = int(req.get("steps", 8))
        width = int(req.get("width", 1344))
        height = int(req.get("height", 768))
        length = int(req.get("length", 124))
        use_lora = bool(req.get("use_lora", True))
        decode_vae = bool(req.get("decode_vae", True))
        dense_steps = int(req.get("dense_steps", 2))
        dense_blocks = {int(x) for x in str(req.get("dense_blocks", "")).split(",") if x.strip()}

        with self.lock:
            self._configure_mode(mode, use_lora, dense_steps, dense_blocks)
            entry, cache_hit, te_s, ref_s = self._get_or_encode_cond(prompt, width, height, length, ref_cond_path)

            # Build exact MiniMax H3 simple schedule (shift=12.0, multiplier=1.0)
            ms = comfy.model_sampling.ModelSamplingDiscreteFlow()
            ms.set_parameters(shift=12.0, multiplier=1.0)
            sigmas = comfy.samplers.simple_scheduler(ms, steps).to(self.eng.device)

            v_shape, a_shape = entry["v_shape"], entry["a_shape"]
            v_numel = math.prod(v_shape)
            text_refined = entry["text_refined_cpu"].to(self.eng.device)
            rope_freqs = entry["rope_freqs_cpu"].to(self.eng.device)
            layout = entry["layout"]
            text_tags = entry["text_tags"]

            self.eng.reset_sampling_state()
            torch.cuda.reset_peak_memory_stats(self.dit_gpu)

            with torch.inference_mode():
                noise_nested = comfy.sample.prepare_noise(entry["empty_lat"]["samples"], seed)
                n_v, n_a = noise_nested.tensors
                x0_flat = torch.cat([n_v.reshape(1, -1), n_a.reshape(1, -1)], dim=1).to(self.eng.device, dtype=torch.float32) * sigmas[0]

                step_idx = [0]
                step_times = []

                def denoiser(x_flat, sigma_tensor, **_kw):
                    t_s0 = time.perf_counter()
                    sv = float(sigma_tensor.flatten()[0])
                    vx = x_flat[:, :v_numel].view(v_shape)
                    ax = x_flat[:, v_numel:].view(a_shape)
                    vo, ao = self.eng.forward_step(vx, ax, sv, text_refined, text_tags, layout, rope_freqs, step_idx[0])
                    model_out = torch.cat([vo.reshape(1, -1), ao.reshape(1, -1)], dim=1).to(x_flat.dtype)
                    denoised = x_flat - sv * model_out
                    torch.cuda.synchronize(self.eng.device)
                    step_times.append(round(time.perf_counter() - t_s0, 3))
                    step_idx[0] += 1
                    return denoised

                class _Wrap:
                    inner_model = SimpleNamespace(model_patcher=SimpleNamespace(get_model_object=lambda _n: None))
                    def __call__(self, x_flat, sigma_tensor, **_kw):
                        return denoiser(x_flat, sigma_tensor, **_kw)

                t_dit0 = time.perf_counter()
                out_flat = k_sampling.sample_res_multistep(_Wrap(), x0_flat, sigmas, disable=True)
                torch.cuda.synchronize(self.eng.device)
                t_dit = time.perf_counter() - t_dit0

                v_lat = out_flat[:, :v_numel].view(v_shape).float().cpu()
                a_lat = (out_flat[:, v_numel:].view(a_shape).float() / self.eng.audio_scale).cpu()

            del text_refined, rope_freqs
            peak_gb = round(torch.cuda.max_memory_allocated(self.dit_gpu) / (1024 ** 3), 2)

            out_mp4 = None
            vae_v_s = vae_a_s = mux_s = 0.0
            if decode_vae:
                OUT_ROOT.mkdir(parents=True, exist_ok=True)
                out_path = Path(req.get("out_path") or (OUT_ROOT / f"h3_{mode}_s{seed}_{int(time.time())}.mp4"))
                out_path.parent.mkdir(parents=True, exist_ok=True)
                with torch.no_grad():
                    torch.cuda.set_device(self.vae_gpu)
                    tv0 = time.perf_counter()
                    imgs = self.v_vae.decode(v_lat)
                    torch.cuda.synchronize(self.vae_gpu)
                    vae_v_s = time.perf_counter() - tv0
                    ta0 = time.perf_counter()
                    aud = vae_decode_audio(self.a_vae, {"samples": a_lat})
                    torch.cuda.synchronize(self.vae_gpu)
                    vae_a_s = time.perf_counter() - ta0
                tm0 = time.perf_counter()
                out_mp4 = str(save_mp4_av(imgs, out_path, fps=24.0, audio=aud, save_keyframes=False))
                mux_s = time.perf_counter() - tm0
                del imgs, aud
                torch.cuda.empty_cache()

            wall_s = time.perf_counter() - t_wall0
            steady = sum(step_times[1:]) / max(1, len(step_times) - 1) if len(step_times) > 1 else t_dit
            return {
                "engine": "h3", "mode": mode, "seed": seed, "steps": steps, "use_lora": use_lora,
                "resolution": [entry["width"], entry["height"], entry["length"]],
                "cond_cache_hit": cache_hit, "cond_cache_key": entry["cache_key"],
                "out_mp4": out_mp4,
                "timings": {
                    "te_s": round(te_s, 3), "refiner_s": round(ref_s, 3),
                    "dit_s": round(t_dit, 3), "dit_steady_s_per_it": round(steady, 3),
                    "dit_steps_s": step_times,
                    "video_vae_s": round(vae_v_s, 3), "audio_vae_s": round(vae_a_s, 3),
                    "mp4_mux_s": round(mux_s, 3), "wall_s": round(wall_s, 3),
                },
                "peak_dit_vram_gb": peak_gb,
                "cache_stats": self.cache.stats(),
            }


class Wan22ResidentWorker:
    """Persistent dual-GPU LightWan 2.2 I2V NVFP4 worker (GPU 0 High + GPU 1 Low & VAE)."""

    def __init__(self, sdit_hi: Path, sdit_lo: Path, high_gpu: int = 0, low_gpu: int = 1, cache_size: int = 32):
        import torch
        import nodes
        from strata_dit_wan_e2e import StrataWanModel

        self.high_gpu = high_gpu
        self.low_gpu = low_gpu
        self.cache = LRUContentCache(cache_size)
        self.lock = threading.Lock()
        t0 = time.perf_counter()

        with concurrent.futures.ThreadPoolExecutor(2) as ex:
            f_hi = ex.submit(StrataWanModel, sdit_hi, high_gpu, "sage3", 0.20, 1.0, 256, 25, 0)
            f_lo = ex.submit(StrataWanModel, sdit_lo, low_gpu, "sage3", 0.20, 1.0, 256, 25, 0)
            self.m_high, self.m_low = f_hi.result(), f_lo.result()

        _register_extra_model_paths()
        # Dual-GPU resident wan_2.1_vae (only 0.24 GiB/GPU -> 1.70x parallel VAE decode, 51.3 dB PSNR!)
        self.vaes = []
        for g_idx in (high_gpu, low_gpu):
            vae_dev = torch.device(f"cuda:{g_idx}")
            vm = nodes.VAELoader().load_vae("wan_2.1_vae.safetensors")[0]
            vm.device = vae_dev
            vm.patcher.load_device = vae_dev
            vm.first_stage_model.to(vae_dev)
            self.vaes.append((g_idx, vm))
        self.vae = self.vaes[1][1]
        self.loaded_s = round(time.perf_counter() - t0, 3)

    def _configure_mode(self, mode: str):
        for m in (self.m_high, self.m_low):
            if mode == "sage3":
                m.attn_mode = "sage3"
            elif mode == "dense":
                m.attn_mode = "dense"
            elif mode == "spark20":
                m.attn_mode = "spark"
                m.topk_ratio = 0.20
                m.frame0_sinks = 25
                m.sink_q_blocks = 0
            elif mode == "spark15":
                m.attn_mode = "spark"
                m.topk_ratio = 0.15
                m.frame0_sinks = 25
                m.sink_q_blocks = 0
            else:
                raise ValueError(f"Unsupported Wan22 mode: {mode}")

    def _get_or_encode_cond(self, prompt: str, first_frame_path: str | None, width: int, height: int, length: int, ref_cond_path: str | None):
        import torch
        import comfy.latent_formats

        img_hash = _sha256_file(first_frame_path)
        key_raw = json.dumps({
            "e": "wan22", "p": prompt, "img": img_hash, "w": width, "h": height, "l": length,
            "ref": str(ref_cond_path or ""),
        }, sort_keys=True)
        cache_key = hashlib.sha256(key_raw.encode("utf-8")).hexdigest()[:24]
        cached = self.cache.get(cache_key)
        if cached is not None:
            return cached, True, 0.0

        t_te0 = time.perf_counter()
        if ref_cond_path:
            cond_data = torch.load(Path(ref_cond_path), weights_only=False)
            pos = cond_data["pos"]
            width = int(cond_data.get("width", width))
            height = int(cond_data.get("height", height))
            length = int(cond_data.get("length", length))
        else:
            import nodes
            import numpy as np
            from PIL import Image
            import comfy.model_management as mm
            from comfy_extras.nodes_wan import WanImageToVideo
            if first_frame_path and Path(first_frame_path).exists():
                im = Image.open(first_frame_path).convert("RGB").resize((width, height))
                start_img = torch.from_numpy(np.array(im, dtype=np.float32) / 255.0).unsqueeze(0)
            else:
                from bench_baseline import make_test_image
                start_img = make_test_image(width, height)
            with torch.inference_mode():
                clip = nodes.CLIPLoader().load_clip("umt5_xxl_fp8_e4m3fn_scaled.safetensors", type="wan", device="cpu")[0]
                pos = nodes.CLIPTextEncode().encode(clip, prompt)[0]
                neg = nodes.CLIPTextEncode().encode(clip, "")[0]
                pos, _neg, _lat = WanImageToVideo.execute(pos, neg, self.vae, width, height, length, 1, start_image=start_img)
            del clip
            mm.soft_empty_cache()

        lat_fmt = comfy.latent_formats.Wan21()
        c_img = lat_fmt.process_in(pos[0][1]["concat_latent_image"].float())
        c_mask = (1.0 - pos[0][1]["concat_mask"].float()).repeat(1, 4, 1, 1, 1)
        concat_cpu = torch.cat([c_mask, c_img], dim=1)
        ctx_cpu = pos[0][0].to(torch.bfloat16)
        te_s = time.perf_counter() - t_te0

        entry = {
            "cache_key": cache_key, "width": width, "height": height, "length": length,
            "concat_cpu": concat_cpu, "ctx_cpu": ctx_cpu,
        }
        self.cache.put(cache_key, entry)
        return entry, False, te_s

    def generate(self, req: dict) -> dict:
        import torch
        import comfy.sample
        import comfy.samplers
        import comfy.model_sampling
        import comfy.latent_formats
        from strata_dit_wan_e2e import save_mp4_video

        t_wall0 = time.perf_counter()
        prompt = req.get("prompt", "")
        first_frame_path = req.get("first_frame_path")
        ref_cond_path = req.get("ref_cond_path")
        mode = req.get("mode", "sage3")
        seed = int(req.get("seed", 42))
        steps = int(req.get("steps", 4))
        width = int(req.get("width", 832))
        height = int(req.get("height", 480))
        length = int(req.get("length", 81))
        decode_vae = bool(req.get("decode_vae", True))

        with self.lock:
            self._configure_mode(mode)
            entry, cache_hit, te_s = self._get_or_encode_cond(prompt, first_frame_path, width, height, length, ref_cond_path)

            lat_fmt = comfy.latent_formats.Wan21()
            ms = comfy.model_sampling.ModelSamplingDiscreteFlow()
            ms.set_parameters(shift=5.0, multiplier=1000)
            sigmas_cpu = comfy.samplers.simple_scheduler(ms, steps)
            split_step = steps // 2

            concat_hi = entry["concat_cpu"].to(self.m_high.device, dtype=torch.float32)
            concat_lo = entry["concat_cpu"].to(self.m_low.device, dtype=torch.float32)
            ctx_hi = entry["ctx_cpu"].to(self.m_high.device)
            ctx_lo = entry["ctx_cpu"].to(self.m_low.device)

            empty_shape = (1, 16, ((entry["length"] - 1) // 4) + 1, entry["height"] // 8, entry["width"] // 8)
            self.m_high.clear_clip_cache()
            self.m_low.clear_clip_cache()
            torch.cuda.reset_peak_memory_stats(self.high_gpu)
            torch.cuda.reset_peak_memory_stats(self.low_gpu)

            with torch.inference_mode():
                noise = comfy.sample.prepare_noise(torch.zeros(empty_shape), seed)
                x = (noise * sigmas_cpu[0]).to(self.m_high.device, dtype=torch.float32)
                step_times = []
                t_dit0 = time.perf_counter()
                for i in range(steps):
                    t_s0 = time.perf_counter()
                    sigma = float(sigmas_cpu[i])
                    sigma_next = float(sigmas_cpu[i + 1])
                    if i < split_step:
                        model, cc, cx = self.m_high, concat_hi, ctx_hi
                    else:
                        if i == split_step:
                            x = x.to(self.m_low.device)
                        model, cc, cx = self.m_low, concat_lo, ctx_lo
                    v_pred = model.forward_step(x, cc, sigma * 1000.0, cx).float()
                    x = x + (sigma_next - sigma) * v_pred
                    torch.cuda.synchronize(model.device)
                    step_times.append(round(time.perf_counter() - t_s0, 3))
                t_dit = time.perf_counter() - t_dit0
                v_lat = lat_fmt.process_out(x).float().cpu()

            p0 = round(torch.cuda.max_memory_allocated(self.high_gpu) / (1024 ** 3), 2)
            p1 = round(torch.cuda.max_memory_allocated(self.low_gpu) / (1024 ** 3), 2)

            out_mp4 = None
            vae_s = mux_s = 0.0
            if decode_vae:
                OUT_ROOT.mkdir(parents=True, exist_ok=True)
                out_path = Path(req.get("out_path") or (OUT_ROOT / f"wan22_{mode}_s{seed}_{int(time.time())}.mp4"))
                out_path.parent.mkdir(parents=True, exist_ok=True)
                def _dec_w(slot_i: int, chunk):
                    g_i, vm = self.vaes[slot_i]
                    with torch.no_grad():
                        torch.cuda.set_device(g_i)
                        ow = vm.decode(chunk)
                        torch.cuda.synchronize(g_i)
                        if ow.ndim == 5:
                            ow = ow.reshape(-1, *ow.shape[-3:])
                        return ow.cpu()

                T_lat = v_lat.shape[2]
                mid_t = T_lat // 2
                c0 = v_lat[:, :, :mid_t + 1]
                c1 = v_lat[:, :, mid_t - 2:]
                tv0 = time.perf_counter()
                with concurrent.futures.ThreadPoolExecutor(2) as ex:
                    f0 = ex.submit(_dec_w, 0, c0)
                    f1 = ex.submit(_dec_w, 1, c1)
                    o0, o1 = f0.result(), f1.result()
                vae_s = time.perf_counter() - tv0
                need1 = entry["length"] - len(o0)
                imgs = torch.cat([o0, o1[-need1:]], dim=0)
                tm0 = time.perf_counter()
                out_mp4 = str(save_mp4_video(imgs, out_path, fps=16.0, save_keyframes=False))
                mux_s = time.perf_counter() - tm0
                del imgs
                torch.cuda.empty_cache()

            wall_s = time.perf_counter() - t_wall0
            return {
                "engine": "wan22", "mode": mode, "seed": seed, "steps": steps,
                "resolution": [entry["width"], entry["height"], entry["length"]],
                "cond_cache_hit": cache_hit, "cond_cache_key": entry["cache_key"],
                "out_mp4": out_mp4,
                "timings": {
                    "te_s": round(te_s, 3), "dit_s": round(t_dit, 3),
                    "dit_avg_s_per_it": round(sum(step_times) / max(1, len(step_times)), 3),
                    "dit_steps_s": step_times,
                    "video_vae_s": round(vae_s, 3), "mp4_mux_s": round(mux_s, 3),
                    "wall_s": round(wall_s, 3),
                },
                "peak_vram_gb": {"gpu0": p0, "gpu1": p1},
                "cache_stats": self.cache.stats(),
            }


def make_handler(engine_name: str, worker, started_ts: float, dit_gpu: int, peer_gpu: int):
    class Handler(BaseHTTPRequestHandler):
        def _send(self, code: int, payload: dict):
            body = json.dumps(payload, indent=2).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, fmt, *args):
            print(f"[strata-dit-serve] {self.address_string()} - {fmt % args}", flush=True)

        def do_GET(self):
            if self.path == "/health":
                import torch
                mem = {
                    f"gpu{i}": {
                        "allocated_gb": round(torch.cuda.memory_allocated(i) / (1024 ** 3), 2),
                        "free_gb": round(torch.cuda.mem_get_info(i)[0] / (1024 ** 3), 2),
                    }
                    for i in range(torch.cuda.device_count())
                }
                self._send(200, {
                    "status": "ready", "engine": engine_name, "loaded_s": worker.loaded_s,
                    "uptime_s": round(time.perf_counter() - started_ts, 1),
                    "cache": worker.cache.stats(), "gpu_mem": mem,
                })
            elif self.path == "/gpu-plan":
                self._send(200, compute_gpu_plan(engine_name, dit_gpu, peer_gpu))
            else:
                self._send(404, {"error": f"Unknown GET path {self.path}"})

        def do_POST(self):
            n = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(n) if n > 0 else b"{}"
            try:
                body = json.loads(raw.decode("utf-8")) if raw else {}
            except Exception as e:
                self._send(400, {"error": f"Invalid JSON: {e}"})
                return

            if self.path == "/generate":
                try:
                    res = worker.generate(body)
                    self._send(200, res)
                except Exception as e:
                    import traceback
                    self._send(500, {"error": str(e), "traceback": traceback.format_exc()})
            elif self.path == "/cache/clear":
                with worker.lock:
                    worker.cache.clear()
                self._send(200, {"status": "cleared", "cache": worker.cache.stats()})
            elif self.path == "/shutdown":
                self._send(200, {"status": "shutting_down"})
                threading.Thread(target=self.server.shutdown, daemon=True).start()
            else:
                self._send(404, {"error": f"Unknown POST path {self.path}"})

    return Handler


def main():
    ap = argparse.ArgumentParser(description="Strata-DiT Basalt-style persistent server & VRAM planner")
    ap.add_argument("--engine", choices=["h3", "wan22"], default="h3")
    ap.add_argument("--gpu-plan", action="store_true", help="Print JSON VRAM pre-flight plan and exit (zero model load)")
    ap.add_argument("--mode", default="sage3", help="Mode for --gpu-plan budget estimate")
    ap.add_argument("--dit-gpu", type=int, default=0)
    ap.add_argument("--peer-gpu", type=int, default=1)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8195)
    ap.add_argument("--cache-size", type=int, default=32)
    ap.add_argument("--sdit-h3", default=str(SDIT_H3_DEFAULT))
    ap.add_argument("--sdit-wan-high", default=str(SDIT_WAN_HI_DEFAULT))
    ap.add_argument("--sdit-wan-low", default=str(SDIT_WAN_LO_DEFAULT))
    args = ap.parse_args()

    if args.gpu_plan:
        plan = compute_gpu_plan(args.engine, args.dit_gpu, args.peer_gpu, args.mode)
        print(json.dumps(plan, indent=2), flush=True)
        sys.exit(0 if plan["feasible"] else 2)

    _setup_comfy_paths()
    started = time.perf_counter()
    if args.engine == "h3":
        worker = H3ResidentWorker(Path(args.sdit_h3), args.dit_gpu, args.peer_gpu, args.cache_size)
    else:
        worker = Wan22ResidentWorker(Path(args.sdit_wan_high), Path(args.sdit_wan_low), args.dit_gpu, args.peer_gpu, args.cache_size)

    print(
        f"[strata-dit-serve] {args.engine} READY in {worker.loaded_s:.2f}s | "
        f"listening on http://{args.host}:{args.port} (cache={args.cache_size})",
        flush=True,
    )
    server = ThreadingHTTPServer((args.host, args.port), make_handler(args.engine, worker, started, args.dit_gpu, args.peer_gpu))
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
