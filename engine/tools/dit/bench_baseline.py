#!/usr/bin/env python3
"""Reproducible End-to-End NVFP4 Baseline Harness (MiniMax H3 & LightWan 2.2 I2V).

Runs stock ComfyUI 0.50 (aimdo DynamicVRAM + --disable-pinned-memory + --use-ck-attention)
on a fixed prompt/seed/resolution, saves reference latents + preview MP4 + per-phase JSON
timings under `D:\\ai\\video\\benchmarks\\` so every `strata-dit` optimization can be
verified for both speed AND numerical/visual parity.

Usage:
  python bench_baseline.py --target h3_dense
  python bench_baseline.py --target h3_spark
  python bench_baseline.py --target wan22_dense
  python bench_baseline.py --target wan22_sla
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time
from pathlib import Path

COMFY_ROOT = Path(r"D:\ai\ComfyUI\ComfyUI")
OUT_ROOT = Path(r"D:\ai\video\benchmarks")

H3_PROMPT = (
    "A cinematic wide shot of a golden retriever running along a misty ocean shoreline at sunrise, "
    "warm golden sunlight reflecting off wet sand, gentle ocean waves crashing softly, natural ambient sound of waves."
)
WAN_PROMPT = (
    "Slow cinematic camera pan across a sunlit coastal lighthouse above turquoise waves, "
    "soft clouds drifting across a clear morning sky, crisp photorealistic detail."
)


def check_vram(min_free_gb: float = 13.5, gpu: int = 0) -> tuple[float, float]:
    import torch
    free_b, total_b = torch.cuda.mem_get_info(gpu)
    free_gb = free_b / (1024 ** 3)
    total_gb = total_b / (1024 ** 3)
    if free_gb < min_free_gb:
        raise RuntimeError(
            f"GPU {gpu} has only {free_gb:.2f} GiB free (total {total_gb:.2f} GiB); "
            f"need >= {min_free_gb:.1f} GiB free for clean baseline (stop other GPU workloads first)."
        )
    return free_gb, total_gb


def boot_comfy(gpu: int = 0):
    """Mirror production ComfyUI 0.50 startup (DynamicVRAM + --disable-pinned-memory + --use-ck-attention)."""
    os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    sys.path.insert(0, str(COMFY_ROOT))
    sys.argv = [
        str(COMFY_ROOT / "main.py"),
        "--windows-standalone-build",
        "--cuda-device", str(gpu),
        "--reserve-vram", "1.0",
        "--disable-pinned-memory",
        "--use-ck-attention",
    ]
    import comfy.options
    comfy.options.enable_args_parsing()
    import cuda_malloc  # noqa: F401
    import comfy_aimdo.control
    comfy_aimdo.control.init(simple_vram_headroom=int(1.0 * 1024 ** 3), nvml_pressure=True)
    import folder_paths
    import yaml

    extra_yaml = COMFY_ROOT / "extra_model_paths.yaml"
    if extra_yaml.exists():
        cfg = yaml.safe_load(extra_yaml.read_text(encoding="utf-8"))
        for _section, paths in (cfg or {}).items():
            base = paths.get("base_path", "")
            for k, v in paths.items():
                if k == "base_path":
                    continue
                for rel in str(v).splitlines():
                    rel = rel.strip()
                    if rel:
                        folder_paths.add_model_folder_path(k, os.path.join(base, rel))

    import torch
    import comfy.cli_args
    import comfy.model_management as mm
    import comfy.model_patcher
    import comfy.memory_management
    aimdo_ok = comfy_aimdo.control.init_devices(
        (d.index, int(comfy.cli_args.args.vram_headroom * 1024 ** 3)) for d in mm.get_all_torch_devices()
    )
    if aimdo_ok:
        comfy_aimdo.control.set_log_warning()
        comfy.model_patcher.CoreModelPatcher = comfy.model_patcher.ModelPatcherDynamic
        comfy.memory_management.aimdo_enabled = True
    return torch, folder_paths, mm


def make_test_image(width: int, height: int):
    """Deterministic photoreal-gradient + horizon test image [1, H, W, 3] float32 in [0, 1]."""
    import torch
    y = torch.linspace(0.0, 1.0, height).view(height, 1)
    x = torch.linspace(0.0, 1.0, width).view(1, width)
    # Sky above y=0.55, ocean below, warm sun disc at (0.72, 0.35)
    sky_r = 0.25 + 0.65 * (y / 0.55).clamp(0, 1)
    sky_g = 0.45 + 0.35 * (y / 0.55).clamp(0, 1)
    sky_b = 0.80 - 0.20 * (y / 0.55).clamp(0, 1)
    sea_r = 0.08 + 0.12 * torch.sin(y * 80.0 + x * 12.0).abs()
    sea_g = 0.28 + 0.15 * (1.0 - y)
    sea_b = 0.42 + 0.18 * (1.0 - y)
    is_sea = (y >= 0.55).float()
    r = sky_r * (1 - is_sea) + sea_r * is_sea
    g = sky_g * (1 - is_sea) + sea_g * is_sea
    b = sky_b * (1 - is_sea) + sea_b * is_sea
    sun = torch.exp(-(((x - 0.72) ** 2) * 60.0 + ((y - 0.35) ** 2) * 35.0))
    r = (r + 0.8 * sun).clamp(0, 1)
    g = (g + 0.6 * sun).clamp(0, 1)
    b = (b + 0.2 * sun).clamp(0, 1)
    return torch.stack([r, g, b], dim=-1).unsqueeze(0).contiguous()


def save_mp4_frames(frames_bhwc, out_path: Path, fps: float, audio=None):
    """Write [F, H, W, 3] (or [1, F, H, W, 3]) float32 [0,1] frames (+ optional audio dict) via av."""
    import torch
    import numpy as np
    from PIL import Image
    if frames_bhwc.ndim == 5:
        frames_bhwc = frames_bhwc.reshape(-1, frames_bhwc.shape[-3], frames_bhwc.shape[-2], frames_bhwc.shape[-1])
    arr = (frames_bhwc.clamp(0, 1).mul(255.0).round().to(torch.uint8).cpu().numpy())
    # Always save 3 preview keyframes (start, mid, end) for visual parity inspection
    for tag, idx in (("f000", 0), ("fmid", len(arr) // 2), ("fend", len(arr) - 1)):
        Image.fromarray(arr[idx]).save(out_path.with_name(f"{out_path.stem}_{tag}.png"))
    try:
        import av
        container = av.open(str(out_path), mode="w")
        vstream = container.add_stream("h264", rate=int(round(fps)))
        vstream.width = arr.shape[2]
        vstream.height = arr.shape[1]
        vstream.pix_fmt = "yuv420p"
        vstream.options = {"crf": "18"}
        for frame in arr:
            vf = av.VideoFrame.from_ndarray(frame, format="rgb24")
            for pkt in vstream.encode(vf):
                container.mux(pkt)
        for pkt in vstream.encode():
            container.mux(pkt)
        if audio is not None and "waveform" in audio:
            wf = audio["waveform"][0].float().cpu().numpy()  # [C, L]
            sr = int(audio["sample_rate"])
            astream = container.add_stream("aac", rate=sr)
            astream.layout = "stereo" if wf.shape[0] == 2 else "mono"
            af = av.AudioFrame.from_ndarray(np.ascontiguousarray(wf), format="fltp", layout=astream.layout.name)
            af.sample_rate = sr
            for pkt in astream.encode(af):
                container.mux(pkt)
            for pkt in astream.encode():
                container.mux(pkt)
        container.close()
        return True
    except Exception as e:
        print(f"  [warn] mp4 mux skipped ({e}); keyframe PNGs saved", flush=True)
        return False


def run_h3(target: str, gpu: int, steps: int, seed: int, width: int, height: int, length: int, spark: bool):
    torch, folder_paths, mm = boot_comfy(gpu)
    free_gb, total_gb = check_vram(13.5, gpu)
    import comfy.memory_management as cmm
    print(f"[{target}] GPU {gpu}: {free_gb:.2f}/{total_gb:.2f} GiB free | aimdo={cmm.aimdo_enabled}")

    import nodes
    import comfy.sample
    import comfy.samplers
    from comfy_extras.nodes_minimax_h3 import MiniMaxH3ImageToVideo
    from comfy_extras.nodes_custom_sampler import BasicGuider, BasicScheduler, KSamplerSelect, RandomNoise, SamplerCustomAdvanced
    from comfy_extras.nodes_sparse_attention import apply_block_sparse_attention

    out_dir = OUT_ROOT / target
    out_dir.mkdir(parents=True, exist_ok=True)
    rec = {
        "target": target, "gpu": gpu, "width": width, "height": height, "length": length,
        "steps": steps, "seed": seed, "spark": spark, "prompt": H3_PROMPT, "timings": {},
    }
    t_wall0 = time.perf_counter()

    # 1. Load & encode text (Qwen3-VL)
    with torch.inference_mode():
        t0 = time.perf_counter()
        clip = nodes.CLIPLoader().load_clip("qwen3vl_32b_minimax_h3-w4a8_convrot.safetensors", type="minimax", device="default")[0]
        v_vae = nodes.VAELoader().load_vae("minimax_h3_video_vae_int8_convrot.safetensors")[0]
        cond, latent = MiniMaxH3ImageToVideo.execute(clip, v_vae, H3_PROMPT, width, height, length)
        torch.cuda.synchronize()
        rec["timings"]["te_and_cond_s"] = round(time.perf_counter() - t0, 3)
        print(f"  TE + cond: {rec['timings']['te_and_cond_s']:.2f}s", flush=True)

    # Save exact conditioning for 100% identical strata-dit parity comparison!
    torch.save({"cond": cond, "prompt": H3_PROMPT, "width": width, "height": height, "length": length}, out_dir / "cond.pt")
    del clip
    mm.unload_all_models()
    mm.soft_empty_cache()

    # 2. Load H3 NVFP4 + Turbo v4 LoRA (+ optional Spark)
    t0 = time.perf_counter()
    model = nodes.UNETLoader().load_unet("minimax_h3_fl2va_pruned_nvfp4.safetensors", "default")[0]
    model = nodes.LoraLoaderModelOnly().load_lora_model_only(
        model, "minimax_h3_turbo_v4_step600_ema_pruned_comfyui.safetensors", 1.0
    )[0]
    if spark:
        model = apply_block_sparse_attention(
            model, tau=1.0, topk_ratio=0.20, vsa=False, spark_attn=True,
            start_percent=0.0, end_percent=1.0, min_tokens=12288,
            dense_blocks="", sink_conditioning="exact_kv_and_rows", extra_tokens=256, verbose=True
        )
    rec["timings"]["model_load_s"] = round(time.perf_counter() - t0, 3)

    # 3. Sample with per-step timing hook
    step_times = []
    t_step = [None]

    orig_sample = comfy.sample.sample_custom
    def wrapped_sample(*args, **kwargs):
        cb = kwargs.get("callback")
        def timed_cb(step, denoised, x, total_steps):
            torch.cuda.synchronize()
            now = time.perf_counter()
            if t_step[0] is not None:
                step_times.append(round(now - t_step[0], 3))
            t_step[0] = now
            if cb:
                cb(step, denoised, x, total_steps)
        kwargs["callback"] = timed_cb
        t_step[0] = time.perf_counter()
        return orig_sample(*args, **kwargs)
    comfy.sample.sample_custom = wrapped_sample

    torch.cuda.reset_peak_memory_stats(gpu)
    t0 = time.perf_counter()
    with torch.inference_mode():
        guider = BasicGuider.execute(model, cond)[0]
        sampler = KSamplerSelect.execute("res_multistep")[0]
        sigmas = BasicScheduler.execute(model, "simple", steps, 1.0)[0]
        noise = RandomNoise.execute(seed)[0]
        out_latent, _denoised = SamplerCustomAdvanced.execute(noise, guider, sampler, sigmas, latent)
    torch.cuda.synchronize()
    rec["timings"]["dit_total_s"] = round(time.perf_counter() - t0, 3)
    rec["timings"]["dit_steps_s"] = step_times
    rec["timings"]["dit_steady_s_per_it"] = round(sum(step_times[1:]) / max(1, len(step_times) - 1), 3) if len(step_times) > 1 else rec["timings"]["dit_total_s"]
    rec["peak_vram_dit_gb"] = round(torch.cuda.max_memory_allocated(gpu) / (1024 ** 3), 2)
    print(f"  DiT ({steps} steps): {rec['timings']['dit_total_s']:.2f}s | steps={step_times} | steady={rec['timings']['dit_steady_s_per_it']:.2f} s/it | peak={rec['peak_vram_dit_gb']:.2f} GiB")

    # Save reference latents (video + audio)
    v_lat, a_lat = out_latent["samples"].tensors
    torch.save({"video_latent": v_lat.cpu(), "audio_latent": a_lat.cpu(), "sigmas": sigmas.cpu()}, out_dir / "latents.pt")

    del model, guider
    mm.unload_all_models()
    mm.soft_empty_cache()

    # 4. Video VAE + Audio VAE decode
    t0 = time.perf_counter()
    with torch.inference_mode():
        images = v_vae.decode(v_lat)
    torch.cuda.synchronize()
    rec["timings"]["video_vae_s"] = round(time.perf_counter() - t0, 3)

    t0 = time.perf_counter()
    a_vae = nodes.VAELoader().load_vae("minimax_h3_audio_vae_fp32.safetensors")[0]
    from comfy_extras.nodes_audio import vae_decode_audio
    with torch.inference_mode():
        audio = vae_decode_audio(a_vae, {"samples": a_lat})
    torch.cuda.synchronize()
    rec["timings"]["audio_vae_s"] = round(time.perf_counter() - t0, 3)
    rec["timings"]["total_wall_s"] = round(time.perf_counter() - t_wall0, 3)

    save_mp4_frames(images, out_dir / f"{target}.mp4", fps=24.0, audio=audio)
    (out_dir / "metrics.json").write_text(json.dumps(rec, indent=2), encoding="utf-8")
    print(f"  VAE video={rec['timings']['video_vae_s']:.2f}s audio={rec['timings']['audio_vae_s']:.2f}s | TOTAL={rec['timings']['total_wall_s']:.2f}s", flush=True)
    print(f"  Saved metrics & latents to {out_dir}", flush=True)


def run_wan22(target: str, gpu: int, steps: int, seed: int, width: int, height: int, length: int, sla_topk: float):
    torch, folder_paths, mm = boot_comfy(gpu)
    free_gb, total_gb = check_vram(12.0, gpu)
    import comfy.memory_management as cmm
    print(f"[{target}] GPU {gpu}: {free_gb:.2f}/{total_gb:.2f} GiB free | aimdo={cmm.aimdo_enabled}")

    import nodes
    import comfy.sample
    from comfy_extras.nodes_wan import WanImageToVideo
    from comfy_extras.nodes_model_advanced import ModelSamplingSD3
    from comfy_extras.nodes_sparse_attention import apply_block_sparse_attention

    out_dir = OUT_ROOT / target
    out_dir.mkdir(parents=True, exist_ok=True)
    rec = {
        "target": target, "gpu": gpu, "width": width, "height": height, "length": length,
        "steps": steps, "seed": seed, "sla_topk": sla_topk, "prompt": WAN_PROMPT, "timings": {},
    }
    t_wall0 = time.perf_counter()
    start_img = make_test_image(width, height)

    # 1. Text encode (UMT5) + VAE encode first frame
    t0 = time.perf_counter()
    with torch.inference_mode():
        clip = nodes.CLIPLoader().load_clip("umt5_xxl_fp8_e4m3fn_scaled.safetensors", type="wan", device="default")[0]
        pos = nodes.CLIPTextEncode().encode(clip, WAN_PROMPT)[0]
        neg = nodes.CLIPTextEncode().encode(clip, "")[0]
        vae = nodes.VAELoader().load_vae("wan_2.1_vae.safetensors")[0]
        pos, neg, latent = WanImageToVideo.execute(pos, neg, vae, width, height, length, 1, start_image=start_img)
    torch.cuda.synchronize()
    rec["timings"]["te_and_cond_s"] = round(time.perf_counter() - t0, 3)
    print(f"  UMT5 + I2V cond: {rec['timings']['te_and_cond_s']:.2f}s", flush=True)
    torch.save({"pos": pos, "neg": neg, "start_img": start_img, "width": width, "height": height, "length": length}, out_dir / "cond.pt")
    del clip
    mm.unload_all_models()
    mm.soft_empty_cache()

    # 2. High-Noise (steps 0..steps//2) then Low-Noise (steps//2..steps), CFG=1.0
    split_step = steps // 2
    step_times = []
    t_step = [None]
    orig_sample = comfy.sample.sample
    def wrapped_sample(*args, **kwargs):
        cb = kwargs.get("callback")
        def timed_cb(step, denoised, x, total_steps):
            torch.cuda.synchronize()
            now = time.perf_counter()
            if t_step[0] is not None:
                step_times.append(round(now - t_step[0], 3))
            t_step[0] = now
            if cb:
                cb(step, denoised, x, total_steps)
        kwargs["callback"] = timed_cb
        t_step[0] = time.perf_counter()
        return orig_sample(*args, **kwargs)
    comfy.sample.sample = wrapped_sample

    torch.cuda.reset_peak_memory_stats(gpu)
    t_dit0 = time.perf_counter()

    # High noise
    t0 = time.perf_counter()
    m_high = nodes.UNETLoader().load_unet("Wan2.2-I2V-A14B_NVFP4_Sparse_high_comfy.safetensors", "default")[0]
    m_high = ModelSamplingSD3().patch(m_high, shift=5.0)[0]
    if sla_topk > 0:
        m_high = apply_block_sparse_attention(
            m_high, tau=1.0, topk_ratio=sla_topk, vsa=False, spark_attn=False,
            start_percent=0.0, end_percent=1.0, min_tokens=12288,
            dense_blocks="", sink_conditioning="off", extra_tokens=0, verbose=True
        )
    rec["timings"]["high_load_s"] = round(time.perf_counter() - t0, 3)
    t0 = time.perf_counter()
    with torch.inference_mode():
        latent = nodes.KSamplerAdvanced().sample(
            m_high, "enable", seed, steps, 1.0, "euler", "simple", pos, neg, latent, 0, split_step, "enable"
        )[0]
    torch.cuda.synchronize()
    rec["timings"]["high_sample_s"] = round(time.perf_counter() - t0, 3)
    del m_high
    mm.unload_all_models()
    mm.soft_empty_cache()

    # Low noise
    t0 = time.perf_counter()
    m_low = nodes.UNETLoader().load_unet("Wan2.2-I2V-A14B_NVFP4_Sparse_low_comfy.safetensors", "default")[0]
    m_low = ModelSamplingSD3().patch(m_low, shift=5.0)[0]
    if sla_topk > 0:
        m_low = apply_block_sparse_attention(
            m_low, tau=1.0, topk_ratio=sla_topk, vsa=False, spark_attn=False,
            start_percent=0.0, end_percent=1.0, min_tokens=12288,
            dense_blocks="", sink_conditioning="off", extra_tokens=0, verbose=True
        )
    rec["timings"]["low_load_s"] = round(time.perf_counter() - t0, 3)
    t0 = time.perf_counter()
    with torch.inference_mode():
        latent = nodes.KSamplerAdvanced().sample(
            m_low, "disable", seed, steps, 1.0, "euler", "simple", pos, neg, latent, split_step, steps, "disable"
        )[0]
    torch.cuda.synchronize()
    rec["timings"]["low_sample_s"] = round(time.perf_counter() - t0, 3)
    rec["timings"]["dit_total_s"] = round(time.perf_counter() - t_dit0, 3)
    rec["timings"]["dit_steps_s"] = step_times
    rec["peak_vram_dit_gb"] = round(torch.cuda.max_memory_allocated(gpu) / (1024 ** 3), 2)
    print(f"  DiT (High+Low {steps} steps): {rec['timings']['dit_total_s']:.2f}s | steps={step_times} | peak={rec['peak_vram_dit_gb']:.2f} GiB")

    torch.save({"video_latent": latent["samples"].cpu()}, out_dir / "latents.pt")
    del m_low
    mm.unload_all_models()
    mm.soft_empty_cache()

    # 3. VAE decode
    t0 = time.perf_counter()
    with torch.inference_mode():
        images = nodes.VAEDecode().decode(vae, latent)[0]
    torch.cuda.synchronize()
    rec["timings"]["video_vae_s"] = round(time.perf_counter() - t0, 3)
    rec["timings"]["total_wall_s"] = round(time.perf_counter() - t_wall0, 3)

    save_mp4_frames(images, out_dir / f"{target}.mp4", fps=16.0)
    (out_dir / "metrics.json").write_text(json.dumps(rec, indent=2), encoding="utf-8")
    print(f"  VAE={rec['timings']['video_vae_s']:.2f}s | TOTAL={rec['timings']['total_wall_s']:.2f}s", flush=True)
    print(f"  Saved metrics & latents to {out_dir}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", required=True, choices=["h3_dense", "h3_spark", "wan22_dense", "wan22_sla"])
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--steps", type=int, default=0, help="0 = default (8 for H3, 4 for Wan2.2)")
    ap.add_argument("--sla-topk", type=float, default=0.20)
    args = ap.parse_args()

    if args.target == "h3_dense":
        run_h3(args.target, args.gpu, args.steps or 8, args.seed, 1344, 768, 124, spark=False)
    elif args.target == "h3_spark":
        run_h3(args.target, args.gpu, args.steps or 8, args.seed, 1344, 768, 124, spark=True)
    elif args.target == "wan22_dense":
        run_wan22(args.target, args.gpu, args.steps or 4, args.seed, 832, 480, 81, sla_topk=0.0)
    elif args.target == "wan22_sla":
        run_wan22(args.target, args.gpu, args.steps or 4, args.seed, 832, 480, 81, sla_topk=args.sla_topk)


if __name__ == "__main__":
    main()
