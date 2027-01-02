#!/usr/bin/env python3
"""Strata-DiT LAN Web Studio & Basalt-Style Persistent Server.

Features:
  1. Built-in LAN Web Studio UI (`studio_ui.html` at `http://<LAN-IP>:8195/`):
     - Supports BOTH MiniMax H3 768p+Stereo Audio (`ulysses_sage3` 2-GPU Full Dense ~13 s/s,
       `sage3`, `hybrid`, `spark20`) AND LightWan 2.2 480p I2V (`sage3` 2-GPU Full Dense ~4.8 s/s,
       `spark15`, `spark20`, `dense`) with automatic engine management and zero OOM!
     - Drag-and-drop First Frame image upload for Wan 2.2 I2V.
     - Live per-step progress bar, dual-GPU VRAM gauges, inline Range-streamed MP4+audio theater,
       and automatic clip gallery.
  2. `--gpu-plan`: Zero-load VRAM & Blackwell `sm_120` pre-flight JSON planner.
  3. Content-Hashed SHA-256 Conditioning LRU Cache (repeat prompts & seed sweeps = 0.000s TE).
  4. Clean aimdo-backed subprocess Text Encoding for Qwen3-VL-32B (H3) so 14.6 GiB TE never
     conflicts with DiT/VAE VRAM and leaks zero bytes.

Usage:
  python strata_dit_serve.py --host 0.0.0.0 --port 8195
  python strata_dit_serve.py --engine h3 --gpu-plan
  python strata_dit_serve.py --engine wan22 --gpu-plan
"""
from __future__ import annotations

import argparse
import base64
from collections import OrderedDict
import concurrent.futures
import datetime
import gc
import hashlib
import hmac
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
import math
import mimetypes
import os
from pathlib import Path
import re
import secrets
import socket
import subprocess
import sys
import tempfile
import threading
import time
from types import SimpleNamespace
from urllib.parse import parse_qs, unquote, urlparse

THIS_DIR = Path(__file__).resolve().parent
COMFY_ROOT = Path(r"D:\ai\ComfyUI\ComfyUI")
OUT_ROOT = Path(r"D:\ai\video\outputs")
UPLOAD_ROOT = OUT_ROOT / "uploads"
UI_HTML_PATH = THIS_DIR / "studio_ui.html"
SDIT_H3_DEFAULT = Path(r"D:\ai\video\sdit\h3_fl2va_turbo8_v11_768p_nvfp4.sdit")
DEFAULT_S2V_NEG = (
    "色调艳丽，过曝，静态，细节模糊不清，字幕，风格，作品，画作，画面，静止，整体发灰，"
    "最差质量，低质量，JPEG压缩残留，丑陋的，残缺的，多余的手指，画得不好的手部，"
    "画得不好的脸部，畸形的，毁容的，形态畸形的肢体，手指融合，静止不动的画面，"
    "杂乱的背景，三条腿，背景人很多，倒着走"
)


def get_lan_ip() -> str:
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("8.8.8.8", 80))
        ip = s.getsockname()[0]
        s.close()
        return ip
    except Exception:
        return "127.0.0.1"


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
        if mode == "ulysses_sage3":
            plan_gpus = [
                {
                    "role": "dit_ulysses_rank0",
                    "gpu": dit_gpu,
                    "components": ["h3_fl2va_turbo4_nvfp4.sdit (10.75 GiB)", "ulysses_nvfp4_all (2.5 GiB)"],
                    "required_gb": 13.25,
                },
                {
                    "role": "dit_ulysses_rank1",
                    "gpu": peer_gpu if n_gpu > peer_gpu else dit_gpu,
                    "components": ["h3_fl2va_turbo4_nvfp4.sdit (10.75 GiB)", "ulysses_nvfp4_all (2.3 GiB)"],
                    "required_gb": 13.05,
                },
            ]
        else:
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
        modes = ["ulysses_sage3", "sage3", "dense", "hybrid", "spark20", "spark15"]
    else:
        plan_gpus = [
            {
                "role": "s2v_stage0_blocks_0_19",
                "gpu": dit_gpu,
                "components": ["wan2.2_s2v_14B_fp8_scaled blocks 0..19 + audio_enc (~8.0 GiB)", "wan_2.1_vae (0.24 GiB)", "activations (~2.5 GiB)"],
                "required_gb": 10.75,
            },
            {
                "role": "s2v_stage1_blocks_20_39",
                "gpu": peer_gpu if n_gpu > peer_gpu else dit_gpu,
                "components": ["wan2.2_s2v_14B_fp8_scaled blocks 20..39 + head (~8.0 GiB)", "wan_2.1_vae (0.24 GiB)", "activations (~2.5 GiB)"],
                "required_gb": 10.75,
            },
        ]
        modes = ["quality_20", "fast_8", "quality_int8", "fast_int8"]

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


_EXTRA_PATHS_REGISTERED = False


def _register_extra_model_paths():
    global _EXTRA_PATHS_REGISTERED
    if _EXTRA_PATHS_REGISTERED:
        return
    import folder_paths
    import yaml
    extra_yaml = COMFY_ROOT / "extra_model_paths.yaml"
    if extra_yaml.exists():
        cfg = yaml.safe_load(extra_yaml.read_text(encoding="utf-8"))
        for _sec, paths in (cfg or {}).items():
            base = paths.get("base_path", "")
            for k, v in paths.items():
                if k == "base_path":
                    continue
                for rel in str(v).splitlines():
                    if rel.strip():
                        folder_paths.add_model_folder_path(k, os.path.join(base, rel.strip()))
    _EXTRA_PATHS_REGISTERED = True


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


def _split_storyboard_prompts(prompt: str, segments: int) -> list[str]:
    """Split optional multi-shot prompts separated by a line containing `---`."""
    parts = [p.strip() for p in re.split(r"(?m)^\s*---\s*$", prompt) if p.strip()]
    if not parts:
        parts = [prompt.strip()]
    return [parts[min(i, len(parts) - 1)] for i in range(segments)]


def _load_or_create_token(cli_token: str | None) -> str:
    """Return explicit CLI token or a persistent per-machine random token stored in ~/.strata_dit_token."""
    if cli_token:
        return cli_token.strip()
    tok_path = Path.home() / ".strata_dit_token"
    if tok_path.exists():
        t = tok_path.read_text(encoding="utf-8").strip()
        if len(t) >= 16:
            return t
    t = secrets.token_urlsafe(18)
    tok_path.write_text(t + "\n", encoding="utf-8")
    return t


def _validate_uploaded_image(path_str: str | None) -> str | None:
    """Restrict image inputs strictly to verified image files inside UPLOAD_ROOT (prevents arbitrary file read)."""
    if not path_str:
        return None
    p = Path(path_str).resolve()
    root = UPLOAD_ROOT.resolve()
    if root not in p.parents or not p.is_file():
        raise ValueError("Invalid first_frame_path: must be a file uploaded via /api/upload.")
    if p.stat().st_size > 25 * 1024 * 1024:
        raise ValueError("Uploaded image exceeds 25 MB limit.")
    from PIL import Image
    with Image.open(p) as im:
        im.verify()
    return str(p)


def _encode_h3_prompt_subprocess(prompt: str, width: int, height: int, length: int, gpu: int = 1,
                                 first_frame_path: str | None = None) -> dict:
    """Encode MiniMax H3 prompt (+ optional verified upload) via JSON-args subprocess (zero code injection, 0 leaked VRAM)."""
    import torch

    with tempfile.NamedTemporaryFile(suffix=".pt", delete=False) as tf_out:
        out_path = tf_out.name
    with tempfile.NamedTemporaryFile(mode="w", suffix=".json", encoding="utf-8", delete=False) as tf_in:
        json.dump({
            "this_dir": str(THIS_DIR),
            "gpu": int(gpu),
            "prompt": str(prompt),
            "width": int(width),
            "height": int(height),
            "length": int(length),
            "first_frame_path": str(first_frame_path or ""),
            "out_path": out_path,
        }, tf_in)
        cfg_path = tf_in.name

    script = (
        "import json, sys, numpy as np\n"
        "from PIL import Image, ImageOps\n"
        "cfg = json.load(open(sys.argv[1], 'r', encoding='utf-8'))\n"
        "sys.path.insert(0, cfg['this_dir'])\n"
        "from bench_baseline import boot_comfy\n"
        "torch, _, _ = boot_comfy(cfg['gpu'])\n"
        "import nodes\n"
        "from comfy_extras.nodes_minimax_h3 import MiniMaxH3ImageToVideo\n"
        "ff_tensor = None\n"
        "if cfg['first_frame_path']:\n"
        "    im = ImageOps.exif_transpose(Image.open(cfg['first_frame_path'])).convert('RGB')\n"
        "    ff_tensor = torch.from_numpy(np.array(im, dtype=np.float32) / 255.0).unsqueeze(0)\n"
        "with torch.inference_mode():\n"
        "    clip = nodes.CLIPLoader().load_clip('qwen3vl_32b_minimax_h3-w4a8_convrot.safetensors', type='minimax', device='default')[0]\n"
        "    v_vae = nodes.VAELoader().load_vae('minimax_h3_video_vae_int8_convrot.safetensors')[0]\n"
        "    cond, _ = MiniMaxH3ImageToVideo.execute(clip, v_vae, cfg['prompt'], cfg['width'], cfg['height'], cfg['length'], first_frame=ff_tensor)\n"
        "    torch.cuda.synchronize()\n"
        "torch.save({'cond': cond, 'width': cfg['width'], 'height': cfg['height'], 'length': cfg['length']}, cfg['out_path'])\n"
    )
    try:
        proc = subprocess.run([sys.executable, "-c", script, cfg_path], capture_output=True, text=True, timeout=180)
        if proc.returncode != 0:
            raise RuntimeError(f"Qwen3-VL encode failed (rc={proc.returncode}):\n{proc.stderr[-1500:]}")
        return torch.load(out_path, weights_only=False)
    finally:
        for fp in (out_path, cfg_path):
            try:
                os.remove(fp)
            except OSError:
                pass


def _validate_uploaded_audio(path_str: str | None) -> str | None:
    """Restrict audio inputs strictly to verified WAV files inside UPLOAD_ROOT."""
    if not path_str:
        return None
    p = Path(path_str).resolve()
    root = UPLOAD_ROOT.resolve()
    if root not in p.parents or not p.is_file():
        raise ValueError("Invalid audio_path: must be a file uploaded via /api/upload_audio.")
    if p.stat().st_size > 80 * 1024 * 1024:
        raise ValueError("Uploaded audio exceeds 80 MB limit.")
    import av
    with av.open(str(p)) as c:
        if not c.streams.audio:
            raise ValueError("Uploaded file contains no audio stream.")
    return str(p)


def _encode_wan_prompt_subprocess(prompt: str, negative_prompt: str = "", gpu: int = 1) -> dict:
    """Encode Wan 2.2 UMT5 positive + negative prompt on GPU via JSON-args subprocess (zero code injection, 0 leaked VRAM)."""
    import torch

    with tempfile.NamedTemporaryFile(suffix=".pt", delete=False) as tf_out:
        out_path = tf_out.name
    with tempfile.NamedTemporaryFile(mode="w", suffix=".json", encoding="utf-8", delete=False) as tf_in:
        json.dump({
            "this_dir": str(THIS_DIR),
            "gpu": int(gpu),
            "prompt": str(prompt),
            "negative_prompt": str(negative_prompt or ""),
            "out_path": out_path,
        }, tf_in)
        cfg_path = tf_in.name

    script = (
        "import json, sys\n"
        "cfg = json.load(open(sys.argv[1], 'r', encoding='utf-8'))\n"
        "sys.path.insert(0, cfg['this_dir'])\n"
        "from bench_baseline import boot_comfy\n"
        "torch, _, _ = boot_comfy(cfg['gpu'])\n"
        "import nodes\n"
        "with torch.inference_mode():\n"
        "    clip = nodes.CLIPLoader().load_clip('umt5_xxl_fp8_e4m3fn_scaled.safetensors', type='wan', device='default')[0]\n"
        "    pos = nodes.CLIPTextEncode().encode(clip, cfg['prompt'])[0]\n"
        "    neg = nodes.CLIPTextEncode().encode(clip, cfg['negative_prompt'])[0]\n"
        "    torch.cuda.synchronize()\n"
        "torch.save({'pos': pos, 'neg': neg}, cfg['out_path'])\n"
    )
    try:
        proc = subprocess.run([sys.executable, "-c", script, cfg_path], capture_output=True, text=True, timeout=180)
        if proc.returncode != 0:
            raise RuntimeError(f"UMT5 GPU encode failed (rc={proc.returncode}):\n{proc.stderr[-1500:]}")
        return torch.load(out_path, weights_only=False)
    finally:
        for fp in (out_path, cfg_path):
            try:
                os.remove(fp)
            except OSError:
                pass


class StudioRuntime:
    """Unified multi-engine manager powering both the LAN Web Studio UI and JSON API.

    Cleanly manages VRAM across 2x RTX 5070 Ti (16 GB each) for:
      - `h3`: MiniMax H3 768p+Stereo Audio (official lightx2v v1.1_768p 8-step LoRA or pure 20-step base)
      - `s2v`: Wan2.2-S2V-14B Audio-Driven Lip-Sync (2-GPU Pipeline Parallel FP8 + Sage3, 5s-60s+ auto continuation)
    """

    def __init__(self, sdit_h3: Path,
                 dit_gpu: int = 0, peer_gpu: int = 1, cache_size: int = 32,
                 preload_engine: str = "none"):
        self.sdit_h3 = sdit_h3
        self.dit_gpu = dit_gpu
        self.peer_gpu = peer_gpu
        self.cache = LRUContentCache(cache_size)
        self.lock = threading.Lock()

        self.active_engine: str | None = None  # "h3_single", "h3_ulysses", "s2v", or None
        self._h3_single = None
        self._h3_vaes = None  # (v_vae_gpu1, a_vae_gpu1)
        self._h3_ulysses = None
        self._s2v = None
        self._s2v_vaes = None  # [(g0, v0), (g1, v1)]
        self.loaded_s = 0.0

        # Async job state for Web Studio live progress polling
        self._job_lock = threading.Lock()
        self.job = {"id": None, "state": "idle", "stage": "Ready", "progress_pct": 0, "detail": "", "result": None, "error": None}
        self._job_counter = 0

        _register_extra_model_paths()
        if preload_engine == "s2v":
            t0 = time.perf_counter()
            self._ensure_s2v(use_distill_lora=False, attn_mode="sage3")
            self.loaded_s = round(time.perf_counter() - t0, 3)
        elif preload_engine == "h3":
            t0 = time.perf_counter()
            self._ensure_h3_single()
            self.loaded_s = round(time.perf_counter() - t0, 3)

    def _set_job(self, **kw):
        with self._job_lock:
            self.job.update(kw)

    def get_job(self) -> dict:
        with self._job_lock:
            return dict(self.job)

    def _release_all(self):
        import torch
        if self._h3_ulysses is not None:
            try:
                self._h3_ulysses.close()
            except Exception:
                pass
        if self._s2v is not None:
            try:
                self._s2v.close()
            except Exception:
                pass
        self._h3_single = None
        self._h3_vaes = None
        self._h3_ulysses = None
        self._s2v = None
        self._s2v_vaes = None
        self.active_engine = None
        gc.collect()
        for g in range(torch.cuda.device_count()):
            with torch.cuda.device(g):
                torch.cuda.empty_cache()

    def _ensure_h3_single(self):
        import torch
        import nodes
        from strata_dit_h3_e2e import StrataH3Engine

        if self.active_engine == "h3_single" and self._h3_single is not None:
            return
        self._release_all()
        self._set_job(stage="Loading MiniMax H3 (1-GPU + Peer VAEs)...", progress_pct=12)
        eng = StrataH3Engine(
            self.sdit_h3, dit_gpu=self.dit_gpu, refiner_gpu=self.peer_gpu,
            attn_mode="sage3", topk_ratio=0.20, producer_chunk=8192,
            fused_rms_adaln=True, static_scales=False, use_lora=True,
        )
        vae_dev = torch.device(f"cuda:{self.peer_gpu}")
        v_vae = nodes.VAELoader().load_vae("minimax_h3_video_vae_int8_convrot.safetensors")[0]
        v_vae.device = vae_dev; v_vae.patcher.load_device = vae_dev; v_vae.first_stage_model.to(vae_dev)
        a_vae = nodes.VAELoader().load_vae("minimax_h3_audio_vae_fp32.safetensors")[0]
        a_vae.device = vae_dev; a_vae.patcher.load_device = vae_dev; a_vae.first_stage_model.to(vae_dev)
        self._h3_single = eng
        self._h3_vaes = (v_vae, a_vae)
        self.active_engine = "h3_single"

    def _ensure_h3_ulysses(self, use_lora: bool = True, attn_backend: str = "sage3", comm_mode: str = "nvfp4_all"):
        from strata_dit_h3_ulysses import DualGpuUlyssesH3
        if self.active_engine == "h3_ulysses" and self._h3_ulysses is not None:
            self._h3_ulysses.use_lora = use_lora
            self._h3_ulysses.m0.use_lora = use_lora
            self._h3_ulysses.m1.use_lora = use_lora
            self._h3_ulysses.attn_backend = attn_backend
            if self._h3_ulysses.comm_mode != comm_mode:
                self._h3_ulysses.comm_mode = comm_mode
                self._h3_ulysses._bufs = None
            return
        self._release_all()
        self._set_job(stage=f"Loading MiniMax H3 (2-GPU Ulysses {attn_backend})...", progress_pct=12)
        self._h3_ulysses = DualGpuUlyssesH3(
            self.sdit_h3, comm_mode=comm_mode, num_chunks=7,
            fused_rms_adaln=True, static_scales=False, use_lora=use_lora,
            attn_backend=attn_backend,
        )
        self.active_engine = "h3_ulysses"

    def _ensure_s2v(self, use_distill_lora: bool = True, attn_mode: str = "sage3", parallel_cfg: bool = False):
        import torch
        import nodes
        from strata_dit_s2v_e2e import DualGpuCfgWanS2V, SDIT_S2V_DEFAULT, WAN_VAE_NAME

        if (
            self.active_engine == "s2v"
            and self._s2v is not None
            and self._s2v.parallel_cfg == bool(parallel_cfg)
        ):
            self._s2v.configure(use_distill_lora=use_distill_lora, attn_mode=attn_mode)
            return
        self._release_all()
        tag = "2-GPU Parallel CFG NVFP4" if parallel_cfg else "Blackwell NVFP4 .sdit"
        self._set_job(stage=f"Loading Wan2.2-S2V-14B ({tag})...", progress_pct=12)
        self._s2v = DualGpuCfgWanS2V(
            sdit_path=SDIT_S2V_DEFAULT,
            gpu0=self.dit_gpu, gpu1=self.peer_gpu,
            use_distill_lora=use_distill_lora, attn_mode=attn_mode,
            parallel_cfg=parallel_cfg,
        )
        vaes = []
        for g_idx in (self.dit_gpu, self.peer_gpu):
            vdev = torch.device(f"cuda:{g_idx}")
            vm = nodes.VAELoader().load_vae(WAN_VAE_NAME)[0]
            vm.device = vdev; vm.patcher.load_device = vdev; vm.first_stage_model.to(vdev)
            vaes.append((g_idx, vm))
        self._s2v_vaes = vaes
        self.active_engine = "s2v"

    def _decode_h3_dual_vae(self, v_lat, a_lat, length: int, encode_tail_frames: int = 0):
        """Dual-GPU Temporal-Tile H3 Video VAE (56.27 dB PSNR, 5.9s) + Audio VAE.
        If encode_tail_frames > 0 (e.g. 5), also encodes the tail frames & matching stereo audio
        as `minimax_keyframes` anchor latents before releasing VAEs!
        """
        import torch
        import nodes
        from comfy_extras.nodes_audio import vae_decode_audio
        from comfy_extras.nodes_minimax_h3 import _encode_ref_audio

        vaes = []
        for g_idx in (self.dit_gpu, self.peer_gpu):
            vdev = torch.device(f"cuda:{g_idx}")
            vm = nodes.VAELoader().load_vae("minimax_h3_video_vae_int8_convrot.safetensors")[0]
            vm.device = vdev; vm.patcher.load_device = vdev; vm.first_stage_model.to(vdev)
            vaes.append(vm)
        a_dev = torch.device(f"cuda:{self.peer_gpu}")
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
        tv0 = time.perf_counter()
        if T_lat >= 25:
            mid_t = ((T_lat // 2) // 4) * 4 + 3
            rpad, lov, blend_f = 2, 4, 4
            c0 = v_lat[:, :, :mid_t + rpad]
            c1 = v_lat[:, :, mid_t - lov:]
            with concurrent.futures.ThreadPoolExecutor(2) as ex:
                f0 = ex.submit(_dec_v, 0, c0)
                f1 = ex.submit(_dec_v, 1, c1)
                o0, o1 = f0.result(), f1.result()
            keep0 = len(o0) - rpad * 4
            s_start = keep0 - blend_f // 2
            s_end = s_start + blend_f
            o1_off = len(o1) - (length - s_start)
            bw = torch.linspace(0.0, 1.0, blend_f + 2)[1:-1].view(blend_f, 1, 1, 1)
            blended = o0[s_start:s_end] * (1.0 - bw) + o1[o1_off:o1_off + blend_f] * bw
            imgs = torch.cat([o0[:s_start], blended, o1[o1_off + blend_f:]], dim=0)
        else:
            imgs = _dec_v(1, v_lat)
        tv = time.perf_counter() - tv0

        with torch.no_grad():
            torch.cuda.set_device(self.peer_gpu)
            ta0 = time.perf_counter()
            aud = vae_decode_audio(a_vae, {"samples": a_lat})
            torch.cuda.synchronize(self.peer_gpu)
            ta = time.perf_counter() - ta0

        tail_kf = None
        if encode_tail_frames > 0:
            with torch.no_grad():
                torch.cuda.set_device(self.peer_gpu)
                tail_v = imgs[-encode_tail_frames:].clamp(0, 1)
                v_cond_lat = vaes[1].encode(tail_v).cpu()
                sr = int(aud["sample_rate"])
                ov_s = max(1, round(sr * encode_tail_frames / 24.0))
                tail_aud = {"waveform": aud["waveform"][..., -ov_s:].contiguous(), "sample_rate": sr}
                a_cond_lat, _ = _encode_ref_audio(a_vae, tail_aud)
                tail_kf = {"resolved_frame_index": 0, "latent": v_cond_lat, "audio_latent": a_cond_lat.cpu()}

        del vaes, a_vae
        gc.collect()
        for g in range(torch.cuda.device_count()):
            with torch.cuda.device(g):
                torch.cuda.empty_cache()
        return imgs, aud, tv, ta, tail_kf

    @staticmethod
    def _build_h3_cond_rows(keyframes: list[dict] | None, seed: int):
        """Build exact MiniMax H3 cond_video_rows & cond_audio_rows from minimax_keyframes."""
        import torch
        from comfy.ldm.minimax.model import patchify_video, pack_audio, VISUAL_COND_TIMESTEP, AUDIO_COND_TIMESTEP
        if not keyframes:
            return None, None
        v_rows, a_rows = [], []
        for kf in keyframes:
            if kf.get("latent") is not None:
                r = patchify_video(kf["latent"].float(), (1, 2, 2))
                if VISUAL_COND_TIMESTEP < 1.0:
                    gen = torch.Generator("cpu").manual_seed(int(seed))
                    r = VISUAL_COND_TIMESTEP * r + (1.0 - VISUAL_COND_TIMESTEP) * torch.randn(r.shape, generator=gen, dtype=torch.float32)
                v_rows.append(r)
            if kf.get("audio_latent") is not None:
                r = pack_audio(kf["audio_latent"].float())
                if AUDIO_COND_TIMESTEP < 1.0:
                    gen = torch.Generator("cpu").manual_seed(int(seed) + 1)
                    r = AUDIO_COND_TIMESTEP * r + (1.0 - AUDIO_COND_TIMESTEP) * torch.randn(r.shape, generator=gen, dtype=torch.float32)
                a_rows.append(r)
        return (torch.cat(v_rows, dim=0) if v_rows else None), (torch.cat(a_rows, dim=0) if a_rows else None)

    def _generate_h3(self, req: dict) -> dict:
        import torch
        import comfy.sample
        import comfy.samplers
        import comfy.model_sampling
        import comfy.k_diffusion.sampling as k_sampling
        from comfy.ldm.minimax.model import PackedLayout, rope_rotation_table
        from comfy_extras.nodes_minimax_h3 import _empty_av_latent, align_frame_count, _encode_ref_audio
        from comfy_extras.nodes_audio import vae_decode_audio
        from strata_dit_h3_e2e import save_mp4_av

        t_wall0 = time.perf_counter()
        raw_prompt = str(req.get("prompt", ""))[:4000]
        if not raw_prompt.strip():
            raise ValueError("Prompt must not be empty.")
        first_frame_path = _validate_uploaded_image(req.get("first_frame_path"))
        mode = req.get("mode", "dense")
        base_seed = int(req.get("seed", 2027))
        steps = max(2, min(30, int(req.get("steps", 8))))
        width = max(256, min(1920, int(req.get("width", 1344))))
        height = max(256, min(1088, int(req.get("height", 768))))
        length = align_frame_count(max(5, min(362, int(req.get("length", 124)))))
        segments = max(1, min(8, int(req.get("segments", 1))))
        use_lora = bool(req.get("use_lora", True))
        decode_vae = bool(req.get("decode_vae", True))
        dense_steps = int(req.get("dense_steps", 2))
        dense_blocks = {int(x) for x in str(req.get("dense_blocks", "")).split(",") if x.strip()}
        seg_prompts = _split_storyboard_prompts(raw_prompt, segments)
        ov_frames = 5  # H3 native 5-frame + stereo-audio anchor overlap!

        total_te_s = total_ref_s = total_dit_s = total_vae_v_s = total_vae_a_s = 0.0
        all_step_times = []
        any_cache_hit = False
        last_cache_key = ""
        peak_gb = 0.0
        all_imgs = None
        all_wf = None
        aud_sr = 44100
        next_keyframes = None
        is_ulysses = mode in ("ulysses_sage3", "ulysses_int8", "ulysses_int8_bf16")

        for seg_i in range(segments):
            seg_prompt = seg_prompts[seg_i]
            seg_seed = base_seed + seg_i
            seg_ff = first_frame_path if seg_i == 0 else None
            ff_hash = _sha256_file(seg_ff)
            seg_prefix = f"[Seg {seg_i+1}/{segments}] " if segments > 1 else ""

            # 1. Text encode (cached by prompt + optional verified first frame; segments 2..N hit cache in 0.0s!)
            key_raw = json.dumps({
                "e": "h3_text", "p": seg_prompt, "ff": ff_hash,
                "w": width, "h": height, "l": length,
            }, sort_keys=True)
            cache_key = hashlib.sha256(key_raw.encode("utf-8")).hexdigest()[:24]
            last_cache_key = cache_key
            text_cached = self.cache.get(cache_key)
            if text_cached is not None:
                any_cache_hit = True
            else:
                self._set_job(stage=f"{seg_prefix}Encoding Prompt (Qwen3-VL-32B)...", progress_pct=int(100 * seg_i / segments) + 3, detail="Running Qwen3-VL on GPU 1")
                t_te0 = time.perf_counter()
                if self.active_engine in ("h3_ulysses", "s2v"):
                    self._release_all()
                elif self.active_engine == "h3_single" and self._h3_vaes is not None:
                    self._h3_vaes[0].first_stage_model.to("cpu")
                    self._h3_vaes[1].first_stage_model.to("cpu")
                    with torch.cuda.device(self.peer_gpu):
                        torch.cuda.empty_cache()
                cond_data = _encode_h3_prompt_subprocess(seg_prompt, width, height, length, gpu=self.peer_gpu, first_frame_path=seg_ff)
                cond = cond_data["cond"]
                if self.active_engine == "h3_single" and self._h3_vaes is not None:
                    vae_dev = torch.device(f"cuda:{self.peer_gpu}")
                    self._h3_vaes[0].first_stage_model.to(vae_dev)
                    self._h3_vaes[1].first_stage_model.to(vae_dev)
                total_te_s += time.perf_counter() - t_te0
                text_cached = {
                    "text_raw": cond[0][0],
                    "text_tags": cond[0][1].get("minimax_token_tags", None),
                    "init_keyframes": cond[0][1].get("minimax_keyframes", None),
                    "text_refined_lora": None,
                    "text_refined_base": None,
                }
                self.cache.put(cache_key, text_cached)

            # 2. Ensure DiT engine loaded
            if is_ulysses:
                ab = "int8" if mode in ("ulysses_int8", "ulysses_int8_bf16") else "sage3"
                cm = "bf16_all" if mode == "ulysses_int8_bf16" else ("int8_all" if mode == "ulysses_int8" else "nvfp4_all")
                self._ensure_h3_ulysses(use_lora=use_lora, attn_backend=ab, comm_mode=cm)
                eng = self._h3_ulysses
                dit_dev = eng.devices[0]
                inv_freq = eng.m0.g["rope.inv_freq"]
            else:
                self._ensure_h3_single()
                eng = self._h3_single
                eng.use_lora = use_lora
                if mode == "sage3":
                    eng.attn_mode, eng.dense_steps, eng.dense_blocks = "sage3", 0, set()
                elif mode == "dense":
                    eng.attn_mode, eng.dense_steps, eng.dense_blocks = "dense", 0, set()
                elif mode == "hybrid":
                    eng.attn_mode, eng.topk_ratio, eng.dense_steps = "hybrid", 0.20, max(dense_steps, 2)
                    eng.dense_blocks = dense_blocks or {0, 1, 48, 49}
                elif mode == "spark20":
                    eng.attn_mode, eng.topk_ratio, eng.dense_steps, eng.dense_blocks = "spark", 0.20, 0, set()
                elif mode == "spark15":
                    eng.attn_mode, eng.topk_ratio, eng.dense_steps, eng.dense_blocks = "spark", 0.15, 0, set()
                else:
                    raise ValueError(f"Unsupported H3 mode: {mode}")
                dit_dev = eng.device
                inv_freq = eng.g["rope.inv_freq"]

            ref_slot = "text_refined_lora" if use_lora else "text_refined_base"
            if text_cached.get(ref_slot) is None:
                t_ref0 = time.perf_counter()
                with torch.inference_mode():
                    text_cached[ref_slot] = eng.preprocess_text_embeds(text_cached["text_raw"]).cpu()
                    torch.cuda.synchronize(dit_dev)
                total_ref_s += time.perf_counter() - t_ref0

            # 3. Build PackedLayout + RoPE for this segment (with optional fl2va / 5-frame+audio continuation keyframes!)
            empty_lat, frame_count = _empty_av_latent(width, height, length)
            v_empty, a_empty = empty_lat["samples"].tensors
            v_shape, a_shape = tuple(v_empty.shape), tuple(a_empty.shape)
            v_numel = math.prod(v_shape)

            seg_keyframes = next_keyframes if seg_i > 0 else text_cached.get("init_keyframes")
            cond_v_rows, cond_a_rows = self._build_h3_cond_rows(seg_keyframes, seg_seed)

            layout = PackedLayout(
                text_cached["text_raw"].shape[1], v_shape[2], v_shape[3], v_shape[4], a_shape[-1],
                keyframes=seg_keyframes,
            )
            pos = layout.position_ids.to(torch.float32).to(dit_dev)
            per_axis = pos.unsqueeze(-1) * inv_freq.view(1, 1, -1)
            t_f, h_f, w_f = per_axis.unbind(dim=1)
            half = torch.cat((t_f, h_f, w_f), dim=-1)
            angles = torch.cat((half, half), dim=-1)
            rope_freqs_cpu = rope_rotation_table(angles, torch.bfloat16).cpu()
            del pos, per_axis, t_f, h_f, w_f, half, angles

            ms = comfy.model_sampling.ModelSamplingDiscreteFlow()
            ms.set_parameters(shift=12.0, multiplier=1.0)
            sigmas = comfy.samplers.simple_scheduler(ms, steps).to(dit_dev)

            torch.cuda.set_device(dit_dev)  # the previous segment's VAE step leaves the peer GPU selected
            text_refined = text_cached[ref_slot].to(dit_dev)
            rope_arg = rope_freqs_cpu if is_ulysses else rope_freqs_cpu.to(dit_dev)
            text_tags = text_cached["text_tags"]

            eng.reset_sampling_state()
            torch.cuda.reset_peak_memory_stats(self.dit_gpu)
            seg_base_pct = int(92 * seg_i / segments)
            seg_span_pct = int(92 / segments)
            self._set_job(stage=f"{seg_prefix}DiT Step 0/{steps}", progress_pct=seg_base_pct + 4, detail=f"{mode} · {width}×{height} · {frame_count}f")

            with torch.inference_mode():
                noise_nested = comfy.sample.prepare_noise(empty_lat["samples"], seg_seed)
                n_v, n_a = noise_nested.tensors
                x0_flat = torch.cat([n_v.reshape(1, -1), n_a.reshape(1, -1)], dim=1).to(dit_dev, dtype=torch.float32) * sigmas[0]

                step_idx = [0]
                step_times = []

                def denoiser(x_flat, sigma_tensor, **_kw):
                    t_s0 = time.perf_counter()
                    sv = float(sigma_tensor.flatten()[0])
                    vx = x_flat[:, :v_numel].view(v_shape)
                    ax = x_flat[:, v_numel:].view(a_shape)
                    vo, ao = eng.forward_step(
                        vx, ax, sv, text_refined, text_tags, layout, rope_arg, step_idx[0],
                        cond_video_rows=cond_v_rows, cond_audio_rows=cond_a_rows,
                    )
                    model_out = torch.cat([vo.reshape(1, -1), ao.reshape(1, -1)], dim=1).to(x_flat.dtype)
                    denoised = x_flat - sv * model_out
                    torch.cuda.synchronize(dit_dev)
                    dt = round(time.perf_counter() - t_s0, 3)
                    step_times.append(dt)
                    step_idx[0] += 1
                    done = step_idx[0]
                    pct = seg_base_pct + int(seg_span_pct * 0.80 * done / max(1, steps))
                    rem_steps = (steps - done) + (segments - seg_i - 1) * steps
                    eta = round(dt * rem_steps + (segments - seg_i) * 7.5, 1)
                    self._set_job(
                        stage=f"{seg_prefix}DiT Step {done}/{steps} ({dt:.2f} s/it)",
                        progress_pct=min(94, pct),
                        detail=f"{mode} · ETA ~{eta:.0f}s",
                    )
                    return denoised

                class _Wrap:
                    inner_model = SimpleNamespace(model_patcher=SimpleNamespace(get_model_object=lambda _n: None))
                    def __call__(self, x_flat, sigma_tensor, **_kw):
                        return denoiser(x_flat, sigma_tensor, **_kw)

                t_dit0 = time.perf_counter()
                out_flat = k_sampling.sample_res_multistep(_Wrap(), x0_flat, sigmas, disable=True)
                torch.cuda.synchronize(dit_dev)
                total_dit_s += time.perf_counter() - t_dit0
                all_step_times.extend(step_times)

                v_lat = out_flat[:, :v_numel].view(v_shape).float().cpu()
                a_lat = (out_flat[:, v_numel:].view(a_shape).float() / eng.audio_scale).cpu()

            del text_refined, rope_arg, cond_v_rows, cond_a_rows, x0_flat, out_flat, denoiser, _Wrap, inv_freq
            peak_gb = max(peak_gb, round(torch.cuda.max_memory_allocated(self.dit_gpu) / (1024 ** 3), 2))

            if decode_vae or segments > 1:
                need_tail = ov_frames if (seg_i < segments - 1) else 0
                self._set_job(
                    stage=f"{seg_prefix}Decoding Video + Stereo Audio VAE...",
                    progress_pct=min(95, seg_base_pct + int(seg_span_pct * 0.90)),
                    detail="Dual-GPU temporal-tile VAE" if is_ulysses else "Peer GPU 1 VAE",
                )
                if is_ulysses:
                    # Drop local `eng` reference BEFORE _release_all() so both 10.75 GiB GPU slabs actually free!
                    del eng
                    self._release_all()
                    seg_imgs, seg_aud, tv, ta, tail_kf = self._decode_h3_dual_vae(v_lat, a_lat, frame_count, encode_tail_frames=need_tail)
                else:
                    v_vae, a_vae = self._h3_vaes
                    with torch.no_grad():
                        torch.cuda.set_device(self.peer_gpu)
                        tv0 = time.perf_counter()
                        seg_imgs = v_vae.decode(v_lat)
                        torch.cuda.synchronize(self.peer_gpu)
                        tv = time.perf_counter() - tv0
                        if seg_imgs.ndim == 5:
                            seg_imgs = seg_imgs.reshape(-1, *seg_imgs.shape[-3:])
                        seg_imgs = seg_imgs.cpu()
                        ta0 = time.perf_counter()
                        seg_aud = vae_decode_audio(a_vae, {"samples": a_lat})
                        torch.cuda.synchronize(self.peer_gpu)
                        ta = time.perf_counter() - ta0
                        tail_kf = None
                        if need_tail > 0:
                            v_cond_lat = v_vae.encode(seg_imgs[-need_tail:].clamp(0, 1)).cpu()
                            sr_t = int(seg_aud["sample_rate"])
                            ov_s = max(1, round(sr_t * need_tail / 24.0))
                            tail_aud = {"waveform": seg_aud["waveform"][..., -ov_s:].contiguous(), "sample_rate": sr_t}
                            a_cond_lat, _ = _encode_ref_audio(a_vae, tail_aud)
                            tail_kf = {"resolved_frame_index": 0, "latent": v_cond_lat, "audio_latent": a_cond_lat.cpu()}
                total_vae_v_s += tv
                total_vae_a_s += ta
                next_keyframes = [tail_kf] if tail_kf is not None else None

                # Seamless seam splice:
                # 1) Hard cut after the 5 exact anchor frames (NO 5-frame crossfade -> eliminates fast-motion foot ghosting!).
                # 2) Per-RGB-channel gain+offset exposure calibration from the 5 anchor frames (eliminates 5s brightness jump!).
                # 3) Short 30 ms stereo audio boundary crossfade (eliminates click/pop without 208 ms double-echo!).
                aud_sr = int(seg_aud["sample_rate"])
                seg_wf = seg_aud["waveform"].float().cpu()
                if all_imgs is None:
                    all_imgs = seg_imgs
                    all_wf = seg_wf
                else:
                    ref_ov = all_imgs[-ov_frames:].float()
                    cur_ov = seg_imgs[:ov_frames].float()
                    ref_m = ref_ov.mean(dim=(0, 1, 2), keepdim=True)
                    cur_m = cur_ov.mean(dim=(0, 1, 2), keepdim=True)
                    ref_s = ref_ov.std(dim=(0, 1, 2), keepdim=True).clamp(min=1e-4)
                    cur_s = cur_ov.std(dim=(0, 1, 2), keepdim=True).clamp(min=1e-4)
                    gain = (ref_s / cur_s).clamp(0.88, 1.12)
                    bias = (ref_m - cur_m * gain).clamp(-0.06, 0.06)
                    seg_tail = (seg_imgs[ov_frames:].float() * gain + bias).clamp(0.0, 1.0).to(all_imgs.dtype)
                    all_imgs = torch.cat([all_imgs, seg_tail], dim=0)

                    ov_s = min(round(aud_sr * ov_frames / 24.0), all_wf.shape[-1], seg_wf.shape[-1])
                    fade_s = min(round(aud_sr * 0.03), ov_s, seg_wf.shape[-1] - ov_s)
                    if fade_s > 16:
                        aw = torch.linspace(0.0, 1.0, fade_s).view(1, 1, fade_s)
                        a_blend = all_wf[..., -fade_s:] * (1.0 - aw) + seg_wf[..., ov_s - fade_s:ov_s] * aw
                        all_wf = torch.cat([all_wf[..., :-fade_s], a_blend, seg_wf[..., ov_s:]], dim=-1)
                    else:
                        all_wf = torch.cat([all_wf, seg_wf[..., ov_s:]], dim=-1)

        out_mp4 = None
        media_url = None
        mux_s = 0.0
        total_frames = int(all_imgs.shape[0]) if all_imgs is not None else length
        if decode_vae and all_imgs is not None:
            OUT_ROOT.mkdir(parents=True, exist_ok=True)
            slug = re.sub(r"[^a-zA-Z0-9]+", "_", seg_prompts[0][:24]).strip("_").lower() or "clip"
            seg_tag = f"_{segments}x" if segments > 1 else ""
            # Always write strictly inside OUT_ROOT (ignore any untrusted user out_path!)
            out_path = OUT_ROOT / f"h3_{mode}{seg_tag}_{slug}_s{base_seed}_{int(time.time())}.mp4"
            out_path.parent.mkdir(parents=True, exist_ok=True)
            self._set_job(stage="Encoding H.264 NVENC + AAC Stereo...", progress_pct=97, detail=out_path.name)
            tm0 = time.perf_counter()
            out_mp4 = str(save_mp4_av(all_imgs, out_path, fps=24.0, audio={"waveform": all_wf, "sample_rate": aud_sr}, save_keyframes=False))
            mux_s = time.perf_counter() - tm0
            del all_imgs, all_wf
            with torch.cuda.device(self.peer_gpu):
                torch.cuda.empty_cache()
            try:
                rel = Path(out_mp4).resolve().relative_to(OUT_ROOT.resolve()).as_posix()
                media_url = f"/media/{rel}"
            except Exception:
                media_url = None

        wall_s = time.perf_counter() - t_wall0
        steady = sum(all_step_times) / max(1, len(all_step_times))
        return {
            "engine": "h3", "mode": mode, "seed": base_seed, "steps": steps, "segments": segments, "use_lora": use_lora,
            "resolution": [width, height, total_frames],
            "cond_cache_hit": any_cache_hit, "cond_cache_key": last_cache_key,
            "out_mp4": out_mp4, "out_name": Path(out_mp4).name if out_mp4 else None, "media_url": media_url,
            "timings": {
                "te_s": round(total_te_s, 3), "refiner_s": round(total_ref_s, 3),
                "dit_s": round(total_dit_s, 3), "dit_steady_s_per_it": round(steady, 3),
                "dit_steps_s": all_step_times,
                "video_vae_s": round(total_vae_v_s, 3), "audio_vae_s": round(total_vae_a_s, 3),
                "mp4_mux_s": round(mux_s, 3), "wall_s": round(wall_s, 3),
            },
            "peak_dit_vram_gb": peak_gb,
            "cache_stats": self.cache.stats(),
        }

    def _generate_s2v(self, req: dict) -> dict:
        import torch
        import numpy as np
        from PIL import Image
        import comfy.sample
        import comfy.samplers
        import comfy.model_sampling
        import comfy.latent_formats
        from comfy_extras.nodes_audio_encoder import AudioEncoderLoader, AudioEncoderEncode
        from comfy_extras.nodes_wan import wan_sound_to_video
        from strata_dit_s2v_e2e import (
            S2V_AUDIO_ENC_NAME, load_audio_file, decode_wan_dual_vae, save_mp4_s2v,
        )

        t_wall0 = time.perf_counter()
        raw_prompt = str(req.get("prompt", ""))[:4000]
        if not raw_prompt.strip():
            raise ValueError("Prompt must not be empty.")
        neg_prompt = str(req.get("negative_prompt", DEFAULT_S2V_NEG))[:2000]
        first_frame_path = _validate_uploaded_image(req.get("first_frame_path"))
        if not first_frame_path:
            raise ValueError("Wan2.2-S2V-14B requires a reference/first-frame image (upload via /api/upload).")
        audio_path = _validate_uploaded_audio(req.get("audio_path"))
        if not audio_path:
            raise ValueError("Wan2.2-S2V-14B requires an uploaded audio file (WAV/MP3/M4A via /api/upload_audio).")

        mode = req.get("mode", "fast_4")
        use_distill = mode in ("fast_4", "fast_8", "fast_int8")
        attn_mode = "dense" if mode in ("quality_int8", "fast_int8") else "sage3"
        base_seed = int(req.get("seed", 42))
        default_steps = 4 if use_distill else 20
        default_cfg = 1.0 if use_distill else 6.0
        steps = max(4, min(40, int(req.get("steps", default_steps))))
        cfg = max(1.0, min(10.0, float(req.get("cfg", default_cfg))))
        width = max(256, min(1280, (int(req.get("width", 832)) // 16) * 16))
        height = max(256, min(720, (int(req.get("height", 480)) // 16) * 16))
        # Official WanSoundImageToVideo window size: 77 -> 20 latent frames = 80 audio frames (5.0s @ 16fps)
        win_len = ((max(29, min(97, int(req.get("length", 77)))) - 1) // 4) * 4 + 1
        win_audio_frames = (((win_len - 1) // 4) + 1) * 4  # exact batch_frames = 80 for win_len=77
        decode_vae = bool(req.get("decode_vae", True))

        # 1. Decode uploaded audio & determine window count (auto-match full audio length up to 14 windows ~70s!)
        orig_audio = load_audio_file(audio_path, target_sr=48000)
        aud_dur_s = float(orig_audio["waveform"].shape[-1]) / float(orig_audio["sample_rate"])
        req_segments = int(req.get("segments", 0))
        if req_segments > 0:
            n_windows = max(1, min(14, req_segments))
        else:
            n_windows = max(1, min(14, math.ceil((aud_dur_s * 16.0) / float(win_audio_frames))))
        seg_prompts = _split_storyboard_prompts(raw_prompt, n_windows)

        # 2. Pre-encode any uncached UMT5 prompts on CLEAN GPU 1!
        # Note: in single-GPU NVFP4 mode (`fast_4`), GPU 1 ONLY holds the tiny 0.24 GiB VAE -> UMT5 fits on GPU 1 WITHOUT unloading GPU 0!
        # Only release if GPU 1 holds a heavy model (e.g. parallel_cfg S2V or H3 Ulysses).
        total_te_s = total_dit_s = total_vae_s = 0.0
        any_cache_hit = False
        last_cache_key = ""
        for sp in seg_prompts:
            tk = hashlib.sha256(json.dumps({"e": "s2v_txt", "p": sp, "n": neg_prompt}, sort_keys=True).encode()).hexdigest()[:24]
            if self.cache.get(tk) is None:
                self._set_job(stage="Encoding Prompt (UMT5 GPU)...", progress_pct=4)
                t_te0 = time.perf_counter()
                if self.active_engine == "h3_ulysses" or (self.active_engine == "s2v" and self._s2v is not None and self._s2v.parallel_cfg):
                    self._release_all()
                enc = _encode_wan_prompt_subprocess(sp, negative_prompt=neg_prompt, gpu=self.peer_gpu)
                total_te_s += time.perf_counter() - t_te0
                self.cache.put(tk, {"pos": enc["pos"], "neg": enc["neg"]})
            else:
                any_cache_hit = True

        # 3. Encode ENTIRE uploaded audio once with wav2vec2_large_english_fp16 (~0.7s) BEFORE loading 2-GPU parallel CFG!
        use_parallel_cfg = (cfg > 1.01)
        t_aud0 = time.perf_counter()
        self._set_job(stage=f"Encoding Audio ({aud_dur_s:.1f}s via wav2vec2)...", progress_pct=10)
        aud_16k = load_audio_file(audio_path, target_sr=16000)
        if use_parallel_cfg and not (self.active_engine == "s2v" and self._s2v is not None and self._s2v.parallel_cfg):
            self._release_all()
        with torch.inference_mode():
            free_b, _ = torch.cuda.mem_get_info(self.peer_gpu)
            ae_model = AudioEncoderLoader.execute(S2V_AUDIO_ENC_NAME)[0]
            if free_b < 2.5 * (1024 ** 3):
                # Both GPUs already hold parallel CFG S2V -> run tiny wav2vec2 cleanly on CPU (~1.5s, 0 OOM!)
                ae_model.load_device = torch.device("cpu")
                ae_model.offload_device = torch.device("cpu")
                ae_model.model.to("cpu")
            else:
                torch.cuda.set_device(self.peer_gpu)
            aud_enc_out = AudioEncoderEncode.execute(ae_model, aud_16k)[0]
            del ae_model, aud_16k
            torch.cuda.empty_cache()
        total_te_s += time.perf_counter() - t_aud0

        # 4. Load Blackwell NVFP4 Wan2.2-S2V-14B (1-GPU for fast_4, 2-GPU Parallel CFG for quality_20!)
        self._ensure_s2v(use_distill_lora=use_distill, attn_mode=attn_mode, parallel_cfg=use_parallel_cfg)
        s2v = self._s2v
        vae_gpu1 = self._s2v_vaes[1][1]

        # 5. Prepare Reference Image tensor [1, H, W, 3] with EXIF orientation fix & aspect-ratio-preserving center crop
        from PIL import ImageOps
        with Image.open(first_frame_path) as raw_im:
            im = ImageOps.fit(
                ImageOps.exif_transpose(raw_im).convert("RGB"),
                (width, height),
                method=Image.LANCZOS,
                centering=(0.5, 0.5),
            )
        ref_img = torch.from_numpy(np.array(im, dtype=np.float32) / 255.0).unsqueeze(0)

        from comfy.extra_samplers.uni_pc import sample_unipc

        lat_fmt = comfy.latent_formats.Wan21()
        ms = comfy.model_sampling.ModelSamplingDiscreteFlow()
        # Official ComfyUI Wan2.2-S2V template: ModelSamplingSD3(shift=8.0) + uni_pc/simple!
        ms.set_parameters(shift=8.0, multiplier=1000)
        sigmas_cpu = comfy.samplers.simple_scheduler(ms, steps)

        all_step_times = []
        p0 = p1 = 0.0
        win_latents = []
        prev_motion_lat = None
        frame_offset = 0

        for win_i in range(n_windows):
            seg_prompt = seg_prompts[win_i]
            seg_seed = base_seed + win_i
            seg_prefix = f"[Win {win_i+1}/{n_windows}] " if n_windows > 1 else ""
            seg_base_pct = int(86 * win_i / n_windows) + 6
            seg_span_pct = int(86 / n_windows)

            tk = hashlib.sha256(json.dumps({"e": "s2v_txt", "p": seg_prompt, "n": neg_prompt}, sort_keys=True).encode()).hexdigest()[:24]
            last_cache_key = tk
            tc = self.cache.get(tk)

            # Build exact ComfyUI WanSoundImageToVideo / Extend conditioning
            with torch.inference_mode():
                torch.cuda.set_device(self.peer_gpu)
                pos_c, neg_c, out_lat, next_offset = wan_sound_to_video(
                    tc["pos"], tc["neg"], vae_gpu1, width, height, win_len, 1,
                    frame_offset=frame_offset,
                    ref_image=ref_img,
                    audio_encoder_output=aud_enc_out,
                    ref_motion_latent=prev_motion_lat,
                )
                torch.cuda.empty_cache()
            frame_offset = next_offset

            pos_d = pos_c[0][1]
            neg_d = neg_c[0][1]
            ctx_pos = pos_c[0][0].to(torch.bfloat16)
            ctx_neg = neg_c[0][0].to(torch.bfloat16)
            ae_pos = pos_d.get("audio_embed", None)
            ae_neg = neg_d.get("audio_embed", None)
            ref_lat_raw = pos_d["reference_latents"][-1] if pos_d.get("reference_latents") else None
            ref_lat = lat_fmt.process_in(ref_lat_raw.float()) if ref_lat_raw is not None else None
            ctrl_raw = pos_d.get("control_video", None)
            ctrl_vid = lat_fmt.process_in(ctrl_raw.float()) if ctrl_raw is not None else None
            rm_raw = pos_d.get("reference_motion", None)
            ref_motion = lat_fmt.process_in(rm_raw.float()) if rm_raw is not None else None

            empty_shape = tuple(out_lat["samples"].shape)
            s2v.clear_clip_cache()
            torch.cuda.set_device(self.dit_gpu)
            torch.cuda.reset_peak_memory_stats(self.dit_gpu)
            torch.cuda.reset_peak_memory_stats(self.peer_gpu)
            self._set_job(stage=f"{seg_prefix}S2V NVFP4 uni_pc (0/{steps})", progress_pct=seg_base_pct, detail=f"{mode} · shift=8 · cfg={cfg} · {width}×{height}")

            with torch.inference_mode():
                noise = comfy.sample.prepare_noise(torch.zeros(empty_shape), seg_seed)
                sigmas_dev = sigmas_cpu.to(s2v.dev0, dtype=torch.float32)
                x0 = (noise * sigmas_cpu[0]).to(s2v.dev0, dtype=torch.float32)
                step_times = []
                step_idx = [0]

                def _s2v_denoiser(x_cur, sigma_tensor, **_kw):
                    t_s0 = time.perf_counter()
                    sv = float(sigma_tensor.flatten()[0])
                    t_val = sv * 1000.0
                    v_pred = s2v.forward_cfg(
                        x_cur, t_val, ctx_pos, ctx_neg, cfg,
                        ae_pos=ae_pos, ae_neg=ae_neg, ref_lat=ref_lat,
                        ctrl_vid=ctrl_vid, ref_motion=ref_motion,
                    )
                    # CONST flow denoised = x - sigma * v_pred (matches ComfyUI ModelSamplingDiscreteFlow!)
                    denoised = x_cur - sv * v_pred
                    del v_pred
                    torch.cuda.synchronize(s2v.dev0)
                    dt = round(time.perf_counter() - t_s0, 3)
                    step_times.append(dt)
                    step_idx[0] += 1
                    done = step_idx[0]
                    rem_steps = max(0, steps - done) + (n_windows - win_i - 1) * steps
                    self._set_job(
                        stage=f"{seg_prefix}S2V NVFP4 Step {done}/{steps} ({dt:.2f} s/it)",
                        progress_pct=min(92, seg_base_pct + int(seg_span_pct * done / max(1, steps))),
                        detail=f"Blackwell NVFP4 uni_pc · ETA ~{dt * rem_steps + 5.0:.0f}s",
                    )
                    return denoised

                t_dit0 = time.perf_counter()
                x_out = sample_unipc(_s2v_denoiser, x0, sigmas_dev, extra_args={}, disable=True)
                torch.cuda.synchronize(s2v.dev0)
                total_dit_s += time.perf_counter() - t_dit0
                all_step_times.extend(step_times)
                v_lat = lat_fmt.process_out(x_out).float().cpu()

            p0 = max(p0, round(torch.cuda.max_memory_allocated(self.dit_gpu) / (1024 ** 3), 2))
            p1 = max(p1, round(torch.cuda.max_memory_allocated(self.peer_gpu) / (1024 ** 3), 2))
            s2v.clear_clip_cache()
            del x0, x_out, noise, sigmas_dev, ctx_pos, ctx_neg, ae_pos, ae_neg, ref_lat, ctrl_vid, ref_motion
            gc.collect()
            for g in (self.dit_gpu, self.peer_gpu):
                with torch.cuda.device(g):
                    torch.cuda.empty_cache()

            win_latents.append(v_lat)
            # Feed accumulated latent chain tail into next window's FramePackMotioner (exact ComfyUI Extend!)
            prev_motion_lat = torch.cat(win_latents, dim=2)[:, :, -19:]

        # Official ComfyUI Wan2.2-S2V decode sequence (video_wan2_2_14B_s2v.json Nodes 94->95->80->96):
        #   1) Concatenate ALL windows in latent space (`LatentConcat`)
        #   2) Prepend latent frame 0 (`LatentCut(0,1)` + `LatentConcat`) so EVERY latent decodes as 4 frames!
        #   3) Decode ONE continuous causal VAE pass across both GPUs (eliminates window seam jump & color shift!)
        #   4) Drop first 3 warm-up frames (`ImageFromBatch(batch_index=3)` -> `imgs[3:]`)!
        all_imgs = None
        if decode_vae and win_latents:
            self._set_job(stage="Dual-GPU Continuous Causal VAE Decode...", progress_pct=94, detail=f"{n_windows} window(s) concatenated")
            all_lat = torch.cat(win_latents, dim=2)
            all_lat_pad = torch.cat([all_lat[:, :, :1], all_lat], dim=2)
            raw_frames = 4 * (all_lat_pad.shape[2] - 1) + 1
            tv0 = time.perf_counter()
            decoded_imgs = decode_wan_dual_vae(all_lat_pad, self._s2v_vaes, raw_frames)
            total_vae_s = time.perf_counter() - tv0
            all_imgs = decoded_imgs[3:]  # exact ComfyUI ImageFromBatch(batch_index=3)
            del decoded_imgs, all_lat, all_lat_pad, win_latents
            for g in (self.dit_gpu, self.peer_gpu):
                with torch.cuda.device(g):
                    torch.cuda.empty_cache()

        out_mp4 = None
        media_url = None
        mux_s = 0.0
        # Trim trailing excess frames beyond uploaded audio duration (keep >= 16 frames)
        if all_imgs is not None and req_segments == 0:
            target_f = max(16, int(round(aud_dur_s * 16.0)))
            if len(all_imgs) > target_f + 4:
                all_imgs = all_imgs[:target_f]
        total_frames = int(all_imgs.shape[0]) if all_imgs is not None else (win_len * n_windows)
        if decode_vae and all_imgs is not None:
            OUT_ROOT.mkdir(parents=True, exist_ok=True)
            slug = re.sub(r"[^a-zA-Z0-9]+", "_", seg_prompts[0][:24]).strip("_").lower() or "clip"
            win_tag = f"_{n_windows}w" if n_windows > 1 else ""
            out_path = OUT_ROOT / f"s2v_{mode}{win_tag}_{slug}_s{base_seed}_{int(time.time())}.mp4"
            out_path.parent.mkdir(parents=True, exist_ok=True)
            self._set_job(stage="Encoding BT.709 H.264 NVENC + Stereo Audio...", progress_pct=98, detail=out_path.name)
            tm0 = time.perf_counter()
            out_mp4 = str(save_mp4_s2v(all_imgs, out_path, fps=16.0, audio=orig_audio))
            mux_s = time.perf_counter() - tm0
            del all_imgs
            for g in (self.dit_gpu, self.peer_gpu):
                with torch.cuda.device(g):
                    torch.cuda.empty_cache()
            try:
                rel = Path(out_mp4).resolve().relative_to(OUT_ROOT.resolve()).as_posix()
                media_url = f"/media/{rel}"
            except Exception:
                media_url = None

        wall_s = time.perf_counter() - t_wall0
        return {
            "engine": "s2v", "mode": mode, "seed": base_seed, "steps": steps, "cfg": cfg,
            "windows": n_windows, "audio_duration_s": round(aud_dur_s, 2),
            "resolution": [width, height, total_frames],
            "cond_cache_hit": any_cache_hit, "cond_cache_key": last_cache_key,
            "out_mp4": out_mp4, "out_name": Path(out_mp4).name if out_mp4 else None, "media_url": media_url,
            "timings": {
                "te_s": round(total_te_s, 3), "dit_s": round(total_dit_s, 3),
                "dit_avg_s_per_it": round(sum(all_step_times) / max(1, len(all_step_times)), 3),
                "dit_steps_s": all_step_times,
                "video_vae_s": round(total_vae_s, 3), "mp4_mux_s": round(mux_s, 3),
                "wall_s": round(wall_s, 3),
            },
            "peak_vram_gb": {"gpu0": p0, "gpu1": p1},
            "cache_stats": self.cache.stats(),
        }

    def generate(self, req: dict) -> dict:
        eng = req.get("engine", "h3")
        with self.lock:
            if eng == "s2v":
                return self._generate_s2v(req)
            if eng == "wan22":
                raise ValueError("LightWan 2.2 I2V has been replaced by Wan2.2-S2V-14B (engine='s2v').")
            return self._generate_h3(req)

    def start_async_job(self, req: dict) -> tuple[bool, dict]:
        with self._job_lock:
            if self.job["state"] == "running":
                return False, {"error": "A video is currently rendering. Please wait for it to finish."}
            self._job_counter += 1
            jid = f"job-{self._job_counter}-{int(time.time())}"
            self.job = {"id": jid, "state": "running", "stage": "Starting...", "progress_pct": 2, "detail": "", "result": None, "error": None}

        def _runner():
            try:
                res = self.generate(req)
                self._set_job(state="done", stage="Complete", progress_pct=100, result=res, error=None)
            except Exception as e:
                import traceback
                traceback.print_exc()
                self._set_job(state="error", stage="Failed", error=str(e))

        threading.Thread(target=_runner, daemon=True).start()
        return True, {"job_id": jid, "state": "running"}


def _list_gallery_clips() -> list[dict]:
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    clips = []
    for p in OUT_ROOT.rglob("*.mp4"):
        try:
            st = p.stat()
            rel = p.resolve().relative_to(OUT_ROOT.resolve()).as_posix()
            thumb = p.with_name(f"{p.stem}_fmid.png")
            thumb_url = None
            if thumb.exists():
                trel = thumb.resolve().relative_to(OUT_ROOT.resolve()).as_posix()
                thumb_url = f"/media/{trel}"
            clips.append({
                "name": p.name,
                "url": f"/media/{rel}",
                "thumb_url": thumb_url,
                "size_mb": round(st.st_size / (1024 * 1024), 2),
                "mtime": st.st_mtime,
                "mtime_str": datetime.datetime.fromtimestamp(st.st_mtime).strftime("%m-%d %H:%M"),
            })
        except Exception:
            pass
    clips.sort(key=lambda c: c["mtime"], reverse=True)
    return clips[:60]


def make_handler(runtime: StudioRuntime, started_ts: float, lan_url: str, default_engine: str, auth_token: str):
    class Handler(BaseHTTPRequestHandler):
        def _send_json(self, code: int, payload: dict):
            body = json.dumps(payload, indent=2).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _check_auth(self, allow_query: bool = False) -> bool:
            """Verify per-server secret token (header X-Strata-Token, or ?token= for media/GET)."""
            if not auth_token:
                return True
            hdr_tok = (self.headers.get("X-Strata-Token") or "").strip()
            if hdr_tok and hmac.compare_digest(hdr_tok, auth_token):
                return True
            if allow_query:
                qs = parse_qs(urlparse(self.path).query)
                qtok = (qs.get("token", [""])[0] or "").strip()
                if qtok and hmac.compare_digest(qtok, auth_token):
                    return True
            self._send_json(401, {"error": "Unauthorized: missing or invalid X-Strata-Token."})
            return False

        def _check_same_origin(self) -> bool:
            """Block cross-site CSRF POSTs from arbitrary websites."""
            sec_site = (self.headers.get("Sec-Fetch-Site") or "").strip().lower()
            if sec_site == "cross-site":
                self._send_json(403, {"error": "Forbidden: cross-site request rejected."})
                return False
            origin = (self.headers.get("Origin") or "").strip()
            if origin:
                orig_host = urlparse(origin).netloc.lower()
                req_host = (self.headers.get("Host") or "").strip().lower()
                if not orig_host or orig_host != req_host:
                    self._send_json(403, {"error": f"Forbidden: Origin '{orig_host}' does not match Host '{req_host}'."})
                    return False
            return True

        def _send_file_range(self, file_path: Path):
            if not file_path.exists() or not file_path.is_file():
                self.send_error(404, "File not found")
                return
            size = file_path.stat().st_size
            ctype, _ = mimetypes.guess_type(str(file_path))
            ctype = ctype or "application/octet-stream"
            rng = self.headers.get("Range")
            if rng and rng.startswith("bytes="):
                spec = rng.split("=", 1)[1].split(",")[0].strip()
                s_str, e_str = spec.split("-", 1)
                start = int(s_str) if s_str else 0
                end = int(e_str) if e_str else (size - 1)
                end = min(end, size - 1)
                if start > end or start >= size:
                    self.send_error(416, "Requested Range Not Satisfiable")
                    return
                length = end - start + 1
                self.send_response(206)
                self.send_header("Content-Type", ctype)
                self.send_header("Accept-Ranges", "bytes")
                self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
                self.send_header("Content-Length", str(length))
                self.end_headers()
                with open(file_path, "rb") as f:
                    f.seek(start)
                    rem = length
                    while rem > 0:
                        chunk = f.read(min(1 << 20, rem))
                        if not chunk:
                            break
                        self.wfile.write(chunk)
                        rem -= len(chunk)
            else:
                self.send_response(200)
                self.send_header("Content-Type", ctype)
                self.send_header("Accept-Ranges", "bytes")
                self.send_header("Content-Length", str(size))
                self.end_headers()
                with open(file_path, "rb") as f:
                    while True:
                        chunk = f.read(1 << 20)
                        if not chunk:
                            break
                        self.wfile.write(chunk)

        def log_message(self, fmt, *args):
            if "/api/status" not in (args[0] if args else ""):
                print(f"[strata-dit-studio] {self.address_string()} - {fmt % args}", flush=True)

        def _gpu_mem_dict(self) -> dict:
            import torch
            out = {}
            for i in range(torch.cuda.device_count()):
                free_b, total_b = torch.cuda.mem_get_info(i)
                out[f"gpu{i}"] = {
                    "allocated_gb": round(torch.cuda.memory_allocated(i) / (1024 ** 3), 2),
                    "free_gb": round(free_b / (1024 ** 3), 2),
                    "total_gb": round(total_b / (1024 ** 3), 2),
                }
            return out

        def do_OPTIONS(self):
            # Reject cross-origin preflights explicitly (same-origin only)
            self.send_response(403)
            self.end_headers()

        def do_GET(self):
            path = urlparse(self.path).path
            if path in ("/", "/index.html"):
                html = UI_HTML_PATH.read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("X-Content-Type-Options", "nosniff")
                self.send_header("Content-Length", str(len(html)))
                self.end_headers()
                self.wfile.write(html)
                return

            if not self._check_auth(allow_query=True):
                return

            if path == "/health":
                self._send_json(200, {
                    "status": "ready", "active_engine": runtime.active_engine or "idle",
                    "lan_url": lan_url, "loaded_s": runtime.loaded_s,
                    "uptime_s": round(time.perf_counter() - started_ts, 1),
                    "cache": runtime.cache.stats(), "gpu_mem": self._gpu_mem_dict(),
                })
            elif path == "/api/status":
                self._send_json(200, {
                    "active_engine": runtime.active_engine or "idle",
                    "lan_url": lan_url,
                    "gpu_mem": self._gpu_mem_dict(),
                    "cache": runtime.cache.stats(),
                    "job": runtime.get_job(),
                })
            elif path == "/api/gallery":
                self._send_json(200, {"clips": _list_gallery_clips()})
            elif path == "/gpu-plan":
                self._send_json(200, compute_gpu_plan(default_engine, runtime.dit_gpu, runtime.peer_gpu))
            elif path.startswith("/media/"):
                rel = unquote(path[len("/media/"):]).lstrip("/")
                target = (OUT_ROOT / rel).resolve()
                if OUT_ROOT.resolve() not in target.parents:
                    self.send_error(403, "Forbidden")
                    return
                self._send_file_range(target)
            else:
                self._send_json(404, {"error": f"Unknown GET path {path}"})

        def do_POST(self):
            if not self._check_same_origin():
                return
            if not self._check_auth(allow_query=False):
                return
            path = urlparse(self.path).path
            n = int(self.headers.get("Content-Length", "0"))
            if n > 75 * 1024 * 1024:
                self._send_json(413, {"error": "Request body exceeds 75 MB limit."})
                return
            raw = self.rfile.read(n) if n > 0 else b"{}"
            try:
                body = json.loads(raw.decode("utf-8")) if raw else {}
            except Exception as e:
                self._send_json(400, {"error": f"Invalid JSON: {e}"})
                return

            if path == "/api/generate":
                ok, res = runtime.start_async_job(body)
                self._send_json(202 if ok else 409, res)
            elif path == "/api/upload":
                try:
                    from PIL import Image, ImageOps
                    data_url = str(body.get("data_url", ""))
                    if "," in data_url:
                        data_url = data_url.split(",", 1)[1]
                    blob = base64.b64decode(data_url, validate=True)
                    if len(blob) > 25 * 1024 * 1024:
                        raise ValueError("Uploaded image exceeds 25 MB limit.")
                    # Verify real image, apply EXIF orientation (mobile photos!), & re-encode cleanly as PNG
                    with Image.open(io.BytesIO(blob)) as im:
                        rgb = ImageOps.exif_transpose(im).convert("RGB")
                        UPLOAD_ROOT.mkdir(parents=True, exist_ok=True)
                        dest = UPLOAD_ROOT / f"upload_{int(time.time())}_{secrets.token_hex(4)}.png"
                        rgb.save(dest, format="PNG")
                    self._send_json(200, {"path": str(dest), "bytes": dest.stat().st_size})
                except Exception as e:
                    self._send_json(400, {"error": str(e)})
            elif path == "/api/upload_audio":
                try:
                    import av
                    import numpy as np
                    from scipy.io import wavfile
                    data_url = str(body.get("data_url", ""))
                    if "," in data_url:
                        data_url = data_url.split(",", 1)[1]
                    blob = base64.b64decode(data_url, validate=True)
                    if len(blob) > 55 * 1024 * 1024:
                        raise ValueError("Uploaded audio exceeds 55 MB limit.")
                    sr = 48000
                    c = av.open(io.BytesIO(blob))
                    try:
                        if not c.streams.audio:
                            raise ValueError("File contains no audio stream.")
                        astream = c.streams.audio[0]
                        resampler = av.AudioResampler(format="fltp", layout="stereo", rate=sr)
                        chunks = []
                        total_samps = 0
                        max_samps = 120 * sr  # cap at 120 seconds
                        for frame in c.decode(astream):
                            for out_f in resampler.resample(frame):
                                arr = out_f.to_ndarray()
                                chunks.append(arr)
                                total_samps += arr.shape[1]
                            if total_samps >= max_samps:
                                break
                        for out_f in resampler.resample(None):
                            chunks.append(out_f.to_ndarray())
                    finally:
                        c.close()
                    if not chunks:
                        raise ValueError("Audio decoded 0 samples.")
                    stereo = np.concatenate(chunks, axis=1)[:, :120 * sr]  # [2, N]
                    dur_s = round(stereo.shape[1] / float(sr), 2)
                    pcm16 = np.clip(stereo.T * 32767.0, -32768, 32767).astype(np.int16)
                    UPLOAD_ROOT.mkdir(parents=True, exist_ok=True)
                    dest = UPLOAD_ROOT / f"audio_{int(time.time())}_{secrets.token_hex(4)}.wav"
                    wavfile.write(str(dest), sr, pcm16)
                    self._send_json(200, {"path": str(dest), "duration_s": dur_s, "sample_rate": sr, "bytes": dest.stat().st_size})
                except Exception as e:
                    self._send_json(400, {"error": str(e)})
            elif path == "/generate":
                try:
                    body.setdefault("engine", default_engine)
                    res = runtime.generate(body)
                    self._send_json(200, res)
                except Exception as e:
                    self._send_json(500, {"error": str(e)})
            elif path == "/cache/clear":
                with runtime.lock:
                    runtime.cache.clear()
                self._send_json(200, {"status": "cleared", "cache": runtime.cache.stats()})
            elif path == "/shutdown":
                self._send_json(200, {"status": "shutting_down"})
                threading.Thread(target=self.server.shutdown, daemon=True).start()
            else:
                self._send_json(404, {"error": f"Unknown POST path {path}"})

    return Handler


def main():
    ap = argparse.ArgumentParser(description="Strata-DiT LAN Web Studio & Persistent Server")
    ap.add_argument("--engine", choices=["h3", "s2v", "auto"], default="auto", help="Preload engine ('auto' = lazy on demand)")
    ap.add_argument("--gpu-plan", action="store_true", help="Print JSON VRAM pre-flight plan and exit (zero model load)")
    ap.add_argument("--mode", default="dense", help="Mode for --gpu-plan budget estimate")
    ap.add_argument("--dit-gpu", type=int, default=0)
    ap.add_argument("--peer-gpu", type=int, default=1)
    ap.add_argument("--host", default="127.0.0.1", help="Bind address ('127.0.0.1' local-only, '0.0.0.0' for LAN access)")
    ap.add_argument("--port", type=int, default=8195)
    ap.add_argument("--token", default="", help="Access token (defaults to persistent random token in ~/.strata_dit_token)")
    ap.add_argument("--cache-size", type=int, default=32)
    ap.add_argument("--sdit-h3", default=str(SDIT_H3_DEFAULT))
    args = ap.parse_args()

    plan_eng = "h3" if args.engine == "auto" else args.engine
    if args.gpu_plan:
        plan = compute_gpu_plan(plan_eng, args.dit_gpu, args.peer_gpu, args.mode)
        print(json.dumps(plan, indent=2), flush=True)
        sys.exit(0 if plan["feasible"] else 2)

    auth_token = _load_or_create_token(args.token)
    _setup_comfy_paths()
    started = time.perf_counter()
    preload = "none" if args.engine == "auto" else args.engine
    runtime = StudioRuntime(
        Path(args.sdit_h3),
        args.dit_gpu, args.peer_gpu, args.cache_size, preload_engine=preload,
    )
    lan_ip = get_lan_ip()
    lan_url = f"http://{lan_ip}:{args.port}" if args.host == "0.0.0.0" else f"http://{args.host}:{args.port}"
    print(
        f"[strata-dit-studio] READY | local: http://127.0.0.1:{args.port}/?token={auth_token} | "
        f"LAN: {lan_url}/?token={auth_token} | preload={preload} (cache={args.cache_size})",
        flush=True,
    )
    server = ThreadingHTTPServer((args.host, args.port), make_handler(runtime, started, lan_url, plan_eng, auth_token))
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
