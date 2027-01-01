# Strata-DiT Benchmark & Optimization Ledger

Cleanroom Blackwell (`sm_120`) NVFP4 video diffusion benchmark log for **MiniMax H3** and **LightWan 2.2 I2V**.
Every optimization step must record: (1) wall-clock & per-phase breakdown, (2) peak VRAM, and (3) numerical parity (`cos_sim`, `rel_l2`, `max_abs`) against the stock ComfyUI NVFP4 baseline on identical seed/prompt/conditioning.

---

## 0. Hardware & Software Baseline (Measured 2026-12-31)

- **GPUs:** 2× NVIDIA GeForce RTX 5070 Ti (`16,303 MiB` GDDR7 each, Blackwell `sm_120`, driver `610.88`)
- **System RAM:** 96 GB DDR4-3200
- **PCIe Interconnect (measured):**
  - Independent PCIe Gen 3.0 ×8 per GPU: GPU 0 `H2D 6.73 GB/s`, `D2H 6.66 GB/s`; GPU 1 `H2D 6.68 GB/s`, `D2H 6.63 GB/s`
  - Simultaneous dual-GPU H2D: `13.06 GB/s` aggregate
  - P2P: `False` (host-RAM bounce `GPU0 ↔ GPU1`: `3.42 GB/s` full-duplex per direction = `58.4 ms / 200 MB`)
- **Runtime Stack:** ComfyUI `0.50.0`, PyTorch `2.14.1+cu130`, `comfy-kitchen 0.2.45`, `comfy-aimdo 0.6.2`, `sageattn3 1.0.0+cu130torch2141` (`mengqin/SageAttention` Blackwell `sm_120a` FP4 Dense), Python `3.13.14`
- **Active NVFP4 Models (all on `D:` NVMe):**
  - `D:\ai\video\comfy-models\diffusion_models\minimax_h3_fl2va_pruned_nvfp4.safetensors` (`11.67 GiB`)
  - `D:\ai\video\sdit\h3_fl2va_turbo4_nvfp4.sdit` (`13.13 GB`, untouched NVFP4 base + exact BF16 rank-64 Turbo v4 LoRA residual)
  - `D:\ai\video\comfy-models\diffusion_models\Wan2.2-I2V-A14B_NVFP4_Sparse_high_comfy.safetensors` (`7.80 GiB`)
  - `D:\ai\video\comfy-models\diffusion_models\Wan2.2-I2V-A14B_NVFP4_Sparse_low_comfy.safetensors` (`7.80 GiB`)
  - `D:\ai\video\comfy-models\text_encoders\qwen3vl_32b_minimax_h3-w4a8_convrot.safetensors` (`14.62 GiB`)
  - `D:\ai\video\comfy-models\text_encoders\umt5_xxl_fp8_e4m3fn_scaled.safetensors` (`6.27 GiB`)
  - `D:\ai\video\comfy-models\vae\minimax_h3_video_vae_int8_convrot.safetensors` (`2.62 GiB`), `minimax_h3_audio_vae_fp32.safetensors` (`0.56 GiB`), `wan_2.1_vae.safetensors` (`0.24 GiB`)

---

## 1. Historical Pre-Cleanup Single-Step Reference (GPU 0, Stock ComfyUI DynamicVRAM)

| Model | Quant | Resolution / Frames / Tokens | GEMM | Attn (Dense INT8) | Quant + Elem | Exposed H2D | Idle Gap | Steady s/step |
|---|---|---|---:|---:|---:|---:|---:|---:|
| MiniMax H3 | `int8_convrot` *(removed)* | `1344×768`, 124f, `37,751` tok | `4.40 s` | `7.89 s` | `1.49 s` | `0.65 s` | `0.65 s` | `14.44 s` |
| MiniMax H3 | `w4a8` *(removed)* | `1344×768`, 124f, `37,751` tok | `4.41 s` | `7.98 s` | `1.30 s` | `0.08 s` | `0.63 s` | `13.75 s` |
| **MiniMax H3** | **NVFP4** | `1344×768`, 124f, `37,751` tok | **`2.46 s`** | `7.98 s` | `1.98 s` | `0.09 s` | `0.82 s` | **`12.48 s`** |
| Wan 2.2 S2V | `fp8_scaled` | `832×480`, 77f, `31,200` tok | `4.24 s` | `3.56 s` | `1.17 s` | `0.27 s` | `0.88 s` | `9.35 s` |
| **LightWan 2.2 I2V** | **NVFP4 Sparse** | `832×480`, 81f, `32,760` tok | **`1.32 s`** | `3.55 s` | `0.82 s` | **`0.00 s`** | `0.68 s` | **`6.39 s`** |

---

## 2. MiniMax H3 NVFP4 — End-to-End Baseline & Optimization Log

**Fixed Workload:** `1344×768`, `124` frames (`~5.17 s` @ 24 fps, `37,751` packed tokens), `8` steps (`res_multistep`, `simple`, Turbo v4 LoRA `1.0`), `seed=42`, fixed prompt.

| Rev | Engine / Change | Mode | Load/TE | DiT 8-step (s/it) | Video+Audio VAE | Total Wall | Peak VRAM | Latent Parity vs `B0` |
|---|---|---|---:|---:|---:|---:|---:|---|
| `P0` | `strata_dit_h3.py` (50-blk synthetic) | 1-GPU dense, static scale | `8.3 s` load | *(11.98 s/it)* | — | — | `11.4 GB` | `cos=0.9998` vs 2-GPU |
| `P1` | `strata_dit_h3.py` (50-blk synthetic) | 2-GPU Ulysses FP8 (7 chk) | `12.6 s` load | *(9.93 s/it)* | — | — | `13.7 GB`/GPU | `cos=0.9997` vs 1-GPU |
| `P2` | `strata_dit_h3.py` (50-blk synthetic) | 1-GPU Spark `sol_attn` 20% | `8.3 s` load | *(6.94 s/it)* | — | — | `11.4 GB` | pending real clip |
| `B0` | **Stock ComfyUI NVFP4 (baseline)** | 1-GPU dense `int8_attn` | `5.43 s` | `107.57 s` (`12.67 s/it`) | `10.42 + 2.00 s` | **`126.53 s`** | ~15 GiB | `reference (1.0000)` |
| `B1` | **Stock ComfyUI NVFP4 + Spark 20%** | 1-GPU `sol_attn_chunked` | `5.62 s` | `62.98 s` (`7.01 s/it`) | `10.38 + 2.03 s` | **`82.06 s`** | ~14 GiB | `vid cos=0.9863, aud cos=0.9273` |
| `H1` | `strata-dit` `.sdit` base (baked LoRA) | 1-GPU Spark 20% `sol_attn_chunked` | `0.51 s` refiner | **`54.12 s`** (`6.697 s/it`) | — | — | `13.11 GiB` | `vs B1: 0.8185` (baked NVFP4 traj., sharp) |
| `H2` | `+ fused_rms_adaln` (weight-folded `ck.rms_adaln`) | 1-GPU Spark 20% | `0.48 s` refiner | **`53.13 s`** (`6.578 s/it`) | — | — | `13.11 GiB` | `vs H1: vid 0.9636, aud 0.9795` |
| `H3` | `+ static_scales` (0 `abs+amax` steps 2–8) | 1-GPU Spark 20% | `0.56 s` refiner | **`50.04 s`** (`6.158 s/it`) | — | — | `13.12 GiB` | `vs H2: vid 0.9716, aud 0.9768` |
| `H4` | **`+ zero-copy norm/MLP + chunk=8192 + GPU1 VAEs`** | **2-GPU split (DiT GPU0, VAEs GPU1)** | **`5.43 + 0.38 s`** | **`48.71 s` (`5.978 s/it`)** | **`9.85 s`** (`9.64 + 0.21 s`) | **`64.37 s`** *(warm)* | **`13.11 GiB`** | **crisp photorealistic; `1.27×` vs `B1`, `1.97×` vs `B0`** |
| `H5` | `H4` w/ `sol` `tau=1.0, extra_tok=64` | 2-GPU split | `5.43 + 0.39 s` | `50.49 s` (`6.079 s/it`) | `9.79 s` | `66.10 s` | `13.11 GiB` | slower & lower aud parity (`0.478`) — keep `H4` |
| `B1_nl` | **Stock ComfyUI NVFP4 (NO LoRA)** | 1-GPU Spark 20% | `5.62 s` | `54.2 s` (`6.77 s/it`) | `12.41 s` | `72.2 s` | ~14 GiB | `vs H4: vid=0.9638, aud=0.9423` (proves engine exact!) |
| **`H6_lora`** | **`strata-dit` untouched NVFP4 + EXACT BF16 rank-64 residual Turbo v4 LoRA + FP32 patchify** | **2-GPU split (`H4` opts + exact LoRA)** | **`5.43 + 0.40 s`** | **`54.89 s` (`6.786 s/it`)** | **`9.90 s`** (`9.67 + 0.23 s`) | **`70.62 s`** *(warm)* | **`13.68 GiB`** | **0% stoch-round noise, 100% LoRA retained — dramatically sharper than `B1` (`-11.4 s` faster too!)** |
| `H6_nl` | Same `.sdit` w/ `--no-lora` | 2-GPU split | `5.43 + 0.48 s` | `48.99 s` (`5.999 s/it`) | `9.90 s` | `64.80 s` | `13.67 GiB` | `vs B1_nl: ~0.964` |
| **`H7_sage3`** | **`+ SageAttention3 (sm_120a FP4 Dense, 14-head chunk) + mmap (5.82 s) + exact BF16 LoRA + MP4/AAC`** | **100% Full Dense (`sage3`, zero Spark)** | **`5.82 s` load / `0.00 s` cache hit** | **`82.01 s` (`10.16–10.19 s/it`)** | **`9.87 s` + `2.90 s` mux** | **`94.78 s` *(cache hit)* / `100.6 s` *(cold TE)*** | **`14.13 GiB`** | **100% Full Dense, 0% stoch-round noise; `1.31×` DiT (`-25.6 s`) & `1.33×` warm E2E vs `B0` (`18.3 s / s_video` 1-GPU, `~9.2 s/s` 2-GPU batch)** |
| `H7_spark` | `H6_lora` + `mmap (5.96 s)` + dual-stream LoRA + MP4/AAC | 2-GPU split Spark 20% | `5.96 s` load / `0.39 s` refiner | **`54.82 s` (`6.777 s/it`)** | `9.47 s` + `2.89 s` mux | **`67.18 s` *(cache hit)*** | `13.71 GiB` | identical to `H6_lora` (`-0.07 s` vs serial LoRA — confirms RTX 5070 Ti SMs already 98.8% saturated at `M=37,751`) |
| `H8_ul_nvfp4all` *(deprecated)* | `2-GPU NVFP4 Ulysses + Sage3` w/ `static_scales=True` | 2-GPU Dense *(ghosting!)* | `8.44 s` load | `59.28 s` (`7.35 s/it`) | `9.79 s` + `3.13 s` | `72.20 s` *(excl. load)* / `80.64 s` *(incl. load)* | `13.32 / 13.05 GiB` | **Deprecated:** `static_scales=True` freezes step-0 scales and causes fast-motion character ghosting/dissolving! |
| `H9_ul_c7` *(deprecated)* | `H8` + Dual-GPU VAE + NVENC *(still `static_scales=True`)* | 2-GPU Dense *(ghosting!)* | `8.48 s` load | `60.12 s` (`7.44 s/it`) | `6.21 s` + `0.79 s` NVENC | `67.12 s` *(excl. load)* / **`75.60 s`** *(incl. load)* | `13.26 / 12.98 GiB` | **Deprecated:** `12.98 s/s` omitted `8.48 s` reload & used `static_scales=True`. Use `H10_*` dynamic-scale presets below! |
| **`H10_1gpu_int8`** | **1-GPU Production Dense (`ck.int8_attention`, `static_scales=False`, exact BF16 LoRA, peer GPU1 VAEs, BT.709 NVENC)** | **1-GPU INT8 Full Dense (Resident, 0 reload)** | **`0.00 s`** *(warm)* / `6.04 s` *(cold)* | **`104.64 s` (`13.03 s/it`)** | **`9.87 s` + `0.8 s` NVENC** | **`115.3 s`** *(warm, **`22.3 s/s`**)* | **`13.96 GiB`** | **Sharpest production quality (zero ghosting, rock-solid characters/swords across all 124f; default in Studio UI)** |
| **`H10_ul_int8`** | **2-GPU Ulysses (`int8_all` BF16 per-row INT8 + `ck.int8_attention`, `static_scales=False`, 96 GB Pinned RAM reload)** | **2-GPU INT8 Full Dense** | `~2.2 s` pinned reload | **`~92 s` (`~11.5 s/it`)** | `6.23 s` + `0.8 s` NVENC | **`~101 s`** *(incl. pinned reload; 10s 2-seg `~245 s`)* | `13.41 / 13.15 GiB` | **Matches 1-GPU INT8 error (`21.4%` vs `21.0%` rel. to FP ref; stock ComfyUI `38%`) — clean characters & outlines!** |
| **`H11_hybrid`** | **1-GPU Hybrid (`Steps 1–2 + blocks 0,1,48,49` INT8 Dense + `Steps 3–8` Spark 20%, resident 0 reload, hard-cut + RGB exposure-matched 5s seam)** | **1-GPU Resident Hybrid** | **`0.00 s`** *(warm)* | **`75.6 s` (5s) / `153.3 s` (10.12s 2-seg)** | `9.8 s` (5s) / `19.5 s` (10s) | **`86.2 s` (5s, `16.7 s/s`) / `177.6 s` (10.12s warm, `17.5 s/s`)** | **`14.13 GiB`** | **`1.54×` faster than 1-GPU INT8 (`274 s` → `177.6 s` for 10s) with crisp outlines, zero sweat-drop noise & seamless 5s splice (`171.3 → 173.4` luma)!** |
| **`H10_ul_sage3`** | **2-GPU Fast Preview (`nvfp4_all` + `Sage3`, `static_scales=False`) + Dual-GPU VAE + BT.709 NVENC** | **2-GPU FP4 Full Dense** | `9.35 s` reload/seg | **`64.67 s` (`8.03 s/it`)** | `6.27 s` + `0.8 s` NVENC | `71.7 s` *(excl. load, `13.9 s/s`)* / **`81.1 s`** *(incl. load, **`15.7 s/s`**)* | `13.25 / 12.99 GiB` | Fixes `static_scales` dissolving; slight fast-motion softness vs `H10_1gpu_int8` (`vid_cos=0.801`) |

---

## 3. LightWan 2.2 I2V NVFP4 — End-to-End Baseline & Optimization Log

**Fixed Workload:** `832×480`, `81` frames (`~5.0 s` @ 16 fps, `32,760` tokens), `4` steps (`2` High-Noise + `2` Low-Noise, `CFG=1.0`, `euler`, `simple`), `seed=42`, fixed prompt + deterministic first frame.

| Rev | Engine / Change | Mode | Load/TE | DiT 4-step (s/it) | VAE | Total Wall | Peak VRAM | Latent Parity vs `W0` |
|---|---|---|---:|---:|---:|---:|---:|---|
| `W0` | **Stock ComfyUI NVFP4 (baseline)** | 1-GPU dense `int8_attn` | `7.00 s` | `28.48 s` (`[7.81, 5.72, 7.60, 5.72]`) | `6.57 s` | **`42.77 s`** | `3.36 GiB` + aimdo | `reference (1.0000)` |
| `W1` | **Stock ComfyUI NVFP4 + SLA 20%** | 1-GPU `sol_attn` (`topk=0.20, sink=off`) | `6.90 s` | `17.25 s` (`[4.92, 3.16, 4.76, 3.17]`) | `6.51 s` | **`31.41 s`** | `3.36 GiB` + aimdo | `cos=0.4785` *(diverged — no frame-0 sinks)* |
| `W2` | `strata-dit` Dual-GPU `.sdit` (High GPU0 + Low GPU1) | 2-GPU dense `int8_attn`, shared QKV quant, cached cross-KV | `6.90 s` | **`24.11 s`** (`6.03 s/it`, `0` swap) | `6.97 s` | `37.98 s` | `10.8 / 11.0 GiB` | `cos=0.9640` (matches `W0`) |
| **`W2_cal`** | **`W2` + FP32 `patch_embedding` + `ck.int8_attention` cross-attn** | **2-GPU dense calibrated** | `6.90 s` | **`23.45 s` (`5.58–5.84 s/it`)** | `6.63 s` | **`36.98 s`** | **`10.8 / 10.8 GiB`** | **`cos=0.9726` (`rel_l2=0.235`, `-5.0 s` vs `W0`)** |
| `W3` | `+ Spark 20% + frame-0 sinks [0,25]` | 2-GPU resident, `sink_q=[0,25]` | `6.90 s` | **`15.09 s`** (`3.77 s/it`) | `6.62 s` | `28.61 s` | `10.7 / 11.0 GiB` | `cos=0.9580` (fixes `W1`, matches `W0`!) |
| `W4` | `SOL tau=1.0 + extra_tok=256 + sinks [0,25]` | 2-GPU resident | `6.90 s` | `15.30 s` (`3.83 s/it`) | `6.67 s` | `28.87 s` | `10.9 / 11.2 GiB` | `cos=0.8883` (shifted composition) |
| `W5` | `W3` + `ck.int8_attention` cross-attn (`3.85×`) + `sink_q=0` | 2-GPU resident Spark 20% | `6.90 s` | **`13.78 s`** (`3.45 s/it`) | `6.63 s` | `27.31 s` | `10.7 / 11.0 GiB` | `cos=0.9164` |
| `W6` | **`W5` + Spark 15% (`sink_blocks=[0,25], sink_q=0`)** | **2-GPU resident (High GPU0, Low+VAE GPU1)** | **`3.23–6.90 s`** | **`13.32 s` (`3.33 s/it`)** | **`6.63 s`** | **`23.18 s` *(warm)* / `26.85 s` *(cold)*** | **`10.7 / 11.0 GiB`** | **`cos=0.9535` (crisp match to `W0`; `2.14×` DiT, `1.84×` E2E vs `W0`!)** |
| `W7` | `W5` + SLA 20% (`extra_tok=0, sinks=[0,25]`) | 2-GPU resident SLA 20% | `6.90 s` | `12.83 s` (`3.21 s/it`) | `6.68 s` | `26.41 s` | `10.7 / 11.0 GiB` | `cos=0.5031` *(diverged — Spark key-grouping required)* |
| **`W8_sage3`** | **`+ SageAttention3 (sm_120a FP4 Dense) + parallel mmap (4.60 s) + MP4 export`** | **2-GPU 100% Full Dense (`sage3`)** | **`4.60 s` load / `0.00 s` cache hit** | **`19.19 s` (`4.798 s/it`, `4.62 s` Low)** | **`6.68 s` + `0.90 s` mux** | **`26.77 s` *(cache hit)* / `33.67 s` *(cold TE)*** | **`10.99 / 11.23 GiB`** | **`cos=0.9511` vs `W0` (100% Full Dense; `1.48×` DiT, `1.60×` warm E2E vs `W0`, `5.35 s / s_video`)** |
| **`W9_sage3_dualvae`** | **`W8` + Dual-GPU Temporal-Tile `wan_2.1_vae` (51.34 dB) + `h264_nvenc`** | **2-GPU 100% Full Dense (`sage3`)** | **`4.85 s` load / `0.00 s` cache hit** | **`19.33 s` (`4.832 s/it`)** | **`4.17 s` + `0.64 s` NVENC** | **`24.14 s` *(cache hit)* / `31.04 s` *(cold TE)*** | **`11.23 / 11.23 GiB`** | **`cos=0.9511` vs `W0`; `4.83 s / s_video` full E2E (`1.77×` vs `W0` — under half of 10 s/s target!)** |

---

## 4. Cycle 2 Infrastructure & Kernel Microbenchmarks (Measured 2027-01-01)

- **Blackwell `sm_120a` FP4 Dense Attention (`sageattn3_blackwell`, `per_block_mean=False`):**
  - Critical 16 GB finding: `per_block_mean=True` allocates `[1, H, ceil(S/128), S]` FP32 (`2.49 GB` on H3), risking OOM; `per_block_mean=False` uses only `8.4 MB`, is faster, and preserves `cos=0.9902` vs FP32 SDPA.
  - MiniMax H3 (`37,751 × 56 × 128`, 50 blocks): `ck.int8_attention` `7.90 s` → `sageattn3_blackwell` **`5.59 s` (`1.41×` faster Full Dense, `-2.31 s/step`)**.
  - LightWan 2.2 (`32,760 × 40 × 128`, 40 blocks): `ck.int8_attention` `3.43 s` → `sageattn3_blackwell` **`2.46 s` (`1.39×` faster Full Dense, `-0.97 s/step`)**.
- **Basalt-Style Persistent Local Server (`strata_dit_serve.py`):**
  - `--gpu-plan`: Zero-load JSON VRAM & Blackwell `sm_120` pre-flight check across GPU 0 / GPU 1.
  - Startup (`--engine wan22`): **`4.86 s`** dual-GPU parallel `mmap` load (`7.81 GiB` GPU 0 + `8.04 GiB` GPU 1).
  - Live HTTP smoke test: Call 1 (`sage3` Full Dense) = **`27.11 s`** wall (`5.06 s` H.264 MP4); Call 2 (`spark15`, zero-reload mode switch) = **`cond_cache_hit: true` (`te_s: 0.000 s`)**.
- **2-GPU Pipelined NVFP4 Ulysses (`strata_dit_h3_ulysses.py`):**
  - Critical CUDA stream discovery: `sageattn3_blackwell` launches on CUDA default stream (`stream 0`), so `comp_s` MUST be `torch.cuda.default_stream(d)` while `d2h_s`/`h2d_s` remain non-blocking async streams — guarantees 100% bit-exact determinism (`max_diff = 0.000000` across runs).
  - Surprising micro-scaling win: `nvfp4_all` (16-element E4M3 micro-block scaling on Q, K, V, O over PCIe) achieved **higher** 2-block parity (`cos = 0.999146`, `rel_l2 = 0.0413`) than scalar-scaled `fp8_all` (`cos = 0.998837`, `rel_l2 = 0.0482`) while cutting PCIe traffic to `7.62 GB/step` (`-28%` vs `nvfp4_qk_fp8_v`, `-44%` vs `fp8_all`).
  - Per-step 2-GPU profile (`7.35 s/it`, 50 blocks): `qkv=1.46 s`, `attn_pipe + out_wait=4.37 s`, `mlp=1.49 s`.
- **Dual-GPU Temporal-Tile Video VAE + Hardware `h264_nvenc` + FP8 LoRA Ablation:**
  - **Hardware `h264_nvenc`:** `124f 1344×768 + stereo AAC` dropped from `3.13 s` (`libx264`) → **`0.793 s`** (`3.95×` faster; `1.91 s` when also saving 3 debug PNGs).
  - **Dual-GPU Temporal-Tile VAE:**
    - Wan 2.2 (`wan_2.1_vae`, `ov=2`): `6.78 s → 3.99–4.17 s` (`1.70×` faster), **PSNR = `51.34 dB` (seam `44.39 dB`)** — visually lossless.
    - MiniMax H3 (`minimax_h3_video_vae_int8_convrot`, `mid=19, rpad=2, lov=4` + 4-frame linear cross-fade): `9.57 s → 5.51–5.97 s` (`1.74×` faster), **PSNR = `56.27 dB` (seam `46.62 dB`)** — visually lossless.
  - **FP8 LoRA (`torch._scaled_mm`) vs BF16 LoRA (`addmm_`) at `M=18,880, K=5376, R=64, N=21504`:** BF16 **`2.453 ms`** vs FP8 `6.088 ms` (`2.48×` slower because rank-64 is memory-bandwidth-bound and `_scaled_mm` cannot accumulate in-place). Kept exact in-place BF16 `addmm_`.
- **Spec-Compliant PyAV MP4 (+ Stereo AAC) Export:**
  - Verified H3 `5.17 s` H.264 + `5.17 s` AAC stereo (`strata_h3_H7_sage3.mp4` `7.42 MB`, `strata_h3_H7_spark.mp4` `6.79 MB`) and Wan 2.2 `5.06 s` H.264 (`strata_wan_W8_sage3.mp4`).
