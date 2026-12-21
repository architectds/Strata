#!/usr/bin/env python3
"""
Numerical parity & speed benchmark between HuggingFace PyTorch (baidu/Unlimited-SVG)
and our native Strata CUDA engine (`strata-dsocr`) on Colab L4.

Usage on L4:
  python3 engine/src/dsocr/tests/py_ref_compare.py \
      --model /path/to/Unlimited-SVG \
      --image /path/to/248.jpg \
      --bin /path/to/build-dsocr/strata-dsocr \
      --dump-dir /tmp/dsocr-parity \
      --tokens 32
"""
import argparse
import os
import subprocess
import time
import numpy as np


def run_pytorch_dump(model_dir: str, image_path: str, dump_dir: str, img_size: int, max_tokens: int):
    import torch
    if not hasattr(torch.jit, "script"):
        torch.jit.script = lambda fn: fn
    import safetensors
    _orig_safe_open = safetensors.safe_open
    class _PatchedSafeOpen:
        def __init__(self, *a, **kw):
            self._ctx = _orig_safe_open(*a, **kw)
        def __enter__(self):
            f = self._ctx.__enter__()
            if f.metadata() is None:
                orig_meta = f.metadata
                class _Wrap:
                    def __getattr__(self, k): return getattr(f, k)
                    def metadata(self): return orig_meta() or {"format": "pt"}
                return _Wrap()
            return f
        def __exit__(self, *a):
            return self._ctx.__exit__(*a)
    safetensors.safe_open = _PatchedSafeOpen
    import transformers.modeling_utils as _tmu
    _tmu.safe_open = _PatchedSafeOpen
    from PIL import Image, ImageOps
    from torchvision import transforms
    from transformers import AutoModel, AutoTokenizer

    os.makedirs(dump_dir, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True)
    model = AutoModel.from_pretrained(
        model_dir, trust_remote_code=True, torch_dtype=torch.bfloat16
    ).eval().cuda()

    img = Image.open(image_path).convert("RGB")
    img = ImageOps.pad(img, (img_size, img_size), color=(127, 127, 127))
    x_f32 = transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))(transforms.ToTensor()(img))
    x_f32.numpy().astype(np.float32).tofile(os.path.join(dump_dir, "image_chw.bin"))

    x_bf = x_f32.unsqueeze(0).to(device="cuda", dtype=torch.bfloat16)

    with torch.no_grad():
        t0 = time.perf_counter()
        sam_out = model.model.sam_model(x_bf)
        clip_out = model.model.vision_model(x_bf, sam_out)
        vis_cat = torch.cat((clip_out[:, 1:], sam_out.flatten(2).permute(0, 2, 1)), dim=-1)
        proj = model.model.projector(vis_cat)
        _, hw, n_dim = proj.shape
        g = int(hw ** 0.5)
        proj_grid = proj.view(g, g, n_dim)
        nl = model.model.image_newline[None, None, :].expand(g, 1, n_dim)
        proj_nl = torch.cat([proj_grid, nl], dim=1).view(-1, n_dim)
        vis_embeds = torch.cat([proj_nl, model.model.view_seperator[None, :]], dim=0)
        torch.cuda.synchronize()
        vis_ms = (time.perf_counter() - t0) * 1000.0

    sam_out.float().cpu().numpy().tofile(os.path.join(dump_dir, "pt_sam_out.bin"))
    clip_out.float().cpu().numpy().tofile(os.path.join(dump_dir, "pt_clip_out.bin"))
    vis_embeds.float().cpu().numpy().tofile(os.path.join(dump_dir, "pt_vis_embeds.bin"))

    # Build exact prompt_ids + image_mask
    img_tok_id = 128815
    vis_n = vis_embeds.shape[0]
    after = tok.encode("\nFree SVG.", add_special_tokens=False)
    prompt_ids = [0] + [img_tok_id] * vis_n + after
    image_mask = [0] + [1] * vis_n + [0] * len(after)
    np.array(prompt_ids, dtype=np.int32).tofile(os.path.join(dump_dir, "prompt_ids.bin"))
    np.array(image_mask, dtype=np.uint8).tofile(os.path.join(dump_dir, "image_mask.bin"))

    # Run LLM prefill + greedy decode
    input_ids = torch.tensor([prompt_ids], dtype=torch.long, device="cuda")
    mask_t = torch.tensor([image_mask], dtype=torch.bool, device="cuda")
    with torch.no_grad():
        embeds = model.model.embed_tokens(input_ids)
        embeds[0, mask_t[0]] = vis_embeds
        out = model.model.forward.__func__.__qualname__  # noqa
        # Call DeepseekV2Model.forward directly with inputs_embeds
        from transformers.cache_utils import DynamicCache
        pkv = DynamicCache()
        out0 = super(type(model.model), model.model).forward(
            inputs_embeds=embeds, past_key_values=pkv, use_cache=True, return_dict=True
        )
        logits0 = model.lm_head(out0.last_hidden_state[:, -1:, :]).float().squeeze()
        logits0.cpu().numpy().tofile(os.path.join(dump_dir, "pt_prefill_logits.bin"))

        gen = [int(torch.argmax(logits0).item())]
        cur = torch.tensor([[gen[0]]], dtype=torch.long, device="cuda")
        for _ in range(max_tokens - 1):
            if gen[-1] == 1:
                break
            o = super(type(model.model), model.model).forward(
                inputs_embeds=model.model.embed_tokens(cur),
                past_key_values=pkv, use_cache=True, return_dict=True
            )
            lg = model.lm_head(o.last_hidden_state[:, -1:, :]).float().squeeze()
            nxt = int(torch.argmax(lg).item())
            gen.append(nxt)
            cur = torch.tensor([[nxt]], dtype=torch.long, device="cuda")
    np.array(gen, dtype=np.int32).tofile(os.path.join(dump_dir, "pt_gen_ids.bin"))
    print(f"[PyTorch] vision={vis_ms:.1f}ms | gen({len(gen)}): {gen[:16]} ...")
    print(f"[PyTorch] text preview: {tok.decode(gen)!r}")
    # Free PyTorch GPU memory before launching strata-dsocr in the same L4 process!
    import gc
    del model, pkv, embeds, out0, sam_out, clip_out, vis_embeds, x_bf
    gc.collect()
    torch.cuda.empty_cache()


def compare_dumps(dump_dir: str):
    def cmp_f32(name, a_fn, b_fn):
        a = np.fromfile(os.path.join(dump_dir, a_fn), dtype=np.float32)
        b = np.fromfile(os.path.join(dump_dir, b_fn), dtype=np.float32)
        assert a.shape == b.shape, f"{name} shape mismatch: {a.shape} vs {b.shape}"
        diff = np.abs(a - b)
        cos = float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))
        print(f"  [{name:14s}] n={a.size:8d} | max_abs={diff.max():.5f} | mean_abs={diff.mean():.5f} | cos={cos:.6f}")

    print("\n=== Numerical Parity: PyTorch BF16 vs Strata CUDA BF16 ===")
    cmp_f32("SAM out", "pt_sam_out.bin", "strata_sam_out.bin")
    cmp_f32("CLIP out", "pt_clip_out.bin", "strata_clip_out.bin")
    cmp_f32("Vision embeds", "pt_vis_embeds.bin", "strata_vis_embeds.bin")
    cmp_f32("Prefill logits", "pt_prefill_logits.bin", "strata_prefill_logits.bin")

    pt_ids = np.fromfile(os.path.join(dump_dir, "pt_gen_ids.bin"), dtype=np.int32)
    st_ids = np.fromfile(os.path.join(dump_dir, "strata_gen_ids.bin"), dtype=np.int32)
    n = min(len(pt_ids), len(st_ids))
    match = 0
    for i in range(n):
        if pt_ids[i] == st_ids[i]:
            match += 1
        else:
            break
    print(f"  [Greedy tokens ] exact prefix match = {match}/{n}")
    if match < n:
        print(f"    first mismatch @ {match}: PyTorch={pt_ids[match]} vs Strata={st_ids[match]}")
        print(f"    PyTorch[:20] = {pt_ids[:20].tolist()}")
        print(f"    Strata [:20] = {st_ids[:20].tolist()}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--image", required=True)
    ap.add_argument("--bin", required=True)
    ap.add_argument("--dump-dir", default="/tmp/dsocr-parity")
    ap.add_argument("--image-size", type=int, default=2048)
    ap.add_argument("--tokens", type=int, default=32)
    ap.add_argument("--skip-pytorch", action="store_true")
    args = ap.parse_args()

    if not args.skip_pytorch:
        run_pytorch_dump(args.model, args.image, args.dump_dir, args.image_size, args.tokens)

    cmd = [args.bin, "--model", args.model, "--kv-mb", "512", "--verify-dump", args.dump_dir, "--max-tokens", str(args.tokens)]
    print("\nRunning:", " ".join(cmd))
    subprocess.run(cmd, check=True)
    compare_dumps(args.dump_dir)


if __name__ == "__main__":
    main()
