// engine/src/dsocr/dsocr_weights.hpp - Fast direct-safetensors GPU weight loader for DeepseekOCRForCausalLM.
// Loads all 2,710 BF16 tensors (~6.24 GiB) into one contiguous GPU arena via pinned staging + pread,
// packing QKV, shared gate+up, dense gate+up, and per-layer 64-expert stacked tensors for max HBM coalescing.
#pragma once

#include "dsocr_config.hpp"
#include "dsocr_kernels.cuh"
#include "../nemochonk/nc_safetensors.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace strata::dsocr {

struct SamBlockWeights {
    const __nv_bfloat16* norm1_w = nullptr;      // [768]
    const __nv_bfloat16* norm1_b = nullptr;      // [768]
    const __nv_bfloat16* qkv_w = nullptr;        // [2304, 768]
    const __nv_bfloat16* qkv_b = nullptr;        // [2304]
    const __nv_bfloat16* proj_w = nullptr;       // [768, 768]
    const __nv_bfloat16* proj_b = nullptr;       // [768]
    const __nv_bfloat16* rel_pos_h = nullptr;    // [27, 64] (window) or [127, 64] (global)
    const __nv_bfloat16* rel_pos_w = nullptr;    // [27, 64] or [127, 64]
    const __nv_bfloat16* norm2_w = nullptr;      // [768]
    const __nv_bfloat16* norm2_b = nullptr;      // [768]
    const __nv_bfloat16* mlp_lin1_w = nullptr;   // [3072, 768]
    const __nv_bfloat16* mlp_lin1_b = nullptr;   // [3072]
    const __nv_bfloat16* mlp_lin2_w = nullptr;   // [768, 3072]
    const __nv_bfloat16* mlp_lin2_b = nullptr;   // [768]
    int rel_pos_len = 27;                        // 27 or 127
};

struct ClipLayerWeights {
    const __nv_bfloat16* ln1_w = nullptr;        // [1024]
    const __nv_bfloat16* ln1_b = nullptr;        // [1024]
    const __nv_bfloat16* qkv_w = nullptr;        // [3072, 1024]
    const __nv_bfloat16* qkv_b = nullptr;        // [3072]
    const __nv_bfloat16* out_w = nullptr;        // [1024, 1024]
    const __nv_bfloat16* out_b = nullptr;        // [1024]
    const __nv_bfloat16* ln2_w = nullptr;        // [1024]
    const __nv_bfloat16* ln2_b = nullptr;        // [1024]
    const __nv_bfloat16* fc1_w = nullptr;        // [4096, 1024]
    const __nv_bfloat16* fc1_b = nullptr;        // [4096]
    const __nv_bfloat16* fc2_w = nullptr;        // [1024, 4096]
    const __nv_bfloat16* fc2_b = nullptr;        // [1024]
};

struct DecoderLayerWeights {
    bool is_moe = false;
    const __nv_bfloat16* in_norm_w = nullptr;    // [1280]
    const __nv_bfloat16* qkv_w = nullptr;        // packed [3840, 1280] = [q; k; v]
    const __nv_bfloat16* o_proj_w = nullptr;     // [1280, 1280]
    const __nv_bfloat16* post_norm_w = nullptr;  // [1280]

    // Dense MLP (Layer 0)
    const __nv_bfloat16* dense_gu_w = nullptr;   // packed [2*6848, 1280] = [gate; up]
    const __nv_bfloat16* dense_down_w = nullptr; // [1280, 6848]

    // MoE MLP (Layers 1..11)
    const __nv_bfloat16* gate_w = nullptr;       // [64, 1280]
    const __nv_bfloat16* shared_gu_w = nullptr;  // packed [2*1792, 1280] = [gate; up]
    const __nv_bfloat16* shared_down_w = nullptr;// [1280, 1792]
    const __nv_bfloat16* exp_gu_w = nullptr;     // packed [64, 2*896, 1280] (BF16 mode)
    const __nv_bfloat16* exp_down_w = nullptr;   // packed [64, 1280, 896] (BF16 mode)

    // Optional Selective Q8_0 (group=32 INT8) for ONLY the 64 routed experts (--moe-q8)
    bool moe_is_q8 = false;
    const int8_t* exp_gu_q8 = nullptr;           // [64, 2*896, 1280] int8
    const __half* exp_gu_sc = nullptr;           // [64, 2*896, 1280/32] fp16
    const int8_t* exp_down_q8 = nullptr;         // [64, 1280, 896] int8
    const __half* exp_down_sc = nullptr;         // [64, 1280, 896/32] fp16
};

struct DsocrWeights {
    void* d_arena = nullptr;
    size_t arena_bytes = 0;
    std::vector<uint8_t> h_sleep_arena;  // Used only while in /sleep?level=1 state (offloaded from GPU VRAM to CPU RAM)
    bool is_sleeping = false;

    // Saved byte offsets so wake_from_host() can rebind every device pointer after cudaMalloc!
    struct SavedOffsets {
        size_t sam_patch_w, sam_patch_b, sam_pos_embed;
        size_t sam_neck0_w, sam_neck1_w, sam_neck1_b, sam_neck2_w, sam_neck3_w, sam_neck3_b, sam_net2_w, sam_net3_w;
        size_t clip_cls_embed, clip_pos_embed, clip_pre_ln_w, clip_pre_ln_b;
        size_t proj_w, proj_b, image_newline, view_seperator;
        size_t embed_tokens, final_norm_w, lm_head_w;
        struct SamOff {
            size_t norm1_w, norm1_b, qkv_w, qkv_b, proj_w, proj_b, rel_pos_h, rel_pos_w;
            size_t norm2_w, norm2_b, mlp_lin1_w, mlp_lin1_b, mlp_lin2_w, mlp_lin2_b;
            int rel_len;
        };
        struct ClipOff {
            size_t ln1_w, ln1_b, qkv_w, qkv_b, out_w, out_b, ln2_w, ln2_b, fc1_w, fc1_b, fc2_w, fc2_b;
        };
        struct LayerOff {
            bool is_moe = false;
            bool moe_q8 = false;
            size_t in_norm_w, qkv_w, o_proj_w, post_norm_w;
            size_t dense_gu_w, dense_down_w;
            size_t gate_w, shared_gu_w, shared_down_w, exp_gu_w, exp_down_w;
            size_t exp_gu_q8, exp_gu_sc, exp_down_q8, exp_down_sc;
        };
        std::vector<SamOff> sam;
        std::vector<ClipOff> clip;
        std::vector<LayerOff> layers;
    } saved_offs_{};

    // Vision: SAM ViT-B
    const __nv_bfloat16* sam_patch_w = nullptr;  // [768, 3, 16, 16]
    const __nv_bfloat16* sam_patch_b = nullptr;  // [768]
    const __nv_bfloat16* sam_pos_embed = nullptr;// [64, 64, 768]
    std::vector<SamBlockWeights> sam_blocks;     // 12 blocks
    const __nv_bfloat16* sam_neck0_w = nullptr;  // [256, 768, 1, 1]
    const __nv_bfloat16* sam_neck1_w = nullptr;  // [256]
    const __nv_bfloat16* sam_neck1_b = nullptr;  // [256]
    const __nv_bfloat16* sam_neck2_w = nullptr;  // [256, 256, 3, 3]
    const __nv_bfloat16* sam_neck3_w = nullptr;  // [256]
    const __nv_bfloat16* sam_neck3_b = nullptr;  // [256]
    const __nv_bfloat16* sam_net2_w = nullptr;   // [512, 256, 3, 3]
    const __nv_bfloat16* sam_net3_w = nullptr;   // [1024, 512, 3, 3]

    // Vision: CLIP-L-14-224
    const __nv_bfloat16* clip_cls_embed = nullptr;   // [1024]
    const __nv_bfloat16* clip_pos_embed = nullptr;   // [257, 1024]
    const __nv_bfloat16* clip_pre_ln_w = nullptr;    // [1024]
    const __nv_bfloat16* clip_pre_ln_b = nullptr;    // [1024]
    std::vector<ClipLayerWeights> clip_layers;       // 24 layers

    // Vision Projector & special vision embeddings
    const __nv_bfloat16* proj_w = nullptr;           // [1280, 2048]
    const __nv_bfloat16* proj_b = nullptr;           // [1280]
    const __nv_bfloat16* image_newline = nullptr;    // [1280]
    const __nv_bfloat16* view_seperator = nullptr;   // [1280]

    // LLM
    const __nv_bfloat16* embed_tokens = nullptr;     // [129280, 1280]
    std::vector<DecoderLayerWeights> layers;         // 12 layers
    const __nv_bfloat16* final_norm_w = nullptr;     // [1280]
    const __nv_bfloat16* lm_head_w = nullptr;        // [129280, 1280]

    // Precomputed CPU copies of base position embeddings for exact bicubic/linear interpolation at any image size
    std::vector<float> h_sam_pos_base;               // [64*64*768]
    std::vector<float> h_clip_pos_base;              // [257*1024]
    std::vector<std::vector<float>> h_sam_rel_h;     // [12][L*64]
    std::vector<std::vector<float>> h_sam_rel_w;     // [12][L*64]

    ~DsocrWeights() { release(); }

    void release() {
        if (d_arena) {
            cudaFree(d_arena);
            d_arena = nullptr;
        }
        h_sleep_arena.clear();
        h_sleep_arena.shrink_to_fit();
        arena_bytes = 0;
        is_sleeping = false;
    }

    void rebind_pointers() {
        uint8_t* d_base = static_cast<uint8_t*>(d_arena);
        auto ptr = [&](size_t off) -> const __nv_bfloat16* {
            return reinterpret_cast<const __nv_bfloat16*>(d_base + off);
        };
        const auto& o = saved_offs_;
        sam_patch_w = ptr(o.sam_patch_w);
        sam_patch_b = ptr(o.sam_patch_b);
        sam_pos_embed = ptr(o.sam_pos_embed);
        sam_blocks.resize(o.sam.size());
        for (size_t i = 0; i < o.sam.size(); ++i) {
            const auto& so = o.sam[i];
            auto& sb = sam_blocks[i];
            sb.norm1_w = ptr(so.norm1_w); sb.norm1_b = ptr(so.norm1_b);
            sb.qkv_w = ptr(so.qkv_w);     sb.qkv_b = ptr(so.qkv_b);
            sb.proj_w = ptr(so.proj_w);   sb.proj_b = ptr(so.proj_b);
            sb.rel_pos_h = ptr(so.rel_pos_h); sb.rel_pos_w = ptr(so.rel_pos_w);
            sb.norm2_w = ptr(so.norm2_w); sb.norm2_b = ptr(so.norm2_b);
            sb.mlp_lin1_w = ptr(so.mlp_lin1_w); sb.mlp_lin1_b = ptr(so.mlp_lin1_b);
            sb.mlp_lin2_w = ptr(so.mlp_lin2_w); sb.mlp_lin2_b = ptr(so.mlp_lin2_b);
            sb.rel_pos_len = so.rel_len;
        }
        sam_neck0_w = ptr(o.sam_neck0_w); sam_neck1_w = ptr(o.sam_neck1_w); sam_neck1_b = ptr(o.sam_neck1_b);
        sam_neck2_w = ptr(o.sam_neck2_w); sam_neck3_w = ptr(o.sam_neck3_w); sam_neck3_b = ptr(o.sam_neck3_b);
        sam_net2_w = ptr(o.sam_net2_w);   sam_net3_w = ptr(o.sam_net3_w);

        clip_cls_embed = ptr(o.clip_cls_embed);
        clip_pos_embed = ptr(o.clip_pos_embed);
        clip_pre_ln_w = ptr(o.clip_pre_ln_w);
        clip_pre_ln_b = ptr(o.clip_pre_ln_b);
        clip_layers.resize(o.clip.size());
        for (size_t i = 0; i < o.clip.size(); ++i) {
            const auto& co = o.clip[i];
            auto& cl = clip_layers[i];
            cl.ln1_w = ptr(co.ln1_w); cl.ln1_b = ptr(co.ln1_b);
            cl.qkv_w = ptr(co.qkv_w); cl.qkv_b = ptr(co.qkv_b);
            cl.out_w = ptr(co.out_w); cl.out_b = ptr(co.out_b);
            cl.ln2_w = ptr(co.ln2_w); cl.ln2_b = ptr(co.ln2_b);
            cl.fc1_w = ptr(co.fc1_w); cl.fc1_b = ptr(co.fc1_b);
            cl.fc2_w = ptr(co.fc2_w); cl.fc2_b = ptr(co.fc2_b);
        }

        proj_w = ptr(o.proj_w); proj_b = ptr(o.proj_b);
        image_newline = ptr(o.image_newline); view_seperator = ptr(o.view_seperator);

        embed_tokens = ptr(o.embed_tokens);
        final_norm_w = ptr(o.final_norm_w);
        lm_head_w = ptr(o.lm_head_w);
        layers.resize(o.layers.size());
        for (size_t l = 0; l < o.layers.size(); ++l) {
            const auto& lo = o.layers[l];
            auto& dl = layers[l];
            dl.is_moe = lo.is_moe;
            dl.in_norm_w = ptr(lo.in_norm_w);
            dl.qkv_w = ptr(lo.qkv_w);
            dl.o_proj_w = ptr(lo.o_proj_w);
            dl.post_norm_w = ptr(lo.post_norm_w);
            if (!lo.is_moe) {
                dl.dense_gu_w = ptr(lo.dense_gu_w);
                dl.dense_down_w = ptr(lo.dense_down_w);
            } else {
                dl.gate_w = ptr(lo.gate_w);
                dl.shared_gu_w = ptr(lo.shared_gu_w);
                dl.shared_down_w = ptr(lo.shared_down_w);
                dl.moe_is_q8 = lo.moe_q8;
                if (!lo.moe_q8) {
                    dl.exp_gu_w = ptr(lo.exp_gu_w);
                    dl.exp_down_w = ptr(lo.exp_down_w);
                } else {
                    dl.exp_gu_q8 = reinterpret_cast<const int8_t*>(d_base + lo.exp_gu_q8);
                    dl.exp_gu_sc = reinterpret_cast<const __half*>(d_base + lo.exp_gu_sc);
                    dl.exp_down_q8 = reinterpret_cast<const int8_t*>(d_base + lo.exp_down_q8);
                    dl.exp_down_sc = reinterpret_cast<const __half*>(d_base + lo.exp_down_sc);
                }
            }
        }
    }

    // Offload GPU weight arena to regular CPU RAM & free GPU arena (for Modal CPU/GPU snapshot /sleep?level=1)
    bool sleep_to_host(std::string& err) {
        if (is_sleeping) return true;
        if (!d_arena || arena_bytes == 0) { err = "weights not loaded"; return false; }
        auto t0 = std::chrono::steady_clock::now();
        h_sleep_arena.resize(arena_bytes);
        cudaError_t ce = cudaMemcpy(h_sleep_arena.data(), d_arena, arena_bytes, cudaMemcpyDeviceToHost);
        if (ce != cudaSuccess) {
            h_sleep_arena.clear();
            err = std::string("sleep D2H failed: ") + cudaGetErrorString(ce);
            return false;
        }
        cudaFree(d_arena);
        d_arena = nullptr;
        is_sleeping = true;
        double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        std::fprintf(stderr, "[strata-dsocr] Weights slept to CPU RAM (%.2f GiB) in %.2f s (%.2f GiB/s)\n",
                     (double)arena_bytes / (1024.0 * 1024.0 * 1024.0), sec,
                     ((double)arena_bytes / (1024.0 * 1024.0 * 1024.0)) / std::max(sec, 1e-6));
        return true;
    }

    // Stream weights back from CPU RAM -> GPU VRAM via PCIe DMA (~0.35s on L4!) and rebind all device pointers
    bool wake_from_host(std::string& err) {
        if (!is_sleeping) return true;
        auto t0 = std::chrono::steady_clock::now();
        cudaError_t ce = cudaMalloc(&d_arena, arena_bytes);
        if (ce != cudaSuccess) {
            err = std::string("wake cudaMalloc failed: ") + cudaGetErrorString(ce);
            return false;
        }
        ce = cudaMemcpy(d_arena, h_sleep_arena.data(), arena_bytes, cudaMemcpyHostToDevice);
        if (ce != cudaSuccess) {
            cudaFree(d_arena);
            d_arena = nullptr;
            err = std::string("wake H2D failed: ") + cudaGetErrorString(ce);
            return false;
        }
        h_sleep_arena.clear();
        h_sleep_arena.shrink_to_fit();
        is_sleeping = false;
        rebind_pointers();
        double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        std::fprintf(stderr, "[strata-dsocr] Weights woke to GPU VRAM (%.2f GiB) in %.2f s (%.2f GiB/s)\n",
                     (double)arena_bytes / (1024.0 * 1024.0 * 1024.0), sec,
                     ((double)arena_bytes / (1024.0 * 1024.0 * 1024.0)) / std::max(sec, 1e-6));
        return true;
    }

    bool load(const std::string& model_dir, const DsocrConfig& cfg, std::string& err, bool verbose = true, bool moe_q8 = false) {
        release();
        auto t0 = std::chrono::steady_clock::now();

        strata::nemochonk::SafetensorsDir st;
        if (!st.open(model_dir, err)) return false;

        // Plan exact aligned GPU offsets for every tensor (256-byte alignment for vectorized loads & cuBLAS)
        struct CopyJob {
            std::string name;
            size_t gpu_byte_off;
            size_t elems;
            // Optional Q8_0 (group=32) quantization job for routed MoE experts
            bool quant_q8 = false;
            size_t gpu_sc_byte_off = 0;
            int rows = 0;
            int cols = 0;
        };
        std::vector<CopyJob> jobs;
        jobs.reserve(2800);
        size_t cursor = 0;

        auto align256 = [](size_t x) { return (x + 255ull) & ~255ull; };
        auto alloc_bytes = [&](size_t nbytes) -> size_t {
            cursor = align256(cursor);
            size_t off = cursor;
            cursor += nbytes;
            return off;
        };
        auto alloc_bf16 = [&](size_t elems) -> size_t { return alloc_bytes(elems * 2ull); };
        auto queue_one = [&](const std::string& name, size_t elems) -> size_t {
            size_t off = alloc_bf16(elems);
            jobs.push_back({name, off, elems, false, 0, 0, 0});
            return off;
        };
        auto queue_into = [&](const std::string& name, size_t off, size_t elems) {
            jobs.push_back({name, off, elems, false, 0, 0, 0});
        };
        auto queue_q8_into = [&](const std::string& name, size_t q_off, size_t sc_off, int rows, int cols) {
            jobs.push_back({name, q_off, (size_t)rows * cols, true, sc_off, rows, cols});
        };

        // Record offsets into saved_offs_, then bind pointers after single cudaMalloc
        saved_offs_ = SavedOffsets{};
        auto& o = saved_offs_;
        o.sam.resize((size_t)cfg.sam_depth);
        o.clip.resize((size_t)cfg.clip_depth);
        o.layers.resize((size_t)cfg.num_hidden_layers);

        o.sam_patch_w = queue_one("model.sam_model.patch_embed.proj.weight", (size_t)768 * 3 * 16 * 16);
        o.sam_patch_b = queue_one("model.sam_model.patch_embed.proj.bias", 768);
        o.sam_pos_embed = queue_one("model.sam_model.pos_embed", (size_t)64 * 64 * 768);
        for (int i = 0; i < cfg.sam_depth; ++i) {
            std::string p = "model.sam_model.blocks." + std::to_string(i) + ".";
            int rlen = cfg.is_sam_global(i) ? (2 * cfg.sam_base_grid - 1) : (2 * cfg.sam_window_size - 1);
            auto& so = o.sam[(size_t)i];
            so.rel_len = rlen;
            so.norm1_w = queue_one(p + "norm1.weight", 768);
            so.norm1_b = queue_one(p + "norm1.bias", 768);
            so.qkv_w = queue_one(p + "attn.qkv.weight", (size_t)2304 * 768);
            so.qkv_b = queue_one(p + "attn.qkv.bias", 2304);
            so.proj_w = queue_one(p + "attn.proj.weight", (size_t)768 * 768);
            so.proj_b = queue_one(p + "attn.proj.bias", 768);
            so.rel_pos_h = queue_one(p + "attn.rel_pos_h", (size_t)rlen * 64);
            so.rel_pos_w = queue_one(p + "attn.rel_pos_w", (size_t)rlen * 64);
            so.norm2_w = queue_one(p + "norm2.weight", 768);
            so.norm2_b = queue_one(p + "norm2.bias", 768);
            so.mlp_lin1_w = queue_one(p + "mlp.lin1.weight", (size_t)3072 * 768);
            so.mlp_lin1_b = queue_one(p + "mlp.lin1.bias", 3072);
            so.mlp_lin2_w = queue_one(p + "mlp.lin2.weight", (size_t)768 * 3072);
            so.mlp_lin2_b = queue_one(p + "mlp.lin2.bias", 768);
        }
        o.sam_neck0_w = queue_one("model.sam_model.neck.0.weight", (size_t)256 * 768);
        o.sam_neck1_w = queue_one("model.sam_model.neck.1.weight", 256);
        o.sam_neck1_b = queue_one("model.sam_model.neck.1.bias", 256);
        o.sam_neck2_w = queue_one("model.sam_model.neck.2.weight", (size_t)256 * 256 * 9);
        o.sam_neck3_w = queue_one("model.sam_model.neck.3.weight", 256);
        o.sam_neck3_b = queue_one("model.sam_model.neck.3.bias", 256);
        o.sam_net2_w = queue_one("model.sam_model.net_2.weight", (size_t)512 * 256 * 9);
        o.sam_net3_w = queue_one("model.sam_model.net_3.weight", (size_t)1024 * 512 * 9);

        o.clip_cls_embed = queue_one("model.vision_model.embeddings.class_embedding", 1024);
        o.clip_pos_embed = queue_one("model.vision_model.embeddings.position_embedding.weight", (size_t)257 * 1024);
        o.clip_pre_ln_w = queue_one("model.vision_model.pre_layrnorm.weight", 1024);
        o.clip_pre_ln_b = queue_one("model.vision_model.pre_layrnorm.bias", 1024);
        for (int i = 0; i < cfg.clip_depth; ++i) {
            std::string p = "model.vision_model.transformer.layers." + std::to_string(i) + ".";
            auto& co = o.clip[(size_t)i];
            co.ln1_w = queue_one(p + "layer_norm1.weight", 1024);
            co.ln1_b = queue_one(p + "layer_norm1.bias", 1024);
            co.qkv_w = queue_one(p + "self_attn.qkv_proj.weight", (size_t)3072 * 1024);
            co.qkv_b = queue_one(p + "self_attn.qkv_proj.bias", 3072);
            co.out_w = queue_one(p + "self_attn.out_proj.weight", (size_t)1024 * 1024);
            co.out_b = queue_one(p + "self_attn.out_proj.bias", 1024);
            co.ln2_w = queue_one(p + "layer_norm2.weight", 1024);
            co.ln2_b = queue_one(p + "layer_norm2.bias", 1024);
            co.fc1_w = queue_one(p + "mlp.fc1.weight", (size_t)4096 * 1024);
            co.fc1_b = queue_one(p + "mlp.fc1.bias", 4096);
            co.fc2_w = queue_one(p + "mlp.fc2.weight", (size_t)1024 * 4096);
            co.fc2_b = queue_one(p + "mlp.fc2.bias", 1024);
        }

        o.proj_w = queue_one("model.projector.layers.weight", (size_t)cfg.hidden_size * cfg.proj_in_dim);
        o.proj_b = queue_one("model.projector.layers.bias", (size_t)cfg.hidden_size);
        o.image_newline = queue_one("model.image_newline", (size_t)cfg.hidden_size);
        o.view_seperator = queue_one("model.view_seperator", (size_t)cfg.hidden_size);

        // LLM
        const size_t H = (size_t)cfg.hidden_size;
        const size_t V = (size_t)cfg.vocab_size;
        o.embed_tokens = queue_one("model.embed_tokens.weight", V * H);

        for (int l = 0; l < cfg.num_hidden_layers; ++l) {
            std::string p = "model.layers." + std::to_string(l) + ".";
            auto& lo = o.layers[(size_t)l];
            lo.is_moe = (l >= cfg.first_k_dense_replace);
            lo.moe_q8 = moe_q8;
            lo.in_norm_w = queue_one(p + "input_layernorm.weight", H);

            // Pack Q, K, V contiguously -> [3*H, H]
            lo.qkv_w = alloc_bf16(3 * H * H);
            queue_into(p + "self_attn.q_proj.weight", lo.qkv_w + 0 * H * H * 2, H * H);
            queue_into(p + "self_attn.k_proj.weight", lo.qkv_w + 1 * H * H * 2, H * H);
            queue_into(p + "self_attn.v_proj.weight", lo.qkv_w + 2 * H * H * 2, H * H);

            lo.o_proj_w = queue_one(p + "self_attn.o_proj.weight", H * H);
            lo.post_norm_w = queue_one(p + "post_attention_layernorm.weight", H);

            if (!lo.is_moe) {
                size_t I = (size_t)cfg.intermediate_size;
                lo.dense_gu_w = alloc_bf16(2 * I * H);
                queue_into(p + "mlp.gate_proj.weight", lo.dense_gu_w + 0, I * H);
                queue_into(p + "mlp.up_proj.weight", lo.dense_gu_w + I * H * 2, I * H);
                lo.dense_down_w = queue_one(p + "mlp.down_proj.weight", H * I);
            } else {
                size_t E = (size_t)cfg.n_routed_experts;
                size_t MI = (size_t)cfg.moe_intermediate_size;
                size_t SI = (size_t)cfg.shared_intermediate_size();
                lo.gate_w = queue_one(p + "mlp.gate.weight", E * H);

                lo.shared_gu_w = alloc_bf16(2 * SI * H);
                queue_into(p + "mlp.shared_experts.gate_proj.weight", lo.shared_gu_w + 0, SI * H);
                queue_into(p + "mlp.shared_experts.up_proj.weight", lo.shared_gu_w + SI * H * 2, SI * H);
                lo.shared_down_w = queue_one(p + "mlp.shared_experts.down_proj.weight", H * SI);

                if (!moe_q8) {
                    lo.exp_gu_w = alloc_bf16(E * 2 * MI * H);
                    lo.exp_down_w = alloc_bf16(E * H * MI);
                    for (size_t e = 0; e < E; ++e) {
                        std::string ep = p + "mlp.experts." + std::to_string(e) + ".";
                        size_t gu_base = lo.exp_gu_w + e * (2 * MI * H * 2);
                        queue_into(ep + "gate_proj.weight", gu_base, MI * H);
                        queue_into(ep + "up_proj.weight", gu_base + MI * H * 2, MI * H);
                        queue_into(ep + "down_proj.weight", lo.exp_down_w + e * (H * MI * 2), H * MI);
                    }
                } else {
                    lo.exp_gu_q8 = alloc_bytes(E * 2 * MI * H);
                    lo.exp_gu_sc = alloc_bytes(E * 2 * MI * (H / 32) * 2);
                    lo.exp_down_q8 = alloc_bytes(E * H * MI);
                    lo.exp_down_sc = alloc_bytes(E * H * (MI / 32) * 2);
                    for (size_t e = 0; e < E; ++e) {
                        std::string ep = p + "mlp.experts." + std::to_string(e) + ".";
                        size_t gq_base = lo.exp_gu_q8 + e * (2 * MI * H);
                        size_t gs_base = lo.exp_gu_sc + e * (2 * MI * (H / 32) * 2);
                        queue_q8_into(ep + "gate_proj.weight", gq_base, gs_base, (int)MI, (int)H);
                        queue_q8_into(ep + "up_proj.weight", gq_base + MI * H, gs_base + MI * (H / 32) * 2, (int)MI, (int)H);
                        queue_q8_into(ep + "down_proj.weight",
                                      lo.exp_down_q8 + e * (H * MI),
                                      lo.exp_down_sc + e * (H * (MI / 32) * 2),
                                      (int)H, (int)MI);
                    }
                }
            }
        }
        o.final_norm_w = queue_one("model.norm.weight", H);
        o.lm_head_w = queue_one("lm_head.weight", V * H);

        arena_bytes = align256(cursor);
        cudaError_t ce = cudaMalloc(&d_arena, arena_bytes);
        if (ce != cudaSuccess) {
            err = std::string("cudaMalloc weight arena (") + std::to_string(arena_bytes >> 20) +
                  " MiB) failed: " + cudaGetErrorString(ce);
            return false;
        }

        // Pinned host staging buffer (32 MiB) + optional 32 MiB GPU staging buffer for fast GPU-side Q8_0 quantization!
        constexpr size_t kStageBytes = 32ull << 20;
        void* h_stage = nullptr;
        bool pinned = (cudaMallocHost(&h_stage, kStageBytes) == cudaSuccess);
        std::vector<uint8_t> fallback_buf;
        if (!pinned) {
            fallback_buf.resize(kStageBytes);
            h_stage = fallback_buf.data();
        }
        __nv_bfloat16* d_q_stage = nullptr;
        if (moe_q8) {
            ce = cudaMalloc(&d_q_stage, 8ull << 20);  // 8 MiB suffices for any single routed expert tensor (~2.3 MiB)
            if (ce != cudaSuccess) {
                if (pinned) cudaFreeHost(h_stage);
                release();
                err = "cudaMalloc d_q_stage failed";
                return false;
            }
        }
        cudaStream_t stream = nullptr;
        cudaStreamCreate(&stream);

        uint8_t* d_base = static_cast<uint8_t*>(d_arena);
        for (const auto& job : jobs) {
            if (job.quant_q8) {
                // Read BF16 into pinned host staging -> async H2D -> GPU warp-parallel Q8_0 quantization (~0.05 ms/tensor!)
                size_t nbytes = job.elems * 2ull;
                cudaStreamSynchronize(stream);
                if (!st.read_bf16(job.name, h_stage, job.elems, err)) {
                    cudaStreamDestroy(stream);
                    if (d_q_stage) cudaFree(d_q_stage);
                    if (pinned) cudaFreeHost(h_stage);
                    release();
                    return false;
                }
                ce = cudaMemcpyAsync(d_q_stage, h_stage, nbytes, cudaMemcpyHostToDevice, stream);
                if (ce == cudaSuccess) {
                    kernels::quantize_weight_bf16_to_q8(
                        d_q_stage,
                        reinterpret_cast<int8_t*>(d_base + job.gpu_byte_off),
                        reinterpret_cast<__half*>(d_base + job.gpu_sc_byte_off),
                        job.rows, job.cols, stream);
                }
            } else {
                size_t nbytes = job.elems * 2ull;
                if (nbytes <= kStageBytes) {
                    cudaStreamSynchronize(stream);
                    if (!st.read_bf16(job.name, h_stage, job.elems, err)) {
                        cudaStreamDestroy(stream);
                        if (d_q_stage) cudaFree(d_q_stage);
                        if (pinned) cudaFreeHost(h_stage);
                        release();
                        return false;
                    }
                    ce = cudaMemcpyAsync(d_base + job.gpu_byte_off, h_stage, nbytes, cudaMemcpyHostToDevice, stream);
                } else {
                    cudaStreamSynchronize(stream);
                    std::vector<uint16_t> big(job.elems);
                    if (!st.read_bf16(job.name, big.data(), job.elems, err)) {
                        cudaStreamDestroy(stream);
                        if (d_q_stage) cudaFree(d_q_stage);
                        if (pinned) cudaFreeHost(h_stage);
                        release();
                        return false;
                    }
                    ce = cudaMemcpy(d_base + job.gpu_byte_off, big.data(), nbytes, cudaMemcpyHostToDevice);
                }
            }
            if (ce != cudaSuccess) {
                err = std::string("H2D copy failed for ") + job.name + ": " + cudaGetErrorString(ce);
                cudaStreamDestroy(stream);
                if (d_q_stage) cudaFree(d_q_stage);
                if (pinned) cudaFreeHost(h_stage);
                release();
                return false;
            }
        }
        cudaStreamSynchronize(stream);
        cudaStreamDestroy(stream);
        if (d_q_stage) cudaFree(d_q_stage);
        if (pinned) cudaFreeHost(h_stage);

        // Also keep tiny CPU FP32 copies of base position embeddings for exact bicubic/linear resizing
        if (!st.read_as_f32("model.sam_model.pos_embed", h_sam_pos_base, (size_t)64 * 64 * 768, err)) return false;
        if (!st.read_as_f32("model.vision_model.embeddings.position_embedding.weight", h_clip_pos_base, (size_t)257 * 1024, err)) return false;
        h_sam_rel_h.resize((size_t)cfg.sam_depth);
        h_sam_rel_w.resize((size_t)cfg.sam_depth);
        for (int i = 0; i < cfg.sam_depth; ++i) {
            std::string p = "model.sam_model.blocks." + std::to_string(i) + ".attn.";
            size_t rlen = (size_t)o.sam[(size_t)i].rel_len;
            if (!st.read_as_f32(p + "rel_pos_h", h_sam_rel_h[(size_t)i], rlen * 64, err)) return false;
            if (!st.read_as_f32(p + "rel_pos_w", h_sam_rel_w[(size_t)i], rlen * 64, err)) return false;
        }

        // Bind typed device pointers
        rebind_pointers();

        if (verbose) {
            double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            std::fprintf(stderr, "[strata-dsocr] Loaded %zu tensors (%.2f GiB %s) in %.2f s (%.2f GiB/s)\n",
                         jobs.size(), (double)arena_bytes / (1024.0 * 1024.0 * 1024.0),
                         moe_q8 ? "BF16+MoE-Q8_0" : "BF16",
                         sec, ((double)arena_bytes / (1024.0 * 1024.0 * 1024.0)) / std::max(sec, 1e-6));
        }
        return true;
    }
};

}  // namespace strata::dsocr
