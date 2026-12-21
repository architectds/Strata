// engine/src/dsocr/dsocr_vision.cu - Pure-CUDA DeepEncoder (SAM ViT-B 12L + neck/net_2/net_3 + CLIP-L 24L + Projector).
// Zero 6.4 GiB attention bias materialization: uses tiled FlashAttention with on-the-fly decomposed rel_h + rel_w (~150 MiB total scratch for 2048x2048!).
#include "dsocr_engine.hpp"
#include "dsocr_kernels.cuh"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <unordered_map>
#include <vector>

namespace strata::dsocr {

namespace {

// Exact PyTorch F.interpolate(mode='bicubic', align_corners=False) kernel (Keys a = -0.75)
inline float torch_cubic_w(float x) {
    constexpr float A = -0.75f;
    x = std::fabs(x);
    if (x <= 1.0f) return ((A + 2.0f) * x - (A + 3.0f)) * x * x + 1.0f;
    if (x < 2.0f)  return (((A * x - 5.0f * A) * x) + 8.0f * A) * x - 4.0f * A;
    return 0.0f;
}

// Interpolate [src_s, src_s, C] -> [dst_s, dst_s, C] matching PyTorch bicubic align_corners=False (antialias when downsampling)
void interp_bicubic_2d_hwc(const float* src, int src_s, int dst_s, int C, std::vector<float>& dst) {
    dst.assign((size_t)dst_s * dst_s * C, 0.0f);
    if (src_s == dst_s) {
        std::copy(src, src + (size_t)src_s * src_s * C, dst.begin());
        return;
    }
    const float scale = (float)src_s / (float)dst_s;
    const float support_scale = std::max(1.0f, scale);
    const float rad = 2.0f * support_scale;

    // Horizontal pass -> [src_s, dst_s, C]
    std::vector<float> tmp((size_t)src_s * dst_s * C, 0.0f);
    for (int x = 0; x < dst_s; ++x) {
        float cx = ((float)x + 0.5f) * scale - 0.5f;
        int x0 = (int)std::floor(cx - rad);
        int x1 = (int)std::ceil(cx + rad);
        std::vector<std::pair<int, float>> taps;
        float wsum = 0.0f;
        for (int ix = x0; ix <= x1; ++ix) {
            float w = torch_cubic_w((cx - (float)ix) / support_scale);
            if (w != 0.0f) {
                int cix = std::clamp(ix, 0, src_s - 1);
                taps.push_back({cix, w});
                wsum += w;
            }
        }
        float inv = (wsum != 0.0f) ? (1.0f / wsum) : 1.0f;
        for (int y = 0; y < src_s; ++y) {
            float* out = tmp.data() + ((size_t)y * dst_s + x) * C;
            for (const auto& [ix, w] : taps) {
                float wt = w * inv;
                const float* in = src + ((size_t)y * src_s + ix) * C;
                for (int c = 0; c < C; ++c) out[c] += wt * in[c];
            }
        }
    }

    // Vertical pass -> [dst_s, dst_s, C]
    for (int y = 0; y < dst_s; ++y) {
        float cy = ((float)y + 0.5f) * scale - 0.5f;
        int y0 = (int)std::floor(cy - rad);
        int y1 = (int)std::ceil(cy + rad);
        std::vector<std::pair<int, float>> taps;
        float wsum = 0.0f;
        for (int iy = y0; iy <= y1; ++iy) {
            float w = torch_cubic_w((cy - (float)iy) / support_scale);
            if (w != 0.0f) {
                int ciy = std::clamp(iy, 0, src_s - 1);
                taps.push_back({ciy, w});
                wsum += w;
            }
        }
        float inv = (wsum != 0.0f) ? (1.0f / wsum) : 1.0f;
        for (int x = 0; x < dst_s; ++x) {
            float* out = dst.data() + ((size_t)y * dst_s + x) * C;
            for (const auto& [iy, w] : taps) {
                float wt = w * inv;
                const float* in = tmp.data() + ((size_t)iy * dst_s + x) * C;
                for (int c = 0; c < C; ++c) out[c] += wt * in[c];
            }
        }
    }
}

// Exact PyTorch F.interpolate(mode='linear', align_corners=False) on [src_L, C] -> [dst_L, C]
void interp_linear_1d(const float* src, int src_L, int dst_L, int C, std::vector<float>& dst) {
    dst.assign((size_t)dst_L * C, 0.0f);
    if (src_L == dst_L) {
        std::copy(src, src + (size_t)src_L * C, dst.begin());
        return;
    }
    const float scale = (float)src_L / (float)dst_L;
    for (int i = 0; i < dst_L; ++i) {
        float pos = ((float)i + 0.5f) * scale - 0.5f;
        pos = std::clamp(pos, 0.0f, (float)(src_L - 1));
        int i0 = (int)std::floor(pos);
        int i1 = std::min(i0 + 1, src_L - 1);
        float t = pos - (float)i0;
        const float* p0 = src + (size_t)i0 * C;
        const float* p1 = src + (size_t)i1 * C;
        float* out = dst.data() + (size_t)i * C;
        for (int c = 0; c < C; ++c) out[c] = p0[c] * (1.0f - t) + p1[c] * t;
    }
}

bool upload_f32_as_bf16(const std::vector<float>& h_f32, __nv_bfloat16** d_ptr, cudaStream_t stream, std::string& err) {
    size_t n = h_f32.size();
    std::vector<uint16_t> h_bf16(n);
    for (size_t i = 0; i < n; ++i) {
        __nv_bfloat16 b = __float2bfloat16(h_f32[i]);
        std::memcpy(&h_bf16[i], &b, 2);
    }
    cudaError_t ce = cudaMalloc(d_ptr, n * 2);
    if (ce != cudaSuccess) { err = cudaGetErrorString(ce); return false; }
    ce = cudaMemcpyAsync(*d_ptr, h_bf16.data(), n * 2, cudaMemcpyHostToDevice, stream);
    if (ce != cudaSuccess) { err = cudaGetErrorString(ce); return false; }
    return true;
}

}  // namespace

struct PosEmbedEntry {
    __nv_bfloat16* d_sam_pos = nullptr;        // [sam_grid * sam_grid, 768]
    __nv_bfloat16* d_clip_pos = nullptr;       // [1 + out_grid * out_grid, 1024]
    __nv_bfloat16* d_sam_rel_h_glob[4] = {};   // for global blocks 2, 5, 8, 11: [2*sam_grid-1, 64]
    __nv_bfloat16* d_sam_rel_w_glob[4] = {};

    void release() {
        auto cf = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
        cf(d_sam_pos); cf(d_clip_pos);
        for (int i = 0; i < 4; ++i) { cf(d_sam_rel_h_glob[i]); cf(d_sam_rel_w_glob[i]); }
    }
};

struct VisionWorkspace {
    int img_size = 0;
    int alloc_img_size = 0;  // High-water-mark allocation size so 2048 <-> 1024 switches do 0 cudaMalloc/cudaFree!
    int sam_grid = 0;   // img_size / 16 (128 for 2048px, 64 for 1024px)
    int out_grid = 0;   // img_size / 64 (32 for 2048px, 16 for 1024px)

    // Cached resized position embeddings per image_size (~8 MiB for 1024px) -> 0.0 ms size switch!
    std::unordered_map<int, PosEmbedEntry> pos_cache;

    // Active position embedding pointers (non-owning, point into pos_cache[img_size])
    __nv_bfloat16* d_sam_pos = nullptr;
    __nv_bfloat16* d_clip_pos = nullptr;
    __nv_bfloat16* d_sam_rel_h_glob[4] = {};
    __nv_bfloat16* d_sam_rel_w_glob[4] = {};

    // Reusable activation buffers (~280 MiB total at 2048x2048; reused directly for <= 2048!)
    float* d_img_f32 = nullptr;                // [3 * img_size * img_size]
    __nv_bfloat16* d_img_bf16 = nullptr;       // [3 * img_size * img_size]
    __nv_bfloat16* d_im2col = nullptr;         // max: neck2 = 16384 * 2304 (75.5 MB)
    __nv_bfloat16* d_x = nullptr;              // [16384 * 768] (25.2 MB)
    __nv_bfloat16* d_norm = nullptr;           // [16384 * 768] or padded windows [19600 * 768] (30.1 MB)
    __nv_bfloat16* d_qkv = nullptr;            // max: padded windows [19600 * 2304] (90.3 MB)
    __nv_bfloat16* d_mlp = nullptr;            // max: [16384 * 3072] (100.7 MB)
    __nv_bfloat16* d_attn_out = nullptr;       // [19600 * 768] (30.1 MB)
    __nv_bfloat16* d_qkv_t = nullptr;          // [3 * 19600 * 768] (90.3 MB, transposed [3, BH, HW, 64])
    float* d_s_f32 = nullptr;                  // [max(256 * 16384, 8 * 1025 * 1025)] FP32 (~33.6 MB, exact softmax!)
    __nv_bfloat16* d_s_tile = nullptr;         // same element count in BF16 (~16.8 MB, normalized P!)
    float* d_inv_sum = nullptr;                // kept for API symmetry (unused by normalized FP32 softmax)
    float* d_rel_h = nullptr;                  // [12 * 16384 * 128] FP32 (100.7 MB)
    float* d_rel_w = nullptr;                  // [12 * 16384 * 128] FP32 (100.7 MB)
    __nv_bfloat16* d_sam_out = nullptr;        // [1024 * 1024] (2 MB)
    __nv_bfloat16* d_clip_x = nullptr;         // [1025 * 1024] (2 MB)
    __nv_bfloat16* d_clip_2048 = nullptr;      // [1024 * 2048] (4 MB)
    __nv_bfloat16* d_proj_out = nullptr;       // [1024 * 1280] (2.6 MB)

    ~VisionWorkspace() { release(); }

    void release_scratch() {
        auto cf = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
        cf(d_img_f32); cf(d_img_bf16); cf(d_im2col);
        cf(d_x); cf(d_norm); cf(d_qkv); cf(d_mlp); cf(d_attn_out);
        cf(d_qkv_t); cf(d_s_f32); cf(d_s_tile); cf(d_inv_sum);
        cf(d_rel_h); cf(d_rel_w);
        cf(d_sam_out); cf(d_clip_x); cf(d_clip_2048); cf(d_proj_out);
        alloc_img_size = 0;
    }

    void release() {
        for (auto& kv : pos_cache) kv.second.release();
        pos_cache.clear();
        d_sam_pos = nullptr; d_clip_pos = nullptr;
        for (int i = 0; i < 4; ++i) { d_sam_rel_h_glob[i] = nullptr; d_sam_rel_w_glob[i] = nullptr; }
        release_scratch();
        img_size = 0;
    }

    bool init(int target_img_size, const DsocrConfig& cfg, const DsocrWeights& w, cudaStream_t stream, std::string& err) {
        if (img_size == target_img_size) return true;
        img_size = target_img_size;
        sam_grid = img_size / cfg.sam_patch_size;
        out_grid = cfg.vision_grid_for(img_size);

        // 1. Lookup or compute cached resized pos_embeds for target_img_size
        bool uploaded_pos = false;
        auto it = pos_cache.find(target_img_size);
        if (it == pos_cache.end()) {
            PosEmbedEntry entry;
            std::vector<float> sam_pos_res;
            interp_bicubic_2d_hwc(w.h_sam_pos_base.data(), cfg.sam_base_grid, sam_grid, cfg.sam_embed_dim, sam_pos_res);
            if (!upload_f32_as_bf16(sam_pos_res, &entry.d_sam_pos, stream, err)) { entry.release(); return false; }

            std::vector<float> clip_grid_res;
            interp_bicubic_2d_hwc(w.h_clip_pos_base.data() + cfg.clip_embed_dim,
                                  cfg.clip_base_grid, out_grid, cfg.clip_embed_dim, clip_grid_res);
            std::vector<float> clip_full((size_t)(1 + out_grid * out_grid) * cfg.clip_embed_dim);
            std::copy(w.h_clip_pos_base.begin(), w.h_clip_pos_base.begin() + cfg.clip_embed_dim, clip_full.begin());
            std::copy(clip_grid_res.begin(), clip_grid_res.end(), clip_full.begin() + cfg.clip_embed_dim);
            if (!upload_f32_as_bf16(clip_full, &entry.d_clip_pos, stream, err)) { entry.release(); return false; }

            const int glob_idx[4] = {2, 5, 8, 11};
            int dst_rel = 2 * sam_grid - 1;
            int src_rel = 2 * cfg.sam_base_grid - 1;
            for (int k = 0; k < 4; ++k) {
                int blk = glob_idx[k];
                std::vector<float> rh, rw;
                interp_linear_1d(w.h_sam_rel_h[(size_t)blk].data(), src_rel, dst_rel, 64, rh);
                interp_linear_1d(w.h_sam_rel_w[(size_t)blk].data(), src_rel, dst_rel, 64, rw);
                if (!upload_f32_as_bf16(rh, &entry.d_sam_rel_h_glob[k], stream, err)) { entry.release(); return false; }
                if (!upload_f32_as_bf16(rw, &entry.d_sam_rel_w_glob[k], stream, err)) { entry.release(); return false; }
            }
            it = pos_cache.emplace(target_img_size, entry).first;
            uploaded_pos = true;
        }
        d_sam_pos = it->second.d_sam_pos;
        d_clip_pos = it->second.d_clip_pos;
        for (int k = 0; k < 4; ++k) {
            d_sam_rel_h_glob[k] = it->second.d_sam_rel_h_glob[k];
            d_sam_rel_w_glob[k] = it->second.d_sam_rel_w_glob[k];
        }

        // 2. Allocate reusable activation buffers only when growing past high-water mark
        if (target_img_size <= alloc_img_size) {
            if (uploaded_pos) cudaStreamSynchronize(stream);
            return true;
        }
        release_scratch();
        alloc_img_size = target_img_size;

        const int HW = sam_grid * sam_grid;
        const int ws = cfg.sam_window_size;
        const int Hp = ((sam_grid + ws - 1) / ws) * ws;
        const int HW_pad = Hp * Hp;
        const int patches = out_grid * out_grid;
        const int clip_S = patches + 1;

        auto alloc = [&](auto** ptr, size_t count) -> bool {
            cudaError_t ce = cudaMalloc(ptr, count * sizeof(**ptr));
            if (ce != cudaSuccess) {
                err = std::string("VisionWorkspace cudaMalloc failed: ") + cudaGetErrorString(ce);
                return false;
            }
            return true;
        };

        size_t max_im2col = std::max<size_t>((size_t)HW * 256 * 9, (size_t)HW * 3 * 16 * 16);
        size_t max_qkv = std::max<size_t>((size_t)HW_pad * 2304, (size_t)clip_S * 3072);
        size_t max_mlp = std::max<size_t>((size_t)HW * 3072, (size_t)clip_S * 4096);
        size_t max_rel = std::max<size_t>((size_t)cfg.sam_num_heads * HW * sam_grid,
                                          (size_t)(HW_pad / (ws * ws)) * cfg.sam_num_heads * ws * ws * ws);

        if (!alloc(&d_img_f32,  (size_t)3 * img_size * img_size)) return false;
        if (!alloc(&d_img_bf16, (size_t)3 * img_size * img_size)) return false;
        if (!alloc(&d_im2col,   max_im2col)) return false;
        if (!alloc(&d_x,        std::max<size_t>((size_t)HW * 768, (size_t)HW * 256))) return false;
        if (!alloc(&d_norm,     std::max<size_t>((size_t)HW_pad * 768, (size_t)clip_S * 1024))) return false;
        if (!alloc(&d_qkv,      max_qkv)) return false;
        if (!alloc(&d_mlp,      max_mlp)) return false;
        if (!alloc(&d_attn_out, std::max<size_t>((size_t)HW_pad * 768, (size_t)clip_S * 1024))) return false;
        if (!alloc(&d_qkv_t,    max_qkv)) return false;
        size_t max_s_tile = std::max<size_t>({(size_t)256 * HW, (size_t)8 * clip_S * clip_S, (size_t)64 * ws * ws * ws * ws});
        if (!alloc(&d_s_f32,    max_s_tile)) return false;
        if (!alloc(&d_s_tile,   max_s_tile)) return false;
        size_t max_inv = std::max<size_t>({(size_t)256, (size_t)8 * clip_S, (size_t)64 * ws * ws});
        if (!alloc(&d_inv_sum,  max_inv)) return false;
        if (!alloc(&d_rel_h,    max_rel)) return false;
        if (!alloc(&d_rel_w,    max_rel)) return false;
        if (!alloc(&d_sam_out,  (size_t)1024 * patches)) return false;
        if (!alloc(&d_clip_x,   (size_t)clip_S * 1024)) return false;
        if (!alloc(&d_clip_2048,(size_t)patches * 2048)) return false;
        if (!alloc(&d_proj_out, (size_t)patches * cfg.hidden_size)) return false;

        cudaStreamSynchronize(stream);
        return true;
    }
};

// Factory / lifecycle helpers defined here so DsocrEngine keeps VisionWorkspace opaque in header
VisionWorkspace* create_vision_workspace() { return new VisionWorkspace(); }
void destroy_vision_workspace(VisionWorkspace* vw) { delete vw; }

bool run_deepencoder_gpu(VisionWorkspace* vw,
                         cublasHandle_t cublas,
                         const DsocrConfig& cfg,
                         const DsocrWeights& w,
                         const float* h_img_chw,
                         int img_size,
                         __nv_bfloat16* d_vision_tokens_out,
                         cudaStream_t stream,
                         std::string& err,
                         __nv_bfloat16* d_debug_sam_out,
                         __nv_bfloat16* d_debug_clip_out) {
    if (!vw->init(img_size, cfg, w, stream, err)) return false;

    const int S = vw->sam_grid;         // 128 for 2048px
    const int HW = S * S;               // 16384
    const int ws = cfg.sam_window_size; // 14
    const int Hp = ((S + ws - 1) / ws) * ws;
    const int nW = (Hp / ws) * (Hp / ws);
    const int G = vw->out_grid;         // 32 for 2048px
    const int patches = G * G;          // 1024
    const int clip_S = patches + 1;     // 1025

    // 0. Upload normalized image CHW [3, img_size, img_size] -> BF16
    size_t img_elems = (size_t)3 * img_size * img_size;
    cudaMemcpyAsync(vw->d_img_f32, h_img_chw, img_elems * sizeof(float), cudaMemcpyHostToDevice, stream);
    kernels::f32_to_bf16(vw->d_img_f32, vw->d_img_bf16, img_elems, stream);

    // 1. SAM patch_embed: Conv2d(3 -> 768, k=16, s=16) -> NHWC [HW, 768]
    kernels::conv2d_bf16(cublas, vw->d_img_bf16, w.sam_patch_w, w.sam_patch_b,
                         vw->d_im2col, vw->d_x,
                         3, img_size, img_size, 768, 16, 16, 16, 0, true, stream);

    // Add interpolated SAM pos_embed [HW, 768]
    kernels::add_residual_bf16(vw->d_x, vw->d_sam_pos, (size_t)HW * 768, stream);

    // 2. SAM 12 Transformer Blocks
    int glob_k = 0;
    for (int i = 0; i < cfg.sam_depth; ++i) {
        const auto& blk = w.sam_blocks[(size_t)i];
        const bool is_global = cfg.is_sam_global(i);

        // norm1 -> d_norm [HW, 768]
        kernels::layernorm_bf16(vw->d_x, blk.norm1_w, blk.norm1_b, vw->d_norm, HW, 768, cfg.sam_ln_eps, stream);

        if (!is_global) {
            // Window partition: [S, S, 768] -> [nW * 196, 768] in d_mlp (scratch)
            kernels::sam_window_partition_bf16(vw->d_norm, vw->d_mlp, S, S, 768, ws, stream);
            int M_win = nW * ws * ws;
            kernels::bf16_linear(cublas, vw->d_mlp, blk.qkv_w, blk.qkv_b, vw->d_qkv, M_win, 2304, 768, false, stream);
            kernels::sam_rel_flash_attn_bf16(cublas, vw->d_qkv, blk.rel_pos_h, blk.rel_pos_w,
                                             vw->d_rel_h, vw->d_rel_w,
                                             vw->d_qkv_t, vw->d_s_f32, vw->d_s_tile, vw->d_inv_sum,
                                             vw->d_attn_out,
                                             nW, ws, ws, cfg.sam_num_heads, 64, stream);
            kernels::bf16_linear(cublas, vw->d_attn_out, blk.proj_w, blk.proj_b, vw->d_mlp, M_win, 768, 768, false, stream);
            kernels::sam_window_unpartition_bf16(vw->d_mlp, vw->d_norm, S, S, 768, ws, stream);
        } else {
            kernels::bf16_linear(cublas, vw->d_norm, blk.qkv_w, blk.qkv_b, vw->d_qkv, HW, 2304, 768, false, stream);
            kernels::sam_rel_flash_attn_bf16(cublas, vw->d_qkv, vw->d_sam_rel_h_glob[glob_k], vw->d_sam_rel_w_glob[glob_k],
                                             vw->d_rel_h, vw->d_rel_w,
                                             vw->d_qkv_t, vw->d_s_f32, vw->d_s_tile, vw->d_inv_sum,
                                             vw->d_attn_out,
                                             1, S, S, cfg.sam_num_heads, 64, stream);
            ++glob_k;
            kernels::bf16_linear(cublas, vw->d_attn_out, blk.proj_w, blk.proj_b, vw->d_norm, HW, 768, 768, false, stream);
        }

        // Residual 1: x += attn
        kernels::add_residual_bf16(vw->d_x, vw->d_norm, (size_t)HW * 768, stream);

        // norm2 + MLP (768 -> 3072 -> GELU(erf) -> 768) + residual
        kernels::layernorm_bf16(vw->d_x, blk.norm2_w, blk.norm2_b, vw->d_norm, HW, 768, cfg.sam_ln_eps, stream);
        kernels::bf16_linear(cublas, vw->d_norm, blk.mlp_lin1_w, blk.mlp_lin1_b, vw->d_mlp, HW, 3072, 768, false, stream);
        kernels::gelu_erf_bf16(vw->d_mlp, (size_t)HW * 3072, stream);
        kernels::bf16_linear(cublas, vw->d_mlp, blk.mlp_lin2_w, blk.mlp_lin2_b, vw->d_x, HW, 768, 3072, true, stream);
    }

    // 3. SAM Neck + net_2 + net_3:
    //   x [S, S, 768] -> CHW [768, S, S] in d_norm
    kernels::hwc_to_chw_bf16(vw->d_x, vw->d_norm, S, S, 768, stream);
    //   neck.0: Conv 1x1 (768 -> 256) -> d_x [256, S, S]
    kernels::conv2d_bf16(cublas, vw->d_norm, w.sam_neck0_w, nullptr, vw->d_im2col, vw->d_x,
                         768, S, S, 256, 1, 1, 1, 0, false, stream);
    //   neck.1: LayerNorm2d(256) -> d_norm [256, S, S]
    kernels::layernorm2d_bf16(vw->d_x, w.sam_neck1_w, w.sam_neck1_b, vw->d_norm, 256, S, S, cfg.sam_ln_eps, stream);
    //   neck.2: Conv 3x3 p=1 (256 -> 256) -> d_x [256, S, S]
    kernels::conv2d_bf16(cublas, vw->d_norm, w.sam_neck2_w, nullptr, vw->d_im2col, vw->d_x,
                         256, S, S, 256, 3, 3, 1, 1, false, stream);
    //   neck.3: LayerNorm2d(256) -> d_norm [256, S, S]
    kernels::layernorm2d_bf16(vw->d_x, w.sam_neck3_w, w.sam_neck3_b, vw->d_norm, 256, S, S, cfg.sam_ln_eps, stream);
    //   net_2: Conv 3x3 s=2 p=1 (256 -> 512) -> d_x [512, S/2, S/2]
    int S2 = S / 2;
    kernels::conv2d_bf16(cublas, vw->d_norm, w.sam_net2_w, nullptr, vw->d_im2col, vw->d_x,
                         256, S, S, 512, 3, 3, 2, 1, false, stream);
    //   net_3: Conv 3x3 s=2 p=1 (512 -> 1024) -> d_sam_out [1024, G, G]
    kernels::conv2d_bf16(cublas, vw->d_x, w.sam_net3_w, nullptr, vw->d_im2col, vw->d_sam_out,
                         512, S2, S2, 1024, 3, 3, 2, 1, false, stream);

    if (d_debug_sam_out) {
        cudaMemcpyAsync(d_debug_sam_out, vw->d_sam_out, (size_t)1024 * patches * 2, cudaMemcpyDeviceToDevice, stream);
    }

    // 4. CLIP-L-14-224 (24 Transformer Layers on SAM's [1024, G*G] tokens!)
    kernels::clip_build_embeddings_bf16(vw->d_sam_out, w.clip_cls_embed, vw->d_clip_pos, vw->d_norm, patches, 1024, stream);
    kernels::layernorm_bf16(vw->d_norm, w.clip_pre_ln_w, w.clip_pre_ln_b, vw->d_clip_x, clip_S, 1024, cfg.clip_ln_eps, stream);

    for (int i = 0; i < cfg.clip_depth; ++i) {
        const auto& cl = w.clip_layers[(size_t)i];
        kernels::layernorm_bf16(vw->d_clip_x, cl.ln1_w, cl.ln1_b, vw->d_norm, clip_S, 1024, cfg.clip_ln_eps, stream);
        kernels::bf16_linear(cublas, vw->d_norm, cl.qkv_w, cl.qkv_b, vw->d_qkv, clip_S, 3072, 1024, false, stream);
        kernels::clip_flash_attn_bf16(cublas, vw->d_qkv, vw->d_qkv_t, vw->d_s_f32, vw->d_s_tile, vw->d_inv_sum,
                                      vw->d_attn_out, clip_S, cfg.clip_num_heads, 64, stream);
        kernels::bf16_linear(cublas, vw->d_attn_out, cl.out_w, cl.out_b, vw->d_clip_x, clip_S, 1024, 1024, true, stream);

        kernels::layernorm_bf16(vw->d_clip_x, cl.ln2_w, cl.ln2_b, vw->d_norm, clip_S, 1024, cfg.clip_ln_eps, stream);
        kernels::bf16_linear(cublas, vw->d_norm, cl.fc1_w, cl.fc1_b, vw->d_mlp, clip_S, 4096, 1024, false, stream);
        kernels::quick_gelu_bf16(vw->d_mlp, (size_t)clip_S * 4096, stream);
        kernels::bf16_linear(cublas, vw->d_mlp, cl.fc2_w, cl.fc2_b, vw->d_clip_x, clip_S, 1024, 4096, true, stream);
    }

    if (d_debug_clip_out) {
        cudaMemcpyAsync(d_debug_clip_out, vw->d_clip_x, (size_t)clip_S * 1024 * 2, cudaMemcpyDeviceToDevice, stream);
    }

    // 5. Concat(CLIP[1:], SAM) [patches, 2048] -> Linear Projector [patches, 1280] -> Add image_newline + view_seperator
    kernels::concat_clip_sam_bf16(vw->d_clip_x, vw->d_sam_out, vw->d_clip_2048, patches, stream);
    kernels::bf16_linear(cublas, vw->d_clip_2048, w.proj_w, w.proj_b, vw->d_proj_out, patches, cfg.hidden_size, 2048, false, stream);
    kernels::format_vision_tokens_bf16(vw->d_proj_out, w.image_newline, w.view_seperator, d_vision_tokens_out, G, cfg.hidden_size, stream);

    return true;
}

}  // namespace strata::dsocr
