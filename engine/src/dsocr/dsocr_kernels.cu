// engine/src/dsocr/dsocr_kernels.cu - Complete CUDA kernel implementation for DeepseekOCRForCausalLM.
#include "dsocr_kernels.cuh"

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdio>
#include <vector>

namespace strata::dsocr::kernels {

namespace {

__device__ __forceinline__ float bf2f(__nv_bfloat16 x) { return __bfloat162float(x); }
__device__ __forceinline__ __nv_bfloat16 f2bf(float x) { return __float2bfloat16(x); }

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}

// Fast 8x BF16 dot product from two uint4 loads (128-bit coalesced)
__device__ __forceinline__ float dot8_bf16(uint4 a, uint4 b) {
    const __nv_bfloat162* pa = reinterpret_cast<const __nv_bfloat162*>(&a);
    const __nv_bfloat162* pb = reinterpret_cast<const __nv_bfloat162*>(&b);
    float s = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 fa = __bfloat1622float2(pa[i]);
        float2 fb = __bfloat1622float2(pb[i]);
        s = fmaf(fa.x, fb.x, s);
        s = fmaf(fa.y, fb.y, s);
    }
    return s;
}

// ------------------------------------------------------------------------------------------------
// Fast multi-row BF16 GEMV (M = 1..8): reads W[n, :] ONCE for all M input rows!
// 1 warp (32 threads) per output row n; 8 warps (256 threads) per CTA.
// ------------------------------------------------------------------------------------------------
template <int MAX_M, bool OUT_F32>
__global__ void __launch_bounds__(256)
bf16_gemv_kernel(const __nv_bfloat16* __restrict__ X,
                 const __nv_bfloat16* __restrict__ W,
                 const __nv_bfloat16* __restrict__ bias,
                 void* __restrict__ Y_void,
                 int M, int N, int K, int add_residual) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int n = blockIdx.x * 8 + warp;
    if (n >= N) return;

    const int K8 = K >> 3;
    const uint4* wrow = reinterpret_cast<const uint4*>(W + (size_t)n * K);
    float acc[MAX_M];
#pragma unroll
    for (int m = 0; m < MAX_M; ++m) acc[m] = 0.0f;

    for (int k = lane; k < K8; k += 32) {
        const uint4 wv = wrow[k];
#pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if (m < M) {
                const uint4 xv = reinterpret_cast<const uint4*>(X + (size_t)m * K)[k];
                acc[m] += dot8_bf16(xv, wv);
            }
        }
    }

    const float bv = bias ? bf2f(bias[n]) : 0.0f;
#pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
        if (m < M) {
            float s = warp_sum(acc[m]);
            if (lane == 0) {
                s += bv;
                if constexpr (OUT_F32) {
                    static_cast<float*>(Y_void)[(size_t)m * N + n] = s;
                } else {
                    __nv_bfloat16* Y = static_cast<__nv_bfloat16*>(Y_void);
                    size_t idx = (size_t)m * N + n;
                    Y[idx] = add_residual ? f2bf(bf2f(Y[idx]) + s) : f2bf(s);
                }
            }
        }
    }
}

__global__ void add_bias_bf16_kernel(__nv_bfloat16* __restrict__ Y,
                                     const __nv_bfloat16* __restrict__ bias,
                                     int M, int N) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)M * N;
    if (idx < total) {
        int col = (int)(idx % (size_t)N);
        Y[idx] = f2bf(bf2f(Y[idx]) + bf2f(bias[col]));
    }
}

__global__ void add_residual_bf16_kernel(__nv_bfloat16* __restrict__ dst,
                                         const __nv_bfloat16* __restrict__ src,
                                         size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = f2bf(bf2f(dst[i]) + bf2f(src[i]));
}

__global__ void f32_to_bf16_kernel(const float* __restrict__ src,
                                   __nv_bfloat16* __restrict__ dst,
                                   size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = f2bf(src[i]);
}

// ------------------------------------------------------------------------------------------------
// Decoder: Embeddings, RMSNorm, RoPE + Paged KV Write
// ------------------------------------------------------------------------------------------------
__global__ void embed_lookup_kernel(const int32_t* __restrict__ ids,
                                    const __nv_bfloat16* __restrict__ table,
                                    __nv_bfloat16* __restrict__ out,
                                    int M, int H) {
    int m = blockIdx.x;
    if (m >= M) return;
    int32_t tid = ids[m];
    const __nv_bfloat16* src = table + (size_t)tid * H;
    __nv_bfloat16* dst = out + (size_t)m * H;
    for (int i = threadIdx.x; i < H; i += blockDim.x) dst[i] = src[i];
}

__global__ void scatter_vision_kernel(const __nv_bfloat16* __restrict__ vis,
                                      const uint8_t* __restrict__ mask,
                                      __nv_bfloat16* __restrict__ hidden,
                                      int M, int H) {
    // Prefix count of mask[0..m-1] is tiny (M <= 2048); find vision index for this m
    int m = blockIdx.x;
    if (m >= M || mask[m] == 0) return;
    int vidx = 0;
    for (int i = 0; i < m; ++i) vidx += (mask[i] != 0);
    const __nv_bfloat16* src = vis + (size_t)vidx * H;
    __nv_bfloat16* dst = hidden + (size_t)m * H;
    for (int i = threadIdx.x; i < H; i += blockDim.x) dst[i] = src[i];
}

__global__ void __launch_bounds__(256)
rmsnorm_bf16_kernel(const __nv_bfloat16* __restrict__ x,
                    const __nv_bfloat16* __restrict__ w,
                    __nv_bfloat16* __restrict__ y,
                    int M, int H, float eps) {
    int m = blockIdx.x;
    if (m >= M) return;
    const __nv_bfloat16* xr = x + (size_t)m * H;
    __nv_bfloat16* yr = y + (size_t)m * H;

    float ss = 0.0f;
    for (int i = threadIdx.x; i < H; i += blockDim.x) {
        float v = bf2f(xr[i]);
        ss = fmaf(v, v, ss);
    }
    __shared__ float sm[8];
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    ss = warp_sum(ss);
    if (lane == 0) sm[warp] = ss;
    __syncthreads();
    float tot = 0.0f;
    if (warp == 0) {
        tot = (lane < 8) ? sm[lane] : 0.0f;
        tot = warp_sum(tot);
        if (lane == 0) sm[0] = rsqrtf(tot / (float)H + eps);
    }
    __syncthreads();
    float inv = sm[0];
    for (int i = threadIdx.x; i < H; i += blockDim.x) {
        // Match PyTorch DeepseekV2RMSNorm: weight * (x * inv).to(bf16)
        __nv_bfloat16 xn = f2bf(bf2f(xr[i]) * inv);
        yr[i] = __hmul(w[i], xn);
    }
}

__global__ void init_rope_kernel(float* __restrict__ cos_tab,
                                 float* __restrict__ sin_tab,
                                 int max_seq, int half_d, float theta) {
    int pos = blockIdx.x;
    int j = threadIdx.x;
    if (pos >= max_seq || j >= half_d) return;
    float inv_freq = 1.0f / powf(theta, (float)(2 * j) / (float)(2 * half_d));
    float ang = (float)pos * inv_freq;
    float s, c;
    sincosf(ang, &s, &c);
    cos_tab[(size_t)pos * half_d + j] = c;
    sin_tab[(size_t)pos * half_d + j] = s;
}

__global__ void rope_and_write_kv_kernel(__nv_bfloat16* __restrict__ qkv,
                                         __nv_bfloat16* __restrict__ kv_cache,
                                         const int32_t* __restrict__ block_tables,
                                         const int32_t* __restrict__ slot_ids,
                                         const int32_t* __restrict__ pos_ids,
                                         const float* __restrict__ cos_tab,
                                         const float* __restrict__ sin_tab,
                                         int M, int layer_idx, int num_layers,
                                         int num_heads, int head_dim,
                                         int block_size, int max_blocks_per_slot) {
    int m = blockIdx.x;
    int h = blockIdx.y;
    int j = threadIdx.x;  // 0 .. head_dim/2 - 1
    int half = head_dim >> 1;
    if (m >= M || h >= num_heads || j >= half) return;

    int H = num_heads * head_dim;
    int pos = pos_ids[m];
    int slot = slot_ids[m];
    float c = cos_tab[(size_t)pos * half + j];
    float s = sin_tab[(size_t)pos * half + j];

    __nv_bfloat16* q_ptr = qkv + (size_t)m * (3 * H) + 0 * H + h * head_dim;
    __nv_bfloat16* k_ptr = qkv + (size_t)m * (3 * H) + 1 * H + h * head_dim;
    __nv_bfloat16* v_ptr = qkv + (size_t)m * (3 * H) + 2 * H + h * head_dim;

    float q0 = bf2f(q_ptr[j]), q1 = bf2f(q_ptr[j + half]);
    q_ptr[j]        = f2bf(q0 * c - q1 * s);
    q_ptr[j + half] = f2bf(q1 * c + q0 * s);

    float k0 = bf2f(k_ptr[j]), k1 = bf2f(k_ptr[j + half]);
    __nv_bfloat16 rk0 = f2bf(k0 * c - k1 * s);
    __nv_bfloat16 rk1 = f2bf(k1 * c + k0 * s);
    k_ptr[j]        = rk0;
    k_ptr[j + half] = rk1;

    // Write K and V into paged KV cache: [phys_blk, layer, 2, block_size, num_heads, head_dim]
    int blk_idx = pos / block_size;
    int blk_off = pos % block_size;
    int phys_blk = block_tables[(size_t)slot * max_blocks_per_slot + blk_idx];
    size_t kv_stride = (size_t)block_size * num_heads * head_dim;
    size_t base_k = (((size_t)phys_blk * num_layers + layer_idx) * 2 + 0) * kv_stride +
                    ((size_t)blk_off * num_heads + h) * head_dim;
    size_t base_v = base_k + kv_stride;

    kv_cache[base_k + j]        = rk0;
    kv_cache[base_k + j + half] = rk1;
    kv_cache[base_v + j]        = v_ptr[j];
    kv_cache[base_v + j + half] = v_ptr[j + half];
}

// ------------------------------------------------------------------------------------------------
// Causal MHA Prefill FlashAttention (head_dim = 128, 1 warp per query, 8 warps per CTA, Bc = 32)
// ------------------------------------------------------------------------------------------------
constexpr int kPreQ = 8;
constexpr int kPreK = 32;
constexpr int kHeadD = 128;

__global__ void __launch_bounds__(256)
mha_prefill_flash_kernel(const __nv_bfloat16* __restrict__ qkv,
                         __nv_bfloat16* __restrict__ out,
                         int M, int num_heads, float scale) {
    __shared__ __nv_bfloat16 Ks[kPreK][kHeadD];
    __shared__ __nv_bfloat16 Vs[kPreK][kHeadD];

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int h = blockIdx.y;
    const int q_idx = blockIdx.x * kPreQ + warp;
    const int H = num_heads * kHeadD;

    float qv[4] = {0.f, 0.f, 0.f, 0.f};
    if (q_idx < M) {
        const __nv_bfloat16* qp = qkv + (size_t)q_idx * (3 * H) + h * kHeadD;
#pragma unroll
        for (int i = 0; i < 4; ++i) qv[i] = bf2f(qp[lane + i * 32]) * scale;
    }

    float m_i = -FLT_MAX;
    float l_i = 0.0f;
    float o_i[4] = {0.f, 0.f, 0.f, 0.f};

    const int max_k_blk = min(M, (blockIdx.x + 1) * kPreQ);
    for (int k0 = 0; k0 < max_k_blk; k0 += kPreK) {
        // Cooperatively load kPreK rows of K and V (32 * 128 = 4096 bf16 = 16 elements per thread)
        for (int idx = threadIdx.x; idx < kPreK * kHeadD; idx += 256) {
            int kr = idx / kHeadD;
            int kd = idx % kHeadD;
            int g_k = k0 + kr;
            if (g_k < M) {
                const __nv_bfloat16* base = qkv + (size_t)g_k * (3 * H) + h * kHeadD;
                Ks[kr][kd] = base[1 * H + kd];
                Vs[kr][kd] = base[2 * H + kd];
            }
        }
        __syncthreads();

        if (q_idx < M) {
            int kend = min(kPreK, min(M, q_idx + 1) - k0);
            for (int kr = 0; kr < kend; ++kr) {
                float dot = 0.0f;
#pragma unroll
                for (int i = 0; i < 4; ++i) dot = fmaf(qv[i], bf2f(Ks[kr][lane + i * 32]), dot);
                dot = warp_sum(dot);

                float m_new = fmaxf(m_i, dot);
                float alpha = expf(m_i - m_new);
                float p = expf(dot - m_new);
                l_i = l_i * alpha + p;
#pragma unroll
                for (int i = 0; i < 4; ++i) o_i[i] = o_i[i] * alpha + p * bf2f(Vs[kr][lane + i * 32]);
                m_i = m_new;
            }
        }
        __syncthreads();
    }

    if (q_idx < M && l_i > 0.0f) {
        float inv = 1.0f / l_i;
        __nv_bfloat16* op = out + (size_t)q_idx * H + h * kHeadD;
#pragma unroll
        for (int i = 0; i < 4; ++i) op[lane + i * 32] = f2bf(o_i[i] * inv);
    }
}

// ------------------------------------------------------------------------------------------------
// Paged MHA Decode / Speculative-Verify Kernel (supports M=1..16 tokens, 1 CTA per (head, token))
// ------------------------------------------------------------------------------------------------
__global__ void __launch_bounds__(256)
mha_decode_paged_kernel(const __nv_bfloat16* __restrict__ qkv,
                        const __nv_bfloat16* __restrict__ kv_cache,
                        const int32_t* __restrict__ block_tables,
                        const int32_t* __restrict__ slot_ids,
                        const int32_t* __restrict__ pos_ids,
                        __nv_bfloat16* __restrict__ out,
                        int M, int layer_idx, int num_layers,
                        int num_heads, int block_size, int max_blocks_per_slot,
                        float scale) {
    const int h = blockIdx.x;
    const int m = blockIdx.y;
    if (h >= num_heads || m >= M) return;

    const int warp = threadIdx.x >> 5;  // 0..7
    const int lane = threadIdx.x & 31;
    const int H = num_heads * kHeadD;
    const int pos = pos_ids[m];
    const int slot = slot_ids[m];
    const int seq_len = pos + 1;

    const __nv_bfloat16* qp = qkv + (size_t)m * (3 * H) + h * kHeadD;
    float qv[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) qv[i] = bf2f(qp[lane + i * 32]) * scale;

    float m_w = -FLT_MAX;
    float l_w = 0.0f;
    float o_w[4] = {0.f, 0.f, 0.f, 0.f};

    const size_t kv_stride = (size_t)block_size * num_heads * kHeadD;
    const int32_t* btab = block_tables + (size_t)slot * max_blocks_per_slot;

    for (int t = warp; t < seq_len; t += 8) {
        int blk_idx = t / block_size;
        int blk_off = t % block_size;
        int phys_blk = btab[blk_idx];
        size_t base_k = (((size_t)phys_blk * num_layers + layer_idx) * 2 + 0) * kv_stride +
                        ((size_t)blk_off * num_heads + h) * kHeadD;
        size_t base_v = base_k + kv_stride;

        float dot = 0.0f;
#pragma unroll
        for (int i = 0; i < 4; ++i) dot = fmaf(qv[i], bf2f(kv_cache[base_k + lane + i * 32]), dot);
        dot = warp_sum(dot);

        float m_new = fmaxf(m_w, dot);
        float alpha = (m_w == -FLT_MAX) ? 0.0f : expf(m_w - m_new);
        float p = expf(dot - m_new);
        l_w = l_w * alpha + p;
#pragma unroll
        for (int i = 0; i < 4; ++i) o_w[i] = o_w[i] * alpha + p * bf2f(kv_cache[base_v + lane + i * 32]);
        m_w = m_new;
    }

    // Reduce 8 warps in shared memory
    __shared__ float sm_m[8];
    __shared__ float sm_l[8];
    __shared__ float sm_o[8][kHeadD];
    if (lane == 0) {
        sm_m[warp] = m_w;
        sm_l[warp] = l_w;
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) sm_o[warp][lane + i * 32] = o_w[i];
    __syncthreads();

    if (warp == 0) {
        float m_glob = -FLT_MAX;
        for (int w = 0; w < 8; ++w) m_glob = fmaxf(m_glob, sm_m[w]);
        float l_glob = 0.0f;
        float acc[4] = {0.f, 0.f, 0.f, 0.f};
        for (int w = 0; w < 8; ++w) {
            if (sm_l[w] > 0.0f) {
                float sc = expf(sm_m[w] - m_glob);
                l_glob += sm_l[w] * sc;
#pragma unroll
                for (int i = 0; i < 4; ++i) acc[i] += sm_o[w][lane + i * 32] * sc;
            }
        }
        float inv = (l_glob > 0.0f) ? (1.0f / l_glob) : 0.0f;
        __nv_bfloat16* op = out + (size_t)m * H + h * kHeadD;
#pragma unroll
        for (int i = 0; i < 4; ++i) op[lane + i * 32] = f2bf(acc[i] * inv);
    }
}

// ------------------------------------------------------------------------------------------------
// SwiGLU + MoE Router + Fused MoE Decode + Prefill Gather/Scatter
// ------------------------------------------------------------------------------------------------
__global__ void swiglu_packed_kernel(const __nv_bfloat16* __restrict__ gu,
                                     __nv_bfloat16* __restrict__ out,
                                     int M, int I) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)M * I;
    if (idx >= total) return;
    int m = (int)(idx / (size_t)I);
    int i = (int)(idx % (size_t)I);
    const __nv_bfloat16* row = gu + (size_t)m * (2 * I);
    float g = bf2f(row[i]);
    float u = bf2f(row[I + i]);
    float silu_g = g / (1.0f + expf(-g));
    out[idx] = f2bf(silu_g * u);
}

__global__ void moe_top6_softmax_kernel(const float* __restrict__ logits,
                                        int32_t* __restrict__ topk_idx,
                                        float* __restrict__ topk_wt,
                                        int M, int E, int K,
                                        int norm_topk, float scale) {
    int m = blockIdx.x;
    if (m >= M) return;
    const float* row = logits + (size_t)m * E;
    // E = 64: single-thread exact softmax + top-k selection (takes < 1 us on GPU)
    if (threadIdx.x != 0) return;
    float mx = -FLT_MAX;
    for (int e = 0; e < E; ++e) mx = fmaxf(mx, row[e]);
    float probs[128];
    float sum = 0.0f;
    for (int e = 0; e < E; ++e) {
        probs[e] = expf(row[e] - mx);
        sum += probs[e];
    }
    float inv = 1.0f / sum;
    for (int e = 0; e < E; ++e) probs[e] *= inv;

    int32_t sel_i[16];
    float sel_w[16];
    bool used[128] = {};
    float wsum = 0.0f;
    for (int k = 0; k < K; ++k) {
        int best = -1;
        float bv = -1.0f;
        for (int e = 0; e < E; ++e) {
            if (!used[e] && probs[e] > bv) {
                bv = probs[e];
                best = e;
            }
        }
        used[best] = true;
        sel_i[k] = best;
        sel_w[k] = bv;
        wsum += bv;
    }
    for (int k = 0; k < K; ++k) {
        topk_idx[(size_t)m * K + k] = sel_i[k];
        float w = norm_topk ? (sel_w[k] / (wsum + 1e-20f)) * scale : sel_w[k] * scale;
        topk_wt[(size_t)m * K + k] = w;
    }
}

// Kernel 1 of fused GPU MoE decode: gate+up+SwiGLU per (token m, slot k)
__global__ void __launch_bounds__(256)
moe_gu_swiglu_decode_kernel(const __nv_bfloat16* __restrict__ x,
                            const __nv_bfloat16* __restrict__ exp_gu_w,
                            const int32_t* __restrict__ topk_idx,
                            float* __restrict__ scratch_act,
                            int M, int H, int MI, int K) {
    const int mk = blockIdx.y;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int i = blockIdx.x * 8 + warp;
    if (mk >= M * K || i >= MI) return;

    const int m = mk / K;
    const int e = topk_idx[mk];
    const int H8 = H >> 3;

    const uint4* xv = reinterpret_cast<const uint4*>(x + (size_t)m * H);
    const __nv_bfloat16* wbase = exp_gu_w + (size_t)e * (2 * MI) * H;
    const uint4* wg = reinterpret_cast<const uint4*>(wbase + (size_t)i * H);
    const uint4* wu = reinterpret_cast<const uint4*>(wbase + (size_t)(MI + i) * H);

    float ag = 0.0f, au = 0.0f;
    for (int k = lane; k < H8; k += 32) {
        uint4 x8 = xv[k];
        ag += dot8_bf16(x8, wg[k]);
        au += dot8_bf16(x8, wu[k]);
    }
    ag = warp_sum(ag);
    au = warp_sum(au);
    if (lane == 0) {
        // Store BF16-rounded activation in float (matches PyTorch BF16 act before down_proj!)
        float silu_g = ag / (1.0f + expf(-ag));
        scratch_act[(size_t)mk * MI + i] = bf2f(f2bf(silu_g * au));
    }
}

// Kernel 2 of fused GPU MoE decode: down_proj + weighted sum over k=0..K-1 -> add to residual
__global__ void __launch_bounds__(256)
moe_down_reduce_decode_kernel(const float* __restrict__ scratch_act,
                              const __nv_bfloat16* __restrict__ exp_down_w,
                              const int32_t* __restrict__ topk_idx,
                              const float* __restrict__ topk_wt,
                              __nv_bfloat16* __restrict__ residual,
                              int M, int H, int MI, int K) {
    const int m = blockIdx.y;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int h = blockIdx.x * 8 + warp;
    if (m >= M || h >= H) return;

    const int MI8 = MI >> 3;
    float total = 0.0f;
    for (int slot = 0; slot < K; ++slot) {
        const int mk = m * K + slot;
        const int e = topk_idx[mk];
        const float wt = topk_wt[mk];
        const float* ap = scratch_act + (size_t)mk * MI;
        const uint4* wd = reinterpret_cast<const uint4*>(exp_down_w + ((size_t)e * H + h) * MI);
        float acc = 0.0f;
        for (int k = lane; k < MI8; k += 32) {
            uint4 wv = wd[k];
            const __nv_bfloat162* pw = reinterpret_cast<const __nv_bfloat162*>(&wv);
            const float* a8 = ap + k * 8;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 fw = __bfloat1622float2(pw[j]);
                acc = fmaf(a8[2 * j + 0], fw.x, acc);
                acc = fmaf(a8[2 * j + 1], fw.y, acc);
            }
        }
        acc = warp_sum(acc);
        if (lane == 0) total += wt * acc;
    }
    if (lane == 0) {
        size_t idx = (size_t)m * H + h;
        residual[idx] = f2bf(bf2f(residual[idx]) + total);
    }
}

__global__ void moe_gather_rows_kernel(const __nv_bfloat16* __restrict__ x,
                                       const int32_t* __restrict__ perm_tok,
                                       __nv_bfloat16* __restrict__ out,
                                       int total_rows, int H) {
    int r = blockIdx.x;
    if (r >= total_rows) return;
    int m = perm_tok[r];
    const __nv_bfloat16* src = x + (size_t)m * H;
    __nv_bfloat16* dst = out + (size_t)r * H;
    for (int i = threadIdx.x; i < H; i += blockDim.x) dst[i] = src[i];
}

__global__ void moe_scatter_add_kernel(const __nv_bfloat16* __restrict__ exp_out,
                                       const int32_t* __restrict__ perm_tok,
                                       const float* __restrict__ perm_wt,
                                       float* __restrict__ acc_f32,
                                       int total_rows, int H) {
    int r = blockIdx.x;
    if (r >= total_rows) return;
    int m = perm_tok[r];
    float wt = perm_wt[r];
    const __nv_bfloat16* src = exp_out + (size_t)r * H;
    float* dst = acc_f32 + (size_t)m * H;
    for (int i = threadIdx.x; i < H; i += blockDim.x) {
        atomicAdd(&dst[i], wt * bf2f(src[i]));
    }
}

__global__ void add_f32_to_bf16_kernel(__nv_bfloat16* __restrict__ dst,
                                       const float* __restrict__ src,
                                       size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = f2bf(bf2f(dst[i]) + src[i]);
}

// Argmax over vocab [M, V] (1 CTA of 256 threads per row m)
__global__ void __launch_bounds__(256)
argmax_f32_kernel(const float* __restrict__ logits, int32_t* __restrict__ out_ids, int M, int V) {
    int m = blockIdx.x;
    if (m >= M) return;
    const float* row = logits + (size_t)m * V;
    float bv = -FLT_MAX;
    int bi = 0;
    for (int i = threadIdx.x; i < V; i += blockDim.x) {
        float v = row[i];
        if (v > bv) { bv = v; bi = i; }
    }
    __shared__ float sv[256];
    __shared__ int si[256];
    sv[threadIdx.x] = bv;
    si[threadIdx.x] = bi;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            if (sv[threadIdx.x + s] > sv[threadIdx.x] ||
                (sv[threadIdx.x + s] == sv[threadIdx.x] && si[threadIdx.x + s] < si[threadIdx.x])) {
                sv[threadIdx.x] = sv[threadIdx.x + s];
                si[threadIdx.x] = si[threadIdx.x + s];
            }
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) out_ids[m] = si[0];
}

// ------------------------------------------------------------------------------------------------
// Vision (DeepEncoder) kernels: LayerNorm, LayerNorm2d, GELU, QuickGELU, im2col, Window, SAM & CLIP Attn
// ------------------------------------------------------------------------------------------------
__global__ void __launch_bounds__(256)
layernorm_bf16_kernel(const __nv_bfloat16* __restrict__ x,
                      const __nv_bfloat16* __restrict__ w,
                      const __nv_bfloat16* __restrict__ b,
                      __nv_bfloat16* __restrict__ y,
                      int rows, int D, float eps) {
    int r = blockIdx.x;
    if (r >= rows) return;
    const __nv_bfloat16* xr = x + (size_t)r * D;
    __nv_bfloat16* yr = y + (size_t)r * D;

    float sum = 0.0f;
    for (int i = threadIdx.x; i < D; i += blockDim.x) sum += bf2f(xr[i]);
    __shared__ float sm[8];
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    sum = warp_sum(sum);
    if (lane == 0) sm[warp] = sum;
    __syncthreads();
    if (warp == 0) {
        float t = (lane < 8) ? sm[lane] : 0.0f;
        t = warp_sum(t);
        if (lane == 0) sm[0] = t / (float)D;
    }
    __syncthreads();
    float mu = sm[0];

    float var = 0.0f;
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        float d = bf2f(xr[i]) - mu;
        var = fmaf(d, d, var);
    }
    var = warp_sum(var);
    if (lane == 0) sm[warp] = var;
    __syncthreads();
    if (warp == 0) {
        float t = (lane < 8) ? sm[lane] : 0.0f;
        t = warp_sum(t);
        if (lane == 0) sm[0] = rsqrtf(t / (float)D + eps);
    }
    __syncthreads();
    float inv = sm[0];
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        float v = (bf2f(xr[i]) - mu) * inv * bf2f(w[i]) + bf2f(b[i]);
        yr[i] = f2bf(v);
    }
}

__global__ void layernorm2d_bf16_kernel(const __nv_bfloat16* __restrict__ x,
                                        const __nv_bfloat16* __restrict__ w,
                                        const __nv_bfloat16* __restrict__ b,
                                        __nv_bfloat16* __restrict__ y,
                                        int C, int HW, float eps) {
    int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= HW) return;
    float sum = 0.0f;
    for (int c = 0; c < C; ++c) sum += bf2f(x[(size_t)c * HW + p]);
    float mu = sum / (float)C;
    float var = 0.0f;
    for (int c = 0; c < C; ++c) {
        float d = bf2f(x[(size_t)c * HW + p]) - mu;
        var = fmaf(d, d, var);
    }
    float inv = rsqrtf(var / (float)C + eps);
    for (int c = 0; c < C; ++c) {
        float v = (bf2f(x[(size_t)c * HW + p]) - mu) * inv * bf2f(w[c]) + bf2f(b[c]);
        y[(size_t)c * HW + p] = f2bf(v);
    }
}

__global__ void gelu_erf_kernel(__nv_bfloat16* __restrict__ x, size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float v = bf2f(x[i]);
        x[i] = f2bf(0.5f * v * (1.0f + erff(v * 0.7071067811865476f)));
    }
}

__global__ void quick_gelu_kernel(__nv_bfloat16* __restrict__ x, size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float v = bf2f(x[i]);
        x[i] = f2bf(v / (1.0f + expf(-1.702f * v)));
    }
}

// im2col: [Cin, Hin, Win] -> [Hout*Wout, Cin*kh*kw] (row-major!)
__global__ void im2col_bf16_kernel(const __nv_bfloat16* __restrict__ in_chw,
                                   __nv_bfloat16* __restrict__ col,
                                   int Cin, int Hin, int Win,
                                   int Hout, int Wout,
                                   int kh, int kw, int stride, int pad) {
    int Kdim = Cin * kh * kw;
    size_t total = (size_t)Hout * Wout * Kdim;
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    int k = (int)(idx % (size_t)Kdim);
    int pos = (int)(idx / (size_t)Kdim);
    int oh = pos / Wout;
    int ow = pos % Wout;

    int kw_i = k % kw;
    int tmp = k / kw;
    int kh_i = tmp % kh;
    int c = tmp / kh;

    int ih = oh * stride - pad + kh_i;
    int iw = ow * stride - pad + kw_i;
    if (ih >= 0 && ih < Hin && iw >= 0 && iw < Win) {
        col[idx] = in_chw[((size_t)c * Hin + ih) * Win + iw];
    } else {
        col[idx] = f2bf(0.0f);
    }
}

__global__ void transpose_2d_bf16_kernel(const __nv_bfloat16* __restrict__ in,
                                         __nv_bfloat16* __restrict__ out,
                                         int R, int C) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t tot = (size_t)R * C;
    if (idx >= tot) return;
    int r = (int)(idx / (size_t)C);
    int c = (int)(idx % (size_t)C);
    out[(size_t)c * R + r] = in[idx];
}

__global__ void sam_window_part_kernel(const __nv_bfloat16* __restrict__ in_hwc,
                                       __nv_bfloat16* __restrict__ out_win,
                                       int H, int W, int Hp, int Wp, int C, int ws) {
    int nWh = Hp / ws, nWw = Wp / ws;
    size_t total = (size_t)nWh * nWw * ws * ws * C;
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    int c = (int)(idx % (size_t)C);
    size_t t = idx / (size_t)C;
    int ww = (int)(t % (size_t)ws); t /= ws;
    int wh = (int)(t % (size_t)ws); t /= ws;
    int bx = (int)(t % (size_t)nWw); t /= nWw;
    int by = (int)t;

    int y = by * ws + wh;
    int x = bx * ws + ww;
    if (y < H && x < W) {
        out_win[idx] = in_hwc[((size_t)y * W + x) * C + c];
    } else {
        out_win[idx] = f2bf(0.0f);
    }
}

__global__ void sam_window_unpart_kernel(const __nv_bfloat16* __restrict__ in_win,
                                         __nv_bfloat16* __restrict__ out_hwc,
                                         int H, int W, int Wp, int C, int ws) {
    int nWw = Wp / ws;
    size_t total = (size_t)H * W * C;
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    int c = (int)(idx % (size_t)C);
    size_t t = idx / (size_t)C;
    int x = (int)(t % (size_t)W);
    int y = (int)(t / (size_t)W);

    int by = y / ws, wh = y % ws;
    int bx = x / ws, ww = x % ws;
    size_t src = ((((size_t)by * nWw + bx) * ws + wh) * ws + ww) * C + c;
    out_hwc[idx] = in_win[src];
}

// Compute decomposed SAM relative position terms:
//   rel_h[bh, qh, qw, kh] = dot(Q[b, h, qh, qw], rel_pos_h[qh - kh + (H - 1)])
//   rel_w[bh, qh, qw, kw] = dot(Q[b, h, qh, qw], rel_pos_w[qw - kw + (W - 1)])
__global__ void sam_decomposed_rel_kernel(const __nv_bfloat16* __restrict__ qkv,
                                          const __nv_bfloat16* __restrict__ rel_pos_h,
                                          const __nv_bfloat16* __restrict__ rel_pos_w,
                                          float* __restrict__ rel_h,
                                          float* __restrict__ rel_w,
                                          int B, int H, int W, int num_heads, int head_dim) {
    // Grid: (H * W, B * num_heads), Block: 128 threads -> each thread computes subset of kh and kw
    int q_pos = blockIdx.x;
    int bh = blockIdx.y;
    int HW = H * W;
    if (q_pos >= HW || bh >= B * num_heads) return;

    int b = bh / num_heads;
    int head = bh % num_heads;
    int qh = q_pos / W;
    int qw = q_pos % W;
    int D_tot = num_heads * head_dim;

    // Load Q vector (head_dim = 64) into shared memory
    __shared__ float sq[64];
    const __nv_bfloat16* qp = qkv + ((size_t)b * HW + q_pos) * (3 * D_tot) + head * head_dim;
    if (threadIdx.x < head_dim) sq[threadIdx.x] = bf2f(qp[threadIdx.x]);
    __syncthreads();

    float* rh_out = rel_h + ((size_t)bh * HW + q_pos) * H;
    for (int kh = threadIdx.x; kh < H; kh += blockDim.x) {
        const __nv_bfloat16* rp = rel_pos_h + (size_t)(qh - kh + (H - 1)) * head_dim;
        float s = 0.0f;
#pragma unroll
        for (int d = 0; d < 64; ++d) s = fmaf(sq[d], bf2f(rp[d]), s);
        rh_out[kh] = s;
    }

    float* rw_out = rel_w + ((size_t)bh * HW + q_pos) * W;
    for (int kw = threadIdx.x; kw < W; kw += blockDim.x) {
        const __nv_bfloat16* rp = rel_pos_w + (size_t)(qw - kw + (W - 1)) * head_dim;
        float s = 0.0f;
#pragma unroll
        for (int d = 0; d < 64; ++d) s = fmaf(sq[d], bf2f(rp[d]), s);
        rw_out[kw] = s;
    }
}

// Tiled FlashAttention for SAM with ON-THE-FLY rel_h + rel_w bias (head_dim = 64, 1 warp per query, 8 warps/CTA, Bc = 32)
constexpr int kSamQ = 8;
constexpr int kSamK = 32;
constexpr int kSamD = 64;

__global__ void __launch_bounds__(256)
sam_rel_flash_attn_kernel(const __nv_bfloat16* __restrict__ qkv,
                          const float* __restrict__ rel_h,
                          const float* __restrict__ rel_w,
                          __nv_bfloat16* __restrict__ out,
                          int B, int H, int W, int num_heads, float scale) {
    __shared__ __nv_bfloat16 Ks[kSamK][kSamD];
    __shared__ __nv_bfloat16 Vs[kSamK][kSamD];

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int bh = blockIdx.y;
    const int HW = H * W;
    const int q_pos = blockIdx.x * kSamQ + warp;
    if (bh >= B * num_heads) return;

    const int b = bh / num_heads;
    const int head = bh % num_heads;
    const int D_tot = num_heads * kSamD;

    float q0 = 0.f, q1 = 0.f;
    const float* rh_row = nullptr;
    const float* rw_row = nullptr;
    if (q_pos < HW) {
        const __nv_bfloat16* qp = qkv + ((size_t)b * HW + q_pos) * (3 * D_tot) + head * kSamD;
        q0 = bf2f(qp[lane]) * scale;
        q1 = bf2f(qp[lane + 32]) * scale;
        rh_row = rel_h + ((size_t)bh * HW + q_pos) * H;
        rw_row = rel_w + ((size_t)bh * HW + q_pos) * W;
    }

    float m_i = -FLT_MAX;
    float l_i = 0.0f;
    float o0 = 0.f, o1 = 0.f;

    for (int k0 = 0; k0 < HW; k0 += kSamK) {
        for (int idx = threadIdx.x; idx < kSamK * kSamD; idx += 256) {
            int kr = idx / kSamD;
            int kd = idx % kSamD;
            int gk = k0 + kr;
            if (gk < HW) {
                const __nv_bfloat16* base = qkv + ((size_t)b * HW + gk) * (3 * D_tot) + head * kSamD;
                Ks[kr][kd] = base[1 * D_tot + kd];
                Vs[kr][kd] = base[2 * D_tot + kd];
            }
        }
        __syncthreads();

        if (q_pos < HW) {
            int kend = min(kSamK, HW - k0);
            for (int kr = 0; kr < kend; ++kr) {
                int gk = k0 + kr;
                int kh = gk / W;
                int kw = gk % W;
                float dot = fmaf(q0, bf2f(Ks[kr][lane]), q1 * bf2f(Ks[kr][lane + 32]));
                dot = warp_sum(dot) + rh_row[kh] + rw_row[kw];

                float m_new = fmaxf(m_i, dot);
                float alpha = expf(m_i - m_new);
                float p = expf(dot - m_new);
                l_i = l_i * alpha + p;
                o0 = o0 * alpha + p * bf2f(Vs[kr][lane]);
                o1 = o1 * alpha + p * bf2f(Vs[kr][lane + 32]);
                m_i = m_new;
            }
        }
        __syncthreads();
    }

    if (q_pos < HW && l_i > 0.0f) {
        float inv = 1.0f / l_i;
        __nv_bfloat16* op = out + ((size_t)b * HW + q_pos) * D_tot + head * kSamD;
        op[lane]      = f2bf(o0 * inv);
        op[lane + 32] = f2bf(o1 * inv);
    }
}

// CLIP bidirectional FlashAttention (head_dim = 64, S = 1025, 16 heads)
__global__ void __launch_bounds__(256)
clip_flash_attn_kernel(const __nv_bfloat16* __restrict__ qkv,
                       __nv_bfloat16* __restrict__ out,
                       int S, int num_heads, float scale) {
    __shared__ __nv_bfloat16 Ks[kSamK][kSamD];
    __shared__ __nv_bfloat16 Vs[kSamK][kSamD];

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int head = blockIdx.y;
    const int q_pos = blockIdx.x * kSamQ + warp;
    const int D_tot = num_heads * kSamD;

    float q0 = 0.f, q1 = 0.f;
    if (q_pos < S) {
        const __nv_bfloat16* qp = qkv + (size_t)q_pos * (3 * D_tot) + head * kSamD;
        q0 = bf2f(qp[lane]) * scale;
        q1 = bf2f(qp[lane + 32]) * scale;
    }

    float m_i = -FLT_MAX;
    float l_i = 0.0f;
    float o0 = 0.f, o1 = 0.f;

    for (int k0 = 0; k0 < S; k0 += kSamK) {
        for (int idx = threadIdx.x; idx < kSamK * kSamD; idx += 256) {
            int kr = idx / kSamD;
            int kd = idx % kSamD;
            int gk = k0 + kr;
            if (gk < S) {
                const __nv_bfloat16* base = qkv + (size_t)gk * (3 * D_tot) + head * kSamD;
                Ks[kr][kd] = base[1 * D_tot + kd];
                Vs[kr][kd] = base[2 * D_tot + kd];
            }
        }
        __syncthreads();

        if (q_pos < S) {
            int kend = min(kSamK, S - k0);
            for (int kr = 0; kr < kend; ++kr) {
                float dot = fmaf(q0, bf2f(Ks[kr][lane]), q1 * bf2f(Ks[kr][lane + 32]));
                dot = warp_sum(dot);

                float m_new = fmaxf(m_i, dot);
                float alpha = expf(m_i - m_new);
                float p = expf(dot - m_new);
                l_i = l_i * alpha + p;
                o0 = o0 * alpha + p * bf2f(Vs[kr][lane]);
                o1 = o1 * alpha + p * bf2f(Vs[kr][lane + 32]);
                m_i = m_new;
            }
        }
        __syncthreads();
    }

    if (q_pos < S && l_i > 0.0f) {
        float inv = 1.0f / l_i;
        __nv_bfloat16* op = out + (size_t)q_pos * D_tot + head * kSamD;
        op[lane]      = f2bf(o0 * inv);
        op[lane + 32] = f2bf(o1 * inv);
    }
}

__global__ void clip_build_embeds_kernel(const __nv_bfloat16* __restrict__ sam_chw,
                                         const __nv_bfloat16* __restrict__ cls_embed,
                                         const __nv_bfloat16* __restrict__ pos_embed,
                                         __nv_bfloat16* __restrict__ out,
                                         int num_patches, int D) {
    int row = blockIdx.x;  // 0 .. num_patches
    if (row > num_patches) return;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float base = (row == 0) ? bf2f(cls_embed[d]) : bf2f(sam_chw[(size_t)d * num_patches + (row - 1)]);
        float pe = bf2f(pos_embed[(size_t)row * D + d]);
        out[(size_t)row * D + d] = f2bf(base + pe);
    }
}

__global__ void concat_clip_sam_kernel(const __nv_bfloat16* __restrict__ clip_out,
                                       const __nv_bfloat16* __restrict__ sam_chw,
                                       __nv_bfloat16* __restrict__ out_2048,
                                       int num_patches) {
    int p = blockIdx.x;
    if (p >= num_patches) return;
    __nv_bfloat16* dst = out_2048 + (size_t)p * 2048;
    const __nv_bfloat16* cp = clip_out + (size_t)(p + 1) * 1024;  // skip CLS token
    for (int d = threadIdx.x; d < 1024; d += blockDim.x) {
        dst[d]        = cp[d];
        dst[1024 + d] = sam_chw[(size_t)d * num_patches + p];
    }
}

__global__ void format_vision_tokens_kernel(const __nv_bfloat16* __restrict__ proj_out,
                                            const __nv_bfloat16* __restrict__ image_newline,
                                            const __nv_bfloat16* __restrict__ view_seperator,
                                            __nv_bfloat16* __restrict__ final_out,
                                            int g, int H) {
    int total = g * (g + 1) + 1;
    int t = blockIdx.x;
    if (t >= total) return;
    __nv_bfloat16* dst = final_out + (size_t)t * H;
    const __nv_bfloat16* src = nullptr;
    if (t == total - 1) {
        src = view_seperator;
    } else {
        int r = t / (g + 1);
        int c = t % (g + 1);
        src = (c == g) ? image_newline : (proj_out + ((size_t)r * g + c) * H);
    }
    for (int i = threadIdx.x; i < H; i += blockDim.x) dst[i] = src[i];
}

}  // namespace

// ================================================================================================
// Public C++ Launch Wrappers
// ================================================================================================

void bf16_linear(cublasHandle_t cublas,
                 const __nv_bfloat16* X,
                 const __nv_bfloat16* W,
                 const __nv_bfloat16* bias,
                 __nv_bfloat16* Y,
                 int M, int N, int K,
                 bool add_residual,
                 cudaStream_t stream) {
    if (M <= 8 && (K & 7) == 0) {
        dim3 grid((N + 7) / 8);
        int add = add_residual ? 1 : 0;
        if (M == 1)      bf16_gemv_kernel<1, false><<<grid, 256, 0, stream>>>(X, W, bias, Y, M, N, K, add);
        else if (M <= 4) bf16_gemv_kernel<4, false><<<grid, 256, 0, stream>>>(X, W, bias, Y, M, N, K, add);
        else             bf16_gemv_kernel<8, false><<<grid, 256, 0, stream>>>(X, W, bias, Y, M, N, K, add);
        return;
    }
    cublasSetStream(cublas, stream);
    const float alpha = 1.0f;
    const float beta = add_residual ? 1.0f : 0.0f;
    cublasGemmEx(cublas,
                 CUBLAS_OP_T, CUBLAS_OP_N,
                 N, M, K,
                 &alpha,
                 W, CUDA_R_16BF, K,
                 X, CUDA_R_16BF, K,
                 &beta,
                 Y, CUDA_R_16BF, N,
                 CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    if (bias) {
        size_t tot = (size_t)M * N;
        add_bias_bf16_kernel<<<(unsigned)((tot + 255) / 256), 256, 0, stream>>>(Y, bias, M, N);
    }
}

void bf16_linear_f32out(cublasHandle_t cublas,
                        const __nv_bfloat16* X,
                        const __nv_bfloat16* W,
                        float* Y,
                        int M, int N, int K,
                        cudaStream_t stream) {
    if (M <= 8 && (K & 7) == 0) {
        dim3 grid((N + 7) / 8);
        if (M == 1)      bf16_gemv_kernel<1, true><<<grid, 256, 0, stream>>>(X, W, nullptr, Y, M, N, K, 0);
        else if (M <= 4) bf16_gemv_kernel<4, true><<<grid, 256, 0, stream>>>(X, W, nullptr, Y, M, N, K, 0);
        else             bf16_gemv_kernel<8, true><<<grid, 256, 0, stream>>>(X, W, nullptr, Y, M, N, K, 0);
        return;
    }
    cublasSetStream(cublas, stream);
    const float alpha = 1.0f, beta = 0.0f;
    cublasGemmEx(cublas,
                 CUBLAS_OP_T, CUBLAS_OP_N,
                 N, M, K,
                 &alpha,
                 W, CUDA_R_16BF, K,
                 X, CUDA_R_16BF, K,
                 &beta,
                 Y, CUDA_R_32F, N,
                 CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
}

void embed_lookup_bf16(const int32_t* token_ids, const __nv_bfloat16* embed_table,
                       __nv_bfloat16* out, int M, int H, cudaStream_t stream) {
    embed_lookup_kernel<<<M, 256, 0, stream>>>(token_ids, embed_table, out, M, H);
}

void scatter_vision_embeds_bf16(const __nv_bfloat16* vis_embeds, const uint8_t* image_mask,
                                __nv_bfloat16* hidden, int M, int H, cudaStream_t stream) {
    scatter_vision_kernel<<<M, 256, 0, stream>>>(vis_embeds, image_mask, hidden, M, H);
}

void rmsnorm_bf16(const __nv_bfloat16* x, const __nv_bfloat16* w, __nv_bfloat16* y,
                  int M, int H, float eps, cudaStream_t stream) {
    rmsnorm_bf16_kernel<<<M, 256, 0, stream>>>(x, w, y, M, H, eps);
}

void add_residual_bf16(__nv_bfloat16* dst, const __nv_bfloat16* src, size_t n, cudaStream_t stream) {
    add_residual_bf16_kernel<<<(unsigned)((n + 255) / 256), 256, 0, stream>>>(dst, src, n);
}

void init_rope_table(float* cos_tab, float* sin_tab, int max_seq, int head_dim, float theta, cudaStream_t stream) {
    init_rope_kernel<<<max_seq, head_dim / 2, 0, stream>>>(cos_tab, sin_tab, max_seq, head_dim / 2, theta);
}

void rope_and_write_kv_bf16(__nv_bfloat16* qkv, __nv_bfloat16* kv_cache,
                            const int32_t* block_tables, const int32_t* slot_ids, const int32_t* pos_ids,
                            const float* cos_tab, const float* sin_tab,
                            int M, int layer_idx, int num_layers, int num_heads, int head_dim,
                            int block_size, int max_blocks_per_slot, cudaStream_t stream) {
    dim3 grid(M, num_heads);
    rope_and_write_kv_kernel<<<grid, head_dim / 2, 0, stream>>>(
        qkv, kv_cache, block_tables, slot_ids, pos_ids, cos_tab, sin_tab,
        M, layer_idx, num_layers, num_heads, head_dim, block_size, max_blocks_per_slot);
}

void mha_prefill_flash_bf16(const __nv_bfloat16* qkv, __nv_bfloat16* out,
                            int M, int num_heads, int head_dim, cudaStream_t stream) {
    dim3 grid((M + kPreQ - 1) / kPreQ, num_heads);
    float scale = 1.0f / std::sqrt((float)head_dim);
    mha_prefill_flash_kernel<<<grid, 256, 0, stream>>>(qkv, out, M, num_heads, scale);
}

void mha_decode_paged_bf16(const __nv_bfloat16* qkv, const __nv_bfloat16* kv_cache,
                           const int32_t* block_tables, const int32_t* slot_ids, const int32_t* pos_ids,
                           __nv_bfloat16* out, int M, int layer_idx, int num_layers,
                           int num_heads, int head_dim, int block_size, int max_blocks_per_slot,
                           cudaStream_t stream) {
    dim3 grid(num_heads, M);
    float scale = 1.0f / std::sqrt((float)head_dim);
    mha_decode_paged_kernel<<<grid, 256, 0, stream>>>(
        qkv, kv_cache, block_tables, slot_ids, pos_ids, out,
        M, layer_idx, num_layers, num_heads, block_size, max_blocks_per_slot, scale);
}

void swiglu_packed_bf16(const __nv_bfloat16* gu, __nv_bfloat16* out, int M, int I, cudaStream_t stream) {
    size_t tot = (size_t)M * I;
    swiglu_packed_kernel<<<(unsigned)((tot + 255) / 256), 256, 0, stream>>>(gu, out, M, I);
}

void moe_top6_softmax(const float* logits, int32_t* topk_idx, float* topk_wt,
                      int M, int E, int K, bool norm_topk_prob, float routed_scaling_factor,
                      cudaStream_t stream) {
    moe_top6_softmax_kernel<<<M, 1, 0, stream>>>(
        logits, topk_idx, topk_wt, M, E, K, norm_topk_prob ? 1 : 0, routed_scaling_factor);
}

void moe_routed_decode_bf16(const __nv_bfloat16* x,
                            const __nv_bfloat16* exp_gu_w,
                            const __nv_bfloat16* exp_down_w,
                            const int32_t* topk_idx,
                            const float* topk_wt,
                            float* scratch_act,
                            __nv_bfloat16* residual,
                            int M, int H, int MI, int K,
                            cudaStream_t stream) {
    dim3 g1((MI + 7) / 8, M * K);
    moe_gu_swiglu_decode_kernel<<<g1, 256, 0, stream>>>(x, exp_gu_w, topk_idx, scratch_act, M, H, MI, K);
    dim3 g2((H + 7) / 8, M);
    moe_down_reduce_decode_kernel<<<g2, 256, 0, stream>>>(
        scratch_act, exp_down_w, topk_idx, topk_wt, residual, M, H, MI, K);
}

void moe_routed_prefill_bf16(cublasHandle_t cublas,
                             const __nv_bfloat16* x,
                             const __nv_bfloat16* exp_gu_w,
                             const __nv_bfloat16* exp_down_w,
                             const int32_t* h_topk_idx,
                             const float* h_topk_wt,
                             __nv_bfloat16* scratch_in,
                             __nv_bfloat16* scratch_gu,
                             __nv_bfloat16* scratch_act,
                             __nv_bfloat16* scratch_out,
                             int32_t* d_perm_tok,
                             float* d_perm_wt,
                             __nv_bfloat16* residual,
                             int M, int H, int MI, int E, int K,
                             cudaStream_t stream) {
    // Group (token, slot) pairs by expert id on host (fast: M*6 ~ 6,372 entries -> ~30 us)
    const int total = M * K;
    std::vector<int> counts((size_t)E, 0);
    for (int i = 0; i < total; ++i) counts[(size_t)h_topk_idx[i]]++;
    std::vector<int> offsets((size_t)E + 1, 0);
    for (int e = 0; e < E; ++e) offsets[(size_t)e + 1] = offsets[(size_t)e] + counts[(size_t)e];

    std::vector<int> cur = offsets;
    std::vector<int32_t> h_perm_tok((size_t)total);
    std::vector<float> h_perm_wt((size_t)total);
    for (int m = 0; m < M; ++m) {
        for (int k = 0; k < K; ++k) {
            int mk = m * K + k;
            int e = h_topk_idx[mk];
            int dst = cur[(size_t)e]++;
            h_perm_tok[(size_t)dst] = m;
            h_perm_wt[(size_t)dst] = h_topk_wt[mk];
        }
    }

    cudaMemcpyAsync(d_perm_tok, h_perm_tok.data(), (size_t)total * sizeof(int32_t), cudaMemcpyHostToDevice, stream);
    cudaMemcpyAsync(d_perm_wt, h_perm_wt.data(), (size_t)total * sizeof(float), cudaMemcpyHostToDevice, stream);

    // 1. Gather all inputs into expert-contiguous order
    moe_gather_rows_kernel<<<total, 256, 0, stream>>>(x, d_perm_tok, scratch_in, total, H);

    // 2. Run Tensor-Core GEMM per active expert: gate+up -> SwiGLU -> down
    cublasSetStream(cublas, stream);
    const float alpha = 1.0f, beta = 0.0f;
    for (int e = 0; e < E; ++e) {
        int cnt = counts[(size_t)e];
        if (cnt == 0) continue;
        int off = offsets[(size_t)e];
        const __nv_bfloat16* x_e = scratch_in + (size_t)off * H;
        __nv_bfloat16* gu_e = scratch_gu + (size_t)off * (2 * MI);
        __nv_bfloat16* act_e = scratch_act + (size_t)off * MI;
        __nv_bfloat16* out_e = scratch_out + (size_t)off * H;

        const __nv_bfloat16* w_gu = exp_gu_w + (size_t)e * (2 * MI) * H;
        const __nv_bfloat16* w_dn = exp_down_w + (size_t)e * H * MI;

        cublasGemmEx(cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                     2 * MI, cnt, H, &alpha,
                     w_gu, CUDA_R_16BF, H,
                     x_e, CUDA_R_16BF, H, &beta,
                     gu_e, CUDA_R_16BF, 2 * MI,
                     CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);

        swiglu_packed_bf16(gu_e, act_e, cnt, MI, stream);

        cublasGemmEx(cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                     H, cnt, MI, &alpha,
                     w_dn, CUDA_R_16BF, MI,
                     act_e, CUDA_R_16BF, MI, &beta,
                     out_e, CUDA_R_16BF, H,
                     CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    }

    // 3. Weighted FP32 scatter-add into residual (reusing scratch_gu as FP32 accumulator since [M,H] << [M*K, 2*MI])
    float* acc_f32 = reinterpret_cast<float*>(scratch_gu);
    cudaMemsetAsync(acc_f32, 0, (size_t)M * H * sizeof(float), stream);
    moe_scatter_add_kernel<<<total, 256, 0, stream>>>(scratch_out, d_perm_tok, d_perm_wt, acc_f32, total, H);
    size_t nh = (size_t)M * H;
    add_f32_to_bf16_kernel<<<(unsigned)((nh + 255) / 256), 256, 0, stream>>>(residual, acc_f32, nh);
}

void argmax_f32(const float* logits, int32_t* out_ids, int M, int V, cudaStream_t stream) {
    argmax_f32_kernel<<<M, 256, 0, stream>>>(logits, out_ids, M, V);
}

// ---- Vision wrappers ----
void layernorm_bf16(const __nv_bfloat16* x, const __nv_bfloat16* w, const __nv_bfloat16* b,
                    __nv_bfloat16* y, int rows, int D, float eps, cudaStream_t stream) {
    layernorm_bf16_kernel<<<rows, 256, 0, stream>>>(x, w, b, y, rows, D, eps);
}

void layernorm2d_bf16(const __nv_bfloat16* x, const __nv_bfloat16* w, const __nv_bfloat16* b,
                      __nv_bfloat16* y, int C, int H, int W, float eps, cudaStream_t stream) {
    int HW = H * W;
    layernorm2d_bf16_kernel<<<(HW + 255) / 256, 256, 0, stream>>>(x, w, b, y, C, HW, eps);
}

void gelu_erf_bf16(__nv_bfloat16* x, size_t n, cudaStream_t stream) {
    gelu_erf_kernel<<<(unsigned)((n + 255) / 256), 256, 0, stream>>>(x, n);
}

void quick_gelu_bf16(__nv_bfloat16* x, size_t n, cudaStream_t stream) {
    quick_gelu_kernel<<<(unsigned)((n + 255) / 256), 256, 0, stream>>>(x, n);
}

void conv2d_bf16(cublasHandle_t cublas,
                 const __nv_bfloat16* in_chw,
                 const __nv_bfloat16* weight,
                 const __nv_bfloat16* bias,
                 __nv_bfloat16* im2col_buf,
                 __nv_bfloat16* out,
                 int Cin, int Hin, int Win,
                 int Cout, int kh, int kw, int stride, int pad,
                 bool out_nhwc,
                 cudaStream_t stream) {
    int Hout = (Hin + 2 * pad - kh) / stride + 1;
    int Wout = (Win + 2 * pad - kw) / stride + 1;
    int M = Hout * Wout;
    int K = Cin * kh * kw;

    size_t col_elems = (size_t)M * K;
    im2col_bf16_kernel<<<(unsigned)((col_elems + 255) / 256), 256, 0, stream>>>(
        in_chw, im2col_buf, Cin, Hin, Win, Hout, Wout, kh, kw, stride, pad);

    cublasSetStream(cublas, stream);
    const float alpha = 1.0f, beta = 0.0f;
    if (out_nhwc) {
        // out[M, Cout] = im2col[M, K] @ weight[Cout, K]^T
        cublasGemmEx(cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                     Cout, M, K, &alpha,
                     weight, CUDA_R_16BF, K,
                     im2col_buf, CUDA_R_16BF, K, &beta,
                     out, CUDA_R_16BF, Cout,
                     CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
        if (bias) {
            size_t tot = (size_t)M * Cout;
            add_bias_bf16_kernel<<<(unsigned)((tot + 255) / 256), 256, 0, stream>>>(out, bias, M, Cout);
        }
    } else {
        // out_chw[Cout, M] = weight[Cout, K] @ im2col[M, K]^T
        // Col-major: out^T[M, Cout] = im2col^T[K, M]^T @ weight^T[K, Cout]
        cublasGemmEx(cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                     M, Cout, K, &alpha,
                     im2col_buf, CUDA_R_16BF, K,
                     weight, CUDA_R_16BF, K, &beta,
                     out, CUDA_R_16BF, M,
                     CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
        if (bias) {
            // Note: all CHW convs in SAM (neck0, neck2, net_2, net_3) have bias=nullptr!
            // Handle bias just in case via simple loop over channels if ever needed.
            for (int c = 0; c < Cout; ++c) {
                add_bias_bf16_kernel<<<(unsigned)((M + 255) / 256), 256, 0, stream>>>(
                    out + (size_t)c * M, bias + c, M, 1);
            }
        }
    }
}

void sam_window_partition_bf16(const __nv_bfloat16* in_hwc, __nv_bfloat16* out_win,
                               int H, int W, int C, int ws, cudaStream_t stream) {
    int Hp = ((H + ws - 1) / ws) * ws;
    int Wp = ((W + ws - 1) / ws) * ws;
    size_t tot = (size_t)Hp * Wp * C;
    sam_window_part_kernel<<<(unsigned)((tot + 255) / 256), 256, 0, stream>>>(in_hwc, out_win, H, W, Hp, Wp, C, ws);
}

void sam_window_unpartition_bf16(const __nv_bfloat16* in_win, __nv_bfloat16* out_hwc,
                                 int H, int W, int C, int ws, cudaStream_t stream) {
    int Wp = ((W + ws - 1) / ws) * ws;
    size_t tot = (size_t)H * W * C;
    sam_window_unpart_kernel<<<(unsigned)((tot + 255) / 256), 256, 0, stream>>>(in_win, out_hwc, H, W, Wp, C, ws);
}

void sam_rel_flash_attn_bf16(const __nv_bfloat16* qkv,
                             const __nv_bfloat16* rel_pos_h,
                             const __nv_bfloat16* rel_pos_w,
                             float* rel_h_buf,
                             float* rel_w_buf,
                             __nv_bfloat16* out,
                             int B, int H, int W,
                             int num_heads, int head_dim,
                             cudaStream_t stream) {
    int HW = H * W;
    dim3 g_rel(HW, B * num_heads);
    sam_decomposed_rel_kernel<<<g_rel, 128, 0, stream>>>(
        qkv, rel_pos_h, rel_pos_w, rel_h_buf, rel_w_buf, B, H, W, num_heads, head_dim);

    dim3 g_attn((HW + kSamQ - 1) / kSamQ, B * num_heads);
    float scale = 1.0f / std::sqrt((float)head_dim);
    sam_rel_flash_attn_kernel<<<g_attn, 256, 0, stream>>>(
        qkv, rel_h_buf, rel_w_buf, out, B, H, W, num_heads, scale);
}

void clip_flash_attn_bf16(const __nv_bfloat16* qkv, __nv_bfloat16* out,
                          int S, int num_heads, int head_dim, cudaStream_t stream) {
    dim3 grid((S + kSamQ - 1) / kSamQ, num_heads);
    float scale = 1.0f / std::sqrt((float)head_dim);
    clip_flash_attn_kernel<<<grid, 256, 0, stream>>>(qkv, out, S, num_heads, scale);
}

void hwc_to_chw_bf16(const __nv_bfloat16* in, __nv_bfloat16* out, int H, int W, int C, cudaStream_t stream) {
    size_t tot = (size_t)H * W * C;
    transpose_2d_bf16_kernel<<<(unsigned)((tot + 255) / 256), 256, 0, stream>>>(in, out, H * W, C);
}

void chw_to_hwc_bf16(const __nv_bfloat16* in, __nv_bfloat16* out, int C, int H, int W, cudaStream_t stream) {
    size_t tot = (size_t)C * H * W;
    transpose_2d_bf16_kernel<<<(unsigned)((tot + 255) / 256), 256, 0, stream>>>(in, out, C, H * W);
}

void clip_build_embeddings_bf16(const __nv_bfloat16* sam_chw, const __nv_bfloat16* cls_embed,
                                const __nv_bfloat16* pos_embed, __nv_bfloat16* out,
                                int num_patches, int D, cudaStream_t stream) {
    clip_build_embeds_kernel<<<num_patches + 1, 256, 0, stream>>>(sam_chw, cls_embed, pos_embed, out, num_patches, D);
}

void concat_clip_sam_bf16(const __nv_bfloat16* clip_out, const __nv_bfloat16* sam_chw,
                          __nv_bfloat16* out_2048, int num_patches, cudaStream_t stream) {
    concat_clip_sam_kernel<<<num_patches, 256, 0, stream>>>(clip_out, sam_chw, out_2048, num_patches);
}

void format_vision_tokens_bf16(const __nv_bfloat16* proj_out, const __nv_bfloat16* image_newline,
                               const __nv_bfloat16* view_seperator, __nv_bfloat16* final_out,
                               int g, int H, cudaStream_t stream) {
    int total = g * (g + 1) + 1;
    format_vision_tokens_kernel<<<total, 256, 0, stream>>>(proj_out, image_newline, view_seperator, final_out, g, H);
}

void f32_to_bf16(const float* src, __nv_bfloat16* dst, size_t n, cudaStream_t stream) {
    f32_to_bf16_kernel<<<(unsigned)((n + 255) / 256), 256, 0, stream>>>(src, dst, n);
}

}  // namespace strata::dsocr::kernels
