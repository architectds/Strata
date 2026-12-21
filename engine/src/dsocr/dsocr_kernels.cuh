// engine/src/dsocr/dsocr_kernels.cuh - CUDA kernel declarations for DeepseekOCRForCausalLM (Decoder + DeepEncoder).
#pragma once

#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace strata::dsocr::kernels {

// Fast BF16 linear: Y[M, N] = X[M, K] @ W[N, K]^T (+ bias[N]) (+ Y if add_residual)
// Uses custom warp-vectorized uint4 GEMV for M <= 8 (high HBM bandwidth utilization on L4!)
// and cublasGemmEx (BF16 Tensor Cores, FP32 accumulate) for M > 8.
void bf16_linear(cublasHandle_t cublas,
                 const __nv_bfloat16* X,
                 const __nv_bfloat16* W,
                 const __nv_bfloat16* bias,
                 __nv_bfloat16* Y,
                 int M, int N, int K,
                 bool add_residual,
                 cudaStream_t stream);

// Same as bf16_linear, writing FP32 output (used for lm_head logits & MoE router).
void bf16_linear_f32out(cublasHandle_t cublas,
                        const __nv_bfloat16* X,
                        const __nv_bfloat16* W,
                        float* Y,
                        int M, int N, int K,
                        cudaStream_t stream);

// ---- Decoder primitives ----
void embed_lookup_bf16(const int32_t* token_ids,
                       const __nv_bfloat16* embed_table,
                       __nv_bfloat16* out,
                       int M, int H,
                       cudaStream_t stream);

void scatter_vision_embeds_bf16(const __nv_bfloat16* vis_embeds,
                                const uint8_t* image_mask,
                                __nv_bfloat16* hidden,
                                int M, int H,
                                cudaStream_t stream);

void rmsnorm_bf16(const __nv_bfloat16* x,
                  const __nv_bfloat16* w,
                  __nv_bfloat16* y,
                  int M, int H, float eps,
                  cudaStream_t stream);

void add_residual_bf16(__nv_bfloat16* dst,
                       const __nv_bfloat16* src,
                       size_t n,
                       cudaStream_t stream);

// Precompute RoPE cos/sin table [max_seq, head_dim/2] in FP32
void init_rope_table(float* cos_tab, float* sin_tab,
                     int max_seq, int head_dim, float theta,
                     cudaStream_t stream);

// Apply Llama split-half RoPE to Q and K in packed qkv [M, 3*H], and write K, V into paged KV cache:
//   kv_cache layout: [num_blocks, num_layers, 2 (K=0,V=1), block_size(16), num_kv_heads(10), head_dim(128)]
//   pos_ids[m] = sequence position of token m; slot_ids[m] = request slot of token m.
//   block_tables[slot * max_blocks_per_slot + (pos / 16)] = physical block id.
void rope_and_write_kv_bf16(__nv_bfloat16* qkv,
                            __nv_bfloat16* kv_cache,
                            const int32_t* block_tables,
                            const int32_t* slot_ids,
                            const int32_t* pos_ids,
                            const float* cos_tab,
                            const float* sin_tab,
                            int M, int layer_idx, int num_layers,
                            int num_heads, int head_dim,
                            int block_size, int max_blocks_per_slot,
                            cudaStream_t stream);

// Single-request causal prefill FlashAttention reading Q,K,V directly from packed qkv [M, 3*H] (already RoPE'd)
// and writing O [M, H]. Zero M*M memory!
void mha_prefill_flash_bf16(const __nv_bfloat16* qkv,
                            __nv_bfloat16* out,
                            int M, int num_heads, int head_dim,
                            cudaStream_t stream);

// Paged MHA decode / speculative-verify attention:
//   For each token m in [0..M-1]: attends Q[m] (at position pos_ids[m] of slot_ids[m]) over keys 0..pos_ids[m]
//   from paged kv_cache! Supports both single-token decode (M=B) and K-token verify (M=K+1) in one kernel!
void mha_decode_paged_bf16(const __nv_bfloat16* qkv,
                           const __nv_bfloat16* kv_cache,
                           const int32_t* block_tables,
                           const int32_t* slot_ids,
                           const int32_t* pos_ids,
                           float* split_scratch,  // [M * num_heads * 8 * (head_dim + 2)] FP32
                           __nv_bfloat16* out,
                           int M, int layer_idx, int num_layers,
                           int num_heads, int head_dim,
                           int block_size, int max_blocks_per_slot,
                           cudaStream_t stream);

// Fused SwiGLU on packed [gate(I); up(I)] per row: out[m, i] = silu(gu[m, i]) * gu[m, I + i]
void swiglu_packed_bf16(const __nv_bfloat16* gu,
                        __nv_bfloat16* out,
                        int M, int I,
                        cudaStream_t stream);

// MoE router: logits[M, 64] (FP32) -> softmax -> exact top-6 indices & weights (norm_topk_prob=false, scale=1.0)
void moe_top6_softmax(const float* logits,
                      int32_t* topk_idx,
                      float* topk_wt,
                      int M, int E, int K,
                      bool norm_topk_prob,
                      float routed_scaling_factor,
                      cudaStream_t stream);

// Fused GPU-native routed MoE forward for small M (decode / verify, M <= 16, 100% CUDA Graph capturable!):
//   For M > 1, deduplicates active experts on-device AND uses deterministic fixed-slot reduction (zero atomicAdd drift!).
void moe_routed_decode_bf16(const __nv_bfloat16* x,
                            const __nv_bfloat16* exp_gu_w,
                            const __nv_bfloat16* exp_down_w,
                            const int32_t* topk_idx,
                            const float* topk_wt,
                            float* scratch_act,    // [M * K * MI] FP32
                            int32_t* grp_meta,     // [64 * 33] int32
                            float* grp_wts,        // [64 * 16] float
                            float* slot_out_f32,   // [M * K * H] FP32 (deterministic slot buffer, zero atomicAdd!)
                            __nv_bfloat16* residual,
                            int M, int H, int MI, int E, int K,
                            cudaStream_t stream);

// Selective Q8_0 (group=32 INT8 + __dp4a) routed MoE forward for M = 1..16 (100% CUDA Graph capturable!)
// AND prefill (M > 16, dequantizing/running dp4a cleanly so --moe-q8 works end-to-end with zero BF16 expert copy!).
void moe_routed_q8_bf16(const __nv_bfloat16* x,
                        const int8_t* exp_gu_q8,
                        const __half* exp_gu_sc,
                        const int8_t* exp_down_q8,
                        const __half* exp_down_sc,
                        const int32_t* topk_idx,
                        const float* topk_wt,
                        int8_t* x_q8_buf,          // [M * H]
                        float* x_sc_buf,           // [M * (H/32)]
                        float* scratch_act_f32,    // [M * K * MI]
                        int8_t* act_q8_buf,        // [M * K * MI]
                        float* act_sc_buf,         // [M * K * (MI/32)]
                        int32_t* grp_meta,         // [64 * 33]
                        float* grp_wts,            // [64 * 16]
                        float* acc_f32,            // [M * H]
                        __nv_bfloat16* residual,
                        int M, int H, int MI, int E, int K,
                        cudaStream_t stream);

// GPU-side weight quantization (BF16 -> group-32 Q8_0) for ~2s cold load of --moe-q8!
void quantize_weight_bf16_to_q8(const __nv_bfloat16* src,
                                int8_t* dst_q,
                                __half* dst_sc,
                                int rows, int cols,
                                cudaStream_t stream);

// Prefill path for --moe-q8 (M > 16): dequantizes each active expert into 7 MB BF16 scratch + cublasGemmEx Tensor Cores!
void moe_routed_prefill_q8_bf16(cublasHandle_t cublas,
                                const __nv_bfloat16* x,
                                const int8_t* exp_gu_q8,
                                const __half* exp_gu_sc,
                                const int8_t* exp_down_q8,
                                const __half* exp_down_sc,
                                const int32_t* h_topk_idx,
                                const float* h_topk_wt,
                                __nv_bfloat16* scratch_in,
                                __nv_bfloat16* scratch_gu,
                                __nv_bfloat16* scratch_act,
                                __nv_bfloat16* scratch_out,
                                __nv_bfloat16* scratch_w_bf16,  // [max(2*MI*H, H*MI)] (~4.6 MB)
                                int32_t* d_perm_tok,
                                float* d_perm_wt,
                                __nv_bfloat16* residual,
                                int M, int H, int MI, int E, int K,
                                cudaStream_t stream);
void moe_routed_prefill_bf16(cublasHandle_t cublas,
                             const __nv_bfloat16* x,
                             const __nv_bfloat16* exp_gu_w,
                             const __nv_bfloat16* exp_down_w,
                             const int32_t* h_topk_idx,
                             const float* h_topk_wt,
                             __nv_bfloat16* scratch_in,   // [M*K, H]
                             __nv_bfloat16* scratch_gu,   // [M*K, 2*MI]
                             __nv_bfloat16* scratch_act,  // [M*K, MI]
                             __nv_bfloat16* scratch_out,  // [M*K, H]
                             int32_t* d_perm_tok,         // [M*K]
                             float* d_perm_wt,            // [M*K]
                             __nv_bfloat16* residual,     // [M, H] (accumulated into!)
                             int M, int H, int MI, int E, int K,
                             cudaStream_t stream);

// Exact greedy argmax over logits [M, V] -> out_ids [M] (two-stage multi-CTA for <20us latency)
void argmax_f32(const float* logits, float* tmp_val, int32_t* tmp_idx,
                int32_t* out_ids, int M, int V, cudaStream_t stream);

// ---- Vision (DeepEncoder) primitives ----
void layernorm_bf16(const __nv_bfloat16* x,
                    const __nv_bfloat16* w,
                    const __nv_bfloat16* b,
                    __nv_bfloat16* y,
                    int rows, int D, float eps,
                    cudaStream_t stream);

// Channel-wise LayerNorm2d on NCHW [C, H, W] (SAM neck, eps=1e-6)
void layernorm2d_bf16(const __nv_bfloat16* x,
                      const __nv_bfloat16* w,
                      const __nv_bfloat16* b,
                      __nv_bfloat16* y,
                      int C, int H, int W, float eps,
                      cudaStream_t stream);

void gelu_erf_bf16(__nv_bfloat16* x, size_t n, cudaStream_t stream);
void quick_gelu_bf16(__nv_bfloat16* x, size_t n, cudaStream_t stream);

// Conv2d via im2col + cublasGemmEx:
//   input: [Cin, Hin, Win] BF16 -> output: [Cout, Hout, Wout] BF16 (or NHWC if out_nhwc=true)
void conv2d_bf16(cublasHandle_t cublas,
                 const __nv_bfloat16* in_chw,
                 const __nv_bfloat16* weight,     // [Cout, Cin, kh, kw]
                 const __nv_bfloat16* bias,       // [Cout] or nullptr
                 __nv_bfloat16* im2col_buf,       // [Hout*Wout, Cin*kh*kw]
                 __nv_bfloat16* out,
                 int Cin, int Hin, int Win,
                 int Cout, int kh, int kw, int stride, int pad,
                 bool out_nhwc,
                 cudaStream_t stream);

// SAM window partition & unpartition (B=1, [H, W, C] <-> [nW, ws, ws, C])
void sam_window_partition_bf16(const __nv_bfloat16* in_hwc,
                               __nv_bfloat16* out_win,
                               int H, int W, int C, int ws,
                               cudaStream_t stream);

void sam_window_unpartition_bf16(const __nv_bfloat16* in_win,
                                 __nv_bfloat16* out_hwc,
                                 int H, int W, int C, int ws,
                                 cudaStream_t stream);

// L2-Resident Tiled cuBLAS Tensor-Core SAM Attention with decomposed rel_h + rel_w (~140 ms for 4 global 16384x16384 blocks!)
//   qkv_t_scratch: [3 * B * num_heads * H * W * head_dim] BF16 (~75 MB)
//   s_f32_scratch: [max(256 * 16384, 64 * 196 * 196)] FP32 (~16 MB, exact FP32 Q@K^T & softmax!)
//   s_tile_scratch: same element count in BF16 (normalized P = softmax(S))
void sam_rel_flash_attn_bf16(cublasHandle_t cublas,
                             const __nv_bfloat16* qkv,
                             const __nv_bfloat16* rel_pos_h,
                             const __nv_bfloat16* rel_pos_w,
                             float* rel_h_buf,
                             float* rel_w_buf,
                             __nv_bfloat16* qkv_t_scratch,
                             float* s_f32_scratch,
                             __nv_bfloat16* s_tile_scratch,
                             float* inv_sum_scratch,
                             __nv_bfloat16* out,
                             int B, int H, int W,
                             int num_heads, int head_dim,
                             cudaStream_t stream);

// L2-Resident cuBLAS StridedBatched CLIP bidirectional Attention with exact FP32 Q@K^T + FP32 normalized softmax!
void clip_flash_attn_bf16(cublasHandle_t cublas,
                          const __nv_bfloat16* qkv,
                          __nv_bfloat16* qkv_t_scratch,
                          float* s_f32_scratch,
                          __nv_bfloat16* s_tile_scratch,
                          float* inv_sum_scratch,
                          __nv_bfloat16* out,
                          int S, int num_heads, int head_dim,
                          cudaStream_t stream);

// Transpose [H, W, C] <-> [C, H, W]
void hwc_to_chw_bf16(const __nv_bfloat16* in, __nv_bfloat16* out, int H, int W, int C, cudaStream_t stream);
void chw_to_hwc_bf16(const __nv_bfloat16* in, __nv_bfloat16* out, int C, int H, int W, cudaStream_t stream);

// Prepend CLIP class_embedding + add position_embedding:
//   sam_chw: [1024, g*g] -> out: [1 + g*g, 1024]
void clip_build_embeddings_bf16(const __nv_bfloat16* sam_chw,
                                const __nv_bfloat16* cls_embed,
                                const __nv_bfloat16* pos_embed,
                                __nv_bfloat16* out,
                                int num_patches, int D,
                                cudaStream_t stream);

// Concatenate clip_out[1..num_patches] (1024) + sam_chw_transposed (1024) -> [num_patches, 2048]
void concat_clip_sam_bf16(const __nv_bfloat16* clip_out,
                          const __nv_bfloat16* sam_chw,
                          __nv_bfloat16* out_2048,
                          int num_patches,
                          cudaStream_t stream);

// Format projected [g, g, 1280] with row-end image_newline + final view_seperator -> [g*(g+1)+1, 1280]
void format_vision_tokens_bf16(const __nv_bfloat16* proj_out,
                               const __nv_bfloat16* image_newline,
                               const __nv_bfloat16* view_seperator,
                               __nv_bfloat16* final_out,
                               int g, int H,
                               cudaStream_t stream);

// Float32 -> BF16 conversion
void f32_to_bf16(const float* src, __nv_bfloat16* dst, size_t n, cudaStream_t stream);

}  // namespace strata::dsocr::kernels
