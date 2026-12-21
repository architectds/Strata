// engine/src/dsocr/dsocr_engine.hpp - High-level Strata GPU engine for DeepseekOCRForCausalLM (Unlimited-SVG & DeepSeek-OCR).
#pragma once

#include "dsocr_config.hpp"
#include "dsocr_drafter.hpp"
#include "dsocr_image.hpp"
#include "dsocr_tokenizer.hpp"
#include "dsocr_weights.hpp"

#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <functional>
#include <mutex>
#include <string>
#include <vector>

namespace strata::dsocr {

struct VisionWorkspace;
VisionWorkspace* create_vision_workspace();
void destroy_vision_workspace(VisionWorkspace* vw);

bool run_deepencoder_gpu(VisionWorkspace* vw,
                         cublasHandle_t cublas,
                         const DsocrConfig& cfg,
                         const DsocrWeights& w,
                         const float* h_img_chw,
                         int img_size,
                         __nv_bfloat16* d_vision_tokens_out,
                         cudaStream_t stream,
                         std::string& err,
                         __nv_bfloat16* d_debug_sam_out = nullptr,
                         __nv_bfloat16* d_debug_clip_out = nullptr);

struct EngineOptions {
    int max_batch = 16;          // Max concurrent sequences
    int max_seq_len = 8192;      // Max sequence length per request (prompt + output)
    size_t kv_cache_bytes = 2ull << 30;  // 2.0 GiB paged KV pool (~34,944 tokens -> fits <9 GiB total on L4!)
    int block_size = 16;         // Paged KV block size
    int image_size = 2048;       // Global DeepEncoder size (2048 recommended for Unlimited-SVG)
    int spec_k = 5;              // Adaptive speculative draft cap (0 disables; 5 = optimal sweet spot for Drafter v2!)
    bool moe_q8 = false;         // Quantize ONLY the 64 routed MoE experts to group-32 INT8 Q8_0 (-2.1 GiB VRAM, ~1.8x faster MoE!)
    bool use_cuda_graphs = true; // Capture CUDA graphs for decode & speculative verify
    bool verbose = true;
};

struct GenerateRequest {
    std::string prompt = "<image>\nFree SVG.";
    const RgbImage* image = nullptr;
    int image_size = 2048;       // 0 => use EngineOptions::image_size
    bool preprocess = false;     // Run 4-zone local-contrast gate (preprocess_v2)
    int max_new_tokens = 4096;
    int spec_k = -1;             // < 0 => use EngineOptions::spec_k
    std::function<void(const std::string&)> on_token;  // Optional streaming callback
};

struct GenerateResult {
    std::string text;
    std::vector<int32_t> token_ids;
    int prompt_tokens = 0;
    int completion_tokens = 0;
    int decode_steps = 0;
    int draft_proposed = 0;
    int draft_accepted = 0;
    double image_prep_ms = 0.0;
    double vision_ms = 0.0;
    double prefill_ms = 0.0;
    double decode_ms = 0.0;
    double total_ms = 0.0;
    bool hit_eos = false;
};

struct BatchItem {
    GenerateRequest req;
    GenerateResult res;
};

class DsocrEngine {
public:
    DsocrEngine() = default;
    ~DsocrEngine();
    DsocrEngine(const DsocrEngine&) = delete;
    DsocrEngine& operator=(const DsocrEngine&) = delete;

    bool init(const std::string& model_dir, const EngineOptions& opts, std::string& err);
    void release();

    // Warm up DeepEncoder, cuBLAS, and CUDA Graphs (M=1..8) so request #1 runs at full speed (ideal inside Modal GPU Snapshot!)
    bool warmup(std::string& err);

    // Offload GPU weights to CPU RAM and free KV/scratch/graphs -> ~0 MiB VRAM (for Modal /sleep?level=1 snapshot testing!)
    bool sleep_level1(std::string& err);

    // Restore GPU weights from CPU RAM via PCIe DMA (~0.35s) and re-allocate KV/scratch
    bool wake_up(std::string& err);

    bool is_sleeping() const { return sleeping_; }

    // Single-request generation (with CUDA Graphs + lossless speculative drafting!)
    bool generate(const GenerateRequest& req, GenerateResult& out, std::string& err);

    // True GPU-batched multi-image generation (runs up to opts.max_batch images concurrently in shared paged KV!)
    bool generate_batch(std::vector<BatchItem>& items, std::string& err);

    // Iteration-level continuous batching primitives (used by DsocrHttpServer for zero head-of-line blocking!)
    struct ActiveSlot {
        int slot_id = -1;
        int cur_pos = 0;
        int32_t next_tok = 0;
        bool active = false;
        DsocrDrafter drafter;
        ActiveSlot(int d0 = 18) : drafter(d0) {}
    };
    bool cb_prefill_slot(int slot_id, const GenerateRequest& req, const std::vector<float>* precomputed_chw,
                         GenerateResult& res, ActiveSlot& st, std::string& err);
    // Step a single active slot using lossless speculative verification (spec_k=3 -> ~223 tok/s BF16!)
    bool cb_step_single_spec(ActiveSlot& st, const GenerateRequest& req, GenerateResult& res);
    // Step M >= 2 active slots simultaneously in lockstep GPU batching (340-830 tok/s BF16!)
    bool cb_step_batch(std::vector<ActiveSlot*>& slots,
                       std::vector<const GenerateRequest*>& reqs,
                       std::vector<GenerateResult*>& ress);
    void cb_release_slot(int slot_id);

    // Verification helper: runs exact DeepEncoder + Prefill + first N greedy steps on a raw float32 CHW tensor
    // and saves binary dumps to `out_dir` for bit-level parity comparison against PyTorch!
    bool verify_against_dump(const std::string& dump_dir, int max_new_tokens, std::string& err);

    const DsocrConfig& config() const { return cfg_; }
    const DsocrTokenizer& tokenizer() const { return tok_; }
    const EngineOptions& options() const { return opts_; }
    size_t vram_weights_bytes() const { return weights_.arena_bytes; }
    size_t vram_kv_bytes() const { return kv_bytes_; }
    int total_kv_tokens() const { return num_kv_blocks_ * opts_.block_size; }

private:
    struct DecodeGraph {
        int M = 0;
        cudaGraph_t graph = nullptr;
        cudaGraphExec_t exec = nullptr;
    };

    void forward_layers_prefill(int M, int slot, int start_pos);
    void forward_step_small(int M, bool compute_logits);
    void launch_small_graph_or_eager(int M);
    void free_graphs();
    bool alloc_runtime_buffers(std::string& err);
    void free_runtime_buffers();

    int alloc_kv_block();
    void free_slot_blocks(int slot);
    bool ensure_slot_capacity(int slot, int needed_pos);

    void seed_default_svg_prior();

    DsocrConfig cfg_;
    DsocrTokenizer tok_;
    DsocrWeights weights_;
    EngineOptions opts_;
    DsocrDrafter::StaticPrior svg_prior_;
    DsocrDrafter::VocabInfo drafter_vocab_;

    cublasHandle_t cublas_ = nullptr;
    cudaStream_t stream_ = nullptr;
    VisionWorkspace* vision_ws_ = nullptr;

    // Paged KV cache
    __nv_bfloat16* d_kv_cache_ = nullptr;
    size_t kv_bytes_ = 0;
    int num_kv_blocks_ = 0;
    int max_blocks_per_slot_ = 0;
    std::vector<int> free_blocks_;
    std::vector<std::vector<int32_t>> h_block_tables_;  // [max_batch][max_blocks_per_slot]
    int32_t* d_block_tables_ = nullptr;

    // RoPE table
    float* d_rope_cos_ = nullptr;
    float* d_rope_sin_ = nullptr;

    // Decoder scratch buffers
    int max_prefill_M_ = 4096;
    int max_small_M_ = 16;

    __nv_bfloat16* d_vis_embeds_ = nullptr;     // [max_vis_tokens, H]
    int32_t* d_token_ids_ = nullptr;            // [max_prefill_M]
    uint8_t* d_image_mask_ = nullptr;           // [max_prefill_M]
    int32_t* d_slot_ids_ = nullptr;             // [max_prefill_M]
    int32_t* d_pos_ids_ = nullptr;              // [max_prefill_M]

    __nv_bfloat16* d_hidden_ = nullptr;         // [max_prefill_M, H]
    __nv_bfloat16* d_norm_ = nullptr;           // [max_prefill_M, H]
    __nv_bfloat16* d_qkv_ = nullptr;            // [max_prefill_M, 3*H]
    __nv_bfloat16* d_attn_out_ = nullptr;       // [max_prefill_M, H]
    __nv_bfloat16* d_mlp_gu_ = nullptr;         // [max_prefill_M, 2 * 6848]
    __nv_bfloat16* d_mlp_act_ = nullptr;        // [max_prefill_M, 6848]

    // MoE scratch
    float* d_router_logits_ = nullptr;          // [max_prefill_M, 64]
    int32_t* d_topk_idx_ = nullptr;             // [max_prefill_M, 6]
    float* d_topk_wt_ = nullptr;                // [max_prefill_M, 6]
    float* d_moe_dec_act_ = nullptr;            // [max_small_M * 6 * 896]
    __nv_bfloat16* d_moe_pre_in_ = nullptr;     // [max_prefill_M * 6, H]
    __nv_bfloat16* d_moe_pre_gu_ = nullptr;     // [max_prefill_M * 6, 2 * 896]
    __nv_bfloat16* d_moe_pre_act_ = nullptr;    // [max_prefill_M * 6, 896]
    __nv_bfloat16* d_moe_pre_out_ = nullptr;    // [max_prefill_M * 6, H]
    int32_t* d_moe_perm_tok_ = nullptr;         // [max_prefill_M * 6]
    float* d_moe_perm_wt_ = nullptr;            // [max_prefill_M * 6]

    // Logits & greedy output
    float* d_logits_ = nullptr;                 // [max_small_M, vocab_size]
    float* d_attn_split_ = nullptr;             // [max_small_M * num_heads * 8 * (head_dim + 2)]
    int32_t* d_moe_grp_meta_ = nullptr;         // [64 * 33]
    float* d_moe_grp_wts_ = nullptr;            // [64 * 16]
    float* d_moe_acc_f32_ = nullptr;            // [max_prefill_M * H]
    float* d_moe_slot_out_ = nullptr;           // [max_small_M * 6 * H] FP32 (deterministic BF16 slot reduction!)
    int8_t* d_moe_xq8_ = nullptr;               // [max_small_M * H]
    float* d_moe_xsc_ = nullptr;                // [max_small_M * (H/32)]
    int8_t* d_moe_aq8_ = nullptr;               // [max_small_M * 6 * MI]
    float* d_moe_asc_ = nullptr;                // [max_small_M * 6 * (MI/32)]
    __nv_bfloat16* d_moe_dequant_w_ = nullptr;  // [2 * MI * H] (~4.6 MB reusable Tensor-Core prefill scratch)
    float* d_argmax_tmp_val_ = nullptr;         // [max_small_M * 32]
    int32_t* d_argmax_tmp_idx_ = nullptr;       // [max_small_M * 32]
    int32_t* d_argmax_ids_ = nullptr;           // [max_small_M]
    int32_t* h_argmax_pinned_ = nullptr;        // [max_small_M]

    // CUDA Graph cache keyed by M (1..max_small_M)
    std::vector<DecodeGraph> graphs_;
    bool sleeping_ = false;
    std::mutex mu_;
};

}  // namespace strata::dsocr
