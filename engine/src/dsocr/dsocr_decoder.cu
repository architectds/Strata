// engine/src/dsocr/dsocr_decoder.cu - 12-layer DeepseekV2 (use_mla=false) decoder with paged KV cache,
// CUDA Graphs, lossless DsocrDrafter speculative verification, and multi-image continuous batching.
#include "dsocr_engine.hpp"
#include "dsocr_kernels.cuh"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <thread>

namespace strata::dsocr {

namespace {

bool cu_ok(cudaError_t e, const char* what, std::string& err) {
    if (e == cudaSuccess) return true;
    err = std::string(what) + ": " + cudaGetErrorString(e);
    return false;
}

template <typename T>
bool write_bin(const std::string& path, const T* data, size_t count) {
    std::ofstream f(path, std::ios::binary);
    if (!f) return false;
    f.write(reinterpret_cast<const char*>(data), (std::streamsize)(count * sizeof(T)));
    return (bool)f;
}

template <typename T>
bool read_bin(const std::string& path, std::vector<T>& out) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) return false;
    std::streamsize sz = f.tellg();
    if (sz < 0 || (sz % (std::streamsize)sizeof(T)) != 0) return false;
    f.seekg(0);
    out.resize((size_t)sz / sizeof(T));
    f.read(reinterpret_cast<char*>(out.data()), sz);
    return (bool)f;
}

}  // namespace

DsocrEngine::~DsocrEngine() { release(); }

void DsocrEngine::free_graphs() {
    for (auto& g : graphs_) {
        if (g.exec) cudaGraphExecDestroy(g.exec);
        if (g.graph) cudaGraphDestroy(g.graph);
    }
    graphs_.clear();
}

void DsocrEngine::free_runtime_buffers() {
    free_graphs();
    if (vision_ws_) {
        destroy_vision_workspace(vision_ws_);
        vision_ws_ = nullptr;
    }
    auto cf = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
    cf(d_kv_cache_);
    cf(d_block_tables_);
    cf(d_rope_cos_);
    cf(d_rope_sin_);
    cf(d_vis_embeds_);
    cf(d_token_ids_);
    cf(d_image_mask_);
    cf(d_slot_ids_);
    cf(d_pos_ids_);
    cf(d_hidden_);
    cf(d_norm_);
    cf(d_qkv_);
    cf(d_attn_out_);
    cf(d_mlp_gu_);
    cf(d_mlp_act_);
    cf(d_router_logits_);
    cf(d_topk_idx_);
    cf(d_topk_wt_);
    cf(d_moe_dec_act_);
    cf(d_moe_pre_in_);
    cf(d_moe_pre_gu_);
    cf(d_moe_pre_act_);
    cf(d_moe_pre_out_);
    cf(d_moe_perm_tok_);
    cf(d_moe_perm_wt_);
    cf(d_logits_);
    cf(d_attn_split_);
    cf(d_moe_grp_meta_);
    cf(d_moe_grp_wts_);
    cf(d_moe_acc_f32_);
    cf(d_moe_slot_out_);
    cf(d_moe_xq8_);
    cf(d_moe_xsc_);
    cf(d_moe_aq8_);
    cf(d_moe_asc_);
    cf(d_moe_dequant_w_);
    cf(d_argmax_tmp_val_);
    cf(d_argmax_tmp_idx_);
    cf(d_argmax_ids_);
    if (h_argmax_pinned_) {
        cudaFreeHost(h_argmax_pinned_);
        h_argmax_pinned_ = nullptr;
    }
}

void DsocrEngine::release() {
    free_runtime_buffers();
    if (cublas_) {
        cublasDestroy(cublas_);
        cublas_ = nullptr;
    }
    if (stream_) {
        cudaStreamDestroy(stream_);
        stream_ = nullptr;
    }
    weights_.release();
    sleeping_ = false;
}

void DsocrEngine::seed_default_svg_prior() {
    // Lightweight generic SVG syntax templates to warm up the 2-gram / 3-gram drafter
    // before the model has emitted its first few elements (100% lossless under verification!).
    static const char* kSvgTemplates[] = {
        "<svg xmlns=\"http://www.w3.org/2000/svg\" viewBox=\"0 0 1024 1024\" width=\"1024\" height=\"1024\">\n"
        "  <title>Two dimensioned orthographic views of a mechanical part.</title>\n"
        "  <defs>\n"
        "    <marker id=\"dimension-arrow\" viewBox=\"0 0 6 6\" refX=\"5\" refY=\"3\" markerWidth=\"5\" markerHeight=\"5\" orient=\"auto-start-reverse\">\n"
        "      <path d=\"M0 0 6 3 0 6Z\" fill=\"#555\" font-size=\"52.24609375%\"/>\n"
        "    </marker>\n"
        "    <marker id=\"arrow\" viewBox=\"0 0 10 10\" refX=\"5\" refY=\"5\" markerWidth=\"6\" markerHeight=\"6\" orient=\"auto-start-reverse\">\n"
        "      <path d=\"M 0 0 L 10 5 L 0 10 z\" fill=\"#000000\"/>\n"
        "    </marker>\n"
        "  </defs>\n"
        "  <g id=\"part-views\" fill=\"none\" stroke=\"#222\" stroke-width=\"6\" stroke-linejoin=\"round\">\n"
        "    <g id=\"front-view\">\n"
        "      <polygon points=\"150 350 244 350 205 455 365 455 324 350 418 350\"/>\n"
        "      <line x1=\"100\" y1=\"200\" x2=\"300\" y2=\"200\"/>\n"
        "      <line x1=\"100\" y1=\"200\" x2=\"100\" y2=\"400\" stroke-dasharray=\"12 8\"/>\n"
        "    <g id=\"front-view\">\n"
        "      <polygon points=\"150 350 418 350 418 668 150 668\"/>\n"
        "      <polyline points=\"230 668 230 509 338 509 338 668\"/>\n"
        "      <line x1=\"100\" y1=\"200\" x2=\"300\" y2=\"200\" stroke-dasharray=\"11 6\"/>\n"
        "      <rect x=\"100\" y=\"200\" width=\"200\" height=\"200\"/>\n"
        "      <circle cx=\"200\" cy=\"300\" r=\"50\"/>\n"
        "      <path d=\"M 100 200 L 300 200 L 300 400 Z\" fill=\"none\" stroke=\"#222\" stroke-width=\"4\"/>\n"
        "    </g>\n"
        "    <g id=\"top-view\">\n"
        "      <line x1=\"100\" y1=\"500\" x2=\"300\" y2=\"500\"/>\n"
        "    </g>\n"
        "    <g id=\"side-view\">\n"
        "      <line x1=\"500\" y1=\"200\" x2=\"700\" y2=\"200\"/>\n"
        "    </g>\n"
        "  </g>\n"
        "  <g id=\"dimension-extension-lines\" fill=\"none\" stroke=\"#777\" stroke-width=\"3\">\n"
        "    <line x1=\"205\" y1=\"278\" x2=\"205\" y2=\"455\"/>\n"
        "  </g>\n"
        "  <g id=\"dimension-arrows\" fill=\"none\" stroke=\"#777\" stroke-width=\"3\" marker-start=\"url(#dimension-arrow)\" marker-end=\"url(#dimension-arrow)\">\n"
        "    <line x1=\"205\" y1=\"289\" x2=\"364\" y2=\"289\"/>\n"
        "  </g>\n"
        "  <g id=\"dimension-labels\" fill=\"#666\" font-family=\"Arial, sans-serif\" font-size=\"27\" text-anchor=\"middle\">\n"
        "    <text x=\"200\" y=\"140\">50</text>\n"
        "    <text x=\"925\" y=\"387\" transform=\"rotate(-90 925 387)\">20</text>\n"
        "  </g>\n"
        "</svg>"
    };
    std::vector<std::vector<int32_t>> seqs;
    for (const char* t : kSvgTemplates) seqs.push_back(tok_.encode(t));
    svg_prior_.train_from_sequences(seqs);

    // Precompute Drafter v2 vocab bitsets once (zero per-token string decode during generation!)
    const size_t V = tok_.vocab_size();
    drafter_vocab_.is_num.assign(V, 0);
    drafter_vocab_.has_nl.assign(V, 0);
    for (size_t i = 0; i < V; ++i) {
        std::string piece = tok_.decode_token((int32_t)i, false);
        if (piece.empty()) continue;
        bool all_digits = true;
        for (unsigned char c : piece) {
            if (c == '\n') drafter_vocab_.has_nl[i] = 1;
            if (c < '0' || c > '9') all_digits = false;
        }
        if (all_digits) drafter_vocab_.is_num[i] = 1;
    }
}

bool DsocrEngine::alloc_runtime_buffers(std::string& err) {
    // 1. Paged KV cache allocation
    const size_t bytes_per_tok = (size_t)cfg_.num_hidden_layers * 2ull *
                                 (size_t)cfg_.num_key_value_heads * (size_t)cfg_.head_dim * 2ull;
    const size_t bytes_per_block = bytes_per_tok * (size_t)opts_.block_size;
    num_kv_blocks_ = (int)std::max<size_t>(64, opts_.kv_cache_bytes / bytes_per_block);
    kv_bytes_ = (size_t)num_kv_blocks_ * bytes_per_block;
    max_blocks_per_slot_ = (opts_.max_seq_len + opts_.block_size - 1) / opts_.block_size;

    if (!cu_ok(cudaMalloc(&d_kv_cache_, kv_bytes_), "cudaMalloc kv_cache", err)) return false;
    free_blocks_.resize((size_t)num_kv_blocks_);
    for (int i = 0; i < num_kv_blocks_; ++i) free_blocks_[(size_t)i] = num_kv_blocks_ - 1 - i;
    h_block_tables_.assign((size_t)opts_.max_batch, std::vector<int32_t>((size_t)max_blocks_per_slot_, -1));

    auto alloc = [&](auto** p, size_t n, const char* name) -> bool {
        return cu_ok(cudaMalloc(p, n * sizeof(**p)), name, err);
    };

    if (!alloc(&d_block_tables_, (size_t)opts_.max_batch * max_blocks_per_slot_, "block_tables")) return false;
    if (!alloc(&d_rope_cos_, (size_t)opts_.max_seq_len * (cfg_.head_dim / 2), "rope_cos")) return false;
    if (!alloc(&d_rope_sin_, (size_t)opts_.max_seq_len * (cfg_.head_dim / 2), "rope_sin")) return false;
    kernels::init_rope_table(d_rope_cos_, d_rope_sin_, opts_.max_seq_len, cfg_.head_dim, cfg_.rope_theta, stream_);

    const size_t H = (size_t)cfg_.hidden_size;
    const size_t Mpre = (size_t)max_prefill_M_;
    const size_t Msm = (size_t)max_small_M_;
    const size_t Kexp = (size_t)cfg_.num_experts_per_tok;
    const size_t MI = (size_t)cfg_.moe_intermediate_size;
    const size_t I_dense = (size_t)cfg_.intermediate_size;

    if (!alloc(&d_vis_embeds_,  (size_t)cfg_.vision_tokens_for(std::max(2048, opts_.image_size)) * H, "vis_embeds")) return false;
    if (!alloc(&d_token_ids_,   Mpre, "token_ids")) return false;
    if (!alloc(&d_image_mask_,  Mpre, "image_mask")) return false;
    if (!alloc(&d_slot_ids_,    Mpre, "slot_ids")) return false;
    if (!alloc(&d_pos_ids_,     Mpre, "pos_ids")) return false;

    if (!alloc(&d_hidden_,      Mpre * H, "hidden")) return false;
    if (!alloc(&d_norm_,        Mpre * H, "norm")) return false;
    if (!alloc(&d_qkv_,         Mpre * 3 * H, "qkv")) return false;
    if (!alloc(&d_attn_out_,    Mpre * H, "attn_out")) return false;
    if (!alloc(&d_mlp_gu_,      Mpre * 2 * I_dense, "mlp_gu")) return false;
    if (!alloc(&d_mlp_act_,     Mpre * I_dense, "mlp_act")) return false;

    if (!alloc(&d_router_logits_, Mpre * cfg_.n_routed_experts, "router_logits")) return false;
    if (!alloc(&d_topk_idx_,      Mpre * Kexp, "topk_idx")) return false;
    if (!alloc(&d_topk_wt_,       Mpre * Kexp, "topk_wt")) return false;
    if (!alloc(&d_moe_dec_act_,   Msm * Kexp * MI, "moe_dec_act")) return false;
    if (!alloc(&d_moe_pre_in_,    Mpre * Kexp * H, "moe_pre_in")) return false;
    if (!alloc(&d_moe_pre_gu_,    Mpre * Kexp * 2 * MI, "moe_pre_gu")) return false;
    if (!alloc(&d_moe_pre_act_,   Mpre * Kexp * MI, "moe_pre_act")) return false;
    if (!alloc(&d_moe_pre_out_,   Mpre * Kexp * H, "moe_pre_out")) return false;
    if (!alloc(&d_moe_perm_tok_,  Mpre * Kexp, "moe_perm_tok")) return false;
    if (!alloc(&d_moe_perm_wt_,   Mpre * Kexp, "moe_perm_wt")) return false;

    if (!alloc(&d_logits_,         Msm * cfg_.vocab_size, "logits")) return false;
    if (!alloc(&d_attn_split_,     Msm * cfg_.num_attention_heads * 8 * (cfg_.head_dim + 2), "attn_split")) return false;
    if (!alloc(&d_moe_grp_meta_,   (size_t)cfg_.n_routed_experts * 33, "moe_grp_meta")) return false;
    if (!alloc(&d_moe_grp_wts_,    (size_t)cfg_.n_routed_experts * 16, "moe_grp_wts")) return false;
    if (!alloc(&d_moe_acc_f32_,    Mpre * H, "moe_acc_f32")) return false;
    if (!alloc(&d_moe_slot_out_,   Msm * Kexp * H, "moe_slot_out")) return false;
    if (opts_.moe_q8) {
        if (!alloc(&d_moe_xq8_,       Msm * H, "moe_xq8")) return false;
        if (!alloc(&d_moe_xsc_,       Msm * (H / 32), "moe_xsc")) return false;
        if (!alloc(&d_moe_aq8_,       Msm * Kexp * MI, "moe_aq8")) return false;
        if (!alloc(&d_moe_asc_,       Msm * Kexp * (MI / 32), "moe_asc")) return false;
        if (!alloc(&d_moe_dequant_w_, 2 * MI * H, "moe_dequant_w")) return false;
    }
    if (!alloc(&d_argmax_tmp_val_, Msm * 32, "argmax_tmp_val")) return false;
    if (!alloc(&d_argmax_tmp_idx_, Msm * 32, "argmax_tmp_idx")) return false;
    if (!alloc(&d_argmax_ids_,     Msm, "argmax_ids")) return false;
    if (!cu_ok(cudaMallocHost(&h_argmax_pinned_, Msm * sizeof(int32_t)), "h_argmax_pinned", err)) return false;

    vision_ws_ = create_vision_workspace();
    cudaStreamSynchronize(stream_);
    return true;
}

bool DsocrEngine::init(const std::string& model_dir, const EngineOptions& opts, std::string& err) {
    release();
    opts_ = opts;
    opts_.max_batch = std::clamp(opts_.max_batch, 1, 32);
    max_small_M_ = std::max(opts_.max_batch, opts_.spec_k + 1);
    max_prefill_M_ = 2048;

    auto t0 = std::chrono::steady_clock::now();
    if (!cfg_.load_from_dir(model_dir, err)) return false;
    opts_.max_seq_len = std::clamp(opts_.max_seq_len, max_prefill_M_, cfg_.max_position_embeddings);
    if (!tok_.load(model_dir, err)) return false;
    seed_default_svg_prior();

    if (!cu_ok(cudaStreamCreate(&stream_), "cudaStreamCreate", err)) return false;
    if (cublasCreate(&cublas_) != CUBLAS_STATUS_SUCCESS) {
        err = "cublasCreate failed";
        return false;
    }
    cublasSetStream(cublas_, stream_);
    cublasSetMathMode(cublas_, CUBLAS_DEFAULT_MATH);

    if (!weights_.load(model_dir, cfg_, err, opts_.verbose, opts_.moe_q8)) return false;
    if (!alloc_runtime_buffers(err)) return false;
    sleeping_ = false;

    if (opts_.verbose) {
        size_t free_b = 0, tot_b = 0;
        cudaMemGetInfo(&free_b, &tot_b);
        double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        std::fprintf(stderr,
                     "[strata-dsocr] Engine ready in %.2f s | KV: %.2f GiB (%d tokens, %d blocks) | "
                     "VRAM used: %.2f / %.2f GiB | spec_k=%d cuda_graphs=%d\n",
                     sec,
                     (double)kv_bytes_ / (1024.0 * 1024.0 * 1024.0),
                     total_kv_tokens(), num_kv_blocks_,
                     (double)(tot_b - free_b) / (1024.0 * 1024.0 * 1024.0),
                     (double)tot_b / (1024.0 * 1024.0 * 1024.0),
                     opts_.spec_k, opts_.use_cuda_graphs ? 1 : 0);
    }
    return true;
}

int DsocrEngine::alloc_kv_block() {
    if (free_blocks_.empty()) return -1;
    int b = free_blocks_.back();
    free_blocks_.pop_back();
    return b;
}

void DsocrEngine::free_slot_blocks(int slot) {
    auto& tab = h_block_tables_[(size_t)slot];
    for (int32_t& b : tab) {
        if (b >= 0) {
            free_blocks_.push_back(b);
            b = -1;
        }
    }
}

bool DsocrEngine::ensure_slot_capacity(int slot, int needed_pos) {
    int needed_blocks = (needed_pos + opts_.block_size) / opts_.block_size;
    if (needed_blocks > max_blocks_per_slot_) return false;
    auto& tab = h_block_tables_[(size_t)slot];
    bool changed = false;
    for (int i = 0; i < needed_blocks; ++i) {
        if (tab[(size_t)i] < 0) {
            int b = alloc_kv_block();
            if (b < 0) return false;
            tab[(size_t)i] = b;
            changed = true;
        }
    }
    if (changed) {
        cudaMemcpyAsync(d_block_tables_ + (size_t)slot * max_blocks_per_slot_,
                        tab.data(),
                        (size_t)max_blocks_per_slot_ * sizeof(int32_t),
                        cudaMemcpyHostToDevice, stream_);
    }
    return true;
}

// Prefill all 12 layers for M tokens of one slot starting at `start_pos` (typically 0).
// Assumes `d_hidden_[0..M-1]` already contains embedded text + scattered vision tokens.
void DsocrEngine::forward_layers_prefill(int M, int slot, int start_pos) {
    const int H = cfg_.hidden_size;
    const int L = cfg_.num_hidden_layers;
    const int I_dense = cfg_.intermediate_size;
    const int MI = cfg_.moe_intermediate_size;
    const int SI = cfg_.shared_intermediate_size();
    const int E = cfg_.n_routed_experts;
    const int Kexp = cfg_.num_experts_per_tok;

    std::vector<int32_t> h_slots((size_t)M, slot);
    std::vector<int32_t> h_pos((size_t)M);
    for (int i = 0; i < M; ++i) h_pos[(size_t)i] = start_pos + i;
    cudaMemcpyAsync(d_slot_ids_, h_slots.data(), (size_t)M * sizeof(int32_t), cudaMemcpyHostToDevice, stream_);
    cudaMemcpyAsync(d_pos_ids_, h_pos.data(), (size_t)M * sizeof(int32_t), cudaMemcpyHostToDevice, stream_);

    std::vector<int32_t> h_topk_idx((size_t)M * Kexp);
    std::vector<float> h_topk_wt((size_t)M * Kexp);

    for (int l = 0; l < L; ++l) {
        const auto& dl = weights_.layers[(size_t)l];

        // 1. Attention
        kernels::rmsnorm_bf16(d_hidden_, dl.in_norm_w, d_norm_, M, H, cfg_.rms_norm_eps, stream_);
        kernels::bf16_linear(cublas_, d_norm_, dl.qkv_w, nullptr, d_qkv_, M, 3 * H, H, false, stream_);
        kernels::rope_and_write_kv_bf16(d_qkv_, d_kv_cache_, d_block_tables_, d_slot_ids_, d_pos_ids_,
                                        d_rope_cos_, d_rope_sin_,
                                        M, l, L, cfg_.num_attention_heads, cfg_.head_dim,
                                        opts_.block_size, max_blocks_per_slot_, stream_);
        if (start_pos == 0) {
            kernels::mha_prefill_flash_bf16(d_qkv_, d_attn_out_, M, cfg_.num_attention_heads, cfg_.head_dim, stream_);
        } else {
            kernels::mha_decode_paged_bf16(d_qkv_, d_kv_cache_, d_block_tables_, d_slot_ids_, d_pos_ids_,
                                           d_attn_split_, d_attn_out_, M, l, L, cfg_.num_attention_heads, cfg_.head_dim,
                                           opts_.block_size, max_blocks_per_slot_, stream_);
        }
        kernels::bf16_linear(cublas_, d_attn_out_, dl.o_proj_w, nullptr, d_hidden_, M, H, H, true, stream_);

        // 2. MLP (Dense or MoE)
        kernels::rmsnorm_bf16(d_hidden_, dl.post_norm_w, d_norm_, M, H, cfg_.rms_norm_eps, stream_);
        if (!dl.is_moe) {
            kernels::bf16_linear(cublas_, d_norm_, dl.dense_gu_w, nullptr, d_mlp_gu_, M, 2 * I_dense, H, false, stream_);
            kernels::swiglu_packed_bf16(d_mlp_gu_, d_mlp_act_, M, I_dense, stream_);
            kernels::bf16_linear(cublas_, d_mlp_act_, dl.dense_down_w, nullptr, d_hidden_, M, H, I_dense, true, stream_);
        } else {
            // Shared experts -> add directly to d_hidden_
            kernels::bf16_linear(cublas_, d_norm_, dl.shared_gu_w, nullptr, d_mlp_gu_, M, 2 * SI, H, false, stream_);
            kernels::swiglu_packed_bf16(d_mlp_gu_, d_mlp_act_, M, SI, stream_);
            kernels::bf16_linear(cublas_, d_mlp_act_, dl.shared_down_w, nullptr, d_hidden_, M, H, SI, true, stream_);

            // Router + Top-6 softmax
            kernels::bf16_linear_f32out(cublas_, d_norm_, dl.gate_w, d_router_logits_, M, E, H, stream_);
            kernels::moe_top6_softmax(d_router_logits_, d_topk_idx_, d_topk_wt_, M, E, Kexp,
                                      cfg_.norm_topk_prob, cfg_.routed_scaling_factor, stream_);

            if (dl.moe_is_q8) {
                if (M <= max_small_M_) {
                    kernels::moe_routed_q8_bf16(d_norm_, dl.exp_gu_q8, dl.exp_gu_sc, dl.exp_down_q8, dl.exp_down_sc,
                                                d_topk_idx_, d_topk_wt_,
                                                d_moe_xq8_, d_moe_xsc_, d_moe_dec_act_, d_moe_aq8_, d_moe_asc_,
                                                d_moe_grp_meta_, d_moe_grp_wts_, d_moe_acc_f32_, d_hidden_,
                                                M, H, MI, E, Kexp, stream_);
                } else {
                    cudaMemcpyAsync(h_topk_idx.data(), d_topk_idx_, (size_t)M * Kexp * sizeof(int32_t), cudaMemcpyDeviceToHost, stream_);
                    cudaMemcpyAsync(h_topk_wt.data(), d_topk_wt_, (size_t)M * Kexp * sizeof(float), cudaMemcpyDeviceToHost, stream_);
                    cudaStreamSynchronize(stream_);
                    kernels::moe_routed_prefill_q8_bf16(cublas_, d_norm_, dl.exp_gu_q8, dl.exp_gu_sc, dl.exp_down_q8, dl.exp_down_sc,
                                                        h_topk_idx.data(), h_topk_wt.data(),
                                                        d_moe_pre_in_, d_moe_pre_gu_, d_moe_pre_act_, d_moe_pre_out_,
                                                        d_moe_dequant_w_, d_moe_perm_tok_, d_moe_perm_wt_, d_hidden_,
                                                        M, H, MI, E, Kexp, stream_);
                }
            } else if (M <= max_small_M_) {
                kernels::moe_routed_decode_bf16(d_norm_, dl.exp_gu_w, dl.exp_down_w,
                                                d_topk_idx_, d_topk_wt_, d_moe_dec_act_,
                                                d_moe_grp_meta_, d_moe_grp_wts_, d_moe_slot_out_, d_hidden_,
                                                M, H, MI, E, Kexp, stream_);
            } else {
                cudaMemcpyAsync(h_topk_idx.data(), d_topk_idx_, (size_t)M * Kexp * sizeof(int32_t), cudaMemcpyDeviceToHost, stream_);
                cudaMemcpyAsync(h_topk_wt.data(), d_topk_wt_, (size_t)M * Kexp * sizeof(float), cudaMemcpyDeviceToHost, stream_);
                cudaStreamSynchronize(stream_);
                kernels::moe_routed_prefill_bf16(cublas_, d_norm_, dl.exp_gu_w, dl.exp_down_w,
                                                 h_topk_idx.data(), h_topk_wt.data(),
                                                 d_moe_pre_in_, d_moe_pre_gu_, d_moe_pre_act_, d_moe_pre_out_,
                                                 d_moe_perm_tok_, d_moe_perm_wt_, d_hidden_,
                                                 M, H, MI, E, Kexp, stream_);
            }
        }
    }
}

// 100% CUDA-Graph-capturable decode / speculative-verify forward step for M in [1 .. max_small_M_].
// Reads d_token_ids_[0..M-1], d_slot_ids_[0..M-1], d_pos_ids_[0..M-1], d_block_tables_;
// Writes greedy next tokens into d_argmax_ids_[0..M-1] and copies async to h_argmax_pinned_[0..M-1].
void DsocrEngine::forward_step_small(int M, bool compute_logits) {
    const int H = cfg_.hidden_size;
    const int L = cfg_.num_hidden_layers;
    const int I_dense = cfg_.intermediate_size;
    const int MI = cfg_.moe_intermediate_size;
    const int SI = cfg_.shared_intermediate_size();
    const int E = cfg_.n_routed_experts;
    const int Kexp = cfg_.num_experts_per_tok;

    kernels::embed_lookup_bf16(d_token_ids_, weights_.embed_tokens, d_hidden_, M, H, stream_);

    for (int l = 0; l < L; ++l) {
        const auto& dl = weights_.layers[(size_t)l];

        kernels::rmsnorm_bf16(d_hidden_, dl.in_norm_w, d_norm_, M, H, cfg_.rms_norm_eps, stream_);
        kernels::bf16_linear(cublas_, d_norm_, dl.qkv_w, nullptr, d_qkv_, M, 3 * H, H, false, stream_);
        kernels::rope_and_write_kv_bf16(d_qkv_, d_kv_cache_, d_block_tables_, d_slot_ids_, d_pos_ids_,
                                        d_rope_cos_, d_rope_sin_,
                                        M, l, L, cfg_.num_attention_heads, cfg_.head_dim,
                                        opts_.block_size, max_blocks_per_slot_, stream_);
        kernels::mha_decode_paged_bf16(d_qkv_, d_kv_cache_, d_block_tables_, d_slot_ids_, d_pos_ids_,
                                       d_attn_split_, d_attn_out_, M, l, L, cfg_.num_attention_heads, cfg_.head_dim,
                                       opts_.block_size, max_blocks_per_slot_, stream_);
        kernels::bf16_linear(cublas_, d_attn_out_, dl.o_proj_w, nullptr, d_hidden_, M, H, H, true, stream_);

        kernels::rmsnorm_bf16(d_hidden_, dl.post_norm_w, d_norm_, M, H, cfg_.rms_norm_eps, stream_);
        if (!dl.is_moe) {
            kernels::bf16_linear(cublas_, d_norm_, dl.dense_gu_w, nullptr, d_mlp_gu_, M, 2 * I_dense, H, false, stream_);
            kernels::swiglu_packed_bf16(d_mlp_gu_, d_mlp_act_, M, I_dense, stream_);
            kernels::bf16_linear(cublas_, d_mlp_act_, dl.dense_down_w, nullptr, d_hidden_, M, H, I_dense, true, stream_);
        } else {
            kernels::bf16_linear(cublas_, d_norm_, dl.shared_gu_w, nullptr, d_mlp_gu_, M, 2 * SI, H, false, stream_);
            kernels::swiglu_packed_bf16(d_mlp_gu_, d_mlp_act_, M, SI, stream_);
            kernels::bf16_linear(cublas_, d_mlp_act_, dl.shared_down_w, nullptr, d_hidden_, M, H, SI, true, stream_);

            kernels::bf16_linear_f32out(cublas_, d_norm_, dl.gate_w, d_router_logits_, M, E, H, stream_);
            kernels::moe_top6_softmax(d_router_logits_, d_topk_idx_, d_topk_wt_, M, E, Kexp,
                                      cfg_.norm_topk_prob, cfg_.routed_scaling_factor, stream_);
            if (dl.moe_is_q8) {
                kernels::moe_routed_q8_bf16(d_norm_, dl.exp_gu_q8, dl.exp_gu_sc, dl.exp_down_q8, dl.exp_down_sc,
                                            d_topk_idx_, d_topk_wt_,
                                            d_moe_xq8_, d_moe_xsc_, d_moe_dec_act_, d_moe_aq8_, d_moe_asc_,
                                            d_moe_grp_meta_, d_moe_grp_wts_, d_moe_acc_f32_, d_hidden_,
                                            M, H, MI, E, Kexp, stream_);
            } else {
                kernels::moe_routed_decode_bf16(d_norm_, dl.exp_gu_w, dl.exp_down_w,
                                                d_topk_idx_, d_topk_wt_, d_moe_dec_act_,
                                                d_moe_grp_meta_, d_moe_grp_wts_, d_moe_slot_out_, d_hidden_,
                                                M, H, MI, E, Kexp, stream_);
            }
        }
    }

    if (compute_logits) {
        kernels::rmsnorm_bf16(d_hidden_, weights_.final_norm_w, d_norm_, M, H, cfg_.rms_norm_eps, stream_);
        kernels::bf16_linear_f32out(cublas_, d_norm_, weights_.lm_head_w, d_logits_, M, cfg_.vocab_size, H, stream_);
        kernels::argmax_f32(d_logits_, d_argmax_tmp_val_, d_argmax_tmp_idx_, d_argmax_ids_, M, cfg_.vocab_size, stream_);
        cudaMemcpyAsync(h_argmax_pinned_, d_argmax_ids_, (size_t)M * sizeof(int32_t), cudaMemcpyDeviceToHost, stream_);
    }
}

void DsocrEngine::launch_small_graph_or_eager(int M) {
    if (!opts_.use_cuda_graphs) {
        forward_step_small(M, true);
        return;
    }
    for (auto& g : graphs_) {
        if (g.M == M && g.exec) {
            cudaGraphLaunch(g.exec, stream_);
            return;
        }
    }
    // Capture graph for this M (inputs in d_token_ids_/d_slot_ids_/d_pos_ids_ are already valid!)
    // All M <= 16 use our pure-CUDA bf16_gemv_kernel (zero cuBLAS workspace) -> 100% CUDA Graph capturable!
    if (M > 16) {
        forward_step_small(M, true);
        return;
    }
    DecodeGraph dg;
    dg.M = M;
    cudaStreamBeginCapture(stream_, cudaStreamCaptureModeThreadLocal);
    forward_step_small(M, true);
    cudaError_t ce = cudaStreamEndCapture(stream_, &dg.graph);
    if (ce == cudaSuccess && dg.graph) {
        ce = cudaGraphInstantiate(&dg.exec, dg.graph, nullptr, nullptr, 0);
        if (ce == cudaSuccess && dg.exec) {
            graphs_.push_back(dg);
            cudaGraphLaunch(dg.exec, stream_);
            return;
        }
        cudaGraphDestroy(dg.graph);
    }
    // Fallback eager if capture fails
    forward_step_small(M, true);
}

bool DsocrEngine::generate(const GenerateRequest& req, GenerateResult& out, std::string& err) {
    std::lock_guard<std::mutex> lk(mu_);
    out = GenerateResult{};
    auto t_total0 = std::chrono::steady_clock::now();

    const int img_size = (req.image_size > 0) ? req.image_size : opts_.image_size;
    const int spec_k = (req.spec_k >= 0) ? req.spec_k : opts_.spec_k;
    const int slot = 0;
    free_slot_blocks(slot);

    // 1. Image preprocessing + DeepEncoder
    std::vector<int32_t> prompt_ids;
    std::vector<uint8_t> image_mask;
    if (req.image != nullptr) {
        auto t_p0 = std::chrono::steady_clock::now();
        std::vector<float> img_chw;
        if (req.preprocess) {
            RgbImage cleaned = preprocess_v2(*req.image);
            pad_and_normalize_chw(cleaned, img_size, img_chw);
        } else {
            pad_and_normalize_chw(*req.image, img_size, img_chw);
        }
        out.image_prep_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_p0).count();

        auto t_v0 = std::chrono::steady_clock::now();
        if (!run_deepencoder_gpu(vision_ws_, cublas_, cfg_, weights_, img_chw.data(), img_size, d_vis_embeds_, stream_, err)) {
            return false;
        }
        cudaStreamSynchronize(stream_);
        out.vision_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_v0).count();

        tok_.build_vision_prompt(req.prompt, cfg_.vision_tokens_for(img_size), prompt_ids, image_mask);
    } else {
        tok_.build_vision_prompt(req.prompt, 0, prompt_ids, image_mask);
    }

    const int prompt_len = (int)prompt_ids.size();
    if (prompt_len > max_prefill_M_) {
        err = "prompt_len exceeds max_prefill_M (" + std::to_string(prompt_len) + " > " + std::to_string(max_prefill_M_) + ")";
        return false;
    }
    if (!ensure_slot_capacity(slot, prompt_len + req.max_new_tokens)) {
        err = "insufficient KV cache blocks for request";
        free_slot_blocks(slot);
        return false;
    }
    out.prompt_tokens = prompt_len;

    // 2. Prefill
    auto t_pre0 = std::chrono::steady_clock::now();
    cudaMemcpyAsync(d_token_ids_, prompt_ids.data(), (size_t)prompt_len * sizeof(int32_t), cudaMemcpyHostToDevice, stream_);
    kernels::embed_lookup_bf16(d_token_ids_, weights_.embed_tokens, d_hidden_, prompt_len, cfg_.hidden_size, stream_);
    if (req.image != nullptr) {
        cudaMemcpyAsync(d_image_mask_, image_mask.data(), (size_t)prompt_len, cudaMemcpyHostToDevice, stream_);
        kernels::scatter_vision_embeds_bf16(d_vis_embeds_, d_image_mask_, d_hidden_, prompt_len, cfg_.hidden_size, stream_);
    }

    forward_layers_prefill(prompt_len, slot, 0);

    // Compute first token logits from the last prompt position
    const __nv_bfloat16* d_last_h = d_hidden_ + (size_t)(prompt_len - 1) * cfg_.hidden_size;
    kernels::rmsnorm_bf16(d_last_h, weights_.final_norm_w, d_norm_, 1, cfg_.hidden_size, cfg_.rms_norm_eps, stream_);
    kernels::bf16_linear_f32out(cublas_, d_norm_, weights_.lm_head_w, d_logits_, 1, cfg_.vocab_size, cfg_.hidden_size, stream_);
    kernels::argmax_f32(d_logits_, d_argmax_tmp_val_, d_argmax_tmp_idx_, d_argmax_ids_, 1, cfg_.vocab_size, stream_);
    cudaMemcpyAsync(h_argmax_pinned_, d_argmax_ids_, sizeof(int32_t), cudaMemcpyDeviceToHost, stream_);
    cudaStreamSynchronize(stream_);
    out.prefill_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_pre0).count();

    int32_t next_tok = h_argmax_pinned_[0];
    int cur_pos = prompt_len;

    DsocrDrafter drafter(tok_.digit0());
    drafter.attach_prior(&svg_prior_);
    drafter.attach_vocab(&drafter_vocab_);

    auto emit = [&](int32_t tid) -> bool {
        if (tid == tok_.eos_id()) {
            out.hit_eos = true;
            return false;
        }
        out.token_ids.push_back(tid);
        if (req.on_token) {
            std::string piece = tok_.decode_token(tid, true);
            if (!piece.empty()) req.on_token(piece);
        }
        return (int)out.token_ids.size() < req.max_new_tokens && (cur_pos + 1) < opts_.max_seq_len;
    };

    // 3. Decode loop with CUDA Graphs + lossless DsocrDrafter speculative verify!
    auto t_dec0 = std::chrono::steady_clock::now();
    if (emit(next_tok)) {
        drafter.append(next_tok);

        int32_t h_in_toks[16];
        int32_t h_in_slots[16];
        int32_t h_in_pos[16];
        int32_t draft_toks[16];

        while ((int)out.token_ids.size() < req.max_new_tokens && cur_pos < opts_.max_seq_len - 1) {
            int rem_budget = std::min(req.max_new_tokens - (int)out.token_ids.size(),
                                      opts_.max_seq_len - 1 - cur_pos);
            int max_draft = std::min({spec_k, rem_budget - 1, max_small_M_ - 1, 7});
            int n_draft = (max_draft > 0) ? drafter.propose(max_draft, draft_toks) : 0;

            int M = 1 + n_draft;
            if (!ensure_slot_capacity(slot, cur_pos + M)) break;

            h_in_toks[0] = next_tok;
            h_in_slots[0] = slot;
            h_in_pos[0] = cur_pos;
            for (int k = 0; k < n_draft; ++k) {
                h_in_toks[1 + k] = draft_toks[k];
                h_in_slots[1 + k] = slot;
                h_in_pos[1 + k] = cur_pos + 1 + k;
            }

            cudaMemcpyAsync(d_token_ids_, h_in_toks, (size_t)M * sizeof(int32_t), cudaMemcpyHostToDevice, stream_);
            cudaMemcpyAsync(d_slot_ids_, h_in_slots, (size_t)M * sizeof(int32_t), cudaMemcpyHostToDevice, stream_);
            cudaMemcpyAsync(d_pos_ids_, h_in_pos, (size_t)M * sizeof(int32_t), cudaMemcpyHostToDevice, stream_);

            launch_small_graph_or_eager(M);
            cudaStreamSynchronize(stream_);
            ++out.decode_steps;

            // Exact greedy verification:
            //   h_argmax_pinned_[0] is target model's prediction after h_in_toks[0] (should match draft_toks[0])
            //   h_argmax_pinned_[k] is target model's prediction after draft_toks[k-1]
            int accepted = 0;
            for (int k = 0; k < n_draft; ++k) {
                if (h_argmax_pinned_[k] == draft_toks[k]) ++accepted;
                else break;
            }
            if (n_draft > 0) {
                drafter.observe(n_draft, accepted);
                out.draft_proposed += n_draft;
                out.draft_accepted += accepted;
            }

            // Emit all accepted draft tokens + 1 bonus token from target model at index `accepted`!
            bool keep_going = true;
            for (int k = 0; k < accepted; ++k) {
                ++cur_pos;
                drafter.append(draft_toks[k]);
                if (!emit(draft_toks[k])) { keep_going = false; break; }
            }
            if (!keep_going) break;

            int32_t bonus = h_argmax_pinned_[accepted];
            ++cur_pos;
            next_tok = bonus;
            drafter.append(bonus);
            if (!emit(bonus)) break;
        }
    }

    out.decode_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_dec0).count();
    out.completion_tokens = (int)out.token_ids.size();
    out.text = tok_.decode(out.token_ids, true);
    out.total_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_total0).count();

    free_slot_blocks(slot);
    return true;
}

bool DsocrEngine::generate_batch(std::vector<BatchItem>& items, std::string& err) {
    if (items.empty()) return true;
    if (items.size() == 1) {
        return generate(items[0].req, items[0].res, err);
    }

    std::lock_guard<std::mutex> lk(mu_);
    const int B = (int)items.size();
    if (B > opts_.max_batch) {
        err = "batch size exceeds opts.max_batch (" + std::to_string(B) + " > " + std::to_string(opts_.max_batch) + ")";
        return false;
    }

    auto t_batch0 = std::chrono::steady_clock::now();
    for (int s = 0; s < B; ++s) {
        free_slot_blocks(s);
        items[(size_t)s].res = GenerateResult{};
    }

    struct SlotState {
        int cur_pos = 0;
        int32_t next_tok = 0;
        bool active = false;
    };
    std::vector<SlotState> states((size_t)B);

    // 0. Parallel CPU image resize/pad across all B items so GPU doesn't wait on serial CPU work!
    std::vector<std::vector<float>> batch_imgs((size_t)B);
    {
        std::vector<std::thread> workers;
        workers.reserve((size_t)B);
        for (int s = 0; s < B; ++s) {
            if (items[(size_t)s].req.image == nullptr) continue;
            workers.emplace_back([&, s]() {
                auto& req = items[(size_t)s].req;
                auto& res = items[(size_t)s].res;
                const int img_size = (req.image_size > 0) ? req.image_size : opts_.image_size;
                auto tp0 = std::chrono::steady_clock::now();
                if (req.preprocess) {
                    RgbImage cleaned = preprocess_v2(*req.image);
                    pad_and_normalize_chw(cleaned, img_size, batch_imgs[(size_t)s]);
                } else {
                    pad_and_normalize_chw(*req.image, img_size, batch_imgs[(size_t)s]);
                }
                res.image_prep_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tp0).count();
            });
        }
        for (auto& t : workers) t.join();
    }

    // 1. Prefill each request into its own paged KV slot
    for (int s = 0; s < B; ++s) {
        auto& req = items[(size_t)s].req;
        auto& res = items[(size_t)s].res;
        const int img_size = (req.image_size > 0) ? req.image_size : opts_.image_size;

        std::vector<int32_t> prompt_ids;
        std::vector<uint8_t> image_mask;
        if (req.image != nullptr) {
            auto tv0 = std::chrono::steady_clock::now();
            if (!run_deepencoder_gpu(vision_ws_, cublas_, cfg_, weights_, batch_imgs[(size_t)s].data(), img_size, d_vis_embeds_, stream_, err)) {
                for (int k = 0; k < B; ++k) free_slot_blocks(k);
                return false;
            }
            cudaStreamSynchronize(stream_);
            res.vision_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tv0).count();

            tok_.build_vision_prompt(req.prompt, cfg_.vision_tokens_for(img_size), prompt_ids, image_mask);
        } else {
            tok_.build_vision_prompt(req.prompt, 0, prompt_ids, image_mask);
        }

        const int plen = (int)prompt_ids.size();
        if (!ensure_slot_capacity(s, plen + 1)) {
            err = "KV pool exhausted during batch prefill at slot " + std::to_string(s);
            for (int k = 0; k < B; ++k) free_slot_blocks(k);
            return false;
        }
        res.prompt_tokens = plen;

        auto tpre0 = std::chrono::steady_clock::now();
        cudaMemcpyAsync(d_token_ids_, prompt_ids.data(), (size_t)plen * sizeof(int32_t), cudaMemcpyHostToDevice, stream_);
        kernels::embed_lookup_bf16(d_token_ids_, weights_.embed_tokens, d_hidden_, plen, cfg_.hidden_size, stream_);
        if (req.image != nullptr) {
            cudaMemcpyAsync(d_image_mask_, image_mask.data(), (size_t)plen, cudaMemcpyHostToDevice, stream_);
            kernels::scatter_vision_embeds_bf16(d_vis_embeds_, d_image_mask_, d_hidden_, plen, cfg_.hidden_size, stream_);
        }
        forward_layers_prefill(plen, s, 0);

        const __nv_bfloat16* d_last_h = d_hidden_ + (size_t)(plen - 1) * cfg_.hidden_size;
        kernels::rmsnorm_bf16(d_last_h, weights_.final_norm_w, d_norm_, 1, cfg_.hidden_size, cfg_.rms_norm_eps, stream_);
        kernels::bf16_linear_f32out(cublas_, d_norm_, weights_.lm_head_w, d_logits_, 1, cfg_.vocab_size, cfg_.hidden_size, stream_);
        kernels::argmax_f32(d_logits_, d_argmax_tmp_val_, d_argmax_tmp_idx_, d_argmax_ids_, 1, cfg_.vocab_size, stream_);
        cudaMemcpyAsync(h_argmax_pinned_, d_argmax_ids_, sizeof(int32_t), cudaMemcpyDeviceToHost, stream_);
        cudaStreamSynchronize(stream_);
        res.prefill_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tpre0).count();

        int32_t tok0 = h_argmax_pinned_[0];
        if (tok0 == tok_.eos_id()) {
            res.hit_eos = true;
            states[(size_t)s].active = false;
            free_slot_blocks(s);
        } else {
            res.token_ids.push_back(tok0);
            if (req.on_token) {
                std::string piece = tok_.decode_token(tok0, true);
                if (!piece.empty()) req.on_token(piece);
            }
            states[(size_t)s].cur_pos = plen;
            states[(size_t)s].next_tok = tok0;
            states[(size_t)s].active = ((int)res.token_ids.size() < req.max_new_tokens);
            if (!states[(size_t)s].active) free_slot_blocks(s);
        }
    }

    // 2. Lockstep GPU-batched decode across all active slots (frees KV blocks as soon as each slot finishes!)
    auto t_dec0 = std::chrono::steady_clock::now();
    std::vector<int32_t> active_slots;
    std::vector<int32_t> h_toks((size_t)B), h_slots((size_t)B), h_pos((size_t)B);

    while (true) {
        active_slots.clear();
        for (int s = 0; s < B; ++s) {
            if (!states[(size_t)s].active) continue;
            if (!ensure_slot_capacity(s, states[(size_t)s].cur_pos + 1)) {
                states[(size_t)s].active = false;
                free_slot_blocks(s);
                continue;
            }
            int idx = (int)active_slots.size();
            active_slots.push_back(s);
            h_toks[(size_t)idx] = states[(size_t)s].next_tok;
            h_slots[(size_t)idx] = s;
            h_pos[(size_t)idx] = states[(size_t)s].cur_pos;
        }
        int M = (int)active_slots.size();
        if (M == 0) break;

        cudaMemcpyAsync(d_token_ids_, h_toks.data(), (size_t)M * sizeof(int32_t), cudaMemcpyHostToDevice, stream_);
        cudaMemcpyAsync(d_slot_ids_, h_slots.data(), (size_t)M * sizeof(int32_t), cudaMemcpyHostToDevice, stream_);
        cudaMemcpyAsync(d_pos_ids_, h_pos.data(), (size_t)M * sizeof(int32_t), cudaMemcpyHostToDevice, stream_);

        launch_small_graph_or_eager(M);
        cudaStreamSynchronize(stream_);

        for (int i = 0; i < M; ++i) {
            int s = active_slots[(size_t)i];
            int32_t nxt = h_argmax_pinned_[i];
            auto& req = items[(size_t)s].req;
            auto& res = items[(size_t)s].res;
            ++res.decode_steps;
            ++states[(size_t)s].cur_pos;

            if (nxt == tok_.eos_id()) {
                res.hit_eos = true;
                states[(size_t)s].active = false;
                free_slot_blocks(s);
            } else {
                res.token_ids.push_back(nxt);
                if (req.on_token) {
                    std::string piece = tok_.decode_token(nxt, true);
                    if (!piece.empty()) req.on_token(piece);
                }
                states[(size_t)s].next_tok = nxt;
                if ((int)res.token_ids.size() >= req.max_new_tokens ||
                    states[(size_t)s].cur_pos >= opts_.max_seq_len - 1) {
                    states[(size_t)s].active = false;
                    free_slot_blocks(s);
                }
            }
        }
    }

    double batch_dec_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_dec0).count();
    double batch_tot_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_batch0).count();
    for (int s = 0; s < B; ++s) {
        free_slot_blocks(s);
        auto& res = items[(size_t)s].res;
        res.decode_ms = batch_dec_ms;
        res.total_ms = batch_tot_ms;
        res.completion_tokens = (int)res.token_ids.size();
        res.text = tok_.decode(res.token_ids, true);
    }
    return true;
}

bool DsocrEngine::warmup(std::string& err) {
    std::lock_guard<std::mutex> lk(mu_);
    if (sleeping_) { err = "cannot warmup while sleeping"; return false; }
    auto t0 = std::chrono::steady_clock::now();
    // 1. Warm DeepEncoder + cuBLAS JIT for default image_size
    std::vector<float> blank((size_t)3 * opts_.image_size * opts_.image_size, 1.0f);
    if (!run_deepencoder_gpu(vision_ws_, cublas_, cfg_, weights_, blank.data(), opts_.image_size, d_vis_embeds_, stream_, err)) {
        return false;
    }
    // 2. Warm prefill + capture CUDA Graphs M=1..min(8, max_small_M_)
    const int slot = 0;
    free_slot_blocks(slot);
    if (!ensure_slot_capacity(slot, 64)) { err = "warmup kv"; return false; }
    std::vector<int32_t> dummy_ids(32, tok_.bos_id());
    cudaMemcpyAsync(d_token_ids_, dummy_ids.data(), 32 * sizeof(int32_t), cudaMemcpyHostToDevice, stream_);
    kernels::embed_lookup_bf16(d_token_ids_, weights_.embed_tokens, d_hidden_, 32, cfg_.hidden_size, stream_);
    forward_layers_prefill(32, slot, 0);

    int max_g = std::min(8, max_small_M_);
    std::vector<int32_t> h_t((size_t)max_g, tok_.bos_id()), h_s((size_t)max_g, slot), h_p((size_t)max_g);
    for (int i = 0; i < max_g; ++i) h_p[(size_t)i] = 32 + i;
    cudaMemcpyAsync(d_token_ids_, h_t.data(), (size_t)max_g * 4, cudaMemcpyHostToDevice, stream_);
    cudaMemcpyAsync(d_slot_ids_, h_s.data(), (size_t)max_g * 4, cudaMemcpyHostToDevice, stream_);
    cudaMemcpyAsync(d_pos_ids_, h_p.data(), (size_t)max_g * 4, cudaMemcpyHostToDevice, stream_);
    for (int m = 1; m <= max_g; ++m) {
        launch_small_graph_or_eager(m);
    }
    cudaStreamSynchronize(stream_);
    free_slot_blocks(slot);

    if (opts_.verbose) {
        double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        size_t free_b = 0, tot_b = 0;
        cudaMemGetInfo(&free_b, &tot_b);
        std::fprintf(stderr, "[strata-dsocr] Warmup done in %.0f ms (graphs M=1..%d) | VRAM used: %.2f / %.2f GiB\n",
                     ms, max_g,
                     (double)(tot_b - free_b) / (1024.0 * 1024.0 * 1024.0),
                     (double)tot_b / (1024.0 * 1024.0 * 1024.0));
    }
    return true;
}

bool DsocrEngine::sleep_level1(std::string& err) {
    std::lock_guard<std::mutex> lk(mu_);
    if (sleeping_) return true;
    cudaStreamSynchronize(stream_);
    free_runtime_buffers();
    if (!weights_.sleep_to_host(err)) return false;
    sleeping_ = true;
    size_t free_b = 0, tot_b = 0;
    cudaMemGetInfo(&free_b, &tot_b);
    if (opts_.verbose) {
        std::fprintf(stderr, "[strata-dsocr] /sleep?level=1 complete | VRAM used: %.2f / %.2f GiB\n",
                     (double)(tot_b - free_b) / (1024.0 * 1024.0 * 1024.0),
                     (double)tot_b / (1024.0 * 1024.0 * 1024.0));
    }
    return true;
}

bool DsocrEngine::wake_up(std::string& err) {
    std::lock_guard<std::mutex> lk(mu_);
    if (!sleeping_) return true;
    auto t0 = std::chrono::steady_clock::now();
    if (!weights_.wake_from_host(err)) return false;
    if (!alloc_runtime_buffers(err)) return false;
    sleeping_ = false;
    double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    if (opts_.verbose) {
        size_t free_b = 0, tot_b = 0;
        cudaMemGetInfo(&free_b, &tot_b);
        std::fprintf(stderr, "[strata-dsocr] /wake_up complete in %.0f ms | VRAM used: %.2f / %.2f GiB\n",
                     ms,
                     (double)(tot_b - free_b) / (1024.0 * 1024.0 * 1024.0),
                     (double)tot_b / (1024.0 * 1024.0 * 1024.0));
    }
    return true;
}

bool DsocrEngine::cb_prefill_slot(int slot_id, const GenerateRequest& req, const std::vector<float>* precomputed_chw,
                                  GenerateResult& res, ActiveSlot& st, std::string& err) {
    std::lock_guard<std::mutex> lk(mu_);
    if (sleeping_) { err = "engine is sleeping"; return false; }
    res = GenerateResult{};
    st.slot_id = slot_id;
    st.active = false;
    st.drafter.reset();
    st.drafter.attach_prior(&svg_prior_);
    st.drafter.attach_vocab(&drafter_vocab_);
    free_slot_blocks(slot_id);

    const int img_size = (req.image_size > 0) ? req.image_size : opts_.image_size;
    std::vector<int32_t> prompt_ids;
    std::vector<uint8_t> image_mask;
    if (req.image != nullptr || precomputed_chw != nullptr) {
        std::vector<float> local_chw;
        const float* chw_ptr = nullptr;
        if (precomputed_chw != nullptr) {
            chw_ptr = precomputed_chw->data();
        } else {
            auto tp0 = std::chrono::steady_clock::now();
            if (req.preprocess) {
                RgbImage cleaned = preprocess_v2(*req.image);
                pad_and_normalize_chw(cleaned, img_size, local_chw);
            } else {
                pad_and_normalize_chw(*req.image, img_size, local_chw);
            }
            res.image_prep_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tp0).count();
            chw_ptr = local_chw.data();
        }

        auto tv0 = std::chrono::steady_clock::now();
        if (!run_deepencoder_gpu(vision_ws_, cublas_, cfg_, weights_, chw_ptr, img_size, d_vis_embeds_, stream_, err)) {
            return false;
        }
        cudaStreamSynchronize(stream_);
        res.vision_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tv0).count();
        tok_.build_vision_prompt(req.prompt, cfg_.vision_tokens_for(img_size), prompt_ids, image_mask);
    } else {
        tok_.build_vision_prompt(req.prompt, 0, prompt_ids, image_mask);
    }

    const int plen = (int)prompt_ids.size();
    if (plen > max_prefill_M_) { err = "prompt exceeds max_prefill_M"; return false; }
    if (!ensure_slot_capacity(slot_id, plen + 1)) { err = "KV pool exhausted"; free_slot_blocks(slot_id); return false; }
    res.prompt_tokens = plen;

    auto tpre0 = std::chrono::steady_clock::now();
    cudaMemcpyAsync(d_token_ids_, prompt_ids.data(), (size_t)plen * 4, cudaMemcpyHostToDevice, stream_);
    kernels::embed_lookup_bf16(d_token_ids_, weights_.embed_tokens, d_hidden_, plen, cfg_.hidden_size, stream_);
    if (req.image != nullptr || precomputed_chw != nullptr) {
        cudaMemcpyAsync(d_image_mask_, image_mask.data(), (size_t)plen, cudaMemcpyHostToDevice, stream_);
        kernels::scatter_vision_embeds_bf16(d_vis_embeds_, d_image_mask_, d_hidden_, plen, cfg_.hidden_size, stream_);
    }
    forward_layers_prefill(plen, slot_id, 0);

    const __nv_bfloat16* d_last_h = d_hidden_ + (size_t)(plen - 1) * cfg_.hidden_size;
    kernels::rmsnorm_bf16(d_last_h, weights_.final_norm_w, d_norm_, 1, cfg_.hidden_size, cfg_.rms_norm_eps, stream_);
    kernels::bf16_linear_f32out(cublas_, d_norm_, weights_.lm_head_w, d_logits_, 1, cfg_.vocab_size, cfg_.hidden_size, stream_);
    kernels::argmax_f32(d_logits_, d_argmax_tmp_val_, d_argmax_tmp_idx_, d_argmax_ids_, 1, cfg_.vocab_size, stream_);
    cudaMemcpyAsync(h_argmax_pinned_, d_argmax_ids_, 4, cudaMemcpyDeviceToHost, stream_);
    cudaStreamSynchronize(stream_);
    res.prefill_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tpre0).count();

    int32_t tok0 = h_argmax_pinned_[0];
    if (tok0 == tok_.eos_id()) {
        res.hit_eos = true;
        free_slot_blocks(slot_id);
        return true;
    }
    res.token_ids.push_back(tok0);
    if (req.on_token) {
        std::string piece = tok_.decode_token(tok0, true);
        if (!piece.empty()) req.on_token(piece);
    }
    st.drafter.append(tok0);
    st.cur_pos = plen;
    st.next_tok = tok0;
    st.active = ((int)res.token_ids.size() < req.max_new_tokens && plen < opts_.max_seq_len - 1);
    if (!st.active) free_slot_blocks(slot_id);
    return true;
}

bool DsocrEngine::cb_step_single_spec(ActiveSlot& st, const GenerateRequest& req, GenerateResult& res) {
    std::lock_guard<std::mutex> lk(mu_);
    if (!st.active) return false;
    const int spec_k = (req.spec_k >= 0) ? req.spec_k : opts_.spec_k;
    int rem_budget = std::min(req.max_new_tokens - (int)res.token_ids.size(),
                              opts_.max_seq_len - 1 - st.cur_pos);
    int max_draft = std::min({spec_k, rem_budget - 1, max_small_M_ - 1, 7});
    int32_t draft_toks[16];
    int n_draft = (max_draft > 0) ? st.drafter.propose(max_draft, draft_toks) : 0;
    int M = 1 + n_draft;
    if (!ensure_slot_capacity(st.slot_id, st.cur_pos + M)) {
        st.active = false;
        free_slot_blocks(st.slot_id);
        return false;
    }

    int32_t h_t[16], h_s[16], h_p[16];
    h_t[0] = st.next_tok; h_s[0] = st.slot_id; h_p[0] = st.cur_pos;
    for (int k = 0; k < n_draft; ++k) {
        h_t[1 + k] = draft_toks[k];
        h_s[1 + k] = st.slot_id;
        h_p[1 + k] = st.cur_pos + 1 + k;
    }
    cudaMemcpyAsync(d_token_ids_, h_t, (size_t)M * 4, cudaMemcpyHostToDevice, stream_);
    cudaMemcpyAsync(d_slot_ids_, h_s, (size_t)M * 4, cudaMemcpyHostToDevice, stream_);
    cudaMemcpyAsync(d_pos_ids_, h_p, (size_t)M * 4, cudaMemcpyHostToDevice, stream_);

    launch_small_graph_or_eager(M);
    cudaStreamSynchronize(stream_);
    ++res.decode_steps;

    int accepted = 0;
    for (int k = 0; k < n_draft; ++k) {
        if (h_argmax_pinned_[k] == draft_toks[k]) ++accepted;
        else break;
    }
    if (n_draft > 0) {
        st.drafter.observe(n_draft, accepted);
        res.draft_proposed += n_draft;
        res.draft_accepted += accepted;
    }

    auto emit = [&](int32_t tid) -> bool {
        if (tid == tok_.eos_id()) { res.hit_eos = true; return false; }
        res.token_ids.push_back(tid);
        if (req.on_token) {
            std::string piece = tok_.decode_token(tid, true);
            if (!piece.empty()) req.on_token(piece);
        }
        return (int)res.token_ids.size() < req.max_new_tokens && (st.cur_pos + 1) < opts_.max_seq_len;
    };

    for (int k = 0; k < accepted; ++k) {
        ++st.cur_pos;
        st.drafter.append(draft_toks[k]);
        if (!emit(draft_toks[k])) {
            st.active = false;
            free_slot_blocks(st.slot_id);
            return false;
        }
    }
    int32_t bonus = h_argmax_pinned_[accepted];
    ++st.cur_pos;
    st.next_tok = bonus;
    st.drafter.append(bonus);
    if (!emit(bonus)) {
        st.active = false;
        free_slot_blocks(st.slot_id);
        return false;
    }
    return true;
}

bool DsocrEngine::cb_step_batch(std::vector<ActiveSlot*>& slots,
                                std::vector<const GenerateRequest*>& reqs,
                                std::vector<GenerateResult*>& ress) {
    std::lock_guard<std::mutex> lk(mu_);
    int M = (int)slots.size();
    if (M == 0) return false;
    int32_t h_t[32], h_s[32], h_p[32];
    int valid_m = 0;
    int map_idx[32];
    for (int i = 0; i < M; ++i) {
        if (!slots[(size_t)i]->active) continue;
        if (!ensure_slot_capacity(slots[(size_t)i]->slot_id, slots[(size_t)i]->cur_pos + 1)) {
            slots[(size_t)i]->active = false;
            free_slot_blocks(slots[(size_t)i]->slot_id);
            continue;
        }
        h_t[valid_m] = slots[(size_t)i]->next_tok;
        h_s[valid_m] = slots[(size_t)i]->slot_id;
        h_p[valid_m] = slots[(size_t)i]->cur_pos;
        map_idx[valid_m] = i;
        ++valid_m;
    }
    if (valid_m == 0) return false;

    cudaMemcpyAsync(d_token_ids_, h_t, (size_t)valid_m * 4, cudaMemcpyHostToDevice, stream_);
    cudaMemcpyAsync(d_slot_ids_, h_s, (size_t)valid_m * 4, cudaMemcpyHostToDevice, stream_);
    cudaMemcpyAsync(d_pos_ids_, h_p, (size_t)valid_m * 4, cudaMemcpyHostToDevice, stream_);

    launch_small_graph_or_eager(valid_m);
    cudaStreamSynchronize(stream_);

    for (int j = 0; j < valid_m; ++j) {
        int i = map_idx[j];
        ActiveSlot& st = *slots[(size_t)i];
        const GenerateRequest& req = *reqs[(size_t)i];
        GenerateResult& res = *ress[(size_t)i];
        int32_t nxt = h_argmax_pinned_[j];
        ++res.decode_steps;
        ++st.cur_pos;
        if (nxt == tok_.eos_id()) {
            res.hit_eos = true;
            st.active = false;
            free_slot_blocks(st.slot_id);
        } else {
            res.token_ids.push_back(nxt);
            if (req.on_token) {
                std::string piece = tok_.decode_token(nxt, true);
                if (!piece.empty()) req.on_token(piece);
            }
            st.drafter.append(nxt);
            st.next_tok = nxt;
            if ((int)res.token_ids.size() >= req.max_new_tokens || st.cur_pos >= opts_.max_seq_len - 1) {
                st.active = false;
                free_slot_blocks(st.slot_id);
            }
        }
    }
    return true;
}

void DsocrEngine::cb_release_slot(int slot_id) {
    std::lock_guard<std::mutex> lk(mu_);
    free_slot_blocks(slot_id);
}

bool DsocrEngine::verify_against_dump(const std::string& dump_dir, int max_new_tokens, std::string& err) {
    std::lock_guard<std::mutex> lk(mu_);
    std::vector<float> img_chw;
    std::vector<int32_t> prompt_ids;
    std::vector<uint8_t> image_mask;
    if (!read_bin(dump_dir + "/image_chw.bin", img_chw)) { err = "missing image_chw.bin"; return false; }
    if (!read_bin(dump_dir + "/prompt_ids.bin", prompt_ids)) { err = "missing prompt_ids.bin"; return false; }
    if (!read_bin(dump_dir + "/image_mask.bin", image_mask)) { err = "missing image_mask.bin"; return false; }

    int img_size = (int)std::lround(std::sqrt((double)img_chw.size() / 3.0));
    int G = cfg_.vision_grid_for(img_size);
    int patches = G * G;
    int vis_toks = cfg_.vision_tokens_for(img_size);

    __nv_bfloat16 *d_sam = nullptr, *d_clip = nullptr;
    cudaMalloc(&d_sam, (size_t)1024 * patches * 2);
    cudaMalloc(&d_clip, (size_t)(patches + 1) * 1024 * 2);

    if (!run_deepencoder_gpu(vision_ws_, cublas_, cfg_, weights_, img_chw.data(), img_size, d_vis_embeds_, stream_, err, d_sam, d_clip)) {
        cudaFree(d_sam); cudaFree(d_clip);
        return false;
    }
    cudaStreamSynchronize(stream_);

    auto dump_bf16_as_f32 = [&](const __nv_bfloat16* d_p, size_t n, const std::string& fn) {
        std::vector<uint16_t> h_bf(n);
        cudaMemcpy(h_bf.data(), d_p, n * 2, cudaMemcpyDeviceToHost);
        std::vector<float> h_f(n);
        for (size_t i = 0; i < n; ++i) {
            uint32_t u = (uint32_t)h_bf[i] << 16;
            std::memcpy(&h_f[i], &u, 4);
        }
        write_bin(dump_dir + "/" + fn, h_f.data(), n);
    };
    dump_bf16_as_f32(d_sam, (size_t)1024 * patches, "strata_sam_out.bin");
    dump_bf16_as_f32(d_clip, (size_t)(patches + 1) * 1024, "strata_clip_out.bin");
    dump_bf16_as_f32(d_vis_embeds_, (size_t)vis_toks * cfg_.hidden_size, "strata_vis_embeds.bin");
    cudaFree(d_sam);
    cudaFree(d_clip);

    // Run prefill + first max_new_tokens greedy steps
    const int slot = 0;
    const int plen = (int)prompt_ids.size();
    free_slot_blocks(slot);
    if (!ensure_slot_capacity(slot, plen + max_new_tokens + 16)) { err = "kv capacity"; return false; }

    cudaMemcpyAsync(d_token_ids_, prompt_ids.data(), (size_t)plen * 4, cudaMemcpyHostToDevice, stream_);
    kernels::embed_lookup_bf16(d_token_ids_, weights_.embed_tokens, d_hidden_, plen, cfg_.hidden_size, stream_);
    cudaMemcpyAsync(d_image_mask_, image_mask.data(), (size_t)plen, cudaMemcpyHostToDevice, stream_);
    kernels::scatter_vision_embeds_bf16(d_vis_embeds_, d_image_mask_, d_hidden_, plen, cfg_.hidden_size, stream_);

    forward_layers_prefill(plen, slot, 0);

    const __nv_bfloat16* d_last_h = d_hidden_ + (size_t)(plen - 1) * cfg_.hidden_size;
    kernels::rmsnorm_bf16(d_last_h, weights_.final_norm_w, d_norm_, 1, cfg_.hidden_size, cfg_.rms_norm_eps, stream_);
    kernels::bf16_linear_f32out(cublas_, d_norm_, weights_.lm_head_w, d_logits_, 1, cfg_.vocab_size, cfg_.hidden_size, stream_);
    kernels::argmax_f32(d_logits_, d_argmax_tmp_val_, d_argmax_tmp_idx_, d_argmax_ids_, 1, cfg_.vocab_size, stream_);
    cudaMemcpyAsync(h_argmax_pinned_, d_argmax_ids_, 4, cudaMemcpyDeviceToHost, stream_);
    cudaStreamSynchronize(stream_);

    std::vector<float> h_logits((size_t)cfg_.vocab_size);
    cudaMemcpy(h_logits.data(), d_logits_, (size_t)cfg_.vocab_size * 4, cudaMemcpyDeviceToHost);
    write_bin(dump_dir + "/strata_prefill_logits.bin", h_logits.data(), h_logits.size());

    std::vector<int32_t> gen;
    int32_t cur = h_argmax_pinned_[0];
    gen.push_back(cur);
    int pos = plen;
    for (int step = 1; step < max_new_tokens && cur != tok_.eos_id(); ++step) {
        int32_t s_id = slot;
        cudaMemcpyAsync(d_token_ids_, &cur, 4, cudaMemcpyHostToDevice, stream_);
        cudaMemcpyAsync(d_slot_ids_, &s_id, 4, cudaMemcpyHostToDevice, stream_);
        cudaMemcpyAsync(d_pos_ids_, &pos, 4, cudaMemcpyHostToDevice, stream_);
        forward_step_small(1, true);
        cudaStreamSynchronize(stream_);
        cur = h_argmax_pinned_[0];
        gen.push_back(cur);
        ++pos;
    }
    write_bin(dump_dir + "/strata_gen_ids.bin", gen.data(), gen.size());
    free_slot_blocks(slot);
    std::fprintf(stderr, "[strata-dsocr] Verify dumps written to %s (%zu gen tokens)\n", dump_dir.c_str(), gen.size());
    return true;
}

}  // namespace strata::dsocr
