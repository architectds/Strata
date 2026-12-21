// engine/src/dsocr/dsocr_config.hpp - Model configuration for DeepseekOCRForCausalLM (baidu/Unlimited-SVG & deepseek-ai/DeepSeek-OCR).
#pragma once

#include <cstdint>
#include <fstream>
#include <sstream>
#include <string>

namespace strata::dsocr {

struct DsocrConfig {
    // Language model (DeepseekV2ForCausalLM with use_mla = false)
    int vocab_size = 129280;
    int hidden_size = 1280;
    int num_hidden_layers = 12;
    int num_attention_heads = 10;
    int num_key_value_heads = 10;
    int head_dim = 128;
    int intermediate_size = 6848;      // Layer 0 dense FFN
    int moe_intermediate_size = 896;   // Layers 1..11 routed expert FFN
    int first_k_dense_replace = 1;
    int moe_layer_freq = 1;
    int n_routed_experts = 64;
    int n_shared_experts = 2;          // Shared expert FFN = 2 * 896 = 1792
    int num_experts_per_tok = 6;
    bool norm_topk_prob = false;
    float routed_scaling_factor = 1.0f;
    float rms_norm_eps = 1e-6f;
    float rope_theta = 10000.0f;
    int max_position_embeddings = 32768;
    int bos_token_id = 0;
    int eos_token_id = 1;
    int image_token_id = 128815;
    bool use_mla = false;

    // Vision model: DeepEncoder (SAM ViT-B + CLIP-L-14-224 + Linear Projector)
    int sam_embed_dim = 768;
    int sam_depth = 12;
    int sam_num_heads = 12;
    int sam_mlp_dim = 3072;
    int sam_patch_size = 16;
    int sam_window_size = 14;
    int sam_out_chans = 256;
    int sam_base_grid = 64;            // pos_embed is [1, 64, 64, 768] (for 1024px)
    float sam_ln_eps = 1e-6f;

    int clip_embed_dim = 1024;
    int clip_depth = 24;
    int clip_num_heads = 16;
    int clip_mlp_dim = 4096;
    int clip_base_grid = 16;           // position_embedding is [257, 1024] = 1 + 16*16
    float clip_ln_eps = 1e-5f;

    int proj_in_dim = 2048;            // concat(clip[1024], sam[1024])
    int default_image_size = 2048;     // 2048x2048 global mode -> 32x32 + 32 newlines + 1 sep = 1057 tokens

    bool is_sam_global(int blk) const {
        return blk == 2 || blk == 5 || blk == 8 || blk == 11;
    }

    int shared_intermediate_size() const {
        return moe_intermediate_size * n_shared_experts;
    }

    int vision_grid_for(int img_size) const {
        // patch_size=16, net_2 stride=2, net_3 stride=2 => total stride 64
        return img_size / 64;
    }

    int vision_tokens_for(int img_size) const {
        int g = vision_grid_for(img_size);
        return g * (g + 1) + 1;        // g rows of (g tokens + 1 image_newline) + 1 view_seperator
    }

    bool load_from_dir(const std::string& model_dir, std::string& err) {
        std::string path = model_dir + "/config.json";
        std::ifstream f(path);
        if (!f) {
            err = "cannot open " + path;
            return false;
        }
        std::ostringstream ss;
        ss << f.rdbuf();
        std::string txt = ss.str();

        auto find_int = [&](const char* key, int& dst) {
            std::string pat = std::string("\"") + key + "\"";
            size_t pos = txt.find(pat);
            if (pos == std::string::npos) return;
            pos = txt.find(':', pos + pat.size());
            if (pos == std::string::npos) return;
            ++pos;
            while (pos < txt.size() && (txt[pos] == ' ' || txt[pos] == '\t' || txt[pos] == '\n' || txt[pos] == '\r')) ++pos;
            if (pos < txt.size() && (txt[pos] == '-' || (txt[pos] >= '0' && txt[pos] <= '9'))) {
                dst = std::stoi(txt.substr(pos));
            }
        };
        auto find_float = [&](const char* key, float& dst) {
            std::string pat = std::string("\"") + key + "\"";
            size_t pos = txt.find(pat);
            if (pos == std::string::npos) return;
            pos = txt.find(':', pos + pat.size());
            if (pos == std::string::npos) return;
            ++pos;
            while (pos < txt.size() && (txt[pos] == ' ' || txt[pos] == '\t' || txt[pos] == '\n' || txt[pos] == '\r')) ++pos;
            if (pos < txt.size() && (txt[pos] == '-' || (txt[pos] >= '0' && txt[pos] <= '9'))) {
                dst = std::stof(txt.substr(pos));
            }
        };
        auto find_bool = [&](const char* key, bool& dst) {
            std::string pat = std::string("\"") + key + "\"";
            size_t pos = txt.find(pat);
            if (pos == std::string::npos) return;
            pos = txt.find(':', pos + pat.size());
            if (pos == std::string::npos) return;
            ++pos;
            while (pos < txt.size() && (txt[pos] == ' ' || txt[pos] == '\t' || txt[pos] == '\n' || txt[pos] == '\r')) ++pos;
            if (txt.compare(pos, 4, "true") == 0) dst = true;
            else if (txt.compare(pos, 5, "false") == 0) dst = false;
        };

        find_int("vocab_size", vocab_size);
        find_int("hidden_size", hidden_size);
        find_int("num_hidden_layers", num_hidden_layers);
        find_int("num_attention_heads", num_attention_heads);
        find_int("num_key_value_heads", num_key_value_heads);
        find_int("intermediate_size", intermediate_size);
        find_int("moe_intermediate_size", moe_intermediate_size);
        find_int("first_k_dense_replace", first_k_dense_replace);
        find_int("n_routed_experts", n_routed_experts);
        find_int("n_shared_experts", n_shared_experts);
        find_int("num_experts_per_tok", num_experts_per_tok);
        find_int("max_position_embeddings", max_position_embeddings);
        find_int("bos_token_id", bos_token_id);
        find_int("eos_token_id", eos_token_id);
        find_float("rms_norm_eps", rms_norm_eps);
        find_float("rope_theta", rope_theta);
        find_float("routed_scaling_factor", routed_scaling_factor);
        find_bool("norm_topk_prob", norm_topk_prob);
        find_bool("use_mla", use_mla);

        if (num_attention_heads <= 0 || hidden_size % num_attention_heads != 0) {
            err = "invalid hidden_size / num_attention_heads in config.json";
            return false;
        }
        head_dim = hidden_size / num_attention_heads;
        if (use_mla) {
            err = "dsocr backend requires use_mla=false (DeepseekOCRForCausalLM)";
            return false;
        }
        return true;
    }
};

}  // namespace strata::dsocr
