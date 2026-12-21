// engine/src/dsocr/tests/dsocr_cpu_test.cpp - Offline CPU unit tests + real SuffixDrafter SVG replay benchmark.
#define DSOCR_STB_IMAGE_IMPLEMENTATION
#include "../dsocr_config.hpp"
#include "../dsocr_drafter.hpp"
#include "../dsocr_image.hpp"
#include "../dsocr_tokenizer.hpp"
#include "strata/spec/suffix_drafter.hpp"

#include <cassert>
#include <chrono>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

namespace fs = std::filesystem;

static std::string read_file_str(const std::string& p) {
    std::ifstream f(p, std::ios::binary);
    return std::string((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
}

struct DraftStats {
    int total_tokens = 0;
    int steps = 0;
    int total_proposed = 0;
    int total_accepted = 0;
    int numeric_accepted = 0;
    int suffix_accepted = 0;
    double elapsed_ms = 0.0;
};

static DraftStats simulate_suffix_drafter(const std::vector<int32_t>& seq,
                                          int max_k,
                                          int digit0,
                                          bool use_numeric,
                                          bool use_sam,
                                          bool use_v3,
                                          int cons_single) {
    strata::spec::SuffixDrafter drafter(2, 32);
    if (use_numeric && digit0 >= 0) drafter.set_numeric(digit0);
    if (cons_single > 0) drafter.set_consensus(cons_single);
    drafter.set_sam_mode(use_sam);
    drafter.set_v3(use_v3);
    drafter.set_prompt_len(0);

    DraftStats st;
    st.total_tokens = (int)seq.size();
    std::vector<int32_t> draft(max_k);

    auto t0 = std::chrono::steady_clock::now();
    size_t pos = 0;
    while (pos < seq.size()) {
        int n_prop = 0;
        int src = 0;
        if (pos >= 3) {
            if (use_sam) {
                strata::spec::SamProposal sp;
                if (drafter.propose_sam(max_k, sp) && sp.n_branches > 0) {
                    n_prop = std::min(max_k, sp.branches[0].cont_len);
                    for (int k = 0; k < n_prop; ++k) draft[k] = sp.branches[0].cont_toks[k];
                    src = sp.source;
                }
            } else {
                n_prop = drafter.propose(max_k, draft.data());
                src = drafter.last_source();
            }
        }
        int acc = 0;
        for (int k = 0; k < n_prop && (pos + k) < seq.size(); ++k) {
            if (draft[k] == seq[pos + k]) ++acc;
            else break;
        }
        if (n_prop > 0) {
            drafter.observe(n_prop, acc);
            st.total_proposed += n_prop;
            st.total_accepted += acc;
            if (src == 2) st.numeric_accepted += acc;
            else st.suffix_accepted += acc;
        }
        // Each verify step accepts `acc` draft tokens + 1 bonus token from the target model
        size_t advance = std::min(seq.size() - pos, (size_t)(acc + 1));
        drafter.append(seq.data() + pos, advance);
        pos += advance;
        ++st.steps;
    }
    auto t1 = std::chrono::steady_clock::now();
    st.elapsed_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    return st;
}

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "Usage: %s <ref_dir_with_config_and_tokenizer> [svg_dir_or_file ...]\n", argv[0]);
        return 1;
    }
    std::string ref_dir = argv[1];
    std::string err;

    // 1. Test DsocrConfig
    strata::dsocr::DsocrConfig cfg;
    if (!cfg.load_from_dir(ref_dir, err)) {
        std::fprintf(stderr, "[FAIL] config: %s\n", err.c_str());
        return 1;
    }
    assert(cfg.num_hidden_layers == 12);
    assert(cfg.hidden_size == 1280);
    assert(cfg.num_attention_heads == 10);
    assert(cfg.head_dim == 128);
    assert(cfg.n_routed_experts == 64);
    assert(cfg.n_shared_experts == 2);
    assert(cfg.num_experts_per_tok == 6);
    assert(cfg.vision_tokens_for(2048) == 1057);
    assert(cfg.vision_tokens_for(1024) == 273);
    std::printf("[PASS] DsocrConfig: 12L H=1280 MHA(10x128) MoE(64/6+2) vis2048=%d\n", cfg.vision_tokens_for(2048));

    // 2. Test DsocrTokenizer
    auto t0 = std::chrono::steady_clock::now();
    strata::dsocr::DsocrTokenizer tok;
    if (!tok.load(ref_dir, err)) {
        std::fprintf(stderr, "[FAIL] tokenizer: %s\n", err.c_str());
        return 1;
    }
    double tok_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    std::printf("[PASS] DsocrTokenizer loaded in %.1f ms (vocab=%zu, bos=%d, eos=%d, img=%d, digit0=%d)\n",
                tok_ms, tok.vocab_size(), tok.bos_id(), tok.eos_id(), tok.image_id(), tok.digit0());
    assert(tok.bos_id() == 0 && tok.eos_id() == 1 && tok.image_id() == 128815 && tok.digit0() == 18);

    // Roundtrip tests
    const char* samples[] = {
        "<image>\nFree SVG.",
        "<svg xmlns=\"http://www.w3.org/2000/svg\" viewBox=\"0 0 1024 1024\">\n"
        "  <path d=\"M 120.5 340.25 L 480.99 340.25\" stroke=\"#000000\" stroke-width=\"1.5\" fill=\"none\"/>\n"
        "</svg>",
        "Hello world! 123456 .99 .98 测试中文"
    };
    for (const char* s : samples) {
        auto ids = tok.encode(s);
        auto dec = tok.decode(ids, false);
        if (dec != s) {
            std::fprintf(stderr, "[FAIL] roundtrip mismatch:\n  in : [%s]\n  out: [%s]\n", s, dec.c_str());
            return 1;
        }
    }
    std::vector<int32_t> p_ids;
    std::vector<uint8_t> p_mask;
    tok.build_vision_prompt("<image>\nFree SVG.", cfg.vision_tokens_for(2048), p_ids, p_mask);
    std::printf("[PASS] Vision prompt (<image>\\nFree SVG., 2048px): total_tokens=%zu (bos=%d, img_count=%d)\n",
                p_ids.size(), p_ids[0], cfg.vision_tokens_for(2048));

    // 3. Test image pad + preprocess_v2 on a synthetic 640x480 image
    {
        strata::dsocr::RgbImage img;
        img.w = 640; img.h = 480;
        img.rgb.assign((size_t)640 * 480 * 3, 210);
        for (int x = 100; x < 500; ++x) {
            img.rgb[(240 * 640 + x) * 3 + 0] = 30;
            img.rgb[(240 * 640 + x) * 3 + 1] = 30;
            img.rgb[(240 * 640 + x) * 3 + 2] = 30;
        }
        auto tp0 = std::chrono::steady_clock::now();
        auto clean = strata::dsocr::preprocess_v2(img);
        double pp_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tp0).count();
        std::vector<float> chw;
        auto tr0 = std::chrono::steady_clock::now();
        strata::dsocr::pad_and_normalize_chw(clean, 2048, chw);
        double rs_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tr0).count();
        assert(chw.size() == 3ull * 2048 * 2048);
        std::printf("[PASS] Image pipeline: preprocess_v2=%.1f ms, pad_resize_2048=%.1f ms\n", pp_ms, rs_ms);
    }

    // 4. Real SuffixDrafter replay benchmark on student SVGs!
    std::vector<std::string> svg_files;
    for (int i = 2; i < argc; ++i) {
        fs::path p(argv[i]);
        if (fs::is_directory(p)) {
            for (auto& ent : fs::directory_iterator(p)) {
                if (ent.path().extension() == ".svg") svg_files.push_back(ent.path().string());
            }
        } else if (fs::is_regular_file(p)) {
            svg_files.push_back(p.string());
        }
    }
    std::sort(svg_files.begin(), svg_files.end());
    if (svg_files.size() > 25) svg_files.resize(25);

    if (!svg_files.empty()) {
        std::vector<std::pair<std::string, std::vector<int32_t>>> corpus;
        size_t total_toks = 0;
        for (const auto& f : svg_files) {
            std::string txt = read_file_str(f);
            auto ids = tok.encode(txt);
            if (ids.size() < 50) continue;
            // Verify lossless roundtrip on every real SVG!
            assert(tok.decode(ids, false) == txt);
            total_toks += ids.size();
            corpus.push_back({fs::path(f).filename().string(), std::move(ids)});
        }
        std::printf("\n=== Strata SuffixDrafter Real-SVG Benchmark (%zu student SVGs, %zu tokens) ===\n",
                    corpus.size(), total_toks);

        struct CfgRun { const char* name; int K; bool num; bool sam; bool v3; int cons; };
        CfgRun runs[] = {
            {"plain K=4",           4,  false, false, false, 0},
            {"plain K=8",           8,  false, false, false, 0},
            {"plain+num K=8",       8,  true,  false, false, 0},
            {"plain+num K=12",      12, true,  false, false, 0},
            {"plain+num K=16",      16, true,  false, false, 0},
            {"v3+num K=8",          8,  true,  false, true,  0},
            {"v3+num K=12",         12, true,  false, true,  0},
            {"sam+num K=8",         8,  true,  true,  false, 0},
            {"sam+num K=16",        16, true,  true,  false, 0},
            {"cons(4)+num K=8",     8,  true,  false, false, 4},
        };
        std::printf("%-18s | %7s | %8s | %8s | %9s | %7s\n",
                    "Config", "Tok/Stp", "Steps↓", "AccRate", "NumAcc%", "CPU ms");
        std::printf("-------------------+---------+----------+----------+-----------+--------\n");
        for (const auto& r : runs) {
            long long tot_t = 0, tot_s = 0, tot_p = 0, tot_a = 0, tot_n = 0;
            double tot_ms = 0.0;
            for (const auto& [name, ids] : corpus) {
                auto st = simulate_suffix_drafter(ids, r.K, tok.digit0(), r.num, r.sam, r.v3, r.cons);
                tot_t += st.total_tokens;
                tot_s += st.steps;
                tot_p += st.total_proposed;
                tot_a += st.total_accepted;
                tot_n += st.numeric_accepted;
                tot_ms += st.elapsed_ms;
            }
            double tok_per_step = (double)tot_t / (double)tot_s;
            double acc_rate = tot_p > 0 ? 100.0 * (double)tot_a / (double)tot_p : 0.0;
            double num_pct = tot_a > 0 ? 100.0 * (double)tot_n / (double)tot_a : 0.0;
            std::printf("%-18s | %6.2fx | %7.1f%% | %7.1f%% | %8.1f%% | %6.1f\n",
                        r.name, tok_per_step, 100.0 * (1.0 - (double)tot_s / (double)tot_t),
                        acc_rate, num_pct, tot_ms / (double)corpus.size());
        }

        // Also benchmark our production DsocrDrafter (SuffixDrafter + Online 4/3/2-gram + generic SVG template prior)
        strata::dsocr::DsocrDrafter::StaticPrior prior;
        {
            static const char* kTpl =
                "<svg xmlns=\"http://www.w3.org/2000/svg\" viewBox=\"0 0 1024 1024\" width=\"1024\" height=\"1024\">\n"
                "  <g fill=\"none\" stroke=\"#000000\" stroke-width=\"2\" stroke-linejoin=\"round\">\n"
                "    <line x1=\"100\" y1=\"200\" x2=\"300\" y2=\"200\"/>\n"
                "    <circle cx=\"200\" cy=\"300\" r=\"50\"/>\n"
                "    <polygon points=\"100 200 300 200 300 400 100 400\"/>\n"
                "    <path d=\"M 100 200 L 300 200 L 300 400 Z\" fill=\"none\" stroke=\"#000000\" stroke-width=\"2\"/>\n"
                "    <text x=\"200\" y=\"180\" font-size=\"24\" text-anchor=\"middle\" fill=\"#000000\">50</text>\n"
                "  </g>\n"
                "</svg>";
            prior.train_from_sequences({tok.encode(kTpl)});
        }
        for (int K : {4, 5, 6, 8}) {
            long long tot_t = 0, tot_s = 0, tot_p = 0, tot_a = 0;
            double tot_ms = 0.0;
            for (const auto& [name, ids] : corpus) {
                strata::dsocr::DsocrDrafter d(tok.digit0());
                d.attach_prior(&prior);
                std::vector<int32_t> buf((size_t)K);
                auto td0 = std::chrono::steady_clock::now();
                size_t pos = 0;
                while (pos < ids.size()) {
                    int n_prop = d.propose(K, buf.data());
                    int acc = 0;
                    for (int k = 0; k < n_prop && pos + k < ids.size(); ++k) {
                        if (buf[(size_t)k] == ids[pos + k]) ++acc;
                        else break;
                    }
                    d.observe(n_prop, acc);
                    tot_p += n_prop;
                    tot_a += acc;
                    size_t adv = std::min(ids.size() - pos, (size_t)(acc + 1));
                    d.append(ids.data() + pos, adv);
                    pos += adv;
                    ++tot_s;
                }
                tot_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - td0).count();
                tot_t += (long long)ids.size();
            }
            char lbl[32];
            std::snprintf(lbl, sizeof(lbl), "DsocrDrafter K=%d", K);
            std::printf("%-18s | %6.2fx | %7.1f%% | %7.1f%% | %8s | %6.1f\n",
                        lbl, (double)tot_t / (double)tot_s,
                        100.0 * (1.0 - (double)tot_s / (double)tot_t),
                        tot_p > 0 ? 100.0 * (double)tot_a / (double)tot_p : 0.0,
                        "hybrid", tot_ms / (double)corpus.size());
        }
    }
    return 0;
}
