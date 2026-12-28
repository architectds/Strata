// engine/src/dsocr/dsocr_main.cpp - Standalone CLI, benchmark & OpenAI server for DeepseekOCR / Unlimited-SVG.
#define DSOCR_STB_IMAGE_IMPLEMENTATION
#include "dsocr_engine.hpp"
#include "dsocr_server.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

static void print_usage(const char* prog) {
    std::fprintf(stderr,
        "strata-dsocr — Native Strata CUDA engine for DeepseekOCRForCausalLM (Unlimited-SVG & DeepSeek-OCR)\n"
        "Usage:\n"
        "  %s --model <hf_model_dir> [options]\n\n"
        "Modes:\n"
        "  --image <path>           Run single-image inference (repeat --image for GPU batch benchmark!)\n"
        "  --serve                  Start OpenAI-compatible HTTP+SSE server (/v1/chat/completions)\n"
        "  --verify-dump <dir>      Run numerical parity check against PyTorch reference dump\n\n"
        "Options:\n"
        "  --prompt <str>           Prompt text (default: \"<image>\\nFree SVG.\")\n"
        "  --out <path>             Write output SVG/text to file (single-image mode)\n"
        "  --image-size <int>       DeepEncoder input size (default: 2048)\n"
        "  --preprocess             Enable 4-zone local-contrast gate (preprocess_v2)\n"
        "  --max-tokens <int>       Max new tokens (default: 4096)\n"
        "  --spec-k <int>           Adaptive speculative draft cap (default: 5; 0 disables)\n"
        "  --moe-q8                 Selective Q8_0 (group-32 INT8) on ONLY the 64 routed MoE experts (-2.1 GiB VRAM)\n"
        "  --no-cuda-graphs         Disable CUDA Graphs\n"
        "  --max-batch <int>        Max concurrent batch slots (default: 16)\n"
        "  --kv-mb <int>            Paged KV cache budget in MiB (default: 2048)\n"
        "  --max-seq-len <int>      Longest request, prompt + output (default: 8192, at most the model's own)\n"
        "  --host <ip>              Server bind host (default: 0.0.0.0)\n"
        "  --port <int>             Server bind port (default: 8000)\n"
        "  --no-warmup              Skip startup cuBLAS/CUDA-graph warmup in --serve mode\n"
        "  --served-model-name <s>  Model name returned by /v1/models (default: baidu/Unlimited-SVG)\n",
        prog);
}

int main(int argc, char** argv) {
    std::string model_dir;
    std::vector<std::string> image_paths;
    std::string prompt = "<image>\nFree SVG.";
    std::string out_path;
    std::string verify_dir;
    bool serve = false;
    bool no_warmup = false;
    bool preprocess = false;
    int max_tokens = 4096;

    strata::dsocr::EngineOptions opts;
    strata::dsocr::ServerConfig srv_cfg;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto need = [&](const char* flag) -> std::string {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "Missing value for %s\n", flag);
                std::exit(1);
            }
            return argv[++i];
        };
        if (a == "--model") model_dir = need("--model");
        else if (a == "--image") image_paths.push_back(need("--image"));
        else if (a == "--prompt") prompt = need("--prompt");
        else if (a == "--out") out_path = need("--out");
        else if (a == "--verify-dump") verify_dir = need("--verify-dump");
        else if (a == "--serve") serve = true;
        else if (a == "--no-warmup") no_warmup = true;
        else if (a == "--preprocess") preprocess = true;
        else if (a == "--image-size") opts.image_size = std::stoi(need("--image-size"));
        else if (a == "--max-tokens") max_tokens = std::stoi(need("--max-tokens"));
        else if (a == "--spec-k") opts.spec_k = std::stoi(need("--spec-k"));
        else if (a == "--moe-q8") opts.moe_q8 = true;
        else if (a == "--no-cuda-graphs") opts.use_cuda_graphs = false;
        else if (a == "--max-batch") opts.max_batch = std::stoi(need("--max-batch"));
        else if (a == "--kv-mb") opts.kv_cache_bytes = (size_t)std::stoull(need("--kv-mb")) << 20;
        else if (a == "--max-seq-len") opts.max_seq_len = std::stoi(need("--max-seq-len"));
        else if (a == "--host") srv_cfg.host = need("--host");
        else if (a == "--port") srv_cfg.port = std::stoi(need("--port"));
        else if (a == "--served-model-name") srv_cfg.model_name = need("--served-model-name");
        else if (a == "-h" || a == "--help") { print_usage(argv[0]); return 0; }
        else {
            std::fprintf(stderr, "Unknown argument: %s\n", a.c_str());
            print_usage(argv[0]);
            return 1;
        }
    }

    if (model_dir.empty()) {
        print_usage(argv[0]);
        return 1;
    }

    strata::dsocr::DsocrEngine engine;
    std::string err;
    if (!engine.init(model_dir, opts, err)) {
        std::fprintf(stderr, "[ERROR] engine.init failed: %s\n", err.c_str());
        return 1;
    }

    if (!verify_dir.empty()) {
        if (!engine.verify_against_dump(verify_dir, max_tokens, err)) {
            std::fprintf(stderr, "[ERROR] verify_against_dump failed: %s\n", err.c_str());
            return 1;
        }
        return 0;
    }

    if (serve) {
        if (!no_warmup) {
            if (!engine.warmup(err)) {
                std::fprintf(stderr, "[WARN] warmup failed: %s\n", err.c_str());
            }
        }
        strata::dsocr::DsocrHttpServer server(engine, srv_cfg);
        return server.run() ? 0 : 1;
    }

    if (image_paths.empty()) {
        std::fprintf(stderr, "Provide --image <path>, --serve, or --verify-dump <dir>.\n");
        return 1;
    }

    // Load images
    std::vector<strata::dsocr::RgbImage> imgs(image_paths.size());
    for (size_t i = 0; i < image_paths.size(); ++i) {
        if (!strata::dsocr::load_image_file(image_paths[i], imgs[i], err)) {
            std::fprintf(stderr, "[ERROR] %s\n", err.c_str());
            return 1;
        }
    }

    if (imgs.size() == 1) {
        strata::dsocr::GenerateRequest req;
        req.prompt = prompt;
        req.image = &imgs[0];
        req.image_size = opts.image_size;
        req.preprocess = preprocess;
        req.max_new_tokens = max_tokens;

        strata::dsocr::GenerateResult res;
        if (!engine.generate(req, res, err)) {
            std::fprintf(stderr, "[ERROR] generate failed: %s\n", err.c_str());
            return 1;
        }

        double dec_tps = (res.decode_ms > 0.0) ? (1000.0 * res.completion_tokens / res.decode_ms) : 0.0;
        double e2e_tps = (res.total_ms > 0.0) ? (1000.0 * res.completion_tokens / res.total_ms) : 0.0;
        double tok_per_step = (res.decode_steps > 0) ? ((double)res.completion_tokens / res.decode_steps) : 1.0;
        std::fprintf(stderr,
            "[strata-dsocr] done: prompt=%d comp=%d eos=%d | prep=%.1fms vis=%.1fms pre=%.1fms dec=%.1fms total=%.2fs | "
            "decode=%.1f tok/s e2e=%.1f tok/s | steps=%d (%.2fx tok/step, acc=%d/%d)\n",
            res.prompt_tokens, res.completion_tokens, res.hit_eos ? 1 : 0,
            res.image_prep_ms, res.vision_ms, res.prefill_ms, res.decode_ms, res.total_ms / 1000.0,
            dec_tps, e2e_tps, res.decode_steps, tok_per_step, res.draft_accepted, res.draft_proposed);

        if (!out_path.empty()) {
            std::ofstream f(out_path, std::ios::binary);
            f << res.text;
        } else {
            std::fwrite(res.text.data(), 1, res.text.size(), stdout);
            std::fputc('\n', stdout);
        }
    } else {
        std::vector<strata::dsocr::BatchItem> items(imgs.size());
        for (size_t i = 0; i < imgs.size(); ++i) {
            items[i].req.prompt = prompt;
            items[i].req.image = &imgs[i];
            items[i].req.image_size = opts.image_size;
            items[i].req.preprocess = preprocess;
            items[i].req.max_new_tokens = max_tokens;
        }
        if (!engine.generate_batch(items, err)) {
            std::fprintf(stderr, "[ERROR] generate_batch failed: %s\n", err.c_str());
            return 1;
        }
        int tot_comp = 0;
        double tot_ms = items[0].res.total_ms;
        double dec_ms = items[0].res.decode_ms;
        for (size_t i = 0; i < items.size(); ++i) {
            tot_comp += items[i].res.completion_tokens;
            std::fprintf(stderr, "  [%zu] %s: comp=%d eos=%d vis=%.1fms pre=%.1fms\n",
                         i, image_paths[i].c_str(), items[i].res.completion_tokens,
                         items[i].res.hit_eos ? 1 : 0, items[i].res.vision_ms, items[i].res.prefill_ms);
        }
        std::fprintf(stderr,
            "[strata-dsocr] BATCH B=%zu: total_comp=%d | decode=%.1fms (%.1f tok/s) | total=%.2fs (%.2fs/img, %.1f e2e tok/s)\n",
            items.size(), tot_comp,
            dec_ms, (dec_ms > 0.0 ? 1000.0 * tot_comp / dec_ms : 0.0),
            tot_ms / 1000.0, (tot_ms / 1000.0) / (double)items.size(),
            (tot_ms > 0.0 ? 1000.0 * tot_comp / tot_ms : 0.0));
    }

    return 0;
}
