// engine/src/dsocr/dsocr_server.hpp - Zero-dependency OpenAI-compatible HTTP/1.1 + SSE server for strata-dsocr.
// Supports:
//   GET  /health
//   GET  /v1/models
//   POST /v1/chat/completions  (multimodal image_url data URI, stream: true/false, optional preprocess: true)
// Concurrent HTTP connections are automatically micro-batched (up to engine.options().max_batch) via a background
// GPU scheduler thread so c=1 gets CUDA-Graph + speculative decoding (~2x tok/step) while c=2..16 get GPU batching!
#pragma once

#include "dsocr_engine.hpp"

#include <arpa/inet.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <signal.h>
#include <sys/socket.h>
#include <unistd.h>

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <deque>
#include <memory>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

namespace strata::dsocr {

struct ServerConfig {
    std::string host = "0.0.0.0";
    int port = 8000;
    std::string model_name = "baidu/Unlimited-SVG";
    int batch_window_ms = 12;  // Wait up to 12 ms to coalesce concurrent arrivals into one GPU batch
};

namespace srv_detail {

inline std::string json_escape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 16);
    out.push_back('"');
    for (unsigned char c : s) {
        switch (c) {
            case '"':  out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", (unsigned)c);
                    out += buf;
                } else {
                    out.push_back((char)c);
                }
        }
    }
    out.push_back('"');
    return out;
}

inline bool base64_decode(const std::string& in, std::vector<uint8_t>& out) {
    static const int8_t T[256] = {
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1, -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,62,-1,-1,-1,63, 52,53,54,55,56,57,58,59,60,61,-1,-1,-1,-1,-1,-1,
        -1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9,10,11,12,13,14, 15,16,17,18,19,20,21,22,23,24,25,-1,-1,-1,-1,-1,
        -1,26,27,28,29,30,31,32,33,34,35,36,37,38,39,40, 41,42,43,44,45,46,47,48,49,50,51,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1, -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1, -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1, -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1, -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1
    };
    out.clear();
    out.reserve((in.size() * 3) / 4);
    int val = 0, valb = -8;
    for (unsigned char c : in) {
        if (c == '=') break;
        int d = T[c];
        if (d == -1) continue;
        val = (val << 6) + d;
        valb += 6;
        if (valb >= 0) {
            out.push_back((uint8_t)((val >> valb) & 0xFF));
            valb -= 8;
        }
    }
    return !out.empty();
}

// Extract a JSON string value for a given key starting at `from` (handles escaped quotes/newlines)
inline bool extract_json_str(const std::string& body, const std::string& key, std::string& out, size_t from = 0) {
    std::string pat = "\"" + key + "\"";
    size_t p = body.find(pat, from);
    if (p == std::string::npos) return false;
    p = body.find(':', p + pat.size());
    if (p == std::string::npos) return false;
    ++p;
    while (p < body.size() && (body[p] == ' ' || body[p] == '\t' || body[p] == '\n' || body[p] == '\r')) ++p;
    if (p >= body.size() || body[p] != '"') return false;
    ++p;
    out.clear();
    while (p < body.size()) {
        char c = body[p++];
        if (c == '"') return true;
        if (c == '\\' && p < body.size()) {
            char e = body[p++];
            switch (e) {
                case 'n': out.push_back('\n'); break;
                case 'r': out.push_back('\r'); break;
                case 't': out.push_back('\t'); break;
                case '"': out.push_back('"'); break;
                case '\\': out.push_back('\\'); break;
                case '/': out.push_back('/'); break;
                default: out.push_back(e); break;
            }
        } else {
            out.push_back(c);
        }
    }
    return false;
}

inline int extract_json_int(const std::string& body, const std::string& key, int def) {
    std::string pat = "\"" + key + "\"";
    size_t p = body.find(pat);
    if (p == std::string::npos) return def;
    p = body.find(':', p + pat.size());
    if (p == std::string::npos) return def;
    ++p;
    while (p < body.size() && (body[p] == ' ' || body[p] == '\t' || body[p] == '\n' || body[p] == '\r')) ++p;
    if (p < body.size() && (body[p] == '-' || (body[p] >= '0' && body[p] <= '9'))) {
        return std::atoi(body.c_str() + p);
    }
    return def;
}

inline bool extract_json_bool(const std::string& body, const std::string& key, bool def) {
    std::string pat = "\"" + key + "\"";
    size_t p = body.find(pat);
    if (p == std::string::npos) return def;
    p = body.find(':', p + pat.size());
    if (p == std::string::npos) return def;
    ++p;
    while (p < body.size() && (body[p] == ' ' || body[p] == '\t' || body[p] == '\n' || body[p] == '\r')) ++p;
    if (body.compare(p, 4, "true") == 0) return true;
    if (body.compare(p, 5, "false") == 0) return false;
    return def;
}

inline bool send_all(int fd, const char* data, size_t len) {
#ifndef MSG_NOSIGNAL
    constexpr int kSendFlags = 0;
#else
    constexpr int kSendFlags = MSG_NOSIGNAL;
#endif
    size_t sent = 0;
    while (sent < len) {
        ssize_t n = ::send(fd, data + sent, len - sent, kSendFlags);
        if (n <= 0) return false;
        sent += (size_t)n;
    }
    return true;
}

inline void send_http_json(int fd, int code, const char* status, const std::string& json) {
    std::ostringstream os;
    os << "HTTP/1.1 " << code << " " << status << "\r\n"
       << "Content-Type: application/json\r\n"
       << "Content-Length: " << json.size() << "\r\n"
       << "Connection: close\r\n\r\n"
       << json;
    std::string resp = os.str();
    send_all(fd, resp.data(), resp.size());
}

}  // namespace srv_detail

class DsocrHttpServer {
public:
    DsocrHttpServer(DsocrEngine& engine, ServerConfig cfg) : engine_(engine), cfg_(std::move(cfg)) {}

    bool run() {
        signal(SIGPIPE, SIG_IGN);
        int srv_fd = ::socket(AF_INET, SOCK_STREAM, 0);
        if (srv_fd < 0) {
            std::perror("socket");
            return false;
        }
        int opt = 1;
        setsockopt(srv_fd, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt));

        sockaddr_in addr{};
        addr.sin_family = AF_INET;
        addr.sin_port = htons((uint16_t)cfg_.port);
        inet_pton(AF_INET, cfg_.host.c_str(), &addr.sin_addr);

        if (::bind(srv_fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) < 0) {
            std::perror("bind");
            ::close(srv_fd);
            return false;
        }
        if (::listen(srv_fd, 64) < 0) {
            std::perror("listen");
            ::close(srv_fd);
            return false;
        }

        // Launch GPU micro-batch scheduler thread
        running_.store(true);
        std::thread sched_thr([this]() { scheduler_loop(); });

        std::fprintf(stderr, "[strata-dsocr] OpenAI HTTP server listening on http://%s:%d (model=%s, max_batch=%d)\n",
                     cfg_.host.c_str(), cfg_.port, cfg_.model_name.c_str(), engine_.options().max_batch);

        while (running_.load()) {
            sockaddr_in cli{};
            socklen_t clen = sizeof(cli);
            int cfd = ::accept(srv_fd, reinterpret_cast<sockaddr*>(&cli), &clen);
            if (cfd < 0) continue;
            int one = 1;
            setsockopt(cfd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
            std::thread(&DsocrHttpServer::handle_client, this, cfd).detach();
        }

        running_.store(false);
        cv_.notify_all();
        if (sched_thr.joinable()) sched_thr.join();
        ::close(srv_fd);
        return true;
    }

private:
    struct PendingJob {
        GenerateRequest req;
        RgbImage owned_image;
        std::vector<float> prepped_chw;
        bool has_image = false;
        GenerateResult res;
        std::string err;
        std::chrono::steady_clock::time_point t_start;
        bool ok = false;
        bool done = false;
        std::atomic<bool> left{false};  // the streaming client has closed its connection: stop decoding
        std::mutex m;
        std::condition_variable cv;
    };

    // True Iteration-Level Continuous Batching Scheduler!
    // - Newly arrived requests prefill immediately into free KV slots between decode steps (zero wave blocking!)
    // - When 1 active slot: runs lossless spec-k=3 (~223 tok/s pure BF16!)
    // - When 2..max_batch active slots: runs lockstep GPU batching (340-830 tok/s pure BF16!)
    void scheduler_loop() {
        const int max_b = engine_.options().max_batch;
        struct Running {
            std::shared_ptr<PendingJob> job;
            DsocrEngine::ActiveSlot slot;
            std::chrono::steady_clock::time_point t_dec0;
            Running(int d0) : slot(d0) {}
        };
        std::vector<std::unique_ptr<Running>> active((size_t)max_b);

        auto finish_slot = [&](int s, bool ok, const std::string& err_msg) {
            auto& r = active[(size_t)s];
            if (!r) return;
            auto& j = r->job;
            auto now = std::chrono::steady_clock::now();
            j->res.decode_ms = std::chrono::duration<double, std::milli>(now - r->t_dec0).count();
            j->res.total_ms = std::chrono::duration<double, std::milli>(now - j->t_start).count();
            j->res.completion_tokens = (int)j->res.token_ids.size();
            j->res.text = engine_.tokenizer().decode(j->res.token_ids, true);
            j->ok = ok;
            j->err = err_msg;
            engine_.cb_release_slot(s);
            {
                std::lock_guard<std::mutex> jlk(j->m);
                j->done = true;
            }
            j->cv.notify_one();
            r.reset();
        };

        while (running_.load()) {
            int n_active = 0;
            for (int s = 0; s < max_b; ++s) if (active[(size_t)s]) ++n_active;

            // 1. Pull waiting requests into free slots (wait if nothing is active)
            std::vector<std::shared_ptr<PendingJob>> newly_arrived;
            {
                std::unique_lock<std::mutex> lk(q_mu_);
                if (n_active == 0) {
                    cv_.wait(lk, [&]() { return !queue_.empty() || !running_.load(); });
                    if (!running_.load()) break;
                }
                while (!queue_.empty() && (n_active + (int)newly_arrived.size()) < max_b) {
                    newly_arrived.push_back(queue_.front());
                    queue_.pop_front();
                }
            }

            // 2. Prefill newly arrived requests into free slots (CPU image prep already done asynchronously on HTTP threads!)
            if (!newly_arrived.empty()) {
                for (auto& j : newly_arrived) {
                    int free_s = -1;
                    for (int s = 0; s < max_b; ++s) {
                        if (!active[(size_t)s]) { free_s = s; break; }
                    }
                    if (free_s < 0) break;
                    auto run = std::make_unique<Running>(engine_.tokenizer().digit0());
                    run->job = j;
                    if (j->has_image) j->req.image = &j->owned_image;
                    std::string perr;
                    const std::vector<float>* chw = j->prepped_chw.empty() ? nullptr : &j->prepped_chw;
                    bool ok = engine_.cb_prefill_slot(free_s, j->req, chw, j->res, run->slot, perr);
                    run->t_dec0 = std::chrono::steady_clock::now();
                    active[(size_t)free_s] = std::move(run);
                    if (!ok) {
                        finish_slot(free_s, false, perr);
                    } else if (!active[(size_t)free_s]->slot.active) {
                        finish_slot(free_s, true, "");
                    }
                }
            }

            // A client that left gets no more tokens: its slot and KV blocks go to the others
            for (int s = 0; s < max_b; ++s) {
                if (!active[(size_t)s] || !active[(size_t)s]->job->left.load()) continue;
                fprintf(stderr, "[strata-dsocr] client left: stopped after %zu tokens\n",
                        active[(size_t)s]->job->res.token_ids.size());
                finish_slot(s, false, "client left");
            }

            // 3. Collect currently active slots and execute ONE decode iteration
            std::vector<int> s_ids;
            std::vector<DsocrEngine::ActiveSlot*> s_ptrs;
            std::vector<const GenerateRequest*> r_ptrs;
            std::vector<GenerateResult*> o_ptrs;
            for (int s = 0; s < max_b; ++s) {
                if (active[(size_t)s] && active[(size_t)s]->slot.active) {
                    s_ids.push_back(s);
                    s_ptrs.push_back(&active[(size_t)s]->slot);
                    r_ptrs.push_back(&active[(size_t)s]->job->req);
                    o_ptrs.push_back(&active[(size_t)s]->job->res);
                }
            }
            if (s_ids.empty()) continue;

            if (s_ids.size() == 1) {
                engine_.cb_step_single_spec(*s_ptrs[0], *r_ptrs[0], *o_ptrs[0]);
            } else {
                engine_.cb_step_batch(s_ptrs, r_ptrs, o_ptrs);
            }

            for (size_t i = 0; i < s_ids.size(); ++i) {
                int s = s_ids[i];
                if (!active[(size_t)s]->slot.active) {
                    finish_slot(s, true, "");
                }
            }
        }
    }

    void handle_client(int fd) {
        std::string req;
        req.reserve(65536);
        char buf[8192];
        size_t hdr_end = std::string::npos;
        size_t content_len = 0;

        while (true) {
            ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
            if (n <= 0) break;
            req.append(buf, (size_t)n);
            if (hdr_end == std::string::npos) {
                hdr_end = req.find("\r\n\r\n");
                if (hdr_end != std::string::npos) {
                    // Parse Content-Length (case-insensitive)
                    std::string hdrs = req.substr(0, hdr_end);
                    for (char& c : hdrs) if (c >= 'A' && c <= 'Z') c = char(c - 'A' + 'a');
                    size_t cl = hdrs.find("content-length:");
                    if (cl != std::string::npos) {
                        content_len = (size_t)std::strtoull(hdrs.c_str() + cl + 15, nullptr, 10);
                    }
                }
            }
            if (hdr_end != std::string::npos && req.size() >= hdr_end + 4 + content_len) break;
            if (req.size() > (64ull << 20)) break;  // 64 MiB safety cap
        }

        if (hdr_end == std::string::npos) {
            ::close(fd);
            return;
        }

        std::string req_line = req.substr(0, req.find("\r\n"));
        std::string body = req.substr(hdr_end + 4, content_len);

        if (req_line.rfind("GET /health", 0) == 0) {
            srv_detail::send_http_json(fd, 200, "OK",
                engine_.is_sleeping() ? "{\"status\":\"sleeping\"}" : "{\"status\":\"ok\"}");
            ::close(fd);
            return;
        }
        if (req_line.rfind("POST /sleep", 0) == 0) {
            std::string serr;
            bool ok = engine_.sleep_level1(serr);
            srv_detail::send_http_json(fd, ok ? 200 : 500, ok ? "OK" : "Internal Server Error",
                ok ? "{\"status\":\"sleeping\",\"level\":1}" : ("{\"error\":" + srv_detail::json_escape(serr) + "}"));
            ::close(fd);
            return;
        }
        if (req_line.rfind("POST /wake_up", 0) == 0) {
            std::string werr;
            bool ok = engine_.wake_up(werr);
            srv_detail::send_http_json(fd, ok ? 200 : 500, ok ? "OK" : "Internal Server Error",
                ok ? "{\"status\":\"ok\"}" : ("{\"error\":" + srv_detail::json_escape(werr) + "}"));
            ::close(fd);
            return;
        }
        if (req_line.rfind("GET /v1/models", 0) == 0) {
            std::string json = "{\"object\":\"list\",\"data\":[{\"id\":" +
                               srv_detail::json_escape(cfg_.model_name) +
                               ",\"object\":\"model\"}]}";
            srv_detail::send_http_json(fd, 200, "OK", json);
            ::close(fd);
            return;
        }
        if (req_line.rfind("POST /v1/chat/completions", 0) != 0) {
            srv_detail::send_http_json(fd, 404, "Not Found", "{\"error\":\"not found\"}");
            ::close(fd);
            return;
        }

        auto job = std::make_shared<PendingJob>();
        job->t_start = std::chrono::steady_clock::now();
        job->req.max_new_tokens = srv_detail::extract_json_int(body, "max_tokens", 4096);
        job->req.preprocess = srv_detail::extract_json_bool(body, "preprocess", false);
        job->req.spec_k = srv_detail::extract_json_int(body, "spec_k", -1);
        job->req.image_size = srv_detail::extract_json_int(body, "image_size", engine_.options().image_size);
        bool stream = srv_detail::extract_json_bool(body, "stream", false);

        // Parse prompt text & optional base64 data URI image_url
        std::string text_prompt;
        if (!srv_detail::extract_json_str(body, "text", text_prompt)) {
            srv_detail::extract_json_str(body, "content", text_prompt);
        }
        std::string img_url;
        if (srv_detail::extract_json_str(body, "url", img_url)) {
            size_t comma = img_url.find("base64,");
            if (comma != std::string::npos) {
                std::vector<uint8_t> raw_bytes;
                std::string img_err;
                if (!srv_detail::base64_decode(img_url.substr(comma + 7), raw_bytes) ||
                    !load_image_memory(raw_bytes.data(), raw_bytes.size(), job->owned_image, img_err)) {
                    srv_detail::send_http_json(fd, 400, "Bad Request",
                                               "{\"error\":" + srv_detail::json_escape("invalid image: " + img_err) + "}");
                    ::close(fd);
                    return;
                }
                job->has_image = true;
                // Run CPU preprocess + 2048x2048 pad/normalize asynchronously on this HTTP worker thread
                // BEFORE locking q_mu_, so incoming images NEVER stall active GPU continuous-batching slots!
                auto tp0 = std::chrono::steady_clock::now();
                int sz = (job->req.image_size > 0) ? job->req.image_size : engine_.options().image_size;
                if (job->req.preprocess) {
                    RgbImage cleaned = preprocess_v2(job->owned_image);
                    pad_and_normalize_chw(cleaned, sz, job->prepped_chw);
                } else {
                    pad_and_normalize_chw(job->owned_image, sz, job->prepped_chw);
                }
                job->res.image_prep_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tp0).count();
                // Free raw RGB buffer early once normalized float32 CHW tensor is ready
                job->owned_image.rgb.clear();
                job->owned_image.rgb.shrink_to_fit();
            }
        }
        if (text_prompt.empty()) {
            job->req.prompt = job->has_image ? "<image>\nFree SVG." : "";
        } else if (job->has_image && text_prompt.find("<image>") == std::string::npos) {
            job->req.prompt = "<image>\n" + text_prompt;
        } else {
            job->req.prompt = text_prompt;
        }

        if (stream) {
            std::string hdr =
                "HTTP/1.1 200 OK\r\n"
                "Content-Type: text/event-stream\r\n"
                "Cache-Control: no-cache\r\n"
                "Connection: close\r\n\r\n";
            srv_detail::send_all(fd, hdr.data(), hdr.size());
            job->req.on_token = [fd, model = cfg_.model_name, left = &job->left](const std::string& piece) {  // `left` lives in the job that owns this
                std::string chunk = "data: {\"id\":\"chatcmpl-strata\",\"object\":\"chat.completion.chunk\","
                                    "\"model\":" + srv_detail::json_escape(model) + ","
                                    "\"choices\":[{\"index\":0,\"delta\":{\"content\":" +
                                    srv_detail::json_escape(piece) + "},\"finish_reason\":null}]}\n\n";
                if (!srv_detail::send_all(fd, chunk.data(), chunk.size())) left->store(true);
            };
        }

        {
            std::lock_guard<std::mutex> lk(q_mu_);
            queue_.push_back(job);
        }
        cv_.notify_one();

        {
            std::unique_lock<std::mutex> jlk(job->m);
            job->cv.wait(jlk, [&]() { return job->done; });
        }

        if (!job->ok) {
            if (!stream) {
                srv_detail::send_http_json(fd, 500, "Internal Server Error",
                                           "{\"error\":" + srv_detail::json_escape(job->err) + "}");
            }
            ::close(fd);
            return;
        }

        if (stream) {
            std::string fin = "data: {\"id\":\"chatcmpl-strata\",\"object\":\"chat.completion.chunk\","
                              "\"model\":" + srv_detail::json_escape(cfg_.model_name) + ","
                              "\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":" +
                              std::string(job->res.hit_eos ? "\"stop\"" : "\"length\"") + "}]}\n\n"
                              "data: [DONE]\n\n";
            srv_detail::send_all(fd, fin.data(), fin.size());
        } else {
            std::ostringstream os;
            os << "{\"id\":\"chatcmpl-strata\",\"object\":\"chat.completion\","
               << "\"model\":" << srv_detail::json_escape(cfg_.model_name) << ","
               << "\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":"
               << srv_detail::json_escape(job->res.text) << "},\"finish_reason\":"
               << (job->res.hit_eos ? "\"stop\"" : "\"length\"") << "}],"
               << "\"usage\":{\"prompt_tokens\":" << job->res.prompt_tokens
               << ",\"completion_tokens\":" << job->res.completion_tokens
               << ",\"total_tokens\":" << (job->res.prompt_tokens + job->res.completion_tokens) << "},"
               << "\"strata_timing\":{\"vision_ms\":" << job->res.vision_ms
               << ",\"prefill_ms\":" << job->res.prefill_ms
               << ",\"decode_ms\":" << job->res.decode_ms
               << ",\"decode_steps\":" << job->res.decode_steps
               << ",\"draft_accepted\":" << job->res.draft_accepted << "}}";
            srv_detail::send_http_json(fd, 200, "OK", os.str());
        }
        ::close(fd);
    }

    DsocrEngine& engine_;
    ServerConfig cfg_;
    std::atomic<bool> running_{false};
    std::mutex q_mu_;
    std::condition_variable cv_;
    std::deque<std::shared_ptr<PendingJob>> queue_;
};

}  // namespace strata::dsocr
