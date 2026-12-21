// engine/src/dsocr/dsocr_tokenizer.hpp - Self-contained HuggingFace tokenizer.json BPE codec for DeepseekOCR / Unlimited-SVG.
// Handles:
//   - All added_tokens (special & non-special, e.g. <image>=128815 and Unlimited-SVG's 3,463 SVG decimal tokens) via longest-leftmost trie
//   - DeepSeek 3-stage pre-tokenizer: \p{N}{1,3}, CJK runs, punct+alpha / alpha / punct+nl / whitespace
//   - GPT-2 byte-level BPE encoding (O(n log n) min-heap merges) & exact UTF-8 decoding
//   - Prompt builder with <image> expansion -> [BOS=0, ...text..., 128815 * N_vis, ...text...]
#pragma once

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <queue>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace strata::dsocr {

class DsocrTokenizer {
public:
    bool load(const std::string& model_dir_or_file, std::string& err) {
        std::string path = model_dir_or_file;
        if (path.size() < 14 || path.compare(path.size() - 14, 14, "tokenizer.json") != 0) {
            path += "/tokenizer.json";
        }
        std::ifstream f(path, std::ios::binary);
        if (!f) {
            err = "cannot open " + path;
            return false;
        }
        std::string raw((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
        return load_from_json(raw, err);
    }

    bool load_from_json(const std::string& raw, std::string& err) {
        init_gpt2_byte_tables();
        id_to_piece_.clear();
        id_to_utf8_.clear();
        piece_to_id_.clear();
        merge_ranks_.clear();
        trie_.clear();
        trie_.emplace_back();  // root = 0

        // 1. Parse "added_tokens" array
        {
            size_t p = find_top_key(raw, "added_tokens");
            if (p != std::string::npos) {
                p = skip_ws(raw, p);
                if (p < raw.size() && raw[p] == '[') {
                    ++p;
                    while (p < raw.size()) {
                        p = skip_ws(raw, p);
                        if (p >= raw.size() || raw[p] == ']') break;
                        if (raw[p] == ',') { ++p; continue; }
                        if (raw[p] != '{') break;
                        int32_t id = -1;
                        std::string content;
                        bool special = false;
                        size_t end_obj = parse_added_token_obj(raw, p, id, content, special);
                        if (end_obj == std::string::npos) { err = "malformed added_tokens entry"; return false; }
                        p = end_obj;
                        if (id >= 0 && !content.empty()) {
                            ensure_id_capacity(id);
                            id_to_piece_[id] = content;
                            id_to_utf8_[id] = special ? content : content;
                            is_special_[id] = special ? 1 : 0;
                            insert_added_trie(content, id);
                            if (content == "<image>") image_token_id_ = id;
                            else if (content == "<｜begin▁of▁sentence｜>") bos_token_id_ = id;
                            else if (content == "<｜end▁of▁sentence｜>") eos_token_id_ = id;
                        }
                    }
                }
            }
        }

        // 2. Parse "model" -> "vocab" and "merges"
        size_t model_pos = find_top_key(raw, "model");
        if (model_pos == std::string::npos) {
            err = "tokenizer.json missing \"model\" section";
            return false;
        }

        // 2a. vocab
        size_t vp = find_key_in_object(raw, model_pos, "vocab");
        if (vp == std::string::npos) {
            err = "tokenizer.json missing model.vocab";
            return false;
        }
        vp = skip_ws(raw, vp);
        if (vp >= raw.size() || raw[vp] != '{') { err = "model.vocab is not an object"; return false; }
        ++vp;
        piece_to_id_.reserve(140000);
        while (vp < raw.size()) {
            vp = skip_ws(raw, vp);
            if (vp >= raw.size() || raw[vp] == '}') { ++vp; break; }
            if (raw[vp] == ',') { ++vp; continue; }
            std::string tok;
            if (!parse_json_string(raw, vp, tok)) { err = "malformed vocab key"; return false; }
            vp = skip_ws(raw, vp);
            if (vp >= raw.size() || raw[vp] != ':') { err = "expected ':' in vocab"; return false; }
            ++vp;
            vp = skip_ws(raw, vp);
            int32_t id = 0;
            if (!parse_json_int(raw, vp, id)) { err = "malformed vocab id"; return false; }
            ensure_id_capacity(id);
            if (id_to_piece_[id].empty()) {
                id_to_piece_[id] = tok;
                id_to_utf8_[id] = bpe_piece_to_utf8(tok);
            }
            piece_to_id_[tok] = id;
        }

        // Populate byte_to_id_ for fallback single-byte BPE tokens
        for (int b = 0; b < 256; ++b) {
            auto it = piece_to_id_.find(byte_to_bpe_[b]);
            byte_to_id_[b] = (it != piece_to_id_.end()) ? it->second : -1;
        }

        // Check digit0 ('0'..'9' contiguous)
        digit0_ = -1;
        bool contig = true;
        int d0 = -1;
        for (int d = 0; d < 10; ++d) {
            std::string s(1, char('0' + d));
            auto it = piece_to_id_.find(s);
            if (it == piece_to_id_.end()) { contig = false; break; }
            if (d == 0) d0 = it->second;
            else if (it->second != d0 + d) { contig = false; break; }
        }
        if (contig) digit0_ = d0;

        // 2b. merges (supports both ["a", "b"] arrays and "a b" strings)
        size_t mp = find_key_in_object(raw, model_pos, "merges");
        if (mp == std::string::npos) {
            err = "tokenizer.json missing model.merges";
            return false;
        }
        mp = skip_ws(raw, mp);
        if (mp >= raw.size() || raw[mp] != '[') { err = "model.merges is not an array"; return false; }
        ++mp;
        merge_ranks_.reserve(160000);
        uint32_t rank = 0;
        while (mp < raw.size()) {
            mp = skip_ws(raw, mp);
            if (mp >= raw.size() || raw[mp] == ']') { ++mp; break; }
            if (raw[mp] == ',') { ++mp; continue; }
            std::string a, b;
            if (raw[mp] == '[') {
                ++mp;
                mp = skip_ws(raw, mp);
                if (!parse_json_string(raw, mp, a)) { err = "malformed merge[0]"; return false; }
                mp = skip_ws(raw, mp);
                if (mp < raw.size() && raw[mp] == ',') ++mp;
                mp = skip_ws(raw, mp);
                if (!parse_json_string(raw, mp, b)) { err = "malformed merge[1]"; return false; }
                mp = skip_ws(raw, mp);
                if (mp < raw.size() && raw[mp] == ']') ++mp;
            } else if (raw[mp] == '"') {
                std::string line;
                if (!parse_json_string(raw, mp, line)) { err = "malformed merge string"; return false; }
                size_t sp = line.find(' ');
                if (sp != std::string::npos) {
                    a = line.substr(0, sp);
                    b = line.substr(sp + 1);
                }
            } else {
                err = "unexpected token in model.merges";
                return false;
            }
            auto ita = piece_to_id_.find(a);
            auto itb = piece_to_id_.find(b);
            auto itab = piece_to_id_.find(a + b);
            if (ita != piece_to_id_.end() && itb != piece_to_id_.end() && itab != piece_to_id_.end()) {
                uint64_t key = (uint64_t(uint32_t(ita->second)) << 32) | uint32_t(itb->second);
                merge_ranks_.emplace(key, MergeVal{rank, itab->second});
            }
            ++rank;
        }

        ready_ = true;
        return true;
    }

    bool ready() const { return ready_; }
    size_t vocab_size() const { return id_to_piece_.size(); }
    int32_t bos_id() const { return bos_token_id_; }
    int32_t eos_id() const { return eos_token_id_; }
    int32_t image_id() const { return image_token_id_; }
    int32_t digit0() const { return digit0_; }

    std::string decode_token(int32_t id, bool skip_special = true) const {
        if (id < 0 || (size_t)id >= id_to_utf8_.size()) return {};
        if (skip_special && is_special_[id]) return {};
        return id_to_utf8_[id];
    }

    std::string decode(const int32_t* ids, size_t n, bool skip_special = true) const {
        std::string out;
        out.reserve(n * 4);
        for (size_t i = 0; i < n; ++i) {
            int32_t id = ids[i];
            if (id < 0 || (size_t)id >= id_to_utf8_.size()) continue;
            if (skip_special && is_special_[id]) continue;
            out += id_to_utf8_[id];
        }
        return out;
    }

    std::string decode(const std::vector<int32_t>& ids, bool skip_special = true) const {
        return decode(ids.data(), ids.size(), skip_special);
    }

    // Encode text WITHOUT adding BOS/EOS; handles all added_tokens + DeepSeek pre-tokenizer + BPE.
    std::vector<int32_t> encode(std::string_view text) const {
        std::vector<int32_t> out;
        out.reserve(text.size() / 2 + 8);
        size_t pos = 0;
        size_t plain_start = 0;
        while (pos < text.size()) {
            int32_t matched_id = -1;
            size_t matched_len = 0;
            if (match_added_trie(text, pos, matched_id, matched_len)) {
                if (pos > plain_start) {
                    encode_plain(text.substr(plain_start, pos - plain_start), out);
                }
                out.push_back(matched_id);
                pos += matched_len;
                plain_start = pos;
            } else {
                ++pos;
            }
        }
        if (pos > plain_start) {
            encode_plain(text.substr(plain_start, pos - plain_start), out);
        }
        return out;
    }

    // Build exact Unlimited-SVG / DeepSeek-OCR prompt:
    //   [BOS=0] + text_before_<image> + [image_token_id * num_vision_tokens] + text_after_<image>
    // Also returns images_seq_mask (1 at vision positions, 0 at text positions).
    void build_vision_prompt(std::string_view prompt,
                             int num_vision_tokens,
                             std::vector<int32_t>& input_ids,
                             std::vector<uint8_t>& image_mask) const {
        input_ids.clear();
        image_mask.clear();
        input_ids.push_back(bos_token_id_);
        image_mask.push_back(0);

        constexpr std::string_view kImgTag = "<image>";
        size_t tag_pos = prompt.find(kImgTag);
        if (tag_pos == std::string_view::npos) {
            auto toks = encode(prompt);
            input_ids.insert(input_ids.end(), toks.begin(), toks.end());
            image_mask.resize(input_ids.size(), 0);
            return;
        }
        auto before = encode(prompt.substr(0, tag_pos));
        input_ids.insert(input_ids.end(), before.begin(), before.end());
        image_mask.insert(image_mask.end(), before.size(), 0);

        input_ids.insert(input_ids.end(), (size_t)num_vision_tokens, image_token_id_);
        image_mask.insert(image_mask.end(), (size_t)num_vision_tokens, 1);

        auto after = encode(prompt.substr(tag_pos + kImgTag.size()));
        input_ids.insert(input_ids.end(), after.begin(), after.end());
        image_mask.insert(image_mask.end(), after.size(), 0);
    }

private:
    struct MergeVal {
        uint32_t rank;
        int32_t merged_id;
    };

    struct TrieNode {
        int32_t token_id = -1;
        std::vector<std::pair<uint8_t, int32_t>> next;

        int32_t find_child(uint8_t c) const {
            for (const auto& kv : next) {
                if (kv.first == c) return kv.second;
            }
            return -1;
        }
    };

    bool ready_ = false;
    int32_t bos_token_id_ = 0;
    int32_t eos_token_id_ = 1;
    int32_t image_token_id_ = 128815;
    int32_t digit0_ = -1;

    std::string byte_to_bpe_[256];
    std::unordered_map<uint32_t, uint8_t> bpe_cp_to_byte_;
    int32_t byte_to_id_[256]{};

    std::vector<std::string> id_to_piece_;
    std::vector<std::string> id_to_utf8_;
    std::vector<uint8_t> is_special_;
    std::unordered_map<std::string, int32_t> piece_to_id_;
    std::unordered_map<uint64_t, MergeVal> merge_ranks_;
    std::vector<TrieNode> trie_;

    void ensure_id_capacity(int32_t id) {
        if ((size_t)id >= id_to_piece_.size()) {
            size_t n = (size_t)id + 1;
            id_to_piece_.resize(n);
            id_to_utf8_.resize(n);
            is_special_.resize(n, 0);
        }
    }

    void insert_added_trie(const std::string& s, int32_t id) {
        int32_t cur = 0;
        for (unsigned char c : s) {
            int32_t nxt = trie_[cur].find_child(c);
            if (nxt < 0) {
                nxt = (int32_t)trie_.size();
                trie_[cur].next.push_back({c, nxt});
                trie_.emplace_back();
            }
            cur = nxt;
        }
        trie_[cur].token_id = id;
    }

    bool match_added_trie(std::string_view text, size_t pos, int32_t& out_id, size_t& out_len) const {
        int32_t cur = 0;
        int32_t best_id = -1;
        size_t best_len = 0;
        for (size_t i = pos; i < text.size(); ++i) {
            int32_t nxt = trie_[cur].find_child((uint8_t)text[i]);
            if (nxt < 0) break;
            cur = nxt;
            if (trie_[cur].token_id >= 0) {
                best_id = trie_[cur].token_id;
                best_len = i - pos + 1;
            }
        }
        if (best_id >= 0) {
            out_id = best_id;
            out_len = best_len;
            return true;
        }
        return false;
    }

    static std::string cp_to_utf8(uint32_t cp) {
        std::string s;
        if (cp < 0x80) {
            s.push_back((char)cp);
        } else if (cp < 0x800) {
            s.push_back((char)(0xC0 | (cp >> 6)));
            s.push_back((char)(0x80 | (cp & 0x3F)));
        } else if (cp < 0x10000) {
            s.push_back((char)(0xE0 | (cp >> 12)));
            s.push_back((char)(0x80 | ((cp >> 6) & 0x3F)));
            s.push_back((char)(0x80 | (cp & 0x3F)));
        } else {
            s.push_back((char)(0xF0 | (cp >> 18)));
            s.push_back((char)(0x80 | ((cp >> 12) & 0x3F)));
            s.push_back((char)(0x80 | ((cp >> 6) & 0x3F)));
            s.push_back((char)(0x80 | (cp & 0x3F)));
        }
        return s;
    }

    void init_gpt2_byte_tables() {
        bpe_cp_to_byte_.clear();
        bool direct[256] = {};
        for (int b = 33; b <= 126; ++b) direct[b] = true;
        for (int b = 161; b <= 172; ++b) direct[b] = true;
        for (int b = 174; b <= 255; ++b) direct[b] = true;
        uint32_t n = 0;
        for (int b = 0; b < 256; ++b) {
            uint32_t cp = direct[b] ? (uint32_t)b : (256u + n++);
            byte_to_bpe_[b] = cp_to_utf8(cp);
            bpe_cp_to_byte_[cp] = (uint8_t)b;
        }
    }

    static size_t decode_utf8_cp(std::string_view s, size_t i, uint32_t& cp) {
        unsigned char c0 = (unsigned char)s[i];
        if (c0 < 0x80) { cp = c0; return 1; }
        if ((c0 & 0xE0) == 0xC0 && i + 1 < s.size()) {
            cp = ((c0 & 0x1F) << 6) | ((unsigned char)s[i + 1] & 0x3F);
            return 2;
        }
        if ((c0 & 0xF0) == 0xE0 && i + 2 < s.size()) {
            cp = ((c0 & 0x0F) << 12) | (((unsigned char)s[i + 1] & 0x3F) << 6) | ((unsigned char)s[i + 2] & 0x3F);
            return 3;
        }
        if ((c0 & 0xF8) == 0xF0 && i + 3 < s.size()) {
            cp = ((c0 & 0x07) << 18) | (((unsigned char)s[i + 1] & 0x3F) << 12) |
                 (((unsigned char)s[i + 2] & 0x3F) << 6) | ((unsigned char)s[i + 3] & 0x3F);
            return 4;
        }
        cp = c0;
        return 1;
    }

    std::string bpe_piece_to_utf8(std::string_view piece) const {
        std::string out;
        out.reserve(piece.size());
        size_t i = 0;
        while (i < piece.size()) {
            uint32_t cp = 0;
            size_t adv = decode_utf8_cp(piece, i, cp);
            auto it = bpe_cp_to_byte_.find(cp);
            if (it != bpe_cp_to_byte_.end()) {
                out.push_back((char)it->second);
            } else {
                out.append(piece.substr(i, adv));
            }
            i += adv;
        }
        return out;
    }

    // Minimal Unicode helpers for DeepSeek's 3-stage pre-tokenizer
    static bool is_ascii_digit(uint32_t cp) { return cp >= '0' && cp <= '9'; }
    static bool is_ascii_alpha(uint32_t cp) { return (cp >= 'A' && cp <= 'Z') || (cp >= 'a' && cp <= 'z'); }
    static bool is_ascii_punct(uint32_t cp) {
        return (cp >= 33 && cp <= 47) || (cp >= 58 && cp <= 64) ||
               (cp >= 91 && cp <= 96) || (cp >= 123 && cp <= 126);
    }
    static bool is_cjk(uint32_t cp) {
        return (cp >= 0x4E00 && cp <= 0x9FA5) || (cp >= 0x3040 && cp <= 0x309F) || (cp >= 0x30A0 && cp <= 0x30FF);
    }
    static bool is_ws(uint32_t cp) { return cp == ' ' || cp == '\t' || cp == '\n' || cp == '\r' || cp == '\f' || cp == '\v'; }
    static bool is_letter(uint32_t cp) {
        if (is_ascii_alpha(cp)) return true;
        if (cp >= 0xC0 && cp <= 0x2AF) return true;
        if (cp >= 0x370 && cp <= 0x1FFF) return true;
        if (cp >= 0xAC00 && cp <= 0xD7AF) return true;  // Hangul
        return false;
    }

    // Stage 1 + Stage 2 + Stage 3 pre-tokenizer matching tokenizer.json Sequence
    void encode_plain(std::string_view text, std::vector<int32_t>& out) const {
        // Stage 1: isolate \p{N}{1,3}
        std::vector<std::pair<std::string_view, bool>> s1;
        size_t i = 0, seg_start = 0;
        while (i < text.size()) {
            if (is_ascii_digit((unsigned char)text[i])) {
                if (i > seg_start) s1.push_back({text.substr(seg_start, i - seg_start), false});
                size_t j = i;
                while (j < text.size() && (j - i) < 3 && is_ascii_digit((unsigned char)text[j])) ++j;
                s1.push_back({text.substr(i, j - i), true});
                i = seg_start = j;
            } else {
                ++i;
            }
        }
        if (i > seg_start) s1.push_back({text.substr(seg_start, i - seg_start), false});

        // Stage 2: isolate CJK runs on non-isolated segments
        std::vector<std::pair<std::string_view, bool>> s2;
        for (const auto& [sv, iso] : s1) {
            if (iso) { s2.push_back({sv, true}); continue; }
            size_t p = 0, st = 0;
            while (p < sv.size()) {
                uint32_t cp = 0;
                size_t adv = decode_utf8_cp(sv, p, cp);
                if (is_cjk(cp)) {
                    if (p > st) s2.push_back({sv.substr(st, p - st), false});
                    size_t q = p + adv;
                    while (q < sv.size()) {
                        uint32_t cp2 = 0;
                        size_t adv2 = decode_utf8_cp(sv, q, cp2);
                        if (!is_cjk(cp2)) break;
                        q += adv2;
                    }
                    s2.push_back({sv.substr(p, q - p), true});
                    p = st = q;
                } else {
                    p += adv;
                }
            }
            if (p > st) s2.push_back({sv.substr(st, p - st), false});
        }

        // Stage 3: DeepSeek regex split on remaining segments -> BPE each piece
        for (const auto& [sv, iso] : s2) {
            if (iso) {
                bpe_encode_chunk(sv, out);
                continue;
            }
            size_t p = 0;
            while (p < sv.size()) {
                uint32_t cp = 0;
                size_t adv = decode_utf8_cp(sv, p, cp);

                // Alt 1: [ASCII_PUNCT][A-Za-z]+
                if (is_ascii_punct(cp) && p + adv < sv.size() && is_ascii_alpha((unsigned char)sv[p + adv])) {
                    size_t q = p + adv;
                    while (q < sv.size() && is_ascii_alpha((unsigned char)sv[q])) ++q;
                    bpe_encode_chunk(sv.substr(p, q - p), out);
                    p = q;
                    continue;
                }

                // Alt 2: [^\r\n\p{L}\p{P}\p{S}]?[\p{L}\p{M}]+
                if (is_letter(cp)) {
                    size_t q = p + adv;
                    while (q < sv.size()) {
                        uint32_t cp2 = 0;
                        size_t adv2 = decode_utf8_cp(sv, q, cp2);
                        if (!is_letter(cp2)) break;
                        q += adv2;
                    }
                    bpe_encode_chunk(sv.substr(p, q - p), out);
                    p = q;
                    continue;
                }
                if (cp != '\r' && cp != '\n' && !is_ascii_punct(cp) && p + adv < sv.size()) {
                    uint32_t cp_next = 0;
                    size_t adv_next = decode_utf8_cp(sv, p + adv, cp_next);
                    if (is_letter(cp_next)) {
                        size_t q = p + adv + adv_next;
                        while (q < sv.size()) {
                            uint32_t cp2 = 0;
                            size_t adv2 = decode_utf8_cp(sv, q, cp2);
                            if (!is_letter(cp2)) break;
                            q += adv2;
                        }
                        bpe_encode_chunk(sv.substr(p, q - p), out);
                        p = q;
                        continue;
                    }
                }

                // Alt 3:  ?[\p{P}\p{S}]+[\r\n]*
                if (is_ascii_punct(cp) || (cp == ' ' && p + 1 < sv.size() && is_ascii_punct((unsigned char)sv[p + 1]))) {
                    size_t q = (cp == ' ') ? p + 1 : p;
                    while (q < sv.size() && is_ascii_punct((unsigned char)sv[q])) ++q;
                    while (q < sv.size() && (sv[q] == '\r' || sv[q] == '\n')) ++q;
                    bpe_encode_chunk(sv.substr(p, q - p), out);
                    p = q;
                    continue;
                }

                // Alt 4: \s*[\r\n]+
                if (is_ws(cp)) {
                    size_t q = p;
                    size_t last_nl = std::string::npos;
                    while (q < sv.size() && is_ws((unsigned char)sv[q])) {
                        if (sv[q] == '\r' || sv[q] == '\n') last_nl = q;
                        ++q;
                    }
                    if (last_nl != std::string::npos) {
                        bpe_encode_chunk(sv.substr(p, last_nl - p + 1), out);
                        p = last_nl + 1;
                        continue;
                    }
                    // Alt 5: \s+(?!\S) vs Alt 6: \s+
                    if (q < sv.size() && (q - p) > 1) {
                        bpe_encode_chunk(sv.substr(p, q - p - 1), out);
                        p = q - 1;
                    } else {
                        bpe_encode_chunk(sv.substr(p, q - p), out);
                        p = q;
                    }
                    continue;
                }

                // Fallback: single codepoint
                bpe_encode_chunk(sv.substr(p, adv), out);
                p += adv;
            }
        }
    }

    void bpe_encode_chunk(std::string_view chunk, std::vector<int32_t>& out) const {
        if (chunk.empty()) return;
        // Fast path: whole byte-level chunk directly in vocab (valid when no merges override or length 1)
        if (chunk.size() == 1) {
            int32_t id = byte_to_id_[(unsigned char)chunk[0]];
            if (id >= 0) out.push_back(id);
            return;
        }
        struct Node {
            int32_t id;
            int prev;
            int next;
            bool alive;
        };
        std::vector<Node> nodes(chunk.size());
        for (size_t i = 0; i < chunk.size(); ++i) {
            nodes[i] = {byte_to_id_[(unsigned char)chunk[i]], (int)i - 1, (i + 1 < chunk.size()) ? (int)i + 1 : -1, true};
        }

        struct Cand {
            uint32_t rank;
            int pos;
            int32_t left_id;
            int32_t right_id;
            int32_t merged_id;
            bool operator>(const Cand& o) const {
                if (rank != o.rank) return rank > o.rank;
                return pos > o.pos;
            }
        };
        std::priority_queue<Cand, std::vector<Cand>, std::greater<Cand>> pq;
        auto push_pair = [&](int pos) {
            if (pos < 0 || !nodes[pos].alive) return;
            int nxt = nodes[pos].next;
            if (nxt < 0 || !nodes[nxt].alive) return;
            uint64_t key = (uint64_t(uint32_t(nodes[pos].id)) << 32) | uint32_t(nodes[nxt].id);
            auto it = merge_ranks_.find(key);
            if (it != merge_ranks_.end()) {
                pq.push({it->second.rank, pos, nodes[pos].id, nodes[nxt].id, it->second.merged_id});
            }
        };
        for (size_t i = 0; i + 1 < chunk.size(); ++i) push_pair((int)i);

        while (!pq.empty()) {
            Cand c = pq.top();
            pq.pop();
            if (!nodes[c.pos].alive) continue;
            int nxt = nodes[c.pos].next;
            if (nxt < 0 || !nodes[nxt].alive) continue;
            if (nodes[c.pos].id != c.left_id || nodes[nxt].id != c.right_id) continue;

            nodes[c.pos].id = c.merged_id;
            int nn = nodes[nxt].next;
            nodes[c.pos].next = nn;
            if (nn >= 0) nodes[nn].prev = c.pos;
            nodes[nxt].alive = false;

            push_pair(nodes[c.pos].prev);
            push_pair(c.pos);
        }

        for (int i = 0; i >= 0; i = nodes[i].next) {
            if (nodes[i].alive && nodes[i].id >= 0) out.push_back(nodes[i].id);
        }
    }

    // Minimal fast JSON parsing helpers
    static size_t skip_ws(const std::string& s, size_t p) {
        while (p < s.size() && (s[p] == ' ' || s[p] == '\t' || s[p] == '\n' || s[p] == '\r')) ++p;
        return p;
    }

    static bool parse_json_string(const std::string& s, size_t& p, std::string& out) {
        out.clear();
        if (p >= s.size() || s[p] != '"') return false;
        ++p;
        while (p < s.size()) {
            char c = s[p++];
            if (c == '"') return true;
            if (c == '\\') {
                if (p >= s.size()) return false;
                char e = s[p++];
                switch (e) {
                    case '"': out.push_back('"'); break;
                    case '\\': out.push_back('\\'); break;
                    case '/': out.push_back('/'); break;
                    case 'b': out.push_back('\b'); break;
                    case 'f': out.push_back('\f'); break;
                    case 'n': out.push_back('\n'); break;
                    case 'r': out.push_back('\r'); break;
                    case 't': out.push_back('\t'); break;
                    case 'u': {
                        if (p + 4 > s.size()) return false;
                        uint32_t cp = 0;
                        for (int k = 0; k < 4; ++k) {
                            char h = s[p++];
                            cp <<= 4;
                            if (h >= '0' && h <= '9') cp |= (uint32_t)(h - '0');
                            else if (h >= 'a' && h <= 'f') cp |= (uint32_t)(h - 'a' + 10);
                            else if (h >= 'A' && h <= 'F') cp |= (uint32_t)(h - 'A' + 10);
                            else return false;
                        }
                        if (cp >= 0xD800 && cp <= 0xDBFF && p + 6 <= s.size() && s[p] == '\\' && s[p + 1] == 'u') {
                            p += 2;
                            uint32_t lo = 0;
                            for (int k = 0; k < 4; ++k) {
                                char h = s[p++];
                                lo <<= 4;
                                if (h >= '0' && h <= '9') lo |= (uint32_t)(h - '0');
                                else if (h >= 'a' && h <= 'f') lo |= (uint32_t)(h - 'a' + 10);
                                else if (h >= 'A' && h <= 'F') lo |= (uint32_t)(h - 'A' + 10);
                                else return false;
                            }
                            cp = 0x10000 + (((cp - 0xD800) << 10) | (lo - 0xDC00));
                        }
                        out += cp_to_utf8(cp);
                        break;
                    }
                    default: out.push_back(e); break;
                }
            } else {
                out.push_back(c);
            }
        }
        return false;
    }

    static bool parse_json_int(const std::string& s, size_t& p, int32_t& out) {
        bool neg = false;
        if (p < s.size() && s[p] == '-') { neg = true; ++p; }
        if (p >= s.size() || s[p] < '0' || s[p] > '9') return false;
        int64_t v = 0;
        while (p < s.size() && s[p] >= '0' && s[p] <= '9') {
            v = v * 10 + (s[p++] - '0');
        }
        out = (int32_t)(neg ? -v : v);
        return true;
    }

    static size_t skip_json_value(const std::string& s, size_t p) {
        p = skip_ws(s, p);
        if (p >= s.size()) return std::string::npos;
        if (s[p] == '"') {
            ++p;
            while (p < s.size()) {
                if (s[p] == '\\') { p += 2; continue; }
                if (s[p] == '"') return p + 1;
                ++p;
            }
            return std::string::npos;
        }
        if (s[p] == '{' || s[p] == '[') {
            int depth = 0;
            bool in_str = false;
            while (p < s.size()) {
                char c = s[p++];
                if (in_str) {
                    if (c == '\\') ++p;
                    else if (c == '"') in_str = false;
                } else {
                    if (c == '"') in_str = true;
                    else if (c == '{' || c == '[') ++depth;
                    else if (c == '}' || c == ']') {
                        if (--depth == 0) return p;
                    }
                }
            }
            return std::string::npos;
        }
        while (p < s.size() && s[p] != ',' && s[p] != '}' && s[p] != ']' &&
               s[p] != ' ' && s[p] != '\n' && s[p] != '\r' && s[p] != '\t') ++p;
        return p;
    }

    static size_t find_key_in_object(const std::string& s, size_t obj_start, const char* target) {
        size_t p = skip_ws(s, obj_start);
        if (p >= s.size() || s[p] != '{') return std::string::npos;
        ++p;
        while (p < s.size()) {
            p = skip_ws(s, p);
            if (p >= s.size() || s[p] == '}') return std::string::npos;
            if (s[p] == ',') { ++p; continue; }
            std::string key;
            if (!parse_json_string(s, p, key)) return std::string::npos;
            p = skip_ws(s, p);
            if (p >= s.size() || s[p] != ':') return std::string::npos;
            ++p;
            if (key == target) return skip_ws(s, p);
            p = skip_json_value(s, p);
            if (p == std::string::npos) return std::string::npos;
        }
        return std::string::npos;
    }

    static size_t find_top_key(const std::string& s, const char* target) {
        return find_key_in_object(s, 0, target);
    }

    static size_t parse_added_token_obj(const std::string& s, size_t p,
                                        int32_t& id, std::string& content, bool& special) {
        ++p;  // skip '{'
        while (p < s.size()) {
            p = skip_ws(s, p);
            if (p >= s.size()) return std::string::npos;
            if (s[p] == '}') return p + 1;
            if (s[p] == ',') { ++p; continue; }
            std::string k;
            if (!parse_json_string(s, p, k)) return std::string::npos;
            p = skip_ws(s, p);
            if (p >= s.size() || s[p] != ':') return std::string::npos;
            ++p;
            p = skip_ws(s, p);
            if (k == "id") {
                if (!parse_json_int(s, p, id)) return std::string::npos;
            } else if (k == "content") {
                if (!parse_json_string(s, p, content)) return std::string::npos;
            } else if (k == "special") {
                if (s.compare(p, 4, "true") == 0) { special = true; p += 4; }
                else if (s.compare(p, 5, "false") == 0) { special = false; p += 5; }
                else return std::string::npos;
            } else {
                p = skip_json_value(s, p);
                if (p == std::string::npos) return std::string::npos;
            }
        }
        return std::string::npos;
    }
};

}  // namespace strata::dsocr
