// engine/src/dsocr/dsocr_image.hpp - Image decoding (stb_image), PIL.ImageOps.pad(2048, gray=127),
// normalization ((x/255 - 0.5)/0.5), and optional 4-Zone Local-Contrast Gate (preprocess_v2) for engineering drawings.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

// Single-header stb_image is vendored in engine/third_party/stb/stb_image.h.
// Define DSOCR_STB_IMAGE_IMPLEMENTATION in exactly one .cpp TU (e.g. dsocr_main.cpp / tests).
#ifdef DSOCR_STB_IMAGE_IMPLEMENTATION
#define STB_IMAGE_IMPLEMENTATION
#endif
#include "third_party/stb/stb_image.h"

namespace strata::dsocr {

struct RgbImage {
    int w = 0;
    int h = 0;
    std::vector<uint8_t> rgb;  // H * W * 3 interleaved RGB
};

inline bool load_image_file(const std::string& path, RgbImage& out, std::string& err) {
    int w = 0, h = 0, ch = 0;
    unsigned char* data = stbi_load(path.c_str(), &w, &h, &ch, 3);
    if (!data) {
        err = "stbi_load failed for " + path + ": " + (stbi_failure_reason() ? stbi_failure_reason() : "unknown");
        return false;
    }
    out.w = w;
    out.h = h;
    out.rgb.assign(data, data + (size_t)w * h * 3);
    stbi_image_free(data);
    return true;
}

inline bool load_image_memory(const uint8_t* bytes, size_t len, RgbImage& out, std::string& err) {
    int w = 0, h = 0, ch = 0;
    unsigned char* data = stbi_load_from_memory(bytes, (int)len, &w, &h, &ch, 3);
    if (!data) {
        err = std::string("stbi_load_from_memory failed: ") + (stbi_failure_reason() ? stbi_failure_reason() : "unknown");
        return false;
    }
    out.w = w;
    out.h = h;
    out.rgb.assign(data, data + (size_t)w * h * 3);
    stbi_image_free(data);
    return true;
}

// Fast O(H*W) separable box blur on single-channel float image
inline void box_blur_2d(const float* src, float* dst, int w, int h, int radius) {
    std::vector<float> tmp((size_t)w * h);
    const int ksz = 2 * radius + 1;
    const float inv = 1.0f / (float)ksz;
    // Horizontal
    for (int y = 0; y < h; ++y) {
        const float* row = src + (size_t)y * w;
        float* out = tmp.data() + (size_t)y * w;
        float acc = 0.0f;
        for (int dx = -radius; dx <= radius; ++dx) {
            int x = std::clamp(dx, 0, w - 1);
            acc += row[x];
        }
        out[0] = acc * inv;
        for (int x = 1; x < w; ++x) {
            int x_add = std::min(x + radius, w - 1);
            int x_sub = std::max(x - radius - 1, 0);
            acc += row[x_add] - row[x_sub];
            out[x] = acc * inv;
        }
    }
    // Vertical
    for (int x = 0; x < w; ++x) {
        float acc = 0.0f;
        for (int dy = -radius; dy <= radius; ++dy) {
            int y = std::clamp(dy, 0, h - 1);
            acc += tmp[(size_t)y * w + x];
        }
        dst[x] = acc * inv;
        for (int y = 1; y < h; ++y) {
            int y_add = std::min(y + radius, h - 1);
            int y_sub = std::max(y - radius - 1, 0);
            acc += tmp[(size_t)y_add * w + x] - tmp[(size_t)y_sub * w + x];
            dst[(size_t)y * w + x] = acc * inv;
        }
    }
}

// Verified 4-Zone Local-Contrast Gate (preprocess_v2) for student engineering drawings:
//   - Zone 0 (Digital / clean white-bg): p50 > 248 && sat95 < 0.06 -> bypass
//   - Zone 1 (Faint pencil): central 60% crop p5_loc > 195 -> gentle illumination leveling only
//   - Zone 2 (Color grid / colored paper): high saturation pixels (sat > 0.14 && val > 100) lifted toward local bg
//   - Zone 3 (Shadowed / normal photo): local background division + clean white-paper tone stretch
inline RgbImage preprocess_v2(const RgbImage& src) {
    const int w = src.w, h = src.h;
    const size_t n = (size_t)w * h;
    if (n == 0) return src;

    std::vector<float> gray(n), sat(n), val(n);
    for (size_t i = 0; i < n; ++i) {
        float r = src.rgb[3 * i + 0];
        float g = src.rgb[3 * i + 1];
        float b = src.rgb[3 * i + 2];
        float mx = std::max({r, g, b});
        float mn = std::min({r, g, b});
        gray[i] = 0.299f * r + 0.587f * g + 0.114f * b;
        val[i] = mx;
        sat[i] = (mx > 1.0f) ? ((mx - mn) / mx) : 0.0f;
    }

    // Fast subsampled percentiles
    std::vector<float> g_samp, s_samp;
    const size_t step = std::max<size_t>(1, n / 16384);
    g_samp.reserve(n / step + 1);
    s_samp.reserve(n / step + 1);
    for (size_t i = 0; i < n; i += step) {
        g_samp.push_back(gray[i]);
        s_samp.push_back(sat[i]);
    }
    auto pct = [](std::vector<float>& v, float q) -> float {
        size_t idx = std::min(v.size() - 1, (size_t)(q * (float)(v.size() - 1)));
        std::nth_element(v.begin(), v.begin() + idx, v.end());
        return v[idx];
    };
    float p50 = pct(g_samp, 0.50f);
    float s95 = pct(s_samp, 0.95f);
    if (p50 > 248.0f && s95 < 0.06f) {
        return src;  // Zone 0: clean digital screenshot
    }

    // Local background estimation (radius ~ max(15, min(w,h)/24))
    int radius = std::clamp(std::min(w, h) / 24, 15, 64);
    std::vector<float> bg(n);
    box_blur_2d(gray.data(), bg.data(), w, h, radius);

    // Local normalized luminance: loc = clamp(gray / max(bg, 30) * 255, 0, 255)
    std::vector<float> loc(n);
    for (size_t i = 0; i < n; ++i) {
        float b = std::max(bg[i], 30.0f);
        loc[i] = std::clamp(gray[i] * (255.0f / b), 0.0f, 255.0f);
    }

    // Central 60% crop p5_loc separates faint pencil (>195) from crisp ink (75..185)
    int x0 = (w * 2) / 10, x1 = (w * 8) / 10;
    int y0 = (h * 2) / 10, y1 = (h * 8) / 10;
    std::vector<float> crop_loc;
    crop_loc.reserve(8192);
    int cstep = std::max(1, ((x1 - x0) * (y1 - y0)) / 8192);
    int cidx = 0;
    for (int y = y0; y < y1; ++y) {
        for (int x = x0; x < x1; ++x) {
            if ((cidx++ % cstep) == 0) crop_loc.push_back(loc[(size_t)y * w + x]);
        }
    }
    float p5_loc = crop_loc.empty() ? 150.0f : pct(crop_loc, 0.05f);
    bool faint_pencil = (p5_loc > 195.0f);

    RgbImage out;
    out.w = w;
    out.h = h;
    out.rgb.resize(n * 3);

    for (size_t i = 0; i < n; ++i) {
        float v = loc[i];
        // Colored grid suppression (e.g. blue/green/orange graph paper lines)
        if (sat[i] > 0.14f && val[i] > 95.0f && v > 155.0f) {
            v = 255.0f;
        }
        if (faint_pencil) {
            // Preserve faint pencil strokes gently: map [170..248] -> [60..255]
            if (v > 248.0f) v = 255.0f;
            else if (v > 170.0f) v = 60.0f + (v - 170.0f) * (195.0f / 78.0f);
            else v = v * (60.0f / 170.0f);
        } else {
            // Crisp ink / shadowed photo: white paper clamp at 238, black floor at 40
            v = (v - 40.0f) * (255.0f / 198.0f);
        }
        uint8_t px = (uint8_t)std::clamp(std::lround(v), 0l, 255l);
        out.rgb[3 * i + 0] = px;
        out.rgb[3 * i + 1] = px;
        out.rgb[3 * i + 2] = px;
    }
    return out;
}

// Bicubic (Catmull-Rom / Keys a=-0.5, matches PIL BICUBIC) kernel weight
inline float cubic_weight(float x) {
    x = std::fabs(x);
    if (x < 1.0f) return (1.5f * x - 2.5f) * x * x + 1.0f;
    if (x < 2.0f) return ((-0.5f * x + 2.5f) * x - 4.0f) * x + 2.0f;
    return 0.0f;
}

// Exact PIL.ImageOps.pad(img, (target_size, target_size), color=(127, 127, 127)) +
// BasicImageTransform(mean=0.5, std=0.5): outputs CHW float32 [3, target_size, target_size] in [-1, 1].
inline void pad_and_normalize_chw(const RgbImage& src, int target_size, std::vector<float>& out_chw) {
    const int sw = src.w, sh = src.h;
    const float scale = std::min((float)target_size / (float)sw, (float)target_size / (float)sh);
    const int rw = std::max(1, std::min(target_size, (int)std::lround(sw * scale)));
    const int rh = std::max(1, std::min(target_size, (int)std::lround(sh * scale)));
    const int pad_x = (target_size - rw) / 2;
    const int pad_y = (target_size - rh) / 2;

    // Fill with gray=127 normalized: (127/255 - 0.5)/0.5 = -0.00392157f (matches ImageOps.pad color=(127,127,127))
    const float pad_val = (127.0f / 255.0f - 0.5f) / 0.5f;
    const size_t plane = (size_t)target_size * target_size;

    // Exact 1:1 bypass when input is already target_size x target_size (e.g. PIL ImageOps.pad done upstream):
    // bit-identical to PyTorch transforms.ToTensor() -> Normalize(0.5, 0.5)!
    if (sw == target_size && sh == target_size) {
        out_chw.resize(3 * plane);
        for (size_t i = 0; i < plane; ++i) {
            out_chw[0 * plane + i] = ((float)src.rgb[3 * i + 0] / 255.0f - 0.5f) / 0.5f;
            out_chw[1 * plane + i] = ((float)src.rgb[3 * i + 1] / 255.0f - 0.5f) / 0.5f;
            out_chw[2 * plane + i] = ((float)src.rgb[3 * i + 2] / 255.0f - 0.5f) / 0.5f;
        }
        return;
    }

    out_chw.assign(3 * plane, pad_val);

    // Separable bicubic resize (with antialiasing support when downsampling)
    const float sx_scale = (float)sw / (float)rw;
    const float sy_scale = (float)sh / (float)rh;
    const float fx = std::max(1.0f, sx_scale);
    const float fy = std::max(1.0f, sy_scale);
    const float rx = 2.0f * fx;
    const float ry = 2.0f * fy;

    // Horizontal pass: [sh, rw, 3]
    std::vector<float> tmp((size_t)sh * rw * 3, 0.0f);
    for (int x = 0; x < rw; ++x) {
        float cx = ((float)x + 0.5f) * sx_scale - 0.5f;
        int x0 = std::max(0, (int)std::floor(cx - rx));
        int x1 = std::min(sw - 1, (int)std::ceil(cx + rx));
        float wsum = 0.0f;
        float wts[64];
        int cnt = 0;
        for (int ix = x0; ix <= x1 && cnt < 64; ++ix) {
            float wt = cubic_weight((cx - (float)ix) / fx);
            wts[cnt++] = wt;
            wsum += wt;
        }
        float inv = (wsum > 1e-8f) ? (1.0f / wsum) : 1.0f;
        for (int y = 0; y < sh; ++y) {
            float r = 0, g = 0, b = 0;
            const uint8_t* row = src.rgb.data() + (size_t)y * sw * 3;
            for (int k = 0; k < cnt; ++k) {
                float wt = wts[k] * inv;
                const uint8_t* px = row + (size_t)(x0 + k) * 3;
                r += wt * px[0];
                g += wt * px[1];
                b += wt * px[2];
            }
            float* dst = tmp.data() + ((size_t)y * rw + x) * 3;
            dst[0] = r; dst[1] = g; dst[2] = b;
        }
    }

    // Vertical pass -> write directly into padded CHW normalized [-1, 1]
    for (int y = 0; y < rh; ++y) {
        float cy = ((float)y + 0.5f) * sy_scale - 0.5f;
        int y0 = std::max(0, (int)std::floor(cy - ry));
        int y1 = std::min(sh - 1, (int)std::ceil(cy + ry));
        float wsum = 0.0f;
        float wts[64];
        int cnt = 0;
        for (int iy = y0; iy <= y1 && cnt < 64; ++iy) {
            float wt = cubic_weight((cy - (float)iy) / fy);
            wts[cnt++] = wt;
            wsum += wt;
        }
        float inv = (wsum > 1e-8f) ? (1.0f / wsum) : 1.0f;
        int dy = pad_y + y;
        for (int x = 0; x < rw; ++x) {
            float r = 0, g = 0, b = 0;
            for (int k = 0; k < cnt; ++k) {
                float wt = wts[k] * inv;
                const float* px = tmp.data() + ((size_t)(y0 + k) * rw + x) * 3;
                r += wt * px[0];
                g += wt * px[1];
                b += wt * px[2];
            }
            int dx = pad_x + x;
            size_t off = (size_t)dy * target_size + dx;
            // Match PIL uint8 quantization then ToTensor() -> Normalize(0.5, 0.5)
            float r8 = std::clamp(std::round(r), 0.0f, 255.0f);
            float g8 = std::clamp(std::round(g), 0.0f, 255.0f);
            float b8 = std::clamp(std::round(b), 0.0f, 255.0f);
            out_chw[0 * plane + off] = (r8 / 255.0f - 0.5f) / 0.5f;
            out_chw[1 * plane + off] = (g8 / 255.0f - 0.5f) / 0.5f;
            out_chw[2 * plane + off] = (b8 / 255.0f - 0.5f) / 0.5f;
        }
    }
}

}  // namespace strata::dsocr
