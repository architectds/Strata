#pragma once
// sdit_format.hpp - Strata-DiT (.sdit v1) contiguous block-slab weight container.
//
// Designed for zero-fragmentation DenseArena VRAM loading and 1-submission-per-block
// cudaMemcpyBatchAsync streaming (reusing strata::core::DenseArena & dma_batch.hpp).
//
// File layout:
//   [0 .. 63]                SditHeader (64 bytes, magic "SDIT0001")
//   [64 .. 64+meta_bytes)    UTF-8 JSON manifest describing model config, global tensors,
//                            and per-block contiguous 256-byte-aligned tensor tables.
//   [data_offset .. EOF)     256-byte-aligned binary payload:
//                              - Global slab (patch_proj, adaln_t_table, final_layer, token_refiner)
//                              - Block 0 slab (single contiguous 256B-aligned chunk for 1-DMA upload)
//                              - ...
//                              - Block N-1 slab
//
// Cleanroom MIT-licensed Strata-DiT container header.

#include <cstdint>
#include <cstring>

namespace strata::dit {

constexpr char kSditMagic[8] = {'S', 'D', 'I', 'T', '0', '0', '0', '1'};
constexpr uint32_t kSditVersion = 1;
constexpr uint64_t kSditAlign = 256;

enum class SditArch : uint32_t {
    Unknown = 0,
    MiniMaxH3_FL2VA = 1,
    MiniMaxH3_Ref2VA = 2,
    Wan22_I2V = 3,
    Wan22_S2V = 4,
};

enum class SditQuant : uint32_t {
    BF16 = 0,
    FP16 = 1,
    FP32 = 2,
    NVFP4_E2M1 = 3,      // packed U8 [N, K/2] + F8_E4M3 block-16 weight_scale + F32 weight_scale_2 + optional F32 input_scale
    INT8_CONVROT = 4,
    FP8_E4M3 = 5,
};

struct alignas(8) SditHeader {
    char magic[8];
    uint32_t version;
    uint32_t arch;
    uint32_t num_blocks;
    uint32_t flags;          // bit 0: lora_baked, bit 1: has_static_input_scales
    uint64_t meta_offset;    // byte offset of JSON manifest (64)
    uint64_t meta_bytes;     // length of UTF-8 JSON manifest
    uint64_t data_offset;    // 256-byte-aligned start of binary slabs
    uint64_t total_bytes;    // total file length for integrity check
    uint64_t reserved;
};
static_assert(sizeof(SditHeader) == 64, "SditHeader must be 64 bytes");

inline bool sdit_valid_header(const SditHeader& h) {
    return std::memcmp(h.magic, kSditMagic, 8) == 0 && h.version == kSditVersion && h.data_offset % kSditAlign == 0;
}

}  // namespace strata::dit
