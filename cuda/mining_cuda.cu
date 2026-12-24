// CUDA Parallel Proof-of-Work Nonce Discovery (SHA-256)
// Compile: nvcc -O3 cuda/mining_cuda.cu -o mining_cuda

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace {

constexpr const char* DEFAULT_HEADER = "PDC2026-PARALLEL-MINING";
constexpr uint64_t TOTAL_NONCES = 0x100000000ULL;   // 2^32 (0 .. 4,294,967,295 inclusive)
constexpr unsigned long long NOT_FOUND = 0x100000000ULL; // Strictly above UINT32_MAX
constexpr uint32_t MAX_SINGLE_BLOCK_HEADER = 47;    // 47 + 8 nonce + 1 (0x80) + 8 len = 64 bytes

#define CUDA_CHECK(call)                                                                     \
    do {                                                                                     \
        cudaError_t err__ = (call);                                                          \
        if (err__ != cudaSuccess) {                                                          \
            std::fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__,            \
                         cudaGetErrorString(err__));                                         \
            std::exit(EXIT_FAILURE);                                                         \
        }                                                                                    \
    } while (0)

// SHA-256 round constants (FIPS 180-4)
constexpr uint32_t H_K[64] = {
    0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
    0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
    0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
    0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
    0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
    0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
    0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
    0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u
};

__constant__ uint32_t c_K[64] = {
    0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
    0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
    0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
    0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
    0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
    0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
    0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
    0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u
};

// Pre-packed 64-byte SHA-256 block template (header + zeroed 8-byte nonce slot + 0x80 + bit length)
__constant__ uint32_t c_base_w[16];

__host__ __device__ __forceinline__ uint32_t rotr32(uint32_t x, uint32_t n) {
    return (x >> n) | (x << (32u - n));
}

__host__ __device__ __forceinline__ bool meets_difficulty(const uint32_t h[8], uint32_t difficulty) {
    uint32_t full_words = difficulty >> 5;
    uint32_t rem_bits = difficulty & 31u;
    for (uint32_t i = 0; i < full_words; ++i) {
        if (h[i] != 0u) return false;
    }
    if (rem_bits > 0u) {
        if ((h[full_words] >> (32u - rem_bits)) != 0u) return false;
    }
    return true;
}

__device__ __forceinline__ uint32_t nibble_to_ascii(uint32_t n) {
    return n + (n < 10u ? 48u : 87u); // '0'..'9' or 'a'..'f'
}

// GPU SHA-256 for single-block message (Header || 8 lowercase hex nonce chars)
__device__ __forceinline__ void sha256_gpu_nonce(
    uint32_t nonce,
    uint32_t word_idx,
    uint32_t byte_off,
    uint32_t out[8]
) {
    uint32_t hi4 = (nibble_to_ascii((nonce >> 28) & 0xFu) << 24) |
                   (nibble_to_ascii((nonce >> 24) & 0xFu) << 16) |
                   (nibble_to_ascii((nonce >> 20) & 0xFu) << 8)  |
                   (nibble_to_ascii((nonce >> 16) & 0xFu));

    uint32_t lo4 = (nibble_to_ascii((nonce >> 12) & 0xFu) << 24) |
                   (nibble_to_ascii((nonce >>  8) & 0xFu) << 16) |
                   (nibble_to_ascii((nonce >>  4) & 0xFu) << 8)  |
                   (nibble_to_ascii((nonce      ) & 0xFu));

    uint32_t p0 = 0u, p1 = 0u, p2 = 0u;
    if (byte_off == 0u) {
        p0 = hi4;
        p1 = lo4;
    } else if (byte_off == 1u) {
        p0 = hi4 >> 8;
        p1 = (hi4 << 24) | (lo4 >> 8);
        p2 = lo4 << 24;
    } else if (byte_off == 2u) {
        p0 = hi4 >> 16;
        p1 = (hi4 << 16) | (lo4 >> 16);
        p2 = lo4 << 16;
    } else {
        p0 = hi4 >> 24;
        p1 = (hi4 << 8) | (lo4 >> 24);
        p2 = lo4 << 8;
    }

    // Populate in compile-time unrolled loop so w[0..15] stays in registers (no local-mem spill)
    uint32_t w[16];
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        uint32_t v = c_base_w[i];
        if (i == static_cast<int>(word_idx))     v |= p0;
        if (i == static_cast<int>(word_idx) + 1) v |= p1;
        if (i == static_cast<int>(word_idx) + 2) v |= p2;
        w[i] = v;
    }

    uint32_t a = 0x6a09e667u;
    uint32_t b = 0xbb67ae85u;
    uint32_t c = 0x3c6ef372u;
    uint32_t d = 0xa54ff53au;
    uint32_t e = 0x510e527fu;
    uint32_t f = 0x9b05688cu;
    uint32_t g = 0x1f83d9abu;
    uint32_t h = 0x5be0cd19u;

    #pragma unroll
    for (int t = 0; t < 64; ++t) {
        uint32_t wt;
        if (t < 16) {
            wt = w[t];
        } else {
            uint32_t w15 = w[(t - 15) & 15];
            uint32_t w2  = w[(t -  2) & 15];
            uint32_t s0  = rotr32(w15, 7u)  ^ rotr32(w15, 18u) ^ (w15 >> 3);
            uint32_t s1  = rotr32(w2,  17u) ^ rotr32(w2,  19u) ^ (w2  >> 10);
            wt = w[t & 15] + s0 + w[(t - 7) & 15] + s1;
            w[t & 15] = wt;
        }
        uint32_t S1 = rotr32(e, 6u) ^ rotr32(e, 11u) ^ rotr32(e, 25u);
        uint32_t ch = g ^ (e & (f ^ g));
        uint32_t t1 = h + S1 + ch + c_K[t] + wt;
        uint32_t S0 = rotr32(a, 2u) ^ rotr32(a, 13u) ^ rotr32(a, 22u);
        uint32_t maj = (a & b) | (c & (a | b));
        uint32_t t2 = S0 + maj;

        h = g;
        g = f;
        f = e;
        e = d + t1;
        d = c;
        c = b;
        b = a;
        a = t1 + t2;
    }

    out[0] = 0x6a09e667u + a;
    out[1] = 0xbb67ae85u + b;
    out[2] = 0x3c6ef372u + c;
    out[3] = 0xa54ff53au + d;
    out[4] = 0x510e527fu + e;
    out[5] = 0x9b05688cu + f;
    out[6] = 0x1f83d9abu + g;
    out[7] = 0x5be0cd19u + h;
}

// Grid-stride kernel: evaluates every nonce in [start_nonce, start_nonce + count) exactly once
// and atomically records the smallest valid nonce meeting `difficulty`.
__global__ void sha256_mine_kernel(
    uint64_t start_nonce,
    uint64_t count,
    uint32_t word_idx,
    uint32_t byte_off,
    uint32_t difficulty,
    unsigned long long* d_min_nonce
) {
    uint64_t tid = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;

    for (uint64_t idx = tid; idx < count; idx += stride) {
        uint32_t nonce = static_cast<uint32_t>(start_nonce + idx);
        uint32_t digest[8];
        sha256_gpu_nonce(nonce, word_idx, byte_off, digest);
        if (meets_difficulty(digest, difficulty)) {
            atomicMin(d_min_nonce, static_cast<unsigned long long>(nonce));
        }
    }
}

// Independent byte-oriented CPU SHA-256 implementation for host verification
void sha256_cpu_block(uint32_t state[8], const uint8_t block[64]) {
    uint32_t w[64];
    for (int i = 0; i < 16; ++i) {
        w[i] = (static_cast<uint32_t>(block[4 * i]) << 24) |
               (static_cast<uint32_t>(block[4 * i + 1]) << 16) |
               (static_cast<uint32_t>(block[4 * i + 2]) << 8) |
               static_cast<uint32_t>(block[4 * i + 3]);
    }
    for (int i = 16; i < 64; ++i) {
        uint32_t s0 = rotr32(w[i - 15], 7u) ^ rotr32(w[i - 15], 18u) ^ (w[i - 15] >> 3);
        uint32_t s1 = rotr32(w[i - 2], 17u) ^ rotr32(w[i - 2], 19u) ^ (w[i - 2] >> 10);
        w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }

    uint32_t a = state[0], b = state[1], c = state[2], d = state[3];
    uint32_t e = state[4], f = state[5], g = state[6], h = state[7];

    for (int i = 0; i < 64; ++i) {
        uint32_t S1 = rotr32(e, 6u) ^ rotr32(e, 11u) ^ rotr32(e, 25u);
        uint32_t ch = (e & f) ^ ((~e) & g);
        uint32_t t1 = h + S1 + ch + H_K[i] + w[i];
        uint32_t S0 = rotr32(a, 2u) ^ rotr32(a, 13u) ^ rotr32(a, 22u);
        uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
        uint32_t t2 = S0 + maj;

        h = g; g = f; f = e; e = d + t1;
        d = c; c = b; b = a; a = t1 + t2;
    }

    state[0] += a; state[1] += b; state[2] += c; state[3] += d;
    state[4] += e; state[5] += f; state[6] += g; state[7] += h;
}

void sha256_cpu(const uint8_t* data, size_t len, uint32_t out[8]) {
    out[0] = 0x6a09e667u; out[1] = 0xbb67ae85u; out[2] = 0x3c6ef372u; out[3] = 0xa54ff53au;
    out[4] = 0x510e527fu; out[5] = 0x9b05688cu; out[6] = 0x1f83d9abu; out[7] = 0x5be0cd19u;

    size_t offset = 0;
    while (len - offset >= 64) {
        sha256_cpu_block(out, data + offset);
        offset += 64;
    }

    uint8_t tail[128] = {};
    size_t rem = len - offset;
    if (rem > 0) std::memcpy(tail, data + offset, rem);
    tail[rem] = 0x80u;
    size_t padded_len = (rem + 9 <= 64) ? 64 : 128;
    uint64_t bit_len = static_cast<uint64_t>(len) * 8ULL;
    for (int i = 0; i < 8; ++i) {
        tail[padded_len - 1 - i] = static_cast<uint8_t>((bit_len >> (8 * i)) & 0xFFu);
    }

    sha256_cpu_block(out, tail);
    if (padded_len == 128) sha256_cpu_block(out, tail + 64);
}

std::string format_nonce_hex(uint32_t nonce) {
    char buf[9];
    std::snprintf(buf, sizeof(buf), "%08x", nonce);
    return std::string(buf);
}

std::string format_digest_hex(const uint32_t h[8]) {
    char buf[65];
    for (int i = 0; i < 8; ++i) {
        std::snprintf(buf + i * 8, 9, "%08x", h[i]);
    }
    return std::string(buf);
}

void build_base_block(const std::string& header, uint32_t base_w[16]) {
    uint8_t block[64] = {};
    const size_t hlen = header.size();
    std::memcpy(block, header.data(), hlen);
    // Bytes [hlen .. hlen + 7] stay 0x00 so the GPU kernel ORs in the 8 ASCII hex nonce bytes.
    block[hlen + 8] = 0x80u;
    uint64_t bit_len = static_cast<uint64_t>(hlen + 8) * 8ULL;
    for (int i = 0; i < 8; ++i) {
        block[63 - i] = static_cast<uint8_t>((bit_len >> (8 * i)) & 0xFFu);
    }
    for (int i = 0; i < 16; ++i) {
        base_w[i] = (static_cast<uint32_t>(block[4 * i]) << 24) |
                    (static_cast<uint32_t>(block[4 * i + 1]) << 16) |
                    (static_cast<uint32_t>(block[4 * i + 2]) << 8) |
                    static_cast<uint32_t>(block[4 * i + 3]);
    }
}

struct TrialResult {
    bool found = false;
    uint32_t nonce = 0;
    std::string digest_hex;
    uint64_t hashes_computed = 0;
    uint32_t grid_dim = 0;
    double kernel_ms = 0.0;
    double end_to_end_ms = 0.0;
    bool verified = false;
};

struct Config {
    std::string mode = "mine";          // "mine" or "fixed"
    std::string header = DEFAULT_HEADER;
    uint32_t difficulty = 16;
    uint64_t fixed_count = 1ULL << 20;  // Used in "fixed" mode
    uint32_t block_size = 256;
    uint64_t batch_size = 1ULL << 18;   // 262,144 candidates per ascending batch in "mine" mode
    int runs = 5;
    bool csv = false;
    bool csv_header = false;
    bool self_test = false;
    bool info = false;
    bool sweep = false;
};

uint32_t compute_grid_dim(uint64_t count, uint32_t block_size, int sm_count) {
    // Keep total launched threads uniform across block sizes (16,384 threads per SM cap)
    // so grid-stride loop strides cleanly for large ranges while keeping occupancy fair.
    uint64_t target_threads = static_cast<uint64_t>(sm_count) * 16384ULL;
    uint64_t needed_blocks = (count + block_size - 1) / block_size;
    uint64_t cap_blocks = (target_threads + block_size - 1) / block_size;
    uint64_t blocks = std::min(needed_blocks, cap_blocks);
    return static_cast<uint32_t>(std::max<uint64_t>(1ULL, blocks));
}

TrialResult run_single_trial(const Config& cfg, int sm_count) {
    TrialResult res;
    const uint32_t word_idx = static_cast<uint32_t>(cfg.header.size() >> 2);
    const uint32_t byte_off = static_cast<uint32_t>(cfg.header.size() & 3);

    uint32_t h_base_w[16];
    build_base_block(cfg.header, h_base_w);

    auto e2e_start = std::chrono::steady_clock::now();

    CUDA_CHECK(cudaMemcpyToSymbol(c_base_w, h_base_w, sizeof(h_base_w)));

    unsigned long long* d_min_nonce = nullptr;
    CUDA_CHECK(cudaMalloc(&d_min_nonce, sizeof(unsigned long long)));

    cudaEvent_t ev_start = nullptr, ev_stop = nullptr;
    CUDA_CHECK(cudaEventCreate(&ev_start));
    CUDA_CHECK(cudaEventCreate(&ev_stop));

    unsigned long long h_min_nonce = NOT_FOUND;
    CUDA_CHECK(cudaMemcpy(d_min_nonce, &h_min_nonce, sizeof(h_min_nonce), cudaMemcpyHostToDevice));

    double total_kernel_ms = 0.0;
    uint64_t total_hashes = 0;
    uint32_t used_grid_dim = 0;

    if (cfg.mode == "fixed") {
        uint64_t count = std::min<uint64_t>(cfg.fixed_count, TOTAL_NONCES);
        used_grid_dim = compute_grid_dim(count, cfg.block_size, sm_count);

        CUDA_CHECK(cudaEventRecord(ev_start));
        sha256_mine_kernel<<<used_grid_dim, cfg.block_size>>>(
            0ULL, count, word_idx, byte_off, cfg.difficulty, d_min_nonce
        );
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaEventRecord(ev_stop));
        CUDA_CHECK(cudaEventSynchronize(ev_stop));

        float elapsed_ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&elapsed_ms, ev_start, ev_stop));
        total_kernel_ms = static_cast<double>(elapsed_ms);
        total_hashes = count;

        CUDA_CHECK(cudaMemcpy(&h_min_nonce, d_min_nonce, sizeof(h_min_nonce), cudaMemcpyDeviceToHost));
    } else {
        // Ascending non-overlapping batches: the first batch with any valid hit
        // yields the globally smallest valid nonce via atomicMin across the batch.
        for (uint64_t batch_start = 0; batch_start < TOTAL_NONCES;) {
            uint64_t count = std::min<uint64_t>(cfg.batch_size, TOTAL_NONCES - batch_start);
            uint32_t grid_dim = compute_grid_dim(count, cfg.block_size, sm_count);
            if (used_grid_dim == 0) used_grid_dim = grid_dim;

            CUDA_CHECK(cudaEventRecord(ev_start));
            sha256_mine_kernel<<<grid_dim, cfg.block_size>>>(
                batch_start, count, word_idx, byte_off, cfg.difficulty, d_min_nonce
            );
            CUDA_CHECK(cudaGetLastError());
            CUDA_CHECK(cudaEventRecord(ev_stop));
            CUDA_CHECK(cudaEventSynchronize(ev_stop));

            float elapsed_ms = 0.0f;
            CUDA_CHECK(cudaEventElapsedTime(&elapsed_ms, ev_start, ev_stop));
            total_kernel_ms += static_cast<double>(elapsed_ms);
            total_hashes += count;

            CUDA_CHECK(cudaMemcpy(&h_min_nonce, d_min_nonce, sizeof(h_min_nonce), cudaMemcpyDeviceToHost));
            if (h_min_nonce != NOT_FOUND) {
                break;
            }
            batch_start += count;
        }
    }

    CUDA_CHECK(cudaEventDestroy(ev_start));
    CUDA_CHECK(cudaEventDestroy(ev_stop));
    CUDA_CHECK(cudaFree(d_min_nonce));

    // Independent CPU verification of returned nonce
    if (h_min_nonce != NOT_FOUND) {
        res.found = true;
        res.nonce = static_cast<uint32_t>(h_min_nonce);
        std::string msg = cfg.header + format_nonce_hex(res.nonce);
        uint32_t cpu_digest[8];
        sha256_cpu(reinterpret_cast<const uint8_t*>(msg.data()), msg.size(), cpu_digest);
        res.digest_hex = format_digest_hex(cpu_digest);
        res.verified = meets_difficulty(cpu_digest, cfg.difficulty);
    } else {
        res.found = false;
        res.verified = true; // Nothing found within range
    }

    auto e2e_stop = std::chrono::steady_clock::now();
    res.end_to_end_ms = std::chrono::duration<double, std::milli>(e2e_stop - e2e_start).count();
    res.kernel_ms = total_kernel_ms;
    res.hashes_computed = total_hashes;
    res.grid_dim = used_grid_dim;
    return res;
}

// Kernel specifically for self-test: computes single digest on GPU for exact comparison with CPU
__global__ void sha256_single_test_kernel(
    uint32_t nonce,
    uint32_t word_idx,
    uint32_t byte_off,
    uint32_t* d_out
) {
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        uint32_t digest[8];
        sha256_gpu_nonce(nonce, word_idx, byte_off, digest);
        for (int i = 0; i < 8; ++i) d_out[i] = digest[i];
    }
}

bool run_self_test() {
    bool ok = true;

    // 1. Brief's exact test vector: nonce=42 -> PDC2026-PARALLEL-MINING0000002a
    const std::string expected_42 =
        "1a103438655b91251ed84e8ae2bd32b104d6db12b6c6415cb9e59b6c1033eba3";

    uint32_t cpu_h[8];
    std::string msg42 = std::string(DEFAULT_HEADER) + format_nonce_hex(42u);
    sha256_cpu(reinterpret_cast<const uint8_t*>(msg42.data()), msg42.size(), cpu_h);
    std::string cpu_hex = format_digest_hex(cpu_h);

    uint32_t* d_out = nullptr;
    CUDA_CHECK(cudaMalloc(&d_out, 8 * sizeof(uint32_t)));

    // Test all 4 byte alignments (header lengths 20, 21, 22, 23) + edge nonces (0, 42, UINT32_MAX)
    const char* headers[4] = {
        "PDC2026-PARALLEL-MIN",    // len 20 -> byte_off 0
        "PDC2026-PARALLEL-MINI",   // len 21 -> byte_off 1
        "PDC2026-PARALLEL-MININ",  // len 22 -> byte_off 2
        "PDC2026-PARALLEL-MINING"  // len 23 -> byte_off 3
    };
    const uint32_t nonces[3] = {0u, 42u, 0xFFFFFFFFu};

    for (const char* hdr : headers) {
        std::string hstr(hdr);
        uint32_t base_w[16];
        build_base_block(hstr, base_w);
        CUDA_CHECK(cudaMemcpyToSymbol(c_base_w, base_w, sizeof(base_w)));

        uint32_t word_idx = static_cast<uint32_t>(hstr.size() >> 2);
        uint32_t byte_off = static_cast<uint32_t>(hstr.size() & 3);

        for (uint32_t n : nonces) {
            sha256_single_test_kernel<<<1, 1>>>(n, word_idx, byte_off, d_out);
            CUDA_CHECK(cudaGetLastError());
            CUDA_CHECK(cudaDeviceSynchronize());

            uint32_t gpu_h[8];
            CUDA_CHECK(cudaMemcpy(gpu_h, d_out, sizeof(gpu_h), cudaMemcpyDeviceToHost));

            std::string m = hstr + format_nonce_hex(n);
            uint32_t ref_h[8];
            sha256_cpu(reinterpret_cast<const uint8_t*>(m.data()), m.size(), ref_h);

            std::string gpu_hex = format_digest_hex(gpu_h);
            std::string ref_hex = format_digest_hex(ref_h);
            if (gpu_hex != ref_hex) {
                std::fprintf(stderr, "FAIL alignment/nonce test (%s, %u):\n  GPU=%s\n  CPU=%s\n",
                             hdr, n, gpu_hex.c_str(), ref_hex.c_str());
                ok = false;
            }
            if (hstr == DEFAULT_HEADER && n == 42u && gpu_hex != expected_42) {
                std::fprintf(stderr, "FAIL spec test vector (nonce=42):\n  got=%s\n  exp=%s\n",
                             gpu_hex.c_str(), expected_42.c_str());
                ok = false;
            }
        }
    }
    CUDA_CHECK(cudaFree(d_out));

    // 2. Boundary tests on meets_difficulty (matching brief's table)
    uint32_t d16_pass[8] = {0x0000ffffu};
    uint32_t d18_pass[8] = {0x00003fffu};
    uint32_t d18_fail[8] = {0x00004000u};
    uint32_t d20_pass[8] = {0x00000fffu};
    uint32_t d22_pass[8] = {0x000003ffu};
    uint32_t d22_fail[8] = {0x00000400u};

    bool diff_ok = meets_difficulty(d16_pass, 16) && !meets_difficulty(d16_pass, 18) &&
                   meets_difficulty(d18_pass, 18) && !meets_difficulty(d18_fail, 18) &&
                   meets_difficulty(d20_pass, 20) && !meets_difficulty(d20_pass, 22) &&
                   meets_difficulty(d22_pass, 22) && !meets_difficulty(d22_fail, 22) &&
                   !meets_difficulty(cpu_h, 16);
    if (!diff_ok) {
        std::fprintf(stderr, "FAIL difficulty boundary checks\n");
        ok = false;
    }

    std::printf("Self-test: %s (nonce=42 digest=%s)\n", ok ? "PASS" : "FAIL", cpu_hex.c_str());
    return ok;
}

void print_device_info() {
    int dev = 0;
    CUDA_CHECK(cudaGetDevice(&dev));
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, dev));

    int driver_ver = 0, runtime_ver = 0;
    CUDA_CHECK(cudaDriverGetVersion(&driver_ver));
    CUDA_CHECK(cudaRuntimeGetVersion(&runtime_ver));

    cudaFuncAttributes attr{};
    CUDA_CHECK(cudaFuncGetAttributes(&attr, sha256_mine_kernel));

    std::printf("GPU: %s\n", prop.name);
    std::printf("Compute Capability: %d.%d | SMs: %d | Max Threads/SM: %d | Max Blocks/SM: %d\n",
                prop.major, prop.minor, prop.multiProcessorCount,
                prop.maxThreadsPerMultiProcessor, prop.maxBlocksPerMultiProcessor);
    std::printf("Global Memory: %.2f GiB | CUDA Driver: %d.%d | CUDA Runtime: %d.%d\n",
                static_cast<double>(prop.totalGlobalMem) / (1024.0 * 1024.0 * 1024.0),
                driver_ver / 1000, (driver_ver % 100) / 10,
                runtime_ver / 1000, (runtime_ver % 100) / 10);
    std::printf("Kernel sha256_mine_kernel: regs/thread=%d | localMem=%zu B | sharedMem=%zu B\n",
                attr.numRegs, attr.localSizeBytes, attr.sharedSizeBytes);

    const uint32_t block_sizes[4] = {64, 128, 256, 512};
    for (uint32_t bs : block_sizes) {
        int active_blocks = 0;
        CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
            &active_blocks, sha256_mine_kernel, static_cast<int>(bs), 0));
        double occ = 100.0 * (active_blocks * static_cast<int>(bs)) /
                     static_cast<double>(prop.maxThreadsPerMultiProcessor);
        uint32_t grid = compute_grid_dim(1ULL << 24, bs, prop.multiProcessorCount);
        std::printf("  CUDA-%-3u -> grid=%-5u activeBlocks/SM=%-2d activeThreads/SM=%-4d occupancy=%.1f%%\n",
                    bs, grid, active_blocks, active_blocks * static_cast<int>(bs), occ);
    }
}

void compute_stats(const std::vector<double>& vals, double& mean, double& stddev) {
    mean = 0.0;
    for (double v : vals) mean += v;
    mean /= static_cast<double>(vals.size());
    double var = 0.0;
    for (double v : vals) {
        double d = v - mean;
        var += d * d;
    }
    stddev = (vals.size() > 1) ? std::sqrt(var / static_cast<double>(vals.size() - 1)) : 0.0;
}

void print_usage(const char* prog) {
    std::printf(
        "Usage:\n"
        "  %s mine <difficulty> [block_size]\n"
        "  %s fixed <difficulty> <exponent> [block_size]\n"
        "  %s [options]\n"
        "Options:\n"
        "  --mode mine|fixed     Execution mode (default: mine)\n"
        "  --difficulty D        Leading zero bits, 0..256 (default: 16)\n"
        "  --count N             Candidate count for fixed mode (default: 1048576)\n"
        "  --block B             Threads per block: 64, 128, 256, 512 (default: 256)\n"
        "  --batch B             Ascending batch size in mine mode (default: 262144)\n"
        "  --runs R              Timed repetitions (default: 5 in flag mode, 1 in positional mode)\n"
        "  --header STR          ASCII header, max 47 bytes (default: %s)\n"
        "  --csv                 Emit per-run CSV rows\n"
        "  --csv-header          Print CSV header line before rows\n"
        "  --self-test           Verify GPU SHA-256 against spec vector & CPU reference\n"
        "  --info                Print GPU, CUDA, register, and occupancy details\n"
        "  --sweep               Run all mining (D=16..22) and fixed (FW-18..24) x block(64..512) configs in one process\n",
        prog, prog, prog, DEFAULT_HEADER
    );
}

Config parse_args(int argc, char** argv) {
    Config cfg;
    int start_idx = 1;

    // Positional CLI compatible with sequential/mining_cpu and openmp/mining_openmp:
    //   ./mining_cuda mine <difficulty> [block_size]
    //   ./mining_cuda fixed <difficulty> <exponent> [block_size]
    if (argc >= 3 && (std::string(argv[1]) == "mine" || std::string(argv[1]) == "fixed")) {
        cfg.mode = argv[1];
        cfg.difficulty = static_cast<uint32_t>(std::stoul(argv[2]));
        cfg.runs = 1;
        if (cfg.mode == "mine") {
            start_idx = 3;
            if (argc >= 4 && argv[3][0] != '-') {
                cfg.block_size = static_cast<uint32_t>(std::stoul(argv[3]));
                start_idx = 4;
            }
        } else {
            if (argc < 4) {
                std::fprintf(stderr, "Missing workload exponent for fixed mode.\n");
                std::exit(EXIT_FAILURE);
            }
            uint32_t exp = static_cast<uint32_t>(std::stoul(argv[3]));
            if (exp > 32u) {
                std::fprintf(stderr, "Invalid exponent %u (expected 0..32)\n", exp);
                std::exit(EXIT_FAILURE);
            }
            cfg.fixed_count = (exp == 32u) ? TOTAL_NONCES : (1ULL << exp);
            start_idx = 4;
            if (argc >= 5 && argv[4][0] != '-') {
                cfg.block_size = static_cast<uint32_t>(std::stoul(argv[4]));
                start_idx = 5;
            }
        }
    }

    for (int i = start_idx; i < argc; ++i) {
        std::string arg = argv[i];
        auto next_val = [&](const char* name) -> std::string {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "Missing value for %s\n", name);
                std::exit(EXIT_FAILURE);
            }
            return argv[++i];
        };
        if (arg == "--mode") cfg.mode = next_val("--mode");
        else if (arg == "--difficulty") cfg.difficulty = static_cast<uint32_t>(std::stoul(next_val("--difficulty")));
        else if (arg == "--count") cfg.fixed_count = std::stoull(next_val("--count"));
        else if (arg == "--block") cfg.block_size = static_cast<uint32_t>(std::stoul(next_val("--block")));
        else if (arg == "--batch") cfg.batch_size = std::stoull(next_val("--batch"));
        else if (arg == "--runs") cfg.runs = std::stoi(next_val("--runs"));
        else if (arg == "--header") cfg.header = next_val("--header");
        else if (arg == "--csv") cfg.csv = true;
        else if (arg == "--csv-header") { cfg.csv = true; cfg.csv_header = true; }
        else if (arg == "--self-test") cfg.self_test = true;
        else if (arg == "--info") cfg.info = true;
        else if (arg == "--sweep") cfg.sweep = true;
        else if (arg == "-h" || arg == "--help") { print_usage(argv[0]); std::exit(EXIT_SUCCESS); }
        else {
            std::fprintf(stderr, "Unknown argument: %s\n", arg.c_str());
            print_usage(argv[0]);
            std::exit(EXIT_FAILURE);
        }
    }

    if (cfg.mode != "mine" && cfg.mode != "fixed") {
        std::fprintf(stderr, "Invalid --mode '%s' (expected mine or fixed)\n", cfg.mode.c_str());
        std::exit(EXIT_FAILURE);
    }
    if (cfg.header.size() > MAX_SINGLE_BLOCK_HEADER) {
        std::fprintf(stderr, "Header length %zu exceeds max single-block limit (%u)\n",
                     cfg.header.size(), MAX_SINGLE_BLOCK_HEADER);
        std::exit(EXIT_FAILURE);
    }
    if (cfg.difficulty > 256u) {
        std::fprintf(stderr, "Invalid --difficulty %u (expected 0..256)\n", cfg.difficulty);
        std::exit(EXIT_FAILURE);
    }
    if (cfg.block_size == 0u || cfg.block_size > 1024u) {
        std::fprintf(stderr, "Invalid --block %u (expected 1..1024)\n", cfg.block_size);
        std::exit(EXIT_FAILURE);
    }
    if (cfg.runs < 1) {
        std::fprintf(stderr, "Invalid --runs %d (expected >= 1)\n", cfg.runs);
        std::exit(EXIT_FAILURE);
    }
    if (cfg.batch_size == 0ULL) {
        std::fprintf(stderr, "Invalid --batch 0\n");
        std::exit(EXIT_FAILURE);
    }
    if (cfg.mode == "fixed" && cfg.fixed_count == 0ULL) {
        std::fprintf(stderr, "Invalid --count 0 for fixed mode\n");
        std::exit(EXIT_FAILURE);
    }
    return cfg;
}

} // namespace

int main(int argc, char** argv) {
    Config cfg = parse_args(argc, argv);

    // Initialize CUDA context once at process start before timed measurements
    CUDA_CHECK(cudaSetDevice(0));
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));

    if (cfg.info) {
        print_device_info();
        if (!cfg.self_test && argc == 2) return EXIT_SUCCESS;
    }

    if (cfg.self_test) {
        if (!run_self_test()) return EXIT_FAILURE;
        if (argc == 2 || (cfg.info && argc == 3)) return EXIT_SUCCESS;
    }

    // Warm up CUDA module loading once so run 1 does not include one-time JIT/cubin load overhead
    {
        unsigned long long* d_warm = nullptr;
        unsigned long long h_warm = NOT_FOUND;
        CUDA_CHECK(cudaMalloc(&d_warm, sizeof(unsigned long long)));
        CUDA_CHECK(cudaMemcpy(d_warm, &h_warm, sizeof(h_warm), cudaMemcpyHostToDevice));
        sha256_mine_kernel<<<1, 1>>>(0ULL, 1ULL, 0u, 0u, 256u, d_warm);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaFree(d_warm));
    }

    if (cfg.csv_header) {
        std::printf("implementation,mode,config,difficulty,fixed_count,threads_or_block,grid_dim,"
                    "run,found,nonce,nonce_hex,digest,hashes_computed,kernel_ms,end_to_end_ms,"
                    "kernel_mhs,end_to_end_mhs,verified\n");
    }

    auto execute_config = [&](const Config& run_cfg) -> bool {
        std::vector<double> kernel_times, e2e_times, kernel_rates, e2e_rates;
        TrialResult last{};
        std::string config_name = "CUDA-" + std::to_string(run_cfg.block_size);

        for (int r = 1; r <= run_cfg.runs; ++r) {
            TrialResult t = run_single_trial(run_cfg, prop.multiProcessorCount);
            if (!t.verified) {
                std::fprintf(stderr, "ERROR: Independent CPU verification failed on run %d!\n", r);
                return false;
            }
            double k_mhs = (t.kernel_ms > 0.0) ? (t.hashes_computed / (t.kernel_ms * 1e3)) : 0.0;
            double e_mhs = (t.end_to_end_ms > 0.0) ? (t.hashes_computed / (t.end_to_end_ms * 1e3)) : 0.0;

            kernel_times.push_back(t.kernel_ms);
            e2e_times.push_back(t.end_to_end_ms);
            kernel_rates.push_back(k_mhs);
            e2e_rates.push_back(e_mhs);
            last = t;

            if (run_cfg.csv) {
                uint64_t fc = (run_cfg.mode == "fixed") ? run_cfg.fixed_count : 0ULL;
                std::printf("cuda,%s,%s,%u,%llu,%u,%u,%d,%d,%u,%s,%s,%llu,%.4f,%.4f,%.4f,%.4f,%d\n",
                            run_cfg.mode.c_str(),
                            config_name.c_str(),
                            run_cfg.difficulty,
                            static_cast<unsigned long long>(fc),
                            run_cfg.block_size,
                            t.grid_dim,
                            r,
                            t.found ? 1 : 0,
                            t.nonce,
                            t.found ? format_nonce_hex(t.nonce).c_str() : "",
                            t.found ? t.digest_hex.c_str() : "",
                            static_cast<unsigned long long>(t.hashes_computed),
                            t.kernel_ms,
                            t.end_to_end_ms,
                            k_mhs,
                            e_mhs,
                            t.verified ? 1 : 0);
            }
        }

        if (!run_cfg.csv) {
            double km, ks, em, es, krm, krs, erm, ers;
            compute_stats(kernel_times, km, ks);
            compute_stats(e2e_times, em, es);
            compute_stats(kernel_rates, krm, krs);
            compute_stats(e2e_rates, erm, ers);

            std::printf("\n===== CUDA GPU MINER =====\n");
            std::printf("Mode: %s\n", run_cfg.mode.c_str());
            if (run_cfg.mode == "fixed") {
                std::printf("Candidates: %llu\n", static_cast<unsigned long long>(run_cfg.fixed_count));
            }
            std::printf("Difficulty: %u bits\n", run_cfg.difficulty);
            std::printf("Configuration: %s (grid=%u, block=%u, runs=%d)\n",
                        config_name.c_str(), last.grid_dim, run_cfg.block_size, run_cfg.runs);
            std::printf("Attempts: %llu\n", static_cast<unsigned long long>(last.hashes_computed));
            if (last.found) {
                std::printf("Smallest valid nonce: %u\n", last.nonce);
                std::printf("Nonce (hex): %s\n", format_nonce_hex(last.nonce).c_str());
                std::printf("SHA-256: %s\n", last.digest_hex.c_str());
            } else {
                std::printf("No valid nonce found in range.\n");
            }
            std::printf("CPU verification: %s\n", last.verified ? "PASS" : "FAIL");
            std::printf("Kernel-only time: %.6f seconds (%.4f +/- %.4f ms)\n", km / 1000.0, km, ks);
            std::printf("Elapsed time: %.6f seconds (%.4f +/- %.4f ms)\n", em / 1000.0, em, es);
            std::printf("Kernel hash rate: %.2f hashes/second (%.2f +/- %.2f MH/s)\n",
                        krm * 1e6, krm, krs);
            std::printf("Hash rate: %.2f hashes/second (%.2f +/- %.2f MH/s)\n",
                        erm * 1e6, erm, ers);
        }
        return true;
    };

    if (cfg.sweep) {
        // Stabilize GPU boost clocks once before sweeping all configs in one continuous process
        Config warm = cfg;
        warm.mode = "fixed";
        warm.difficulty = 16;
        warm.fixed_count = 1ULL << 24;
        warm.block_size = 256;
        for (int w = 0; w < 15; ++w) run_single_trial(warm, prop.multiProcessorCount);

        const uint32_t diffs[4] = {16, 18, 20, 22};
        const uint32_t blocks[4] = {64, 128, 256, 512};
        const uint64_t counts[4] = {1ULL << 18, 1ULL << 20, 1ULL << 22, 1ULL << 24};

        for (uint32_t d : diffs) {
            for (uint32_t bs : blocks) {
                Config c = cfg;
                c.mode = "mine";
                c.difficulty = d;
                c.block_size = bs;
                if (!execute_config(c)) return EXIT_FAILURE;
            }
        }
        for (uint64_t cnt : counts) {
            for (uint32_t bs : blocks) {
                Config c = cfg;
                c.mode = "fixed";
                c.difficulty = 16;
                c.fixed_count = cnt;
                c.block_size = bs;
                if (!execute_config(c)) return EXIT_FAILURE;
            }
        }
        return EXIT_SUCCESS;
    }

    if (!execute_config(cfg)) return EXIT_FAILURE;
    return EXIT_SUCCESS;
}
