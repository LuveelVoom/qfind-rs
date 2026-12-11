/* Pure C algorithmic kernels extracted from current/common.h and current/qfind.c
** with plain C ABI signatures for rust-anything bridge/record/diff/gate.
** current/qfind.c and current/common.h remain unmodified.
*/

#include <stddef.h>
#include <stdint.h>

static uint64_t read_u64_le(const uint8_t *p, size_t n) {
    uint64_t v = 0;
    for (size_t j = 0; j < n; j++) {
        v |= (uint64_t)p[j] << (j * 8u);
    }
    return v;
}

uint32_t qfind_gcd(uint32_t a, uint32_t b) {
    while (a != 0) {
        uint32_t t = b % a;
        b = a;
        a = t;
    }
    return b;
}

uint16_t qfind_reverse_row(uint16_t row, uint32_t width) {
    if (width > 16) {
        width = 16;
    }
    uint16_t flipped = 0;
    for (uint32_t i = 0; i < width; i++) {
        if (row & (uint16_t)(1u << i)) {
            flipped |= (uint16_t)(1u << (width - i - 1));
        }
    }
    return flipped;
}

uint32_t qfind_hash_table_bytes(const uint8_t *data, size_t len) {
    if (data == NULL) {
        len = 0;
    }
    const uint64_t K = 0x9E3779B97F4A7C15ULL;
    uint64_t h0 = 0x243F6A8885A308D3ULL ^ (uint64_t)len;
    uint64_t h1 = 0x13198A2E03707344ULL;
    uint64_t h2 = 0xA4093822299F31D0ULL;
    uint64_t h3 = 0x082EFA98EC4E6C89ULL;
    size_t i = 0;
    for (; i + 32 <= len; i += 32) {
        uint64_t v0 = read_u64_le(data + i, 8);
        uint64_t v1 = read_u64_le(data + i + 8, 8);
        uint64_t v2 = read_u64_le(data + i + 16, 8);
        uint64_t v3 = read_u64_le(data + i + 24, 8);
        h0 = (h0 ^ v0) * K; h0 ^= h0 >> 29;
        h1 = (h1 ^ v1) * K; h1 ^= h1 >> 29;
        h2 = (h2 ^ v2) * K; h2 ^= h2 >> 29;
        h3 = (h3 ^ v3) * K; h3 ^= h3 >> 29;
    }
    for (; i < len; i += 8) {
        size_t take = (len - i) < 8 ? (len - i) : 8;
        uint64_t v = read_u64_le(data + i, take);
        h0 = (h0 ^ v) * K; h0 ^= h0 >> 29;
    }
    uint64_t h = (h0 ^ (h1 * 3) ^ (h2 * 5) ^ (h3 * 7)) * K;
    h ^= h >> 32;
    return (uint32_t)h;
}

size_t qfind_split_cache_slot(uint64_t key, uint32_t bits) {
    if (bits == 0) {
        return 0;
    }
    if (bits > 32) {
        bits = 32;
    }
    return (size_t)((key * 0x9E3779B97F4A7C15ULL) >> (64u - bits));
}
