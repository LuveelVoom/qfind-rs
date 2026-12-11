//! The Rust port of `current/pure/qfind_pure.c`: safe Rust; `lib.rs` exports each function under its C name.
//!
//! Replace each `unimplemented!` with the port of the C function. C has no error channel:
//! return what the C code returns, and never panic (a panic aborts at the C boundary).

#![forbid(unsafe_code)]

#[inline]
fn read_u64_le(bytes: &[u8]) -> u64 {
    let mut buf = [0u8; 8];
    let n = bytes.len().min(8);
    buf[..n].copy_from_slice(&bytes[..n]);
    u64::from_le_bytes(buf)
}

/// Port of `uint32_t qfind_gcd(uint32_t a, uint32_t b)` (`current/pure/qfind_pure.c:17`).
#[inline]
pub fn qfind_gcd(mut a: u32, mut b: u32) -> u32 {
    while a != 0 {
        let t = b % a;
        b = a;
        a = t;
    }
    b
}

/// Port of `uint16_t qfind_reverse_row(uint16_t row, uint32_t width)` (`current/pure/qfind_pure.c:26`).
#[inline]
pub fn qfind_reverse_row(row: u16, width: u32) -> u16 {
    let w = width.min(16);
    let mut flipped = 0u16;
    for i in 0..w {
        if (row & (1u16 << i)) != 0 {
            flipped |= 1u16 << (w - i - 1);
        }
    }
    flipped
}

/// Port of `uint32_t qfind_hash_table_bytes(const uint8_t *data, size_t len)` (`current/pure/qfind_pure.c:39`).
///
/// `data`: the bytes the C code reads, as long as its length parameter says.
#[inline]
pub fn qfind_hash_table_bytes(data: &[u8]) -> u32 {
    const K: u64 = 0x9E37_79B9_7F4A_7C15;
    let len = data.len();
    let mut h0 = 0x243F_6A88_85A3_08D3u64 ^ (len as u64);
    let mut h1 = 0x1319_8A2E_0370_7344u64;
    let mut h2 = 0xA409_3822_299F_31D0u64;
    let mut h3 = 0x082E_FA98_EC4E_6C89u64;

    let chunks = data.chunks_exact(32);
    let mut tail = chunks.remainder();
    for chunk in chunks {
        let v0 = u64::from_le_bytes(chunk[0..8].try_into().unwrap());
        let v1 = u64::from_le_bytes(chunk[8..16].try_into().unwrap());
        let v2 = u64::from_le_bytes(chunk[16..24].try_into().unwrap());
        let v3 = u64::from_le_bytes(chunk[24..32].try_into().unwrap());
        h0 = (h0 ^ v0).wrapping_mul(K);
        h0 ^= h0 >> 29;
        h1 = (h1 ^ v1).wrapping_mul(K);
        h1 ^= h1 >> 29;
        h2 = (h2 ^ v2).wrapping_mul(K);
        h2 ^= h2 >> 29;
        h3 = (h3 ^ v3).wrapping_mul(K);
        h3 ^= h3 >> 29;
    }
    while !tail.is_empty() {
        let take = tail.len().min(8);
        let v = read_u64_le(&tail[..take]);
        h0 = (h0 ^ v).wrapping_mul(K);
        h0 ^= h0 >> 29;
        tail = &tail[take..];
    }

    let mut h = (h0 ^ h1.wrapping_mul(3) ^ h2.wrapping_mul(5) ^ h3.wrapping_mul(7)).wrapping_mul(K);
    h ^= h >> 32;
    h as u32
}

/// Port of `size_t qfind_split_cache_slot(uint64_t key, uint32_t bits)` (`current/pure/qfind_pure.c:69`).
#[inline]
pub fn qfind_split_cache_slot(key: u64, bits: u32) -> usize {
    if bits == 0 {
        return 0;
    }
    let b = bits.min(32);
    (key.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> (64 - b)) as usize
}
