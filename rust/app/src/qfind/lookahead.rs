use std::alloc::Layout;
#[cfg(not(unix))]
use std::alloc::{alloc_zeroed, dealloc};
use std::ptr;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicI64, AtomicU64, Ordering, fence};

use super::queue::Row;
use super::rule::Phases;
use super::tables::{
    BuildScratch, FactoredTables, PairEntries, PairTables, Tables, U8_MAX_WIDTH,
    fac_high_half_bits, fac_high_half_shift, fac_high_offsets_per_pair, fac_high_result_bits,
    fac_low_half_bits, fac_low_offsets_per_pair, fac_low_result_bits, fac_wrap_len, pair_mask_u64s,
};

#[inline(always)]
fn split_cache_slot_shift(key: u64, shift: u32) -> usize {
    (key.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> shift) as usize
}

const OVSET_WORDS: usize = 16;

/// Sentinel stored in `LookaheadLevel::tables22_pair[i12]` when `row12` has no valid `row23` /
/// `U33[i12]` continuation across all `row13` in `list13` (O7, O14). Only used in non-`c/3`,
/// unbudgeted depth>=2 pair lookahead.
const DEAD_TABLE_PTR: *const u8 = ptr::without_provenance(1);

#[inline(always)]
fn prefetch_line(ptr: *const u8) {
    #[cfg(target_arch = "x86_64")]
    // SAFETY: `_mm_prefetch` is a non-faulting read prefetch hint on a valid address.
    unsafe {
        core::arch::x86_64::_mm_prefetch(ptr.cast::<i8>(), core::arch::x86_64::_MM_HINT_T0);
    }
    #[cfg(target_arch = "aarch64")]
    // SAFETY: `prfm pldl1keep` is a non-faulting read prefetch hint on a valid address.
    unsafe {
        core::arch::asm!(
            "prfm pldl1keep, [{p}]",
            p = in(reg) ptr,
            options(readonly, nostack, preserves_flags),
        );
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    let _ = ptr;
}

#[derive(Clone, Copy, Default)]
pub struct CacheEntry {
    pub id1: u64,
    pub id2: u64,
    pub id3: u64,
    pub rows_key: i32,
    pub r: i32,
}

#[repr(C, align(16))]
struct SplitMeta {
    seq: AtomicU64,
    key: AtomicU64,
}

#[repr(C, align(128))]
struct AlignedSet([AtomicU64; OVSET_WORDS]);

#[repr(align(32))]
#[derive(Clone, Copy)]
struct LocalSet([u64; OVSET_WORDS]);

impl LocalSet {
    const ZERO: Self = Self([0u64; OVSET_WORDS]);
}

#[inline(always)]
fn load_set_relaxed(src: &AlignedSet) -> LocalSet {
    let mut out = LocalSet::ZERO;
    for w in 0..OVSET_WORDS {
        out.0[w] = src.0[w].load(Ordering::Relaxed);
    }
    out
}

#[inline(always)]
fn load_set_4_relaxed(src: &AlignedSet, base: usize) -> LocalSet {
    let mut out = LocalSet::ZERO;
    out.0[base] = src.0[base].load(Ordering::Relaxed);
    out.0[base + 1] = src.0[base + 1].load(Ordering::Relaxed);
    out.0[base + 2] = src.0[base + 2].load(Ordering::Relaxed);
    out.0[base + 3] = src.0[base + 3].load(Ordering::Relaxed);
    out
}

#[inline(always)]
fn set_or_into_4(acc: &mut LocalSet, rhs: &LocalSet, base: usize) {
    acc.0[base] |= rhs.0[base];
    acc.0[base + 1] |= rhs.0[base + 1];
    acc.0[base + 2] |= rhs.0[base + 2];
    acc.0[base + 3] |= rhs.0[base + 3];
}

#[inline(always)]
fn set_intersects_4(a: &LocalSet, b: &LocalSet, base: usize) -> bool {
    ((a.0[base] & b.0[base])
        | (a.0[base + 1] & b.0[base + 1])
        | (a.0[base + 2] & b.0[base + 2])
        | (a.0[base + 3] & b.0[base + 3]))
        != 0
}

#[inline(always)]
fn set_is_zero_4(a: &LocalSet, base: usize) -> bool {
    (a.0[base] | a.0[base + 1] | a.0[base + 2] | a.0[base + 3]) == 0
}

#[inline(always)]
fn store_set_relaxed(dst: &AlignedSet, val: &LocalSet) {
    for w in 0..OVSET_WORDS {
        dst.0[w].store(val.0[w], Ordering::Relaxed);
    }
}

#[cfg(any(test, not(any(target_arch = "aarch64", target_arch = "x86_64"))))]
#[inline(always)]
fn set_or_into_scalar(acc: &mut LocalSet, rhs: &LocalSet) {
    for w in 0..OVSET_WORDS {
        acc.0[w] |= rhs.0[w];
    }
}

#[cfg(any(test, not(any(target_arch = "aarch64", target_arch = "x86_64"))))]
#[inline(always)]
fn set_intersects_scalar(a: &LocalSet, b: &LocalSet) -> bool {
    let mut any = 0u64;
    for w in 0..OVSET_WORDS {
        any |= a.0[w] & b.0[w];
    }
    any != 0
}

#[cfg(any(test, not(any(target_arch = "aarch64", target_arch = "x86_64"))))]
#[inline(always)]
fn set_is_zero_scalar(a: &LocalSet) -> bool {
    let mut any = 0u64;
    for &word in &a.0 {
        any |= word;
    }
    any == 0
}

#[cfg(target_arch = "x86_64")]
static HAS_AVX2: OnceLock<bool> = OnceLock::new();

#[cfg(target_arch = "x86_64")]
#[inline(always)]
fn has_avx2() -> bool {
    *HAS_AVX2.get_or_init(|| std::arch::is_x86_feature_detected!("avx2"))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
// SAFETY: Caller checks `has_avx2()`. `LocalSet` is 32-byte aligned with 16 `u64`s (4 × 256-bit).
unsafe fn set_or_into_avx2(acc: &mut LocalSet, rhs: &LocalSet) {
    use core::arch::x86_64::{__m256i, _mm256_load_si256, _mm256_or_si256, _mm256_store_si256};
    let ap = acc.0.as_mut_ptr().cast::<__m256i>();
    let rp = rhs.0.as_ptr().cast::<__m256i>();
    for i in 0..4usize {
        // SAFETY: `i < 4`, so `ap.add(i)` and `rp.add(i)` are in-bounds 32-byte aligned pointers.
        unsafe {
            let a = _mm256_load_si256(ap.add(i));
            let b = _mm256_load_si256(rp.add(i));
            _mm256_store_si256(ap.add(i), _mm256_or_si256(a, b));
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
// SAFETY: Caller checks `has_avx2()`. `LocalSet` is 32-byte aligned with 16 `u64`s (4 × 256-bit).
unsafe fn set_intersects_avx2(a: &LocalSet, b: &LocalSet) -> bool {
    use core::arch::x86_64::{
        __m256i, _mm256_and_si256, _mm256_load_si256, _mm256_or_si256, _mm256_testz_si256,
    };
    let ap = a.0.as_ptr().cast::<__m256i>();
    let bp = b.0.as_ptr().cast::<__m256i>();
    // SAFETY: `ap.add(0..4)` and `bp.add(0..4)` are in-bounds 32-byte aligned pointers.
    unsafe {
        let v0 = _mm256_and_si256(_mm256_load_si256(ap), _mm256_load_si256(bp));
        let v1 = _mm256_and_si256(_mm256_load_si256(ap.add(1)), _mm256_load_si256(bp.add(1)));
        let v2 = _mm256_and_si256(_mm256_load_si256(ap.add(2)), _mm256_load_si256(bp.add(2)));
        let v3 = _mm256_and_si256(_mm256_load_si256(ap.add(3)), _mm256_load_si256(bp.add(3)));
        let any = _mm256_or_si256(_mm256_or_si256(v0, v1), _mm256_or_si256(v2, v3));
        _mm256_testz_si256(any, any) == 0
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
// SAFETY: Caller checks `has_avx2()`. `LocalSet` is 32-byte aligned with 16 `u64`s (4 × 256-bit).
unsafe fn set_is_zero_avx2(a: &LocalSet) -> bool {
    use core::arch::x86_64::{__m256i, _mm256_load_si256, _mm256_or_si256, _mm256_testz_si256};
    let ap = a.0.as_ptr().cast::<__m256i>();
    // SAFETY: `ap.add(0..4)` are in-bounds 32-byte aligned pointers.
    unsafe {
        let v0 = _mm256_load_si256(ap);
        let v1 = _mm256_load_si256(ap.add(1));
        let v2 = _mm256_load_si256(ap.add(2));
        let v3 = _mm256_load_si256(ap.add(3));
        let any = _mm256_or_si256(_mm256_or_si256(v0, v1), _mm256_or_si256(v2, v3));
        _mm256_testz_si256(any, any) != 0
    }
}

#[inline(always)]
fn set_or_into(acc: &mut LocalSet, rhs: &LocalSet) {
    #[cfg(target_arch = "aarch64")]
    {
        use core::arch::aarch64::{vld1q_u64, vorrq_u64, vst1q_u64};
        let ap = acc.0.as_mut_ptr();
        let rp = rhs.0.as_ptr();
        // SAFETY: `LocalSet` contains 16 `u64`s (8 × 128-bit NEON vectors); all indices `2*i < 16`.
        unsafe {
            for i in 0..8usize {
                let off = i * 2;
                let a = vld1q_u64(ap.add(off));
                let b = vld1q_u64(rp.add(off));
                vst1q_u64(ap.add(off), vorrq_u64(a, b));
            }
        }
    }
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx2() {
            // SAFETY: `has_avx2()` verified AVX2 support at runtime.
            unsafe {
                set_or_into_avx2(acc, rhs);
            }
            return;
        }
        use core::arch::x86_64::{__m128i, _mm_load_si128, _mm_or_si128, _mm_store_si128};
        let ap = acc.0.as_mut_ptr().cast::<__m128i>();
        let rp = rhs.0.as_ptr().cast::<__m128i>();
        // SAFETY: `LocalSet` is 32-byte aligned with 16 `u64`s (8 × 128-bit SSE2 vectors).
        unsafe {
            for i in 0..8usize {
                let a = _mm_load_si128(ap.add(i));
                let b = _mm_load_si128(rp.add(i));
                _mm_store_si128(ap.add(i), _mm_or_si128(a, b));
            }
        }
    }
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    set_or_into_scalar(acc, rhs);
}

#[inline(always)]
fn set_intersects(a: &LocalSet, b: &LocalSet) -> bool {
    #[cfg(target_arch = "aarch64")]
    {
        use core::arch::aarch64::{
            vandq_u64, vld1q_u64, vmaxvq_u32, vorrq_u64, vreinterpretq_u32_u64,
        };
        let ap = a.0.as_ptr();
        let bp = b.0.as_ptr();
        // SAFETY: `LocalSet` contains 16 `u64`s (8 × 128-bit NEON vectors).
        unsafe {
            let mut acc0 = vandq_u64(vld1q_u64(ap), vld1q_u64(bp));
            let mut acc1 = vandq_u64(vld1q_u64(ap.add(2)), vld1q_u64(bp.add(2)));
            for i in (4..16usize).step_by(4) {
                acc0 = vorrq_u64(acc0, vandq_u64(vld1q_u64(ap.add(i)), vld1q_u64(bp.add(i))));
                acc1 = vorrq_u64(
                    acc1,
                    vandq_u64(vld1q_u64(ap.add(i + 2)), vld1q_u64(bp.add(i + 2))),
                );
            }
            let any = vorrq_u64(acc0, acc1);
            vmaxvq_u32(vreinterpretq_u32_u64(any)) != 0
        }
    }
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx2() {
            // SAFETY: `has_avx2()` verified AVX2 support at runtime.
            return unsafe { set_intersects_avx2(a, b) };
        }
        use core::arch::x86_64::{
            __m128i, _mm_and_si128, _mm_cmpeq_epi8, _mm_load_si128, _mm_movemask_epi8,
            _mm_or_si128, _mm_setzero_si128,
        };
        let ap = a.0.as_ptr().cast::<__m128i>();
        let bp = b.0.as_ptr().cast::<__m128i>();
        // SAFETY: `LocalSet` is 32-byte aligned with 16 `u64`s (8 × 128-bit SSE2 vectors).
        unsafe {
            let mut acc0 = _mm_and_si128(_mm_load_si128(ap), _mm_load_si128(bp));
            let mut acc1 = _mm_and_si128(_mm_load_si128(ap.add(1)), _mm_load_si128(bp.add(1)));
            for i in (2..8usize).step_by(2) {
                acc0 = _mm_or_si128(
                    acc0,
                    _mm_and_si128(_mm_load_si128(ap.add(i)), _mm_load_si128(bp.add(i))),
                );
                acc1 = _mm_or_si128(
                    acc1,
                    _mm_and_si128(_mm_load_si128(ap.add(i + 1)), _mm_load_si128(bp.add(i + 1))),
                );
            }
            let any = _mm_or_si128(acc0, acc1);
            _mm_movemask_epi8(_mm_cmpeq_epi8(any, _mm_setzero_si128())) != 0xFFFF
        }
    }
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    set_intersects_scalar(a, b)
}

#[inline(always)]
fn set_is_zero(a: &LocalSet) -> bool {
    #[cfg(target_arch = "aarch64")]
    {
        use core::arch::aarch64::{vld1q_u64, vmaxvq_u32, vorrq_u64, vreinterpretq_u32_u64};
        let ap = a.0.as_ptr();
        // SAFETY: `LocalSet` contains 16 `u64`s (8 × 128-bit NEON vectors).
        unsafe {
            let mut acc0 = vld1q_u64(ap);
            let mut acc1 = vld1q_u64(ap.add(2));
            for i in (4..16usize).step_by(4) {
                acc0 = vorrq_u64(acc0, vld1q_u64(ap.add(i)));
                acc1 = vorrq_u64(acc1, vld1q_u64(ap.add(i + 2)));
            }
            let any = vorrq_u64(acc0, acc1);
            vmaxvq_u32(vreinterpretq_u32_u64(any)) == 0
        }
    }
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx2() {
            // SAFETY: `has_avx2()` verified AVX2 support at runtime.
            return unsafe { set_is_zero_avx2(a) };
        }
        use core::arch::x86_64::{
            __m128i, _mm_cmpeq_epi8, _mm_load_si128, _mm_movemask_epi8, _mm_or_si128,
            _mm_setzero_si128,
        };
        let ap = a.0.as_ptr().cast::<__m128i>();
        // SAFETY: `LocalSet` is 32-byte aligned with 16 `u64`s (8 × 128-bit SSE2 vectors).
        unsafe {
            let mut acc0 = _mm_load_si128(ap);
            let mut acc1 = _mm_load_si128(ap.add(1));
            for i in (2..8usize).step_by(2) {
                acc0 = _mm_or_si128(acc0, _mm_load_si128(ap.add(i)));
                acc1 = _mm_or_si128(acc1, _mm_load_si128(ap.add(i + 1)));
            }
            let any = _mm_or_si128(acc0, acc1);
            _mm_movemask_epi8(_mm_cmpeq_epi8(any, _mm_setzero_si128())) == 0xFFFF
        }
    }
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    set_is_zero_scalar(a)
}

/// Structure-of-Arrays (SoA) lock-free split cache table (O2, O12):
/// - `meta[N]`: 16-byte `{ seq, key }` entries (4 per 64B line, 8 per 128B line)
/// - `sets[N]`: 128-byte aligned `[AtomicU64; 16]` payload entries (0 cross-slot false sharing)
///
/// Backed by `sys::AlignedMmap` (2 MiB hugepages on Linux for `>= 2 MiB`).
struct SplitCacheTable {
    _meta_map: super::sys::AlignedMmap,
    _sets_map: super::sys::AlignedMmap,
    meta: *mut SplitMeta,
    sets: *mut AlignedSet,
    len: usize,
}

// SAFETY: Every field of `SplitMeta` and `AlignedSet` is `AtomicU64`; both mappings are owned by
// `SplitCacheTable` and valid for `len` entries until drop.
unsafe impl Send for SplitCacheTable {}
// SAFETY: All accesses to `SplitMeta` and `AlignedSet` fields are atomic (`AtomicU64`) and
// immutable in layout.
unsafe impl Sync for SplitCacheTable {}

impl SplitCacheTable {
    fn new_zeroed(len: usize, bits: usize) -> Self {
        let meta_layout = Layout::array::<SplitMeta>(len).unwrap_or_else(|_| {
            eprintln!("Unable to allocate the split lookahead cache (--split-cache-bits {bits})");
            std::process::exit(1);
        });
        let sets_layout = Layout::array::<AlignedSet>(len).unwrap_or_else(|_| {
            eprintln!("Unable to allocate the split lookahead cache (--split-cache-bits {bits})");
            std::process::exit(1);
        });
        let meta_map =
            super::sys::AlignedMmap::new_zeroed(meta_layout.size()).unwrap_or_else(|| {
                eprintln!(
                    "Unable to allocate the split lookahead cache (--split-cache-bits {bits})"
                );
                std::process::exit(1);
            });
        let sets_map =
            super::sys::AlignedMmap::new_zeroed(sets_layout.size()).unwrap_or_else(|| {
                eprintln!(
                    "Unable to allocate the split lookahead cache (--split-cache-bits {bits})"
                );
                std::process::exit(1);
            });
        let meta_raw = meta_map.as_mut_ptr();
        let sets_raw = sets_map.as_mut_ptr();
        debug_assert_eq!((meta_raw as usize) % std::mem::align_of::<SplitMeta>(), 0);
        debug_assert_eq!((sets_raw as usize) % std::mem::align_of::<AlignedSet>(), 0);
        Self {
            _meta_map: meta_map,
            _sets_map: sets_map,
            meta: meta_raw.cast::<SplitMeta>(),
            sets: sets_raw.cast::<AlignedSet>(),
            len,
        }
    }

    #[inline(always)]
    fn meta_unchecked(&self, idx: usize) -> &SplitMeta {
        debug_assert!(idx < self.len);
        // SAFETY: `idx < self.len` (`1 << bits`), and `self.meta` points to `self.len` entries.
        unsafe { &*self.meta.add(idx) }
    }

    #[inline(always)]
    fn set_unchecked(&self, idx: usize) -> &AlignedSet {
        debug_assert!(idx < self.len);
        // SAFETY: `idx < self.len` (`1 << bits`), and `self.sets` points to `self.len` entries.
        unsafe { &*self.sets.add(idx) }
    }
}

pub struct SplitCache {
    bits: usize,
    shift: u32,
    tables: OnceLock<[SplitCacheTable; 2]>,
}

impl SplitCache {
    pub fn new(bits: i32) -> Self {
        let b = (bits as usize).clamp(1, 32);
        Self {
            bits: b,
            shift: (64 - b) as u32,
            tables: OnceLock::new(),
        }
    }

    pub fn init_eager(&self) {
        let _ = self.get_or_alloc();
    }

    fn get_or_alloc(&self) -> &[SplitCacheTable; 2] {
        self.tables.get_or_init(|| {
            let n = 1usize << self.bits;
            [
                SplitCacheTable::new_zeroed(n, self.bits),
                SplitCacheTable::new_zeroed(n, self.bits),
            ]
        })
    }

    #[inline(always)]
    fn prefetch_meta_idx(tab: &SplitCacheTable, idx: usize) {
        let meta_ptr = (tab.meta_unchecked(idx) as *const SplitMeta).cast::<u8>();
        prefetch_line(meta_ptr);
    }

    #[inline(always)]
    fn prefetch_set_idx(tab: &SplitCacheTable, idx: usize) {
        let set_ptr = (tab.set_unchecked(idx) as *const AlignedSet).cast::<u8>();
        prefetch_line(set_ptr);
        // SAFETY: `set_ptr` points to a 128-byte `AlignedSet`; offset 64 is the second 64B line.
        unsafe {
            prefetch_line(set_ptr.add(64));
        }
    }

    #[inline(always)]
    fn prefetch_set_idx_4(tab: &SplitCacheTable, idx: usize, base: usize) {
        let set_ptr = (tab.set_unchecked(idx) as *const AlignedSet).cast::<u8>();
        let line_off = (base & 8) << 3;
        // SAFETY: `set_ptr` points to a 128-byte `AlignedSet`; `line_off` is `0` or `64`.
        unsafe {
            prefetch_line(set_ptr.add(line_off));
        }
    }

    #[inline(always)]
    fn prefetch_both_idx(tab: &SplitCacheTable, idx: usize) {
        Self::prefetch_meta_idx(tab, idx);
        Self::prefetch_set_idx(tab, idx);
    }

    #[inline(always)]
    fn prefetch_both_idx_4(tab: &SplitCacheTable, idx: usize, base: usize) {
        Self::prefetch_meta_idx(tab, idx);
        Self::prefetch_set_idx_4(tab, idx, base);
    }

    #[inline(always)]
    fn prefetch_meta_with_tabs(
        &self,
        tabs: &[SplitCacheTable; 2],
        sl: &SplitLevel,
        high: usize,
        u11: usize,
    ) {
        let key = ((if high != 0 { sl.ctx_h } else { sl.ctx_l }) << 8) | (u11 as u64);
        let idx = split_cache_slot_shift(key, self.shift);
        Self::prefetch_meta_idx(&tabs[high], idx);
    }

    #[inline(always)]
    fn prefetch_both_with_tabs(
        &self,
        tabs: &[SplitCacheTable; 2],
        sl: &SplitLevel,
        high: usize,
        u11: usize,
    ) {
        let key = ((if high != 0 { sl.ctx_h } else { sl.ctx_l }) << 8) | (u11 as u64);
        let idx = split_cache_slot_shift(key, self.shift);
        Self::prefetch_both_idx(&tabs[high], idx);
    }

    #[inline(never)]
    fn compute_and_store_miss(
        tab: &SplitCacheTable,
        idx: usize,
        key: u64,
        fac: &FactoredTables,
        sl: &SplitLevel,
        high: usize,
    ) -> LocalSet {
        let u11 = (key & 0xFF) as usize;
        let mut set = LocalSet::ZERO;
        if high != 0 {
            split_half_set::<true>(fac, sl, u11, &mut set.0);
        } else {
            split_half_set::<false>(fac, sl, u11, &mut set.0);
        }

        let m = tab.meta_unchecked(idx);
        let old = m.seq.load(Ordering::Relaxed);
        if (old & 1) == 0
            && m.seq
                .compare_exchange(
                    old,
                    old.wrapping_add(1),
                    Ordering::Acquire,
                    Ordering::Relaxed,
                )
                .is_ok()
        {
            fence(Ordering::Release);
            m.key.store(key, Ordering::Relaxed);
            store_set_relaxed(tab.set_unchecked(idx), &set);
            m.seq.store(old.wrapping_add(2), Ordering::Release);
        }
        set
    }

    #[inline(always)]
    fn lookup_with_tabs(
        &self,
        tabs: &[SplitCacheTable; 2],
        fac: &FactoredTables,
        sl: &SplitLevel,
        high: usize,
        u11: usize,
    ) -> LocalSet {
        let key = ((if high != 0 { sl.ctx_h } else { sl.ctx_l }) << 8) | (u11 as u64);
        let idx = split_cache_slot_shift(key, self.shift);
        let tab = &tabs[high];
        let m = tab.meta_unchecked(idx);

        let seq = m.seq.load(Ordering::Acquire);
        if seq != 0 && (seq & 1) == 0 && m.key.load(Ordering::Relaxed) == key {
            let got = load_set_relaxed(tab.set_unchecked(idx));
            fence(Ordering::Acquire);
            if m.seq.load(Ordering::Relaxed) == seq {
                return got;
            }
        }
        Self::compute_and_store_miss(tab, idx, key, fac, sl, high)
    }

    #[inline(always)]
    fn memo_or_with_tabs(
        &self,
        tabs: &[SplitCacheTable; 2],
        fac: &FactoredTables,
        sl: &SplitLevel,
        high: usize,
        u11: usize,
        acc: &mut LocalSet,
    ) {
        let set = self.lookup_with_tabs(tabs, fac, sl, high, u11);
        set_or_into(acc, &set);
    }

    #[inline(never)]
    fn compute_and_store_miss_w<const W: usize>(
        tab: &SplitCacheTable,
        idx: usize,
        key: u64,
        fac: &FactoredTables,
        sl: &mut SplitLevel,
        high: usize,
    ) -> LocalSet {
        let u11 = (key & 0xFF) as usize;
        let mut set = LocalSet::ZERO;
        if high != 0 {
            split_half_set_w::<W, true>(fac, sl, u11, &mut set.0);
        } else {
            split_half_set_w::<W, false>(fac, sl, u11, &mut set.0);
        }

        let m = tab.meta_unchecked(idx);
        let old = m.seq.load(Ordering::Relaxed);
        if (old & 1) == 0
            && m.seq
                .compare_exchange(
                    old,
                    old.wrapping_add(1),
                    Ordering::Acquire,
                    Ordering::Relaxed,
                )
                .is_ok()
        {
            fence(Ordering::Release);
            m.key.store(key, Ordering::Relaxed);
            store_set_relaxed(tab.set_unchecked(idx), &set);
            m.seq.store(old.wrapping_add(2), Ordering::Release);
        }
        set
    }

    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    fn lookup_direct_w<const W: usize, const KNOWN13: bool>(
        tab: &SplitCacheTable,
        l0: &mut L0SplitTable,
        key: u64,
        idx: usize,
        l0_idx: usize,
        fac: &FactoredTables,
        sl: &mut SplitLevel,
        high: usize,
        known13_base: usize,
    ) -> LocalSet {
        // SAFETY: `l0_idx < L0_SPLIT_LEN`.
        unsafe {
            if *l0.keys.get_unchecked(l0_idx) == key {
                let s = l0.sets.get_unchecked(l0_idx);
                if KNOWN13 {
                    let mut out = LocalSet::ZERO;
                    out.0[known13_base] = s.0[known13_base];
                    out.0[known13_base + 1] = s.0[known13_base + 1];
                    out.0[known13_base + 2] = s.0[known13_base + 2];
                    out.0[known13_base + 3] = s.0[known13_base + 3];
                    return out;
                }
                return *s;
            }
        }
        let m = tab.meta_unchecked(idx);
        let seq = m.seq.load(Ordering::Acquire);
        if seq != 0 && (seq & 1) == 0 && m.key.load(Ordering::Relaxed) == key {
            let got = if KNOWN13 {
                load_set_4_relaxed(tab.set_unchecked(idx), known13_base)
            } else {
                load_set_relaxed(tab.set_unchecked(idx))
            };
            fence(Ordering::Acquire);
            if m.seq.load(Ordering::Relaxed) == seq {
                // SAFETY: `l0_idx < L0_SPLIT_LEN`.
                unsafe {
                    *l0.keys.get_unchecked_mut(l0_idx) = key;
                    let dst = l0.sets.get_unchecked_mut(l0_idx);
                    if KNOWN13 {
                        dst.0[known13_base] = got.0[known13_base];
                        dst.0[known13_base + 1] = got.0[known13_base + 1];
                        dst.0[known13_base + 2] = got.0[known13_base + 2];
                        dst.0[known13_base + 3] = got.0[known13_base + 3];
                    } else {
                        *dst = got;
                    }
                }
                return got;
            }
        }
        let got = Self::compute_and_store_miss_w::<W>(tab, idx, key, fac, sl, high);
        // SAFETY: `l0_idx < L0_SPLIT_LEN`.
        unsafe {
            *l0.keys.get_unchecked_mut(l0_idx) = key;
            let dst = l0.sets.get_unchecked_mut(l0_idx);
            if KNOWN13 {
                dst.0[known13_base] = got.0[known13_base];
                dst.0[known13_base + 1] = got.0[known13_base + 1];
                dst.0[known13_base + 2] = got.0[known13_base + 2];
                dst.0[known13_base + 3] = got.0[known13_base + 3];
            } else {
                *dst = got;
            }
        }
        got
    }

    /// Fused zero-copy cache lookup + 4-word branchless early-exit intersection against `target`
    /// with thread-local non-atomic L0 `SplitCache` front-end (O13, O22, O23, O26, O28b).
    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    fn lookup_and_intersects_w<const W: usize, const KNOWN13: bool>(
        tab: &SplitCacheTable,
        l0: &mut L0SplitTable,
        key: u64,
        idx: usize,
        l0_idx: usize,
        fac: &FactoredTables,
        sl: &mut SplitLevel,
        high: usize,
        known13_base: usize,
        target: &LocalSet,
    ) -> bool {
        // SAFETY: `l0_idx < L0_SPLIT_LEN`.
        unsafe {
            if *l0.keys.get_unchecked(l0_idx) == key {
                let s = l0.sets.get_unchecked(l0_idx);
                return if KNOWN13 {
                    set_intersects_4(s, target, known13_base)
                } else {
                    set_intersects(s, target)
                };
            }
        }
        let m = tab.meta_unchecked(idx);
        let seq = m.seq.load(Ordering::Acquire);
        if seq != 0 && (seq & 1) == 0 && m.key.load(Ordering::Relaxed) == key {
            let words = &tab.set_unchecked(idx).0;
            let hit = if KNOWN13 {
                let b = known13_base;
                ((words[b].load(Ordering::Relaxed) & target.0[b])
                    | (words[b + 1].load(Ordering::Relaxed) & target.0[b + 1])
                    | (words[b + 2].load(Ordering::Relaxed) & target.0[b + 2])
                    | (words[b + 3].load(Ordering::Relaxed) & target.0[b + 3]))
                    != 0
            } else {
                let mut h = false;
                for c in (0..OVSET_WORDS).step_by(4) {
                    let any = (words[c].load(Ordering::Relaxed) & target.0[c])
                        | (words[c + 1].load(Ordering::Relaxed) & target.0[c + 1])
                        | (words[c + 2].load(Ordering::Relaxed) & target.0[c + 2])
                        | (words[c + 3].load(Ordering::Relaxed) & target.0[c + 3]);
                    if any != 0 {
                        h = true;
                        break;
                    }
                }
                h
            };
            fence(Ordering::Acquire);
            if m.seq.load(Ordering::Relaxed) == seq {
                return hit;
            }
        }
        let set = Self::compute_and_store_miss_w::<W>(tab, idx, key, fac, sl, high);
        // SAFETY: `l0_idx < L0_SPLIT_LEN`.
        unsafe {
            *l0.keys.get_unchecked_mut(l0_idx) = key;
            let dst = l0.sets.get_unchecked_mut(l0_idx);
            if KNOWN13 {
                dst.0[known13_base] = set.0[known13_base];
                dst.0[known13_base + 1] = set.0[known13_base + 1];
                dst.0[known13_base + 2] = set.0[known13_base + 2];
                dst.0[known13_base + 3] = set.0[known13_base + 3];
            } else {
                *dst = set;
            }
        }
        if KNOWN13 {
            set_intersects_4(&set, target, known13_base)
        } else {
            set_intersects(&set, target)
        }
    }
}

const L0_SPLIT_BITS: usize = 9;
const L0_SPLIT_LEN: usize = 1usize << L0_SPLIT_BITS;
const L0_SPLIT_SHIFT: u32 = (64 - L0_SPLIT_BITS) as u32;

/// Thread-local non-atomic SoA L0 `SplitCache` (4 KiB keys in L1d + 64 KiB sets in L2 per half).
struct L0SplitTable {
    keys: Box<[u64]>,
    sets: Box<[LocalSet]>,
}

impl L0SplitTable {
    fn new() -> Self {
        Self {
            keys: vec![u64::MAX; L0_SPLIT_LEN].into_boxed_slice(),
            sets: vec![LocalSet::ZERO; L0_SPLIT_LEN].into_boxed_slice(),
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
struct SplitU33Entry {
    u33: [u64; 4],
    u33_any: u64,
    word_idx: u8,
    ov23: u8,
}

#[derive(Clone, Copy)]
struct SplitU12Plan {
    any_r22: u64,
    p22: u16,
    start: u16,
    len: u16,
}

#[derive(Default)]
struct SplitU33Cache {
    ctx: u64,
    plans: Vec<SplitU12Plan>,
    entries: Vec<SplitU33Entry>,
}

/// Self-keyed worker-local `cand_low` union cache (~544 B, L1d-resident, zero `SplitLevel` bloat).
struct SplitLowCache {
    low_a: usize,
    ctx_l: u64,
    cand_low: u16,
    ready_mask: u8,
    nonzero_mask: u8,
    unions: [LocalSet; 4],
}

impl Default for SplitLowCache {
    fn default() -> Self {
        Self {
            low_a: 0,
            ctx_l: 0,
            cand_low: u16::MAX,
            ready_mask: 0,
            nonzero_mask: 0,
            unions: [LocalSet::ZERO; 4],
        }
    }
}

struct LookaheadLevel {
    built0: bool,
    built1: bool,
    row13_known: bool,
    row_a2: u16,
    row_b1: u16,
    row_b2: u16,
    row_c1: u16,
    row_c2: u16,
    table11_fac: u32,
    table11_pair: *const u8,
    list12_pair: (*const u8, usize),
    list13_pair: (*const u8, usize),
    list12: Vec<u16>,
    list13: Vec<u16>,
    tables22_pair: Vec<*const u8>,
    tables23_pair: Vec<*const u8>,
    u33_bits: Vec<u64>,
    u33_nonempty_h: Vec<u64>,
    u33_nonempty_l: Vec<u32>,
    done_i13: Vec<u16>,
    last_hit_i12: u16,
    mask12_bits: [u64; 4],
    tables22_fac: Vec<u32>,
    tables23_fac: Vec<u32>,
}

impl Default for LookaheadLevel {
    fn default() -> Self {
        Self {
            built0: false,
            built1: false,
            row13_known: false,
            row_a2: 0,
            row_b1: 0,
            row_b2: 0,
            row_c1: 0,
            row_c2: 0,
            table11_fac: 0,
            table11_pair: ptr::null(),
            list12_pair: (ptr::null(), 0),
            list13_pair: (ptr::null(), 0),
            list12: Vec::new(),
            list13: Vec::new(),
            tables22_pair: Vec::new(),
            tables23_pair: Vec::new(),
            u33_bits: Vec::new(),
            u33_nonempty_h: Vec::new(),
            u33_nonempty_l: Vec::new(),
            done_i13: Vec::new(),
            last_hit_i12: 0,
            mask12_bits: [0u64; 4],
            tables22_fac: Vec::new(),
            tables23_fac: Vec::new(),
        }
    }
}

// SAFETY: `LookaheadLevel` is owned exclusively by a single `WorkerScratch` (never shared across
// threads); its raw pointers only point into the immutable `PairTables` arena.
unsafe impl Send for LookaheadLevel {}

/// Zero-copy split-mode level cache (~144 B vs ~1,136 B, O13).
/// Stores pointers into immutable `FactoredTables::{low_half_rows, high_half_rows}` plus inline
/// `single13_l/h: u8` for `known13` (avoiding any self-referential pointer).
struct SplitLevel {
    built: bool,
    empty: bool,
    known13: bool,
    single13_l: u8,
    single13_h: u8,
    low_a: usize,
    high_a: usize,
    ctx_l: u64,
    ctx_h: u64,
    ctx_l_prefix: u64,
    ctx_h_prefix: u64,
    b2_l: usize,
    c2_l: usize,
    b2_h: usize,
    c2_h: usize,
    list12_l: (*const u8, usize),
    list12_h: (*const u8, usize),
    list13_l: (*const u8, usize),
    list13_h: (*const u8, usize),
    u33_cache: [SplitU33Cache; 2],
}

// SAFETY: `SplitLevel` is thread-local inside `WorkerScratch`; raw pointers only reference
// immutable `FactoredTables` buffers that outlive the search.
unsafe impl Send for SplitLevel {}

impl Default for SplitLevel {
    fn default() -> Self {
        Self {
            built: false,
            empty: false,
            known13: false,
            single13_l: 0,
            single13_h: 0,
            low_a: 0,
            high_a: 0,
            ctx_l: 0,
            ctx_h: 0,
            ctx_l_prefix: 0,
            ctx_h_prefix: 0,
            b2_l: 0,
            c2_l: 0,
            b2_h: 0,
            c2_h: 0,
            list12_l: (ptr::null(), 0),
            list12_h: (ptr::null(), 0),
            list13_l: (ptr::null(), 0),
            list13_h: (ptr::null(), 0),
            u33_cache: [
                SplitU33Cache {
                    ctx: u64::MAX,
                    plans: Vec::new(),
                    entries: Vec::new(),
                },
                SplitU33Cache {
                    ctx: u64::MAX,
                    plans: Vec::new(),
                    entries: Vec::new(),
                },
            ],
        }
    }
}

impl SplitLevel {
    #[inline(always)]
    fn list12_slice<const HIGH: bool>(&self) -> &[u8] {
        let (p, len) = if HIGH { self.list12_h } else { self.list12_l };
        if len == 0 {
            &[]
        } else {
            // SAFETY: `p..p + len` points into immutable `FactoredTables` half-row buffers.
            unsafe { std::slice::from_raw_parts(p, len) }
        }
    }

    #[inline(always)]
    fn list13_slice<const HIGH: bool>(&self) -> &[u8] {
        if self.known13 {
            if HIGH {
                std::slice::from_ref(&self.single13_h)
            } else {
                std::slice::from_ref(&self.single13_l)
            }
        } else {
            let (p, len) = if HIGH { self.list13_h } else { self.list13_l };
            if len == 0 {
                &[]
            } else {
                // SAFETY: `p..p + len` points into immutable `FactoredTables` half-row buffers.
                unsafe { std::slice::from_raw_parts(p, len) }
            }
        }
    }
}

#[repr(align(128))]
pub struct WorkerScratch {
    pub build_scratch: BuildScratch,
    decode_cap: usize,
    la_levels: Vec<LookaheadLevel>,
    split_levels: Vec<SplitLevel>,
    ref_decode: [Vec<u16>; 5],
    la_decode11: Vec<u16>,
    la_decode22: Vec<u16>,
    la_decode23: Vec<u16>,
    la_lists22_pair: Vec<(*const u8, usize)>,
    la_lists22_fac: Vec<(usize, usize)>,
    fac_r22_pairs: Vec<(u32, u64)>,
    split_low_cache: SplitLowCache,
    l0_split: Option<[L0SplitTable; 2]>,
    pub level_decode_bufs: Vec<Box<[u16]>>,
    pub cache: super::sys::AlignedBuf<CacheEntry>,
    pub cache_mask: usize,
    pub cache_enabled: bool,
}

// SAFETY: `WorkerScratch` is owned by one worker thread at a time; raw pointers inside only
// reference the immutable `PairTables` arena.
unsafe impl Send for WorkerScratch {}

impl WorkerScratch {
    pub fn new(
        width: usize,
        hdr_words: usize,
        decode_cap: usize,
        cache_size: usize,
        cache_enabled: bool,
        use_factored: bool,
    ) -> Self {
        let cache = if cache_enabled {
            super::sys::AlignedBuf::new_zeroed_4k(cache_size)
        } else {
            super::sys::AlignedBuf::new_zeroed(0)
        };
        let need_fac_decode = use_factored || width >= 10;
        let need_pair_lists = !use_factored && width >= 10;
        Self {
            build_scratch: BuildScratch::new(width, hdr_words),
            decode_cap,
            la_levels: Vec::new(),
            split_levels: Vec::new(),
            ref_decode: std::array::from_fn(|_| {
                if cache_enabled || cfg!(feature = "la-verify") {
                    vec![0u16; decode_cap]
                } else {
                    Vec::new()
                }
            }),
            la_decode11: if need_fac_decode {
                vec![0u16; decode_cap]
            } else {
                Vec::new()
            },
            la_decode22: if need_fac_decode {
                vec![0u16; decode_cap]
            } else {
                Vec::new()
            },
            la_decode23: if need_fac_decode {
                vec![0u16; decode_cap]
            } else {
                Vec::new()
            },
            la_lists22_pair: if need_pair_lists {
                vec![(ptr::null(), 0usize); decode_cap]
            } else {
                Vec::new()
            },
            la_lists22_fac: Vec::new(),
            fac_r22_pairs: Vec::new(),
            split_low_cache: SplitLowCache::default(),
            l0_split: None,
            level_decode_bufs: Vec::new(),
            cache,
            cache_mask: cache_size.saturating_sub(1),
            cache_enabled,
        }
    }

    #[inline]
    pub fn ensure_decode_bufs(&mut self, stack_len: usize) {
        if self.level_decode_bufs.len() < stack_len {
            let cap = self.decode_cap;
            self.level_decode_bufs
                .resize_with(stack_len, || vec![0u16; cap].into_boxed_slice());
        }
    }

    pub fn level_decode_buf(&mut self, level: usize) -> &mut [u16] {
        if level >= self.level_decode_bufs.len() {
            let cap = self.decode_cap;
            self.level_decode_bufs
                .resize_with(level + 1, || vec![0u16; cap].into_boxed_slice());
        }
        &mut self.level_decode_bufs[level]
    }

    #[inline]
    pub fn forget_level(&mut self, level: usize) {
        if level < self.la_levels.len() {
            self.la_levels[level].built0 = false;
            self.la_levels[level].built1 = false;
        }
        if level < self.split_levels.len() {
            self.split_levels[level].built = false;
        }
    }

    #[inline]
    fn ensure_la_level(&mut self, level: usize) {
        if level >= self.la_levels.len() {
            let mut ncap = if self.la_levels.is_empty() {
                64
            } else {
                self.la_levels.len()
            };
            while ncap <= level {
                ncap *= 2;
            }
            self.la_levels.resize_with(ncap, LookaheadLevel::default);
        }
    }

    #[inline]
    fn ensure_split_level(&mut self, level: usize) {
        if level >= self.split_levels.len() {
            let mut ncap = if self.split_levels.is_empty() {
                64
            } else {
                self.split_levels.len()
            };
            while ncap <= level {
                ncap *= 2;
            }
            self.split_levels.resize_with(ncap, SplitLevel::default);
        }
    }

    #[inline]
    fn cache_lookup(&mut self, id1: u64, id2: u64, id3: u64, rows_key: i32) -> i32 {
        if !self.cache_enabled {
            return 0;
        }
        let mut slot = id1
            .wrapping_add(17u64.wrapping_mul(id2))
            .wrapping_add(257u64.wrapping_mul(id3))
            .wrapping_add(513u64.wrapping_mul(u64::from(rows_key as u32)));
        slot ^= slot >> 16;
        slot = slot.wrapping_add(slot >> 15);
        let idx = (slot as usize) & self.cache_mask;
        let entry = &mut self.cache[idx];
        if entry.id1 == id1 && entry.id2 == id2 && entry.id3 == id3 && entry.rows_key == rows_key {
            return -2 + entry.r;
        }
        entry.id1 = id1;
        entry.id2 = id2;
        entry.id3 = id3;
        entry.rows_key = rows_key;
        idx as i32
    }

    #[inline]
    fn cache_store(&mut self, slot: i32, result: i32) {
        if self.cache_enabled {
            self.cache[slot as usize].r = result;
        }
    }
}

pub struct LookaheadConfig {
    pub lookahead_depth: i32,
    pub use_split_lookahead: i32,
    pub lookahead_budget: i64,
    pub use_cache: bool,
}

#[inline]
#[expect(
    clippy::too_many_arguments,
    reason = "matches C lookAhead hot-path signature without extra indirection"
)]
pub fn look_ahead(
    tables: &Tables,
    phases: &Phases,
    la_cfg: &LookaheadConfig,
    split_cache: &SplitCache,
    scratch: &mut WorkerScratch,
    memusage: &AtomicI64,
    path_rows: &[Row],
    cand_row: usize,
    row_phase: usize,
) -> bool {
    if la_cfg.use_cache {
        return look_ahead_reference(
            tables, phases, scratch, memusage, path_rows, cand_row, row_phase,
        );
    }
    if la_cfg.lookahead_depth == 3 {
        let res = match la_cfg.use_split_lookahead {
            1 => look_ahead_split(
                tables,
                phases,
                split_cache,
                scratch,
                memusage,
                path_rows,
                cand_row,
                row_phase,
            ),
            2 => {
                let r = look_ahead_fast(
                    tables,
                    phases,
                    la_cfg.lookahead_depth,
                    la_cfg.lookahead_budget,
                    scratch,
                    memusage,
                    path_rows,
                    cand_row,
                    row_phase,
                );
                if r >= 0 {
                    r != 0
                } else {
                    look_ahead_split(
                        tables,
                        phases,
                        split_cache,
                        scratch,
                        memusage,
                        path_rows,
                        cand_row,
                        row_phase,
                    )
                }
            }
            _ => {
                look_ahead_fast(
                    tables,
                    phases,
                    la_cfg.lookahead_depth,
                    -1,
                    scratch,
                    memusage,
                    path_rows,
                    cand_row,
                    row_phase,
                ) != 0
            }
        };
        #[cfg(feature = "la-verify")]
        {
            let expected = look_ahead_reference(
                tables, phases, scratch, memusage, path_rows, cand_row, row_phase,
            );
            assert_eq!(
                res, expected,
                "la-verify mismatch: cand_row={cand_row} row_phase={row_phase} cand={} split={} factored={} fast={res} ref={expected}",
                path_rows[cand_row], la_cfg.use_split_lookahead, tables.use_factored,
            );
        }
        res
    } else {
        look_ahead_fast(
            tables,
            phases,
            la_cfg.lookahead_depth,
            -1,
            scratch,
            memusage,
            path_rows,
            cand_row,
            row_phase,
        ) != 0
    }
}

fn look_ahead_reference(
    tables: &Tables,
    phases: &Phases,
    scratch: &mut WorkerScratch,
    memusage: &AtomicI64,
    path_rows: &[Row],
    cand_row: usize,
    row_phase: usize,
) -> bool {
    let p = phases.period;
    let f = phases.fwd_off[row_phase];
    let d = phases.double_off[row_phase];
    let t = phases.triple_off[row_phase];

    let (len11, id11) = tables.fill_successors_with_id(
        usize::from(path_rows[cand_row - p - f]),
        usize::from(path_rows[cand_row - f]),
        usize::from(path_rows[cand_row]),
        &mut scratch.ref_decode[0],
        &mut scratch.build_scratch,
        memusage,
    );
    if len11 == 0 {
        return false;
    }

    let (len12, id12) = tables.fill_successors_with_id(
        usize::from(path_rows[cand_row - p - d]),
        usize::from(path_rows[cand_row - d]),
        usize::from(path_rows[cand_row - f]),
        &mut scratch.ref_decode[1],
        &mut scratch.build_scratch,
        memusage,
    );
    if len12 == 0 {
        return false;
    }

    let (len13, id13) = if t >= p {
        let only = path_rows[cand_row + p - t];
        scratch.ref_decode[2][0] = only;
        // Bit 63 tags singleton row IDs so they never collide with factored table IDs
        // (which can have high bits == 0 when row1 == 0 && row2 == 0) or pair table IDs.
        (1usize, (1u64 << 63) | u64::from(only))
    } else {
        tables.fill_successors_with_id(
            usize::from(path_rows[cand_row - p - t]),
            usize::from(path_rows[cand_row - t]),
            usize::from(path_rows[cand_row - d]),
            &mut scratch.ref_decode[2],
            &mut scratch.build_scratch,
            memusage,
        )
    };
    if len13 == 0 {
        return false;
    }

    let rows_key =
        ((i32::from(path_rows[cand_row - d])) << tables.width) + i32::from(path_rows[cand_row - t]);
    let cache_slot = scratch.cache_lookup(id11, id12, id13, rows_key);
    if cache_slot < 0 {
        return (cache_slot + 2) != 0;
    }

    let row_b2 = usize::from(path_rows[cand_row - d]);
    let row_c2 = usize::from(path_rows[cand_row - t]);

    for i11 in 0..len11 {
        let row11 = usize::from(scratch.ref_decode[0][i11]);
        for i12 in 0..len12 {
            let row12 = usize::from(scratch.ref_decode[1][i12]);
            let len22 = tables.fill_successors(
                row_b2,
                row12,
                row11,
                &mut scratch.ref_decode[3],
                &mut scratch.build_scratch,
                memusage,
            );
            if len22 == 0 {
                continue;
            }
            for i13 in 0..len13 {
                let row13 = usize::from(scratch.ref_decode[2][i13]);
                let len23 = tables.fill_successors(
                    row_c2,
                    row13,
                    row12,
                    &mut scratch.ref_decode[4],
                    &mut scratch.build_scratch,
                    memusage,
                );
                if len23 == 0 {
                    continue;
                }
                for i23 in 0..len23 {
                    let row23 = usize::from(scratch.ref_decode[4][i23]);
                    if tables.use_factored {
                        let fac = tables.factored.as_ref().expect("factored tables");
                        let t33 = fac.table_ref(row13, row23);
                        for i22 in 0..len22 {
                            if fac.has_row(t33, usize::from(scratch.ref_decode[3][i22])) {
                                scratch.cache_store(cache_slot, 1);
                                return true;
                            }
                        }
                    } else {
                        let pt = tables.pair.as_ref().expect("pair tables");
                        let t33 = pt.table_for(
                            row13,
                            row23,
                            &tables.rule_eval,
                            &tables.row_order,
                            &mut scratch.build_scratch,
                            memusage,
                        );
                        for i22 in 0..len22 {
                            if pt.has_row(t33, usize::from(scratch.ref_decode[3][i22])) {
                                scratch.cache_store(cache_slot, 1);
                                return true;
                            }
                        }
                    }
                }
            }
        }
    }

    scratch.cache_store(cache_slot, 0);
    false
}

#[allow(clippy::too_many_arguments)]
fn look_ahead_fast(
    tables: &Tables,
    phases: &Phases,
    lookahead_depth: i32,
    budget: i64,
    scratch: &mut WorkerScratch,
    memusage: &AtomicI64,
    path_rows: &[Row],
    cand_row: usize,
    row_phase: usize,
) -> i32 {
    if phases.triple_off[row_phase] == phases.period {
        return if tables.use_factored {
            look_ahead_c3_factored(
                tables,
                phases,
                lookahead_depth,
                budget,
                scratch,
                path_rows,
                cand_row,
                row_phase,
            )
        } else {
            look_ahead_c3_pair(
                tables,
                phases,
                lookahead_depth,
                budget,
                scratch,
                memusage,
                path_rows,
                cand_row,
                row_phase,
            )
        };
    }
    if tables.use_factored {
        look_ahead_fast_factored(
            tables,
            phases,
            lookahead_depth,
            budget,
            scratch,
            path_rows,
            cand_row,
            row_phase,
        )
    } else {
        look_ahead_fast_pair(
            tables,
            phases,
            lookahead_depth,
            budget,
            scratch,
            memusage,
            path_rows,
            cand_row,
            row_phase,
        )
    }
}

#[allow(clippy::too_many_arguments)]
fn look_ahead_fast_pair(
    tables: &Tables,
    phases: &Phases,
    lookahead_depth: i32,
    budget: i64,
    scratch: &mut WorkerScratch,
    memusage: &AtomicI64,
    path_rows: &[Row],
    cand_row: usize,
    row_phase: usize,
) -> i32 {
    let pt: &PairTables = tables.pair.as_ref().expect("pair tables");
    scratch.ensure_la_level(cand_row);
    if !scratch.la_levels[cand_row].built0 {
        let p = phases.period;
        let f = phases.fwd_off[row_phase];
        let d = phases.double_off[row_phase];
        let t = phases.triple_off[row_phase];
        let row13_known = t >= p;
        let row_a1 = usize::from(path_rows[cand_row - p - f]);
        let row_a2 = usize::from(path_rows[cand_row - f]);
        let row_b1 = usize::from(path_rows[cand_row - p - d]);
        let row_b2 = usize::from(path_rows[cand_row - d]);
        let row_c2 = usize::from(path_rows[cand_row - t]);
        let row_c1 = if row13_known {
            usize::from(path_rows[cand_row + p - t])
        } else {
            usize::from(path_rows[cand_row - p - t])
        };
        let t11 = pt.table_for(
            row_a1,
            row_a2,
            &tables.rule_eval,
            &tables.row_order,
            &mut scratch.build_scratch,
            memusage,
        );
        let lvl = &mut scratch.la_levels[cand_row];
        lvl.row13_known = row13_known;
        lvl.row_a2 = row_a2 as u16;
        lvl.row_b1 = row_b1 as u16;
        lvl.row_b2 = row_b2 as u16;
        lvl.row_c1 = row_c1 as u16;
        lvl.row_c2 = row_c2 as u16;
        lvl.table11_pair = t11;
        lvl.built0 = true;
    }

    let table11 = scratch.la_levels[cand_row].table11_pair;
    let cand = usize::from(path_rows[cand_row]);
    let list11 = pt.bucket_entries(table11, cand);
    let len11 = list11.len();
    if len11 == 0 {
        return 0;
    }

    if !scratch.la_levels[cand_row].built1 {
        let (row_b1, row_b2, row_a2, row_c1, row_c2, row13_known) = {
            let lvl = &scratch.la_levels[cand_row];
            (
                usize::from(lvl.row_b1),
                usize::from(lvl.row_b2),
                usize::from(lvl.row_a2),
                usize::from(lvl.row_c1),
                usize::from(lvl.row_c2),
                lvl.row13_known,
            )
        };
        let tb = pt.table_for(
            row_b1,
            row_b2,
            &tables.rule_eval,
            &tables.row_order,
            &mut scratch.build_scratch,
            memusage,
        );
        let l12 = pt.bucket_entries(tb, row_a2);
        let l12_pair = match l12 {
            PairEntries::U8(s) => (s.as_ptr(), s.len()),
            PairEntries::U16(s) => (s.as_ptr().cast::<u8>(), s.len()),
        };
        let l13 = if l12.is_empty() {
            (ptr::null(), 0usize)
        } else if !row13_known {
            let tc = pt.table_for(
                row_c1,
                row_c2,
                &tables.rule_eval,
                &tables.row_order,
                &mut scratch.build_scratch,
                memusage,
            );
            match pt.bucket_entries(tc, row_b2) {
                PairEntries::U8(s) => (s.as_ptr(), s.len()),
                PairEntries::U16(s) => (s.as_ptr().cast::<u8>(), s.len()),
            }
        } else {
            (ptr::null(), 1usize)
        };
        let lvl = &mut scratch.la_levels[cand_row];
        lvl.list12_pair = l12_pair;
        lvl.list13_pair = l13;
        lvl.tables22_pair.clear();
        lvl.tables22_pair.resize(l12_pair.1, ptr::null());
        lvl.tables23_pair.clear();
        lvl.tables23_pair.resize(l13.1, ptr::null());
        lvl.built1 = true;
    }

    let lvl = &mut scratch.la_levels[cand_row];
    let build_scratch = &mut scratch.build_scratch;
    if scratch.la_lists22_pair.len() < scratch.decode_cap {
        scratch
            .la_lists22_pair
            .resize(scratch.decode_cap, (ptr::null(), 0));
    }
    let la_lists22_pair = scratch.la_lists22_pair.as_mut_slice();
    let row_b2 = usize::from(lvl.row_b2);
    let row_c1 = usize::from(lvl.row_c1);
    let row_c2 = usize::from(lvl.row_c2);
    let row13_known = lvl.row13_known;
    let (l12_ptr, l12_len) = lvl.list12_pair;
    let (l13_ptr, l13_len) = lvl.list13_pair;
    let is_u8 = pt.is_u8();
    let can_mark_dead = budget < 0 && lookahead_depth >= 2;

    let mut work = 0i64;
    for (i12, table22_slot) in lvl.tables22_pair.iter_mut().enumerate().take(l12_len) {
        let mut table22 = *table22_slot;
        if table22 == DEAD_TABLE_PTR {
            continue;
        }
        // SAFETY: `i12 < l12_len` and `l12_ptr` points into the immutable `PairTables` arena.
        let row12 = unsafe {
            if is_u8 {
                usize::from(*l12_ptr.add(i12))
            } else {
                usize::from(*l12_ptr.cast::<u16>().add(i12))
            }
        };
        if table22.is_null() {
            table22 = pt.table_for(
                row_b2,
                row12,
                &tables.rule_eval,
                &tables.row_order,
                build_scratch,
                memusage,
            );
            *table22_slot = table22;
        }

        let mut num_lists = 0usize;
        let mut used = 0i64;
        for i11 in 0..len11 {
            let r11 = match list11 {
                PairEntries::U8(s) => usize::from(s[i11]),
                PairEntries::U16(s) => usize::from(s[i11]),
            };
            let l22 = pt.bucket_entries(table22, r11);
            if !l22.is_empty() {
                let pair_ptr = match l22 {
                    PairEntries::U8(s) => (s.as_ptr(), s.len()),
                    PairEntries::U16(s) => (s.as_ptr().cast::<u8>(), s.len()),
                };
                debug_assert!(num_lists < la_lists22_pair.len());
                // SAFETY: `list11.len() <= decode_cap == la_lists22_pair.len()`.
                unsafe {
                    *la_lists22_pair.get_unchecked_mut(num_lists) = pair_ptr;
                }
                num_lists += 1;
                used += l22.len() as i64;
            }
        }
        work += len11 as i64;
        if num_lists == 0 {
            continue;
        }
        if lookahead_depth == 1 {
            return 1;
        }

        let lists22 = &la_lists22_pair[..num_lists];
        let mut any_list23 = false;
        for (i13, table23_slot) in lvl.tables23_pair.iter_mut().enumerate().take(l13_len) {
            let row13 = if row13_known {
                row_c1
            } else {
                // SAFETY: `i13 < l13_len` and `l13_ptr` points into the immutable `PairTables` arena.
                unsafe {
                    if is_u8 {
                        usize::from(*l13_ptr.add(i13))
                    } else {
                        usize::from(*l13_ptr.cast::<u16>().add(i13))
                    }
                }
            };
            let mut table23 = *table23_slot;
            if table23.is_null() {
                table23 = pt.table_for(
                    row_c2,
                    row13,
                    &tables.rule_eval,
                    &tables.row_order,
                    build_scratch,
                    memusage,
                );
                *table23_slot = table23;
            }
            let list23 = pt.bucket_entries(table23, row12);
            if list23.is_empty() {
                continue;
            }
            any_list23 = true;
            if lookahead_depth == 2 {
                return 1;
            }
            for i23 in 0..list23.len() {
                let r23 = match list23 {
                    PairEntries::U8(s) => usize::from(s[i23]),
                    PairEntries::U16(s) => usize::from(s[i23]),
                };
                let table33 = pt.table_for(
                    row13,
                    r23,
                    &tables.rule_eval,
                    &tables.row_order,
                    build_scratch,
                    memusage,
                );
                for &(l22_ptr, l22_len) in lists22 {
                    if is_u8 {
                        // SAFETY: `l22_ptr..l22_ptr + l22_len` points into the immutable arena.
                        let slice = unsafe { std::slice::from_raw_parts(l22_ptr, l22_len) };
                        for &r22 in slice {
                            if pt.has_row(table33, usize::from(r22)) {
                                return 1;
                            }
                        }
                    } else {
                        // SAFETY: `l22_ptr..l22_ptr + l22_len` points into the immutable arena.
                        let slice =
                            unsafe { std::slice::from_raw_parts(l22_ptr.cast::<u16>(), l22_len) };
                        for &r22 in slice {
                            if pt.has_row(table33, usize::from(r22)) {
                                return 1;
                            }
                        }
                    }
                }
                work += used;
                if budget >= 0 && work > budget {
                    return -1;
                }
            }
        }
        if can_mark_dead && !any_list23 {
            *table22_slot = DEAD_TABLE_PTR;
        }
    }
    0
}

#[allow(clippy::too_many_arguments)]
fn look_ahead_fast_factored(
    tables: &Tables,
    phases: &Phases,
    lookahead_depth: i32,
    budget: i64,
    scratch: &mut WorkerScratch,
    path_rows: &[Row],
    cand_row: usize,
    row_phase: usize,
) -> i32 {
    let fac: &FactoredTables = tables.factored.as_ref().expect("factored tables");
    scratch.ensure_la_level(cand_row);
    if !scratch.la_levels[cand_row].built0 {
        let p = phases.period;
        let f = phases.fwd_off[row_phase];
        let d = phases.double_off[row_phase];
        let t = phases.triple_off[row_phase];
        let row13_known = t >= p;
        let row_a1 = usize::from(path_rows[cand_row - p - f]);
        let row_a2 = usize::from(path_rows[cand_row - f]);
        let row_b1 = usize::from(path_rows[cand_row - p - d]);
        let row_b2 = usize::from(path_rows[cand_row - d]);
        let row_c2 = usize::from(path_rows[cand_row - t]);
        let row_c1 = if row13_known {
            usize::from(path_rows[cand_row + p - t])
        } else {
            usize::from(path_rows[cand_row - p - t])
        };
        let t11 = fac.table_ref(row_a1, row_a2);
        let lvl = &mut scratch.la_levels[cand_row];
        lvl.row13_known = row13_known;
        lvl.row_a2 = row_a2 as u16;
        lvl.row_b1 = row_b1 as u16;
        lvl.row_b2 = row_b2 as u16;
        lvl.row_c1 = row_c1 as u16;
        lvl.row_c2 = row_c2 as u16;
        lvl.table11_fac = t11;
        lvl.built0 = true;
    }

    let table11 = scratch.la_levels[cand_row].table11_fac;
    let cand = usize::from(path_rows[cand_row]);
    if !fac.has_row(table11, cand) {
        return 0;
    }
    let len11 = fac.rows(table11, cand, &mut scratch.la_decode11).len();

    if !scratch.la_levels[cand_row].built1 {
        let lvl = &mut scratch.la_levels[cand_row];
        let tb = fac.table_ref(usize::from(lvl.row_b1), usize::from(lvl.row_b2));
        let l12 = fac.rows(tb, usize::from(lvl.row_a2), &mut scratch.la_decode22);
        lvl.list12.clear();
        lvl.list12.extend_from_slice(l12);
        lvl.list13.clear();
        if !lvl.list12.is_empty() {
            if lvl.row13_known {
                lvl.list13.push(lvl.row_c1);
            } else {
                let tc = fac.table_ref(usize::from(lvl.row_c1), usize::from(lvl.row_c2));
                let l13 = fac.rows(tc, usize::from(lvl.row_b2), &mut scratch.la_decode23);
                lvl.list13.extend_from_slice(l13);
            }
        }
        lvl.tables22_fac.clear();
        lvl.tables22_fac.resize(lvl.list12.len(), 0);
        lvl.tables23_fac.clear();
        lvl.tables23_fac.resize(lvl.list13.len(), 0);
        lvl.built1 = true;
    }

    // `-DINNER_SPLIT` fast path when factored && depth == 3 && budget < 0 (O5 hoisted inner23)
    if lookahead_depth == 3 && budget < 0 {
        let lvl = &mut scratch.la_levels[cand_row];
        let list11 = &scratch.la_decode11[..len11];
        let keep11 = scratch.la_decode22.as_mut_slice();
        let list12 = lvl.list12.as_slice();
        let list13 = lvl.list13.as_slice();
        let tables22 = lvl.tables22_fac.as_mut_slice();
        let tables23 = lvl.tables23_fac.as_mut_slice();
        let row_b2 = usize::from(lvl.row_b2);
        let row_c2 = usize::from(lvl.row_c2);
        debug_assert_eq!(list12.len(), tables22.len());
        debug_assert_eq!(list13.len(), tables23.len());
        debug_assert!(list11.len() <= keep11.len());

        for i12 in 0..list12.len() {
            // SAFETY: `i12 < list12.len() == tables22.len()`.
            let (row12, table22) = unsafe {
                let r12 = usize::from(*list12.get_unchecked(i12));
                let slot = tables22.get_unchecked_mut(i12);
                if *slot == 0 {
                    *slot = fac.table_ref(row_b2, r12);
                }
                (r12, *slot)
            };
            let mut nk = 0usize;
            for &r11 in list11 {
                if fac.has_row(table22, usize::from(r11)) {
                    // SAFETY: `nk < list11.len() <= keep11.len()`.
                    unsafe {
                        *keep11.get_unchecked_mut(nk) = r11;
                    }
                    nk += 1;
                }
            }
            if nk == 0 {
                continue;
            }
            for i13 in 0..list13.len() {
                // SAFETY: `i13 < list13.len() == tables23.len()`.
                let (row13, table23) = unsafe {
                    let r13 = usize::from(*list13.get_unchecked(i13));
                    let slot = tables23.get_unchecked_mut(i13);
                    if *slot == 0 {
                        *slot = fac.table_ref(row_c2, r13);
                    }
                    (r13, *slot)
                };
                let Some(desc23) = fac.prepare_inner_23(table23, row12, row13) else {
                    continue;
                };
                for k in 0..nk {
                    // SAFETY: `k < nk <= keep11.len()`.
                    let r11 = usize::from(unsafe { *keep11.get_unchecked(k) });
                    if fac.factored_inner_with_23(table22, r11, &desc23) {
                        return 1;
                    }
                }
            }
        }
        return 0;
    }

    let lvl = &mut scratch.la_levels[cand_row];
    let list11 = &scratch.la_decode11[..len11];
    let mut work = 0i64;
    for i12 in 0..lvl.list12.len() {
        let row12 = usize::from(lvl.list12[i12]);
        let mut table22 = lvl.tables22_fac[i12];
        if table22 == 0 {
            table22 = fac.table_ref(usize::from(lvl.row_b2), row12);
            lvl.tables22_fac[i12] = table22;
        }
        scratch.la_lists22_fac.clear();
        let mut used = 0usize;
        for &r11 in list11 {
            let n = fac
                .rows(table22, usize::from(r11), &mut scratch.la_decode22[used..])
                .len();
            if n != 0 {
                scratch.la_lists22_fac.push((used, n));
                used += n;
            }
        }
        work += len11 as i64;
        if scratch.la_lists22_fac.is_empty() {
            continue;
        }
        if lookahead_depth == 1 {
            return 1;
        }

        for i13 in 0..lvl.list13.len() {
            let row13 = usize::from(lvl.list13[i13]);
            let mut table23 = lvl.tables23_fac[i13];
            if table23 == 0 {
                table23 = fac.table_ref(usize::from(lvl.row_c2), row13);
                lvl.tables23_fac[i13] = table23;
            }
            if !fac.has_row(table23, row12) {
                continue;
            }
            let len23 = fac.rows(table23, row12, &mut scratch.la_decode23).len();
            if lookahead_depth == 2 && len23 != 0 {
                return 1;
            }
            for k in 0..len23 {
                let t33 = fac.table_ref(row13, usize::from(scratch.la_decode23[k]));
                for &(off, len) in &scratch.la_lists22_fac {
                    for &r22 in &scratch.la_decode22[off..off + len] {
                        if fac.has_row(t33, usize::from(r22)) {
                            return 1;
                        }
                    }
                }
                work += used as i64;
                if budget >= 0 && work > budget {
                    return -1;
                }
            }
        }
    }
    0
}

/// Dedicated `triple_off == period` (`c/3`) pair-table lookahead fast path (O3).
/// `row13` is fixed to `cand` (a singleton), while `table11`, `list12`, and `tables22` remain
/// invariant across sibling candidates at `cand_row`.
#[allow(clippy::too_many_arguments)]
fn look_ahead_c3_pair(
    tables: &Tables,
    phases: &Phases,
    lookahead_depth: i32,
    budget: i64,
    scratch: &mut WorkerScratch,
    memusage: &AtomicI64,
    path_rows: &[Row],
    cand_row: usize,
    row_phase: usize,
) -> i32 {
    let pt: &PairTables = tables.pair.as_ref().expect("pair tables");
    scratch.ensure_la_level(cand_row);
    if !scratch.la_levels[cand_row].built0 {
        let p = phases.period;
        let f = phases.fwd_off[row_phase];
        let d = phases.double_off[row_phase];
        let t = phases.triple_off[row_phase];
        let row_a1 = usize::from(path_rows[cand_row - p - f]);
        let row_a2 = usize::from(path_rows[cand_row - f]);
        let row_b1 = usize::from(path_rows[cand_row - p - d]);
        let row_b2 = usize::from(path_rows[cand_row - d]);
        let row_c2 = usize::from(path_rows[cand_row - t]);
        let t11 = pt.table_for(
            row_a1,
            row_a2,
            &tables.rule_eval,
            &tables.row_order,
            &mut scratch.build_scratch,
            memusage,
        );
        let lvl = &mut scratch.la_levels[cand_row];
        lvl.row13_known = true;
        lvl.row_a2 = row_a2 as u16;
        lvl.row_b1 = row_b1 as u16;
        lvl.row_b2 = row_b2 as u16;
        lvl.row_c2 = row_c2 as u16;
        lvl.table11_pair = t11;
        lvl.built0 = true;
    }

    let table11 = scratch.la_levels[cand_row].table11_pair;
    let cand = usize::from(path_rows[cand_row]);
    let list11 = pt.bucket_entries(table11, cand);
    let len11 = list11.len();
    if len11 == 0 {
        return 0;
    }

    if !scratch.la_levels[cand_row].built1 {
        let (row_b1, row_b2, row_a2) = {
            let lvl = &scratch.la_levels[cand_row];
            (
                usize::from(lvl.row_b1),
                usize::from(lvl.row_b2),
                usize::from(lvl.row_a2),
            )
        };
        let tb = pt.table_for(
            row_b1,
            row_b2,
            &tables.rule_eval,
            &tables.row_order,
            &mut scratch.build_scratch,
            memusage,
        );
        let l12_pair = match pt.bucket_entries(tb, row_a2) {
            PairEntries::U8(s) => (s.as_ptr(), s.len()),
            PairEntries::U16(s) => (s.as_ptr().cast::<u8>(), s.len()),
        };
        let lvl = &mut scratch.la_levels[cand_row];
        lvl.list12_pair = l12_pair;
        lvl.tables22_pair.clear();
        lvl.tables22_pair.resize(l12_pair.1, ptr::null());
        lvl.built1 = true;
    }

    let lvl = &mut scratch.la_levels[cand_row];
    let build_scratch = &mut scratch.build_scratch;
    if scratch.la_lists22_pair.len() < scratch.decode_cap {
        scratch
            .la_lists22_pair
            .resize(scratch.decode_cap, (ptr::null(), 0));
    }
    let la_lists22_pair = scratch.la_lists22_pair.as_mut_slice();
    let row_b2 = usize::from(lvl.row_b2);
    let row_c2 = usize::from(lvl.row_c2);
    let (l12_ptr, l12_len) = lvl.list12_pair;
    let is_u8 = pt.is_u8();

    // Fetch `table23(row_c2, cand)` once per candidate when depth >= 2.
    let table23 = if lookahead_depth >= 2 {
        pt.table_for(
            row_c2,
            cand,
            &tables.rule_eval,
            &tables.row_order,
            build_scratch,
            memusage,
        )
    } else {
        ptr::null()
    };

    let mut work = 0i64;
    for (i12, table22_slot) in lvl.tables22_pair.iter_mut().enumerate().take(l12_len) {
        // SAFETY: `i12 < l12_len` and `l12_ptr` points into the immutable `PairTables` arena.
        let row12 = unsafe {
            if is_u8 {
                usize::from(*l12_ptr.add(i12))
            } else {
                usize::from(*l12_ptr.cast::<u16>().add(i12))
            }
        };
        let list23 = if lookahead_depth >= 2 {
            let l23 = pt.bucket_entries(table23, row12);
            if l23.is_empty() {
                continue;
            }
            l23
        } else {
            PairEntries::U8(&[])
        };

        let mut table22 = *table22_slot;
        if table22.is_null() {
            table22 = pt.table_for(
                row_b2,
                row12,
                &tables.rule_eval,
                &tables.row_order,
                build_scratch,
                memusage,
            );
            *table22_slot = table22;
        }

        let mut num_lists = 0usize;
        let mut used = 0i64;
        for i11 in 0..len11 {
            let r11 = match list11 {
                PairEntries::U8(s) => usize::from(s[i11]),
                PairEntries::U16(s) => usize::from(s[i11]),
            };
            let l22 = pt.bucket_entries(table22, r11);
            if !l22.is_empty() {
                let pair_ptr = match l22 {
                    PairEntries::U8(s) => (s.as_ptr(), s.len()),
                    PairEntries::U16(s) => (s.as_ptr().cast::<u8>(), s.len()),
                };
                debug_assert!(num_lists < la_lists22_pair.len());
                // SAFETY: `list11.len() <= decode_cap == la_lists22_pair.len()`.
                unsafe {
                    *la_lists22_pair.get_unchecked_mut(num_lists) = pair_ptr;
                }
                num_lists += 1;
                used += l22.len() as i64;
            }
        }
        work += len11 as i64;
        if num_lists == 0 {
            continue;
        }
        if lookahead_depth <= 2 {
            return 1;
        }

        let lists22 = &la_lists22_pair[..num_lists];
        for i23 in 0..list23.len() {
            let r23 = match list23 {
                PairEntries::U8(s) => usize::from(s[i23]),
                PairEntries::U16(s) => usize::from(s[i23]),
            };
            let table33 = pt.table_for(
                cand,
                r23,
                &tables.rule_eval,
                &tables.row_order,
                build_scratch,
                memusage,
            );
            for &(l22_ptr, l22_len) in lists22 {
                if is_u8 {
                    // SAFETY: `l22_ptr..l22_ptr + l22_len` points into the immutable arena.
                    let slice = unsafe { std::slice::from_raw_parts(l22_ptr, l22_len) };
                    for &r22 in slice {
                        if pt.has_row(table33, usize::from(r22)) {
                            return 1;
                        }
                    }
                } else {
                    // SAFETY: `l22_ptr..l22_ptr + l22_len` points into the immutable arena.
                    let slice =
                        unsafe { std::slice::from_raw_parts(l22_ptr.cast::<u16>(), l22_len) };
                    for &r22 in slice {
                        if pt.has_row(table33, usize::from(r22)) {
                            return 1;
                        }
                    }
                }
            }
            work += used;
            if budget >= 0 && work > budget {
                return -1;
            }
        }
    }
    0
}

/// Dedicated `triple_off == period` (`c/3`) factored-table lookahead fast path (O3).
#[allow(clippy::too_many_arguments)]
fn look_ahead_c3_factored(
    tables: &Tables,
    phases: &Phases,
    lookahead_depth: i32,
    budget: i64,
    scratch: &mut WorkerScratch,
    path_rows: &[Row],
    cand_row: usize,
    row_phase: usize,
) -> i32 {
    let fac: &FactoredTables = tables.factored.as_ref().expect("factored tables");
    scratch.ensure_la_level(cand_row);
    if !scratch.la_levels[cand_row].built0 {
        let p = phases.period;
        let f = phases.fwd_off[row_phase];
        let d = phases.double_off[row_phase];
        let t = phases.triple_off[row_phase];
        let row_a1 = usize::from(path_rows[cand_row - p - f]);
        let row_a2 = usize::from(path_rows[cand_row - f]);
        let row_b1 = usize::from(path_rows[cand_row - p - d]);
        let row_b2 = usize::from(path_rows[cand_row - d]);
        let row_c2 = usize::from(path_rows[cand_row - t]);
        let t11 = fac.table_ref(row_a1, row_a2);
        let lvl = &mut scratch.la_levels[cand_row];
        lvl.row13_known = true;
        lvl.row_a2 = row_a2 as u16;
        lvl.row_b1 = row_b1 as u16;
        lvl.row_b2 = row_b2 as u16;
        lvl.row_c2 = row_c2 as u16;
        lvl.table11_fac = t11;
        lvl.built0 = true;
    }

    let table11 = scratch.la_levels[cand_row].table11_fac;
    let cand = usize::from(path_rows[cand_row]);
    if !fac.has_row(table11, cand) {
        return 0;
    }
    let len11 = fac.rows(table11, cand, &mut scratch.la_decode11).len();

    if !scratch.la_levels[cand_row].built1 {
        let lvl = &mut scratch.la_levels[cand_row];
        let tb = fac.table_ref(usize::from(lvl.row_b1), usize::from(lvl.row_b2));
        let l12 = fac.rows(tb, usize::from(lvl.row_a2), &mut scratch.la_decode22);
        lvl.list12.clear();
        lvl.list12.extend_from_slice(l12);
        lvl.tables22_fac.clear();
        lvl.tables22_fac.resize(lvl.list12.len(), 0);
        lvl.built1 = true;
    }

    let lvl = &mut scratch.la_levels[cand_row];
    let list11 = &scratch.la_decode11[..len11];
    let row_b2 = usize::from(lvl.row_b2);
    let row_c2 = usize::from(lvl.row_c2);
    let table23 = fac.table_ref(row_c2, cand);

    if lookahead_depth == 3 && budget < 0 {
        let list12 = lvl.list12.as_slice();
        let tables22 = lvl.tables22_fac.as_mut_slice();
        debug_assert_eq!(list12.len(), tables22.len());
        for i12 in 0..list12.len() {
            // SAFETY: `i12 < list12.len() == tables22.len()`.
            let row12 = usize::from(unsafe { *list12.get_unchecked(i12) });
            let Some(desc23) = fac.prepare_inner_23(table23, row12, cand) else {
                continue;
            };
            // SAFETY: `i12 < tables22.len()`.
            let table22 = unsafe {
                let slot = tables22.get_unchecked_mut(i12);
                if *slot == 0 {
                    *slot = fac.table_ref(row_b2, row12);
                }
                *slot
            };
            for &r11 in list11 {
                if fac.factored_inner_with_23(table22, usize::from(r11), &desc23) {
                    return 1;
                }
            }
        }
        return 0;
    }

    let mut work = 0i64;
    for i12 in 0..lvl.list12.len() {
        let row12 = usize::from(lvl.list12[i12]);
        if lookahead_depth >= 2 && !fac.has_row(table23, row12) {
            continue;
        }
        let mut table22 = lvl.tables22_fac[i12];
        if table22 == 0 {
            table22 = fac.table_ref(row_b2, row12);
            lvl.tables22_fac[i12] = table22;
        }
        scratch.la_lists22_fac.clear();
        let mut used = 0usize;
        for &r11 in list11 {
            let n = fac
                .rows(table22, usize::from(r11), &mut scratch.la_decode22[used..])
                .len();
            if n != 0 {
                scratch.la_lists22_fac.push((used, n));
                used += n;
            }
        }
        work += len11 as i64;
        if scratch.la_lists22_fac.is_empty() {
            continue;
        }
        if lookahead_depth <= 2 {
            return 1;
        }
        let len23 = fac.rows(table23, row12, &mut scratch.la_decode23).len();
        for k in 0..len23 {
            let t33 = fac.table_ref(cand, usize::from(scratch.la_decode23[k]));
            for &(off, len) in &scratch.la_lists22_fac {
                for &r22 in &scratch.la_decode22[off..off + len] {
                    if fac.has_row(t33, usize::from(r22)) {
                        return 1;
                    }
                }
            }
            work += used as i64;
            if budget >= 0 && work > budget {
                return -1;
            }
        }
    }
    0
}

/// Return a zero-copy slice pointer into immutable `FactoredTables` half-row storage.
/// Guards on `mask != 0` before `u8` 256-wrap decode (B2).
#[inline(always)]
fn half_bucket_ptr(rows_base: &[u8], offs: &[u8], mask: u8, result: usize) -> (*const u8, usize) {
    if mask == 0 {
        return (ptr::null(), 0);
    }
    let s_u8 = offs[result << 2];
    let e_u8 = offs[(result << 2) + 4];
    let start = usize::from(s_u8);
    let len = fac_wrap_len(s_u8, e_u8);
    // SAFETY: `start + len <= rows_base.len()` guaranteed by `mask != 0`.
    (unsafe { rows_base.as_ptr().add(start) }, len)
}

fn split_build(
    fac: &FactoredTables,
    phases: &Phases,
    sl: &mut SplitLevel,
    path_rows: &[Row],
    cand_row: usize,
    row_phase: usize,
) {
    let p = phases.period;
    let f = phases.fwd_off[row_phase];
    let d = phases.double_off[row_phase];
    let t = phases.triple_off[row_phase];
    let known13 = t >= p;
    let a1 = usize::from(path_rows[cand_row - p - f]);
    let a2 = usize::from(path_rows[cand_row - f]);
    let b1 = usize::from(path_rows[cand_row - p - d]);
    let b2 = usize::from(path_rows[cand_row - d]);
    let c2 = usize::from(path_rows[cand_row - t]);
    let c1 = if known13 {
        usize::from(path_rows[cand_row + p - t])
    } else {
        usize::from(path_rows[cand_row - p - t])
    };

    let lb = fac.low_half_bits;
    let hb = fac.high_half_bits;
    let hs = fac.high_half_shift;
    let lr = fac.low_result_bits;
    let hr = fac.high_result_bits;
    let lm = (1usize << lb) - 1;
    let rm = (1usize << lr) - 1;

    sl.low_a = ((a1 & lm) << lb) | (a2 & lm);
    sl.high_a = ((a1 >> hs) << hb) | (a2 >> hs);
    sl.b2_l = b2 & lm;
    sl.c2_l = c2 & lm;
    sl.b2_h = b2 >> hs;
    sl.c2_h = c2 >> hs;
    sl.known13 = known13;

    let mut k = u64::from(known13);
    k = (k << lb) | ((b1 & lm) as u64);
    k = (k << lb) | ((b2 & lm) as u64);
    k = (k << lr) | ((a2 & rm) as u64);
    sl.ctx_l_prefix = k;
    k = (k << lb) | ((c1 & lm) as u64);
    k = (k << lb) | ((c2 & lm) as u64);
    sl.ctx_l = k;

    let mut k = u64::from(known13);
    k = (k << hb) | ((b1 >> hs) as u64);
    k = (k << hb) | ((b2 >> hs) as u64);
    k = (k << hr) | ((a2 >> lr) as u64);
    sl.ctx_h_prefix = k;
    k = (k << hb) | ((c1 >> hs) as u64);
    k = (k << hb) | ((c2 >> hs) as u64);
    sl.ctx_h = k;

    let pair_b_l = ((b1 & lm) << lb) | (b2 & lm);
    let pair_b_h = ((b1 >> hs) << hb) | (b2 >> hs);
    let a2_l = a2 & rm;
    let a2_h = a2 >> lr;
    sl.list12_l = half_bucket_ptr(
        &fac.low_half_rows[pair_b_l << lb..],
        &fac.low_half_offsets[pair_b_l * fac.low_offsets_per_pair..],
        fac.low_half_masks[(pair_b_l << lr) | a2_l],
        a2_l,
    );
    sl.list12_h = half_bucket_ptr(
        &fac.high_half_rows[pair_b_h << hb..],
        &fac.high_half_offsets[pair_b_h * fac.high_offsets_per_pair..],
        fac.high_half_masks[(pair_b_h << hr) | a2_h],
        a2_h,
    );

    if known13 {
        sl.single13_l = (c1 & lm) as u8;
        sl.single13_h = (c1 >> hs) as u8;
        sl.list13_l = (ptr::null(), 1);
        sl.list13_h = (ptr::null(), 1);
    } else {
        let pair_c_l = ((c1 & lm) << lb) | (c2 & lm);
        let pair_c_h = ((c1 >> hs) << hb) | (c2 >> hs);
        let b2_l_res = b2 & rm;
        let b2_h_res = b2 >> lr;
        sl.list13_l = half_bucket_ptr(
            &fac.low_half_rows[pair_c_l << lb..],
            &fac.low_half_offsets[pair_c_l * fac.low_offsets_per_pair..],
            fac.low_half_masks[(pair_c_l << lr) | b2_l_res],
            b2_l_res,
        );
        sl.list13_h = half_bucket_ptr(
            &fac.high_half_rows[pair_c_h << hb..],
            &fac.high_half_offsets[pair_c_h * fac.high_offsets_per_pair..],
            fac.high_half_masks[(pair_c_h << hr) | b2_h_res],
            b2_h_res,
        );
    }
    sl.empty = sl.list12_l.1 == 0 || sl.list12_h.1 == 0 || sl.list13_l.1 == 0 || sl.list13_h.1 == 0;
    sl.built = true;
}

#[inline(always)]
fn split_half_set<const HIGH: bool>(
    fac: &FactoredTables,
    sl: &SplitLevel,
    u11: usize,
    set: &mut [u64; OVSET_WORDS],
) {
    let hs = fac.high_half_shift;
    let bits = if HIGH {
        fac.high_half_bits
    } else {
        fac.low_half_bits
    };
    let rm = (1usize << fac.low_result_bits) - 1;
    let res_bits = if HIGH {
        fac.high_result_bits
    } else {
        fac.low_result_bits
    };
    let masks: &[u8] = if HIGH {
        &fac.high_half_masks
    } else {
        &fac.low_half_masks
    };
    let rows_all: &[u8] = if HIGH {
        &fac.high_half_rows
    } else {
        &fac.low_half_rows
    };
    let offs_all: &[u8] = if HIGH {
        &fac.high_half_offsets
    } else {
        &fac.low_half_offsets
    };
    let offs_per_pair = if HIGH {
        fac.high_offsets_per_pair
    } else {
        fac.low_offsets_per_pair
    };
    let list12 = sl.list12_slice::<HIGH>();
    let list13 = sl.list13_slice::<HIGH>();
    let b2 = if HIGH { sl.b2_h } else { sl.b2_l };
    let c2 = if HIGH { sl.c2_h } else { sl.c2_l };

    let ov = |x: usize| -> usize { if HIGH { x & 3 } else { x >> hs } };
    let res = |x: usize| -> usize { if HIGH { x >> 1 } else { x & rm } };

    let r11 = res(u11);
    let masks_ptr = masks.as_ptr();
    let rows_ptr = rows_all.as_ptr();
    let offs_ptr = offs_all.as_ptr();

    // SAFETY: Every `u8` offset wrap-decode is guarded by set bits of `m22`/`m23` (`!= 0`).
    unsafe {
        for &u12_u8 in list12 {
            let u12 = usize::from(u12_u8);
            let p22 = (b2 << bits) | u12;
            let m22 = *masks_ptr.add((p22 << res_bits) | r11);
            if m22 == 0 {
                continue;
            }
            let o22 = offs_ptr.add(p22 * offs_per_pair + (r11 << 2));
            let rows22_base = rows_ptr.add(p22 << bits);
            let r12 = res(u12);
            let ov12 = ov(u12);
            for &u13_u8 in list13 {
                let u13 = usize::from(u13_u8);
                let p23 = (c2 << bits) | u13;
                let mut m23 = *masks_ptr.add((p23 << res_bits) | r12);
                if m23 == 0 {
                    continue;
                }
                let o23 = offs_ptr.add(p23 * offs_per_pair + (r12 << 2));
                let rows23_base = rows_ptr.add(p23 << bits);
                let mut acc = 0u64;
                let mask_row_base = (u13 << bits) << res_bits;
                while m23 != 0 {
                    let ov23 = m23.trailing_zeros() as usize;
                    m23 &= m23 - 1;
                    let s23_u8 = *o23.add(ov23);
                    let e23_u8 = *o23.add(ov23 + 1);
                    let s23 = usize::from(s23_u8);
                    let len23 = fac_wrap_len(s23_u8, e23_u8);
                    let s23_shift = ov23 << 2;
                    for i23 in s23..(s23 + len23) {
                        let u23 = usize::from(*rows23_base.add(i23));
                        let mask33 = masks_ptr.add(mask_row_base + (u23 << res_bits));
                        let mut mv22 = m22;
                        while mv22 != 0 {
                            let ov22 = mv22.trailing_zeros() as usize;
                            mv22 &= mv22 - 1;
                            let s22_u8 = *o22.add(ov22);
                            let e22_u8 = *o22.add(ov22 + 1);
                            let s22 = usize::from(s22_u8);
                            let len22 = fac_wrap_len(s22_u8, e22_u8);
                            let mut nib = 0u8;
                            for i22 in s22..(s22 + len22) {
                                let r22 = res(usize::from(*rows22_base.add(i22)));
                                nib |= *mask33.add(r22);
                                if nib == 0x0F {
                                    break;
                                }
                            }
                            acc |= u64::from(nib) << ((ov22 << 4) | s23_shift);
                        }
                    }
                }
                *set.get_unchecked_mut((ov(u13) << 2) | ov12) |= acc;
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn look_ahead_split(
    tables: &Tables,
    phases: &Phases,
    split_cache: &SplitCache,
    scratch: &mut WorkerScratch,
    _memusage: &AtomicI64,
    path_rows: &[Row],
    cand_row: usize,
    row_phase: usize,
) -> bool {
    let fac = tables
        .factored
        .as_ref()
        .expect("factored half-tables for split lookahead");
    scratch.ensure_split_level(cand_row);
    if !scratch.split_levels[cand_row].built {
        split_build(
            fac,
            phases,
            &mut scratch.split_levels[cand_row],
            path_rows,
            cand_row,
            row_phase,
        );
    }
    let sl = &mut scratch.split_levels[cand_row];
    if sl.empty {
        return false;
    }
    let cand = usize::from(path_rows[cand_row]);
    let lr = fac.low_result_bits;
    let rm = (1usize << lr) - 1;
    let cand_low = cand & rm;
    let cand_high = cand >> lr;

    let common = fac.low_half_masks[(sl.low_a << lr) | cand_low]
        & fac.high_half_masks[(sl.high_a << fac.high_result_bits) | cand_high];
    if common == 0 {
        return false;
    }

    // When `triple_off == period` (`c/3`), `row13 = cand` varies per candidate; refresh the
    // singleton `list13` and `ctx_l`/`ctx_h` cache keys before touching `SplitCache`.
    if phases.triple_off[row_phase] == phases.period {
        let lb = fac.low_half_bits;
        let hb = fac.high_half_bits;
        let hs = fac.high_half_shift;
        let c1_l = cand & ((1usize << lb) - 1);
        let c1_h = cand >> hs;
        sl.single13_l = c1_l as u8;
        sl.single13_h = c1_h as u8;
        sl.ctx_l = (((sl.ctx_l_prefix << lb) | (c1_l as u64)) << lb) | (sl.c2_l as u64);
        sl.ctx_h = (((sl.ctx_h_prefix << hb) | (c1_h as u64)) << hb) | (sl.c2_h as u64);
    }
    let sl = &*sl;

    let off_l = &fac.low_half_offsets[sl.low_a * fac.low_offsets_per_pair + (cand_low << 2)..];
    let off_h = &fac.high_half_offsets[sl.high_a * fac.high_offsets_per_pair + (cand_high << 2)..];
    let rows_l = &fac.low_half_rows[sl.low_a << fac.low_half_bits..];
    let rows_h = &fac.high_half_rows[sl.high_a << fac.high_half_bits..];

    let tabs = split_cache.get_or_alloc();
    let mut cm = common;
    while cm != 0 {
        let v = cm.trailing_zeros() as usize;
        cm &= cm - 1;
        let ls = usize::from(off_l[v]);
        let l_len = fac_wrap_len(off_l[v], off_l[v + 1]);
        let hs_i = usize::from(off_h[v]);
        let h_len = fac_wrap_len(off_h[v], off_h[v + 1]);
        let slice_l = &rows_l[ls..ls + l_len];
        let slice_h = &rows_h[hs_i..hs_i + h_len];

        // Union the shorter side first; if empty, skip the longer side completely.
        // Otherwise stream the longer side and early-exit on the first non-zero intersection.
        let (short_high, short_slice, long_high, long_slice) = if slice_l.len() <= slice_h.len() {
            (0usize, slice_l, 1usize, slice_h)
        } else {
            (1usize, slice_h, 0usize, slice_l)
        };

        for &r in short_slice {
            split_cache.prefetch_both_with_tabs(tabs, sl, short_high, usize::from(r));
        }
        let mut union_short = LocalSet::ZERO;
        for &r in short_slice {
            split_cache.memo_or_with_tabs(
                tabs,
                fac,
                sl,
                short_high,
                usize::from(r),
                &mut union_short,
            );
        }
        if set_is_zero(&union_short) {
            continue;
        }

        // Sliding-window prefetch on the longer side so early exits avoid wasted prefetches.
        const PF_DIST: usize = 4;
        let pf_init = long_slice.len().min(PF_DIST);
        for &r in &long_slice[..pf_init] {
            split_cache.prefetch_meta_with_tabs(tabs, sl, long_high, usize::from(r));
        }
        for (i, &r) in long_slice.iter().enumerate() {
            if i + PF_DIST < long_slice.len() {
                split_cache.prefetch_meta_with_tabs(
                    tabs,
                    sl,
                    long_high,
                    usize::from(long_slice[i + PF_DIST]),
                );
            }
            let set = split_cache.lookup_with_tabs(tabs, fac, sl, long_high, usize::from(r));
            if set_intersects(&set, &union_short) {
                return true;
            }
        }
    }
    false
}

/// `const W`-specialized depth-3 unbudgeted pair-table lookahead entrypoint (O4).
#[inline(always)]
pub fn look_ahead_pair_w<const W: usize>(
    tables: &Tables,
    phases: &Phases,
    scratch: &mut WorkerScratch,
    memusage: &AtomicI64,
    path_rows: &[Row],
    cand_row: usize,
    row_phase: usize,
) -> bool {
    let res = if phases.triple_off[row_phase] == phases.period {
        look_ahead_c3_pair_w::<W>(
            tables, phases, scratch, memusage, path_rows, cand_row, row_phase,
        )
    } else {
        look_ahead_fast_pair_w::<W>(
            tables, phases, scratch, memusage, path_rows, cand_row, row_phase,
        )
    };
    #[cfg(feature = "la-verify")]
    {
        let expected = look_ahead_reference(
            tables, phases, scratch, memusage, path_rows, cand_row, row_phase,
        );
        assert_eq!(
            res, expected,
            "la-verify mismatch (pair W={W}): cand_row={cand_row} row_phase={row_phase} cand={} fast={res} ref={expected}",
            path_rows[cand_row],
        );
    }
    res
}

/// `const W`-specialized depth-3 unbudgeted factored-cone lookahead entrypoint (O4).
#[inline(always)]
pub fn look_ahead_factored_w<const W: usize>(
    tables: &Tables,
    phases: &Phases,
    scratch: &mut WorkerScratch,
    memusage: &AtomicI64,
    path_rows: &[Row],
    cand_row: usize,
    row_phase: usize,
) -> bool {
    let res = if phases.triple_off[row_phase] == phases.period {
        look_ahead_c3_factored_w::<W>(tables, phases, scratch, path_rows, cand_row, row_phase)
    } else {
        look_ahead_fast_factored_w::<W>(tables, phases, scratch, path_rows, cand_row, row_phase)
    };
    #[cfg(feature = "la-verify")]
    {
        let expected = look_ahead_reference(
            tables, phases, scratch, memusage, path_rows, cand_row, row_phase,
        );
        assert_eq!(
            res, expected,
            "la-verify mismatch (factored W={W}): cand_row={cand_row} row_phase={row_phase} cand={} fast={res} ref={expected}",
            path_rows[cand_row],
        );
    }
    #[cfg(not(feature = "la-verify"))]
    let _ = memusage;
    res
}

/// `const W`-specialized depth-3 split-cone lookahead entrypoint (O4).
#[inline(always)]
#[expect(
    clippy::too_many_arguments,
    reason = "matches look_ahead hot-path signature without extra indirection"
)]
pub fn look_ahead_split_w<const W: usize>(
    tables: &Tables,
    phases: &Phases,
    split_cache: &SplitCache,
    scratch: &mut WorkerScratch,
    memusage: &AtomicI64,
    path_rows: &[Row],
    cand_row: usize,
    row_phase: usize,
) -> bool {
    let res = look_ahead_split_inner_w::<W>(
        tables,
        phases,
        split_cache,
        scratch,
        path_rows,
        cand_row,
        row_phase,
    );
    #[cfg(feature = "la-verify")]
    {
        let expected = look_ahead_reference(
            tables, phases, scratch, memusage, path_rows, cand_row, row_phase,
        );
        assert_eq!(
            res, expected,
            "la-verify mismatch (split W={W}): cand_row={cand_row} row_phase={row_phase} cand={} fast={res} ref={expected}",
            path_rows[cand_row],
        );
    }
    #[cfg(not(feature = "la-verify"))]
    let _ = memusage;
    res
}

#[allow(clippy::too_many_arguments)]
fn look_ahead_fast_pair_w<const W: usize>(
    tables: &Tables,
    phases: &Phases,
    scratch: &mut WorkerScratch,
    memusage: &AtomicI64,
    path_rows: &[Row],
    cand_row: usize,
    row_phase: usize,
) -> bool {
    let pt: &PairTables = tables.pair.as_ref().expect("pair tables");
    scratch.ensure_la_level(cand_row);
    // SAFETY: `ensure_la_level(cand_row)` guarantees `cand_row < scratch.la_levels.len()`.
    let lvl_ptr = unsafe { scratch.la_levels.as_mut_ptr().add(cand_row) };
    // SAFETY: `lvl_ptr` is uniquely borrowed inside this function; `scratch.build_scratch` and
    // `scratch.la_lists22_pair` are disjoint fields of `WorkerScratch`.
    let lvl = unsafe { &mut *lvl_ptr };
    let build_scratch = &mut scratch.build_scratch;

    if !lvl.built0 {
        let p = phases.period;
        let f = phases.fwd_off[row_phase];
        let d = phases.double_off[row_phase];
        let t = phases.triple_off[row_phase];
        let row13_known = t >= p;
        let row_a1 = usize::from(path_rows[cand_row - p - f]);
        let row_a2 = usize::from(path_rows[cand_row - f]);
        let row_b1 = usize::from(path_rows[cand_row - p - d]);
        let row_b2 = usize::from(path_rows[cand_row - d]);
        let row_c2 = usize::from(path_rows[cand_row - t]);
        let row_c1 = if row13_known {
            usize::from(path_rows[cand_row + p - t])
        } else {
            usize::from(path_rows[cand_row - p - t])
        };
        let t11 = pt.table_for_w::<W>(
            row_a1,
            row_a2,
            &tables.rule_eval,
            &tables.row_order,
            build_scratch,
            memusage,
        );
        lvl.row13_known = row13_known;
        lvl.row_a2 = row_a2 as u16;
        lvl.row_b1 = row_b1 as u16;
        lvl.row_b2 = row_b2 as u16;
        lvl.row_c1 = row_c1 as u16;
        lvl.row_c2 = row_c2 as u16;
        lvl.table11_pair = t11;
        lvl.built0 = true;
    }

    let table11 = lvl.table11_pair;
    let cand = usize::from(path_rows[cand_row]);
    let mut mask11 = [0u64; 4];
    let (list11_ptr, len11) = if W <= 6 {
        let m0 = pt.bucket_mask_u64_w::<W>(table11, cand);
        if m0 == 0 {
            return false;
        }
        mask11[0] = m0;
        (ptr::null(), 1usize)
    } else if W <= U8_MAX_WIDTH {
        let s = pt.bucket_entries_u8_w::<W>(table11, cand);
        if s.is_empty() {
            return false;
        }
        (s.as_ptr(), s.len())
    } else {
        let s = pt.bucket_entries_u16_w::<W>(table11, cand);
        if s.is_empty() {
            return false;
        }
        (s.as_ptr().cast::<u8>(), s.len())
    };

    if !lvl.built1 {
        let row_b1 = usize::from(lvl.row_b1);
        let row_b2 = usize::from(lvl.row_b2);
        let row_a2 = usize::from(lvl.row_a2);
        let row_c1 = usize::from(lvl.row_c1);
        let row_c2 = usize::from(lvl.row_c2);
        let tb = pt.table_for_w::<W>(
            row_b1,
            row_b2,
            &tables.rule_eval,
            &tables.row_order,
            build_scratch,
            memusage,
        );
        let l12_pair = if W <= U8_MAX_WIDTH {
            let s = pt.bucket_entries_u8_w::<W>(tb, row_a2);
            (s.as_ptr(), s.len())
        } else {
            let s = pt.bucket_entries_u16_w::<W>(tb, row_a2);
            (s.as_ptr().cast::<u8>(), s.len())
        };
        let l13 = if l12_pair.1 == 0 {
            (ptr::null(), 0usize)
        } else if !lvl.row13_known {
            let tc = pt.table_for_w::<W>(
                row_c1,
                row_c2,
                &tables.rule_eval,
                &tables.row_order,
                build_scratch,
                memusage,
            );
            if W <= U8_MAX_WIDTH {
                let s = pt.bucket_entries_u8_w::<W>(tc, row_b2);
                (s.as_ptr(), s.len())
            } else {
                let s = pt.bucket_entries_u16_w::<W>(tc, row_b2);
                (s.as_ptr().cast::<u8>(), s.len())
            }
        } else {
            (ptr::null(), 1usize)
        };
        lvl.list12_pair = l12_pair;
        lvl.list13_pair = l13;
        lvl.tables22_pair.clear();
        lvl.tables22_pair.resize(l12_pair.1, ptr::null());
        lvl.tables23_pair.clear();
        lvl.tables23_pair.resize(l13.1, ptr::null());
        if W <= 9 {
            let mask_u64s = pair_mask_u64s(W);
            let need = l12_pair.1 * mask_u64s;
            if lvl.u33_bits.len() < need {
                lvl.u33_bits.resize(need, 0);
            }
            lvl.done_i13.clear();
            lvl.done_i13.resize(l12_pair.1, u16::MAX);
            lvl.last_hit_i12 = 0;
        }
        lvl.built1 = true;
    }

    let row_b2 = usize::from(lvl.row_b2);
    let row_c1 = usize::from(lvl.row_c1);
    let row_c2 = usize::from(lvl.row_c2);
    let row13_known = lvl.row13_known;
    let (l12_ptr, l12_len) = lvl.list12_pair;
    let (l13_ptr, l13_len) = lvl.list13_pair;
    if l12_len == 0 || l13_len == 0 {
        return false;
    }

    if W <= 9 {
        // Incremental `U33[i12]` bitset union + `mask11`/`mask22` bit-parallel filtering (O14, Wave 3).
        let mask_u64s = pair_mask_u64s(W);
        let u33_all = lvl.u33_bits.as_mut_slice();
        let done_all = lvl.done_i13.as_mut_slice();
        let tables23 = lvl.tables23_pair.as_mut_slice();
        let last_hit_slot = &mut lvl.last_hit_i12;

        if W == 7 || W == U8_MAX_WIDTH {
            // SAFETY: `list11_ptr..list11_ptr + len11` points into the immutable arena.
            let list11 = unsafe { std::slice::from_raw_parts(list11_ptr, len11) };
            for &r11 in list11 {
                if W == 7 {
                    let bit = 1u64 << (r11 & 63);
                    let hi = 0u64.wrapping_sub(u64::from(r11 >> 6));
                    mask11[0] |= bit & !hi;
                    mask11[1] |= bit & hi;
                } else {
                    let r = usize::from(r11);
                    mask11[(r >> 6) & (mask_u64s - 1)] |= 1u64 << (r & 63);
                }
            }
        }

        let start_hint = usize::from(*last_hit_slot).min(l12_len - 1);
        for step in 0..l12_len {
            let i12 = if step == 0 {
                start_hint
            } else if step <= start_hint {
                step - 1
            } else {
                step
            };
            // SAFETY: `i12 < l12_len == lvl.tables22_pair.len()`.
            let table22_slot = unsafe { lvl.tables22_pair.get_unchecked_mut(i12) };
            let mut table22 = *table22_slot;
            if table22 == DEAD_TABLE_PTR {
                continue;
            }
            // SAFETY: `i12 < l12_len` and `l12_ptr` points into the immutable `PairTables` arena.
            let row12 = unsafe {
                if W <= U8_MAX_WIDTH {
                    usize::from(*l12_ptr.add(i12))
                } else {
                    usize::from(*l12_ptr.cast::<u16>().add(i12))
                }
            };
            let mut t22_mask = [0u64; 4];
            let mut hit11 = [0u64; 4];
            if W <= U8_MAX_WIDTH {
                t22_mask = if table22.is_null() {
                    pt.table_mask_for_w::<W>(
                        row_b2,
                        row12,
                        &tables.rule_eval,
                        &tables.row_order,
                        build_scratch,
                        memusage,
                    )
                } else {
                    pt.table_mask_built_w::<W>(row_b2, row12)
                };
                let mut any11 = 0u64;
                for k in 0..mask_u64s {
                    let h = mask11[k] & t22_mask[k];
                    hit11[k] = h;
                    any11 |= h;
                }
                if any11 == 0 {
                    continue;
                }
                if table22.is_null() {
                    table22 = pt.table_ptr_built_w::<W>(row_b2, row12);
                    *table22_slot = table22;
                }
            } else if table22.is_null() {
                table22 = pt.table_for_w::<W>(
                    row_b2,
                    row12,
                    &tables.rule_eval,
                    &tables.row_order,
                    build_scratch,
                    memusage,
                );
                *table22_slot = table22;
            }

            let u33_off = i12 * mask_u64s;
            let u33 = &mut u33_all[u33_off..u33_off + mask_u64s];
            let mut done = usize::from(done_all[i12]);

            // Fast path when `U33[i12]` is already complete: 1-load `bucket_mask` + register `u33`
            // (O27), zero `off[]` loads and zero inner `r22` loops for `W <= 7`.
            if done == l13_len {
                if W <= 6 {
                    let u0 = u33[0];
                    let mut h = hit11[0];
                    while h != 0 {
                        let r11 = h.trailing_zeros() as usize;
                        h &= h - 1;
                        if (pt.bucket_mask_u64_w::<W>(table22, r11) & u0) != 0 {
                            *last_hit_slot = i12 as u16;
                            return true;
                        }
                    }
                } else if W == 7 {
                    let u0 = u33[0];
                    let u1 = u33[1];
                    for (k, &h_init) in hit11.iter().enumerate().take(2) {
                        let mut h = h_init;
                        while h != 0 {
                            let r11 = (k << 6) | (h.trailing_zeros() as usize);
                            h &= h - 1;
                            let l22 = pt.bucket_entries_u8_w::<7>(table22, r11);
                            for &r22 in l22 {
                                let w = if (r22 & 64) == 0 { u0 } else { u1 };
                                if ((w >> (r22 & 63)) & 1) != 0 {
                                    *last_hit_slot = i12 as u16;
                                    return true;
                                }
                            }
                        }
                    }
                } else if W == 8 {
                    let u = [u33[0], u33[1], u33[2], u33[3]];
                    for k in 0..4 {
                        let mut h = hit11[k];
                        let tm = t22_mask[k];
                        while h != 0 {
                            let r11 = (k << 6) | (h.trailing_zeros() as usize);
                            h &= h - 1;
                            let l22 = pt.bucket_entries_u8_nonempty_w8(table22, r11, k, tm);
                            for &r22 in l22 {
                                let r = usize::from(r22);
                                if ((u[r >> 6] >> (r & 63)) & 1) != 0 {
                                    *last_hit_slot = i12 as u16;
                                    return true;
                                }
                            }
                        }
                    }
                } else {
                    // SAFETY: `list11_ptr..list11_ptr + len11` points into the immutable arena.
                    let list11 =
                        unsafe { std::slice::from_raw_parts(list11_ptr.cast::<u16>(), len11) };
                    for &r11 in list11 {
                        let l22 = pt.bucket_entries_u16_w::<W>(table22, usize::from(r11));
                        for &r22 in l22 {
                            let r = usize::from(r22);
                            if ((u33[(r >> 6) & (mask_u64s - 1)] >> (r & 63)) & 1) != 0 {
                                *last_hit_slot = i12 as u16;
                                return true;
                            }
                        }
                    }
                }
                continue;
            }

            let mut mask22 = [0u64; 8];
            if W <= 6 {
                let mut m0 = 0u64;
                let mut h = hit11[0];
                while h != 0 {
                    let r11 = h.trailing_zeros() as usize;
                    h &= h - 1;
                    m0 |= pt.bucket_mask_u64_w::<W>(table22, r11);
                }
                mask22[0] = m0;
            } else if W == 7 {
                let mut m0 = 0u64;
                let mut m1 = 0u64;
                for (k, &h_init) in hit11.iter().enumerate().take(2) {
                    let mut h = h_init;
                    while h != 0 {
                        let r11 = (k << 6) | (h.trailing_zeros() as usize);
                        h &= h - 1;
                        let l22 = pt.bucket_entries_u8_w::<7>(table22, r11);
                        for &r22 in l22 {
                            let bit = 1u64 << (r22 & 63);
                            let hi = 0u64.wrapping_sub(u64::from(r22 >> 6));
                            m0 |= bit & !hi;
                            m1 |= bit & hi;
                        }
                    }
                }
                mask22[0] = m0;
                mask22[1] = m1;
            } else if W == U8_MAX_WIDTH {
                for k in 0..mask_u64s {
                    let mut h = hit11[k];
                    let tm = t22_mask[k];
                    while h != 0 {
                        let r11 = (k << 6) | (h.trailing_zeros() as usize);
                        h &= h - 1;
                        let l22 = pt.bucket_entries_u8_nonempty_w8(table22, r11, k, tm);
                        for &r22 in l22 {
                            let r = usize::from(r22);
                            mask22[(r >> 6) & (mask_u64s - 1)] |= 1u64 << (r & 63);
                        }
                    }
                }
            } else {
                let mut any_r22 = false;
                // SAFETY: `list11_ptr..list11_ptr + len11` points into the immutable arena.
                let list11 = unsafe { std::slice::from_raw_parts(list11_ptr.cast::<u16>(), len11) };
                for &r11 in list11 {
                    let l22 = pt.bucket_entries_u16_w::<W>(table22, usize::from(r11));
                    if !l22.is_empty() {
                        any_r22 = true;
                        for &r22 in l22 {
                            if W <= 6 {
                                mask22[0] |= 1u64 << (r22 & 63);
                            } else if W == 7 {
                                let bit = 1u64 << (r22 & 63);
                                let hi = 0u64.wrapping_sub(u64::from(r22 >> 6));
                                mask22[0] |= bit & !hi;
                                mask22[1] |= bit & hi;
                            } else {
                                let r = usize::from(r22);
                                mask22[(r >> 6) & (mask_u64s - 1)] |= 1u64 << (r & 63);
                            }
                        }
                    }
                }
                if !any_r22 {
                    continue;
                }
            }

            if done == usize::from(u16::MAX) {
                for w in u33.iter_mut().take(mask_u64s) {
                    *w = 0;
                }
                done = 0;
            } else {
                let mut hit = 0u64;
                for k in 0..mask_u64s {
                    hit |= mask22[k] & u33[k];
                }
                if hit != 0 {
                    *last_hit_slot = i12 as u16;
                    return true;
                }
            }

            while done < l13_len {
                let i13 = done;
                done += 1;
                let row13 = if row13_known {
                    row_c1
                } else {
                    // SAFETY: `i13 < l13_len` and `l13_ptr` points into the immutable arena.
                    unsafe {
                        if W <= U8_MAX_WIDTH {
                            usize::from(*l13_ptr.add(i13))
                        } else {
                            usize::from(*l13_ptr.cast::<u16>().add(i13))
                        }
                    }
                };
                let mut table23 = tables23[i13];
                if table23.is_null() {
                    table23 = pt.table_for_w::<W>(
                        row_c2,
                        row13,
                        &tables.rule_eval,
                        &tables.row_order,
                        build_scratch,
                        memusage,
                    );
                    tables23[i13] = table23;
                }
                if W <= U8_MAX_WIDTH {
                    let list23 = pt.bucket_entries_u8_w::<W>(table23, row12);
                    let last23 = list23.len().wrapping_sub(1);
                    for (i23, &r23) in list23.iter().enumerate() {
                        let w33 = pt.table_mask_for_w::<W>(
                            row13,
                            usize::from(r23),
                            &tables.rule_eval,
                            &tables.row_order,
                            build_scratch,
                            memusage,
                        );
                        let mut new_hit = 0u64;
                        for k in 0..mask_u64s {
                            u33[k] |= w33[k];
                            new_hit |= mask22[k] & w33[k];
                        }
                        if new_hit != 0 {
                            done_all[i12] = if i23 == last23 {
                                (i13 + 1) as u16
                            } else {
                                i13 as u16
                            };
                            *last_hit_slot = i12 as u16;
                            return true;
                        }
                    }
                } else {
                    let list23 = pt.bucket_entries_u16_w::<W>(table23, row12);
                    for &r23 in list23 {
                        let table33 = pt.table_for_w::<W>(
                            row13,
                            usize::from(r23),
                            &tables.rule_eval,
                            &tables.row_order,
                            build_scratch,
                            memusage,
                        );
                        let mut new_hit = 0u64;
                        for k in 0..mask_u64s {
                            let w33 = pt.table_mask_u64(table33, k);
                            u33[k] |= w33;
                            new_hit |= mask22[k] & w33;
                        }
                        if new_hit != 0 {
                            done_all[i12] = i13 as u16;
                            *last_hit_slot = i12 as u16;
                            return true;
                        }
                    }
                }
            }
            done_all[i12] = done as u16;
            let mut any_u33 = 0u64;
            for &w in u33.iter().take(mask_u64s) {
                any_u33 |= w;
            }
            if any_u33 == 0 {
                *table22_slot = DEAD_TABLE_PTR;
            }
        }
        return false;
    }

    // `W >= 10` pair mode fallback (uses `u16` arena entries).
    if scratch.la_lists22_pair.len() < scratch.decode_cap {
        scratch
            .la_lists22_pair
            .resize(scratch.decode_cap, (ptr::null(), 0));
    }
    let la_lists22_pair = scratch.la_lists22_pair.as_mut_slice();
    // SAFETY: `list11_ptr..list11_ptr + len11` points into the immutable `PairTables` arena.
    let list11 = unsafe { std::slice::from_raw_parts(list11_ptr.cast::<u16>(), len11) };
    // SAFETY: `l12_ptr..l12_ptr + l12_len` points into the immutable `PairTables` arena.
    let list12 = unsafe { std::slice::from_raw_parts(l12_ptr.cast::<u16>(), l12_len) };

    for (&r12_u16, table22_slot) in list12.iter().zip(lvl.tables22_pair.iter_mut()) {
        let mut table22 = *table22_slot;
        if table22 == DEAD_TABLE_PTR {
            continue;
        }
        let row12 = usize::from(r12_u16);
        if table22.is_null() {
            table22 = pt.table_for_w::<W>(
                row_b2,
                row12,
                &tables.rule_eval,
                &tables.row_order,
                build_scratch,
                memusage,
            );
            *table22_slot = table22;
        }

        let mut num_lists = 0usize;
        for &r11 in list11 {
            let l22 = pt.bucket_entries_u16_w::<W>(table22, usize::from(r11));
            if !l22.is_empty() {
                debug_assert!(num_lists < la_lists22_pair.len());
                // SAFETY: `list11.len() <= decode_cap == la_lists22_pair.len()`.
                unsafe {
                    *la_lists22_pair.get_unchecked_mut(num_lists) =
                        (l22.as_ptr().cast::<u8>(), l22.len());
                }
                num_lists += 1;
            }
        }
        if num_lists == 0 {
            continue;
        }

        let lists22 = &la_lists22_pair[..num_lists];
        let mut any_list23 = false;
        for (i13, table23_slot) in lvl.tables23_pair.iter_mut().enumerate().take(l13_len) {
            let row13 = if row13_known {
                row_c1
            } else {
                // SAFETY: `i13 < l13_len` and `l13_ptr` points into the immutable arena.
                usize::from(unsafe { *l13_ptr.cast::<u16>().add(i13) })
            };
            let mut table23 = *table23_slot;
            if table23.is_null() {
                table23 = pt.table_for_w::<W>(
                    row_c2,
                    row13,
                    &tables.rule_eval,
                    &tables.row_order,
                    build_scratch,
                    memusage,
                );
                *table23_slot = table23;
            }
            let list23 = pt.bucket_entries_u16_w::<W>(table23, row12);
            if list23.is_empty() {
                continue;
            }
            any_list23 = true;
            for &r23 in list23 {
                let table33 = pt.table_for_w::<W>(
                    row13,
                    usize::from(r23),
                    &tables.rule_eval,
                    &tables.row_order,
                    build_scratch,
                    memusage,
                );
                for &(l22_ptr, l22_len) in lists22 {
                    // SAFETY: `l22_ptr..l22_ptr + l22_len` points into the immutable arena.
                    let slice =
                        unsafe { std::slice::from_raw_parts(l22_ptr.cast::<u16>(), l22_len) };
                    for &r22 in slice {
                        if pt.has_row_w::<W>(table33, usize::from(r22)) {
                            return true;
                        }
                    }
                }
            }
        }
        if !any_list23 {
            *table22_slot = DEAD_TABLE_PTR;
        }
    }
    false
}

#[allow(clippy::too_many_arguments)]
fn look_ahead_c3_pair_w<const W: usize>(
    tables: &Tables,
    phases: &Phases,
    scratch: &mut WorkerScratch,
    memusage: &AtomicI64,
    path_rows: &[Row],
    cand_row: usize,
    row_phase: usize,
) -> bool {
    let pt: &PairTables = tables.pair.as_ref().expect("pair tables");
    scratch.ensure_la_level(cand_row);
    // SAFETY: `ensure_la_level(cand_row)` guarantees `cand_row < scratch.la_levels.len()`.
    let lvl_ptr = unsafe { scratch.la_levels.as_mut_ptr().add(cand_row) };
    // SAFETY: `lvl_ptr` is uniquely borrowed inside this function.
    let lvl = unsafe { &mut *lvl_ptr };
    let build_scratch = &mut scratch.build_scratch;

    if !lvl.built0 {
        let p = phases.period;
        let f = phases.fwd_off[row_phase];
        let d = phases.double_off[row_phase];
        let t = phases.triple_off[row_phase];
        let row_a1 = usize::from(path_rows[cand_row - p - f]);
        let row_a2 = usize::from(path_rows[cand_row - f]);
        let row_b1 = usize::from(path_rows[cand_row - p - d]);
        let row_b2 = usize::from(path_rows[cand_row - d]);
        let row_c2 = usize::from(path_rows[cand_row - t]);
        let t11 = pt.table_for_w::<W>(
            row_a1,
            row_a2,
            &tables.rule_eval,
            &tables.row_order,
            build_scratch,
            memusage,
        );
        lvl.row13_known = true;
        lvl.row_a2 = row_a2 as u16;
        lvl.row_b1 = row_b1 as u16;
        lvl.row_b2 = row_b2 as u16;
        lvl.row_c2 = row_c2 as u16;
        lvl.table11_pair = t11;
        lvl.built0 = true;
    }

    let table11 = lvl.table11_pair;
    let cand = usize::from(path_rows[cand_row]);
    let mut mask11 = [0u64; 4];
    let (list11_ptr, len11) = if W <= 6 {
        let m0 = pt.bucket_mask_u64_w::<W>(table11, cand);
        if m0 == 0 {
            return false;
        }
        mask11[0] = m0;
        (ptr::null(), 1usize)
    } else if W <= U8_MAX_WIDTH {
        let s = pt.bucket_entries_u8_w::<W>(table11, cand);
        if s.is_empty() {
            return false;
        }
        (s.as_ptr(), s.len())
    } else {
        let s = pt.bucket_entries_u16_w::<W>(table11, cand);
        if s.is_empty() {
            return false;
        }
        (s.as_ptr().cast::<u8>(), s.len())
    };

    if !lvl.built1 {
        let row_b1 = usize::from(lvl.row_b1);
        let row_b2 = usize::from(lvl.row_b2);
        let row_a2 = usize::from(lvl.row_a2);
        let tb = pt.table_for_w::<W>(
            row_b1,
            row_b2,
            &tables.rule_eval,
            &tables.row_order,
            build_scratch,
            memusage,
        );
        let l12_pair = if W <= U8_MAX_WIDTH {
            let s = pt.bucket_entries_u8_w::<W>(tb, row_a2);
            (s.as_ptr(), s.len())
        } else {
            let s = pt.bucket_entries_u16_w::<W>(tb, row_a2);
            (s.as_ptr().cast::<u8>(), s.len())
        };
        lvl.list12_pair = l12_pair;
        lvl.tables22_pair.clear();
        lvl.tables22_pair.resize(l12_pair.1, ptr::null());
        lvl.last_hit_i12 = 0;
        if W <= 6 {
            lvl.mask12_bits = [pt.bucket_mask_u64_w::<W>(tb, row_a2), 0, 0, 0];
        } else if W <= U8_MAX_WIDTH {
            let mask_u64s = pair_mask_u64s(W);
            let mut m12 = [0u64; 4];
            // SAFETY: `l12_pair` points into the immutable `PairTables` arena.
            let s12 = unsafe { std::slice::from_raw_parts(l12_pair.0, l12_pair.1) };
            for &r12 in s12 {
                let r = usize::from(r12);
                m12[(r >> 6) & (mask_u64s - 1)] |= 1u64 << (r & 63);
            }
            lvl.mask12_bits = m12;
        }
        lvl.built1 = true;
    }

    let row_b2 = usize::from(lvl.row_b2);
    let row_c2 = usize::from(lvl.row_c2);
    let (l12_ptr, l12_len) = lvl.list12_pair;
    if l12_len == 0 {
        return false;
    }

    let table23 = if W <= U8_MAX_WIDTH {
        let mask_u64s = pair_mask_u64s(W);
        let t23_mask = pt.table_mask_for_w::<W>(
            row_c2,
            cand,
            &tables.rule_eval,
            &tables.row_order,
            build_scratch,
            memusage,
        );
        let mut any12 = 0u64;
        for k in 0..mask_u64s {
            any12 |= lvl.mask12_bits[k] & t23_mask[k];
        }
        if any12 == 0 {
            return false;
        }
        pt.table_ptr_built_w::<W>(row_c2, cand)
    } else {
        pt.table_for_w::<W>(
            row_c2,
            cand,
            &tables.rule_eval,
            &tables.row_order,
            build_scratch,
            memusage,
        )
    };

    if W <= 9 {
        let mask_u64s = pair_mask_u64s(W);
        let last_hit_slot = &mut lvl.last_hit_i12;
        if W == 7 || W == U8_MAX_WIDTH {
            // SAFETY: `list11_ptr..list11_ptr + len11` points into the immutable arena.
            let list11 = unsafe { std::slice::from_raw_parts(list11_ptr, len11) };
            for &r11 in list11 {
                if W == 7 {
                    let bit = 1u64 << (r11 & 63);
                    let hi = 0u64.wrapping_sub(u64::from(r11 >> 6));
                    mask11[0] |= bit & !hi;
                    mask11[1] |= bit & hi;
                } else {
                    let r = usize::from(r11);
                    mask11[(r >> 6) & (mask_u64s - 1)] |= 1u64 << (r & 63);
                }
            }
        }
        let start_hint = usize::from(*last_hit_slot).min(l12_len - 1);
        for step in 0..l12_len {
            let i12 = if step == 0 {
                start_hint
            } else if step <= start_hint {
                step - 1
            } else {
                step
            };
            // SAFETY: `i12 < l12_len == lvl.tables22_pair.len()`.
            let table22_slot = unsafe { lvl.tables22_pair.get_unchecked_mut(i12) };
            // SAFETY: `i12 < l12_len` and `l12_ptr` points into the immutable arena.
            let row12 = unsafe {
                if W <= U8_MAX_WIDTH {
                    usize::from(*l12_ptr.add(i12))
                } else {
                    usize::from(*l12_ptr.cast::<u16>().add(i12))
                }
            };
            let (list23_ptr, len23) = if W <= U8_MAX_WIDTH {
                let s = pt.bucket_entries_u8_w::<W>(table23, row12);
                (s.as_ptr(), s.len())
            } else {
                let s = pt.bucket_entries_u16_w::<W>(table23, row12);
                (s.as_ptr().cast::<u8>(), s.len())
            };
            if len23 == 0 {
                continue;
            }
            let mut table22 = *table22_slot;
            let mut mask22 = [0u64; 8];
            if W <= U8_MAX_WIDTH {
                let t22_mask = if table22.is_null() {
                    pt.table_mask_for_w::<W>(
                        row_b2,
                        row12,
                        &tables.rule_eval,
                        &tables.row_order,
                        build_scratch,
                        memusage,
                    )
                } else {
                    pt.table_mask_built_w::<W>(row_b2, row12)
                };
                let mut any11 = 0u64;
                let mut hit11 = [0u64; 4];
                for k in 0..mask_u64s {
                    let h = mask11[k] & t22_mask[k];
                    hit11[k] = h;
                    any11 |= h;
                }
                if any11 == 0 {
                    continue;
                }
                if table22.is_null() {
                    table22 = pt.table_ptr_built_w::<W>(row_b2, row12);
                    *table22_slot = table22;
                }
                if W <= 6 {
                    let mut m0 = 0u64;
                    let mut h = hit11[0];
                    while h != 0 {
                        let r11 = h.trailing_zeros() as usize;
                        h &= h - 1;
                        m0 |= pt.bucket_mask_u64_w::<W>(table22, r11);
                    }
                    mask22[0] = m0;
                } else if W == 7 {
                    let mut m0 = 0u64;
                    let mut m1 = 0u64;
                    for (k, &h_init) in hit11.iter().enumerate().take(2) {
                        let mut h = h_init;
                        while h != 0 {
                            let r11 = (k << 6) | (h.trailing_zeros() as usize);
                            h &= h - 1;
                            let l22 = pt.bucket_entries_u8_w::<7>(table22, r11);
                            for &r22 in l22 {
                                let bit = 1u64 << (r22 & 63);
                                let hi = 0u64.wrapping_sub(u64::from(r22 >> 6));
                                m0 |= bit & !hi;
                                m1 |= bit & hi;
                            }
                        }
                    }
                    mask22[0] = m0;
                    mask22[1] = m1;
                } else {
                    for k in 0..mask_u64s {
                        let mut h = hit11[k];
                        let tm = t22_mask[k];
                        while h != 0 {
                            let r11 = (k << 6) | (h.trailing_zeros() as usize);
                            h &= h - 1;
                            let l22 = pt.bucket_entries_u8_nonempty_w8(table22, r11, k, tm);
                            for &r22 in l22 {
                                let r = usize::from(r22);
                                mask22[(r >> 6) & (mask_u64s - 1)] |= 1u64 << (r & 63);
                            }
                        }
                    }
                }
            } else {
                if table22.is_null() {
                    table22 = pt.table_for_w::<W>(
                        row_b2,
                        row12,
                        &tables.rule_eval,
                        &tables.row_order,
                        build_scratch,
                        memusage,
                    );
                    *table22_slot = table22;
                }
                let mut any_r22 = false;
                // SAFETY: `list11_ptr..list11_ptr + len11` points into the immutable arena.
                let list11 = unsafe { std::slice::from_raw_parts(list11_ptr.cast::<u16>(), len11) };
                for &r11 in list11 {
                    let l22 = pt.bucket_entries_u16_w::<W>(table22, usize::from(r11));
                    if !l22.is_empty() {
                        any_r22 = true;
                        for &r22 in l22 {
                            if W <= 6 {
                                mask22[0] |= 1u64 << (r22 & 63);
                            } else if W == 7 {
                                let bit = 1u64 << (r22 & 63);
                                let hi = 0u64.wrapping_sub(u64::from(r22 >> 6));
                                mask22[0] |= bit & !hi;
                                mask22[1] |= bit & hi;
                            } else {
                                let r = usize::from(r22);
                                mask22[(r >> 6) & (mask_u64s - 1)] |= 1u64 << (r & 63);
                            }
                        }
                    }
                }
                if !any_r22 {
                    continue;
                }
            }

            for i23 in 0..len23 {
                // SAFETY: `i23 < len23` and `list23_ptr` points into the immutable arena.
                let r23 = unsafe {
                    if W <= U8_MAX_WIDTH {
                        usize::from(*list23_ptr.add(i23))
                    } else {
                        usize::from(*list23_ptr.cast::<u16>().add(i23))
                    }
                };
                let mut hit = 0u64;
                if W <= U8_MAX_WIDTH {
                    let w33 = pt.table_mask_for_w::<W>(
                        cand,
                        r23,
                        &tables.rule_eval,
                        &tables.row_order,
                        build_scratch,
                        memusage,
                    );
                    for k in 0..mask_u64s {
                        hit |= mask22[k] & w33[k];
                    }
                } else {
                    let table33 = pt.table_for_w::<W>(
                        cand,
                        r23,
                        &tables.rule_eval,
                        &tables.row_order,
                        build_scratch,
                        memusage,
                    );
                    for (k, &m) in mask22.iter().enumerate().take(mask_u64s) {
                        hit |= m & pt.table_mask_u64(table33, k);
                    }
                }
                if hit != 0 {
                    *last_hit_slot = i12 as u16;
                    return true;
                }
            }
        }
        return false;
    }

    // `W >= 10` c/3 pair fallback.
    if scratch.la_lists22_pair.len() < scratch.decode_cap {
        scratch
            .la_lists22_pair
            .resize(scratch.decode_cap, (ptr::null(), 0));
    }
    let la_lists22_pair = scratch.la_lists22_pair.as_mut_slice();
    // SAFETY: `list11_ptr..list11_ptr + len11` points into the immutable arena.
    let list11 = unsafe { std::slice::from_raw_parts(list11_ptr.cast::<u16>(), len11) };
    // SAFETY: `l12_ptr..l12_ptr + l12_len` points into the immutable arena.
    let list12 = unsafe { std::slice::from_raw_parts(l12_ptr.cast::<u16>(), l12_len) };

    for (&r12_u16, table22_slot) in list12.iter().zip(lvl.tables22_pair.iter_mut()) {
        let row12 = usize::from(r12_u16);
        let list23 = pt.bucket_entries_u16_w::<W>(table23, row12);
        if list23.is_empty() {
            continue;
        }
        let mut table22 = *table22_slot;
        if table22.is_null() {
            table22 = pt.table_for_w::<W>(
                row_b2,
                row12,
                &tables.rule_eval,
                &tables.row_order,
                build_scratch,
                memusage,
            );
            *table22_slot = table22;
        }

        let mut num_lists = 0usize;
        for &r11 in list11 {
            let l22 = pt.bucket_entries_u16_w::<W>(table22, usize::from(r11));
            if !l22.is_empty() {
                debug_assert!(num_lists < la_lists22_pair.len());
                // SAFETY: `list11.len() <= decode_cap == la_lists22_pair.len()`.
                unsafe {
                    *la_lists22_pair.get_unchecked_mut(num_lists) =
                        (l22.as_ptr().cast::<u8>(), l22.len());
                }
                num_lists += 1;
            }
        }
        if num_lists == 0 {
            continue;
        }

        let lists22 = &la_lists22_pair[..num_lists];
        for &r23 in list23 {
            let table33 = pt.table_for_w::<W>(
                cand,
                usize::from(r23),
                &tables.rule_eval,
                &tables.row_order,
                build_scratch,
                memusage,
            );
            for &(l22_ptr, l22_len) in lists22 {
                // SAFETY: `l22_ptr..l22_ptr + l22_len` points into the immutable arena.
                let slice = unsafe { std::slice::from_raw_parts(l22_ptr.cast::<u16>(), l22_len) };
                for &r22 in slice {
                    if pt.has_row_w::<W>(table33, usize::from(r22)) {
                        return true;
                    }
                }
            }
        }
    }
    false
}

#[allow(clippy::too_many_arguments)]
fn look_ahead_fast_factored_w<const W: usize>(
    tables: &Tables,
    phases: &Phases,
    scratch: &mut WorkerScratch,
    path_rows: &[Row],
    cand_row: usize,
    row_phase: usize,
) -> bool {
    let fac: &FactoredTables = tables.factored.as_ref().expect("factored tables");
    scratch.ensure_la_level(cand_row);
    if !scratch.la_levels[cand_row].built0 {
        let p = phases.period;
        let f = phases.fwd_off[row_phase];
        let d = phases.double_off[row_phase];
        let t = phases.triple_off[row_phase];
        let row13_known = t >= p;
        let row_a1 = usize::from(path_rows[cand_row - p - f]);
        let row_a2 = usize::from(path_rows[cand_row - f]);
        let row_b1 = usize::from(path_rows[cand_row - p - d]);
        let row_b2 = usize::from(path_rows[cand_row - d]);
        let row_c2 = usize::from(path_rows[cand_row - t]);
        let row_c1 = if row13_known {
            usize::from(path_rows[cand_row + p - t])
        } else {
            usize::from(path_rows[cand_row - p - t])
        };
        let t11 = fac.table_ref_w::<W>(row_a1, row_a2);
        let lvl = &mut scratch.la_levels[cand_row];
        lvl.row13_known = row13_known;
        lvl.row_a2 = row_a2 as u16;
        lvl.row_b1 = row_b1 as u16;
        lvl.row_b2 = row_b2 as u16;
        lvl.row_c1 = row_c1 as u16;
        lvl.row_c2 = row_c2 as u16;
        lvl.table11_fac = t11;
        lvl.built0 = true;
    }

    let table11 = scratch.la_levels[cand_row].table11_fac;
    let cand = usize::from(path_rows[cand_row]);

    // O25: For `6 <= W <= 11`, keep `list11` in factored bitmask form (`r11_l_bits[ov11]`,
    // `r11_h_bits[ov11]`) instead of expanding the Cartesian product into `la_decode11`.
    let mut ov11_mask = 0u8;
    let mut r11_l_bits = [0u32; 4];
    let mut r11_h_bits = [0u64; 4];
    let len11 = if (6..=11).contains(&W) {
        let lr = fac_low_result_bits(W);
        let hr = fac_high_result_bits(W);
        let rm = (1usize << lr) - 1;
        let p11l = (table11 & 0xFFFF) as usize;
        let p11h = (table11 >> 16) as usize;
        let cand_l = cand & rm;
        let cand_h = cand >> lr;
        // SAFETY: `p11l`, `p11h`, `cand_l`, `cand_h` are bounded by the half-table sizes for `W`.
        unsafe {
            ov11_mask = *fac.low_half_masks.as_ptr().add((p11l << lr) | cand_l)
                & *fac.high_half_masks.as_ptr().add((p11h << hr) | cand_h);
            if ov11_mask == 0 {
                return false;
            }
            let mut m = ov11_mask;
            while m != 0 {
                let ov11 = m.trailing_zeros() as usize;
                m &= m - 1;
                *r11_l_bits.get_unchecked_mut(ov11) =
                    fac.low_r22_bits_w::<W>(p11l, cand_l, ov11) as u32;
                *r11_h_bits.get_unchecked_mut(ov11) = fac.high_r22_bits_w::<W>(p11h, cand_h, ov11);
            }
        }
        0usize
    } else {
        let len = fac
            .rows_w::<W>(table11, cand, &mut scratch.la_decode11)
            .len();
        if len == 0 {
            return false;
        }
        len
    };

    if !scratch.la_levels[cand_row].built1 {
        let lvl = &mut scratch.la_levels[cand_row];
        let tb = fac.table_ref_w::<W>(usize::from(lvl.row_b1), usize::from(lvl.row_b2));
        let l12 = fac.rows_w::<W>(tb, usize::from(lvl.row_a2), &mut scratch.la_decode22);
        lvl.list12.clear();
        lvl.list12.extend_from_slice(l12);
        lvl.list13.clear();
        if !lvl.list12.is_empty() {
            if lvl.row13_known {
                lvl.list13.push(lvl.row_c1);
            } else {
                let tc = fac.table_ref_w::<W>(usize::from(lvl.row_c1), usize::from(lvl.row_c2));
                let l13 = fac.rows_w::<W>(tc, usize::from(lvl.row_b2), &mut scratch.la_decode23);
                lvl.list13.extend_from_slice(l13);
            }
        }
        lvl.tables22_fac.clear();
        lvl.tables22_fac.resize(lvl.list12.len(), 0);
        lvl.tables23_fac.clear();
        lvl.tables23_fac.resize(lvl.list13.len(), 0);
        if (6..=11).contains(&W) {
            let hr_len = 1usize << fac_high_result_bits(W);
            let u33_words = hr_len / 2;
            let need = lvl.list12.len() * u33_words;
            if lvl.u33_bits.len() < need {
                lvl.u33_bits.resize(need, 0);
            }
            lvl.done_i13.clear();
            lvl.done_i13.resize(lvl.list12.len(), 0);
            lvl.u33_nonempty_h.clear();
            lvl.u33_nonempty_h.resize(lvl.list12.len(), 0);
            lvl.u33_nonempty_l.clear();
            lvl.u33_nonempty_l.resize(lvl.list12.len(), 0);
            lvl.last_hit_i12 = 0;
        }
        lvl.built1 = true;
    }

    let lvl = &mut scratch.la_levels[cand_row];
    let list11 = &scratch.la_decode11[..len11];
    let list12 = lvl.list12.as_mut_slice();
    let list13 = lvl.list13.as_slice();
    if list12.is_empty() || list13.is_empty() {
        return false;
    }
    let tables22 = lvl.tables22_fac.as_mut_slice();
    let tables23 = lvl.tables23_fac.as_mut_slice();
    let row_b2 = usize::from(lvl.row_b2);
    let row_c2 = usize::from(lvl.row_c2);
    debug_assert!(W <= 14);
    debug_assert_eq!(list12.len(), tables22.len());
    debug_assert_eq!(list13.len(), tables23.len());

    // O21: Incremental `U33[i12]` bitset union cache for `6 <= W <= 11` (`lr <= 5`, `8 <= hr_len <= 64`).
    if (6..=11).contains(&W) {
        let lb = fac_low_half_bits(W);
        let hb = fac_high_half_bits(W);
        let hs = fac_high_half_shift(W);
        let lr = fac_low_result_bits(W);
        let hr = fac_high_result_bits(W);
        let low_opp = fac_low_offsets_per_pair(W);
        let high_opp = fac_high_offsets_per_pair(W);
        let rm = (1usize << lr) - 1;
        let hr_len = 1usize << hr;
        let u33_words = hr_len / 2;
        let low_offs = fac.low_half_offsets.as_ptr();
        let high_offs = fac.high_half_offsets.as_ptr();
        let low_rows = fac.low_half_rows.as_ptr();
        let high_rows = fac.high_half_rows.as_ptr();
        let low_masks = fac.low_half_masks.as_ptr();
        let high_masks = fac.high_half_masks.as_ptr();
        let low_ov = fac.low_half_ov_masks.as_ptr();
        let high_ov = fac.high_half_ov_masks.as_ptr();
        let u33_bits = lvl.u33_bits.as_mut_slice();
        let u33_nonempty_h = lvl.u33_nonempty_h.as_mut_slice();
        let u33_nonempty_l = lvl.u33_nonempty_l.as_mut_slice();
        let done_i13 = lvl.done_i13.as_mut_slice();
        let last_hit_slot = &mut lvl.last_hit_i12;
        let r22_pairs = &mut scratch.fac_r22_pairs;
        debug_assert_eq!(list12.len(), done_i13.len());
        debug_assert_eq!(list12.len(), u33_nonempty_h.len());
        debug_assert_eq!(list12.len(), u33_nonempty_l.len());
        debug_assert!(list12.len() * u33_words <= u33_bits.len());

        #[inline(always)]
        fn pairs_match_ov(pairs: &[(u32, u64)], ml: [u32; 4], mh_ov: [u64; 4]) -> bool {
            let any_h = mh_ov[0] | mh_ov[1] | mh_ov[2] | mh_ov[3];
            let any_l = ml[0] | ml[1] | ml[2] | ml[3];
            if any_h == 0 || any_l == 0 {
                return false;
            }
            for &(b_l, b_h) in pairs {
                if (b_h & any_h) == 0 || (b_l & any_l) == 0 {
                    continue;
                }
                if ((b_l & ml[0]) != 0 && (b_h & mh_ov[0]) != 0)
                    || ((b_l & ml[1]) != 0 && (b_h & mh_ov[1]) != 0)
                    || ((b_l & ml[2]) != 0 && (b_h & mh_ov[2]) != 0)
                    || ((b_l & ml[3]) != 0 && (b_h & mh_ov[3]) != 0)
                {
                    return true;
                }
            }
            false
        }

        let start_hint = usize::from(*last_hit_slot).min(list12.len() - 1);
        let any_rl = r11_l_bits[0] | r11_l_bits[1] | r11_l_bits[2] | r11_l_bits[3];
        for step in 0..list12.len() {
            let i12 = if step == 0 {
                start_hint
            } else if step <= start_hint {
                step - 1
            } else {
                step
            };
            // SAFETY: `i12 < list12.len() == tables22.len() == done_i13.len() == u33_nonempty_h.len()`.
            let raw12 = unsafe { *list12.get_unchecked(i12) };
            if (raw12 & 0x8000) != 0 {
                continue;
            }
            let row12 = usize::from(raw12);
            // SAFETY: `i12 < tables22.len()`.
            let table22 = unsafe {
                let slot = tables22.get_unchecked_mut(i12);
                if *slot == 0 {
                    *slot = fac.table_ref_w::<W>(row_b2, row12);
                }
                *slot
            };

            let u33_base = i12 * u33_words;
            let p22l = (table22 & 0xFFFF) as usize;
            let p22h = (table22 >> 16) as usize;

            // SAFETY: All half-table and level-cache indices are bounded by `FactoredTables`
            // allocations for `W` and `list12.len()` / `list13.len()`.
            unsafe {
                let done = usize::from(*done_i13.get_unchecked(i12));
                let u33_u32 = u33_bits.as_mut_ptr().add(u33_base).cast::<u32>();
                let mut nonempty_h = *u33_nonempty_h.get_unchecked(i12);
                let mut nonempty_l = *u33_nonempty_l.get_unchecked(i12);
                let p22l_ov = *low_ov.add(p22l);
                let p22l_any = (p22l_ov[0] | p22l_ov[1] | p22l_ov[2] | p22l_ov[3]) as u32;
                if (any_rl & p22l_any) == 0 {
                    continue;
                }
                let p22h_ov = *high_ov.add(p22h);

                // Fast path when `U33[i12]` is already complete: use factored `r11_l_bits` /
                // `r11_h_bits` intersected with `p22l_ov`/`p22h_ov` and 1-load `r22_bits` (O24/O25).
                if done == list13.len() {
                    if nonempty_h == 0 {
                        *list12.get_unchecked_mut(i12) = raw12 | 0x8000;
                        continue;
                    }
                    let mut m11 = ov11_mask;
                    while m11 != 0 {
                        let ov11 = m11.trailing_zeros() as usize;
                        m11 &= m11 - 1;
                        let rl_mask = *r11_l_bits.get_unchecked(ov11);
                        let rh_mask = *r11_h_bits.get_unchecked(ov11);
                        for v in 0..4usize {
                            let mut hit_l = rl_mask & (*p22l_ov.get_unchecked(v) as u32);
                            if hit_l == 0 {
                                continue;
                            }
                            let mut hit_h = rh_mask & *p22h_ov.get_unchecked(v);
                            if hit_h == 0 {
                                continue;
                            }
                            let mut b_l = 0u32;
                            while hit_l != 0 {
                                let r11l = hit_l.trailing_zeros() as usize;
                                hit_l &= hit_l - 1;
                                b_l |= fac.low_r22_bits_w::<W>(p22l, r11l, v) as u32;
                            }
                            if (b_l & nonempty_l) == 0 {
                                continue;
                            }
                            let mut b_h = 0u64;
                            while hit_h != 0 {
                                let r11h = hit_h.trailing_zeros() as usize;
                                hit_h &= hit_h - 1;
                                b_h |= fac.high_r22_bits_w::<W>(p22h, r11h, v);
                            }
                            let mut mh = b_h & nonempty_h;
                            while mh != 0 {
                                let r22h = mh.trailing_zeros() as usize;
                                mh &= mh - 1;
                                if (*u33_u32.add(r22h) & b_l) != 0 {
                                    *last_hit_slot = i12 as u16;
                                    return true;
                                }
                            }
                        }
                    }
                    continue;
                }

                // Partial or unstarted `U33[i12]`: build at most 16 factored `(b_l, b_h)` pairs
                // while testing already-cached `U33[i12]` on the fly.
                r22_pairs.clear();
                let mut m11 = ov11_mask;
                while m11 != 0 {
                    let ov11 = m11.trailing_zeros() as usize;
                    m11 &= m11 - 1;
                    let rl_mask = *r11_l_bits.get_unchecked(ov11);
                    let rh_mask = *r11_h_bits.get_unchecked(ov11);
                    for v in 0..4usize {
                        let mut hit_l = rl_mask & (*p22l_ov.get_unchecked(v) as u32);
                        if hit_l == 0 {
                            continue;
                        }
                        let mut hit_h = rh_mask & *p22h_ov.get_unchecked(v);
                        if hit_h == 0 {
                            continue;
                        }
                        let mut b_l = 0u32;
                        while hit_l != 0 {
                            let r11l = hit_l.trailing_zeros() as usize;
                            hit_l &= hit_l - 1;
                            b_l |= fac.low_r22_bits_w::<W>(p22l, r11l, v) as u32;
                        }
                        let mut b_h = 0u64;
                        while hit_h != 0 {
                            let r11h = hit_h.trailing_zeros() as usize;
                            hit_h &= hit_h - 1;
                            b_h |= fac.high_r22_bits_w::<W>(p22h, r11h, v);
                        }
                        if done > 0 && (b_l & nonempty_l) != 0 {
                            let mut mh = b_h & nonempty_h;
                            while mh != 0 {
                                let r22h = mh.trailing_zeros() as usize;
                                mh &= mh - 1;
                                if (*u33_u32.add(r22h) & b_l) != 0 {
                                    *last_hit_slot = i12 as u16;
                                    return true;
                                }
                            }
                        }
                        r22_pairs.push((b_l, b_h));
                    }
                }
                if r22_pairs.is_empty() {
                    continue;
                }

                if done == 0 {
                    std::ptr::write_bytes(u33_bits.as_mut_ptr().add(u33_base), 0, u33_words);
                }

                let r12l = row12 & rm;
                let r12h = row12 >> lr;
                for i13 in done..list13.len() {
                    let row13 = usize::from(*list13.get_unchecked(i13));
                    let slot = tables23.get_unchecked_mut(i13);
                    if *slot == 0 {
                        *slot = fac.table_ref_w::<W>(row_c2, row13);
                    }
                    let table23 = *slot;
                    let p23l = (table23 & 0xFFFF) as usize;
                    let p23h = (table23 >> 16) as usize;
                    let mut m23 =
                        *low_masks.add((p23l << lr) | r12l) & *high_masks.add((p23h << hr) | r12h);
                    if m23 == 0 {
                        *done_i13.get_unchecked_mut(i12) = (i13 + 1) as u16;
                        continue;
                    }
                    let o23l = low_offs.add(p23l * low_opp + (r12l << 2));
                    let o23h = high_offs.add(p23h * high_opp + (r12h << 2));
                    let e23l = low_rows.add(p23l << lb);
                    let e23h = high_rows.add(p23h << hb);
                    let l13_shift = (row13 & ((1usize << lb) - 1)) << lb;
                    let h13_shift = (row13 >> hs) << hb;
                    let mut matched = false;

                    while m23 != 0 {
                        let u = m23.trailing_zeros() as usize;
                        m23 &= m23 - 1;
                        let s23l_u8 = *o23l.add(u);
                        let t23l_u8 = *o23l.add(u + 1);
                        let s23l = usize::from(s23l_u8);
                        let len_l = fac_wrap_len(s23l_u8, t23l_u8);
                        let m0 = *low_ov.add(l13_shift | usize::from(*e23l.add(s23l)));
                        let mut ml = [m0[0] as u32, m0[1] as u32, m0[2] as u32, m0[3] as u32];
                        for i23 in (s23l + 1)..(s23l + len_l) {
                            let m = *low_ov.add(l13_shift | usize::from(*e23l.add(i23)));
                            ml[0] |= m[0] as u32;
                            ml[1] |= m[1] as u32;
                            ml[2] |= m[2] as u32;
                            ml[3] |= m[3] as u32;
                        }

                        let s23h_u8 = *o23h.add(u);
                        let t23h_u8 = *o23h.add(u + 1);
                        let s23h = usize::from(s23h_u8);
                        let len_h = fac_wrap_len(s23h_u8, t23h_u8);
                        let mut mh_ov = *high_ov.add(h13_shift | usize::from(*e23h.add(s23h)));
                        for i23 in (s23h + 1)..(s23h + len_h) {
                            let m = *high_ov.add(h13_shift | usize::from(*e23h.add(i23)));
                            mh_ov[0] |= m[0];
                            mh_ov[1] |= m[1];
                            mh_ov[2] |= m[2];
                            mh_ov[3] |= m[3];
                        }

                        for ov33 in 0..4usize {
                            let ml_w = *ml.get_unchecked(ov33);
                            if ml_w != 0 {
                                let mut m = *mh_ov.get_unchecked(ov33);
                                if m != 0 {
                                    nonempty_h |= m;
                                    nonempty_l |= ml_w;
                                    while m != 0 {
                                        let r22h = m.trailing_zeros() as usize;
                                        m &= m - 1;
                                        *u33_u32.add(r22h) |= ml_w;
                                    }
                                }
                            }
                        }

                        if !matched && pairs_match_ov(r22_pairs, ml, mh_ov) {
                            matched = true;
                        }
                    }

                    // Watermark invariant: `i13` is completely merged into `U33[i12]` before returning.
                    *done_i13.get_unchecked_mut(i12) = (i13 + 1) as u16;
                    *u33_nonempty_h.get_unchecked_mut(i12) = nonempty_h;
                    *u33_nonempty_l.get_unchecked_mut(i12) = nonempty_l;
                    if matched {
                        *last_hit_slot = i12 as u16;
                        return true;
                    }
                }
                if nonempty_h == 0 {
                    *list12.get_unchecked_mut(i12) = raw12 | 0x8000;
                }
            }
        }
        return false;
    }

    let keep11 = scratch.la_decode22.as_mut_slice();
    let keep11_m22 = scratch.la_decode23.as_mut_slice();
    debug_assert!(list11.len() <= keep11.len());
    debug_assert!(list11.len() <= keep11_m22.len());

    let mut desc23 = super::tables::FactoredInner23::new_empty();
    for i12 in 0..list12.len() {
        // SAFETY: `i12 < list12.len() == tables22.len()`.
        let raw12 = unsafe { *list12.get_unchecked(i12) };
        if (raw12 & 0x8000) != 0 {
            continue;
        }
        let row12 = usize::from(raw12);
        // SAFETY: `i12 < tables22.len()`.
        let table22 = unsafe {
            let slot = tables22.get_unchecked_mut(i12);
            if *slot == 0 {
                *slot = fac.table_ref_w::<W>(row_b2, row12);
            }
            *slot
        };
        let mut nk = 0usize;
        for &r11 in list11 {
            let m22 = fac.m22_w::<W>(table22, usize::from(r11));
            if m22 != 0 {
                // SAFETY: `nk < list11.len() <= keep11.len() == keep11_m22.len()`.
                unsafe {
                    *keep11.get_unchecked_mut(nk) = r11;
                    *keep11_m22.get_unchecked_mut(nk) = u16::from(m22);
                }
                nk += 1;
            }
        }
        if nk == 0 {
            continue;
        }
        let mut any_i13 = false;
        for i13 in 0..list13.len() {
            // SAFETY: `i13 < list13.len() == tables23.len()`.
            let (row13, table23) = unsafe {
                let r13 = usize::from(*list13.get_unchecked(i13));
                let slot = tables23.get_unchecked_mut(i13);
                if *slot == 0 {
                    *slot = fac.table_ref_w::<W>(row_c2, r13);
                }
                (r13, *slot)
            };
            if !fac.prepare_inner_23_into_w::<W>(table23, row12, row13, &mut desc23) {
                continue;
            }
            any_i13 = true;
            for k in 0..nk {
                // SAFETY: `k < nk <= keep11.len() == keep11_m22.len()`.
                let (r11, m22) = unsafe {
                    (
                        usize::from(*keep11.get_unchecked(k)),
                        *keep11_m22.get_unchecked(k) as u8,
                    )
                };
                if fac.factored_inner_with_23_m22_w::<W>(table22, r11, m22, &mut desc23) {
                    return true;
                }
            }
        }
        if !any_i13 {
            // SAFETY: `i12 < list12.len()`; bit 15 marks dead `i12` (`W <= 14` => `row12 < 16384`).
            unsafe {
                *list12.get_unchecked_mut(i12) = raw12 | 0x8000;
            }
        }
    }
    false
}

#[allow(clippy::too_many_arguments)]
fn look_ahead_c3_factored_w<const W: usize>(
    tables: &Tables,
    phases: &Phases,
    scratch: &mut WorkerScratch,
    path_rows: &[Row],
    cand_row: usize,
    row_phase: usize,
) -> bool {
    let fac: &FactoredTables = tables.factored.as_ref().expect("factored tables");
    scratch.ensure_la_level(cand_row);
    if !scratch.la_levels[cand_row].built0 {
        let p = phases.period;
        let f = phases.fwd_off[row_phase];
        let d = phases.double_off[row_phase];
        let t = phases.triple_off[row_phase];
        let row_a1 = usize::from(path_rows[cand_row - p - f]);
        let row_a2 = usize::from(path_rows[cand_row - f]);
        let row_b1 = usize::from(path_rows[cand_row - p - d]);
        let row_b2 = usize::from(path_rows[cand_row - d]);
        let row_c2 = usize::from(path_rows[cand_row - t]);
        let t11 = fac.table_ref_w::<W>(row_a1, row_a2);
        let lvl = &mut scratch.la_levels[cand_row];
        lvl.row13_known = true;
        lvl.row_a2 = row_a2 as u16;
        lvl.row_b1 = row_b1 as u16;
        lvl.row_b2 = row_b2 as u16;
        lvl.row_c2 = row_c2 as u16;
        lvl.table11_fac = t11;
        lvl.built0 = true;
    }

    let table11 = scratch.la_levels[cand_row].table11_fac;
    let cand = usize::from(path_rows[cand_row]);
    let len11 = fac
        .rows_w::<W>(table11, cand, &mut scratch.la_decode11)
        .len();
    if len11 == 0 {
        return false;
    }

    if !scratch.la_levels[cand_row].built1 {
        let lvl = &mut scratch.la_levels[cand_row];
        let tb = fac.table_ref_w::<W>(usize::from(lvl.row_b1), usize::from(lvl.row_b2));
        let l12 = fac.rows_w::<W>(tb, usize::from(lvl.row_a2), &mut scratch.la_decode22);
        lvl.list12.clear();
        lvl.list12.extend_from_slice(l12);
        lvl.tables22_fac.clear();
        lvl.tables22_fac.resize(lvl.list12.len(), 0);
        lvl.built1 = true;
    }

    let lvl = &mut scratch.la_levels[cand_row];
    let list11 = &scratch.la_decode11[..len11];
    let row_b2 = usize::from(lvl.row_b2);
    let row_c2 = usize::from(lvl.row_c2);
    let table23 = fac.table_ref_w::<W>(row_c2, cand);

    let list12 = lvl.list12.as_slice();
    let tables22 = lvl.tables22_fac.as_mut_slice();
    debug_assert_eq!(list12.len(), tables22.len());
    let mut desc23 = super::tables::FactoredInner23::new_empty();
    for i12 in 0..list12.len() {
        // SAFETY: `i12 < list12.len() == tables22.len()`.
        let row12 = usize::from(unsafe { *list12.get_unchecked(i12) });
        if !fac.prepare_inner_23_into_w::<W>(table23, row12, cand, &mut desc23) {
            continue;
        }
        // SAFETY: `i12 < tables22.len()`.
        let table22 = unsafe {
            let slot = tables22.get_unchecked_mut(i12);
            if *slot == 0 {
                *slot = fac.table_ref_w::<W>(row_b2, row12);
            }
            *slot
        };
        for &r11 in list11 {
            if fac.factored_inner_with_23_w::<W>(table22, usize::from(r11), &mut desc23) {
                return true;
            }
        }
    }
    false
}

fn split_build_w<const W: usize>(
    fac: &FactoredTables,
    phases: &Phases,
    sl: &mut SplitLevel,
    path_rows: &[Row],
    cand_row: usize,
    row_phase: usize,
) {
    let p = phases.period;
    let f = phases.fwd_off[row_phase];
    let d = phases.double_off[row_phase];
    let t = phases.triple_off[row_phase];
    let known13 = t >= p;
    let a1 = usize::from(path_rows[cand_row - p - f]);
    let a2 = usize::from(path_rows[cand_row - f]);
    let b1 = usize::from(path_rows[cand_row - p - d]);
    let b2 = usize::from(path_rows[cand_row - d]);
    let c2 = usize::from(path_rows[cand_row - t]);
    let c1 = if known13 {
        usize::from(path_rows[cand_row + p - t])
    } else {
        usize::from(path_rows[cand_row - p - t])
    };

    let lb = fac_low_half_bits(W);
    let hb = fac_high_half_bits(W);
    let hs = fac_high_half_shift(W);
    let lr = fac_low_result_bits(W);
    let hr = fac_high_result_bits(W);
    let low_opp = fac_low_offsets_per_pair(W);
    let high_opp = fac_high_offsets_per_pair(W);
    let lm = (1usize << lb) - 1;
    let rm = (1usize << lr) - 1;

    sl.low_a = ((a1 & lm) << lb) | (a2 & lm);
    sl.high_a = ((a1 >> hs) << hb) | (a2 >> hs);
    sl.b2_l = b2 & lm;
    sl.c2_l = c2 & lm;
    sl.b2_h = b2 >> hs;
    sl.c2_h = c2 >> hs;
    sl.known13 = known13;

    let mut k = u64::from(known13);
    k = (k << lb) | ((b1 & lm) as u64);
    k = (k << lb) | ((b2 & lm) as u64);
    k = (k << lr) | ((a2 & rm) as u64);
    sl.ctx_l_prefix = k;
    k = (k << lb) | ((c1 & lm) as u64);
    k = (k << lb) | ((c2 & lm) as u64);
    sl.ctx_l = k;

    let mut k = u64::from(known13);
    k = (k << hb) | ((b1 >> hs) as u64);
    k = (k << hb) | ((b2 >> hs) as u64);
    k = (k << hr) | ((a2 >> lr) as u64);
    sl.ctx_h_prefix = k;
    k = (k << hb) | ((c1 >> hs) as u64);
    k = (k << hb) | ((c2 >> hs) as u64);
    sl.ctx_h = k;

    let pair_b_l = ((b1 & lm) << lb) | (b2 & lm);
    let pair_b_h = ((b1 >> hs) << hb) | (b2 >> hs);
    let a2_l = a2 & rm;
    let a2_h = a2 >> lr;
    sl.list12_l = half_bucket_ptr(
        &fac.low_half_rows[pair_b_l << lb..],
        &fac.low_half_offsets[pair_b_l * low_opp..],
        fac.low_half_masks[(pair_b_l << lr) | a2_l],
        a2_l,
    );
    sl.list12_h = half_bucket_ptr(
        &fac.high_half_rows[pair_b_h << hb..],
        &fac.high_half_offsets[pair_b_h * high_opp..],
        fac.high_half_masks[(pair_b_h << hr) | a2_h],
        a2_h,
    );

    if known13 {
        sl.single13_l = (c1 & lm) as u8;
        sl.single13_h = (c1 >> hs) as u8;
        sl.list13_l = (ptr::null(), 1);
        sl.list13_h = (ptr::null(), 1);
    } else {
        let pair_c_l = ((c1 & lm) << lb) | (c2 & lm);
        let pair_c_h = ((c1 >> hs) << hb) | (c2 >> hs);
        let b2_l_res = b2 & rm;
        let b2_h_res = b2 >> lr;
        sl.list13_l = half_bucket_ptr(
            &fac.low_half_rows[pair_c_l << lb..],
            &fac.low_half_offsets[pair_c_l * low_opp..],
            fac.low_half_masks[(pair_c_l << lr) | b2_l_res],
            b2_l_res,
        );
        sl.list13_h = half_bucket_ptr(
            &fac.high_half_rows[pair_c_h << hb..],
            &fac.high_half_offsets[pair_c_h * high_opp..],
            fac.high_half_masks[(pair_c_h << hr) | b2_h_res],
            b2_h_res,
        );
    }
    sl.empty = sl.list12_l.1 == 0 || sl.list12_h.1 == 0 || sl.list13_l.1 == 0 || sl.list13_h.1 == 0;
    sl.built = true;
}

#[inline(always)]
fn split_half_set_w<const W: usize, const HIGH: bool>(
    fac: &FactoredTables,
    sl: &mut SplitLevel,
    u11: usize,
    set: &mut [u64; OVSET_WORDS],
) {
    let hs = fac_high_half_shift(W);
    let bits = if HIGH {
        fac_high_half_bits(W)
    } else {
        fac_low_half_bits(W)
    };
    let rm = (1usize << fac_low_result_bits(W)) - 1;
    let res_bits = if HIGH {
        fac_high_result_bits(W)
    } else {
        fac_low_result_bits(W)
    };
    let masks: &[u8] = if HIGH {
        &fac.high_half_masks
    } else {
        &fac.low_half_masks
    };
    let rows_all: &[u8] = if HIGH {
        &fac.high_half_rows
    } else {
        &fac.low_half_rows
    };
    let offs_all: &[u8] = if HIGH {
        &fac.high_half_offsets
    } else {
        &fac.low_half_offsets
    };
    let offs_per_pair = if HIGH {
        fac_high_offsets_per_pair(W)
    } else {
        fac_low_offsets_per_pair(W)
    };
    let b2 = if HIGH { sl.b2_h } else { sl.b2_l };
    let c2 = if HIGH { sl.c2_h } else { sl.c2_l };

    let ov = |x: usize| -> usize { if HIGH { x & 3 } else { x >> hs } };
    let res = |x: usize| -> usize { if HIGH { x >> 1 } else { x & rm } };

    let r11 = res(u11);
    let masks_ptr = masks.as_ptr();
    let rows_ptr = rows_all.as_ptr();
    let offs_ptr = offs_all.as_ptr();

    // O23/O24/O26: Bit-parallel `ov_masks` + per-`SplitLevel` lazy `u33_cache` + 1-load `r22_bits`
    // whenever `res_bits <= 6` (`W <= 12` both halves, `W = 13` low half).
    if res_bits <= 6 {
        let half_idx = usize::from(HIGH);
        let cur_ctx = if HIGH { sl.ctx_h } else { sl.ctx_l };
        if sl.u33_cache[half_idx].ctx != cur_ctx {
            let list12 = sl.list12_slice::<HIGH>();
            let list13 = sl.list13_slice::<HIGH>();
            let ov_masks: &[[u64; 4]] = if HIGH {
                &fac.high_half_ov_masks
            } else {
                &fac.low_half_ov_masks
            };
            let ov_masks_ptr = ov_masks.as_ptr();
            // Copy slice pointers before mutably borrowing `sl.u33_cache[half_idx]`.
            let l12_ptr = list12.as_ptr();
            let l12_len = list12.len();
            let l13_ptr = list13.as_ptr();
            let l13_len = list13.len();
            let cache = &mut sl.u33_cache[half_idx];
            cache.plans.clear();
            cache.entries.clear();
            // SAFETY: `l12_ptr..l12_ptr+l12_len` and `l13_ptr..l13_ptr+l13_len` point into
            // immutable `FactoredTables` or `SplitLevel::single13_*` (disjoint from `u33_cache`).
            unsafe {
                let s12 = std::slice::from_raw_parts(l12_ptr, l12_len);
                let s13 = std::slice::from_raw_parts(l13_ptr, l13_len);
                for &u12_u8 in s12 {
                    let u12 = usize::from(u12_u8);
                    let r12 = res(u12);
                    let ov12 = ov(u12);
                    let mut u33_by = [std::mem::MaybeUninit::<[u64; 4]>::uninit(); 16];
                    let mut active = 0u16;
                    for &u13_u8 in s13 {
                        let u13 = usize::from(u13_u8);
                        let p23 = (c2 << bits) | u13;
                        let mut m23 = *masks_ptr.add((p23 << res_bits) | r12);
                        if m23 == 0 {
                            continue;
                        }
                        let ov13 = ov(u13);
                        let o23 = offs_ptr.add(p23 * offs_per_pair + (r12 << 2));
                        let rows23_base = rows_ptr.add(p23 << bits);
                        let u13_shift = u13 << bits;
                        while m23 != 0 {
                            let ov23 = m23.trailing_zeros() as usize;
                            m23 &= m23 - 1;
                            let s23_u8 = *o23.add(ov23);
                            let e23_u8 = *o23.add(ov23 + 1);
                            let s23 = usize::from(s23_u8);
                            let len23 = fac_wrap_len(s23_u8, e23_u8);
                            let idx16 = (ov13 << 2) | ov23;
                            let bit = 1u16 << idx16;
                            let mut acc = if (active & bit) != 0 {
                                *u33_by.get_unchecked(idx16).assume_init_ref()
                            } else {
                                active |= bit;
                                [0u64; 4]
                            };
                            for i23 in s23..(s23 + len23) {
                                let m = *ov_masks_ptr
                                    .add(u13_shift | usize::from(*rows23_base.add(i23)));
                                acc[0] |= m[0];
                                acc[1] |= m[1];
                                acc[2] |= m[2];
                                acc[3] |= m[3];
                            }
                            u33_by.get_unchecked_mut(idx16).write(acc);
                        }
                    }
                    if active == 0 {
                        continue;
                    }
                    let start = cache.entries.len() as u16;
                    let mut plan_any = 0u64;
                    let mut act = active;
                    while act != 0 {
                        let idx16 = act.trailing_zeros() as usize;
                        act &= act - 1;
                        let ov13 = idx16 >> 2;
                        let ov23 = idx16 & 3;
                        let u = *u33_by.get_unchecked(idx16).assume_init_ref();
                        let u_any = u[0] | u[1] | u[2] | u[3];
                        if u_any != 0 {
                            plan_any |= u_any;
                            cache.entries.push(SplitU33Entry {
                                u33: u,
                                u33_any: u_any,
                                word_idx: ((ov13 << 2) | ov12) as u8,
                                ov23: ov23 as u8,
                            });
                        }
                    }
                    let len = (cache.entries.len() as u16) - start;
                    if len != 0 {
                        cache.plans.push(SplitU12Plan {
                            any_r22: plan_any,
                            p22: ((b2 << bits) | u12) as u16,
                            start,
                            len,
                        });
                    }
                }
            }
            cache.ctx = cur_ctx;
        }

        let cache = &sl.u33_cache[half_idx];
        let entries = cache.entries.as_slice();
        // SAFETY: All pair, mask, r22_bits, and entry indices are bounded by `FactoredTables`
        // allocations for width `W` and `cache.entries.len()`.
        unsafe {
            for plan in &cache.plans {
                let p22 = usize::from(plan.p22);
                let raw_m22 = *masks_ptr.add((p22 << res_bits) | r11);
                if raw_m22 == 0 {
                    continue;
                }
                let plan_any = plan.any_r22;
                let mut r22_bits = [0u64; 4];
                let mut m22 = 0u8;
                let mut m22_full_mask = 0u64;
                let mut mv0 = raw_m22;
                while mv0 != 0 {
                    let ov22 = mv0.trailing_zeros() as usize;
                    mv0 &= mv0 - 1;
                    let b = if HIGH {
                        fac.high_r22_bits_w::<W>(p22, r11, ov22)
                    } else {
                        fac.low_r22_bits_w::<W>(p22, r11, ov22)
                    };
                    if (b & plan_any) != 0 {
                        *r22_bits.get_unchecked_mut(ov22) = b;
                        m22 |= 1u8 << ov22;
                        m22_full_mask |= 0x0Fu64 << (ov22 << 4);
                    }
                }
                if m22 == 0 {
                    continue;
                }

                let start = usize::from(plan.start);
                let end = start + usize::from(plan.len);
                for entry in entries.get_unchecked(start..end) {
                    let word_idx = usize::from(entry.word_idx);
                    let s23_shift = usize::from(entry.ov23) << 2;
                    let mut acc = *set.get_unchecked(word_idx);
                    let sat_mask = m22_full_mask << s23_shift;
                    if (acc & sat_mask) == sat_mask {
                        continue;
                    }
                    let u33_ov = &entry.u33;
                    let u33_any = entry.u33_any;
                    let mut mv22 = m22;
                    while mv22 != 0 {
                        let ov22 = mv22.trailing_zeros() as usize;
                        mv22 &= mv22 - 1;
                        let nib_shift = (ov22 << 4) | s23_shift;
                        if ((acc >> nib_shift) & 0x0F) == 0x0F {
                            continue;
                        }
                        let b22 = *r22_bits.get_unchecked(ov22);
                        if (b22 & u33_any) == 0 {
                            continue;
                        }
                        let nib = u64::from((b22 & u33_ov[0]) != 0)
                            | (u64::from((b22 & u33_ov[1]) != 0) << 1)
                            | (u64::from((b22 & u33_ov[2]) != 0) << 2)
                            | (u64::from((b22 & u33_ov[3]) != 0) << 3);
                        acc |= nib << nib_shift;
                    }
                    *set.get_unchecked_mut(word_idx) = acc;
                }
            }
        }
        return;
    }

    let list12 = sl.list12_slice::<HIGH>();
    let list13 = sl.list13_slice::<HIGH>();

    // Fallback for `res_bits > 6` (`W = 13` high half, `W = 14` both halves).
    // SAFETY: All pair, offset, row, and mask indices are bounded by `build_half_table`'s
    // allocations for width `W`; every `u8` offset wrap-decode is guarded by set bits of `m22`/`m23`.
    unsafe {
        for &u12_u8 in list12 {
            let u12 = usize::from(u12_u8);
            let p22 = (b2 << bits) | u12;
            let m22 = *masks_ptr.add((p22 << res_bits) | r11);
            if m22 == 0 {
                continue;
            }
            let o22 = offs_ptr.add(p22 * offs_per_pair + (r11 << 2));
            let rows22_base = rows_ptr.add(p22 << bits);
            let mut s22_arr = [0usize; 4];
            let mut e22_arr = [0usize; 4];
            let mut mv0 = m22;
            while mv0 != 0 {
                let ov22 = mv0.trailing_zeros() as usize;
                mv0 &= mv0 - 1;
                let s22_u8 = *o22.add(ov22);
                let e22_u8 = *o22.add(ov22 + 1);
                let s22 = usize::from(s22_u8);
                *s22_arr.get_unchecked_mut(ov22) = s22;
                *e22_arr.get_unchecked_mut(ov22) = s22 + fac_wrap_len(s22_u8, e22_u8);
            }
            let r12 = res(u12);
            let ov12 = ov(u12);
            for &u13_u8 in list13 {
                let u13 = usize::from(u13_u8);
                let p23 = (c2 << bits) | u13;
                let mut m23 = *masks_ptr.add((p23 << res_bits) | r12);
                if m23 == 0 {
                    continue;
                }
                let o23 = offs_ptr.add(p23 * offs_per_pair + (r12 << 2));
                let rows23_base = rows_ptr.add(p23 << bits);
                let mut acc = 0u64;
                let mask_row_base = (u13 << bits) << res_bits;
                while m23 != 0 {
                    let ov23 = m23.trailing_zeros() as usize;
                    m23 &= m23 - 1;
                    let s23_u8 = *o23.add(ov23);
                    let e23_u8 = *o23.add(ov23 + 1);
                    let s23 = usize::from(s23_u8);
                    let len23 = fac_wrap_len(s23_u8, e23_u8);
                    let s23_shift = ov23 << 2;
                    for i23 in s23..(s23 + len23) {
                        let u23 = usize::from(*rows23_base.add(i23));
                        let mask33 = masks_ptr.add(mask_row_base + (u23 << res_bits));
                        let mut mv22 = m22;
                        while mv22 != 0 {
                            let ov22 = mv22.trailing_zeros() as usize;
                            mv22 &= mv22 - 1;
                            let s22 = *s22_arr.get_unchecked(ov22);
                            let e22 = *e22_arr.get_unchecked(ov22);
                            let mut nib = 0u8;
                            for i22 in s22..e22 {
                                let r22 = res(usize::from(*rows22_base.add(i22)));
                                nib |= *mask33.add(r22);
                                if nib == 0x0F {
                                    break;
                                }
                            }
                            acc |= u64::from(nib) << ((ov22 << 4) | s23_shift);
                        }
                    }
                }
                *set.get_unchecked_mut((ov(u13) << 2) | ov12) |= acc;
            }
        }
    }
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn split_compute_union_w<const W: usize, const KNOWN13: bool>(
    fac: &FactoredTables,
    sl: &mut SplitLevel,
    tab: &SplitCacheTable,
    l0: &mut L0SplitTable,
    shift: u32,
    high: usize,
    ctx: u64,
    slice: &[u8],
    known13_base: usize,
) -> LocalSet {
    if slice.len() == 1 {
        let key = ctx | u64::from(slice[0]);
        let h = key.wrapping_mul(0x9E37_79B9_7F4A_7C15);
        let idx = (h >> shift) as usize;
        let l0_idx = (h >> L0_SPLIT_SHIFT) as usize;
        return SplitCache::lookup_direct_w::<W, KNOWN13>(
            tab,
            l0,
            key,
            idx,
            l0_idx,
            fac,
            sl,
            high,
            known13_base,
        );
    }
    let mut short_idx = [0usize; 64];
    let mut short_l0 = [0usize; 64];
    let cap = slice.len().min(64);
    for i in 0..cap {
        let key = ctx | u64::from(slice[i]);
        let h = key.wrapping_mul(0x9E37_79B9_7F4A_7C15);
        let idx = (h >> shift) as usize;
        let l0_idx = (h >> L0_SPLIT_SHIFT) as usize;
        short_idx[i] = idx;
        short_l0[i] = l0_idx;
        // SAFETY: `l0_idx < L0_SPLIT_LEN`.
        if unsafe { *l0.keys.get_unchecked(l0_idx) } != key {
            if KNOWN13 {
                SplitCache::prefetch_both_idx_4(tab, idx, known13_base);
            } else {
                SplitCache::prefetch_both_idx(tab, idx);
            }
        }
    }
    let mut acc = LocalSet::ZERO;
    for (i, &r) in slice.iter().enumerate() {
        let key = ctx | u64::from(r);
        let (idx, l0_idx) = if i < 64 {
            (short_idx[i], short_l0[i])
        } else {
            let h = key.wrapping_mul(0x9E37_79B9_7F4A_7C15);
            ((h >> shift) as usize, (h >> L0_SPLIT_SHIFT) as usize)
        };
        let set = SplitCache::lookup_direct_w::<W, KNOWN13>(
            tab,
            l0,
            key,
            idx,
            l0_idx,
            fac,
            sl,
            high,
            known13_base,
        );
        if KNOWN13 {
            set_or_into_4(&mut acc, &set, known13_base);
        } else {
            set_or_into(&mut acc, &set);
        }
    }
    acc
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn split_intersect_long_w<const W: usize, const KNOWN13: bool>(
    fac: &FactoredTables,
    sl: &mut SplitLevel,
    tab: &SplitCacheTable,
    l0: &mut L0SplitTable,
    shift: u32,
    high: usize,
    ctx: u64,
    slice: &[u8],
    known13_base: usize,
    target: &LocalSet,
) -> bool {
    const PF_DIST: usize = 4;
    const PF_SET_DIST: usize = 2;

    if slice.len() == 1 {
        let key = ctx | u64::from(slice[0]);
        let h = key.wrapping_mul(0x9E37_79B9_7F4A_7C15);
        let idx = (h >> shift) as usize;
        let l0_idx = (h >> L0_SPLIT_SHIFT) as usize;
        return SplitCache::lookup_and_intersects_w::<W, KNOWN13>(
            tab,
            l0,
            key,
            idx,
            l0_idx,
            fac,
            sl,
            high,
            known13_base,
            target,
        );
    }

    let mut pf_idx = [0usize; PF_DIST];
    let mut pf_l0 = [0usize; PF_DIST];
    let mut pf_miss = [false; PF_DIST];
    let pf_init = slice.len().min(PF_DIST);
    for i in 0..pf_init {
        let key = ctx | u64::from(slice[i]);
        let h = key.wrapping_mul(0x9E37_79B9_7F4A_7C15);
        let idx = (h >> shift) as usize;
        let l0_idx = (h >> L0_SPLIT_SHIFT) as usize;
        pf_idx[i] = idx;
        pf_l0[i] = l0_idx;
        // SAFETY: `l0_idx < L0_SPLIT_LEN`.
        let miss = unsafe { *l0.keys.get_unchecked(l0_idx) } != key;
        pf_miss[i] = miss;
        if miss {
            SplitCache::prefetch_meta_idx(tab, idx);
        }
    }
    let pf_set_init = slice.len().min(PF_SET_DIST);
    for i in 0..pf_set_init {
        if pf_miss[i] {
            let idx = pf_idx[i];
            if KNOWN13 {
                SplitCache::prefetch_set_idx_4(tab, idx, known13_base);
            } else {
                SplitCache::prefetch_set_idx(tab, idx);
            }
        }
    }
    for (i, &r) in slice.iter().enumerate() {
        let slot = i & (PF_DIST - 1);
        let cur_idx = pf_idx[slot];
        let cur_l0 = pf_l0[slot];
        if i + PF_DIST < slice.len() {
            let key_n = ctx | u64::from(slice[i + PF_DIST]);
            let h_n = key_n.wrapping_mul(0x9E37_79B9_7F4A_7C15);
            let idx = (h_n >> shift) as usize;
            let l0_idx = (h_n >> L0_SPLIT_SHIFT) as usize;
            pf_idx[slot] = idx;
            pf_l0[slot] = l0_idx;
            // SAFETY: `l0_idx < L0_SPLIT_LEN`.
            let miss = unsafe { *l0.keys.get_unchecked(l0_idx) } != key_n;
            pf_miss[slot] = miss;
            if miss {
                SplitCache::prefetch_meta_idx(tab, idx);
            }
        }
        if i + PF_SET_DIST < slice.len() {
            let sslot = (i + PF_SET_DIST) & (PF_DIST - 1);
            if pf_miss[sslot] {
                let sidx = pf_idx[sslot];
                if KNOWN13 {
                    SplitCache::prefetch_set_idx_4(tab, sidx, known13_base);
                } else {
                    SplitCache::prefetch_set_idx(tab, sidx);
                }
            }
        }
        let key = ctx | u64::from(r);
        if SplitCache::lookup_and_intersects_w::<W, KNOWN13>(
            tab,
            l0,
            key,
            cur_idx,
            cur_l0,
            fac,
            sl,
            high,
            known13_base,
            target,
        ) {
            return true;
        }
    }
    false
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments)]
unsafe fn look_ahead_split_loop_avx2_w<const W: usize, const KNOWN13: bool>(
    fac: &FactoredTables,
    sl: &mut SplitLevel,
    tabs: &[SplitCacheTable; 2],
    l0_tabs: &mut [L0SplitTable; 2],
    low_cache: &mut SplitLowCache,
    can_cache_low: bool,
    cand_low: u16,
    known13_base: usize,
    shift: u32,
    off_l: &[u8],
    off_h: &[u8],
    rows_l: &[u8],
    rows_h: &[u8],
    mut cm: u8,
) -> bool {
    if can_cache_low
        && (low_cache.low_a != sl.low_a
            || low_cache.ctx_l != sl.ctx_l
            || low_cache.cand_low != cand_low)
    {
        low_cache.low_a = sl.low_a;
        low_cache.ctx_l = sl.ctx_l;
        low_cache.cand_low = cand_low;
        low_cache.ready_mask = 0;
        low_cache.nonzero_mask = 0;
    }

    while cm != 0 {
        let v = cm.trailing_zeros() as usize;
        cm &= cm - 1;
        let ls = usize::from(off_l[v]);
        let l_len = fac_wrap_len(off_l[v], off_l[v + 1]);
        let hs_i = usize::from(off_h[v]);
        let h_len = fac_wrap_len(off_h[v], off_h[v + 1]);
        let slice_l = &rows_l[ls..ls + l_len];
        let slice_h = &rows_h[hs_i..hs_i + h_len];

        if can_cache_low && (low_cache.ready_mask & (1u8 << v)) != 0 {
            if (low_cache.nonzero_mask & (1u8 << v)) == 0 {
                continue;
            }
            if split_intersect_long_w::<W, KNOWN13>(
                fac,
                sl,
                &tabs[1],
                &mut l0_tabs[1],
                shift,
                1,
                sl.ctx_h << 8,
                slice_h,
                known13_base,
                &low_cache.unions[v],
            ) {
                return true;
            }
            continue;
        }

        if can_cache_low && slice_l.len() <= slice_h.len().saturating_mul(2) {
            let union_low = split_compute_union_w::<W, KNOWN13>(
                fac,
                sl,
                &tabs[0],
                &mut l0_tabs[0],
                shift,
                0,
                sl.ctx_l << 8,
                slice_l,
                known13_base,
            );
            low_cache.unions[v] = union_low;
            low_cache.ready_mask |= 1u8 << v;
            // SAFETY: caller verified AVX2 support before calling this `target_feature` fn.
            let is_zero = if KNOWN13 {
                set_is_zero_4(&low_cache.unions[v], known13_base)
            } else {
                unsafe { set_is_zero_avx2(&low_cache.unions[v]) }
            };
            if is_zero {
                continue;
            }
            low_cache.nonzero_mask |= 1u8 << v;
            if split_intersect_long_w::<W, KNOWN13>(
                fac,
                sl,
                &tabs[1],
                &mut l0_tabs[1],
                shift,
                1,
                sl.ctx_h << 8,
                slice_h,
                known13_base,
                &low_cache.unions[v],
            ) {
                return true;
            }
            continue;
        }

        let (short_high, short_slice, long_high, long_slice) = if slice_l.len() <= slice_h.len() {
            (0usize, slice_l, 1usize, slice_h)
        } else {
            (1usize, slice_h, 0usize, slice_l)
        };
        let short_ctx = if short_high != 0 { sl.ctx_h } else { sl.ctx_l } << 8;
        let union_short = split_compute_union_w::<W, KNOWN13>(
            fac,
            sl,
            &tabs[short_high],
            &mut l0_tabs[short_high],
            shift,
            short_high,
            short_ctx,
            short_slice,
            known13_base,
        );
        // SAFETY: caller verified AVX2 support before calling this `target_feature` fn.
        let is_zero = if KNOWN13 {
            set_is_zero_4(&union_short, known13_base)
        } else {
            unsafe { set_is_zero_avx2(&union_short) }
        };
        if is_zero {
            continue;
        }
        let long_ctx = if long_high != 0 { sl.ctx_h } else { sl.ctx_l } << 8;
        if split_intersect_long_w::<W, KNOWN13>(
            fac,
            sl,
            &tabs[long_high],
            &mut l0_tabs[long_high],
            shift,
            long_high,
            long_ctx,
            long_slice,
            known13_base,
            &union_short,
        ) {
            return true;
        }
    }
    false
}

#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn look_ahead_split_loop_w<const W: usize, const KNOWN13: bool>(
    fac: &FactoredTables,
    sl: &mut SplitLevel,
    tabs: &[SplitCacheTable; 2],
    l0_tabs: &mut [L0SplitTable; 2],
    low_cache: &mut SplitLowCache,
    can_cache_low: bool,
    cand_low: u16,
    known13_base: usize,
    shift: u32,
    off_l: &[u8],
    off_h: &[u8],
    rows_l: &[u8],
    rows_h: &[u8],
    mut cm: u8,
) -> bool {
    if can_cache_low
        && (low_cache.low_a != sl.low_a
            || low_cache.ctx_l != sl.ctx_l
            || low_cache.cand_low != cand_low)
    {
        low_cache.low_a = sl.low_a;
        low_cache.ctx_l = sl.ctx_l;
        low_cache.cand_low = cand_low;
        low_cache.ready_mask = 0;
        low_cache.nonzero_mask = 0;
    }

    while cm != 0 {
        let v = cm.trailing_zeros() as usize;
        cm &= cm - 1;
        let ls = usize::from(off_l[v]);
        let l_len = fac_wrap_len(off_l[v], off_l[v + 1]);
        let hs_i = usize::from(off_h[v]);
        let h_len = fac_wrap_len(off_h[v], off_h[v + 1]);
        let slice_l = &rows_l[ls..ls + l_len];
        let slice_h = &rows_h[hs_i..hs_i + h_len];

        if can_cache_low && (low_cache.ready_mask & (1u8 << v)) != 0 {
            if (low_cache.nonzero_mask & (1u8 << v)) == 0 {
                continue;
            }
            if split_intersect_long_w::<W, KNOWN13>(
                fac,
                sl,
                &tabs[1],
                &mut l0_tabs[1],
                shift,
                1,
                sl.ctx_h << 8,
                slice_h,
                known13_base,
                &low_cache.unions[v],
            ) {
                return true;
            }
            continue;
        }

        if can_cache_low && slice_l.len() <= slice_h.len().saturating_mul(2) {
            let union_low = split_compute_union_w::<W, KNOWN13>(
                fac,
                sl,
                &tabs[0],
                &mut l0_tabs[0],
                shift,
                0,
                sl.ctx_l << 8,
                slice_l,
                known13_base,
            );
            low_cache.unions[v] = union_low;
            low_cache.ready_mask |= 1u8 << v;
            let is_zero = if KNOWN13 {
                set_is_zero_4(&low_cache.unions[v], known13_base)
            } else {
                set_is_zero(&low_cache.unions[v])
            };
            if is_zero {
                continue;
            }
            low_cache.nonzero_mask |= 1u8 << v;
            if split_intersect_long_w::<W, KNOWN13>(
                fac,
                sl,
                &tabs[1],
                &mut l0_tabs[1],
                shift,
                1,
                sl.ctx_h << 8,
                slice_h,
                known13_base,
                &low_cache.unions[v],
            ) {
                return true;
            }
            continue;
        }

        let (short_high, short_slice, long_high, long_slice) = if slice_l.len() <= slice_h.len() {
            (0usize, slice_l, 1usize, slice_h)
        } else {
            (1usize, slice_h, 0usize, slice_l)
        };
        let short_ctx = if short_high != 0 { sl.ctx_h } else { sl.ctx_l } << 8;
        let union_short = split_compute_union_w::<W, KNOWN13>(
            fac,
            sl,
            &tabs[short_high],
            &mut l0_tabs[short_high],
            shift,
            short_high,
            short_ctx,
            short_slice,
            known13_base,
        );
        let is_zero = if KNOWN13 {
            set_is_zero_4(&union_short, known13_base)
        } else {
            set_is_zero(&union_short)
        };
        if is_zero {
            continue;
        }
        let long_ctx = if long_high != 0 { sl.ctx_h } else { sl.ctx_l } << 8;
        if split_intersect_long_w::<W, KNOWN13>(
            fac,
            sl,
            &tabs[long_high],
            &mut l0_tabs[long_high],
            shift,
            long_high,
            long_ctx,
            long_slice,
            known13_base,
            &union_short,
        ) {
            return true;
        }
    }
    false
}

#[allow(clippy::too_many_arguments)]
fn look_ahead_split_inner_w<const W: usize>(
    tables: &Tables,
    phases: &Phases,
    split_cache: &SplitCache,
    scratch: &mut WorkerScratch,
    path_rows: &[Row],
    cand_row: usize,
    row_phase: usize,
) -> bool {
    let fac = tables
        .factored
        .as_ref()
        .expect("factored half-tables for split lookahead");
    scratch.ensure_split_level(cand_row);
    if !scratch.split_levels[cand_row].built {
        split_build_w::<W>(
            fac,
            phases,
            &mut scratch.split_levels[cand_row],
            path_rows,
            cand_row,
            row_phase,
        );
    }
    let sl = &mut scratch.split_levels[cand_row];
    if sl.empty {
        return false;
    }
    let cand = usize::from(path_rows[cand_row]);
    let lr = fac_low_result_bits(W);
    let hr = fac_high_result_bits(W);
    let lb = fac_low_half_bits(W);
    let hb = fac_high_half_bits(W);
    let hs = fac_high_half_shift(W);
    let low_opp = fac_low_offsets_per_pair(W);
    let high_opp = fac_high_offsets_per_pair(W);
    let rm = (1usize << lr) - 1;
    let cand_low = cand & rm;
    let cand_high = cand >> lr;

    let common = fac.low_half_masks[(sl.low_a << lr) | cand_low]
        & fac.high_half_masks[(sl.high_a << hr) | cand_high];
    if common == 0 {
        return false;
    }

    let is_c3 = phases.triple_off[row_phase] == phases.period;
    if is_c3 {
        let c1_l = cand & ((1usize << lb) - 1);
        let c1_h = cand >> hs;
        sl.single13_l = c1_l as u8;
        sl.single13_h = c1_h as u8;
        sl.ctx_l = (((sl.ctx_l_prefix << lb) | (c1_l as u64)) << lb) | (sl.c2_l as u64);
        sl.ctx_h = (((sl.ctx_h_prefix << hb) | (c1_h as u64)) << hb) | (sl.c2_h as u64);
    }
    let known13 = sl.known13;
    let known13_base = usize::from(sl.single13_h & 3) * 4;
    let low_a = sl.low_a;
    let high_a = sl.high_a;
    let l0_tabs = scratch
        .l0_split
        .get_or_insert_with(|| [L0SplitTable::new(), L0SplitTable::new()]);
    let sl = &mut scratch.split_levels[cand_row];
    let low_cache = &mut scratch.split_low_cache;

    let off_l = &fac.low_half_offsets[low_a * low_opp + (cand_low << 2)..];
    let off_h = &fac.high_half_offsets[high_a * high_opp + (cand_high << 2)..];
    let rows_l = &fac.low_half_rows[low_a << lb..];
    let rows_h = &fac.high_half_rows[high_a << hb..];

    let tabs = split_cache.get_or_alloc();
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx2() {
            // SAFETY: `has_avx2()` verified AVX2 support at runtime.
            return unsafe {
                if known13 {
                    look_ahead_split_loop_avx2_w::<W, true>(
                        fac,
                        sl,
                        tabs,
                        l0_tabs,
                        low_cache,
                        !is_c3,
                        cand_low as u16,
                        known13_base,
                        split_cache.shift,
                        off_l,
                        off_h,
                        rows_l,
                        rows_h,
                        common,
                    )
                } else {
                    look_ahead_split_loop_avx2_w::<W, false>(
                        fac,
                        sl,
                        tabs,
                        l0_tabs,
                        low_cache,
                        !is_c3,
                        cand_low as u16,
                        0,
                        split_cache.shift,
                        off_l,
                        off_h,
                        rows_l,
                        rows_h,
                        common,
                    )
                }
            };
        }
    }
    if known13 {
        look_ahead_split_loop_w::<W, true>(
            fac,
            sl,
            tabs,
            l0_tabs,
            low_cache,
            !is_c3,
            cand_low as u16,
            known13_base,
            split_cache.shift,
            off_l,
            off_h,
            rows_l,
            rows_h,
            common,
        )
    } else {
        look_ahead_split_loop_w::<W, false>(
            fac,
            sl,
            tabs,
            l0_tabs,
            low_cache,
            !is_c3,
            cand_low as u16,
            0,
            split_cache.shift,
            off_l,
            off_h,
            rows_l,
            rows_h,
            common,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn soa_split_cache_layout_alignment() {
        assert_eq!(std::mem::size_of::<SplitMeta>(), 16);
        assert_eq!(std::mem::align_of::<SplitMeta>(), 16);
        assert_eq!(std::mem::size_of::<AlignedSet>(), 128);
        assert_eq!(std::mem::align_of::<AlignedSet>(), 128);
        assert_eq!(std::mem::align_of::<LocalSet>(), 32);
    }

    #[test]
    fn simd_matches_scalar_1024bit_ops() {
        let zero = LocalSet::ZERO;
        assert!(set_is_zero(&zero));
        assert_eq!(set_is_zero(&zero), set_is_zero_scalar(&zero));
        assert!(!set_intersects(&zero, &zero));

        for bit in 0..(OVSET_WORDS * 64) {
            let mut a = LocalSet::ZERO;
            a.0[bit / 64] = 1u64 << (bit % 64);
            assert!(!set_is_zero(&a));
            assert_eq!(set_is_zero(&a), set_is_zero_scalar(&a));
            assert!(set_intersects(&a, &a));
            assert!(!set_intersects(&a, &zero));

            let mut b = LocalSet::ZERO;
            let other = (bit + 137) % (OVSET_WORDS * 64);
            b.0[other / 64] = 1u64 << (other % 64);
            assert_eq!(set_intersects(&a, &b), set_intersects_scalar(&a, &b));

            let mut acc_simd = a;
            let mut acc_scalar = a;
            set_or_into(&mut acc_simd, &b);
            set_or_into_scalar(&mut acc_scalar, &b);
            assert_eq!(acc_simd.0, acc_scalar.0);
            assert!(set_intersects(&acc_simd, &b));
        }
    }

    #[test]
    fn split_cache_slot_shift_matches_pure_port() {
        let keys: [u64; 8] = [
            0,
            1,
            u64::MAX,
            0x0123_4567_89AB_CDEF,
            0xDEAD_BEEF_CAFE_BABE,
            0x9E37_79B9_7F4A_7C15,
            1u64 << 40,
            (1u64 << 63) | 42,
        ];
        for bits in 8u32..=30 {
            let shift = 64 - bits;
            for &k in &keys {
                let expected = qfind_pure_rs::port::qfind_split_cache_slot(k, bits) as usize;
                let got = split_cache_slot_shift(k, shift);
                assert_eq!(got, expected, "mismatch for bits={bits} key={k:#x}");
            }
        }
    }
}
