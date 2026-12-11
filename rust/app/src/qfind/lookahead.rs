use std::alloc::Layout;
#[cfg(not(unix))]
use std::alloc::{alloc_zeroed, dealloc};
use std::ptr;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicI64, AtomicU64, Ordering, fence};

use super::queue::Row;
use super::rule::Phases;
use super::tables::{
    BuildScratch, FactoredTables, PairTables, Tables, fac_high_half_bits, fac_high_half_shift,
    fac_high_offsets_per_pair, fac_high_result_bits, fac_low_half_bits, fac_low_offsets_per_pair,
    fac_low_result_bits,
};

const OVSET_WORDS: usize = 16;

/// Sentinel stored in `LookaheadLevel::tables22_pair[i12]` when `row12` has no valid `row23`
/// across all `row13` in `list13` (O7 lazy negative memoization). Only used in non-`c/3`,
/// unbudgeted depth>=2 pair lookahead.
const DEAD_TABLE_PTR: *const u16 = ptr::without_provenance(1);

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
        use core::arch::aarch64::{vandq_u64, vgetq_lane_u64, vld1q_u64, vorrq_u64};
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
            (vgetq_lane_u64(any, 0) | vgetq_lane_u64(any, 1)) != 0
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
        use core::arch::aarch64::{vgetq_lane_u64, vld1q_u64, vorrq_u64};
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
            (vgetq_lane_u64(any, 0) | vgetq_lane_u64(any, 1)) == 0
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

/// Structure-of-Arrays (SoA) lock-free split cache table (O2):
/// - `meta[N]`: 16-byte `{ seq, key }` entries (4 per 64B line, 8 per 128B line)
/// - `sets[N]`: 128-byte aligned `[AtomicU64; 16]` payload entries (0 cross-slot false sharing)
struct SplitCacheTable {
    meta: *mut SplitMeta,
    sets: *mut AlignedSet,
    len: usize,
}

// SAFETY: Every field of `SplitMeta` and `AlignedSet` is `AtomicU64`; both buffers are valid for
// `len` entries until `SplitCacheTable::drop`.
unsafe impl Send for SplitCacheTable {}
// SAFETY: All accesses to `SplitMeta` and `AlignedSet` fields are atomic (`AtomicU64`) and
// immutable in layout.
unsafe impl Sync for SplitCacheTable {}

impl SplitCacheTable {
    #[cfg(unix)]
    fn alloc_demand_zeroed(bytes: usize, bits: usize) -> *mut u8 {
        // SAFETY: Anonymous private mapping of `bytes > 0` returns page-aligned (4096B >= 128B)
        // demand-zeroed memory without faulting untouched pages (unlike over-aligned `alloc_zeroed`
        // which falls back to `posix_memalign` + `memset`).
        let raw = unsafe {
            libc::mmap(
                ptr::null_mut(),
                bytes,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
                -1,
                0,
            )
        };
        if raw == libc::MAP_FAILED {
            eprintln!("Unable to allocate the split lookahead cache (--split-cache-bits {bits})");
            std::process::exit(1);
        }
        raw.cast::<u8>()
    }

    fn new_zeroed(len: usize, bits: usize) -> Self {
        let meta_layout = Layout::array::<SplitMeta>(len).unwrap_or_else(|_| {
            eprintln!("Unable to allocate the split lookahead cache (--split-cache-bits {bits})");
            std::process::exit(1);
        });
        let sets_layout = Layout::array::<AlignedSet>(len).unwrap_or_else(|_| {
            eprintln!("Unable to allocate the split lookahead cache (--split-cache-bits {bits})");
            std::process::exit(1);
        });
        #[cfg(unix)]
        let (meta_raw, sets_raw) = (
            Self::alloc_demand_zeroed(meta_layout.size(), bits),
            Self::alloc_demand_zeroed(sets_layout.size(), bits),
        );
        #[cfg(not(unix))]
        let (meta_raw, sets_raw) = {
            // SAFETY: `len = 1 << bits >= 256`, so both layouts have non-zero size.
            let m = unsafe { alloc_zeroed(meta_layout) };
            if m.is_null() {
                eprintln!(
                    "Unable to allocate the split lookahead cache (--split-cache-bits {bits})"
                );
                std::process::exit(1);
            }
            // SAFETY: Same preconditions as `m` above.
            let s = unsafe { alloc_zeroed(sets_layout) };
            if s.is_null() {
                // SAFETY: `m` was allocated with `meta_layout`.
                unsafe {
                    dealloc(m, meta_layout);
                }
                eprintln!(
                    "Unable to allocate the split lookahead cache (--split-cache-bits {bits})"
                );
                std::process::exit(1);
            }
            (m, s)
        };
        debug_assert_eq!((meta_raw as usize) % std::mem::align_of::<SplitMeta>(), 0);
        debug_assert_eq!((sets_raw as usize) % std::mem::align_of::<AlignedSet>(), 0);
        Self {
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

impl Drop for SplitCacheTable {
    fn drop(&mut self) {
        let meta_layout = Layout::array::<SplitMeta>(self.len).expect("splitCache meta layout");
        let sets_layout = Layout::array::<AlignedSet>(self.len).expect("splitCache sets layout");
        #[cfg(unix)]
        // SAFETY: `self.meta` and `self.sets` were mapped via `libc::mmap` with these byte sizes.
        unsafe {
            libc::munmap(self.meta.cast::<libc::c_void>(), meta_layout.size());
            libc::munmap(self.sets.cast::<libc::c_void>(), sets_layout.size());
        }
        #[cfg(not(unix))]
        // SAFETY: `self.meta` and `self.sets` were allocated via `alloc_zeroed` with these layouts.
        unsafe {
            dealloc(self.meta.cast::<u8>(), meta_layout);
            dealloc(self.sets.cast::<u8>(), sets_layout);
        }
    }
}

pub struct SplitCache {
    bits: usize,
    tables: OnceLock<[SplitCacheTable; 2]>,
}

impl SplitCache {
    pub fn new(bits: i32) -> Self {
        Self {
            bits: bits as usize,
            tables: OnceLock::new(),
        }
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
    fn prefetch_meta_with_tabs(
        &self,
        tabs: &[SplitCacheTable; 2],
        sl: &SplitLevel,
        high: usize,
        u11: usize,
    ) {
        let key = ((if high != 0 { sl.ctx_h } else { sl.ctx_l }) << 8) | (u11 as u64);
        let idx = qfind_pure_rs::port::qfind_split_cache_slot(key, self.bits as u32);
        let meta_ptr = (tabs[high].meta_unchecked(idx) as *const SplitMeta).cast::<u8>();
        prefetch_line(meta_ptr);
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
        let idx = qfind_pure_rs::port::qfind_split_cache_slot(key, self.bits as u32);
        let meta_ptr = (tabs[high].meta_unchecked(idx) as *const SplitMeta).cast::<u8>();
        let set_ptr = (tabs[high].set_unchecked(idx) as *const AlignedSet).cast::<u8>();
        prefetch_line(meta_ptr);
        prefetch_line(set_ptr);
        // SAFETY: `set_ptr` points to a 128-byte `AlignedSet`; offset 64 is the second 64B line.
        unsafe {
            prefetch_line(set_ptr.add(64));
        }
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

        // Lock-free seqlock writer protocol: CAS `seq` from even -> odd to claim exclusive write,
        // release-fence, store `key` and relaxed payload words, then release-store `seq + 2`.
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
        let idx = qfind_pure_rs::port::qfind_split_cache_slot(key, self.bits as u32);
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
        sl: &SplitLevel,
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
    fn lookup_with_tabs_w<const W: usize>(
        &self,
        tabs: &[SplitCacheTable; 2],
        fac: &FactoredTables,
        sl: &SplitLevel,
        high: usize,
        u11: usize,
    ) -> LocalSet {
        let key = ((if high != 0 { sl.ctx_h } else { sl.ctx_l }) << 8) | (u11 as u64);
        let idx = qfind_pure_rs::port::qfind_split_cache_slot(key, self.bits as u32);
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
        Self::compute_and_store_miss_w::<W>(tab, idx, key, fac, sl, high)
    }

    #[inline(always)]
    fn memo_or_with_tabs_w<const W: usize>(
        &self,
        tabs: &[SplitCacheTable; 2],
        fac: &FactoredTables,
        sl: &SplitLevel,
        high: usize,
        u11: usize,
        acc: &mut LocalSet,
    ) {
        let set = self.lookup_with_tabs_w::<W>(tabs, fac, sl, high, u11);
        set_or_into(acc, &set);
    }
}

struct LookaheadLevel {
    built0: bool,
    built1: bool,
    row_a1: usize,
    row_a2: usize,
    row_b1: usize,
    row_b2: usize,
    row_c1: usize,
    row_c2: usize,
    row13_known: bool,
    table11_pair: *const u16,
    table11_fac: u32,
    list12_pair: (*const u16, usize),
    list13_pair: (*const u16, usize),
    list12: Vec<u16>,
    list13: Vec<u16>,
    tables22_pair: Vec<*const u16>,
    tables23_pair: Vec<*const u16>,
    tables22_fac: Vec<u32>,
    tables23_fac: Vec<u32>,
}

impl Default for LookaheadLevel {
    fn default() -> Self {
        Self {
            built0: false,
            built1: false,
            row_a1: 0,
            row_a2: 0,
            row_b1: 0,
            row_b2: 0,
            row_c1: 0,
            row_c2: 0,
            row13_known: false,
            table11_pair: ptr::null(),
            table11_fac: 0,
            list12_pair: (ptr::null(), 0),
            list13_pair: (ptr::null(), 0),
            list12: Vec::new(),
            list13: Vec::new(),
            tables22_pair: Vec::new(),
            tables23_pair: Vec::new(),
            tables22_fac: Vec::new(),
            tables23_fac: Vec::new(),
        }
    }
}

// SAFETY: `LookaheadLevel` is owned exclusively by a single `WorkerScratch` (never shared across
// threads); its raw pointers only point into the immutable `PairTables` arena.
unsafe impl Send for LookaheadLevel {}

struct SplitLevel {
    built: bool,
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
    list12_l: [u8; 256],
    list12_h: [u8; 256],
    list13_l: [u8; 256],
    list13_h: [u8; 256],
    len12_l: usize,
    len12_h: usize,
    len13_l: usize,
    len13_h: usize,
}

impl Default for SplitLevel {
    fn default() -> Self {
        Self {
            built: false,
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
            list12_l: [0; 256],
            list12_h: [0; 256],
            list13_l: [0; 256],
            list13_h: [0; 256],
            len12_l: 0,
            len12_h: 0,
            len13_l: 0,
            len13_h: 0,
        }
    }
}

pub struct WorkerScratch {
    pub build_scratch: BuildScratch,
    decode_cap: usize,
    la_levels: Vec<LookaheadLevel>,
    split_levels: Vec<SplitLevel>,
    ref_decode: [Vec<u16>; 5],
    la_decode11: Vec<u16>,
    la_decode22: Vec<u16>,
    la_decode23: Vec<u16>,
    la_lists22_pair: Vec<(*const u16, usize)>,
    la_lists22_fac: Vec<(usize, usize)>,
    pub level_decode_bufs: Vec<Box<[u16]>>,
    pub cache: Vec<CacheEntry>,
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
    ) -> Self {
        let cache = if cache_enabled {
            vec![CacheEntry::default(); cache_size]
        } else {
            Vec::new()
        };
        Self {
            build_scratch: BuildScratch::new(width, hdr_words),
            decode_cap,
            la_levels: Vec::new(),
            split_levels: Vec::new(),
            ref_decode: std::array::from_fn(|_| vec![0u16; decode_cap]),
            la_decode11: vec![0u16; decode_cap],
            la_decode22: vec![0u16; decode_cap],
            la_decode23: vec![0u16; decode_cap],
            la_lists22_pair: vec![(ptr::null(), 0usize); decode_cap],
            la_lists22_fac: Vec::new(),
            level_decode_bufs: Vec::new(),
            cache,
            cache_mask: cache_size.saturating_sub(1),
            cache_enabled,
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

    pub fn forget_all(&mut self) {
        for lvl in &mut self.la_levels {
            lvl.built0 = false;
            lvl.built1 = false;
        }
        for sl in &mut self.split_levels {
            sl.built = false;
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
        lvl.row_a1 = row_a1;
        lvl.row_a2 = row_a2;
        lvl.row_b1 = row_b1;
        lvl.row_b2 = row_b2;
        lvl.row_c1 = row_c1;
        lvl.row_c2 = row_c2;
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
                lvl.row_b1,
                lvl.row_b2,
                lvl.row_a2,
                lvl.row_c1,
                lvl.row_c2,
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
        let l13 = if !row13_known {
            let tc = pt.table_for(
                row_c1,
                row_c2,
                &tables.rule_eval,
                &tables.row_order,
                &mut scratch.build_scratch,
                memusage,
            );
            let s = pt.bucket_entries(tc, row_b2);
            (s.as_ptr(), s.len())
        } else {
            (ptr::null(), 1usize)
        };
        let lvl = &mut scratch.la_levels[cand_row];
        lvl.list12_pair = (l12.as_ptr(), l12.len());
        lvl.list13_pair = l13;
        lvl.tables22_pair.clear();
        lvl.tables22_pair.resize(l12.len(), ptr::null());
        lvl.tables23_pair.clear();
        lvl.tables23_pair.resize(l13.1, ptr::null());
        lvl.built1 = true;
    }

    let lvl = &mut scratch.la_levels[cand_row];
    let build_scratch = &mut scratch.build_scratch;
    let la_lists22_pair = scratch.la_lists22_pair.as_mut_slice();
    let row_b2 = lvl.row_b2;
    let row_c1 = lvl.row_c1;
    let row_c2 = lvl.row_c2;
    let row13_known = lvl.row13_known;
    let (l12_ptr, l12_len) = lvl.list12_pair;
    let (l13_ptr, l13_len) = lvl.list13_pair;
    // SAFETY: `l12_ptr..l12_ptr + l12_len` points into the immutable `PairTables` arena.
    let list12 = if l12_len == 0 {
        &[]
    } else {
        unsafe { std::slice::from_raw_parts(l12_ptr, l12_len) }
    };
    let can_mark_dead = budget < 0 && lookahead_depth >= 2;

    let mut work = 0i64;
    for (&r12_u16, table22_slot) in list12.iter().zip(lvl.tables22_pair.iter_mut()) {
        let mut table22 = *table22_slot;
        if table22 == DEAD_TABLE_PTR {
            continue;
        }
        let row12 = usize::from(r12_u16);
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
        for &r11 in list11 {
            let l22 = pt.bucket_entries(table22, usize::from(r11));
            if !l22.is_empty() {
                debug_assert!(num_lists < la_lists22_pair.len());
                // SAFETY: `list11.len() <= decode_cap == la_lists22_pair.len()`.
                unsafe {
                    *la_lists22_pair.get_unchecked_mut(num_lists) = (l22.as_ptr(), l22.len());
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
                usize::from(unsafe { *l13_ptr.add(i13) })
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
            for &r23 in list23 {
                let table33 = pt.table_for(
                    row13,
                    usize::from(r23),
                    &tables.rule_eval,
                    &tables.row_order,
                    build_scratch,
                    memusage,
                );
                for &(l22_ptr, l22_len) in lists22 {
                    // SAFETY: `l22_ptr..l22_ptr + l22_len` came from `pt.bucket_entries` in the
                    // immutable `PairTables` arena.
                    let slice = unsafe { std::slice::from_raw_parts(l22_ptr, l22_len) };
                    for &r22 in slice {
                        if pt.has_row(table33, usize::from(r22)) {
                            return 1;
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
        lvl.row_a1 = row_a1;
        lvl.row_a2 = row_a2;
        lvl.row_b1 = row_b1;
        lvl.row_b2 = row_b2;
        lvl.row_c1 = row_c1;
        lvl.row_c2 = row_c2;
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
        let tb = fac.table_ref(lvl.row_b1, lvl.row_b2);
        let l12 = fac.rows(tb, lvl.row_a2, &mut scratch.la_decode22);
        lvl.list12.clear();
        lvl.list12.extend_from_slice(l12);
        lvl.list13.clear();
        if lvl.row13_known {
            lvl.list13.push(lvl.row_c1 as u16);
        } else {
            let tc = fac.table_ref(lvl.row_c1, lvl.row_c2);
            let l13 = fac.rows(tc, lvl.row_b2, &mut scratch.la_decode23);
            lvl.list13.extend_from_slice(l13);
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
        let row_b2 = lvl.row_b2;
        let row_c2 = lvl.row_c2;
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
            table22 = fac.table_ref(lvl.row_b2, row12);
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
                table23 = fac.table_ref(lvl.row_c2, row13);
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
        lvl.row_a1 = row_a1;
        lvl.row_a2 = row_a2;
        lvl.row_b1 = row_b1;
        lvl.row_b2 = row_b2;
        lvl.row_c2 = row_c2;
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
            (lvl.row_b1, lvl.row_b2, lvl.row_a2)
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
        let lvl = &mut scratch.la_levels[cand_row];
        lvl.list12_pair = (l12.as_ptr(), l12.len());
        lvl.tables22_pair.clear();
        lvl.tables22_pair.resize(l12.len(), ptr::null());
        lvl.built1 = true;
    }

    let lvl = &mut scratch.la_levels[cand_row];
    let build_scratch = &mut scratch.build_scratch;
    let la_lists22_pair = scratch.la_lists22_pair.as_mut_slice();
    let row_b2 = lvl.row_b2;
    let row_c2 = lvl.row_c2;
    let (l12_ptr, l12_len) = lvl.list12_pair;
    // SAFETY: `l12_ptr..l12_ptr + l12_len` points into the immutable `PairTables` arena.
    let list12 = if l12_len == 0 {
        &[]
    } else {
        unsafe { std::slice::from_raw_parts(l12_ptr, l12_len) }
    };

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
    for (&r12_u16, table22_slot) in list12.iter().zip(lvl.tables22_pair.iter_mut()) {
        let row12 = usize::from(r12_u16);
        let list23 = if lookahead_depth >= 2 {
            let l23 = pt.bucket_entries(table23, row12);
            if l23.is_empty() {
                continue;
            }
            l23
        } else {
            &[]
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
        for &r11 in list11 {
            let l22 = pt.bucket_entries(table22, usize::from(r11));
            if !l22.is_empty() {
                debug_assert!(num_lists < la_lists22_pair.len());
                // SAFETY: `list11.len() <= decode_cap == la_lists22_pair.len()`.
                unsafe {
                    *la_lists22_pair.get_unchecked_mut(num_lists) = (l22.as_ptr(), l22.len());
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
        for &r23 in list23 {
            let table33 = pt.table_for(
                cand,
                usize::from(r23),
                &tables.rule_eval,
                &tables.row_order,
                build_scratch,
                memusage,
            );
            for &(l22_ptr, l22_len) in lists22 {
                // SAFETY: `l22_ptr..l22_ptr + l22_len` came from `pt.bucket_entries` in the
                // immutable `PairTables` arena.
                let slice = unsafe { std::slice::from_raw_parts(l22_ptr, l22_len) };
                for &r22 in slice {
                    if pt.has_row(table33, usize::from(r22)) {
                        return 1;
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
        lvl.row_a1 = row_a1;
        lvl.row_a2 = row_a2;
        lvl.row_b1 = row_b1;
        lvl.row_b2 = row_b2;
        lvl.row_c2 = row_c2;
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
        let tb = fac.table_ref(lvl.row_b1, lvl.row_b2);
        let l12 = fac.rows(tb, lvl.row_a2, &mut scratch.la_decode22);
        lvl.list12.clear();
        lvl.list12.extend_from_slice(l12);
        lvl.tables22_fac.clear();
        lvl.tables22_fac.resize(lvl.list12.len(), 0);
        lvl.built1 = true;
    }

    let lvl = &mut scratch.la_levels[cand_row];
    let list11 = &scratch.la_decode11[..len11];
    let row_b2 = lvl.row_b2;
    let row_c2 = lvl.row_c2;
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

#[inline]
fn half_bucket(rows_base: &[u8], offs: &[u16], result: usize, out: &mut [u8; 256]) -> usize {
    let start = usize::from(offs[result << 2]);
    let end = usize::from(offs[(result << 2) + 4]);
    let len = end - start;
    out[..len].copy_from_slice(&rows_base[start..end]);
    len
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
    sl.len12_l = half_bucket(
        &fac.low_half_rows[pair_b_l << lb..],
        &fac.low_half_offsets[pair_b_l * fac.low_offsets_per_pair..],
        a2 & rm,
        &mut sl.list12_l,
    );
    sl.len12_h = half_bucket(
        &fac.high_half_rows[pair_b_h << hb..],
        &fac.high_half_offsets[pair_b_h * fac.high_offsets_per_pair..],
        a2 >> lr,
        &mut sl.list12_h,
    );

    if known13 {
        sl.list13_l[0] = (c1 & lm) as u8;
        sl.len13_l = 1;
        sl.list13_h[0] = (c1 >> hs) as u8;
        sl.len13_h = 1;
    } else {
        let pair_c_l = ((c1 & lm) << lb) | (c2 & lm);
        let pair_c_h = ((c1 >> hs) << hb) | (c2 >> hs);
        sl.len13_l = half_bucket(
            &fac.low_half_rows[pair_c_l << lb..],
            &fac.low_half_offsets[pair_c_l * fac.low_offsets_per_pair..],
            b2 & rm,
            &mut sl.list13_l,
        );
        sl.len13_h = half_bucket(
            &fac.high_half_rows[pair_c_h << hb..],
            &fac.high_half_offsets[pair_c_h * fac.high_offsets_per_pair..],
            b2 >> lr,
            &mut sl.list13_h,
        );
    }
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
    let offs_all: &[u16] = if HIGH {
        &fac.high_half_offsets
    } else {
        &fac.low_half_offsets
    };
    let offs_per_pair = if HIGH {
        fac.high_offsets_per_pair
    } else {
        fac.low_offsets_per_pair
    };
    let list12 = if HIGH {
        &sl.list12_h[..sl.len12_h]
    } else {
        &sl.list12_l[..sl.len12_l]
    };
    let list13 = if HIGH {
        &sl.list13_h[..sl.len13_h]
    } else {
        &sl.list13_l[..sl.len13_l]
    };
    let b2 = if HIGH { sl.b2_h } else { sl.b2_l };
    let c2 = if HIGH { sl.c2_h } else { sl.c2_l };

    let ov = |x: usize| -> usize { if HIGH { x & 3 } else { x >> hs } };
    let res = |x: usize| -> usize { if HIGH { x >> 1 } else { x & rm } };

    let mut res22 = [0u8; 256];
    let mut sh22 = [0u8; 256];
    set.fill(0);
    let r11 = res(u11);

    let masks_ptr = masks.as_ptr();
    let rows_ptr = rows_all.as_ptr();
    let offs_ptr = offs_all.as_ptr();

    // SAFETY: All pair, offset, row, and mask indices are bounded by `build_half_table`'s
    // allocations (`u12, u13, u23 < 1 << bits <= 256`, `r11, r12, res22[i] < 1 << res_bits`,
    // `len22 <= 1 << bits <= 256`, `ov12 | ov(u13) < 16 == OVSET_WORDS`).
    unsafe {
        for &u12_u8 in list12 {
            let u12 = usize::from(u12_u8);
            let p22 = (b2 << bits) | u12;
            let o22 = offs_ptr.add(p22 * offs_per_pair + (r11 << 2));
            let s22 = usize::from(*o22);
            let e22 = usize::from(*o22.add(4));
            let len22 = e22 - s22;
            if len22 == 0 {
                continue;
            }
            let l22 = rows_ptr.add((p22 << bits) + s22);
            for i in 0..len22 {
                let v = usize::from(*l22.add(i));
                *res22.get_unchecked_mut(i) = res(v) as u8;
                *sh22.get_unchecked_mut(i) = (ov(v) << 4) as u8;
            }
            let r12 = res(u12);
            let ov12 = ov(u12) << 2;
            for &u13_u8 in list13 {
                let u13 = usize::from(u13_u8);
                let p23 = (c2 << bits) | u13;
                let o23 = offs_ptr.add(p23 * offs_per_pair + (r12 << 2));
                let s23 = usize::from(*o23);
                let e23 = usize::from(*o23.add(4));
                if e23 == s23 {
                    continue;
                }
                let l23 = rows_ptr.add((p23 << bits) + s23);
                let len23 = e23 - s23;
                let mut acc = 0u64;
                let mask_row_base = (u13 << bits) << res_bits;
                for i23 in 0..len23 {
                    let u23 = usize::from(*l23.add(i23));
                    let mask33 = masks_ptr.add(mask_row_base + (u23 << res_bits));
                    let s23_shift = ov(u23) << 2;
                    for i22 in 0..len22 {
                        let r22 = usize::from(*res22.get_unchecked(i22));
                        let sh = usize::from(*sh22.get_unchecked(i22)) | s23_shift;
                        acc |= u64::from(*mask33.add(r22)) << sh;
                    }
                }
                *set.get_unchecked_mut(ov12 | ov(u13)) |= acc;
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
        sl.list13_l[0] = c1_l as u8;
        sl.list13_h[0] = c1_h as u8;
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
        let slice_l = &rows_l[usize::from(off_l[v])..usize::from(off_l[v + 1])];
        let slice_h = &rows_h[usize::from(off_h[v])..usize::from(off_h[v + 1])];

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
        let t11 = pt.table_for_w::<W>(
            row_a1,
            row_a2,
            &tables.rule_eval,
            &tables.row_order,
            &mut scratch.build_scratch,
            memusage,
        );
        let lvl = &mut scratch.la_levels[cand_row];
        lvl.row13_known = row13_known;
        lvl.row_a1 = row_a1;
        lvl.row_a2 = row_a2;
        lvl.row_b1 = row_b1;
        lvl.row_b2 = row_b2;
        lvl.row_c1 = row_c1;
        lvl.row_c2 = row_c2;
        lvl.table11_pair = t11;
        lvl.built0 = true;
    }

    let table11 = scratch.la_levels[cand_row].table11_pair;
    let cand = usize::from(path_rows[cand_row]);
    let list11 = pt.bucket_entries_w::<W>(table11, cand);
    if list11.is_empty() {
        return false;
    }

    if !scratch.la_levels[cand_row].built1 {
        let (row_b1, row_b2, row_a2, row_c1, row_c2, row13_known) = {
            let lvl = &scratch.la_levels[cand_row];
            (
                lvl.row_b1,
                lvl.row_b2,
                lvl.row_a2,
                lvl.row_c1,
                lvl.row_c2,
                lvl.row13_known,
            )
        };
        let tb = pt.table_for_w::<W>(
            row_b1,
            row_b2,
            &tables.rule_eval,
            &tables.row_order,
            &mut scratch.build_scratch,
            memusage,
        );
        let l12 = pt.bucket_entries_w::<W>(tb, row_a2);
        let l13 = if !row13_known {
            let tc = pt.table_for_w::<W>(
                row_c1,
                row_c2,
                &tables.rule_eval,
                &tables.row_order,
                &mut scratch.build_scratch,
                memusage,
            );
            let s = pt.bucket_entries_w::<W>(tc, row_b2);
            (s.as_ptr(), s.len())
        } else {
            (ptr::null(), 1usize)
        };
        let lvl = &mut scratch.la_levels[cand_row];
        lvl.list12_pair = (l12.as_ptr(), l12.len());
        lvl.list13_pair = l13;
        lvl.tables22_pair.clear();
        lvl.tables22_pair.resize(l12.len(), ptr::null());
        lvl.tables23_pair.clear();
        lvl.tables23_pair.resize(l13.1, ptr::null());
        lvl.built1 = true;
    }

    let lvl = &mut scratch.la_levels[cand_row];
    let build_scratch = &mut scratch.build_scratch;
    let la_lists22_pair = scratch.la_lists22_pair.as_mut_slice();
    let row_b2 = lvl.row_b2;
    let row_c1 = lvl.row_c1;
    let row_c2 = lvl.row_c2;
    let row13_known = lvl.row13_known;
    let (l12_ptr, l12_len) = lvl.list12_pair;
    let (l13_ptr, l13_len) = lvl.list13_pair;
    // SAFETY: `l12_ptr..l12_ptr + l12_len` points into the immutable `PairTables` arena.
    let list12 = if l12_len == 0 {
        &[]
    } else {
        unsafe { std::slice::from_raw_parts(l12_ptr, l12_len) }
    };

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
            let l22 = pt.bucket_entries_w::<W>(table22, usize::from(r11));
            if !l22.is_empty() {
                debug_assert!(num_lists < la_lists22_pair.len());
                // SAFETY: `list11.len() <= decode_cap == la_lists22_pair.len()`.
                unsafe {
                    *la_lists22_pair.get_unchecked_mut(num_lists) = (l22.as_ptr(), l22.len());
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
                // SAFETY: `i13 < l13_len` and `l13_ptr` points into the immutable `PairTables` arena.
                usize::from(unsafe { *l13_ptr.add(i13) })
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
            let list23 = pt.bucket_entries_w::<W>(table23, row12);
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
                    // SAFETY: `l22_ptr..l22_ptr + l22_len` came from `pt.bucket_entries_w` in the
                    // immutable `PairTables` arena.
                    let slice = unsafe { std::slice::from_raw_parts(l22_ptr, l22_len) };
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
        let t11 = pt.table_for_w::<W>(
            row_a1,
            row_a2,
            &tables.rule_eval,
            &tables.row_order,
            &mut scratch.build_scratch,
            memusage,
        );
        let lvl = &mut scratch.la_levels[cand_row];
        lvl.row13_known = true;
        lvl.row_a1 = row_a1;
        lvl.row_a2 = row_a2;
        lvl.row_b1 = row_b1;
        lvl.row_b2 = row_b2;
        lvl.row_c2 = row_c2;
        lvl.table11_pair = t11;
        lvl.built0 = true;
    }

    let table11 = scratch.la_levels[cand_row].table11_pair;
    let cand = usize::from(path_rows[cand_row]);
    let list11 = pt.bucket_entries_w::<W>(table11, cand);
    if list11.is_empty() {
        return false;
    }

    if !scratch.la_levels[cand_row].built1 {
        let (row_b1, row_b2, row_a2) = {
            let lvl = &scratch.la_levels[cand_row];
            (lvl.row_b1, lvl.row_b2, lvl.row_a2)
        };
        let tb = pt.table_for_w::<W>(
            row_b1,
            row_b2,
            &tables.rule_eval,
            &tables.row_order,
            &mut scratch.build_scratch,
            memusage,
        );
        let l12 = pt.bucket_entries_w::<W>(tb, row_a2);
        let lvl = &mut scratch.la_levels[cand_row];
        lvl.list12_pair = (l12.as_ptr(), l12.len());
        lvl.tables22_pair.clear();
        lvl.tables22_pair.resize(l12.len(), ptr::null());
        lvl.built1 = true;
    }

    let lvl = &mut scratch.la_levels[cand_row];
    let build_scratch = &mut scratch.build_scratch;
    let la_lists22_pair = scratch.la_lists22_pair.as_mut_slice();
    let row_b2 = lvl.row_b2;
    let row_c2 = lvl.row_c2;
    let (l12_ptr, l12_len) = lvl.list12_pair;
    // SAFETY: `l12_ptr..l12_ptr + l12_len` points into the immutable `PairTables` arena.
    let list12 = if l12_len == 0 {
        &[]
    } else {
        unsafe { std::slice::from_raw_parts(l12_ptr, l12_len) }
    };

    let table23 = pt.table_for_w::<W>(
        row_c2,
        cand,
        &tables.rule_eval,
        &tables.row_order,
        build_scratch,
        memusage,
    );

    for (&r12_u16, table22_slot) in list12.iter().zip(lvl.tables22_pair.iter_mut()) {
        let row12 = usize::from(r12_u16);
        let list23 = pt.bucket_entries_w::<W>(table23, row12);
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
            let l22 = pt.bucket_entries_w::<W>(table22, usize::from(r11));
            if !l22.is_empty() {
                debug_assert!(num_lists < la_lists22_pair.len());
                // SAFETY: `list11.len() <= decode_cap == la_lists22_pair.len()`.
                unsafe {
                    *la_lists22_pair.get_unchecked_mut(num_lists) = (l22.as_ptr(), l22.len());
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
                // SAFETY: `l22_ptr..l22_ptr + l22_len` came from `pt.bucket_entries_w` in the
                // immutable `PairTables` arena.
                let slice = unsafe { std::slice::from_raw_parts(l22_ptr, l22_len) };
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
        lvl.row_a1 = row_a1;
        lvl.row_a2 = row_a2;
        lvl.row_b1 = row_b1;
        lvl.row_b2 = row_b2;
        lvl.row_c1 = row_c1;
        lvl.row_c2 = row_c2;
        lvl.table11_fac = t11;
        lvl.built0 = true;
    }

    let table11 = scratch.la_levels[cand_row].table11_fac;
    let cand = usize::from(path_rows[cand_row]);
    if !fac.has_row_w::<W>(table11, cand) {
        return false;
    }
    let len11 = fac
        .rows_w::<W>(table11, cand, &mut scratch.la_decode11)
        .len();

    if !scratch.la_levels[cand_row].built1 {
        let lvl = &mut scratch.la_levels[cand_row];
        let tb = fac.table_ref_w::<W>(lvl.row_b1, lvl.row_b2);
        let l12 = fac.rows_w::<W>(tb, lvl.row_a2, &mut scratch.la_decode22);
        lvl.list12.clear();
        lvl.list12.extend_from_slice(l12);
        lvl.list13.clear();
        if lvl.row13_known {
            lvl.list13.push(lvl.row_c1 as u16);
        } else {
            let tc = fac.table_ref_w::<W>(lvl.row_c1, lvl.row_c2);
            let l13 = fac.rows_w::<W>(tc, lvl.row_b2, &mut scratch.la_decode23);
            lvl.list13.extend_from_slice(l13);
        }
        lvl.tables22_fac.clear();
        lvl.tables22_fac.resize(lvl.list12.len(), 0);
        lvl.tables23_fac.clear();
        lvl.tables23_fac.resize(lvl.list13.len(), 0);
        lvl.built1 = true;
    }

    let lvl = &mut scratch.la_levels[cand_row];
    let list11 = &scratch.la_decode11[..len11];
    let keep11 = scratch.la_decode22.as_mut_slice();
    let list12 = lvl.list12.as_slice();
    let list13 = lvl.list13.as_slice();
    let tables22 = lvl.tables22_fac.as_mut_slice();
    let tables23 = lvl.tables23_fac.as_mut_slice();
    let row_b2 = lvl.row_b2;
    let row_c2 = lvl.row_c2;
    debug_assert_eq!(list12.len(), tables22.len());
    debug_assert_eq!(list13.len(), tables23.len());
    debug_assert!(list11.len() <= keep11.len());

    for i12 in 0..list12.len() {
        // SAFETY: `i12 < list12.len() == tables22.len()`.
        let (row12, table22) = unsafe {
            let r12 = usize::from(*list12.get_unchecked(i12));
            let slot = tables22.get_unchecked_mut(i12);
            if *slot == 0 {
                *slot = fac.table_ref_w::<W>(row_b2, r12);
            }
            (r12, *slot)
        };
        let mut nk = 0usize;
        for &r11 in list11 {
            if fac.has_row_w::<W>(table22, usize::from(r11)) {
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
                    *slot = fac.table_ref_w::<W>(row_c2, r13);
                }
                (r13, *slot)
            };
            let Some(desc23) = fac.prepare_inner_23_w::<W>(table23, row12, row13) else {
                continue;
            };
            for k in 0..nk {
                // SAFETY: `k < nk <= keep11.len()`.
                let r11 = usize::from(unsafe { *keep11.get_unchecked(k) });
                if fac.factored_inner_with_23_w::<W>(table22, r11, &desc23) {
                    return true;
                }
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
        lvl.row_a1 = row_a1;
        lvl.row_a2 = row_a2;
        lvl.row_b1 = row_b1;
        lvl.row_b2 = row_b2;
        lvl.row_c2 = row_c2;
        lvl.table11_fac = t11;
        lvl.built0 = true;
    }

    let table11 = scratch.la_levels[cand_row].table11_fac;
    let cand = usize::from(path_rows[cand_row]);
    if !fac.has_row_w::<W>(table11, cand) {
        return false;
    }
    let len11 = fac
        .rows_w::<W>(table11, cand, &mut scratch.la_decode11)
        .len();

    if !scratch.la_levels[cand_row].built1 {
        let lvl = &mut scratch.la_levels[cand_row];
        let tb = fac.table_ref_w::<W>(lvl.row_b1, lvl.row_b2);
        let l12 = fac.rows_w::<W>(tb, lvl.row_a2, &mut scratch.la_decode22);
        lvl.list12.clear();
        lvl.list12.extend_from_slice(l12);
        lvl.tables22_fac.clear();
        lvl.tables22_fac.resize(lvl.list12.len(), 0);
        lvl.built1 = true;
    }

    let lvl = &mut scratch.la_levels[cand_row];
    let list11 = &scratch.la_decode11[..len11];
    let row_b2 = lvl.row_b2;
    let row_c2 = lvl.row_c2;
    let table23 = fac.table_ref_w::<W>(row_c2, cand);

    let list12 = lvl.list12.as_slice();
    let tables22 = lvl.tables22_fac.as_mut_slice();
    debug_assert_eq!(list12.len(), tables22.len());
    for i12 in 0..list12.len() {
        // SAFETY: `i12 < list12.len() == tables22.len()`.
        let row12 = usize::from(unsafe { *list12.get_unchecked(i12) });
        let Some(desc23) = fac.prepare_inner_23_w::<W>(table23, row12, cand) else {
            continue;
        };
        // SAFETY: `i12 < tables22.len()`.
        let table22 = unsafe {
            let slot = tables22.get_unchecked_mut(i12);
            if *slot == 0 {
                *slot = fac.table_ref_w::<W>(row_b2, row12);
            }
            *slot
        };
        for &r11 in list11 {
            if fac.factored_inner_with_23_w::<W>(table22, usize::from(r11), &desc23) {
                return true;
            }
        }
    }
    false
}

#[inline(always)]
fn split_half_set_w<const W: usize, const HIGH: bool>(
    fac: &FactoredTables,
    sl: &SplitLevel,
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
    let offs_all: &[u16] = if HIGH {
        &fac.high_half_offsets
    } else {
        &fac.low_half_offsets
    };
    let offs_per_pair = if HIGH {
        fac_high_offsets_per_pair(W)
    } else {
        fac_low_offsets_per_pair(W)
    };
    let list12 = if HIGH {
        &sl.list12_h[..sl.len12_h]
    } else {
        &sl.list12_l[..sl.len12_l]
    };
    let list13 = if HIGH {
        &sl.list13_h[..sl.len13_h]
    } else {
        &sl.list13_l[..sl.len13_l]
    };
    let b2 = if HIGH { sl.b2_h } else { sl.b2_l };
    let c2 = if HIGH { sl.c2_h } else { sl.c2_l };

    let ov = |x: usize| -> usize { if HIGH { x & 3 } else { x >> hs } };
    let res = |x: usize| -> usize { if HIGH { x >> 1 } else { x & rm } };

    let mut res22 = [0u8; 256];
    let mut sh22 = [0u8; 256];
    set.fill(0);
    let r11 = res(u11);

    let masks_ptr = masks.as_ptr();
    let rows_ptr = rows_all.as_ptr();
    let offs_ptr = offs_all.as_ptr();

    // SAFETY: All pair, offset, row, and mask indices are bounded by `build_half_table`'s
    // allocations for width `W`.
    unsafe {
        for &u12_u8 in list12 {
            let u12 = usize::from(u12_u8);
            let p22 = (b2 << bits) | u12;
            let o22 = offs_ptr.add(p22 * offs_per_pair + (r11 << 2));
            let s22 = usize::from(*o22);
            let e22 = usize::from(*o22.add(4));
            let len22 = e22 - s22;
            if len22 == 0 {
                continue;
            }
            let l22 = rows_ptr.add((p22 << bits) + s22);
            for i in 0..len22 {
                let v = usize::from(*l22.add(i));
                *res22.get_unchecked_mut(i) = res(v) as u8;
                *sh22.get_unchecked_mut(i) = (ov(v) << 4) as u8;
            }
            let r12 = res(u12);
            let ov12 = ov(u12) << 2;
            for &u13_u8 in list13 {
                let u13 = usize::from(u13_u8);
                let p23 = (c2 << bits) | u13;
                let o23 = offs_ptr.add(p23 * offs_per_pair + (r12 << 2));
                let s23 = usize::from(*o23);
                let e23 = usize::from(*o23.add(4));
                if e23 == s23 {
                    continue;
                }
                let l23 = rows_ptr.add((p23 << bits) + s23);
                let len23 = e23 - s23;
                let mut acc = 0u64;
                let mask_row_base = (u13 << bits) << res_bits;
                for i23 in 0..len23 {
                    let u23 = usize::from(*l23.add(i23));
                    let mask33 = masks_ptr.add(mask_row_base + (u23 << res_bits));
                    let s23_shift = ov(u23) << 2;
                    for i22 in 0..len22 {
                        let r22 = usize::from(*res22.get_unchecked(i22));
                        let sh = usize::from(*sh22.get_unchecked(i22)) | s23_shift;
                        acc |= u64::from(*mask33.add(r22)) << sh;
                    }
                }
                *set.get_unchecked_mut(ov12 | ov(u13)) |= acc;
            }
        }
    }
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

    if phases.triple_off[row_phase] == phases.period {
        let c1_l = cand & ((1usize << lb) - 1);
        let c1_h = cand >> hs;
        sl.list13_l[0] = c1_l as u8;
        sl.list13_h[0] = c1_h as u8;
        sl.ctx_l = (((sl.ctx_l_prefix << lb) | (c1_l as u64)) << lb) | (sl.c2_l as u64);
        sl.ctx_h = (((sl.ctx_h_prefix << hb) | (c1_h as u64)) << hb) | (sl.c2_h as u64);
    }
    let sl = &*sl;

    let off_l = &fac.low_half_offsets[sl.low_a * low_opp + (cand_low << 2)..];
    let off_h = &fac.high_half_offsets[sl.high_a * high_opp + (cand_high << 2)..];
    let rows_l = &fac.low_half_rows[sl.low_a << lb..];
    let rows_h = &fac.high_half_rows[sl.high_a << hb..];

    let tabs = split_cache.get_or_alloc();
    let mut cm = common;
    while cm != 0 {
        let v = cm.trailing_zeros() as usize;
        cm &= cm - 1;
        let slice_l = &rows_l[usize::from(off_l[v])..usize::from(off_l[v + 1])];
        let slice_h = &rows_h[usize::from(off_h[v])..usize::from(off_h[v + 1])];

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
            split_cache.memo_or_with_tabs_w::<W>(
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
            let set = split_cache.lookup_with_tabs_w::<W>(tabs, fac, sl, long_high, usize::from(r));
            if set_intersects(&set, &union_short) {
                return true;
            }
        }
    }
    false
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
}
