use std::alloc::{Layout, alloc_zeroed, dealloc};
use std::ptr;
use std::sync::Mutex;
use std::sync::atomic::{AtomicI64, AtomicPtr, Ordering};

use super::params::{P_MEMLIMIT, P_REORDER};
use super::rule::{RuleEval, make_flip, sort_rows};

const TABLE_CHUNK_MIN_WORDS: usize = (8usize << 20) / std::mem::size_of::<u16>();

/// Maximum width using direct flat-offset `PairTables` (`off[0..=2^w]`) without `pre[]` or popcnt
/// (O6).
pub const FLAT_MAX_WIDTH: usize = 6;

#[inline(always)]
pub const fn pair_mask_words(w: usize) -> usize {
    (((1usize << w) + 63) >> 6) << 2
}

#[inline(always)]
pub const fn pair_pre_words(w: usize) -> usize {
    if w <= FLAT_MAX_WIDTH {
        0
    } else {
        pair_mask_words(w) >> 2
    }
}

#[inline(always)]
pub const fn pair_hdr_words(w: usize) -> usize {
    pair_mask_words(w) + pair_pre_words(w)
}

#[inline(always)]
pub const fn fac_low_half_bits(w: usize) -> usize {
    (w >> 1) + 1
}

#[inline(always)]
pub const fn fac_low_result_bits(w: usize) -> usize {
    fac_low_half_bits(w) - 1
}

#[inline(always)]
pub const fn fac_high_half_shift(w: usize) -> usize {
    fac_low_half_bits(w) - 2
}

#[inline(always)]
pub const fn fac_high_half_bits(w: usize) -> usize {
    w - fac_high_half_shift(w)
}

#[inline(always)]
pub const fn fac_high_result_bits(w: usize) -> usize {
    w - fac_low_result_bits(w)
}

#[inline(always)]
pub const fn fac_low_offsets_per_pair(w: usize) -> usize {
    (4usize << fac_low_result_bits(w)) + 1
}

#[inline(always)]
pub const fn fac_high_offsets_per_pair(w: usize) -> usize {
    (4usize << fac_high_result_bits(w)) + 1
}

pub struct BuildScratch {
    pub row4_list: Vec<i32>,
    pub row3_list: Vec<i32>,
    pub bucket_count: Vec<i32>,
    pub partial_row4: Vec<i32>,
    pub tbl: Vec<u16>,
}

impl BuildScratch {
    pub fn new(width: usize, hdr_words: usize) -> Self {
        let n = 1usize << width;
        let scratch_words = (2usize << width) + hdr_words + 19;
        Self {
            row4_list: vec![0; n],
            row3_list: vec![0; n],
            bucket_count: vec![0; n],
            partial_row4: vec![0; n],
            tbl: vec![0; scratch_words],
        }
    }
}

enum ArenaChunk {
    #[cfg(target_os = "linux")]
    Mmap {
        raw: *mut libc::c_void,
        map_len: usize,
    },
    Heap {
        ptr: *mut u16,
        len: usize,
    },
}

// SAFETY: Chunks are owned exclusively by `PairTableWriter` (behind a `Mutex`) and never moved
// or mutated after a slice is published via an `AtomicPtr` Release store.
unsafe impl Send for ArenaChunk {}

impl Drop for ArenaChunk {
    fn drop(&mut self) {
        match *self {
            #[cfg(target_os = "linux")]
            ArenaChunk::Mmap { raw, map_len } => {
                // SAFETY: `raw` and `map_len` came directly from a successful `libc::mmap` call
                // and `PairTables` is only dropped after all table readers have finished.
                unsafe {
                    libc::munmap(raw, map_len);
                }
            }
            ArenaChunk::Heap { ptr, len } => {
                // SAFETY: `ptr` and `len` came from `Box::into_raw` on a `Box<[u16]>`, and
                // `PairTables` is only dropped after all readers have finished.
                unsafe {
                    drop(Box::from_raw(ptr::slice_from_raw_parts_mut(ptr, len)));
                }
            }
        }
    }
}

struct PairTableWriter {
    chunks: Vec<ArenaChunk>,
    chunk_ptr: *mut u16,
    chunk_left: usize,
    dedupe: Vec<i32>,
    dedupe_cap: usize,
    dedupe_count: usize,
}

// SAFETY: `PairTableWriter` is only accessed through its `Mutex`, and `chunk_ptr` points into
// the active `ArenaChunk` owned by `chunks`.
unsafe impl Send for PairTableWriter {}

/// Demand-zeroed array of `AtomicPtr<u16>` (untouched pages stay uncommitted on Linux/macOS).
struct ZeroedAtomicPtrArray {
    ptr: *mut AtomicPtr<u16>,
    len: usize,
}

// SAFETY: Every element is an `AtomicPtr<u16>` accessed atomically; `ptr` is valid for `len`
// elements for the entire lifetime of `ZeroedAtomicPtrArray`.
unsafe impl Send for ZeroedAtomicPtrArray {}
// SAFETY: Concurrent readers/writers only access elements through `AtomicPtr<u16>`.
unsafe impl Sync for ZeroedAtomicPtrArray {}

impl ZeroedAtomicPtrArray {
    fn new(len: usize) -> Self {
        let layout = Layout::array::<AtomicPtr<u16>>(len).expect("pairTable layout overflow");
        // SAFETY: `layout.size() > 0` because `len = 1 << (2 * width) >= 4`.
        let raw = unsafe { alloc_zeroed(layout) };
        if raw.is_null() {
            println!("Unable to allocate lookup table memory");
            std::process::exit(1);
        }
        Self {
            ptr: raw.cast::<AtomicPtr<u16>>(),
            len,
        }
    }

    #[inline(always)]
    fn as_slice(&self) -> &[AtomicPtr<u16>] {
        // SAFETY: `self.ptr` was allocated with `alloc_zeroed` for `self.len` `AtomicPtr<u16>`s
        // (an all-zero representation is a valid null `AtomicPtr`).
        unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
    }

    #[inline(always)]
    fn get_unchecked(&self, idx: usize) -> &AtomicPtr<u16> {
        debug_assert!(idx < self.len);
        // SAFETY: Caller guarantees `idx < self.len` (`row1, row2 < 1 << width`).
        unsafe { &*self.ptr.add(idx) }
    }
}

impl Drop for ZeroedAtomicPtrArray {
    fn drop(&mut self) {
        let layout = Layout::array::<AtomicPtr<u16>>(self.len).expect("pairTable layout");
        // SAFETY: `self.ptr` was allocated with `alloc_zeroed(layout)`.
        unsafe {
            dealloc(self.ptr.cast::<u8>(), layout);
        }
    }
}

pub struct PairTables {
    width: usize,
    flat_offsets: bool,
    mask_words: usize,
    pre_words: usize,
    hdr_words: usize,
    mem_limit_enabled: bool,
    mem_limit_bytes: i64,
    pair_table: ZeroedAtomicPtrArray,
    writer: Mutex<PairTableWriter>,
}

impl PairTables {
    pub fn new(
        width: usize,
        mem_limit_param: i32,
        mem_limit_bytes: i64,
        memusage: &AtomicI64,
    ) -> Self {
        let flat_offsets = width <= FLAT_MAX_WIDTH;
        let mask_words = pair_mask_words(width);
        let pre_words = pair_pre_words(width);
        let hdr_words = pair_hdr_words(width);
        let pair_len = 1usize << (width * 2);
        let pair_table = ZeroedAtomicPtrArray::new(pair_len);
        let dedupe_cap = 1024usize;
        let dedupe = vec![0i32; dedupe_cap];
        let added = ((std::mem::size_of::<*mut u16>() << (width * 2))
            + dedupe_cap * std::mem::size_of::<i32>()) as i64;
        memusage.fetch_add(added, Ordering::Relaxed);

        Self {
            width,
            flat_offsets,
            mask_words,
            pre_words,
            hdr_words,
            mem_limit_enabled: mem_limit_param >= 0,
            mem_limit_bytes,
            pair_table,
            writer: Mutex::new(PairTableWriter {
                chunks: Vec::new(),
                chunk_ptr: ptr::null_mut(),
                chunk_left: 0,
                dedupe,
                dedupe_cap,
                dedupe_count: 0,
            }),
        }
    }

    #[inline(always)]
    pub fn table_for(
        &self,
        row1: usize,
        row2: usize,
        rule_eval: &RuleEval,
        row_order: &[u16],
        scratch: &mut BuildScratch,
        memusage: &AtomicI64,
    ) -> *const u16 {
        let row12 = (row1 << self.width) + row2;
        let p = self.pair_table.get_unchecked(row12).load(Ordering::Acquire);
        if !p.is_null() {
            return p.cast_const();
        }
        self.build_table(row1, row2, rule_eval, row_order, scratch, memusage)
    }

    #[inline(always)]
    pub fn table_slice(&self, ptr: *const u16) -> &[u16] {
        // SAFETY: `ptr` was produced by `table_for`/`build_table` from an immutable chunk in
        // `self.writer.chunks` and stores its own word length at `ptr[self.hdr_words]`.
        unsafe {
            let len = *ptr.add(self.hdr_words) as usize;
            std::slice::from_raw_parts(ptr, len)
        }
    }

    #[inline(always)]
    pub fn has_row(&self, ptr: *const u16, r: usize) -> bool {
        debug_assert!(r < (1usize << self.width));
        // SAFETY: Every table in `PairTables` starts with `mask[self.mask_words]` covering all
        // `0..1 << self.width` rows, so `r >> 4 < self.mask_words` is always in bounds.
        let word = unsafe { *ptr.add(r >> 4) };
        ((word >> (r & 15)) & 1) != 0
    }

    #[inline(always)]
    pub fn bucket_rank(&self, ptr: *const u16, r: usize) -> usize {
        debug_assert!(r < (1usize << self.width));
        let base = (r >> 6) << 2;
        // SAFETY: `mask` has `self.mask_words` u16s (a multiple of 4) followed by `pre[self.pre_words]`.
        let (chunk, pre) = unsafe {
            let chunk = if cfg!(target_endian = "little") {
                ptr.add(base).cast::<u64>().read_unaligned()
            } else {
                u64::from(*ptr.add(base))
                    | (u64::from(*ptr.add(base + 1)) << 16)
                    | (u64::from(*ptr.add(base + 2)) << 32)
                    | (u64::from(*ptr.add(base + 3)) << 48)
            };
            let pre = usize::from(*ptr.add(self.mask_words + (r >> 6)));
            (chunk, pre)
        };
        let mask = (1u64 << (r & 63)) - 1;
        pre + (chunk & mask).count_ones() as usize
    }

    #[inline(always)]
    pub fn bucket_find(&self, ptr: *const u16, r: usize) -> (usize, usize) {
        let off_base = self.hdr_words + 2;
        if self.flat_offsets {
            debug_assert!(r < (1usize << self.width));
            // SAFETY: Flat-offset table stores `off[0..=1 << self.width]` at `ptr + off_base`.
            unsafe {
                let start = usize::from(*ptr.add(off_base + r));
                let end = usize::from(*ptr.add(off_base + r + 1));
                (start, end - start)
            }
        } else {
            if !self.has_row(ptr, r) {
                return (0, 0);
            }
            let idx = self.bucket_rank(ptr, r);
            // SAFETY: Non-empty bucket `idx < num_buckets`, so `off[idx]` and `off[idx + 1]` are valid.
            unsafe {
                let start = usize::from(*ptr.add(off_base + idx));
                let end = usize::from(*ptr.add(off_base + idx + 1));
                (start, end - start)
            }
        }
    }

    #[inline(always)]
    pub fn bucket_entries(&self, ptr: *const u16, r: usize) -> &[u16] {
        let (start, len) = self.bucket_find(ptr, r);
        if len == 0 {
            &[]
        } else {
            // SAFETY: `start..start + len` is a valid bucket range inside the immutable arena table.
            unsafe { std::slice::from_raw_parts(ptr.add(start), len) }
        }
    }

    #[inline(always)]
    pub fn table_for_w<const W: usize>(
        &self,
        row1: usize,
        row2: usize,
        rule_eval: &RuleEval,
        row_order: &[u16],
        scratch: &mut BuildScratch,
        memusage: &AtomicI64,
    ) -> *const u16 {
        debug_assert_eq!(self.width, W);
        let row12 = (row1 << W) + row2;
        let p = self.pair_table.get_unchecked(row12).load(Ordering::Acquire);
        if !p.is_null() {
            return p.cast_const();
        }
        self.build_table(row1, row2, rule_eval, row_order, scratch, memusage)
    }

    #[inline(always)]
    pub fn has_row_w<const W: usize>(&self, ptr: *const u16, r: usize) -> bool {
        debug_assert_eq!(self.width, W);
        debug_assert!(r < (1usize << W));
        // SAFETY: Every table in `PairTables` starts with `mask[pair_mask_words(W)]` covering
        // all `0..1 << W` rows.
        let word = unsafe { *ptr.add(r >> 4) };
        ((word >> (r & 15)) & 1) != 0
    }

    #[inline(always)]
    pub fn bucket_rank_w<const W: usize>(&self, ptr: *const u16, r: usize) -> usize {
        debug_assert_eq!(self.width, W);
        debug_assert!(r < (1usize << W));
        if W <= 6 {
            // SAFETY: `mask` has at least 4 u16s (64 bits), and `r < 64` so `pre == 0`.
            let chunk = unsafe {
                if cfg!(target_endian = "little") {
                    ptr.cast::<u64>().read_unaligned()
                } else {
                    u64::from(*ptr)
                        | (u64::from(*ptr.add(1)) << 16)
                        | (u64::from(*ptr.add(2)) << 32)
                        | (u64::from(*ptr.add(3)) << 48)
                }
            };
            let mask = (1u64 << r) - 1;
            (chunk & mask).count_ones() as usize
        } else {
            let mask_words = pair_mask_words(W);
            let base = (r >> 6) << 2;
            // SAFETY: `mask` has `mask_words` u16s followed by `pre[pair_pre_words(W)]`.
            let (chunk, pre) = unsafe {
                let chunk = if cfg!(target_endian = "little") {
                    ptr.add(base).cast::<u64>().read_unaligned()
                } else {
                    u64::from(*ptr.add(base))
                        | (u64::from(*ptr.add(base + 1)) << 16)
                        | (u64::from(*ptr.add(base + 2)) << 32)
                        | (u64::from(*ptr.add(base + 3)) << 48)
                };
                let pre = usize::from(*ptr.add(mask_words + (r >> 6)));
                (chunk, pre)
            };
            let mask = (1u64 << (r & 63)) - 1;
            pre + (chunk & mask).count_ones() as usize
        }
    }

    #[inline(always)]
    pub fn bucket_find_w<const W: usize>(&self, ptr: *const u16, r: usize) -> (usize, usize) {
        let off_base = pair_hdr_words(W) + 2;
        if W <= FLAT_MAX_WIDTH {
            debug_assert!(self.flat_offsets);
            debug_assert!(r < (1usize << W));
            // SAFETY: Flat-offset table stores `off[0..=1 << W]` directly at `ptr + off_base`.
            unsafe {
                let start = usize::from(*ptr.add(off_base + r));
                let end = usize::from(*ptr.add(off_base + r + 1));
                (start, end - start)
            }
        } else {
            if !self.has_row_w::<W>(ptr, r) {
                return (0, 0);
            }
            let idx = self.bucket_rank_w::<W>(ptr, r);
            // SAFETY: Non-empty bucket `idx < num_buckets`, so `off[idx]` and `off[idx + 1]` are valid.
            unsafe {
                let start = usize::from(*ptr.add(off_base + idx));
                let end = usize::from(*ptr.add(off_base + idx + 1));
                (start, end - start)
            }
        }
    }

    #[inline(always)]
    pub fn bucket_entries_w<const W: usize>(&self, ptr: *const u16, r: usize) -> &[u16] {
        let (start, len) = self.bucket_find_w::<W>(ptr, r);
        if len == 0 {
            &[]
        } else {
            // SAFETY: `start..start + len` is a valid bucket range inside the immutable arena table.
            unsafe { std::slice::from_raw_parts(ptr.add(start), len) }
        }
    }

    fn alloc_words(
        &self,
        writer: &mut PairTableWriter,
        siz: usize,
        memusage: &AtomicI64,
    ) -> *mut u16 {
        let n = 1usize << self.width;
        if siz + n > writer.chunk_left {
            let need = (1usize << (2 * self.width)) + n + self.mask_words + self.pre_words + 8;
            let mut chunk_words = need.max(TABLE_CHUNK_MIN_WORDS);
            #[cfg(target_os = "linux")]
            {
                const HUGE: usize = 2usize << 20;
                let bytes = (chunk_words * std::mem::size_of::<u16>() + HUGE - 1) & !(HUGE - 1);
                chunk_words = bytes / std::mem::size_of::<u16>();
                // SAFETY: Anonymous private RW mapping of `bytes + HUGE` bytes; checked against
                // `MAP_FAILED`, aligned via `align_offset`, and unmapped in `ArenaChunk::drop`.
                let raw = unsafe {
                    libc::mmap(
                        ptr::null_mut(),
                        bytes + HUGE,
                        libc::PROT_READ | libc::PROT_WRITE,
                        libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
                        -1,
                        0,
                    )
                };
                if raw == libc::MAP_FAILED {
                    let boxed = vec![0u16; chunk_words].into_boxed_slice();
                    let ptr = Box::into_raw(boxed).cast::<u16>();
                    writer.chunk_ptr = ptr;
                    writer.chunk_left = chunk_words;
                    writer.chunks.push(ArenaChunk::Heap {
                        ptr,
                        len: chunk_words,
                    });
                } else {
                    let offset = raw.align_offset(HUGE);
                    // SAFETY: `offset < HUGE`, so `aligned..aligned + bytes` lies inside
                    // `raw..raw + bytes + HUGE`.
                    let aligned = unsafe { raw.byte_add(offset) };
                    // SAFETY: `aligned` and `bytes` are both 2 MiB-aligned within the mapping.
                    unsafe {
                        libc::madvise(aligned, bytes, libc::MADV_HUGEPAGE);
                    }
                    writer.chunk_ptr = aligned.cast::<u16>();
                    writer.chunk_left = chunk_words;
                    writer.chunks.push(ArenaChunk::Mmap {
                        raw,
                        map_len: bytes + HUGE,
                    });
                }
            }
            #[cfg(not(target_os = "linux"))]
            {
                let boxed = vec![0u16; chunk_words].into_boxed_slice();
                let ptr = Box::into_raw(boxed).cast::<u16>();
                writer.chunk_ptr = ptr;
                writer.chunk_left = chunk_words;
                writer.chunks.push(ArenaChunk::Heap {
                    ptr,
                    len: chunk_words,
                });
            }
            let total_mem = memusage.fetch_add((2 * writer.chunk_left) as i64, Ordering::Relaxed)
                + (2 * writer.chunk_left) as i64;
            if self.mem_limit_enabled && total_mem > self.mem_limit_bytes {
                println!("Aborting due to excessive memory usage");
                std::process::exit(1);
            }
        }
        let r = writer.chunk_ptr;
        // SAFETY: `siz <= writer.chunk_left`, so advancing within the chunk is in bounds.
        unsafe {
            writer.chunk_ptr = writer.chunk_ptr.add(siz);
        }
        writer.chunk_left -= siz;
        r
    }

    fn grow_dedupe(&self, writer: &mut PairTableWriter, memusage: &AtomicI64) {
        let ncap = writer.dedupe_cap * 2;
        let mut nh = vec![0i32; ncap];
        let pt = self.pair_table.as_slice();
        for &v in &writer.dedupe {
            if v == 0 {
                continue;
            }
            let ptr = pt[(v - 1) as usize].load(Ordering::Relaxed).cast_const();
            let slice = self.table_slice(ptr);
            let mut h = (hash_table_words(slice) as usize) & (ncap - 1);
            while nh[h] != 0 {
                h = (h + 1) & (ncap - 1);
            }
            nh[h] = v;
        }
        let delta = ((ncap - writer.dedupe_cap) * std::mem::size_of::<i32>()) as i64;
        memusage.fetch_add(delta, Ordering::Relaxed);
        writer.dedupe = nh;
        writer.dedupe_cap = ncap;
    }

    #[cold]
    #[inline(never)]
    pub fn build_table(
        &self,
        row1: usize,
        row2: usize,
        rule_eval: &RuleEval,
        row_order: &[u16],
        scratch: &mut BuildScratch,
        memusage: &AtomicI64,
    ) -> *const u16 {
        let w = self.width;
        let n = 1usize << w;
        let mask_words = self.mask_words;
        let prefix_words = self.pre_words;
        let mut num_entries = 0usize;

        scratch.bucket_count[..n].fill(0);
        if w < 4 {
            for (row3, slot) in scratch.partial_row4.iter_mut().enumerate().take(n) {
                *slot = rule_eval.evolve_row(row1 as i32, row2 as i32, row3 as i32);
            }
            for &row3_u16 in &row_order[..n] {
                let row3 = usize::from(row3_u16);
                let row4 = scratch.partial_row4[row3];
                if row4 < 0 {
                    continue;
                }
                scratch.row3_list[num_entries] = row3 as i32;
                scratch.row4_list[num_entries] = row4;
                num_entries += 1;
                scratch.bucket_count[row4 as usize] += 1;
            }
        } else {
            let lowbitcount = (w >> 1) + 1;
            let hibitcount = ((w + 1) >> 1) + 1;
            let hishift = lowbitcount - 2;
            let lowcount = 1usize << lowbitcount;
            let (low_tab, hi_tab) = scratch.partial_row4.split_at_mut(lowcount);
            for (row3, slot) in low_tab.iter_mut().enumerate().take(lowcount) {
                *slot = rule_eval.evolve_row_low(
                    row1 as i32,
                    row2 as i32,
                    row3 as i32,
                    lowbitcount - 1,
                );
            }
            let step = 1usize << hishift;
            let mut row3 = 0usize;
            while row3 < n {
                hi_tab[row3 >> hishift] = rule_eval.evolve_row_high(
                    row1 as i32,
                    row2 as i32,
                    row3 as i32,
                    hibitcount - 1,
                );
                row3 += step;
            }
            let lm = lowcount - 1;
            let row3_list = scratch.row3_list.as_mut_ptr();
            let row4_list = scratch.row4_list.as_mut_ptr();
            let bucket_count = scratch.bucket_count.as_mut_ptr();
            let low_ptr = low_tab.as_ptr();
            let hi_ptr = hi_tab.as_ptr();
            debug_assert!(row_order.len() >= n);
            debug_assert!(scratch.row3_list.len() >= n && scratch.row4_list.len() >= n);
            debug_assert!(scratch.bucket_count.len() >= n);
            for &row3_u16 in &row_order[..n] {
                let row3 = usize::from(row3_u16);
                // SAFETY: `row3 < n`, so `row3 & lm < lowcount`, `row3 >> hishift < hi_tab.len()`,
                // `num_entries < n`, and `0 <= row4 < n`.
                unsafe {
                    let row4 = *low_ptr.add(row3 & lm) | *hi_ptr.add(row3 >> hishift);
                    if row4 < 0 {
                        continue;
                    }
                    *row3_list.add(num_entries) = row3 as i32;
                    *row4_list.add(num_entries) = row4;
                    num_entries += 1;
                    *bucket_count.add(row4 as usize) += 1;
                }
            }
        }

        let off_base = self.hdr_words + 2;
        let table_size: usize;
        let tbl = &mut scratch.tbl;

        if self.flat_offsets {
            let data_base = off_base + n + 1;
            table_size = data_base + num_entries;
            let mut start = data_base;
            let mask_u64_words = mask_words >> 2;
            for j in 0..mask_u64_words {
                let mut m = 0u64;
                let lim = (n - (j << 6)).min(64);
                let base_r = j << 6;
                for bit in 0..lim {
                    let r = base_r + bit;
                    let c = scratch.bucket_count[r];
                    tbl[off_base + r] = start as u16;
                    if c != 0 {
                        m |= 1u64 << bit;
                        scratch.bucket_count[r] = start as i32;
                        start += c as usize;
                    }
                }
                for q in 0..4 {
                    tbl[(j << 2) + q] = (m >> (16 * q)) as u16;
                }
            }
            tbl[off_base + n] = start as u16;
            tbl[self.hdr_words] = table_size as u16;
            tbl[self.hdr_words + 1] = data_base as u16;
        } else {
            let mut num_buckets = 0usize;
            for &c in &scratch.bucket_count[..n] {
                if c != 0 {
                    num_buckets += 1;
                }
            }
            let data_base = off_base + num_buckets + 1;
            table_size = data_base + num_entries;

            let mut start = data_base;
            let mut idx = 0usize;
            for j in 0..prefix_words {
                let mut m = 0u64;
                tbl[mask_words + j] = idx as u16;
                let lim = (n - (j << 6)).min(64);
                for bit in 0..lim {
                    let c = scratch.bucket_count[(j << 6) + bit];
                    if c != 0 {
                        m |= 1u64 << bit;
                        tbl[off_base + idx] = start as u16;
                        idx += 1;
                        scratch.bucket_count[(j << 6) + bit] = start as i32;
                        start += c as usize;
                    }
                }
                for q in 0..4 {
                    tbl[(j << 2) + q] = (m >> (16 * q)) as u16;
                }
            }
            tbl[off_base + num_buckets] = start as u16;
            tbl[self.hdr_words] = table_size as u16;
            tbl[self.hdr_words + 1] = data_base as u16;
        }

        let tbl_ptr = tbl.as_mut_ptr();
        let row3_ptr = scratch.row3_list.as_ptr();
        let row4_ptr = scratch.row4_list.as_ptr();
        let bc_ptr = scratch.bucket_count.as_mut_ptr();
        debug_assert!(table_size <= tbl.len());
        for i in 0..num_entries {
            // SAFETY: `i < num_entries <= n`, `r4 < n`, and `pos < table_size <= tbl.len()`.
            unsafe {
                let r4 = *row4_ptr.add(i) as usize;
                let pos = *bc_ptr.add(r4) as usize;
                *bc_ptr.add(r4) = (pos + 1) as i32;
                *tbl_ptr.add(pos) = *row3_ptr.add(i) as u16;
            }
        }

        let built = &tbl[..table_size];
        let hash32 = hash_table_words(built);

        let mut writer = self.writer.lock().expect("pairTable mutex poisoned");
        let pt = self.pair_table.as_slice();
        let row12 = (row1 << w) + row2;
        let mut h = (hash32 as usize) & (writer.dedupe_cap - 1);
        let result: *mut u16;
        loop {
            let v = writer.dedupe[h];
            if v == 0 {
                let dst = self.alloc_words(&mut writer, table_size, memusage);
                // SAFETY: `dst` has `table_size` writable `u16`s inside a newly allocated arena
                // slice disjoint from `built`.
                unsafe {
                    ptr::copy_nonoverlapping(built.as_ptr(), dst, table_size);
                }
                result = dst;
                writer.dedupe[h] = (row12 + 1) as i32;
                writer.dedupe_count += 1;
                if writer.dedupe_count * 2 > writer.dedupe_cap {
                    pt[row12].store(result, Ordering::Release);
                    self.grow_dedupe(&mut writer, memusage);
                }
                break;
            }
            let other = pt[(v - 1) as usize].load(Ordering::Relaxed);
            let other_slice = self.table_slice(other.cast_const());
            if other_slice.len() == table_size && other_slice == built {
                result = other;
                break;
            }
            h = (h + 1) & (writer.dedupe_cap - 1);
        }
        pt[row12].store(result, Ordering::Release);
        result.cast_const()
    }
}

#[inline]
pub fn hash_table_words(words: &[u16]) -> u32 {
    let byte_len = std::mem::size_of_val(words);
    // SAFETY: `words` is a valid slice of `u16` (no padding); reading its raw bytes is safe.
    let p = unsafe { std::slice::from_raw_parts(words.as_ptr().cast::<u8>(), byte_len) };
    qfind_pure_rs::port::qfind_hash_table_bytes(p)
}

pub struct FactoredTables {
    pub low_half_bits: usize,
    pub low_result_bits: usize,
    pub high_half_shift: usize,
    pub high_half_bits: usize,
    pub high_result_bits: usize,
    pub low_offsets_per_pair: usize,
    pub high_offsets_per_pair: usize,
    pub low_half_rows: Vec<u8>,
    pub high_half_rows: Vec<u8>,
    pub low_half_offsets: Vec<u16>,
    pub high_half_offsets: Vec<u16>,
    pub low_half_masks: Vec<u8>,
    pub high_half_masks: Vec<u8>,
}

impl FactoredTables {
    pub fn build(width: usize, rule_eval: &RuleEval, memusage: &AtomicI64) -> Self {
        let low_half_bits = (width >> 1) + 1;
        let low_result_bits = low_half_bits - 1;
        let high_half_shift = low_half_bits - 2;
        let high_half_bits = width - high_half_shift;
        let high_result_bits = width - low_result_bits;
        let low_offsets_per_pair = (4usize << low_result_bits) + 1;
        let high_offsets_per_pair = (4usize << high_result_bits) + 1;

        let (low_half_rows, low_half_offsets, low_half_masks) = Self::build_half_table(
            false,
            low_half_bits,
            low_result_bits,
            low_result_bits,
            high_half_shift,
            high_result_bits,
            rule_eval,
            memusage,
        );
        let (high_half_rows, high_half_offsets, high_half_masks) = Self::build_half_table(
            true,
            high_half_bits,
            high_result_bits,
            low_result_bits,
            high_half_shift,
            high_result_bits,
            rule_eval,
            memusage,
        );

        Self {
            low_half_bits,
            low_result_bits,
            high_half_shift,
            high_half_bits,
            high_result_bits,
            low_offsets_per_pair,
            high_offsets_per_pair,
            low_half_rows,
            high_half_rows,
            low_half_offsets,
            high_half_offsets,
            low_half_masks,
            high_half_masks,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn build_half_table(
        is_high: bool,
        half_bits: usize,
        result_bits: usize,
        low_result_bits: usize,
        high_half_shift: usize,
        high_result_bits: usize,
        rule_eval: &RuleEval,
        memusage: &AtomicI64,
    ) -> (Vec<u8>, Vec<u16>, Vec<u8>) {
        let num_pairs = 1usize << (2 * half_bits);
        let offsets_per_pair = (4usize << result_bits) + 1;
        let mut rows_out = vec![0u8; num_pairs << half_bits];
        let mut offsets_out = vec![0u16; num_pairs * offsets_per_pair];
        let mut masks_out = vec![0u8; num_pairs << result_bits];

        let added = ((num_pairs << half_bits)
            + num_pairs * offsets_per_pair * std::mem::size_of::<u16>()
            + (num_pairs << result_bits)) as i64;
        memusage.fetch_add(added, Ordering::Relaxed);

        let half_count = 1usize << half_bits;
        let half_mask = half_count - 1;
        let mut result = vec![0i32; half_count];
        let mut group_count = vec![0usize; 4usize << result_bits];

        for pair in 0..num_pairs {
            let r1 = (pair >> half_bits) as i32;
            let r2 = (pair & half_mask) as i32;
            group_count.fill(0);
            for (r3, res_slot) in result.iter_mut().enumerate().take(half_count) {
                let r4 = if !is_high {
                    rule_eval.evolve_row_low(r1, r2, r3 as i32, low_result_bits)
                } else {
                    let v = rule_eval.evolve_row_high(
                        r1 << high_half_shift,
                        r2 << high_half_shift,
                        (r3 as i32) << high_half_shift,
                        high_result_bits,
                    );
                    if v >= 0 { v >> low_result_bits } else { v }
                };
                *res_slot = r4;
                if r4 >= 0 {
                    let ov = if is_high {
                        r3 & 3
                    } else {
                        r3 >> high_half_shift
                    };
                    group_count[((r4 as usize) << 2) | ov] += 1;
                }
            }

            let pair_offs =
                &mut offsets_out[pair * offsets_per_pair..(pair + 1) * offsets_per_pair];
            let mut pos = 0usize;
            for k in 0..(4usize << result_bits) {
                pair_offs[k] = pos as u16;
                pos += group_count[k];
                group_count[k] = pair_offs[k] as usize;
            }
            pair_offs[4usize << result_bits] = pos as u16;

            let pair_rows = &mut rows_out[pair << half_bits..(pair + 1) << half_bits];
            let pair_masks = &mut masks_out[pair << result_bits..(pair + 1) << result_bits];
            for (r3, &r4) in result.iter().enumerate().take(half_count) {
                if r4 < 0 {
                    continue;
                }
                let r4u = r4 as usize;
                let ov = if is_high {
                    r3 & 3
                } else {
                    r3 >> high_half_shift
                };
                let gi = (r4u << 2) | ov;
                let wp = group_count[gi];
                group_count[gi] += 1;
                pair_rows[wp] = r3 as u8;
                pair_masks[r4u] |= 1u8 << ov;
            }
        }
        (rows_out, offsets_out, masks_out)
    }

    #[inline(always)]
    pub fn table_ref(&self, row1: usize, row2: usize) -> u32 {
        let low_mask = (1usize << self.low_half_bits) - 1;
        let low_pair = (((row1 & low_mask) << self.low_half_bits) | (row2 & low_mask)) as u32;
        let high_pair = (((row1 >> self.high_half_shift) << self.high_half_bits)
            | (row2 >> self.high_half_shift)) as u32;
        low_pair | (high_pair << 16)
    }

    #[inline(always)]
    pub fn has_row(&self, t_ref: u32, row4: usize) -> bool {
        let low_pair = (t_ref & 0xFFFF) as usize;
        let high_pair = (t_ref >> 16) as usize;
        let rm = (1usize << self.low_result_bits) - 1;
        let li = (low_pair << self.low_result_bits) | (row4 & rm);
        let hi = (high_pair << self.high_result_bits) | (row4 >> self.low_result_bits);
        debug_assert!(li < self.low_half_masks.len());
        debug_assert!(hi < self.high_half_masks.len());
        // SAFETY: `low_pair < 1 << (2 * low_half_bits)` and `high_pair < 1 << (2 * high_half_bits)`,
        // and `row4 < 1 << width`, so `li` and `hi` are within `low_half_masks` and `high_half_masks`.
        unsafe {
            (*self.low_half_masks.get_unchecked(li) & *self.high_half_masks.get_unchecked(hi)) != 0
        }
    }

    #[inline(always)]
    pub fn rows<'a>(&self, t_ref: u32, row4: usize, buf: &'a mut [u16]) -> &'a [u16] {
        let low_pair = (t_ref & 0xFFFF) as usize;
        let high_pair = (t_ref >> 16) as usize;
        let rm = (1usize << self.low_result_bits) - 1;
        let row4_low = row4 & rm;
        let row4_high = row4 >> self.low_result_bits;
        let li = (low_pair << self.low_result_bits) | row4_low;
        let hi = (high_pair << self.high_result_bits) | row4_high;
        debug_assert!(li < self.low_half_masks.len() && hi < self.high_half_masks.len());
        // SAFETY: `li` and `hi` are bounded by the allocated half-mask table sizes.
        let overlap_mask = unsafe {
            *self.low_half_masks.get_unchecked(li) & *self.high_half_masks.get_unchecked(hi)
        };
        let mut count = 0usize;
        if overlap_mask != 0 {
            let lo_base = low_pair * self.low_offsets_per_pair + (row4_low << 2);
            let hi_base = high_pair * self.high_offsets_per_pair + (row4_high << 2);
            let low_rows_base = low_pair << self.low_half_bits;
            let high_rows_base = high_pair << self.high_half_bits;
            let shift = self.high_half_shift;
            for ov in 0..4usize {
                if ((overlap_mask >> ov) & 1) == 0 {
                    continue;
                }
                // SAFETY: `lo_base + ov + 1 < low_half_offsets.len()`, `hi_base + ov + 1 < high_half_offsets.len()`,
                // and the stored offsets bound valid subranges inside `low_half_rows` and `high_half_rows`.
                let (l_slice, h_slice) = unsafe {
                    let ls = usize::from(*self.low_half_offsets.get_unchecked(lo_base + ov));
                    let le = usize::from(*self.low_half_offsets.get_unchecked(lo_base + ov + 1));
                    let hs = usize::from(*self.high_half_offsets.get_unchecked(hi_base + ov));
                    let he = usize::from(*self.high_half_offsets.get_unchecked(hi_base + ov + 1));
                    (
                        self.low_half_rows
                            .get_unchecked(low_rows_base + ls..low_rows_base + le),
                        self.high_half_rows
                            .get_unchecked(high_rows_base + hs..high_rows_base + he),
                    )
                };
                for &lr in l_slice {
                    let lr16 = u16::from(lr);
                    for &hr in h_slice {
                        buf[count] = lr16 | (u16::from(hr) << shift);
                        count += 1;
                    }
                }
            }
        }
        &buf[..count]
    }
}

/// Precomputed `(table23, row12, row13)` descriptor hoisted out of the `row11` loop in factored
/// cone lookahead (O5).
#[derive(Clone, Copy)]
pub struct FactoredInner23 {
    m23: u8,
    p23l_base: usize,
    p23h_base: usize,
    l13_shift: usize,
    h13_shift: usize,
    o23l: [u16; 5],
    o23h: [u16; 5],
}

impl FactoredTables {
    /// Precompute the `(table23, row12, row13)` invariants once outside the `row11` loop.
    /// Returns `None` if `table23` has no valid successors for `row12`.
    #[inline(always)]
    pub fn prepare_inner_23(
        &self,
        ref23: u32,
        row12: usize,
        row13: usize,
    ) -> Option<FactoredInner23> {
        let lb = self.low_half_bits;
        let hb = self.high_half_bits;
        let hs = self.high_half_shift;
        let lr = self.low_result_bits;
        let hr = self.high_result_bits;
        let rm = (1usize << lr) - 1;

        let p23l = (ref23 & 0xFFFF) as usize;
        let p23h = (ref23 >> 16) as usize;
        let r12l = row12 & rm;
        let r12h = row12 >> lr;

        let low_masks = self.low_half_masks.as_ptr();
        let high_masks = self.high_half_masks.as_ptr();
        let low_offs = self.low_half_offsets.as_ptr();
        let high_offs = self.high_half_offsets.as_ptr();

        // SAFETY: All pair and result indices are masked/shifted to their exact half-table widths
        // allocated in `build_half_table`, and each result bucket has 5 offset entries (`0..=4`).
        unsafe {
            let m23 = *low_masks.add((p23l << lr) | r12l) & *high_masks.add((p23h << hr) | r12h);
            if m23 == 0 {
                return None;
            }
            let o23l_ptr = low_offs.add(p23l * self.low_offsets_per_pair + (r12l << 2));
            let o23h_ptr = high_offs.add(p23h * self.high_offsets_per_pair + (r12h << 2));
            let o23l = [
                *o23l_ptr,
                *o23l_ptr.add(1),
                *o23l_ptr.add(2),
                *o23l_ptr.add(3),
                *o23l_ptr.add(4),
            ];
            let o23h = [
                *o23h_ptr,
                *o23h_ptr.add(1),
                *o23h_ptr.add(2),
                *o23h_ptr.add(3),
                *o23h_ptr.add(4),
            ];
            Some(FactoredInner23 {
                m23,
                p23l_base: p23l << lb,
                p23h_base: p23h << hb,
                l13_shift: (row13 & ((1usize << lb) - 1)) << lb,
                h13_shift: (row13 >> hs) << hb,
                o23l,
                o23h,
            })
        }
    }

    /// Innermost factored cone check using a hoisted [`FactoredInner23`] descriptor.
    #[inline(always)]
    pub fn factored_inner_with_23(&self, ref22: u32, row11: usize, desc: &FactoredInner23) -> bool {
        let lb = self.low_half_bits;
        let hb = self.high_half_bits;
        let lr = self.low_result_bits;
        let hr = self.high_result_bits;
        let rm = (1usize << lr) - 1;

        let p22l = (ref22 & 0xFFFF) as usize;
        let p22h = (ref22 >> 16) as usize;
        let r11l = row11 & rm;
        let r11h = row11 >> lr;

        let low_masks = self.low_half_masks.as_ptr();
        let high_masks = self.high_half_masks.as_ptr();
        let low_offs = self.low_half_offsets.as_ptr();
        let high_offs = self.high_half_offsets.as_ptr();
        let low_rows = self.low_half_rows.as_ptr();
        let high_rows = self.high_half_rows.as_ptr();

        // SAFETY: All pair, offset, row, and mask indices are bounded by `build_half_table`'s
        // allocations; `u` and `v` are bit indices in `0..4` from 4-bit overlap masks.
        unsafe {
            let m22 = *low_masks.add((p22l << lr) | r11l) & *high_masks.add((p22h << hr) | r11h);
            if m22 == 0 {
                return false;
            }

            let o22l = low_offs.add(p22l * self.low_offsets_per_pair + (r11l << 2));
            let o22h = high_offs.add(p22h * self.high_offsets_per_pair + (r11h << 2));
            let e22l = low_rows.add(p22l << lb);
            let e22h = high_rows.add(p22h << hb);
            let e23l = low_rows.add(desc.p23l_base);
            let e23h = high_rows.add(desc.p23h_base);

            let mut mu = desc.m23;
            while mu != 0 {
                let u = mu.trailing_zeros() as usize;
                mu &= mu - 1;
                let s23l = usize::from(*desc.o23l.get_unchecked(u));
                let t23l = usize::from(*desc.o23l.get_unchecked(u + 1));
                let s23h = usize::from(*desc.o23h.get_unchecked(u));
                let t23h = usize::from(*desc.o23h.get_unchecked(u + 1));

                let mut mv = m22;
                while mv != 0 {
                    let v = mv.trailing_zeros() as usize;
                    mv &= mv - 1;
                    let s22l = usize::from(*o22l.add(v));
                    let t22l = usize::from(*o22l.add(v + 1));
                    let mut a_l = 0u8;
                    for i23 in s23l..t23l {
                        let r23 = usize::from(*e23l.add(i23));
                        let mk = low_masks.add((desc.l13_shift | r23) << lr);
                        for i22 in s22l..t22l {
                            a_l |= *mk.add(usize::from(*e22l.add(i22)) & rm);
                        }
                    }
                    if a_l == 0 {
                        continue;
                    }
                    let s22h = usize::from(*o22h.add(v));
                    let t22h = usize::from(*o22h.add(v + 1));
                    let mut a_h = 0u8;
                    for i23 in s23h..t23h {
                        let r23 = usize::from(*e23h.add(i23));
                        let mk = high_masks.add((desc.h13_shift | r23) << hr);
                        for i22 in s22h..t22h {
                            a_h |= *mk.add(usize::from(*e22h.add(i22)) >> 1);
                        }
                    }
                    if (a_l & a_h) != 0 {
                        return true;
                    }
                }
            }
        }
        false
    }

    #[inline(always)]
    pub fn table_ref_w<const W: usize>(&self, row1: usize, row2: usize) -> u32 {
        let lb = fac_low_half_bits(W);
        let hb = fac_high_half_bits(W);
        let hs = fac_high_half_shift(W);
        let low_mask = (1usize << lb) - 1;
        let low_pair = (((row1 & low_mask) << lb) | (row2 & low_mask)) as u32;
        let high_pair = (((row1 >> hs) << hb) | (row2 >> hs)) as u32;
        low_pair | (high_pair << 16)
    }

    #[inline(always)]
    pub fn has_row_w<const W: usize>(&self, t_ref: u32, row4: usize) -> bool {
        let lr = fac_low_result_bits(W);
        let hr = fac_high_result_bits(W);
        let rm = (1usize << lr) - 1;
        let low_pair = (t_ref & 0xFFFF) as usize;
        let high_pair = (t_ref >> 16) as usize;
        let li = (low_pair << lr) | (row4 & rm);
        let hi = (high_pair << hr) | (row4 >> lr);
        debug_assert!(li < self.low_half_masks.len() && hi < self.high_half_masks.len());
        // SAFETY: `li` and `hi` are bounded by the half-mask table sizes for width `W`.
        unsafe {
            (*self.low_half_masks.get_unchecked(li) & *self.high_half_masks.get_unchecked(hi)) != 0
        }
    }

    #[inline(always)]
    pub fn rows_w<'a, const W: usize>(
        &self,
        t_ref: u32,
        row4: usize,
        buf: &'a mut [u16],
    ) -> &'a [u16] {
        let lb = fac_low_half_bits(W);
        let hb = fac_high_half_bits(W);
        let hs = fac_high_half_shift(W);
        let lr = fac_low_result_bits(W);
        let hr = fac_high_result_bits(W);
        let low_opp = fac_low_offsets_per_pair(W);
        let high_opp = fac_high_offsets_per_pair(W);
        let rm = (1usize << lr) - 1;

        let low_pair = (t_ref & 0xFFFF) as usize;
        let high_pair = (t_ref >> 16) as usize;
        let row4_low = row4 & rm;
        let row4_high = row4 >> lr;
        let li = (low_pair << lr) | row4_low;
        let hi = (high_pair << hr) | row4_high;
        debug_assert!(li < self.low_half_masks.len() && hi < self.high_half_masks.len());
        // SAFETY: `li` and `hi` are bounded by the allocated half-mask table sizes.
        let mut overlap_mask = unsafe {
            *self.low_half_masks.get_unchecked(li) & *self.high_half_masks.get_unchecked(hi)
        };
        let mut count = 0usize;
        if overlap_mask != 0 {
            let lo_base = low_pair * low_opp + (row4_low << 2);
            let hi_base = high_pair * high_opp + (row4_high << 2);
            let low_rows_base = low_pair << lb;
            let high_rows_base = high_pair << hb;
            while overlap_mask != 0 {
                let ov = overlap_mask.trailing_zeros() as usize;
                overlap_mask &= overlap_mask - 1;
                // SAFETY: `lo_base + ov + 1 < low_half_offsets.len()`, `hi_base + ov + 1 < high_half_offsets.len()`,
                // and stored offsets bound valid subranges inside `low_half_rows` and `high_half_rows`.
                let (l_slice, h_slice) = unsafe {
                    let ls = usize::from(*self.low_half_offsets.get_unchecked(lo_base + ov));
                    let le = usize::from(*self.low_half_offsets.get_unchecked(lo_base + ov + 1));
                    let hs_i = usize::from(*self.high_half_offsets.get_unchecked(hi_base + ov));
                    let he_i = usize::from(*self.high_half_offsets.get_unchecked(hi_base + ov + 1));
                    (
                        self.low_half_rows
                            .get_unchecked(low_rows_base + ls..low_rows_base + le),
                        self.high_half_rows
                            .get_unchecked(high_rows_base + hs_i..high_rows_base + he_i),
                    )
                };
                for &lr_b in l_slice {
                    let lr16 = u16::from(lr_b);
                    for &hr_b in h_slice {
                        debug_assert!(count < buf.len());
                        // SAFETY: Total valid predecessors for `row4` never exceeds `1 << W <= buf.len()`.
                        unsafe {
                            *buf.get_unchecked_mut(count) = lr16 | (u16::from(hr_b) << hs);
                        }
                        count += 1;
                    }
                }
            }
        }
        &buf[..count]
    }

    #[inline(always)]
    pub fn prepare_inner_23_w<const W: usize>(
        &self,
        ref23: u32,
        row12: usize,
        row13: usize,
    ) -> Option<FactoredInner23> {
        let lb = fac_low_half_bits(W);
        let hb = fac_high_half_bits(W);
        let hs = fac_high_half_shift(W);
        let lr = fac_low_result_bits(W);
        let hr = fac_high_result_bits(W);
        let low_opp = fac_low_offsets_per_pair(W);
        let high_opp = fac_high_offsets_per_pair(W);
        let rm = (1usize << lr) - 1;

        let p23l = (ref23 & 0xFFFF) as usize;
        let p23h = (ref23 >> 16) as usize;
        let r12l = row12 & rm;
        let r12h = row12 >> lr;

        let low_masks = self.low_half_masks.as_ptr();
        let high_masks = self.high_half_masks.as_ptr();
        let low_offs = self.low_half_offsets.as_ptr();
        let high_offs = self.high_half_offsets.as_ptr();

        // SAFETY: All pair and result indices are masked/shifted to their exact half-table widths
        // allocated in `build_half_table`, and each result bucket has 5 offset entries (`0..=4`).
        unsafe {
            let m23 = *low_masks.add((p23l << lr) | r12l) & *high_masks.add((p23h << hr) | r12h);
            if m23 == 0 {
                return None;
            }
            let o23l_ptr = low_offs.add(p23l * low_opp + (r12l << 2));
            let o23h_ptr = high_offs.add(p23h * high_opp + (r12h << 2));
            let o23l = [
                *o23l_ptr,
                *o23l_ptr.add(1),
                *o23l_ptr.add(2),
                *o23l_ptr.add(3),
                *o23l_ptr.add(4),
            ];
            let o23h = [
                *o23h_ptr,
                *o23h_ptr.add(1),
                *o23h_ptr.add(2),
                *o23h_ptr.add(3),
                *o23h_ptr.add(4),
            ];
            Some(FactoredInner23 {
                m23,
                p23l_base: p23l << lb,
                p23h_base: p23h << hb,
                l13_shift: (row13 & ((1usize << lb) - 1)) << lb,
                h13_shift: (row13 >> hs) << hb,
                o23l,
                o23h,
            })
        }
    }

    #[inline(always)]
    pub fn factored_inner_with_23_w<const W: usize>(
        &self,
        ref22: u32,
        row11: usize,
        desc: &FactoredInner23,
    ) -> bool {
        let lb = fac_low_half_bits(W);
        let hb = fac_high_half_bits(W);
        let lr = fac_low_result_bits(W);
        let hr = fac_high_result_bits(W);
        let low_opp = fac_low_offsets_per_pair(W);
        let high_opp = fac_high_offsets_per_pair(W);
        let rm = (1usize << lr) - 1;

        let p22l = (ref22 & 0xFFFF) as usize;
        let p22h = (ref22 >> 16) as usize;
        let r11l = row11 & rm;
        let r11h = row11 >> lr;

        let low_masks = self.low_half_masks.as_ptr();
        let high_masks = self.high_half_masks.as_ptr();
        let low_offs = self.low_half_offsets.as_ptr();
        let high_offs = self.high_half_offsets.as_ptr();
        let low_rows = self.low_half_rows.as_ptr();
        let high_rows = self.high_half_rows.as_ptr();

        // SAFETY: All pair, offset, row, and mask indices are bounded by `build_half_table`'s
        // allocations; `u` and `v` are bit indices in `0..4` from 4-bit overlap masks.
        unsafe {
            let m22 = *low_masks.add((p22l << lr) | r11l) & *high_masks.add((p22h << hr) | r11h);
            if m22 == 0 {
                return false;
            }

            let o22l = low_offs.add(p22l * low_opp + (r11l << 2));
            let o22h = high_offs.add(p22h * high_opp + (r11h << 2));
            let e22l = low_rows.add(p22l << lb);
            let e22h = high_rows.add(p22h << hb);
            let e23l = low_rows.add(desc.p23l_base);
            let e23h = high_rows.add(desc.p23h_base);

            let mut mu = desc.m23;
            while mu != 0 {
                let u = mu.trailing_zeros() as usize;
                mu &= mu - 1;
                let s23l = usize::from(*desc.o23l.get_unchecked(u));
                let t23l = usize::from(*desc.o23l.get_unchecked(u + 1));
                let s23h = usize::from(*desc.o23h.get_unchecked(u));
                let t23h = usize::from(*desc.o23h.get_unchecked(u + 1));

                let mut mv = m22;
                while mv != 0 {
                    let v = mv.trailing_zeros() as usize;
                    mv &= mv - 1;
                    let s22l = usize::from(*o22l.add(v));
                    let t22l = usize::from(*o22l.add(v + 1));
                    let mut a_l = 0u8;
                    for i23 in s23l..t23l {
                        let r23 = usize::from(*e23l.add(i23));
                        let mk = low_masks.add((desc.l13_shift | r23) << lr);
                        for i22 in s22l..t22l {
                            a_l |= *mk.add(usize::from(*e22l.add(i22)) & rm);
                        }
                    }
                    if a_l == 0 {
                        continue;
                    }
                    let s22h = usize::from(*o22h.add(v));
                    let t22h = usize::from(*o22h.add(v + 1));
                    let mut a_h = 0u8;
                    for i23 in s23h..t23h {
                        let r23 = usize::from(*e23h.add(i23));
                        let mk = high_masks.add((desc.h13_shift | r23) << hr);
                        for i22 in s22h..t22h {
                            a_h |= *mk.add(usize::from(*e22h.add(i22)) >> 1);
                        }
                    }
                    if (a_l & a_h) != 0 {
                        return true;
                    }
                }
            }
        }
        false
    }
}

pub struct Tables {
    pub width: usize,
    pub decode_cap: usize,
    pub hdr_words: usize,
    pub use_factored: bool,
    pub rule_eval: RuleEval,
    pub flip_row: Vec<u16>,
    pub causes_birth: Vec<u8>,
    pub row_order: Vec<u16>,
    pub pair: Option<PairTables>,
    pub factored: Option<FactoredTables>,
}

impl Tables {
    pub fn build(
        width: usize,
        params: &[i32],
        rule_eval: RuleEval,
        use_factored: bool,
        use_split_lookahead: i32,
        mem_limit_bytes: i64,
        memusage: &AtomicI64,
    ) -> Self {
        let n = 1usize << width;
        let decode_cap = n + 8;
        let hdr_words = pair_hdr_words(width);

        let flip_row = make_flip(width);
        let mut causes_birth = vec![0u8; n];
        for (j, slot) in causes_birth.iter_mut().enumerate() {
            *slot = u8::from(rule_eval.evolve_row(j as i32, 0, 0) != 0);
        }

        let mut row_order_weight = vec![0u32; n];
        if params[P_REORDER] == 1 {
            rule_eval.gen_stat_counts(&mut row_order_weight);
        } else if params[P_REORDER] == 2 {
            for i in 1..n {
                row_order_weight[i] = 1 + row_order_weight[i & (i - 1)];
            }
        }
        row_order_weight[0] = u32::MAX;
        let mut row_order: Vec<u16> = (0..n).map(|i| (n - 1 - i) as u16).collect();
        if params[P_REORDER] != 0 {
            sort_rows(&mut row_order, &row_order_weight);
        }

        let pair = if !use_factored {
            Some(PairTables::new(
                width,
                params[P_MEMLIMIT],
                mem_limit_bytes,
                memusage,
            ))
        } else {
            None
        };

        let factored = if use_factored || use_split_lookahead != 0 {
            Some(FactoredTables::build(width, &rule_eval, memusage))
        } else {
            None
        };

        if let Some(ref pt) = pair {
            let mut scratch = BuildScratch::new(width, hdr_words);
            for row2 in 0..n {
                pt.build_table(0, row2, &rule_eval, &row_order, &mut scratch, memusage);
            }
        }

        Self {
            width,
            decode_cap,
            hdr_words,
            use_factored,
            rule_eval,
            flip_row,
            causes_birth,
            row_order,
            pair,
            factored,
        }
    }

    #[inline(always)]
    pub fn fill_successors(
        &self,
        row1: usize,
        row2: usize,
        row3: usize,
        buf: &mut [u16],
        scratch: &mut BuildScratch,
        memusage: &AtomicI64,
    ) -> usize {
        if self.use_factored {
            let fac = self.factored.as_ref().expect("factored tables built");
            let t = fac.table_ref(row1, row2);
            fac.rows(t, row3, buf).len()
        } else {
            let pt = self.pair.as_ref().expect("pair tables built");
            let t = pt.table_for(
                row1,
                row2,
                &self.rule_eval,
                &self.row_order,
                scratch,
                memusage,
            );
            let slice = pt.bucket_entries(t, row3);
            let n = slice.len();
            buf[..n].copy_from_slice(slice);
            n
        }
    }

    #[inline(always)]
    pub fn fill_successors_with_id(
        &self,
        row1: usize,
        row2: usize,
        row3: usize,
        buf: &mut [u16],
        scratch: &mut BuildScratch,
        memusage: &AtomicI64,
    ) -> (usize, u64) {
        if self.use_factored {
            let fac = self.factored.as_ref().expect("factored tables built");
            let t = fac.table_ref(row1, row2);
            let id = ((u64::from(t) << 16) | (row3 as u64)) + 1;
            let len = fac.rows(t, row3, buf).len();
            (len, id)
        } else {
            let pt = self.pair.as_ref().expect("pair tables built");
            let ptr = pt.table_for(
                row1,
                row2,
                &self.rule_eval,
                &self.row_order,
                scratch,
                memusage,
            );
            let (start, len) = pt.bucket_find(ptr, row3);
            let id = ((ptr as usize as u64) << 16) | (start as u64);
            if len != 0 {
                let t = pt.table_slice(ptr);
                buf[..len].copy_from_slice(&t[start..start + len]);
            }
            (len, id)
        }
    }
}
