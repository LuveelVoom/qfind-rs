# qfind-rs Wave 2 Performance Optimizations

*   **Author:** NNlk05
*   **Status:** Draft
*   **Date:** 2026-12-11

--------------------------------------------------------------------------------

## Overview

`qfind` is an exhaustive cellular-automaton spaceship searcher parameterized by velocity `c/N` (displacement per period) and search width `w` (active columns per row). A file-by-file audit of all 16 Rust source files in `rust/app/src/` and `rust/qfind-pure-rs/src/` identified remaining bottlenecks after Wave 1 (O1–O11). On 5-round interleaved medians against `current/qfind -DINNER_SPLIT`, Wave 1 leads C across all four benchmarked search classes and overall geometric mean:

*   **Priority (a) (`< c/6`, `w = 10–12`):** `0.823x` (−17.7%)
*   **Priority (b) (`>= c/6`, `w = 5–8`):** `0.942x` (−5.8%), though three multi-threaded runs still trail C: `c/4 w7` (`+2.3%`), `c/5 w8` (`+3.5%`), and `c/6 w7` (`+1.2%`)
*   **Priority (c) (`< c/6`, `w = 4–7`):** `0.853x` (−14.7%)
*   **Priority (d) (`>= c/6`, `w = 10–12`):** `0.700x` (−30.0%)

This design defines seven Wave 2 optimization tracks (O12–O18) targeting hot execution paths in `sys.rs`, `tables.rs`, `lookahead.rs`, `search.rs`, `queue.rs`, `params.rs`, and `rust/qfind-pure-rs/src/port.rs`, plus cold-path housekeeping:

*   **O12 (`sys.rs`, `tables.rs`, `lookahead.rs`):** Shared 2 MiB-aligned `MADV_HUGEPAGE` allocation helper (`AlignedMmap`) and shared `CachePadded<T>` wrapper for `PairTables`, `FactoredTables`, and `SplitCache`, with post-hugepage A/B evaluation of wider `split_cache_bits` (`23`/`24`) at `w = 13–14` in Phase 5.
*   **O13 (`tables.rs`, `lookahead.rs`, `mod.rs`):** Pre-unioned `M_l[u]` / `M_h[u]` masks and `m22` passthrough in factored cone lookahead, `u8` factored half-offsets (used by both Factored `W = 10` and Split `W >= 11` modes), and split-mode SIMD / `SplitCache` hot-loop cleanup.
*   **O14 (`lookahead.rs`, `tables.rs`, `search.rs`, `mod.rs`):** Level-cached `U33[i12]` bitset union and `mask22` intersection for `W <= 9` pair lookahead, `u8` `PairTables` (flat `u8` at `W <= 7`, compressed `u8` at `W = 8`), prebuilt `W <= 7` tables without `Ordering::Acquire` (`ldar`), and false-sharing padding + `(hash32, row12 + 1)` dedupe entries.
*   **O15 (`search.rs`, `lookahead.rs`):** Targeted `forget_level(start_row)` instead of `forget_all()`, wall-time-bounded `PersistentPool` user-space spinning with padded `PoolShared`, packed atomic `(active_workers, any_passed)` draining + single `stop_flag` load in `deepen()`, index-based 4 B `DfsFrame`, `active_ext_idx` write guard, and `longest` threshold caching.
*   **O16 (`queue.rs`, `search.rs`, `dump.rs`, `params.rs`):** Incremental `O(1)` `seen_hash_index` + `path_rows`-backed `is_visited`, `O(1)` tracked `queue_depth`, checking `pre_res` before `is_visited` in `process()`, 128 B-padded `pre_res` strides in `bfs_precompute`, flag-gated `--flat-parents` queue layout with `.dmp` re-indexing, and `-h 18` (`HASHBITS`) A/B evaluation.
*   **O17 (`qfind-pure-rs/src/port.rs`):** `#[inline(always)]` on `qfind_split_cache_slot` while keeping `#![forbid(unsafe_code)]` and strict C-port scope in `qfind-pure-rs`.
*   **O18 (`dump.rs`, `mod.rs`, `rule.rs`):** Cold-path housekeeping (streaming `BufReader` dump load and in-memory `split_state`, removing redundant startup `reset_hash()`, fixing `-c 0` `cache_mem` accounting, batched `evolve_row` table construction, and stable `O(N log N)` `sort_rows`).

## The Problem

1.  **High-Width Memory, TLB, and Inner-Loop Bottlenecks (Priorities a & d):**
    *   `SplitCacheTable` (`1,152 MiB` at `SPLIT_CACHE_BITS = 22`) uses plain `mmap` with 4 KiB pages (294,912 pages) and no `madvise(MADV_HUGEPAGE)`, which is expected to cause heavy dTLB miss pressure on random hash probes. `FactoredTables` (`14–176 MiB` at `w = 12–14`) also allocates with plain `Vec` (4 KiB pages).
    *   `FactoredTables::{low_half_offsets, high_half_offsets}` use `Vec<u16>`, consuming 72% of `FactoredTables` memory even though all offsets fit in `u8` (`0..=128` directly for `w <= 12`, and guarded `1..=256` wrap decode for `w = 13–14`).
    *   `factored_inner_with_23_w` runs an `O(|s23..t23| × |s22..t22|)` nested loop of random mask loads across every `r11` in `keep11` instead of pre-unioning the invariant `row23` masks once in `prepare_inner_23_w` and exiting on the first non-zero high-half match, and it reloads `m22` that was already computed while building `keep11`.
    *   `look_ahead_split_inner_w` hits `OnceLock` and makes non-inlined AVX2 calls (`vzeroupper` per 1024-bit op on `x86_64`), copies 128 B to the stack on `long_slice` just to compute a 1-bit intersection, copies 1,024 B into `SplitLevel`, and zeroes 512 B in `split_half_set_w` on cache misses.

2.  **Multi-Threaded Narrow Searches Trailing C (`c/4 w7`, `c/5 w8`, `c/6 w7`, Priority b & c):**
    *   `PersistentPool` in `search.rs` spins only `2048` iterations (~2–30 µs depending on CPU) before parking in `Condvar::wait()`. Between 50–300 µs main-thread `process()` batches, worker threads sleep in the kernel and serialize on futex/mutex wakeups, whereas C's `libgomp` spins ~1–5 ms in user space. `PoolShared` also puts `generation`, `done`, `parked`, `shutdown`, and `job` on one cache line.
    *   `depth_first_core` calls `worker.forget_all()` on every queue node (dirtying `>= 14 KiB` of `la_levels` and `>= 70 KiB` of `split_levels` even when failing at `start_row`), executes `remaining_items.fetch_sub(1)` per node, co-locates `cursor`, `remaining_items`, `force_exit`, and `passed` in one stack cache line, reads 3 atomics (`force_exit`, `remaining_items`, `passed`) plus `longest` on every DFS step, writes `active_ext_idx[active_idx] = 0` unconditionally even when already `0`, and stores active DFS cursors across three `DfsScratch` vectors (40 B/level).
    *   `look_ahead_fast_pair_w` re-walks `(i13, r23, l22, r22)` on every sibling candidate even though `table33` masks do not depend on `cand`. `PairTables` uses `u16` data and offsets for `W <= 8` (doubling memory footprint at `W = 8` and forcing popcnt `bucket_rank_w` at `W = 7`), and `table_for_w` executes `Ordering::Acquire` (`ldar` on `aarch64`) for `W <= 7`.

3.  **Single-Threaded BFS Serial Bottlenecks (`queue.rs` & `search.rs::process`):**
    *   `Queue::seen_hash_index` walks `2 * period` ancestors for every candidate even though `the_node`'s `path_rows` are already on the stack.
    *   `Queue::current_depth()` chases `O(depth)` parent pointers back to root `0` on every enqueued BFS node.
    *   `process()` calls the expensive `is_visited()` hash/ancestor check before testing the single-byte `pre_res[off + i] != 0` flag, skipping short-circuit opportunities for the majority of pruned candidates.

## Goals

All performance targets are measured as 5-round interleaved medians against `current/qfind -DINNER_SPLIT` via `./tools/bench_classes.sh --rounds 5 --class all`, with `w = 13–14` verified via RSS and `la-verify` smoke runs:

*   **Priority (a) (`< c/6`, `w = 10–12` benchmarked; `w = 13–14` smoke-verified):** Improve class geometric mean from `0.823x` (−17.7%) to `<= 0.72x` (−28% or better), speeding up both factored (`w = 10`) and split (`w = 11–14`) searches.
*   **Priority (b) (`>= c/6`, `w = 5–8`):** Eliminate all remaining negative gaps vs C so `c/4 w7`, `c/5 w8`, and `c/6 w7` each run below `1.00x`, and improve class geometric mean from `0.942x` to `<= 0.85x`.
*   **Priority (c) (`< c/6`, `w = 4–7`):** Improve class geometric mean from `0.853x` (−14.7%) to `<= 0.75x` (−25% or better).
*   **Priority (d) (`>= c/6`, `w = 10–12` benchmarked; `w = 13–14` smoke-verified):** Maintain or improve upon `0.700x` (−30.0%).
*   **Exhaustiveness & Parity:** 0 mismatches across `--features la-verify` differential oracle checks and 341/341 pass on `rust-anything app replay`.
*   **Portability, Memory, and Code Quality:** Single binary for `aarch64` Linux, `x86_64` Linux, and Apple Silicon macOS; peak RSS `< 10 GiB`; full `.dmp` format compatibility; `#![forbid(unsafe_code)]` preserved in `rust/qfind-pure-rs`; `cargo fmt --check`, `cargo test`, and `cargo clippy --all-targets --all-features -- -D warnings` pass with zero warnings on both crates.

## Non-Goals

*   Modifying `current/qfind.c`, `current/common.h`, or any reference directory.
*   Introducing non-exhaustive heuristics, approximate pruning, or early ship-skipping optimizations.
*   Changing the `.dmp` file format or removing CLI/runtime options.
*   Allowing `unsafe` code inside `rust/qfind-pure-rs`.
*   Micro-optimizing zero-impact glue modules (`rle.rs`, `units/*`, `cli.rs`, `main.rs`, `qfind-pure-rs/src/lib.rs`).

## Open Questions & Decision Status

*   **Question 1 (`Queue` storage layout at `w = 13–14`) — Decided (A/B in Phase 5):** Make `parents: Vec<u32>` selectable via the long-only CLI flag `--flat-parents` (keeping `rows + base` as default initially), implement bidirectional `.dmp` re-indexing in `dump.rs`, and benchmark both layouts across all 4 classes plus `w = 13–14` smoke runs before deciding whether to flip the default.
*   **Question 2 (Default `HASHBITS`: `15` vs `18`) — Decided (A/B in Phase 5):** Benchmark `-h 18` against the default `-h 15` across all 4 classes and replay tests using the existing `-h` / `--hash-bits` flag before deciding whether to change the default.
*   **Question 3 (Cold-path housekeeping scope) — Decided:** Included as Track O18 (`dump.rs`, `mod.rs`, `rule.rs`). `clap`/`cli.rs` removal is excluded because `units/*` imports `clap::ArgMatches`.
*   **Question 4 (`split_cache_bits` auto-scaling at `w = 13–14`) — Deferred to Phase 5 A/B:** Keep `SPLIT_CACHE_BITS = 22` as default in Phase 1 (Wave 1 measured `bits = 23` slower at `w = 13` without hugepages: `5.56 s` vs `5.42 s`), then A/B test `--split-cache-bits 23` and `24` post-hugepages in Phase 5 before deciding on auto-scaling.

## Technical Plan (Architecture)

### Lookahead Notation & Mode Map

*   **Lookahead Modes by Width (`W`):**
    *   `W <= 9`: **Pair Mode** (`PairTables`, `look_ahead_fast_pair_w` for `t != p`, `look_ahead_c3_pair_w` for `t == p`). `W <= 7` uses prebuilt flat `u8` tables; `W = 8` uses compressed `u8`; `W = 9` uses compressed `u16`.
    *   `W = 10`: **Factored Mode** (`FactoredTables`, cone-based half-row lookup via `prepare_inner_23_w` and `factored_inner_with_23_w`).
    *   `W >= 11`: **Split Mode** (`SplitCache` + `FactoredTables` for half-row lookup tables; `look_ahead_split_inner_w` and `split_half_set_w`).
*   **Cone/Row Notation:** `row11`..`row33` index the 3×3 neighborhood rows of a lookahead cone (`row11`/`row12`/`row13` are the top generation triple; `row22`/`row23` are the middle generation; `row33` is the bottom generation). `l12`/`l13` (`list12`/`list13`) are valid middle/top continuation lists; `m22` is the 4-bit overlap mask for a `row22` half-row match; `t` and `p` are the phase-table offset and period (`t == p` for `c/3`-like periods).
*   **Queue & Runtime Concepts:** `ext_index` maps queue indices to saved DFS extension rows (`ext_rows`); `P_MEMLIMIT` is the user memory cap (`-1` = unlimited); `rephase` advances the BFS frontier by one phase; `do_compact_part2` compacts live BFS nodes when the queue fills; `-c` sets per-worker lookahead cache size (0 = disabled); `-q` sets queue size bits.

### Execution & Data-Flow Architecture

```text
+------------------------------------------------------------------------------+
| Main Thread: startup (mod.rs, params.rs, rule.rs) + BFS process() (search.rs)|
| - Prebuilds W <= 7 PairTables (O14) and SplitCache when split mode (O13)     |
| - O16: O(1) queue_depth; incremental O(1) seen_hash_index; path_rows visited |
| - O16: checks pre_res[off + i] != 0 BEFORE is_visited(); flag-gated          |
|        --flat-parents Queue layout; -h 18 (HASHBITS) benchmark in Phase 5    |
+---------------------------------------+--------------------------------------+
                                        |
          Padded PoolShared (128 B sections) + ~1 ms wall-time spin ceiling
          PersistentPool::run() (O15)
                                        |
         +------------------------------+------------------------------+
         v                                                             v
+-----------------------------------+   +--------------------------------------+
| bfs_precompute_worker (search.rs) |   | deepen() / depth_first_core (O15)    |
| - 128 B-padded pre_res stride     |   | - CachePadded cursor / stop_flag /   |
| - Unchecked pre_res writes        |   |   packed (active_workers, any_passed)|
+----------------+------------------+   | - forget_level(start_row) only       |
                 |                      | - Index-based DfsFrame (4 B/level)   |
                 |                      | - Guarded ext_index write; cached    |
                 |                      |   longest_row_thresh                 |
                 |                      +------------------+-------------------+
                 |                                         |
                 +--------------------+--------------------+
                                      v
      +---------------------------------------------------------------+
      |           Const-W Lookahead Kernels (lookahead.rs)            |
      +-----------------------+-----------------------+---------------+
      | W <= 9: Pair Mode     | W = 10: Factored Mode | W >= 11: Split|
      | (O14)                 | (O13)                 | (O13, O17)    |
      | - Incremental U33[i12]| - Pre-unioned M_l/M_h | - Hoisted AVX2|
      |   bitset + mask22     |   in prepare_inner_23 | - Fused lookup|
      | - Prebuilt W<=7 table | - keep11 m22 pass-    |   + intersects|
      |   (non-atomic load)   |   through; bit-15 dead| - ~144 B      |
      | - Flat u8 (W<=7) /    |   i12 skip            |   SplitLevel  |
      |   packed u8 (W=8)     | - u8 half_offsets     | - Inline slot |
      +-----------+-----------+-----------+-----------+-------+-------+
                  |                       |                   |
                  +-----------------------+-------------------+
                                          v
      +---------------------------------------------------------------+
      |   Unified AlignedMmap & CachePadded<T> (sys.rs, O12)          |
      |   - Linux: 2 MiB-aligned mmap + MADV_HUGEPAGE (>= 2 MiB)      |
      |   - macOS: demand-zeroed mmap                                 |
      |   - Shared by PairTables, FactoredTables, and SplitCache      |
      +---------------------------------------------------------------+
```

### Track O12: Unified `AlignedMmap` Hugepages & Shared `CachePadded<T>`

*   **`AlignedMmap` & `CachePadded<T>` (`rust/app/src/qfind/sys.rs`):**
    *   Extract the 2 MiB-aligned anonymous `mmap` + `MADV_HUGEPAGE` allocator currently private to `PairTables` (`tables.rs:454-495`) into a reusable `AlignedMmap` wrapper in `sys.rs`.
    *   Lock the allocation representation to `(raw_ptr, raw_len, aligned_ptr, len)`: on Linux for `len >= 2 MiB`, over-allocate by `2 MiB`, align `aligned_ptr` up to a 2 MiB boundary, and call `madvise(aligned_ptr, len, MADV_HUGEPAGE)` (falling back to 4 KiB pages if `madvise` fails). On macOS, allocate demand-zeroed anonymous `mmap`. `Drop` unconditionally calls `munmap(raw_ptr, raw_len)`.
    *   Define one shared `#[repr(align(128))] pub struct CachePadded<T>(pub T)` in `sys.rs` and reuse it across `tables.rs` and `search.rs`.
    *   Adopt `AlignedMmap` for:
        1.  `PairTables` arena (replaces duplicate mmap code in `tables.rs`).
        2.  `SplitCacheTable` (`lookahead.rs:337-371`, 1,152 MiB at 22 bits; reduces ~295k 4 KiB pages to ~576 2 MiB pages).
        3.  `FactoredTables` flat buffers (`tables.rs:834-836`, 14–176 MiB at `w = 12–14`).
*   **`split_cache_bits` Default Policy:**
    *   Keep `SPLIT_CACHE_BITS = 22` as default in Phase 1 (Wave 1 measured `bits = 23` slower at `w = 13` without hugepages). In Phase 5, A/B test `--split-cache-bits 23` and `24` at `w = 13–14` with hugepages enabled; only add width-adaptive auto-scaling in `Config` (`params.rs`) if post-hugepage measurements show a net win, treating `P_MEMLIMIT == -1` as unlimited and clamping total estimated RSS `< min(P_MEMLIMIT, 10 GiB)`.

### Track O13: Factored Cone & Split Lookahead Optimizations

*   **`u8` Factored Half-Offsets (`tables.rs`, `lookahead.rs`):**
    *   Note: `FactoredTables` powers both Factored mode (`W = 10`) and Split mode (`W >= 11`, which reads half-row lookup tables from `FactoredTables`).
    *   Shrink `FactoredTables::{low_half_offsets, high_half_offsets}` from `u16` to `u8` (cutting total `FactoredTables` footprint by 36%: 22 MiB -> 14 MiB at `w = 12`, 176 MiB -> 112 MiB at `w = 14`), and shrink `FactoredInner23::{o23l, o23h}` from `[u16; 5]` to `[u8; 5]`.
    *   **Wrap-decode invariant & required guards:** For `w <= 12`, max group size is `<= 128`, so `u8` stores exact offsets `0..=128`. For `w = 13–14`, max group size is `256` (wrapping `256` to `0` in `u8`). Decoding `0 -> 256` via `((usize::from(e).wrapping_sub(1)) & 255) + 1` is **only valid when the group is known non-empty**. All three currently unguarded call sites in `lookahead.rs` (`half_bucket`, `split_half_set`, `split_half_set_w`) must guard on `half_masks[(pair << res_bits) | res] != 0` (or iterate only set overlap mask bits) before wrap-decoding.
*   **Pre-Unioned `M_l[u]` / `M_h[u]` Masks (`tables.rs`):**
    *   In `prepare_inner_23_w`, pre-union the `row23`-side masks over `s23..t23` into two stack arrays `m_l` and `m_h` (32 B each for `w = 10`, 64 B for `w = 12`, L1-resident).
    *   Fast paths: zero-copy pointer into the table row when `t23 - s23 == 1`; compute `m_h` lazily only after low-half overlap `a_l != 0`; break early in the low-half scan when `a_l == 0x0F`; return `true` immediately on the first non-zero high-half intersection.
*   **`keep11` `m22` Passthrough & Dead-`i12` Marking (`lookahead.rs`):**
    *   Pass the `m22` mask computed while building `keep11` into `factored_inner_with_23_m22_w`, removing 2 redundant table loads and the dead `m22 == 0` branch per `(i13, r11)`.
    *   Remove the redundant `has_row_w(table11, cand)` pre-check before `rows_w` (which already returns an empty slice), and skip fetching `tc` and `list13` when `l12.is_empty()`.
    *   When an `i12` entry has no valid `i13` continuation, tag it with free bit 15 (`0x8000`, unused for all `W <= 14`) in `list12` so subsequent sibling candidates skip it with a single sign/bit check.
*   **Split-Mode SIMD, `SplitCache`, and `SplitLevel` Cleanup (`lookahead.rs`, `mod.rs`):**
    *   **Hoisted AVX2 dispatch:** On `x86_64`, dispatch `#[target_feature(enable = "avx2")]` once at the top of `look_ahead_split_inner_w` (outside the main candidate loop), eliminating per-op `OnceLock` checks, non-inlined calls, and `vzeroupper` penalties.
    *   **Fused `lookup_and_intersects_w`:** Read the `long_slice` bitset and evaluate `(long_word & short_word) != 0` inside the seqlock retry loop, eliminating the 128 B stack copy and short-circuiting on the first non-zero word. Special-case `short_slice.len() == 1`.
    *   **Eager `SplitCache` init & direct indexing:** Initialize `SplitCache` once at startup in `mod.rs` when `use_split_lookahead != 0` (removing per-candidate `OnceLock::get_or_init`). Precompute `shift = 64 - bits` (using a private inline shift helper in `lookahead.rs`), pass `&SplitCacheTable` and `ctx << 8` directly, reuse `(key, idx)` between `short_slice` prefetch and lookup, and prefetch `long_slice` sets at `PF_SET_DIST = 2`. Keep the unified seqlock read/write path across all thread counts.
    *   **Zero-copy `SplitLevel` & `split_half_set_w`:** Shrink `SplitLevel` from ~1,136 B to ~144 B by storing slices/indices into immutable `FactoredTables` (not mutable worker buffers) plus inline `single13_l: u8` / `single13_h: u8` for `known13` (avoiding any self-referential pointer). Add `split_build_w::<W>` with `built0`/`built1` staging and immediate `return false` when any `len12` or `len13` is `0`. In `split_half_set_w`, remove 512 B `res22`/`sh22` zeroing and redundant `set.fill(0)`, iterating by `(ov23, ov22)` for shift-free inner accumulation.

### Track O14: Pair Lookahead `U33[i12]` Bitsets & Compact `u8` `PairTables`

*   **Incremental `U33[i12]` Bitset Union & `mask22` Intersection (`lookahead.rs`):**
    *   For `W <= 9`, represent `lists22` as a fixed bitset `mask22: [u64; MASK_U64]` (`MASK_U64 = 1` for `W <= 6`, `2` for `W = 7`, `4` for `W = 8`, `8` for `W = 9`).
    *   In `look_ahead_fast_pair_w` (`t != p`), maintain a per-level `U33[i12]` bitset and watermark `done_i13[i12]` across sibling candidates at the same search row:
        *   First test `(mask22 & U33[i12]) != 0` (1–4 `u64` bitwise ANDs).
        *   Only if `0` and `done_i13[i12] < len13`, advance `i13` lazily, ORing each `table33` row mask into `U33[i12]` until `(mask22 & new_bits) != 0` or `i13` is exhausted.
        *   If `i13` is exhausted with `U33[i12] == 0`, overwrite `*table22_slot = DEAD_TABLE_PTR` so remaining siblings skip `i12` immediately. *Safety invariant:* `table22_slot` resides in per-worker `LookaheadLevel` scratch, never in shared `PairTables`.
    *   In `look_ahead_c3_pair_w` (`t == p`), test `mask22` directly against `table33` header masks (no `U33[i12]` cache needed).
*   **Compact `u8` `PairTables` for `W <= 8` (`tables.rs`, `search.rs`):**
    *   Exact binary header/offset layout per width tier:
        *   `W <= 7`: Flat `u8` (`data: u8`, data-relative `off[129]: u8`, `pre: u8`, compile-time constant `data_base`, `table_size: u16`), averaging ~245 B/table (~31% smaller than compressed `u16`) while eliminating `bucket_rank_w`/`popcnt`.
        *   `W = 8`: Compressed `u8` (`data: u8`, data-relative `off[]: u8`, `pre: u8`, retaining `data_base: u16` because `num_buckets` varies per table, and `table_size: u16`), cutting footprint by ~47% (~15 MiB vs ~29 MiB on `c/5 w8`). `PairTables::table_slice()` and bucket readers must guard on non-zero mask words before wrap-decoding `0 -> 256`.
        *   `W = 9`: Compressed `u16` (`table_size: u16`), where `data_base` is dropped because `u16` offsets represent table-relative offsets directly.
    *   Update `search.rs` (`depth_first_core` / `fetch_successors_mode`) to read `u8` `PairTables` entries at `W <= 8`.
*   **Prebuilt `W <= 7` `PairTables` (`tables.rs`, `mod.rs`):**
    *   For `W <= 7`, there are `<= 16,384` row pairs (estimated ~2–5 ms at startup). Prebuild all entries before search begins so `look_ahead_*_pair_w` uses `table_for_prebuilt_w` (plain non-atomic load instead of `Ordering::Acquire` / `ldar` on `aarch64`).
*   **Pair Lookup, Layout, and Dedupe Improvements (`tables.rs`, `lookahead.rs`):**
    *   Fuse `has_row_w` + `bucket_rank_w` into one `u64` load in `bucket_find_w`.
    *   Align arena allocations to 8 bytes and wrap `PairTables::writer` in `sys::CachePadded` to prevent write-side false sharing.
    *   In `dedupe`, store `(hash32, row12 + 1)` and double-check `pt[row12]` under lock to cut lock acquisitions and hash collisions.
    *   Shrink `LookaheadLevel` from 240 B by dropping dead `row_a1`, packing row fields as `u16`, and separating pair vs factored level storage; hoist a single unchecked `la_levels` base pointer; remove the `row13_known` branch inside the `i13` loop; skip `tc`/`l13` when `l12.is_empty()`.

### Track O15: `search.rs` DFS, `PersistentPool`, and `deepen()` Synchronization

*   **Targeted `forget_level` (`search.rs`, `lookahead.rs`):**
    *   Replace `worker.forget_all()` at `depth_first_core` entry with `worker.forget_level(start_row)` (and on cold `reload == 0`, `forget_level` over `start_row..=curr_row`). *Correctness invariant:* on `reload == 1`, levels deeper than `start_row` are either overwritten on descent before being read or invalidated on backtrack, whereas `reload == 0` can resume at `curr_row > start_row` and therefore clears `start_row..=curr_row`.
*   **`PersistentPool` Wall-Time Spin Ceiling & `PoolShared` Padding (`search.rs`):**
    *   Replace the static `2048`-iteration spin limit before `Condvar::wait()` with a ~1 ms wall-time ceiling (`Instant::now()` checked every 1,024 `spin_loop()` iterations) so spin duration is consistent across `x86_64`, `aarch64`, and Apple Silicon. Skip or cap spinning when `num_threads >= std::thread::available_parallelism()` to avoid starving serial `process()` on oversubscribed hosts.
    *   Split `PoolShared` into `CachePadded` (128 B-aligned) sections: coordinator-written (`generation`, `job`, `shutdown`), worker-written (`done`), and cold sleep state (`parked` + `Mutex`/`Condvar`). Replace `generation.fetch_add(1)` with `generation.store(next_gen, Ordering::SeqCst)`.
*   **Race-Free, Uncontended `deepen()` Atomics (`search.rs`):**
    *   Wrap `cursor`, `stop_flag: AtomicBool`, and `drain_state: AtomicU64` in `sys::CachePadded`.
    *   Pack `(active_workers: u32, any_passed: u32)` into `drain_state: AtomicU64` (updated via `AcqRel` `fetch_or` when a worker first passes and `AcqRel` `fetch_sub` once per worker on loop exit). This removes per-node `remaining_items.fetch_sub(1)` while guaranteeing the final exiting worker atomically observes whether any worker passed.
    *   Collapse the 3-atomic check inside `depth_first_core` (`force_exit`, `remaining_items`, `passed`) into a single `stop_flag.load(Ordering::Relaxed)`, guarded by a worker-local `passed_any: bool`.
*   **Index-Based `DfsFrame` & Targeted DFS/BFS Cleanups (`search.rs`, `lookahead.rs`):**
    *   Ensure `worker.level_decode_bufs.len() >= stack_len` at the start of *every* `deepen()` call (since `stack_len` grows across deepening rounds).
    *   Replace the 3 parallel `DfsScratch` cursor vectors (40 B/level) with `frames: Vec<DfsFrame>` where `DfsFrame { idx: u16, len: u16 }` (4 B/level, zero `unsafe`, compatible with both `u8` and `u16` `PairTables`), keeping active `(cur_idx, cur_len)` in registers.
    *   Guard `if ext_index != 0 { q.ext_index_store(active_idx, 0); }` to eliminate false-sharing dirty writes on zero entries.
    *   Cache `longest_row_thresh` in a local register and pad `SearchContext::longest` away from `memusage`.
    *   Fuse `ParallelQueueView::fill_path_rows` and align `WorkerScratch`/`DfsScratch` to 128 B.
    *   When consuming `ext_index > 1` rows, check `er[0] >= how_deep + er[1]` before `.take()` (or restore `Some(ext_rows)` when `reload == 1`) so saved extensions are never destroyed on `reload == 1`.
    *   Pad `bfs_precompute_worker`'s `pre_res` per-node stride to 128 B and use unchecked writes.

### Track O16: Single-Threaded BFS, `--flat-parents` Queue Layout, and `HASHBITS`

*   **Incremental `O(1)` `seen_hash_index` & `path_rows`-Backed `is_visited` (`queue.rs`):**
    *   Precompute `hash_r_mult = 269u64.wrapping_pow(n_rows_in_state as u32)` once at queue init.
    *   For each popped BFS node `the_node`, compute `VisitedPrefix { tail_hash, all_zero_ancestors }` once from its `path_rows` slice. Each candidate `r` then computes `r_eff.wrapping_mul(hash_r_mult).wrapping_add(tail_hash)` (with `r_eff = r + flip_row[r]` when `SYM_ASYM`, followed by the two shift-mix folding steps matching `queue.rs:283–299`) and compares against table entries via `same_state_with_path` / `same_state_flipped_with_path` without re-walking `2 * period` parent pointers.
*   **`O(1)` `queue_depth` (`queue.rs`, `dump.rs`):**
    *   Maintain `queue_depth: usize` incrementally inside `rephase()` and `dequeue()` and restore it on dump load in `dump.rs`, replacing the `O(depth)` parent-pointer walk in `current_depth()`.
*   **`process()` Short-Circuit & Lock Removal (`search.rs`):**
    *   Check `pre_res[off + i] != 0` **before** calling `is_visited()` in `process()`. *Correctness invariant:* `is_visited()` is strictly read-only (`set_visited()` inserts only surviving enqueued nodes), so short-circuiting on `pre_res == 0` has no side effects.
    *   Use `ext_rows.get_mut()` instead of `Mutex::lock()` on the single-threaded `process()` path.
    *   On the non-precompute `-t 1..=3` path in `process()`, specialize only the inner lookahead call via `<W, MODE>` rather than monomorphizing the full BFS loop.
*   **`do_compact_part2` & `ext_index` Fixes (`queue.rs`):**
    *   Cache `tail_hash` per `y` during `do_compact_part2`.
    *   Bound `ext_index` compaction by `ext_q_tail` and fix the latent overwrite bug at `queue.rs:555-557` (when `ext_index[q_size - 1] != 0`, `i - 1 == j` overwrites the just-copied entry with `0`).
    *   Shrink `ext_index` from `2 * q_size + 1` to `q_size + 1`, add a `path_rows` fast path to `terminal()`, and precompute `base_mask`.
*   **Flag-Gated `--flat-parents` Queue Layout (`queue.rs`, `params.rs`, `dump.rs`):**
    *   Add a long-only CLI flag `--flat-parents` (default off; no `-P` short flag because `short_opt_info` lowercases short flags and `-p` is `--preview`) on `Config` selecting `QueueStorage::FlatParents { rows: Vec<u16>, parents: Vec<u32> }` alongside default `QueueStorage::PagedBase { rows: Vec<u16>, base: Vec<u32> }`.
    *   **`.dmp` re-indexing algorithm (`dump.rs`):**
        *   *Save from `FlatParents`:* Linearly scan `0..q_tail`, emitting `PagedBase` entries and inserting `u16::MAX` base-bump cells whenever `parents[i] - cur_base >= u16::MAX` while recording `flat_to_paged: Vec<u32>`, then remap `q_head`, `q_start`, `q_end`, and non-zero `ext_index` entries via `flat_to_paged`.
        *   *Load into `FlatParents`:* Linearly scan the `.dmp` queue, stripping `u16::MAX` cells while advancing `cur_base` and recording `paged_to_flat: Vec<u32>`, compute `parents[flat_i] = paged_to_flat[cur_base + row_offset]`, and remap `q_head`, `q_start`, `q_end`, and non-zero `ext_index` entries via `paged_to_flat`.
*   **`HASHBITS = 18` Evaluation:**
    *   Benchmark `-h 18` against default `-h 15` across all 4 classes and replay tests in Phase 5 using the existing `-h` / `--hash-bits` CLI flag (no new `params.rs` plumbing required).

### Track O17: Pure Crate Slot Inlining (`rust/qfind-pure-rs/src/port.rs`)

*   Add `#[inline(always)]` to `qfind_split_cache_slot` in `rust/qfind-pure-rs/src/port.rs`, preserving `#![forbid(unsafe_code)]` and keeping `qfind-pure-rs` strictly limited to C-ported functions. Keep the precomputed-shift helper private in `rust/app/src/qfind/lookahead.rs`.

### Track O18: Cold-Path Housekeeping (`dump.rs`, `mod.rs`, `rule.rs`)

*   **`dump.rs`:** Stream dump file loads through `BufReader` instead of reading the entire file into a `String`, and perform `split_state` in memory without intermediate string copies.
*   **`mod.rs`:** Remove the redundant startup `reset_hash()` call on freshly zeroed tables, and fix `cache_mem` accounting when `-c 0` is specified (verifying against `rust-anything app replay` stdout fixtures).
*   **`rule.rs`:** Batch `evolve_row` table construction (computing evolution table entries in contiguous chunks/slices rather than per-bit scalar calls) and replace quadratic `sort_rows` with stable `O(N log N)` `sort_by` (or `sort_unstable_by_key(|&r| (Reverse(weights[r as usize]), Reverse(r)))`) to preserve exact C tie-breaking order.

## Alternatives Considered

### 1. Separate Binaries per Search Class vs. Single Binary with `const W` Kernels

*   **Alternative:** Build separate executables specialized for pair (`W <= 9`), factored (`W = 10`), and split (`W >= 11`) searches to minimize binary size and instruction-cache footprint.
*   **Trade-off:** Splitting binaries adds build, packaging, and benchmark-harness complexity and breaks the single-`qfind` CLI contract. Because each search executes inside a single monomorphized `(W, MODE)` entry point for its entire runtime, unused `const W` kernels stay cold and do not pollute the active I-cache.
*   **Decision:** Keep a single binary with `const W` dispatch.

### 2. Unconditional `parents: Vec<u32>` Queue vs. Flag-Gated Dual Backend

*   **Alternative:** Replace `Queue`'s paged `rows + base` representation with `parents: Vec<u32>` unconditionally.
*   **Trade-off:** `parents: Vec<u32>` eliminates `u16::MAX` padding waste and 2-array indirection during parent traversal at `w = 13–14`, but increases queue memory by 2.7×–3.5× (6 B/node vs ~2.1 B/node) and changes when `q_tail >= q_full_thresh` triggers deepening, which can shift wall time either way depending on `-q`.
*   **Decision:** Gate `parents: Vec<u32>` behind `--flat-parents`, keep `rows + base` as default initially, and benchmark both in Phase 5 before deciding whether to flip the default.

### 3. Flat `u16` `PairTables` at `W = 7–8` vs. Compact `u8` `PairTables`

*   **Alternative:** Raise `FLAT_MAX_WIDTH` to `7` or `8` using existing `u16` offsets and row entries.
*   **Trade-off:** Flat `u16` at `W = 7–8` expands table size to ~512–1,024 B/table, causing L2/L3 cache thrashing (observed in Wave 1). Shrinking `data`, `off`, and `pre` to `u8` for `W <= 8` makes flat `W <= 7` ~31% *smaller* than compressed `u16` (~245 B vs ~354 B/table) while eliminating `bucket_rank_w`/`popcnt`, and reduces compressed `W = 8` footprint by ~47% (~15 MiB vs ~29 MiB on `c/5 w8`).
*   **Decision:** Implement `u8` `PairTables` (flat at `W <= 7`, compressed with retained `data_base: u16` at `W = 8`).

### 4. Adaptive Work-Stealing Chunking in `deepen()` vs. Cache-Line-Padded `fetch_add(1)`

*   **Alternative:** Batch `cursor.fetch_add(chunk)` in `deepen()` to reduce atomic operations per queue node.
*   **Trade-off:** Adaptive chunking was tested in Wave 1 and regressed wall time because irregular DFS subtrees caused straggler threads at the end of a deepening wave. Isolating `cursor`, `stop_flag`, and packed `drain_state` onto separate 128 B cache lines and removing per-node `remaining_items.fetch_sub(1)` removes cache-line bouncing without introducing tail imbalance.
*   **Decision:** Keep single-node `cursor.fetch_add(1)` with `CachePadded` synchronization state.

### 5. Unconditional `HASHBITS = 18` vs. Measured Rollout

*   **Alternative:** Immediately change default `HASHBITS` from `15` (128 KiB) to `18` (1 MiB).
*   **Trade-off:** 18 bits reduces direct-mapped BFS hash collisions with negligible RAM cost (+896 KiB), but changes BFS deduplication rates and therefore intermediate stdout queue counts compared to C defaults.
*   **Decision:** Benchmark `-h 18` against `-h 15` in Phase 5 and check replay test sensitivity before committing to a new default.

### 6. Single-Threaded Seqlock-Free `SplitCache` vs. Unified Seqlock Path

*   **Alternative:** Add a separate seqlock-free `SplitCache` read/write path dispatched on `num_threads == 1`.
*   **Trade-off:** Duplicating the `SplitCache` hot path increases code size and maintenance surface for a single-threaded corner case that is not a primary bottleneck.
*   **Decision:** Keep the unified seqlock path across all thread counts.

## Risks & Mitigations

*   **`SplitLevel` / `DfsFrame` Lifetimes & Reallocation:** Storing raw pointers into growable worker buffers risks dangling-pointer UB if vectors reallocate across deepening rounds. *Mitigation:* `DfsFrame` uses index/length `{ idx: u16, len: u16 }` (zero `unsafe`); `SplitLevel` borrows only from immutable `FactoredTables` with inline `single13_l/h: u8`; `worker.level_decode_bufs` is resized to `>= stack_len` at the start of every `deepen()` call.
*   **`u8` 0-vs-256 Wrap-Decode Corruption (`W = 8` & `w = 13–14`):** Decoding `0 -> 256` on an empty group silently corrupts lookahead or triggers OOB panics. *Mitigation:* Guard every `FactoredTables` wrap-decode site (`half_bucket`, `split_half_set`, `split_half_set_w`) on `half_masks != 0` and every `W = 8` `PairTables` wrap-decode on non-zero mask words, verified by dedicated unit tests and `la-verify` across `W = 4..=14`.
*   **`W <= 14` Bit-15 Dead-Entry Tag Limit:** Tagging dead `list12` entries with `0x8000` assumes row indices fit in 15 bits (`< 32,768`). *Mitigation:* Assert `W <= 14` (max row value `16,383 < 0x8000`) at compile/init time.
*   **`deepen()` Drain Memory-Ordering Race:** Separate `active_workers` and `any_passed` atomics can race on worker exit, causing missed pass signals or hangs. *Mitigation:* Pack `(active_workers: u32, any_passed: u32)` into a single `CachePadded<AtomicU64>` updated via `AcqRel` `fetch_or` / `fetch_sub`.
*   **`PersistentPool` Spin Oversubscription & Cross-Arch Drift:** Static iteration counts vary 10×–40× across CPUs and can starve serial `process()` when `num_threads >= available_parallelism()`. *Mitigation:* Use a ~1 ms wall-time ceiling checked every 1,024 iterations and skip/cap spinning when oversubscribed.
*   **`w = 13–14` Verification Coverage:** `bench_classes.sh` benchmarks up to `w = 12`, leaving `w = 13–14` unexercised by default. *Mitigation:* Run explicit `w = 13–14` `--features la-verify` and `/usr/bin/time -v` RSS smoke checks in Phases 4 and 5.

## Non-Functional Requirements

*   **Exhaustiveness & Determinism:** Every optimization must preserve exhaustive search coverage. Differential checks (`cargo run --manifest-path rust/app/Cargo.toml --release --features la-verify`) must report 0 mismatches across representative searches covering `W = 4..=14`, all modes (pair, factored, split), and velocities (`c/2` through `c/10`). All 341 cases in `rust-anything app replay` must pass.
*   **Performance & Priority Ordering:** Measured via 5-round interleaved medians (`./tools/bench_classes.sh --rounds 5 --class all`) plus standalone `perf stat` (`instructions`, `dTLB-load-misses`, `LLC-load-misses`, `context-switches`). Any trade-off must favor priorities in order `(a) > (b) > (c) > (d)`.
*   **Memory & Hugepage Behavior:** Peak RSS must remain `< 10 GiB` across all widths (`w <= 14`). `AlignedMmap` must degrade cleanly to standard 4 KiB anonymous `mmap` when Linux Transparent Huge Pages (`madvise(MADV_HUGEPAGE)`) are unavailable or on macOS, without failing startup.
*   **Portability & Safety Boundaries:**
    *   Must compile and pass tests on `x86_64-unknown-linux-gnu`, `aarch64-unknown-linux-gnu`, and `aarch64-apple-darwin` (Apple Silicon).
    *   AVX2 paths in `lookahead.rs` must be gated behind `#[cfg(target_arch = "x86_64")]` + runtime `is_x86_feature_detected!("avx2")` hoisted outside hot loops, with scalar/NEON fallbacks on `aarch64`.
    *   Every `unsafe` block in `rust/app` must carry a `// SAFETY:` comment documenting pointer bounds, alignment, and aliasing invariants.
    *   `rust/qfind-pure-rs` must retain `#![forbid(unsafe_code)]` and contain only C-ported functions.
*   **Checkpoint Compatibility:** `.dmp` files produced by `rust/app` (under both default and `--flat-parents` queue backends) must load cleanly in `current/qfind`, and `.dmp` files from `current/qfind` must load cleanly in `rust/app`.
*   **Code Quality:** `cargo fmt --check`, `cargo test --all-targets`, and `cargo clippy --all-targets --all-features -- -D warnings` must pass with zero warnings on both `rust/app/Cargo.toml` and `rust/qfind-pure-rs/Cargo.toml`.

## Additional Resources

*   Wave 1 Design Document: [qfind-rust-optimizations.md](qfind-rust-optimizations.md)
*   Wave 1 Optimization Log & Benchmarks: [CHANGES.md](../../rust/CHANGES.md)
*   Reference C Implementation (`-DINNER_SPLIT`): [qfind.c](../../current/qfind.c)
*   4-Class Benchmark Harness: [bench_classes.sh](../../tools/bench_classes.sh)

## Future Improvements

*   **NEON / SVE2 Split-Bitset Intrinsics (`aarch64`):** Evaluate explicit 128-bit `vld1q_u64`/`vandq_u64`/`vmaxvq_u32` (NEON) intersection loops in `lookup_and_intersects_w` if auto-vectorization leaves instruction-count headroom on ARM Linux / Apple Silicon.
*   **NUMA-Aware Table Replication on Multi-Socket Servers:** For high-core-count (`>= 32` threads) dual-socket Linux hosts, replicate read-only `FactoredTables` / `PairTables` per NUMA node once total memory budget allows.
*   **Profile-Guided Optimization (PGO) & BOLT Build Target:** Add an optional `tools/build_pgo.sh` workflow for release binaries using representative Class (a)/(b) workloads.
*   **Deferred Stage 8 Triage Proposals:** Two-tier `deepen()` work-stealing chunking, `u8`-offset paged queue encoding, demand-driven `SplitCache` resizing, and `bfs_precompute`/`process()` pipelining are explicitly deferred for Wave 2 unless post-O15/O16 profiles demonstrate clear headroom.

## Detailed Implementation Plan

Each phase is independently buildable, verified against unit tests, `--features la-verify`, and `rust-anything app replay`, and benchmarked with `./tools/bench_classes.sh` before starting the next phase.

### Phase 1: Unified Hugepages, Pure Slot Inlining, & Cold-Path Housekeeping (O12, O17, O18)

*   `rust/app/src/qfind/sys.rs` *(modify)*: Add `AlignedMmap` retaining `(raw_ptr, raw_len, aligned_ptr, len)` with Linux 2 MiB-aligned `mmap` + `MADV_HUGEPAGE` (`>= 2 MiB`), macOS demand-zeroed `mmap`, 4 KiB fallback, and `Drop` calling `munmap(raw_ptr, raw_len)`; add shared `CachePadded<T>` (`#[repr(align(128))]`).
*   `rust/app/src/qfind/tables.rs` *(modify)*: Replace private `PairTables` mmap logic with `sys::AlignedMmap`, and back `FactoredTables` flat buffers with `AlignedMmap`.
*   `rust/app/src/qfind/lookahead.rs` *(modify)*: Back `SplitCacheTable` storage with `sys::AlignedMmap`.
*   `rust/qfind-pure-rs/src/port.rs` *(modify)*: Add `#[inline(always)]` to `qfind_split_cache_slot` (preserving `#![forbid(unsafe_code)]`).
*   `rust/app/src/qfind/dump.rs` *(modify)*: Stream dump loads with `BufReader` and perform `split_state` in memory without intermediate string allocations.
*   `rust/app/src/qfind/mod.rs` *(modify)*: Remove redundant startup `reset_hash()` on freshly zeroed tables, and fix `-c 0` `cache_mem` accounting (verified against replay stdout fixtures).
*   `rust/app/src/qfind/rule.rs` *(modify)*: Batch `evolve_row` table construction and replace quadratic `sort_rows` with stable `sort_by` (or `(Reverse(weight), Reverse(r))` key sort).
*   **Phase 1 Gate:** `cargo test` + `clippy` on both crates, `rust-anything gate rust/qfind-pure-rs`, `341/341` replay, and `./tools/bench_classes.sh --rounds 3 --class a,d` confirming no regressions and reduced dTLB misses on `c/7 w12`.

### Phase 2: `search.rs` Synchronization, DFS Frame, & BFS Serial Bottlenecks (O15, O16)

*   `rust/app/src/qfind/search.rs` *(modify)*:
    *   Pad `PoolShared` using `sys::CachePadded`; replace static `2048` spin limit with ~1 ms wall-time ceiling (checked every 1,024 iterations, skipped/capped when `num_threads >= available_parallelism()`); use `generation.store(next_gen, SeqCst)`.
    *   Wrap `deepen()` shared state (`cursor`, `stop_flag`, packed `drain_state: AtomicU64` holding `(active_workers: u32, any_passed: u32)`) in `sys::CachePadded`; collapse the 3-atomic loop check (`force_exit`, `remaining_items`, `passed`) to `stop_flag.load(Relaxed)` with worker-local `passed_any: bool`.
    *   Replace `worker.forget_all()` at `depth_first_core` entry with `worker.forget_level(start_row)` (and `start_row..=curr_row` on `reload == 0`).
    *   Ensure `worker.level_decode_bufs.len() >= stack_len` at the start of every `deepen()` call; replace the 3 `DfsScratch` cursor vectors with `frames: Vec<DfsFrame>` (`DfsFrame { idx: u16, len: u16 }`, 4 B/level, zero `unsafe`).
    *   Guard `ext_index_store(active_idx, 0)` with `if ext_index != 0`; cache `longest_row_thresh` and pad `SearchContext::longest` away from `memusage`; fuse `ParallelQueueView::fill_path_rows`; align `DfsScratch` to 128 B; check `er[0] >= how_deep + er[1]` before `.take()` on `ext_index > 1` (or restore on `reload == 1`).
    *   In `bfs_precompute_worker`, pad `pre_res` per-node stride to 128 B and use unchecked writes.
    *   In `process()`, test `pre_res[off + i] != 0` before `is_visited()`, use `ext_rows.get_mut()`, and specialize only the inner lookahead call on the `-t 1..=3` non-precompute path.
*   `rust/app/src/qfind/lookahead.rs` *(modify)*: Add `forget_level(row)` and 128 B alignment on `WorkerScratch`.
*   `rust/app/src/qfind/queue.rs` *(modify)*:
    *   Precompute `hash_r_mult` and compute `VisitedPrefix { tail_hash, all_zero_ancestors }` per popped node for incremental `O(1)` `seen_hash_index` (`r_eff * hash_r_mult + tail_hash`, `SYM_ASYM` flip-row, shift-mix) and `path_rows`-backed `same_state_with_path` / `same_state_flipped_with_path`.
    *   Maintain `queue_depth` in `O(1)` inside `rephase()` and `dequeue()`.
    *   Cache `tail_hash` in `do_compact_part2`, bound `ext_index` compaction by `ext_q_tail`, fix the `i - 1 == j` overwrite bug when `ext_index[q_size - 1] != 0`, shrink `ext_index` to `q_size + 1`, add a `path_rows` fast path to `terminal()`, and precompute `base_mask`.
    *   Add the flag-gated `FlatParents { rows: Vec<u16>, parents: Vec<u32> }` backend alongside default `PagedBase`.
*   `rust/app/src/qfind/dump.rs` *(modify)*: Restore `queue_depth` on load and implement the linear-pass `FlatParents <-> PagedBase` `.dmp` re-indexing algorithm (`flat_to_paged` / `paged_to_flat` remapping `q_head`, `q_start`, `q_end`, `ext_index`, and `parents`).
*   `rust/app/src/qfind/params.rs` *(modify)*: Add long-only `--flat-parents` flag to `Config`.
*   **Phase 2 Gate:** Unit tests (including `VisitedPrefix`, `queue_depth`, `ext_index` compaction, `FlatParents` `.dmp` round-trip), `la-verify` (default & `--flat-parents`), `341/341` replay, and `./tools/bench_classes.sh --rounds 3 --class b,c`.

### Phase 3: Pair Lookahead `U33[i12]` Bitsets & Compact `u8` `PairTables` (O14)

*   `rust/app/src/qfind/tables.rs` *(modify)*:
    *   Implement `u8` `PairTables` per width tier: flat `u8` (`off[129]: u8`, compile-time `data_base`, `table_size: u16`) for `W <= 7`; compressed `u8` (`off[]: u8`, retained `data_base: u16`, `table_size: u16`, mask-guarded `256`-wrap decode in `table_slice()` and bucket readers) for `W = 8`; compressed `u16` (dropping `data_base`, `table_size: u16`) for `W = 9`.
    *   Add startup prebuild for `W <= 7` (`<= 16,384` pairs) and non-atomic `table_for_prebuilt_w`.
    *   Fuse `has_row_w` + `bucket_rank_w` into one `u64` load in `bucket_find_w`; 8-byte align arena allocations; wrap `PairTables::writer` in `sys::CachePadded`; store `(hash32, row12 + 1)` in `dedupe` with under-lock double-check on `pt[row12]`.
*   `rust/app/src/qfind/lookahead.rs` *(modify)*:
    *   Add per-level incremental `U33[i12]` bitset union + `done_i13` watermark + `mask22` bitset intersection for `W <= 9` in `look_ahead_fast_pair_w` (`t != p`, marking exhausted per-worker `table22_slot` with `DEAD_TABLE_PTR`), and direct `mask22` vs `table33` header-mask testing in `look_ahead_c3_pair_w` (`t == p`).
    *   Shrink `LookaheadLevel` (from 240 B: drop dead `row_a1`, pack row fields as `u16`, split pair vs factored level data), hoist a single unchecked `la_levels` base pointer, remove `row13_known` branch inside the `i13` loop, and skip `tc`/`l13` when `l12.is_empty()`.
*   `rust/app/src/qfind/search.rs` *(modify)*: Update `depth_first_core` and `fetch_successors_mode` to read `u8` `PairTables` entries at `W <= 8`.
*   `rust/app/src/qfind/mod.rs` *(modify)*: Invoke `PairTables` startup prebuild when `W <= 7` and pair lookahead is active.
*   **Phase 3 Gate:** Unit tests (`u8` `PairTables` 256-wrap decode, `U33[i12]` parity), `la-verify` across `W = 4..=9`, `341/341` replay, and `./tools/bench_classes.sh --rounds 5 --class b,c` confirming all Class (b) runs `< 1.00x`.

### Phase 4: Factored Cone & Split Lookahead Optimizations (O13)

*   `rust/app/src/qfind/tables.rs` *(modify)*:
    *   Shrink `FactoredTables::{low_half_offsets, high_half_offsets}` and `FactoredInner23::{o23l, o23h}` from `u16` to `u8` (with `256`-wrap decode for `w = 13–14`).
    *   Pre-union `M_l[u]` / `M_h[u]` masks in `prepare_inner_23_w` (zero-copy pointer when `t23 - s23 == 1`, lazy `M_h` after `a_l != 0`, `a_l == 0x0F` early break, immediate return on first non-zero high-half match).
*   `rust/app/src/qfind/lookahead.rs` *(modify)*:
    *   Add explicit `half_masks[(pair << res_bits) | res] != 0` guards (or set-bit iteration) at `half_bucket`, `split_half_set`, and `split_half_set_w` before `u8` wrap-decode.
    *   Pass precomputed `m22` from `keep11` into `factored_inner_with_23_m22_w`; remove redundant `has_row_w(table11, cand)` pre-check; skip `tc`/`list13` when `l12.is_empty()`; mark dead `i12` entries in `list12` using bit 15 (`0x8000`, asserting `W <= 14`).
    *   Hoist `x86_64` AVX2 feature dispatch outside `while cm != 0` in `look_ahead_split_inner_w`; fuse `long_slice` lookup + intersection in `lookup_and_intersects_w` (special-casing `short_slice.len() == 1`).
    *   Precompute `shift = 64 - bits` with a private inline helper in `lookahead.rs`; pass `&SplitCacheTable` + `ctx << 8` directly; reuse `(key, idx)` across `short_slice` prefetch/lookup; prefetch `long_slice` sets at `PF_SET_DIST = 2`.
    *   Shrink `SplitLevel` to ~144 B using immutable `FactoredTables` slices/indices + inline `single13_l/h: u8`; add `split_build_w::<W>` with `built0`/`built1` staging and immediate `return false` on empty `len12`/`len13`; in `split_half_set_w`, drop 512 B `res22`/`sh22` zeroing and redundant `set.fill(0)`, iterating by `(ov23, ov22)`.
*   `rust/app/src/qfind/mod.rs` *(modify)*: Eagerly initialize `SplitCache` at startup when `use_split_lookahead != 0`.
*   **Phase 4 Gate:** Unit tests (`FactoredTables` `u8` 256-wrap decode), `la-verify` across `W = 10..=14`, `341/341` replay, and `./tools/bench_classes.sh --rounds 5 --class a,d`.

### Phase 5: A/B Benchmarks, Final Verification, & Documentation

*   Run A/B benchmarks and evaluate default flip criteria (only change a default if it improves higher-priority classes without regressing lower classes beyond noise, keeps RSS `< 10 GiB`, and passes `341/341` replay):
    1.  Default `PagedBase` vs `--flat-parents` across `./tools/bench_classes.sh --rounds 5 --class all` plus `w = 13–14` smoke runs.
    2.  Default `-h 15` vs `-h 18` (`HASHBITS`) across all 4 classes and `rust-anything app replay`.
    3.  Post-hugepage `--split-cache-bits 22` vs `23` / `24` on `w = 13–14` smoke runs (e.g., `./target/release/qfind -t 4 -v c/7 -s e -w 13 -f 1` and `-w 14` with bounded depth/time + `/usr/bin/time -v`).
*   `rust/CHANGES.md` *(modify)*: Document all Wave 2 optimizations (O12–O18), A/B results (`--flat-parents`, `-h 18`, `--split-cache-bits`), and final 5-round interleaved medians vs `current/qfind -DINNER_SPLIT`.

### Verification Plan

1.  **Unit Tests & Lint Hygiene (Both Crates):**
    *   `cargo fmt --manifest-path rust/app/Cargo.toml --check`
    *   `cargo test --manifest-path rust/app/Cargo.toml --all-targets`
    *   `cargo clippy --manifest-path rust/app/Cargo.toml --all-targets --all-features -- -D warnings`
    *   `cargo fmt --manifest-path rust/qfind-pure-rs/Cargo.toml --check`
    *   `cargo test --manifest-path rust/qfind-pure-rs/Cargo.toml --all-targets`
    *   `cargo clippy --manifest-path rust/qfind-pure-rs/Cargo.toml --all-targets --all-features -- -D warnings`
    *   `rust-anything gate rust/qfind-pure-rs`
    *   Required new unit tests:
        *   `AlignedMmap` 2 MiB alignment and 4 KiB fallback behavior.
        *   `qfind_split_cache_slot` vs private shift-helper bit-exact parity.
        *   `u8` `0..=256` wrap-decode boundary tests (empty `masks == 0` vs full `256` entries) for both `FactoredTables` and `W = 8` `PairTables`.
        *   `VisitedPrefix` incremental `seen_hash_index` bit-exact parity vs full ancestor walk (including `SYM_ASYM`).
        *   `O(1)` `queue_depth` parity across `rephase()`, `dequeue()`, and dump load.
        *   `ext_index[q_size - 1] != 0` compaction regression test.
        *   `FlatParents <-> PagedBase` `.dmp` round-trip test verifying identical `q_head`, `q_start`, `q_end`, `ext_index`, and reconstructed paths.
        *   `U33[i12]` incremental union parity vs full `look_ahead_fast_pair_w` scan.
2.  **Differential Exhaustiveness Oracle (`la-verify`):**
    *   Build `cargo build --manifest-path rust/app/Cargo.toml --release --features la-verify` and run representative searches covering every width `W = 4..=14`, all lookahead modes (pair `W <= 7` prebuilt, pair `W = 8..=9`, factored `W = 10`, split `W = 11..=14`), single- and multi-threaded (`-t 1`, `-t 4`), and both queue backends (`default` and `--flat-parents`). Require `0` mismatches.
3.  **Full Parity Replay Suite:**
    *   Run `rust-anything app replay` and require `341/341` pass.
4.  **Checkpoint Interoperability:**
    *   Generate `.dmp` files from `rust/app` (both default and `--flat-parents`) and resume them with `current/qfind`, and vice versa; verify identical search results and final depth.
5.  **Performance & Hardware Counter Verification:**
    *   Run `./tools/bench_classes.sh --rounds 5 --class all` and verify: Priority (a) `<= 0.72x`, Priority (b) `<= 0.85x` with every individual benchmark `< 1.00x`, Priority (c) `<= 0.75x`, Priority (d) `<= 0.70x`.
    *   Run standalone `perf stat -e instructions,dTLB-load-misses,LLC-load-misses,context-switches` on representative Class (a) (`c/7 w12`) and Class (b) (`c/5 w8 -t 4`, `c/4 w7 -t 4`) workloads to confirm reduced dTLB misses, context switches, and instruction counts (relative to Wave 1 `rust/app`).
    *   Verify peak RSS `< 10 GiB` via `/usr/bin/time -v` on `w = 12..14` smoke runs.

## Critical User Journeys (CUJs)

### CUJ 1: Wide, Low-Speed Exhaustive Search (Priority a, `< c/6`, `w = 10–12` benchmarked; `w = 13–14` smoke-verified)

*   **Given:** A user runs `qfind` on a wide low-speed search (such as `c/7 w10..w14` or `c/8 w10..w14`) on Linux or Apple Silicon within the 10 GiB RSS budget.
*   **When:** The search dispatches to factored (`w = 10`) or split (`w = 11–14`) `const W` kernels using `MADV_HUGEPAGE`-backed `SplitCache` / `FactoredTables`, `u8` factored offsets, and `M_l`/`M_h` mask pre-unioning.
*   **Then:** Peak RSS stays under 10 GiB, Class (a) geometric mean improves to `<= 0.72x` (`>= 28%` faster than `current/qfind -DINNER_SPLIT`), and every discovered ship / max depth matches C.

### CUJ 2: Narrow, Multi-Threaded Search Closing the Class (b) Gap (`>= c/6`, `w = 5–8`, `-t 4+`)

*   **Given:** A user runs multi-threaded low-width searches (`c/3 w7 -t 4`, `c/4 w7 -t 4`, `c/5 w8 -t 4`, `c/6 w7 -t 4`).
*   **When:** `PersistentPool` stays warm across `process()` batches via its ~1 ms spin ceiling, `depth_first_core` clears only `start_row` and checks an uncontended `stop_flag`, `look_ahead_*_pair_w` uses `u8` `PairTables` + cached `U33[i12]` / `mask22`, and `process()` checks `pre_res` before `is_visited()`.
*   **Then:** All Class (b) benchmarks run faster than `current/qfind -DINNER_SPLIT` (`< 1.00x` per benchmark) without altering exhaustive results.

### CUJ 3: Differential Exhaustiveness & Regression Verification

*   **Given:** All Wave 2 changes are compiled into `rust/app` and `rust/qfind-pure-rs`.
*   **When:** Executing the Verification Plan suite (`cargo fmt`/`test`/`clippy` on both crates, `rust-anything gate rust/qfind-pure-rs`, `--features la-verify` across representative `W = 4..=14` searches, `rust-anything app replay`, and `./tools/bench_classes.sh --rounds 5 --class all`).
*   **Then:** Zero lookahead oracle mismatches occur, all 341 replay cases pass, clippy reports zero warnings, and all 4 search priority classes hit their speedup targets.

### CUJ 4: Checkpoint Dump & Resume Interoperability

*   **Given:** A long search writes `.dmp` checkpoints during deepening or resumes a checkpoint created by `current/qfind`.
*   **When:** Loading or dumping state with Wave 2 `Queue` (both default `PagedBase` and `--flat-parents`) and `Tables` layouts.
*   **Then:** `.dmp` files remain bidirectionally compatible with `current/qfind` and resume with identical queue depth and exhaustive search behavior.
