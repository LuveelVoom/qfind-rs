# Pure-Rust `qfind` Optimization Plan

*   **Author:** NNlk05
*   **Status:** Proposed
*   **Date:** 2026-12-10

--------------------------------------------------------------------------------

## Overview

`rust/app` is a pure-Rust port of `current/qfind.c` (`-DINNER_SPLIT`), a parallel breadth-first and depth-first spaceship search engine for 2D cellular automata. After an initial round of port optimizations, the Rust binary matches C on single-threaded narrow searches (`tools/tests.sh`: `24.55 s` vs `26.97 s`, within host jitter) and runs 17% faster than C on one wide split-lookahead test (`c/4 w10 -t 4`), but still trails C by ~5–6% on multi-threaded narrow pair-table searches (`c/5 w8 -t 4`, `c/6 w7 -t 4`) and leaves large platform- and algorithm-specific speedups unused — most notably disabled split-cache prefetching on `aarch64` Linux and Apple Silicon, and an unoptimized `c/3` fallback inherited from C.

This design specifies a phased set of optimizations inside a single `qfind` binary to reach at least C parity on every search class and beat `current/qfind.c` (`-DINNER_SPLIT`) by 5–20%+ across `aarch64` Linux, `x86_64` Linux, and Apple Silicon macOS, while keeping every search strictly exhaustive.

## The Problem

Spaceship searches in `qfind` are CPU- and memory-latency-bound across four distinct regimes that stress different parts of the engine:

1.  **(a) Low speed (`< c/6`), high width (`w = 10–14`)** — e.g., `c/7`, `c/8`, `c/9`, `c/10` at widths 10–14. These runs take hours to days and are dominated by factored table lookups, split lookahead, 1024-bit cache-line traffic in `SplitCache`, and `2 * period` (`14–24+` row) state walks.
2.  **(b) High speed (`>= c/6`), low width (`w = 5–8`)** — e.g., `c/2`, `c/3`, `c/4`, `c/5`, `2c/5`, `c/6` at widths 5–8. Dominated by per-pair table lookups, cone lookahead, table construction, and multi-threaded `deepen()` work distribution. In addition, `c/3` currently falls back to the uncached reference lookahead on every phase.
3.  **(c) Low speed (`< c/6`), low width (`w = 5–8`)** — e.g., `c/7`, `c/8`, `c/9`, `c/10` at widths 5–8. Dominated by per-pair cone lookahead, `2 * period` BFS duplicate hashing, and deepening depth.
4.  **(d) High speed (`>= c/6`), high width (`w = 10–14`)** — e.g., `c/3`, `c/4`, `c/5`, `2c/5`, `c/6` at widths 10–14. Dominated by factored cone / split lookahead (plus the `c/3` fallback).

Three gaps keep the current Rust binary from consistently beating C across all four classes:

*   **Platform gaps:** Split-cache prefetching in `lookahead.rs` is compiled out on `aarch64` (both Linux and Apple Silicon), and the 144-byte `SplitCacheEntry` straddles cache lines on both `x86_64` (3× 64 B lines) and Apple Silicon (2× 128 B lines).
*   **Inherited algorithmic gaps:** `triple_off == period` (`c/3`) bypasses `LookaheadLevel`, `factored_inner`, and `look_ahead_split` in both C and Rust; `look_ahead_fast_factored` recomputes `(row12, row13, table23)` invariants inside the `r11` loop.
*   **Generic runtime overhead:** Hot inner loops carry runtime width shifts, masks, non-power-of-two strides, `bucket_rank` popcount chains on small widths, per-node atomic `fetch_add(1)` contention in `deepen()`, and redundant BFS hashing.

Because `current/qfind.c` is already heavily tuned and `tools/tests.sh` only measures widths 5–8 on a noisy host, closing these gaps safely requires both a differential exhaustiveness oracle (`--features la-verify`) and an interleaved, `perf`-backed 4-class benchmark suite.

## Goals

*   **Speedup hierarchy:** Reach at least C parity on all four search classes, targeting 5–20%+ faster than `current/qfind.c` (`-DINNER_SPLIT`). Whenever an optimization trades off between classes, prioritize strictly in order: **(a) → (b) → (c) → (d)**.
*   **Single portable binary:** Ship one `rust/app` binary that dispatches at startup to specialized internal kernels (with SIMD for `aarch64` NEON and `x86_64` SSE2/AVX2 plus scalar fallbacks) across `aarch64` Linux, `x86_64` Linux, and Apple Silicon macOS.
*   **Non-negotiable exhaustiveness:** Never miss a spaceship that exists within the search limits. Verify every lookahead optimization against `look_ahead_reference` under `--features la-verify` (including multi-threaded cache-collision stress runs) and verify ship counts and maximum depths against C.
*   **Measurable proof:** Prove gains with an interleaved (`≥5` rounds) multi-run median benchmark suite plus `perf stat` instruction and cache-miss counts covering all four classes (a)–(d).
*   **Resource & compatibility bounds:** Keep peak RAM under **10 GiB**, preserve `.dmp` dump-file compatibility with `current/qfind.c` on a best-effort basis, keep `rust-version = "1.97"` clean under `cargo clippy --all-targets -- -D warnings`, and document every `unsafe` block with a `// SAFETY:` comment.

## Non-Goals

*   **Byte-for-byte `-t 1` stdout/search-order parity with `current/qfind.c`:** Search order, deepening counts, and default auto-crossovers may change when doing so improves speed while preserving exhaustiveness.
*   **Multiple specialized binaries:** No separate `qfind-wide` / `qfind-fast` executables.
*   **Re-implementing dead-end C experiments:** Do not repeat ideas already measured neutral or slower in `current/CHANGES.md` §9 (4-generation lookahead, stage-0 next-row pruning, learned candidate ordering, upfront per-level goal sets, `INNER_SPLIT2`, half-relaxed/exact split DFS without full lookahead, output-sensitive candidate generation, BDD queues, persistent failed-state memos, hybrid per-pair+factored tables, or default-on `-c` cache).
*   **Editing the C reference:** `current/qfind.c` and `current/common.h` remain untouched as the comparison baseline.

## Open Questions

*   **Flat-offset `PairTables` cache crossover (O6):** Flat `off[n+1]` tables eliminate `bucket_rank` ALU work at small widths (`w <= 8`), but larger per-table footprints could increase L2/L3 cache misses at `w = 8` or `w = 9`. What is the exact per-width crossover (`FLAT_MAX_WIDTH`) measured on `aarch64` Linux?
*   **`SPLIT_AUTO_WIDTH` and default `split_cache_bits` after O1+O2 (O10):** Once `aarch64` prefetching, SoA 128 B alignment, and SIMD early-exit intersection land, does split lookahead beat factored cone at `w = 11` for `< c/6` speeds, and does raising default `split_cache_bits` from `22` (1.15 GiB) to `23` (2.3 GiB) at `w >= 13` improve wall time on 4-core Linux as well as Apple Silicon?

## Critical User Journeys (CUJs)

### CUJ 1: Wide, Low-Speed Search (Priority a)

*   **Given**: A user runs `qfind` on `aarch64` Linux, `x86_64` Linux, or ARM macOS for a `< c/6` search at width 10–14 (e.g., `c/7 w12 even -t 4`).
*   **When**: The binary starts with default flags (`--tables auto`, `--lookahead-method auto`).
*   **Then**: `qfind` dispatches to the width-specialized factored/split kernel with active hardware prefetching, 128 B-aligned SoA `SplitCache`, and SIMD 1024-bit operations, stays under 10 GiB RAM, remains exhaustive, and beats `current/qfind.c` by 10–20%+ in median wall time and `perf` instruction count.

### CUJ 2: Narrow, Multi-Threaded Search (Priorities b & c)

*   **Given**: A user runs `qfind` on a width 5–8 search at `-t 1` or `-t 4+` (e.g., `c/3 w7 odd`, `c/5 w8 odd`, `c/7 w6 odd`).
*   **When**: The search executes BFS deduplication, per-pair cone lookahead, and parallel deepening.
*   **Then**: `c/3` uses the dedicated `triple_off == period` fast path instead of `look_ahead_reference`, pair lookups use the width-specialized kernel, `deepen()` uses adaptive chunked work distribution, and median runtime matches or beats `current/qfind.c` with identical ship sets.

### CUJ 3: Exhaustiveness Verification Gate

*   **Given**: A developer modifies any lookahead, table, or cache path in `rust/app`.
*   **When**: They build with `--features la-verify` and run representative searches across classes (a)–(d) (including `-t 4 --split-cache-bits 8` to force seqlock races).
*   **Then**: Every lookahead result is cross-checked against `look_ahead_reference` with 0 mismatches, and all test searches find the exact same ship sets as `current/qfind.c`.

### CUJ 4: Dump and Resume Interoperability

*   **Given**: A long search writes a `.dmp` checkpoint file with `current/qfind.c` or `rust/app`.
*   **When**: The user resumes the search from that `.dmp` file in the optimized `rust/app` binary.
*   **Then**: The checkpoint loads cleanly and continues the exhaustive search without format breakage (for all optimizations that preserve the BFS queue layout).

--------------------------------------------------------------------------------

## Technical Plan (Architecture)

All optimizations live inside the existing single binary (`rust/app`) and preserve the modular structure under `rust/app/src/qfind/` (`params.rs`, `rule.rs`, `tables.rs`, `lookahead.rs`, `queue.rs`, `search.rs`, `dump.rs`, `sys.rs`). No BFS queue or `.dmp` layout changes are required.

### High-Level Execution & Dispatch Architecture

```text
CLI args (params.rs)
   │
   ▼
SearchContext::new()
   ├── Select TableMode: Pair (flat w<=K, compact w>K) vs Factored (w>=10)
   ├── Select LookaheadMode: Cone vs Split (w>=SPLIT_AUTO_WIDTH) vs Hybrid
   └── Allocate SplitCache (SoA: meta[N] + 128B-aligned sets[N]) lazily
   │
   ▼
PersistentPool (search.rs: main thread tid=0 + warm spin-then-park helpers)
   ├── bfs_precompute() ──► specialized lookahead kernel
   ├── process()        ──► queue.rs (single-hash is_visited + root fast-path)
   └── deepen()         ──► adaptive chunked work-stealing
                                │
                                ▼
                  dispatch_dfs(width, mode, depth, budgeted)
                    ├── (W in 5..=14, Pair/Factored/Split, DEPTH=3, !BUDGETED)
                    │     └── depth_first_single<W, MODE>()  [hot loop]
                    │           ├── inline stage-0 / lookahead kernel
                    │           └── #[inline(never)] cold paths (build_table,
                    │               save_extension, split miss, partial print)
                    └── dynamic fallback (W in 1..=4, DEPTH<3, Hybrid, -c cache)
```

### Component Designs (O1–O11 + Phase 0 Oracle)

#### 1. Phase 0: Verification Oracle & 4-Class Benchmark Harness
*   **`--features la-verify` (`rust/app/Cargo.toml`, `lookahead.rs`):** A compile-time Cargo feature mirroring C's `-DLA_VERIFY`. When enabled, `look_ahead()` runs both the active optimized lookahead (`look_ahead_fast_pair`, `look_ahead_fast_factored`, `look_ahead_c3`, or `look_ahead_split`) and `look_ahead_reference()` on every candidate, panicking with full row/phase diagnostics on any disagreement. Zero runtime overhead when the feature is off.
*   **Interleaved 4-class benchmark runner (`tools/bench_classes.sh`):** Runs `current/qfind` (`gcc -std=c11 -fopenmp -march=native -O3 -DINNER_SPLIT`) and `rust/app/target/release/qfind` in interleaved rounds (`C, R, C, R, ...`, default 5 rounds) across all four priority classes with the `< c/6` speed boundary, reporting median wall time, interquartile range (IQR), peak RSS, ship counts, and `perf stat -e instructions,cycles,branches,branch-misses,L1-dcache-load-misses,L1-icache-load-misses,LLC-load-misses`.

#### 2. Split-Lookahead Overhaul (Priority a & d, `w = 11–14`) — O1, O2, O10
*   **O1 — Active `aarch64` prefetch + hoisted allocation (`lookahead.rs`):**
    *   Hoist `SplitCache::get_or_alloc()` once at the top of `look_ahead_split` and pass `&SplitCacheTables` into both the prefetch loop and `memo_or`.
    *   Add `#[cfg(target_arch = "aarch64")]` prefetch via stable `core::arch::asm!("prfm pldl1keep, [{p}]", p = in(reg) ptr, options(readonly, nostack, preserves_flags))`.
    *   With the SoA layout below, prefetch both `meta_ptr` (16 B) and `set_ptr` (128 B: 1 line on Apple Silicon, 2× 64 B lines on `x86_64` / 64 B-line `aarch64`).
*   **O2 — SoA 128 B-aligned `SplitCache` + SIMD 1024-bit ops + early-exit intersection (`lookahead.rs`):**
    *   Replace the 144-byte `SplitCacheEntry { seq, key, set }` array with two parallel zero-committed (`alloc_zeroed`) arrays per half:
        ```text
        meta[N]:  [SplitMeta; N]                // 16 B each: { seq: AtomicU64, key: AtomicU64 } (4 slots / 64B line)
        sets[N]:  [Aligned128([AtomicU64; 16]); N] // 128 B each, #[repr(align(128))] (1 M-series / 2 x86 lines)
        ```
    *   Memory footprint is unchanged (`16 + 128 = 144 B` per slot; `1,152 MiB` at `2^22`), but tag misses never load the 128-byte set, and hits suffer zero cross-slot false sharing.
    *   Keep the exact lock-free seqlock protocol on `meta[slot].seq` (odd = writing, even > 0 = valid, 0 = empty; `Acquire`/`Release` fences + relaxed payload loads/stores).
    *   Implement 1024-bit `or_into`, `copy_from`, and `intersects` helpers with `#[cfg(target_arch = "aarch64")]` NEON (`vld1q_u64`/`vorrq_u64`/`vandq_u64`, 8× 128-bit ops), `#[cfg(target_arch = "x86_64")]` SSE2 baseline + runtime `is_x86_feature_detected!("avx2")` 256-bit path (4× 256-bit ops), and a portable scalar fallback.
    *   In `look_ahead_split`, compare `rows_l.len()` vs `rows_h.len()`: union the shorter side into `union_short` first; if `union_short` is all-zero, return `false` immediately without touching the longer side; otherwise stream each set from the longer side and return `true` as soon as `intersects(&set, &union_short)` is non-zero.
*   **O10 — Re-tuned auto crossovers under 10 GiB (`params.rs`):**
    *   After O1+O2 land, measure `w = 11` across `< c/6` searches; lower `SPLIT_AUTO_WIDTH` from `12` to `11` only if split beats factored cone on median wall time at `w = 11`.
    *   When `--split-cache-bits` and `-m` are not explicitly set by the user, scale default `split_cache_bits` to `23` (`2,304 MiB`, well under 10 GiB) at `w >= 13` if measured faster on `aarch64` Linux.

#### 3. Factored Cone Hoisting (Priority a & d, `w = 10–11`) — O5
*   In `look_ahead_fast_factored` (`lookahead.rs`) and `FactoredTables` (`tables.rs`), split `factored_inner` into:
    1.  A hoisted `FactoredInner23` descriptor computed once per `(row12, row13)` outside the `for &r11 in &keep11[..nk]` loop (holding `p23l`, `p23h`, `r12l`, `r12h`, `l13`, `h13`, `m23`, and the 4-element `s23l..t23l` / `s23h..t23h` offset slices).
    2.  An inner `factored_inner_with_23(&self, table22, r11, &desc23)` check executed per `r11`.
*   Convert the remaining `list12`, `list13`, `tables22_fac`, `tables23_fac`, and `keep11` accesses inside `look_ahead_fast_factored` to split-borrow unchecked indexing guarded by `debug_assert!` and `// SAFETY:`.

#### 4. Dedicated `triple_off == period` Fast Path (`c/3`, Priority b & d) — O3
*   When `triple_off == period` (every phase of `c/3`), `row13` is fixed to `cand` (a singleton) rather than a level-wide `list13`, while `table11`, `list12`, and `tables22` remain invariant across all sibling candidates at the same search level.
*   Add `look_ahead_c3_pair` and `look_ahead_c3_factored` (plus allow `look_ahead_split` to handle singleton `row13 = cand` at `w >= SPLIT_AUTO_WIDTH`):
    *   Stage 0: identical to `look_ahead_fast_*` (`table11` bit test on `cand`).
    *   Stage 1: build `list12` and `tables22` once per level in `LookaheadLevel` (skip `list13` and `tables23`).
    *   Per candidate: fetch `table23 = table_for(row_c2, cand)` once; iterate `i12` over `list12`, skip immediately if `!has_row(table23, row12)`, otherwise run the same `row22`/`row33` check (using `factored_inner` in factored mode).

#### 5. Full DFS-Pipeline `const`-Generic Specialization (All Classes a–d) — O4
*   Specialize `depth_first_single<const W: usize, const MODE: u8>` for `W in 5..=14` and `MODE in {PAIR, FACTORED, SPLIT}` (with `DEPTH = 3`, `BUDGETED = false`), dispatched once at the top of `deepen()` (and matching specialized lookahead dispatch in `bfs_precompute()`). Searches with `W in 1..=4`, `DEPTH < 3`, `Hybrid`, or `-c` cache use the dynamic fallback path.
*   Propagate `const W: usize` into `PairTables::bucket_find<W>`, `FactoredTables::{has_row<W>, rows<W>, factored_inner_with_23<W>}`, `look_ahead_fast_pair<W>`, `look_ahead_fast_factored<W>`, and `split_half_set<W, HIGH>`.
*   Mark cold paths (`build_table`, `save_extension`, `reload_extension`, `record_longest_partial`, `print_ship`, and `SplitCache` miss recomputation) `#[inline(never)]` so the active hot loop fits cleanly inside L1 I-cache. If `perf stat -e L1-icache-load-misses` shows an I-cache regression on any class, fall back cleanly to kernel-boundary specialization (keeping `depth_first_single` non-generic).

#### 6. Low-Width Pair Tables, Lookahead, Threading & Queue (Priorities a, b, c) — O6, O7, O8, O9, O11
*   **O6 — Flat-offset `PairTables` for small widths (`tables.rs`):** For `width <= FLAT_MAX_WIDTH` (benchmark each `w = 5..=9` to choose `FLAT_MAX_WIDTH`, expected `7` or `8`), store `[mask | off[2^w + 1] | data]` directly without `pre[]` or `bucket_rank` popcounts. `bucket_find` becomes two direct loads (`off[r]`, `off[r + 1]`).
*   **O7 — Pair-mode lookahead cleanup (`lookahead.rs`):**
    *   Store `list12` and `list13` in `LookaheadLevel` as zero-copy arena slices `(*const u16, usize)` (valid for the lifetime of `PairTables` since arena chunks are never moved or freed during a search) instead of copying into `Vec<u16>`.
    *   Remove the redundant `has_row` check on `table11` before `bucket_entries`.
    *   Add lazy negative memoization for `row12`: reserve a `DEAD_TABLE_PTR = 1 as *const u16` sentinel in `tables22_pair[i12]`; if `row12` has no `row13` in `list13` with `has_row(table23, row12)`, write `DEAD_TABLE_PTR` so all remaining sibling candidates at that level skip `i12` in O(1) without upfront goal-set overhead.
*   **O8 — Multi-threaded `deepen()` & DFS scratch (`search.rs`):**
    *   Replace `cursor.fetch_add(1)` in `deepen()` with adaptive chunk grabbing: `chunk = ((active_len - cur) / (8 * num_threads)).clamp(1, 16)` via a single `fetch_add(chunk)`, reducing atomic cache-line bouncing on cheap nodes while preserving tail load balance.
    *   Move `cand_src`, `cand_pos`, `cand_len`, and `path_rows` into `WorkerScratch` so they are reused across deepenings without re-allocating.
    *   Compute `node_depth` once per queue level in `deepen()` instead of walking parent pointers per node (important at `< c/6` where `depth` is large).
    *   Use unchecked DFS stack indexing bounded by `stack_len` (guarded by `debug_assert!` and `// SAFETY:`).
*   **O9 — BFS queue deduplication (`queue.rs`):**
    *   Short-circuit `same_state(0, b, r)` when `r != 0` to avoid walking `2 * period` (`14–24+` rows on `< c/6` searches) parent pointers on non-zero rows.
    *   Return `(bool, usize)` (visited flag + computed hash bucket index) from `is_visited()` so `set_visited()` reuses the slot instead of hashing the `2 * period` state window a second time.
*   **O11 — Fast table dedupe hashing & building (`tables.rs`):**
    *   Use direct `u64::from_le_bytes` chunk reads (rather than byte-by-byte `[0u8; 8]` copies) in `tableDedupe` hashing and unchecked inner loops in `build_table` to speed up table-build-heavy short searches (`c/2`, `c/3`, `2c/5`).

--------------------------------------------------------------------------------

## Alternatives Considered

### Alternative A: Separate Binaries per Search Class (e.g., `qfind-wide`, `qfind-fast`)

*   **Pros**: Each binary compiles only one table/lookahead mode, minimizing individual executable size and compile time.
*   **Cons**: Fragments CLI usage, deployment, benchmarking, and `.dmp` workflow across multiple executables while delivering no inner-loop codegen advantage over startup dispatch into `const`-generic kernels inside one binary.
*   **Reason for Rejection**: Rejected by author: a single binary with runtime-dispatched specialized internal kernels gives the same inner-loop specialization without operational fragmentation.

### Alternative B: Kernel-Boundary or Width-Bucket `const`-Generic Specialization (for O4)

*   **Pros**: Smaller binary size and faster `lto = "fat"` release builds than specializing `depth_first_single<W, MODE>` across all `(W, MODE)` pairs.
*   **Cons**: Width-bucket specialization leaves runtime shifts, masks, and non-power-of-two `offs_per_pair` multiplies inside `split_half_set` and `factored_inner` (hurting Priority a). Kernel-boundary specialization keeps the `CandSrc` enum branch and the `depth_first_single` → `look_ahead` call boundary on the ~70% stage-0 rejection path.
*   **Reason for Rejection**: Rejected by author: compile time and binary size are explicitly non-constraints relative to maximizing runtime speed across classes (a)–(d). Kernel-boundary specialization is retained only as a measured fallback if `perf stat` shows `L1-icache-load-misses` regressing under full DFS specialization.

### Alternative C: Padding `SplitCacheEntry` to 192 B or 256 B Instead of SoA

*   **Pros**: Keeps `seq`, `key`, and `set` in a single contiguous struct with simpler indexing and removes cross-slot false sharing.
*   **Cons**: Wastes 33–78% of `SplitCache` RAM for the same entry count (`1,536–2,048 MiB` instead of `1,152 MiB` at `2^22`), still loads the 128-byte payload line on tag misses, and reduces L2/L3 tag density by 4×.
*   **Reason for Rejection**: Rejected on memory-efficiency and cache-density grounds; SoA (`16 B meta` + `128 B aligned sets`) achieves exact cache-line alignment with zero extra RAM and 4× higher tag density.

### Alternative D: Re-Implementing Algorithmic Pruning Ideas from `current/CHANGES.md` §9

*   **Pros**: Ideas such as 4-generation lookahead, stage-0 next-row pruning, upfront per-level goal sets, `INNER_SPLIT2`, half-relaxed/exact split DFS, BDD queues, and persistent failed-state memos reduce node counts on paper.
*   **Cons**: Every one of these ideas was already implemented and measured in `current/CHANGES.md` §9 and proved either neutral within noise or slower (from 5% slower up to 2.3× slower).
*   **Reason for Rejection**: Rejected based on measured C results in `current/CHANGES.md` §9; effort is focused on mechanisms that change the actual cost model (such as lazy negative `row12` marking instead of upfront goal sets, and SoA + SIMD + prefetching on `SplitCache`).

### Alternative E: Relying on `RUSTFLAGS="-C target-cpu=native"` Alone

*   **Pros**: Zero code changes.
*   **Cons**: Already measured in `rust/CHANGES.md` §7 on `aarch64` Linux (`26.04 s` vs `25.87 s` on `tools/tests.sh`, within noise) because LLVM cannot auto-vectorize the 1024-bit seqlock operations, emit missing `aarch64` prefetches, or fix algorithmic gaps like `c/3` fallback and `factored_inner` recomputation.
*   **Reason for Rejection**: Rejected by measurement; explicit SIMD, prefetching, layout, and algorithmic changes are required.

--------------------------------------------------------------------------------

## Non-Functional Requirements

*   **Performance & Latency:** Minimum C parity on all four search classes; target 5–20%+ faster than `current/qfind.c` (`-DINNER_SPLIT`) measured by interleaved multi-run medians (`≥5` rounds) and `perf stat` instruction counts.
*   **Memory Ceiling:** Peak RSS must remain under **10 GiB** across all supported widths (`w = 1..=14`) with default options.
*   **Correctness & Safety:**
    *   Zero exhaustiveness regressions: 0 mismatches under `--features la-verify` across all 4 classes (including `-t 4 --split-cache-bits 8` seqlock collision stress tests).
    *   Every `unsafe` block/item must be guarded by `debug_assert!` where applicable and documented with a `// SAFETY:` comment.
    *   `cargo clippy --all-targets -- -D warnings` must pass cleanly at `rust-version = "1.97"`.
*   **Portability:** Must compile and pass tests on `aarch64` Linux, `x86_64` Linux, and Apple Silicon (`aarch64`) macOS using stable Rust (`>= 1.97`), with scalar fallbacks for any SIMD path.
*   **Backward Compatibility & Rollback:** `.dmp` checkpoint compatibility with `current/qfind.c` is preserved across all O1–O11 changes because the BFS queue layout is unchanged. Each phase (Phases 0–4) lands independently so any individual optimization that fails its `perf` / median benchmark gate can be reverted cleanly without affecting other phases.

--------------------------------------------------------------------------------

### Additional Resources

*   `rust/CHANGES.md` — Prior Rust port optimizations and before/after benchmarks vs C.
*   `current/CHANGES.md` — C optimization history, especially §3, §4, and §9 (rejected ideas).
*   `rust/DECISIONS.md` — Original whole-app port ADRs.

### Future Improvements

*   **Column-decomposed (LLSSS-style) solver for widths ≥ 13:** `current/CHANGES.md` §9 notes that 57–90% of expensive lookahead work goes into dead ends that die within 1–2 levels, and exploiting half-row redundancy without losing pruning requires matching overlap sequences column-by-column. Out of scope for this optimization pass.
*   **Profile-Guided Optimization (PGO) build script:** Optional release-build helper using `cargo-pgo` for users willing to run a two-stage build (C measured 0–9% gain with clang PGO in `current/CHANGES.md` §3.11).

--------------------------------------------------------------------------------

## Detailed Implementation Plan

Implementation proceeds in five gated phases (**Phase 0 → Phase 4**), landing and benchmarking each phase independently against `current/qfind` (`-DINNER_SPLIT`) so any regression is isolated immediately. Every file touched across all phases is listed below.

### Target Files to Create/Modify

#### 1. `rust/app/Cargo.toml` (Modify)
*   **Type / Scope**: Build & feature configuration (Phase 0).
*   **Rationale**: Exposes the compile-time differential verification oracle (`la-verify`) with zero overhead in default release builds.
*   **Proposed Changes**:
    *   Add `[features] default = []` and `la-verify = []`.
    *   Keep `rust-version = "1.97"`, `[profile.release]` (`lto = "fat"`, `codegen-units = 1`, `panic = "abort"`), and `[profile.dev]` (`opt-level = 2`).

#### 2. `tools/bench_classes.sh` (Create)
*   **Type / Scope**: Interleaved 4-class benchmark & `perf stat` harness (Phase 0).
*   **Rationale**: `tools/tests.sh` only tests widths 5–8 and runs non-interleaved single passes on a noisy host. A dedicated 4-class interleaved harness with `perf stat` is required to prove speedups on Priority (a) (`< c/6`, `w = 10–14`) and separate real gains from host jitter.
*   **Proposed Changes**:
    *   Accept optional flags for number of interleaved rounds (default `5`), class filter (`a|b|c|d|all`), and whether to attach `perf stat -e instructions,cycles,branches,branch-misses,L1-dcache-load-misses,L1-icache-load-misses,LLC-load-misses`.
    *   Run alternating `C` (`./qfind` built from `current/qfind.c -DINNER_SPLIT`) and `Rust` (`rust/app/target/release/qfind`) invocations across all four classes:
        *   **(a) `< c/6`, high width:** `c/7 w10 odd -t 4`, `c/7 w11 even -t 4`, `c/7 w12 even -t 4` (split), `c/8 w10 even -t 4`, `c/8 w12 even -t 4` (split) (using fixed-deepening or time/depth-bounded runs where full searches take hours).
        *   **(b) `>= c/6`, low width:** `c/2 w7 odd -t 1`, `c/3 w6 even -t 1`, `c/3 w7 odd -t 4`, `c/4 w7 odd -t 4`, `c/5 w8 odd -t 4`, `2c/5 w8 odd -t 1`, `c/6 w7 even -t 4`.
        *   **(c) `< c/6`, low width:** `c/7 w6 odd -t 1`, `c/7 w7 even -t 4`, `c/8 w6 odd -t 1`, `c/9 w6 odd -t 1`.
        *   **(d) `>= c/6`, high width:** `c/3 w10 even -t 4`, `c/4 w10 odd -f 1 -t 4 --tables factored --lookahead-method split`, `c/5 w11 even -t 4`, `c/5 w12 even -t 4`, `c/6 w10 odd -t 4`.
    *   Compute and print median wall time, IQR, percent delta vs C, peak RSS, instruction-count delta, and verify matching ship counts / max depth on every completed search.

#### 3. `rust/app/src/qfind/lookahead.rs` (Modify)
*   **Type / Scope**: Core lookahead engine, `SplitCache`, SIMD 1024-bit ops, `c/3` fast path, and `la-verify` oracle (Phases 0, 1, 2, 3, 4).
*   **Rationale**: Accounts for ~70–85% of total runtime across all four search classes; houses the missing `aarch64` prefetch (O1), unaligned 144 B `SplitCacheEntry` (O2), `c/3` fallback (O3), unhoisted `factored_inner` call (O5), `const`-generic lookahead kernels (O4), and pair-mode copies/redundant checks (O7).
*   **Proposed Changes**:
    *   **Phase 0 (`la-verify`):** Under `#[cfg(feature = "la-verify")]`, wrap `look_ahead()` so every call cross-checks the active fast/split/`c/3` result against `look_ahead_reference()` and panics with diagnostic context on mismatch.
    *   **Phase 1 (O1, O3, O5):**
        *   Add `prefetch_line(ptr: *const u8)` helper supporting `x86_64` (`_mm_prefetch`) and `aarch64` (inline `prfm pldl1keep, [{p}]` with `options(readonly, nostack, preserves_flags)`), with no-op fallback on other targets. Hoist `SplitCache::get_or_alloc()` once at the top of `look_ahead_split` above both prefetching and lookups.
        *   Implement `look_ahead_c3_pair` and `look_ahead_c3_factored` for `triple_off == period` (`row13 == cand`), reusing `LookaheadLevel`'s cached `table11`, `list12`, and `tables22`, and filtering `list12` via the single `table23(row_c2, cand)`. Extend `look_ahead_split` to accept singleton `row13 = cand` when `triple_off == period`.
        *   Update `look_ahead_fast_factored` to build `FactoredInner23` once per `(row12, row13)` outside the `keep11` loop and call `factored_inner_with_23` per `r11`, using split-borrow unchecked indexing for `list12`/`list13`/`tables22_fac`/`tables23_fac`/`keep11`.
    *   **Phase 2 (O2):**
        *   Refactor `SplitCacheTable` from AoS (`SplitCacheEntry`) to SoA: `meta: *mut SplitMeta` (`#[repr(C, align(16))]` `{ seq: AtomicU64, key: AtomicU64 }`) and `sets: *mut Aligned128` (`#[repr(C, align(128))]` `([AtomicU64; 16])`), both allocated via `alloc_zeroed` and freed in `Drop`. Preserve the exact seqlock state machine (`seq == 0` empty, odd writing, even valid).
        *   Prefetch `meta_ptr` and `set_ptr` (plus `set_ptr.add(64)` on 64-byte-line targets) in `look_ahead_split`.
        *   Add SIMD 1024-bit helpers (`set_or_into`, `set_intersects`, `set_is_zero`, `set_load_relaxed`, `set_store_relaxed`) with `aarch64` NEON (`std::arch::aarch64`), `x86_64` SSE2 + runtime-detected AVX2 (`#[target_feature(enable = "avx2")]`), and a portable scalar fallback.
        *   Update `look_ahead_split` to union the shorter of `(rows_l, rows_h)` first; if zero, return `false`; otherwise stream sets from the longer side and return `true` on the first non-zero intersection. Mark the cache-miss recomputation helper `#[inline(never)]`.
    *   **Phase 3 (O4):**
        *   Add `const W: usize` generic parameters to `look_ahead_fast_pair<W>`, `look_ahead_fast_factored<W>`, `look_ahead_c3_pair<W>`, `look_ahead_c3_factored<W>`, `look_ahead_split<W>`, and `split_half_set<W, HIGH>` (specialized for `DEPTH = 3`, `BUDGETED = false`, with dynamic fallback for `W in 1..=4`, `DEPTH < 3`, `Hybrid`, and `-c` cache).
    *   **Phase 4 (O7):**
        *   Replace `list12: Vec<u16>` / `list13: Vec<u16>` copies in `LookaheadLevel` (pair mode) with zero-copy arena slice pairs `(*const u16, usize)`.
        *   Remove the redundant `has_row` call on `table11` before `bucket_entries`.
        *   Introduce `DEAD_TABLE_PTR = 1 as *const u16` sentinel in `tables22_pair` for lazy negative `row12` memoization when no `row13` in `list13` satisfies `has_row(table23, row12)`.
    *   **Unit tests:** Add unit tests covering SIMD vs. scalar 1024-bit ops, SoA seqlock layout/alignment (`size_of::<SplitMeta>() == 16`, `align_of::<Aligned128>() == 128`), and `c/3` lookahead parity against `look_ahead_reference`.

#### 4. `rust/app/src/qfind/tables.rs` (Modify)
*   **Type / Scope**: `PairTables` and `FactoredTables` storage and lookup kernels (Phases 1, 3, 4).
*   **Rationale**: Eliminates invariant recomputation inside `factored_inner` (O5), enables `const W` constant-folding of bitmask/stride math (O4), removes `bucket_rank` popcount latency on small widths (O6), and speeds up table dedupe hashing/building (O11).
*   **Proposed Changes**:
    *   **Phase 1 (O5):** Add `pub struct FactoredInner23` and split `FactoredTables::factored_inner` into `prepare_inner_23(&self, table23, row12, row13) -> Option<FactoredInner23>` and `factored_inner_with_23(&self, table22, r11, desc: &FactoredInner23) -> bool`.
    *   **Phase 3 (O4):** Add `const W: usize`-specialized methods (`bucket_find<W>`, `has_row<W>`, `rows<W>`, `prepare_inner_23<W>`, `factored_inner_with_23<W>`) where `half_bits`, `low_mask`, `high_shift`, `offs_per_pair`, and `MASKWORDS` are compile-time constants (eliding `pre` array loads when `W <= 6`). Keep `build_table` marked `#[cold]` and `#[inline(never)]`.
    *   **Phase 4 (O6, O11):**
        *   Add a flat-offset layout mode in `PairTables` (`flat_offsets: bool`, enabled for `width <= FLAT_MAX_WIDTH` after per-width benchmarking across `w = 5..=9`), storing `[mask | off[2^w + 1] | data]` and using 2-load `bucket_find_flat` without `pre[]` or `popcnt`.
        *   Replace byte-copy `tableDedupe` hashing with direct `u64::from_le_bytes` chunk reads (keeping `qfind-pure-rs::qfind_hash_table_bytes` intact for C-ABI gate compatibility) and switch remaining inner loops in `build_table` to unchecked indexing with `debug_assert!` and `// SAFETY:`.

#### 5. `rust/app/src/qfind/search.rs` (Modify)
*   **Type / Scope**: Parallel deepening, `depth_first_single`, and `bfs_precompute` dispatch (Phases 3, 4).
*   **Rationale**: Eliminates per-candidate `CandSrc` enum dispatch and lookahead call overhead via full DFS-pipeline specialization (O4), removes atomic `fetch_add(1)` contention in `deepen()`, and avoids per-deepening buffer reallocations and per-node parent walks (O8).
*   **Proposed Changes**:
    *   **Phase 3 (O4, O8):**
        *   Specialize `depth_first_single<const W: usize, const MODE: u8>` for `W in 5..=14` and `MODE in {PAIR, FACTORED, SPLIT}`, dispatched once at the top of `deepen()` (with matching specialized lookahead dispatch in `bfs_precompute()`). Mark `save_extension`, `reload_extension`, `record_longest_partial`, and ship output helpers `#[inline(never)]`.
        *   If `perf stat -e L1-icache-load-misses` detects an I-cache regression compared to kernel-boundary dispatch, switch `depth_first_single` back to non-generic while retaining `<W>` on the lookahead/table kernels.
        *   Replace `cursor.fetch_add(1)` in `deepen()` with adaptive chunk claiming (`chunk = ((active_len.saturating_sub(cur)) / (8 * num_threads)).clamp(1, 16)`).
        *   Move `cand_src`, `cand_pos`, `cand_len`, and `path_rows` into `WorkerScratch` for reuse across deepenings; compute `node_depth` once per queue level in `deepen()`; use unchecked stack indexing bounded by `stack_len`.

#### 6. `rust/app/src/qfind/queue.rs` (Modify)
*   **Type / Scope**: BFS queue duplicate detection (Phase 4).
*   **Rationale**: Cuts duplicate-detection hashing in half and eliminates unnecessary `2 * period` (`14–24+` row on `< c/6`) parent-pointer walks on non-zero rows (O9).
*   **Proposed Changes**:
    *   In `same_state(a, b, r)`, short-circuit immediately when `a == 0 && r != 0` (the root state's rows are all zero).
    *   Change `is_visited()` to return `(bool, usize)` (visited flag + hash bucket index) and update `set_visited()` to accept the precomputed bucket index instead of recomputing `seen_hash_index`.

#### 7. `rust/app/src/qfind/params.rs` (Modify)
*   **Type / Scope**: Auto-mode crossover constants and default `split_cache_bits` scaling (Phase 2).
*   **Rationale**: Re-tunes `SPLIT_AUTO_WIDTH` and `split_cache_bits` once O1+O2 shift the split-vs-cone performance curve under the 10 GiB RAM budget (O10).
*   **Proposed Changes**:
    *   Adjust `SPLIT_AUTO_WIDTH` (from `12` to `11` only if Phase 2 benchmarks confirm split beats factored cone at `w = 11` for `< c/6`).
    *   When `--split-cache-bits` and `-m` are unset, scale default `split_cache_bits` to `23` (`2,304 MiB`) for `w >= 13` if measured faster on `aarch64` Linux and system RAM allows.

#### 8. `rust/CHANGES.md` (Modify)
*   **Type / Scope**: Optimization log & benchmark record (updated after each phase).
*   **Rationale**: Keeps the Rust optimization changelog accurate with `[measured]` and `[verified]` before/after numbers across all four search classes (a)–(d), `perf` instruction deltas, and any rejected or adjusted crossovers (e.g., `FLAT_MAX_WIDTH`, `SPLIT_AUTO_WIDTH`).

---

### Verification Plan

*   **Compilation & Build (all platforms/features):**
    *   `cargo build --release --manifest-path rust/app/Cargo.toml`
    *   `cargo build --release --features la-verify --manifest-path rust/app/Cargo.toml`
    *   Verify cross-compilation/feature guards for `aarch64` (NEON + `prfm`), `x86_64` (SSE2/AVX2 + `_mm_prefetch`), and scalar fallback.
*   **Static Analysis & Linting (MSRV 1.97):**
    *   `cargo fmt --manifest-path rust/app/Cargo.toml --check`
    *   `cargo clippy --manifest-path rust/app/Cargo.toml --all-targets --all-features -- -D warnings`
    *   Audit every new `unsafe` block/item for an immediately preceding `// SAFETY:` comment and matching `debug_assert!`.
*   **Unit Tests:**
    *   `cargo test --manifest-path rust/app/Cargo.toml --bin qfind` (existing 6 tests + new SIMD/scalar parity, SoA alignment, and `c/3` lookahead unit tests).
*   **Differential Exhaustiveness Gate (`--features la-verify`):**
    *   Run the `la-verify` release binary across representative searches from all 4 classes — including `c/3` (`triple_off == period`), `c/7 w10–12`, `c/5 w8`, `c/6 w7`, and multi-threaded cache-collision stress runs (`-t 4 --split-cache-bits 8`). Must report **0 mismatches**.
*   **Equivalence & `.dmp` Interoperability:**
    *   Run `./tools/tests.sh rust/app/target/release/qfind` and verify identical ship counts and max depths vs `./qfind`.
    *   Verify `.dmp` save/reload round-trip between `current/qfind` and `rust/app/target/release/qfind`.
    *   Run `rust-anything app replay . --build rust/app/target/release/qfind` after Phases 1, 3, and 4 (expecting 341/341 exact passes on all order-preserving optimizations; if Phase 2 O10 changes `auto` crossovers, verify all ship-set outputs match).
*   **Performance Proof (Interleaved Medians + `perf stat`):**
    *   Run `./tools/bench_classes.sh` (≥5 interleaved rounds) after each phase against `./qfind` (`current/qfind.c -DINNER_SPLIT`).
    *   Success criteria: at least C parity on every class (a)–(d), target 5–20%+ faster on median wall time and `perf` instruction count (prioritized a → b → c → d), `L1-icache-load-misses` non-regressive under O4, and peak RSS `< 10 GiB`.

--------------------------------------------------------------------------------

*Drafted with EGM*
