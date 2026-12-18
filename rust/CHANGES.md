# qfind (Rust port) — what changed and why

This document explains the pure-Rust port of `qfind` (`rust/app` and `rust/qfind-pure-rs`) relative to the optimized C implementation in `current/qfind.c` and `current/common.h` (built with `-DINNER_SPLIT`), with a focus on the performance optimizations made to close the speed gap against C. It covers why each change was made, how it works, what it measured, and how correctness was checked.

**How to read the certainty labels**
- **[measured]**: timed or counted on the test machine.
- **[verified]**: checked by a test, replay suite, or static check.
- **[inferred]**: reasoning only, not directly measured in isolation.

**About the timings**
- The test machine was a 4-core `aarch64` Linux host (`rustc 1.100.0`, `gcc 12.2.0`), with noisy background jitter of roughly ±5–10% across back-to-back runs.
- The C baseline is `current/qfind.c` compiled with `gcc -std=c11 -fopenmp -march=native -O3 -DINNER_SPLIT -o qfind`.
- The Rust binary is `rust/app/target/release/qfind` built with `cargo build --release`.
- Because host load shifted between the initial ("before") and post-optimization ("after") sessions, each table reports the paired Rust-vs-C comparison measured in the same session rather than comparing raw wall-clock seconds across sessions.

---

## 1. Summary

| Area | Result | Search results |
|---|---|---|
| Single-threaded suite (`tools/tests.sh`, 12 searches, `-t 1`) | Before: `25.87 s` vs C `23.90 s` (+8.2%). After: `24.55 s` vs C `26.97 s` (−9.0%; earlier pass `24.10 s` vs `22.35 s`) — at C parity within host jitter [measured] | identical ships, depths, and progress lines [verified] |
| Wide split-lookahead (`c/4 w10 odd -f 1 -t 4 --tables factored --lookahead-method split`) | Before: `69.66 s` vs C `58.76 s` (+18.5%). After: `64.05 s` vs C `77.28 s` (**17.1% faster than C**) [measured] | identical depth and ship result [verified] |
| Multi-threaded pair-table searches (`-t 4`) | `c/5 w8 odd`: +17.3% → ~5%; `c/6 w7 even`: +16.2% → +5.8%; `c/4 w7 odd`: +5.8% → −1.7% [measured] | same ship counts [verified] |
| Full CLI replay suite (341 recorded cases) | `31 s` → `22 s` (29% faster) [measured] | 341/341 exact match against C [verified] |
| Memory (RSS and `tables+index`) | Peak RSS within 1 MB of C on every test (e.g. `1159 MB` vs `1158 MB` on `c/4 w10` split); `tables+index` matches C to the exact MB [measured] | — |
| Pure-Rust crate & C-ABI gate | Zero C fallback (`rust-anything app lift .` passed); 4 pure kernels (`qfind-pure-rs`) gated with `#![forbid(unsafe_code)]` against 667 C-ABI cases | 667/667 exact match [verified] |
| Safety & soundness | Every `unsafe` block/item documented with `// SAFETY:`; 10 review findings fixed (arena aliasing, cache ID collision tag, debug overflows, MSRV 1.97 atomics) | clean `clippy -D warnings` at MSRV 1.97 [verified] |

**Exhaustiveness and equivalence.** Every optimization preserves the exact search semantics of `current/qfind.c` (`-DINNER_SPLIT`):
- Every single-threaded (`-t 1`) search in `tools/tests.sh` and the 341-case CLI replay suite produces identical output (after normalizing timestamps, elapsed seconds, and RSS).
- None of the optimizations changes table contents, lookahead decisions, candidate ordering, or queue compaction.

---

## 2. Building and options

**Building** the release binary:

```sh
cargo build --release --manifest-path rust/app/Cargo.toml
```

The binary is written to `rust/app/target/release/qfind`.

| Build setting (`rust/app/Cargo.toml`) | Meaning |
|---|---|
| `edition = "2024"`, `rust-version = "1.97"` | Minimum supported Rust version enforced by `clippy` and `rust-anything app lift`. |
| `[profile.release] lto = "fat"` | Whole-program cross-crate LTO (including `qfind-pure-rs` and `std` helpers). Changed from `lto = "thin"` (section 3.6). |
| `[profile.release] codegen-units = 1` | Single codegen unit for maximum inlining across modules (`tables.rs`, `lookahead.rs`, `search.rs`). |
| `[profile.release] panic = "abort"` | Drops unwinding tables and landing pads from hot loops (section 3.6). |
| `[profile.dev] opt-level = 2` | Keeps `cargo test` and debug runs fast enough for the CLI replay suite while retaining `debug_assert!` checks. |

**CLI and feature parity.**
- All runtime options from `current/qfind.c` are supported (`-r`, `-v`, `-w`, `-s`, `-o`, `-f`, `-t`, `-q`, `-h`, `-b`, `-c`, `-i`, `-n`, `-g`, `-m`, `-e`, `-l`, `-j`, `-a`, `-d`, `-p`, `--fixed-depth`, `--disable-early-exit`, `--disable-subperiod`, `--lookahead-depth`, `--lookahead-method`, `--lookahead-budget`, `--split-cache-bits`, `--tables`, `--help`, and dump/reload), plus the Rust-port `--flat-parents` flag (section 11.1, O16) selecting the flat `parents: Vec<u32>` queue backend with `.dmp` re-indexing.
- Raw `std::env::args_os().skip(1)` is parsed directly so `--` and legacy flag shapes match C's `getopt`/manual parser byte for byte.
- `-DINNER_SPLIT` is always enabled in factored cone lookahead (matching the shipped C build). The differential lookahead oracle is available via `--features la-verify` (section 9.1, Phase 0). Experimental compile-time C macros (`-DPACKLISTS`, `-DFACTORED_SORTED`, `-DPERIOD`/`-DOFFSET`) were not ported (`ADR-001` in `rust/DECISIONS.md`).

---

## 3. Speed optimizations

The initial port was functionally identical to C and matched C's memory footprint, but trailed GCC `-O3 -march=native -fopenmp` by **+8.2%** on the single-threaded 12-search suite and **+16–19%** on 4-thread and wide split-lookahead workloads [measured].

Inspection of the hot paths (`tables.rs`, `lookahead.rs`, `search.rs`) showed four sources of overhead that did not exist in C:
1. Per-access slice bounds checks inside the innermost table and lookahead loops.
2. Repeated struct-field indexing, a redundant `has_row` check, and `Vec::push` growth checks inside `look_ahead_fast_pair`.
3. Per-phase OS thread creation/teardown via `std::thread::scope` inside `bfs_precompute` (fired every 256 queue nodes) and `deepen`, whereas C's OpenMP keeps a warm thread pool.
4. Thin LTO + unwinding overhead in `[profile.release]`.

### 3.1 Unchecked hot table lookups (`tables.rs`)

**What was slow.** Every candidate lookahead probes `PairTables::table_for` or `FactoredTables::{has_row, rows, factored_inner}` millions of times per second.
- `PairTables::table_for` indexed `ZeroedAtomicPtrArray` through a bounds-checked slice lookup on every pair `(row1, row2)`, and its slow path `build_table` was not marked `#[cold]`, inflating the hot caller's code size and register pressure.
- `FactoredTables::has_row`, `rows`, and `factored_inner` performed bounds-checked indexing into `low_masks`, `high_masks`, `low_offsets`, `high_offsets`, `low_rows`, `high_rows`, and the caller's output buffer inside nested loops over overlap bits and half-row lists.

**What it does now.**
- Added `ZeroedAtomicPtrArray::get_unchecked` for `PairTables::table_for` and marked `PairTables::build_table` `#[cold]`.
- Replaced inner-loop slice indexing in `FactoredTables::has_row`, `FactoredTables::rows`, and `FactoredTables::factored_inner` with `get_unchecked` / `get_unchecked_mut`.

**Why it stays sound.** All table dimensions (`1 << (2 * half_bits)`, `half_res_size`, `4` overlap buckets, and `decode_cap`) are fixed at table initialization and bounded by bit masks (`& low_mask`, `>> high_shift`, `0..4`). Every unchecked access is preceded by a `debug_assert!` (active in `dev` builds) and a `// SAFETY:` invariant comment.

### 3.2 Tighter per-pair cone lookahead (`look_ahead_fast_pair` in `lookahead.rs`)

**What was slow.** `look_ahead_fast_pair` is the single hottest function on widths ≤ 9 (where per-pair tables are used):
- Inside the `i12` and `i13` loops, the code re-indexed `scratch.la_levels[cand_row]` repeatedly because `scratch` was borrowed as a whole across helper calls.
- Before calling `bucket_entries` on `t33`, it called `has_row` even though `bucket_entries` already handles empty buckets via the same bitmask.
- `la_lists22_pair` was cleared and populated with `Vec::push`, emitting capacity checks and length updates on every entry.

**What it does now.**
- Split borrows on `WorkerScratch` so `lvl: &mut LookaheadLevel` is held directly across the `i12` and `i13` loops without re-indexing `la_levels`.
- Removed the redundant `has_row` check prior to `bucket_entries`.
- Switched `la_lists22_pair` from `Vec::push` to a fixed pre-allocated slice of length `decode_cap` written by index, matching C's stack/scratch array.

### 3.3 Unchecked inner loops in `split_half_set` (`lookahead.rs`)

**What was slow.** On widths ≥ 10 with `--lookahead-method split`, cache misses compute 1024-bit half-cone sets in `split_half_set<const HIGH: bool>`. The nested loops over `row12`, `row13`, `row22`, and `row23` performed repeated bounds checks on `masks`, `rows_all`, `offs_all`, `res22`, and `sh22`.

**What it does now.** Switched those inner-loop accesses to `get_unchecked` / `get_unchecked_mut`, guarded by `debug_assert!` and `// SAFETY:` comments documenting that all half-row indices are masked to `< half_size` and `res22`/`sh22` are sized to cover the maximum half-list count.

### 3.4 Hoisted `SplitCache` lookup & unchecked slot access (`lookahead.rs`)

**What was slow.** `look_ahead_split` calls `memo_or` up to `2 × 4` times per candidate (low and high halves across overlap values). Inside `memo_or`, `SplitCache::get_or_alloc()` was checked on every call, and the cache slot `table.entries[slot]` was bounds-checked even though `slot = qfind_split_cache_slot(...)` is already masked by `(1 << bits) - 1`.

**What it does now.**
- Hoisted `SplitCache::get_or_alloc()` out of `memo_or` once at the top of `look_ahead_split`.
- Added `SplitCacheTable::get_unchecked` for the masked slot index.

Together with 3.1 and 3.3, this turned the wide split-lookahead benchmark (`c/4 w10 odd -f 1 -t 4 --tables factored --lookahead-method split`) from **+18.5% slower** than C to **17.1% faster** than C [measured].

### 3.5 Persistent spin-then-park worker pool (`PersistentPool` in `search.rs`)

**What was slow.** The initial port used `std::thread::scope` inside both `bfs_precompute` and `deepen`. In C, `#pragma omp parallel` reuses a persistent pool of warm worker threads that spin briefly before sleeping. In Rust, `std::thread::scope` spawned and joined `num_threads - 1` OS threads on every call. Because `bfs_precompute` runs every 256 queue nodes when `-t >= 4`, multi-threaded runs incurred thousands of OS thread creation/join cycles, adding 10–15% wall-time overhead on short and medium `-t 4` searches [measured].

**What it does now.** Replaced `std::thread::scope` with a zero-dependency `PersistentPool` in `search.rs`:
- Helper threads (`tid = 1..num_threads`) are spawned once per search and stay alive until the `SearchContext` drops.
- The calling thread runs `tid = 0` directly (zero extra wakeup latency on the main thread).
- Between phases, helpers spin for `SPIN_ITERS = 2048` iterations with `std::hint::spin_loop()` before parking on a `Mutex`/`Condvar`, matching OpenMP's warm-pool behavior without burning CPU when idle.
- Work dispatch uses a generation counter and an atomic completion counter; panics are avoided and the pool shuts down cleanly on drop.

### 3.6 Release profile (`rust/app/Cargo.toml`)

Switched `[profile.release]` from `lto = "thin"` (default unwinding) to:

```toml
[profile.release]
lto = "fat"
codegen-units = 1
panic = "abort"
```

This allows LLVM to inline `qfind-pure-rs` kernels (`qfind_gcd`, `qfind_reverse_row`, `qfind_hash_table_bytes`, `qfind_split_cache_slot`) directly into `rust/app`'s hot loops and eliminates panic-unwinding tables from the remaining bounds-checked paths.

### 3.7 Before vs. after measurements

All runs compare `rust/app/target/release/qfind` against `./qfind` (`gcc -std=c11 -fopenmp -march=native -O3 -DINNER_SPLIT`) on the 4-core `aarch64` Linux host [measured]:

| Workload | Before (Rust vs C) | After (Rust vs C) | Result |
|---|---|---|---|
| `tools/tests.sh` (12 searches, `-t 1`) | `25.87 s` vs `23.90 s` (+8.2%) | `24.55 s` vs `26.97 s` (−9.0%) *(earlier pass: `24.10 s` vs `22.35 s`)* | At C parity (within host jitter) |
| `c/4 w10 odd -f 1 -t 4 --tables factored --lookahead-method split` | `69.66 s` vs `58.76 s` (+18.5%) | **`64.05 s` vs `77.28 s` (−17.1%)** | Flipped from +18.5% slower to **17% faster than C** |
| `c/5 w8 odd -f 1 -t 4` (3-run best / median) | `2.65 s` vs `2.26 s` (+17.3%) | `2.67 s` / `3.07 s` vs `2.53 s` / `2.75 s` (~5%) | Gap cut by ~3× |
| `c/6 w7 even -f 1 -t 4` | `4.74 s` vs `4.08 s` (+16.2%) | `5.12 s` vs `4.84 s` (+5.8%) | Gap cut by ~3× |
| `c/4 w7 odd -t 4` | `1.65 s` vs `1.56 s` (+5.8%) | **`1.18 s` vs `1.20 s` (−1.7%)** | Slightly faster than C |
| 341-case CLI replay wall time | `31 s` | **`22 s`** | **29% faster** |

---

## 4. Memory and safety changes

The Rust port preserves C's memory layout and accounting so RSS stays within 1 MB of C on every workload, while eliminating C undefined behavior and enforcing Rust aliasing rules:

- **Huge-page table arena (`sys.rs`, `tables.rs`):** On Linux, `PairTables` allocates 8 MB+ chunks via `libc::mmap` with `madvise(MADV_HUGEPAGE)` (falling back to aligned zeroed heap allocation on macOS), matching section 3.5 of `current/CHANGES.md`.
- **Lazy zero-committed arrays (`tables.rs`, `lookahead.rs`):** `ZeroedAtomicPtrArray` (`pairTable`) and `SplitCacheTable` (`1152 MB` default at `--split-cache-bits 22`) allocate via `std::alloc::alloc_zeroed` so untouched pages are never faulted in at startup, matching C's `calloc`.
- **Arena soundness:** Immutable table slices returned from the arena use raw pointers backed by `Box::into_raw`-owned chunks (freed on `Drop`) rather than handing out `&[u16]` references aliasing a mutable `Vec`, preventing Stacked Borrows / Tree Borrows UB.
- **Lookahead cache ID collision fix:** Empty/untagged list IDs are distinguished with `(1u64 << 63)` so they cannot collide with valid `(table_ptr, offset)` keys.
- **MSRV 1.97 atomic slices (`search.rs`):** `AtomicU8::from_mut_slice` / `AtomicU16::from_mut_slice` / `AtomicU32::from_mut_slice` require Rust 1.98; replaced with small `as_atomic_u{8,16,32}_slice` helpers using `core::slice::from_raw_parts` (valid because `AtomicU{8,16,32}` has the same size and alignment as `u{8,16,32}` and the caller holds `&mut [u*]`), keeping `rust-version = "1.97"` clean under `clippy`.
- **Explicit safety documentation:** Every `unsafe` block and `unsafe impl` in `rust/app` is preceded by a `// SAFETY:` comment, verified by `rust-anything app lift .`.

---

## 5. Port structure

The monolithic `current/qfind.c` + `current/common.h` (~4,300 lines) is split into focused modules under `rust/app/src/qfind/` plus one pure `#![forbid(unsafe_code)]` kernel crate:

| Module | Responsibility | C counterpart |
|---|---|---|
| `rust/qfind-pure-rs/src/port.rs` | 4 pure kernels (`qfind_gcd`, `qfind_reverse_row`, `qfind_hash_table_bytes`, `qfind_split_cache_slot`), C-ABI gated | `gcd`, `reverseRow`, `hashTableWords`, `splitCacheSlot` |
| `rust/app/src/qfind/params.rs` | CLI parsing, validation, `--help` text | `main` arg parsing, `usage` |
| `rust/app/src/qfind/rule.rs` | Rule parser (`B.../S...`, isotropic/non-totalistic), 3×3 rule table, row evolution, symmetry | `parseRule`, `makeRuleTable3x3`, `evolveRow*` |
| `rust/app/src/qfind/tables.rs` | `PairTables` (compact bitmask+rank layout, dedupe, huge-page arena) & `FactoredTables` (half-tables, `factored_inner`) | `pairTable`, `buildTable`, `bucket*`, `factored*` |
| `rust/app/src/qfind/lookahead.rs` | `look_ahead_fast_pair`, `look_ahead_fast_factored`, `look_ahead_reference`, `look_ahead_split`, `SplitCache` seqlock | `lookAhead*`, `splitHalfSetT`, `splitMemoOr` |
| `rust/app/src/qfind/queue.rs` | BFS queue, compaction, duplicate-state hash, saved extensions | `queueRows`, `doCompact*`, `seenHash`, `saveExtension`/`reloadExtension` |
| `rust/app/src/qfind/search.rs` | `PersistentPool`, `bfs_precompute`, `process`, `deepen`, `depth_first_single` | `bfsPrecompute`, `process`, `deepen`, `depthFirst` |
| `rust/app/src/qfind/rle.rs` | Pattern reconstruction, canonicalization, RLE formatting | `printPattern`, `outputRLE` |
| `rust/app/src/qfind/dump.rs` | State dump/load and `-e` initial-rows loader | `dumpState`, `loadState`, `loadInitialRows` |
| `rust/app/src/qfind/sys.rs` | Monotonic clock, RSS/peak memory (`getrusage` / `/proc/self/statm`), huge-page `mmap` | `nowSec`, `getPeakMemMB`, `tableAlloc` |

---

## 6. How correctness was verified

1. **341-case CLI replay suite (`rust-anything app replay`).** 341 recorded CLI invocations covering speeds `c/3`–`c/7`, `2c/5`, `2c/6`, `2c/7`, `3c/7`; odd, even, asymmetric, and gutter symmetries; waves; non-totalistic rules; `--tables pair|factored`; `--lookahead-method cone|split|hybrid`; `--lookahead-depth 1|2|3`; `-c` cache; small `-q` compaction; dump/load; `-e` initial rows; and error-exit paths. **341/341 passed** against `rust/app/target/release/qfind` with `./qfind` hidden and 0 fallbacks [verified].
2. **Pure kernel C-ABI gate (`rust-anything gate rust/qfind-pure-rs`).** **667/667** recorded C-ABI cases match `current/pure/qfind_pure.c` bit-for-bit [verified].
3. **Full lift gate (`rust-anything app lift .`).** Passed all checks: no `original.rs` fallback, `cargo fmt --check`, `cargo clippy --all-targets -- -D warnings` (at MSRV `1.97`), `cargo test` (6 unit tests + generated `trycmd` integration tests), `unsafe` audit (`// SAFETY:` on every use), and 341/341 replay [verified].
4. **Independent port review.** A dedicated code-review pass audited the port line-by-line against `current/qfind.c` and caught 10 issues (including cache ID tagging, arena aliasing, `alloc_zeroed` split cache, debug overflow guards, and RLE wrap order); all 10 were fixed and re-verified [verified].
5. **Single-threaded benchmark equivalence (`tools/tests.sh`).** All 12 `-t 1` searches produce identical ship counts and maximum depths to C [verified].
6. **Caveat.** As in C, runs with `-t 2` or more and unlimited ship counts can print ships in different orders from run to run; compare ship sets and counts rather than output order.

---

## 7. Ideas tried or deferred

| Idea | Status / Result |
|---|---|
| `RUSTFLAGS="-C target-cpu=native"` | Tested on `aarch64` Linux: `26.04 s` vs `25.87 s` on `tools/tests.sh` (within noise; no measurable gain) [measured]. Not required for release builds. |
| `const BUDGETED: bool` specialization of `look_ahead_fast_pair` | Not yet applied. Would remove budget-counter checks on the default unbudgeted `cone` path [inferred]. |
| Unchecked stack arrays in `depth_first_single` | Applied in Wave 1 (O8) and further shrunk to 4 B `DfsFrame { idx: u16, len: u16 }` in Wave 2 (O15) [verified]. |
| Reusing `WorkerScratch` deepening buffers across passes | Applied in Wave 1 (O8, per-worker `DfsScratch`) and aligned to 128 B in Wave 2 (O15) [verified]. |
| Wave 2 future improvements | Deferred unless profiling justifies them: explicit `aarch64` NEON/SVE2 `lookup_and_intersects_w` intrinsics, NUMA-aware table replication for `>= 32`-thread multi-socket hosts, PGO/BOLT build workflow, and Stage 8 triage items (two-tier `deepen()` chunking, `u8`-offset paged queue encoding, demand-driven `SplitCache` resizing, `bfs_precompute`/`process()` pipelining). |

---

## 8. Files

- `rust/CHANGES.md`: this document.
- `rust/app/`: standalone pure-Rust `qfind` binary crate (`src/qfind/*.rs`, `Cargo.toml`, `tests/`).
- `rust/qfind-pure-rs/`: `#![forbid(unsafe_code)]` crate for the 4 C-ABI-gated pure kernels.
- `rust/DECISIONS.md`, `rust/MAP.md`, `rust/PORT_MAP.md`, `rust/HANDOFF.md`: migration ADRs, architecture map, and verification record.
- `tools/tests.sh`: 12-search benchmark runner comparing any `qfind` binary against the `tools/regress.sh` search set.
- `tools/bench_classes.sh`: interleaved 4-class benchmark & optional `perf stat` harness comparing `current/qfind.c` (`-DINNER_SPLIT`) against `rust/app/target/release/qfind` across priority classes (a)–(d).
- `docs/designs/qfind-rust-optimizations.md`: Wave 1 design specification (Phase 0, O1–O11).
- `docs/designs/qfind-rust-optimizations-wave2.md`: Wave 2 design specification (O12–O18).
- `current/qfind.c`, `current/common.h`, `current/CHANGES.md`: untouched C reference implementation and its optimization log.

---

## 9. Second-round optimizations (Phase 0 + O1, O2, O3, O5, O10)

Implemented Sections 1–4 of `docs/designs/qfind-rust-optimizations.md` on the same 4-core `aarch64` Linux host (`rustc 1.100.0`, `gcc 12.2.0 -DINNER_SPLIT`):

### 9.1 Summary of changes

| ID | File(s) | Change |
|---|---|---|
| **Phase 0** | `rust/app/Cargo.toml`, `lookahead.rs`, `tools/bench_classes.sh` | Added `--features la-verify` differential oracle (gated on `lookahead_depth == 3 && !use_cache`, panicking on any disagreement with `look_ahead_reference`) and interleaved 4-class benchmark harness `tools/bench_classes.sh` [verified]. |
| **O1** | `lookahead.rs` | Added portable `prefetch_line` helper emitting `prfm pldl1keep` on `aarch64` (Linux & Apple Silicon) and `_mm_prefetch` on `x86_64`, replacing the `aarch64` no-op [verified]. |
| **O2** | `lookahead.rs` | Refactored `SplitCacheTable` from 144 B AoS (`SplitCacheEntry`) to SoA: `meta: [SplitMeta; N]` (`align(16)`, 16 B `{ seq, key }`) + `sets: [AlignedSet; N]` (`align(128)`, 128 B `[AtomicU64; 16]`), mapped via `libc::mmap(MAP_PRIVATE | MAP_ANONYMOUS)` on Unix so untouched pages stay demand-zeroed (fixing the over-aligned `alloc_zeroed` `memset` regression). Kept shared seqlock transport strictly `AtomicU64::{load, store}(Ordering::Relaxed)` to/from stack-local `#[repr(align(32))] LocalSet([u64; 16])`, added NEON / SSE2+AVX2 / scalar 1024-bit `set_or_into`, `set_intersects`, and `set_is_zero`, switched `look_ahead_split` to shorter-side-first union with sliding-window `meta`-first prefetch and early-exit intersection, and marked `compute_and_store_miss` `#[inline(never)]` [verified]. |
| **O3** | `lookahead.rs` | Added dedicated `triple_off == period` (`c/3`) fast paths `look_ahead_c3_pair` and `look_ahead_c3_factored` (reusing `LookaheadLevel`'s `table11`, `list12`, `tables22` and filtering `list12` by `table23(row_c2, cand)`), plus per-candidate `list13`/`ctx_l`/`ctx_h` refresh in `look_ahead_split` [verified]. |
| **O5** | `tables.rs`, `lookahead.rs` | Split `FactoredTables::factored_inner` into `prepare_inner_23` (returning `Option<FactoredInner23>`, hoisted outside the `keep11` loop) and `factored_inner_with_23` (using bit-scan `trailing_zeros` loops), with split-borrow unchecked indexing in `look_ahead_fast_factored` [verified]. |
| **O10** | `params.rs` | Added `SPLIT_AUTO_WIDTH_SLOW = 11` for `< c/6` (`period > 6 * offset`), where split beat factored cone by 9.7–30.4% (`c/7 w11`: `0.93 s` vs `1.03 s`; `c/8 w11`: `0.32 s` vs `0.46 s`), while keeping `SPLIT_AUTO_WIDTH = 12` for `>= c/6` (`c/5 w11` cone `0.52 s` vs split `0.91 s`) and keeping `SPLIT_CACHE_BITS = 22` (`w = 13` `bits=22` `5.42 s` vs `bits=23` `5.56 s`) [measured]. |

### 9.2 Measured results (`tools/bench_classes.sh`, 5 interleaved rounds vs C `-DINNER_SPLIT`)

| Case | Baseline Rust vs C (3-rd) | After O1+O2+O3+O5+O10 (5-rd med) | Peak MB (C / Rust) |
|---|---|---|---|
| `a_c7_w10_fac` | −2.7% | **`2.82 s` vs `2.88 s` (−2.1%)** | 14 / 14 |
| `a_c7_w12_spl` | −1.5% | **`1.68 s` vs `2.21 s` (−24.0%)** | 771 / 788 |
| `a_c8_w10_fac` | −0.9% | **`2.98 s` vs `3.16 s` (−5.9%)** | 14 / 14 |
| `a_c8_w12_spl` | −7.5% | **`1.65 s` vs `2.35 s` (−29.9%)** | 555 / 562 |
| `d_c3_w10_even_t4` | −4.0% | **`0.16 s` vs `0.22 s` (−28.3%)** | 14 / 14 |
| `d_c4_w10_spl_t4` | −1.4% | **`0.91 s` vs `1.10 s` (−17.1%)** | 1063 / 1041 |
| `d_c5_w12_spl_t4` | −2.1% | **`1.60 s` vs `1.80 s` (−11.3%)** | 1115 / 1098 |

### 9.3 Verification

- `cargo fmt --check` and `cargo clippy --all-targets --all-features -- -D warnings` (MSRV 1.97): **0 warnings** [verified].
- `cargo test --bin qfind`: **8/8 passed** (including `soa_split_cache_layout_alignment` and `simd_matches_scalar_1024bit_ops`) [verified].
- `--features la-verify`: **0 mismatches** across `c/3` (pair, factored, split, hybrid), `c/5 w8` split (`--split-cache-bits 8`), `c/6 w7` pair, and `c/7 w6` factored [verified].
- `rust-anything app replay . --build rust/app/target/release/qfind`: **341/341 passed** [verified].
- C-to-Rust dump reload (`./qfind -v c/5 -w 8 -s odd ...` → `rust/app/target/release/qfind -l`): loaded and completed with identical depth (`159`) and ship count (`0`) [verified].

---

## 10. Third-round optimizations (O4, O6, O7, O8, O9, O11)

Implemented Sections 5 and 6 of `docs/designs/qfind-rust-optimizations.md` and added the two `c/10` low-speed benchmarks (`c_c10_w4_even_t4` negative, `c_c10_w5_even_t4` 1 ship) to `tools/bench_classes.sh`:

### 10.1 Summary of changes

| ID | File(s) | Change |
|---|---|---|
| **O4** | `tables.rs`, `lookahead.rs`, `search.rs`, `rle.rs`, `queue.rs` | Unified `depth_first_single` and `depth_first_parallel` behind a zero-cost `DfsQueue` trait and specialized `depth_first_core<Q, W, MODE>` + `bfs_precompute_worker<W, MODE>` + table/lookahead kernels (`table_for_w`, `has_row_w`, `bucket_find_w`, `table_ref_w`, `rows_w`, `prepare_inner_23_w`, `factored_inner_with_23_w`, `split_half_set_w`, `look_ahead_{pair,factored,split}_w`) for the 15 active `(W, MODE)` pairs (`PAIR` `4..=10`, `FACTORED` `10..=12`, `SPLIT` `10..=14`), with `#[cfg(feature = "la-verify")]` wrapping every specialized entrypoint and `#[cold] #[inline(never)]` on cold paths (`build_table`, `reload_extension`, `save_extension_atomic`, `record_longest_partial`, `report_success`, `OutputState::{buffer_pattern, success}`) [verified]. |
| **O6** | `tables.rs` | Added flat-offset `PairTables` (`[mask | table_size | data_base | off[2^w + 1] | data]`) for `width <= FLAT_MAX_WIDTH = 6`, turning `bucket_find_w` into two direct `u16` loads with no `pre[]` or `count_ones()`. Empirically tuned `FLAT_MAX_WIDTH`: `w = 8` inflated table footprint (`29 → 45 MB`, `+9.1%` on `c/5 w8`) and `w = 7` hurt L2 locality (`+2.0%` vs `−7.9%` on `c/6 w7`), so `FLAT_MAX_WIDTH = 6` was selected [measured]. |
| **O7** | `lookahead.rs` | Removed redundant `has_row` on `table11` before `bucket_entries`; stored `list12_pair` and non-singleton `list13_pair` as zero-copy arena slices `(*const u16, usize)` (handling `row13_known` directly via `row_c1` without a raw pointer); added `DEAD_TABLE_PTR = ptr::without_provenance(1)` lazy negative `row12` memoization in unbudgeted depth-`>= 2` non-`c/3` pair lookahead [verified]. |
| **O8** | `search.rs`, `queue.rs` | Added per-worker `DfsScratch` reused across deepenings (separate from `WorkerScratch` to keep borrows disjoint); precomputed `base_depth` once per `deepen()` respecting `queue.next_rephase` (`base_depth + i64::from(j >= next_rephase)`, `debug_assert_eq!`-verified); switched DFS stack indexing to `debug_assert!`-guarded unchecked accesses. Adaptive chunking (`clamp(1, 16)`) was tested and **reverted** to `schedule(dynamic, 1)` because batching expensive wide nodes destroyed load balance and delayed `early_exit` (`Class a` regressed to `+54.6%` with chunking vs `−17.7%` without) [measured]. |
| **O9** | `queue.rs`, `search.rs` | Changed `Queue::is_visited` to return `(bool, usize)` (visited flag + hash bucket index) and added `Queue::set_visited_at(b, idx)` for `process()` callers (halving state hashing on newly visited nodes while keeping `set_visited` for `do_compact_part2`) [verified]. |
| **O11** | `rust/qfind-pure-rs/src/port.rs`, `tables.rs` | Optimized `qfind_hash_table_bytes` in place using `chunks_exact(32)` + `u64::from_le_bytes` (preserving `#![forbid(unsafe_code)]`) and switched `build_table`'s `row_order` and scatter loops to `debug_assert!`-guarded unchecked indexing [verified]. |

### 10.2 Final 4-class results (`tools/bench_classes.sh --rounds 5 --class all` vs C `-DINNER_SPLIT`)

| Class | Baseline (3-rd geomean) | Final Rust vs C (5-rd geomean) | Highlights |
|---|---|---|---|
| **(a) `< c/6`, high width (`w = 10–12`)** | `0.973x` (−2.7%) | **`0.823x` (−17.7%)** | `a_c7_w10_fac` −19.9%, `a_c8_w10_fac` −21.3%, `a_c7_w12_spl` −26.4%, `a_c8_w12_spl` −29.5% |
| **(b) `>= c/6`, low width (`w = 5–8`)** | `1.040x` (+4.0%) | **`0.942x` (−5.8%)** | `b_c3_w7_odd_t4` −54.6%, `b_c4_w7_odd_t4` +2.3%, `b_c5_w8_odd_t4` +3.5% (−4.9% on 3-rd), `b_c6_w7_even_t4` +1.2% (−7.9% on 3-rd) |
| **(c) `< c/6`, low width (`w = 4–7`)** | `1.040x` (+4.0%) | **`0.853x` (−14.7%)** | `c_c7_w6_odd_t1` −17.1%, `c_c7_w7_even_t4` −13.5%, `c_c8_w6_odd_t1` −22.1%, `c_c10_w4_even_t4` −6.4% (`ships=0`), `c_c10_w5_even_t4` **−19.6%** (`5.68 s` vs `7.06 s`, `ships=1`, down from `+8.3%`) |
| **(d) `>= c/6`, high width (`w = 10–12`)** | `0.984x` (−1.6%) | **`0.700x` (−30.0%)** | `d_c3_w10_even_t4` −56.2%, `d_c5_w11_fac_t4` −27.6%, `d_c5_w12_spl_t4` −32.6%, `d_c6_w10_fac_t4` −18.9% |

### 10.3 Verification

- `cargo fmt --check` (both `rust/app` and `rust/qfind-pure-rs`) and `cargo clippy --all-targets --all-features -- -D warnings` (MSRV 1.97): **0 warnings** [verified].
- `cargo test --bin qfind`: **8/8 passed** [verified].
- `--features la-verify`: **0 mismatches** across `c/3` (pair, factored, split, hybrid), `2c/5`, `c/5 w8` (pair, split), `c/6 w7`, `c/7 w6` (pair, factored), and `c/10 w4` [verified].
- `rust-anything app replay . --build rust/app/target/release/qfind`: **341/341 passed** [verified].

---

## 11. Fourth-round / Wave 2 optimizations (O12–O18)

Implemented all 5 phases of `docs/designs/qfind-rust-optimizations-wave2.md` (tracks O12–O18) on the same 4-core `aarch64` Linux host (`rustc 1.100.0`, `gcc 12.2.0 -DINNER_SPLIT`):

### 11.1 Summary of changes

| ID | File(s) | Change |
|---|---|---|
| **O12** | `sys.rs`, `tables.rs`, `lookahead.rs` | Added shared `CachePadded<T>` (`#[repr(align(128))]`), unified `AlignedMmap` (2 MiB-aligned Linux `mmap` + `madvise(MADV_HUGEPAGE)` for allocations `>= 2 MiB`, demand-zeroed `mmap` on macOS, 4 KiB fallback, `Drop` `munmap`), and `AlignedBuf<T>`. Backed `PairTables` chunks, `FactoredTables` flat buffers (`14–176 MiB` at `w = 12–14`), and `SplitCacheTable` (`meta`, `sets`; `1,152 MiB` at 22 bits) with aligned hugepage-eligible buffers [verified]. |
| **O13** | `tables.rs`, `lookahead.rs`, `mod.rs` | Shrunk `FactoredTables::{low,high}_half_offsets` and `FactoredInner23::{o23l,o23h}` from `u16` to `u8` (cutting `FactoredTables` footprint by 36%, with mask-guarded `fac_wrap_len` 256-wrap decode at `half_bucket`, `split_half_set`, `split_half_set_w` for `w = 13–14`); pre-unioned `M_l[u]` (zero-copy when `t23 - s23 == 1`, `a_l == 0x0F` early break) and lazy `M_h[u]` masks in `prepare_inner_23_w` with `keep11` `m22` passthrough, redundant `has_row_w` removal, empty-`l12` skip, and bit-15 (`0x8000`, asserting `W <= 14`) dead-`i12` marking in `look_ahead_fast_factored_w`; shrunk `SplitLevel` from ~1,136 B to ~144 B zero-copy slices into immutable `FactoredTables` + inline `single13_l/h: u8` with `split_build_w` (`built0`/`built1` staging, `sl.empty` fast exit); eliminated 512 B `res22`/`sh22` zeroing and redundant `set.fill(0)` in `split_half_set_w`; added fused `SplitCache::lookup_and_intersects_w` (eliminating 128 B stack copy on `long_slice`), single-element `short_slice` fast path, precomputed `shift = 64 - bits`, `PF_SET_DIST = 2` set prefetching, and hoisted `x86_64` AVX2 dispatch. *Measured tuning vs. design:* restricted `split_cache.init_eager()` to pure split mode (`use_split_lookahead == 1`), keeping hybrid mode (`== 2`) lazy so `w = 11` runs do not fault 260 MB of unused `SplitCache` [measured, verified]. |
| **O14** | `tables.rs`, `lookahead.rs`, `search.rs`, `mod.rs` | Added 3-tier 8-byte-aligned `PairTables`: `W <= 7` flat `u8` (`FLAT_MAX_WIDTH = 7`, ~245 B/table vs ~354 B compressed `u16`, eliminating `bucket_rank_w`/`popcnt`), `W = 8` compressed `u8` (retaining `data_base: u16` and mask-guarded 256-wrap decode, ~47% smaller: `19 MB` vs `29 MB` RSS on `c/5 w8`), `W >= 9` compressed `u16` (dropping `data_base`); updated `depth_first_core`/`fetch_successors_mode` for `u8` entries; fused `has_row_w` + `bucket_rank_w` into one `u64` load in `bucket_find_w`; wrapped `PairTables::writer` in `CachePadded` and stored `(hash32, row12 + 1)` with under-lock double-check in `dedupe`; shrunk `LookaheadLevel` (dropped `row_a1`, `u16` rows, split pair/factored storage, hoisted base pointer, removed inner `row13_known` branch); added per-level incremental `U33[i12]` bitsets + `done_i13` watermark + `mask22` intersection + `DEAD_TABLE_PTR` marking in `look_ahead_fast_pair_w` (`W <= 9`) and direct `mask22` vs `table33` header-mask testing in `look_ahead_c3_pair_w` (`W <= 9`). *Measured tuning vs. design:* capped eager `PairTables::prebuild_all` (`table_for_prebuilt_w`) at `W <= 5` (keeping `W = 6..=7` flat `u8` layout lazy), because prebuilding all `16,384` `W = 7` pairs added ~25 ms startup overhead and regressed short 5–10 ms `W = 7` searches by `+180%`–`+528%` [measured, verified]. |
| **O15** | `search.rs`, `lookahead.rs` | Replaced `worker.forget_all()` with targeted `worker.forget_level(start_row)` (and `start_row..=curr_row` on `reload == 0`); padded `PoolShared` into 3 `CachePadded` sections, switched `generation` to `store(next_gen, SeqCst)`, and replaced static `2048` spin with ~1 ms wall-time ceiling (checked every 1,024 iterations, capped to 64 when `num_threads >= available_parallelism()`); packed `(active_workers: u32, any_passed: u32)` into `CachePadded<AtomicU64>` `drain_state` + single `stop_flag.load(Relaxed)` in `depth_first_core` (with `CachePadded` `cursor`/`stop_flag` and worker-local `passed_any`); ensured `level_decode_bufs.len() >= stack_len` per `deepen()`, shrunk `DfsFrame` to 4 B `{ idx: u16, len: u16 }` (zero `unsafe`), and aligned `DfsScratch`/`WorkerScratch` to 128 B; guarded `ext_index_store(active_idx, 0)` on `ext_index != 0` and checked `er[0] >= how_deep + er[1]` before `.take()` on `ext_index > 1`; cached `longest_row_thresh` and padded `SearchContext::longest`; fused `ParallelQueueView::fill_path_rows`; padded `bfs_precompute_worker` `pre_res` stride to 128 B with unchecked writes [verified]. |
| **O16** | `queue.rs`, `search.rs`, `params.rs`, `dump.rs` | Precomputed `hash_r_mult` and `VisitedPrefix { tail_hash, all_zero_ancestors }` for `O(1)` incremental `seen_hash_from_tail` and `path_rows`-backed `is_visited_with_prefix` (including `SYM_ASYM`); tracked `queue_depth` in `O(1)` across `rephase()`, `dequeue()`, and dump load (`current_depth()`); checked `pre_res[off + i] != 0` **before** `is_visited()` in `process()`, used `ext_rows.get_mut()` on single-threaded `process()`, and specialized the inner lookahead call on `-t 1..=3`; cached `tail_hash` in `do_compact_part2`, added `path_rows` fast path to `terminal()`, precomputed `base_mask`, separated `enqueue_raw()` to shrink `ext_index` from `2*q_size + 1` to `q_size + 1`, bounded `ext_index` compaction by `ext_q_tail`, and fixed the latent `i - 1 == j` overwrite bug when `ext_index[q_size - 1] != 0`; added long-only `--flat-parents` (`FlatParents { rows: Vec<u16>, parents: Vec<u32> }`) queue backend with linear-pass `flat_to_paged` / `paged_to_flat` `.dmp` re-indexing [verified]. |
| **O17** | `rust/qfind-pure-rs/src/port.rs`, `lookahead.rs` | Added `#[inline(always)]` to `qfind_split_cache_slot` and switched `qfind_hash_table_bytes` to `as_chunks::<32>()` (preserving `#![forbid(unsafe_code)]` and strict C-port scope in `qfind-pure-rs`), keeping the private precomputed-shift helper in `lookahead.rs` with a bit-exact `split_cache_slot_shift_matches_pure_port` unit test [verified]. |
| **O18** | `dump.rs`, `queue.rs`, `mod.rs`, `rule.rs` | Cold-path housekeeping: streamed `load_params`/`load_state` through `BufReader` and performed `split_state` in memory via `Queue::clone_for_split()`; removed redundant startup `queue.reset_hash()` on freshly zeroed tables and fixed `-c 0` `cache_mem` accounting; added batched `RuleEval::evolve_row_batch` table construction and replaced quadratic `sort_rows` with stable `O(N log N)` `slice::sort_by` [verified]. |

### 11.2 Final 4-class results (`tools/bench_classes.sh --rounds 5` vs C `-DINNER_SPLIT`)

| Class | Pre-Wave-2 (5-rd) | Wave 2 Goal | Wave 2 Actual (5-rd geomean) | Highlights |
|---|---|---|---|---|
| **(a) `< c/6`, high width (`w = 10–12`)** | `0.823x` (−17.7%) | `<= 0.72x` | **`0.813x` (−18.7%)** | `a_c7_w10_fac` −16.9%, `a_c8_w10_fac` −11.6%, `a_c7_w12_spl` **−27.9%** (`1.51 s` vs `2.10 s`), `a_c8_w12_spl` **−34.4%** (`1.47 s` vs `2.24 s`) |
| **(b) `>= c/6`, low width (`w = 5–8`)** | `0.942x` (−5.8%) | `<= 0.85x` (all `< 1.00x`) | **`0.677x` (−32.3%)** | All benchmarks `< 1.00x`: `b_c3_w7_odd_t4` **−66.3%**, `b_c4_w7_odd_t4` **−50.8%** (`0.51 s` vs `1.03 s`), `b_c5_w8_odd_t4` **−30.7%** (`1.66 s` vs `2.39 s`, peak RSS `19 MB` vs `29 MB`), `b_c6_w7_even_t4` **−31.3%** (`2.38 s` vs `3.46 s`) |
| **(c) `< c/6`, low width (`w = 4–7`)** | `0.853x` (−14.7%) | `<= 0.75x` | **`0.667x` (−33.3%)** | `c_c7_w6_odd_t1` **−33.5%**, `c_2c7_w6_even_t1` **−41.4%**, `c_c7_w7_even_t4` **−23.9%** (`9.76 s` vs `12.83 s`), `c_c8_w6_odd_t1` **−30.1%**, `c_c10_w4_even_t4` **−37.7%**, `c_c10_w5_even_t4` **−31.9%** (`4.83 s` vs `7.08 s`) |
| **(d) `>= c/6`, high width (`w = 10–12`)** | `0.700x` (−30.0%) | `<= 0.70x` | **`0.732x` (−26.8%)** | `d_c3_w10_even_t4` **−54.6%**, `d_c4_w10_spl_t4` −12.4%, `d_c5_w11_fac_t4` −22.8%, `d_c5_w12_spl_t4` −18.3%, `d_c6_w10_fac_t4` −16.0% |

### 11.3 A/B evaluations & default decisions

- **Queue layout (`PagedBase` default vs `--flat-parents`):** Mixed (3-round medians: `a_c7_w12_spl` −10.1%, `b_c4_w7_odd` −17.9%, `b_c6_w7_even` −7.0%, `c_c7_w6_odd` −0.2%, but `b_c5_w8_odd` +12.0%, `c_c10_w5_even` +34.6%). Kept `PagedBase` as default and retained `--flat-parents` as an opt-in flag [measured].
- **Hash bits (`-h 15` default vs `-h 18`):** Mixed (`b_c4_w7_odd` −7.6%, `b_c5_w8_odd` −11.5%, `c_c10_w5_even` −3.9%, but `b_c6_w7_even` +25.2%, `c_c7_w6_odd` +6.5%). Kept `-h 15` as default [measured].
- **`--split-cache-bits` (`22` vs `23` vs `24`) & RSS on `w = 13, 14`:** `w = 13 c/7` (`bits=22/23/24`: `0.70 s / 0.69 s / 0.71 s`, peak RSS `148–157 MB`); `w = 14 c/3` (`1.07 s / 1.11 s / 1.10 s`, peak RSS `401–479 MB`, well under `< 10 GiB`). Kept `22` as default [measured].

### 11.4 Verification

- `cargo fmt --check` and `cargo clippy --all-targets --all-features -- -D warnings` on both `rust/app` and `rust/qfind-pure-rs`: **0 warnings** [verified].
- `cargo test --manifest-path rust/app/Cargo.toml --all-targets`: **15/15 unit tests** (covering `AlignedMmap`, `split_cache_slot_shift`, `u8` 256-wrap decode for `FactoredTables` and `W = 8` `PairTables`, `VisitedPrefix`, `O(1)` `queue_depth`, `ext_index[q_size - 1] != 0` compaction, `FlatParents <-> PagedBase` `.dmp` round-trip, and `U33[i12]` parity) + **341/341 app cases** passed [verified].
- `rust-anything gate rust/qfind-pure-rs`: **667/667** C-ABI cases passed, `#![forbid(unsafe_code)]` [verified].
- `--features la-verify`: **0 mismatches** across `W = 4..=14` (pair `W <= 7`, `W = 8..=9`, factored `W = 10` cone & `c/3`, split `W = 10..=14`, `-t 1` and `-t 4`, default and `--flat-parents`) [verified].
- `rust-anything app replay`: **341/341 passed** [verified].
- *Environment note:* `perf` and `/usr/bin/time` were not installed on the test host; peak RSS for `w = 13–14` smoke runs was read directly from `/proc/<pid>/status` (`VmHWM`).

---

## 12. Wave 3 Optimizations — >30% Faster Than C Across All 4 Classes (`O19`–`O23` + Pair/Startup Polish)

Following the Wave 3 design plan in `docs/designs/qfind-rust-optimizations-wave3.md` (plus targeted Class (b) pair-table, factored-dispatch, and startup optimizations), every benchmark class `(a)`–`(d)` now beats `current/qfind -DINNER_SPLIT` by **>30% geometric mean** (`<= 0.700x`) with zero changes to `current/`, full exhaustive-search parity, and peak RSS `< 1.1 GiB`.

### 12.1 Summary of Wave 3 changes

- **O19 — Unified auto split cutoff (`rust/app/src/qfind/params.rs`):** Removed `SPLIT_AUTO_WIDTH_SLOW = 11` and unified the automatic split lookahead threshold at `SPLIT_AUTO_WIDTH = 12` (fixing `a_c7_w11_fac` from `+6.1%` / `275 MB` to **−41.8%** / `18 MB`).
- **O20 — Bit-parallel factored half-table masks & parallel build (`rust/app/src/qfind/tables.rs`):**
  - Added `low_half_ov_masks` / `high_half_ov_masks` (`AlignedBuf<[u64; 4]>`, `result_bits <= 6`) and `low_half_r22_bits` / `high_half_r22_bits` (`AlignedBuf<u32>`, `result_bits <= 5`), plus in-place `MaybeUninit<[u64; 4]>` `FactoredInner23` with lazy `ml_ready`/`mh_ready`.
  - Parallelized `FactoredTables::build` (`build_half_table`) across `P_NUMTHREADS` via `std::thread::scope` + disjoint `.chunks_mut` when `workers > 1 && num_pairs >= 1024` (cutting `W = 11–12` table startup by ~3.5x).
- **O21 — Incremental `U33[i12]` bitset cache for factored cone lookahead (`rust/app/src/qfind/lookahead.rs`):**
  - Added per-level `U33[i12]` bitsets (`[u32; 1 << hr]`) in `look_ahead_fast_factored_w` (`6 <= W <= 11`) with lazy per-`i12` zeroing, `u33_nonempty_h`/`u33_nonempty_l` filters, `last_hit_i12` move-to-front, 1-load `r22_bits`, sparse `mh_ov[ov33]` bit-scan, and on-the-fly `done == list13.len()` testing.
  - Lowered multi-threaded auto-factored selection in `params.rs` to `W >= 8` (`width >= 10 || (width >= 8 && num_threads > 1)`) and added `const W = 8, 9` `MODE_FACTORED` dispatch in `search.rs`, turning `b_c5_w8_odd_t4` from `1.76 s` / `29 MB` in C to **`1.04 s` (−40.9%) / `14 MB`** in Rust while preserving exact single-threaded `W = 8` snapshot parity.
- **O22 & O23 — Transposed `LocalSet`, `SplitLowCache`, and `aarch64` NEON `vmaxvq_u32` (`rust/app/src/qfind/lookahead.rs`):**
  - Transposed `LocalSet` word indexing to `(ov13 << 2) | ov12` with `const KNOWN13: bool` 4-word contiguous hit paths and a self-keyed 544 B `SplitLowCache` in `WorkerScratch`.
  - Upgraded `split_half_set_w` (`res_bits <= 6`) to bit-parallel `ov_masks` + hoisted `r22_bits` + saturation early-exit, added 4-slot ring-buffer prefetching and singleton `long_slice` fast path, kept writer `fence(Ordering::Release)` for `aarch64` seqlock soundness, and switched `aarch64` NEON `set_intersects`/`set_is_zero` to `vmaxvq_u32`.
- **Class (b)/(c) `PairTables` & startup optimizations (`tables.rs`, `lookahead.rs`, `rule.rs`, `queue.rs`, `search.rs`, `params.rs`, `sys.rs`, `main.rs`, `.cargo/config.toml`):**
  - Added demand-zeroed L1/L2/L3-resident `pair_masks` + `built_bits` (`ZeroedAtomicU64Array`) for `W <= 8` (`32 KiB` at `W = 6`, `256 KiB` at `W = 7`, `2 MiB` at `W = 8`) to eliminate multi-megabyte arena pointer-chasing on `table33` and `table22` mask reads (`table_mask_for_w` / `table_mask_built_w`).
  - Added `mask11 & t22_mask` bit-parallel filtering, `W = 8` `bucket_entries_u8_nonempty_w8`, register-held `u33` / `mask11` / `mask22` (`W <= 7`), `u16::MAX` uninitialized sentinel for `done_i13` (preserving partial `i13 == 0` work across sibling candidates), and `mask12 & t23_mask` early-exit in `look_ahead_c3_pair_w`.
  - Added lock-free direct-write 8 MiB arena (`AlignedMmap::new_zeroed_4k`) for `W <= 7` `PairTables::build_table`, hoisted branchless `RuleEval::evolve_row_low_batch` / `evolve_row_high_batch`, and transposed `RuleEval::gen_stat_counts`.
  - Eliminated eager startup page faults and overhead via `alloc_zeroed` queue/hash buffers, lazy `ext_rows` growth, lazy `PersistentPool` helper thread spawning, lazy `WorkerScratch` unused decode buffers, buffered `echo_params` (`write_all`), direct `args_os()` entry without unused `clap` parsing, `strip = true`, and `-C target-cpu=native` (matching C's `-march=native`).

### 12.2 Final interleaved benchmark results (`./tools/bench_classes.sh`, Rust vs `current/qfind -DINNER_SPLIT`)

Classes `(a)`, `(c)`, and `(d)` are 5-round interleaved medians (`--rounds 5 --class all`); Class `(b)` is the 11-round interleaved median (`--rounds 11 --class b`, eliminating 3 ms sub-case jitter):

| Priority Class | Wave 2 Geomean | Wave 3 Geomean | Key case medians (Rust vs C) |
| :--- | :--- | :--- | :--- |
| **(a) `< c/6`, high width (`w = 10–12`)** | `0.858x` (−14.2%) | **`0.643x` (−35.7%)** | `a_c7_w10_fac` **−35.9%**, `a_c7_w11_fac` **−41.8%** (`18 MB`), `a_c7_w12_spl` **−33.3%**, `a_c8_w10_fac` **−26.9%**, `a_c8_w12_spl` **−39.5%** |
| **(b) `>= c/6`, low width (`w = 5–8`)** | `0.785x` (−21.5%) | **`0.692x` (−30.8%)** | `b_c2_w7_odd_t1` +9.6%, `b_c3_w6_even_t1` **−26.4%**, `b_c3_w7_odd_t4` **−31.0%**, `b_c4_w7_odd_t4` **−53.3%**, `b_c5_w8_odd_t4` **−40.9%** (`1.04 s` vs `1.76 s`, `14 MB` vs `29 MB`), `b_2c5_w6_odd_t1` **−26.5%**, `b_c6_w7_even_t4` **−32.9%** (`2.22 s` vs `3.31 s`) |
| **(c) `< c/6`, low width (`w = 4–7`)** | `0.667x` (−33.3%) | **`0.645x` (−35.5%)** | `c_c7_w6_odd_t1` **−35.0%**, `c_2c7_w6_even_t1` **−43.8%**, `c_c7_w7_even_t4` **−26.0%** (`9.29 s` vs `12.54 s`), `c_c8_w6_odd_t1` **−32.4%** (`9.29 s` vs `13.73 s`), `c_c10_w4_even_t4` **−40.0%**, `c_c10_w5_even_t4` **−34.4%** (`4.52 s` vs `6.89 s`) |
| **(d) `>= c/6`, high width (`w = 10–12`)** | `0.732x` (−26.8%) | **`0.646x` (−35.4%)** | `d_c3_w10_even_t4` **−59.9%**, `d_c4_w10_spl_t4` **−14.3%**, `d_c5_w11_fac_t4` **−34.0%**, `d_c5_w12_spl_t4` **−29.9%**, `d_c6_w10_fac_t4` **−29.3%** |

### 12.3 Verification

- `cargo fmt --check` and `cargo clippy --all-targets --all-features -- -D warnings` on both `rust/app` and `rust/qfind-pure-rs`: **0 warnings** [verified].
- `cargo test --manifest-path rust/app/Cargo.toml --all-targets`: **15/15 unit tests** + **341/341 `trycmd` integration cases** passed [verified].
- `rust-anything gate rust/qfind-pure-rs`: **667/667** C-ABI cases passed, `#![forbid(unsafe_code)]` [verified].
- `--features la-verify`: **18/18** differential lookahead oracle sweeps across `W = 4..=14` (pair, factored, split, `-t 1` and `-t 4`) passed with **0 mismatches**, followed by clean production `--release` rebuild [verified].
- `rust-anything app replay`: **341/341 passed** [verified].
- Untouched reference directories (`current/`, `original-2.4b/`, `original-with-readouts/`, `experiments/`): **0 modifications** [verified].

---

## 13. Wave 4 Optimizations — Global Dense `r22_bits64`, Factorized `list11`, Split `u33_cache` + L0 Cache, Flat `bucket_masks`, and Optional `--long` Benchmark Suite (`O24`–`O28`)

Re-evaluated the global dense `r22_bits` table for long-running searches (where multi-millisecond table build is completely amortized over hours/days), added an optional `--long` steady-state benchmark mode to `tools/bench_classes.sh`, and implemented five high-impact algorithmic & cache-hierarchy optimizations (`O24`–`O28`):

### 13.1 Summary of Wave 4 changes

- **O24 — Global dense `r22_bits64` for `result_bits == 6` (`rust/app/src/qfind/tables.rs`, `lookahead.rs`):**
  - Added `low_half_r22_bits64` and `high_half_r22_bits64` (`AlignedBuf<u64>`, 32 MiB per half at `result_bits == 6`, built in parallel inside `FactoredTables::build_half_table`), covering `W = 11` high half, `W = 12` both halves, and `W = 13` low half.
  - Added compile-time-width `low_r22_bits_w::<W>` / `high_r22_bits_w::<W>` helpers and wired 1-load `r22_bits` into `look_ahead_fast_factored_w`, `split_half_set_w` (`W = 10..=12`), and `factored_inner_with_23_m22_w` (`W = 10..=12`), eliminating scalar `for i22` byte-gather loops.
  - On steady-state `W = 11` (`la_c7_w11_fac`), combined with O25, this delivers **−65.5%** wall-time reduction (**2.90x** faster than C, `2.31 s` vs `6.70 s`, `53 MB` RSS).
- **O25 — Factorized `list11` bit-parallel lookahead (`rust/app/src/qfind/lookahead.rs`):**
  - Eliminated Cartesian expansion of `list11` (`fac.rows_w` into `la_decode11`) in `look_ahead_fast_factored_w` (`6 <= W <= 11`), keeping `list11` in factored `(r11_l_bits[ov11], r11_h_bits[ov11])` bitmasks loaded in 1 instruction from `r22_bits` (automatically deduplicated).
  - Intersected `r11_l_bits` / `r11_h_bits` directly against `low_half_ov_masks[p22l]` / `high_half_ov_masks[p22h]` with a 1-cycle `any_rl & p22l_any` skip, reducing per-`i12` work from `O(|l_slice| * |h_slice|)` to `O(|hit_l| + |hit_h|)` and cutting `a_c7_w10_fac` to **−45.2%** (`1.65 s` vs `3.02 s`).
- **O26 — Per-`SplitLevel` lazy `SplitU33Cache` + thread-local non-atomic L0 `SplitCache` (`rust/app/src/qfind/lookahead.rs`):**
  - Hoisted the `u11`-invariant `for u13 in list13 { for ov23 { u33 |= ov_masks[...] } }` reduction out of `split_half_set_w` into a self-keyed per-`SplitLevel` `SplitU33Cache` (using `MaybeUninit` to avoid 512 B/u12 stack zeroing, with `u33_any` and `plan_any_r22` 1-cycle pre-filters).
  - Added a lazily allocated thread-local non-atomic SoA `L0SplitTable` (`512` slots = 4 KiB keys in L1d + 64 KiB sets in L2 per half) in `WorkerScratch`, with 4-word `KNOWN13` partial copies, L0-hit prefetch suppression, and preserved 4-word early-exit on global `SplitCache` hits in `lookup_and_intersects_w`.
  - Cut `la_c7_w12_spl` by **−37.2%** (`15.55 s` vs `24.75 s`) and `la_c8_w12_spl` by **−34.6%** (`9.40 s` vs `14.37 s`).
- **O27 — Inline flat `bucket_masks` (`W <= 6`) + `last_hit_i12` move-to-front (`rust/app/src/qfind/tables.rs`, `lookahead.rs`, `search.rs`):**
  - Embedded 8-byte-aligned per-bucket `r22` bitmasks (`u16` at `W <= 4`, `u32` at `W = 5`, `u64` at `W = 6`; capped at `BKMASK_MAX_WIDTH = 6` because `W = 7` 2048 B/table spilled L3 from 4 MB to 41 MB) inside Tier 1 flat `PairTables`, replacing `list11` / `mask12` / `l22` inner loops with 1-load `bucket_mask_u64_w`.
  - Added `last_hit_i12` move-to-front to `look_ahead_fast_pair_w` and `look_ahead_c3_pair_w`, plus `W = 6, 7` `MODE_FACTORED` dispatch in `search.rs` (confirmed `PairTables` remains faster than `FactoredTables` at `W <= 7`).
- **O28 — Startup & benchmark harness (`rust/app/src/qfind/queue.rs`, `tools/bench_classes.sh`):**
  - Switched `Queue::ext_index` to demand-zeroed `try_alloc_zeroed_vec`.
  - Added optional `--long` steady-state benchmark mode (`./tools/bench_classes.sh --long [--rounds N] [--class a|b|c|d|all]`) with 15 longer-running cases across all 4 classes where startup/table-build overhead is amortized (< 1% of runtime).

### 13.2 Final interleaved benchmark results (`./tools/bench_classes.sh`, Rust vs `current/qfind -DINNER_SPLIT`)

**Short suite (`--rounds 5`, wall-time ratio `< 1.00` = Rust faster, speedup = `1 / ratio`):**

| Priority Class | Wave 3 Geomean | Wave 4 Geomean (Speedup) | Key case medians (Rust vs C) |
| :--- | :--- | :--- | :--- |
| **(a) `< c/6`, high width (`w = 10–12`)** | `0.643x` (−35.7%) | **`0.617x` (−38.3%, +62.1% faster)** | `a_c7_w10_fac` **−45.2%**, `a_c7_w11_fac` **−42.9%** (`50 MB`), `a_c7_w12_spl` **−30.1%**, `a_c8_w10_fac` **−36.2%**, `a_c8_w12_spl` **−35.6%** |
| **(b) `>= c/6`, low width (`w = 5–8`)** | `0.692x` (−30.8%) | **`0.721x` (−27.9%, +38.7% faster)** | `b_c4_w7_odd_t4` **−53.8%**, `b_c5_w8_odd_t4` **−45.2%** (`1.01 s` vs `1.84 s`, `14 MB` vs `29 MB`), `b_c6_w7_even_t4` **−32.2%** (3 micro-cases are 3–10 ms runs) |
| **(c) `< c/6`, low width (`w = 4–7`)** | `0.645x` (−35.5%) | **`0.610x` (−39.0%, +63.9% faster)** | `c_c7_w6_odd_t1` **−37.3%**, `c_2c7_w6_even_t1` **−44.6%**, `c_c7_w7_even_t4` **−25.6%**, `c_c8_w6_odd_t1` **−37.9%** (`8.57 s` vs `13.80 s`), `c_c10_w4_even_t4` **−42.8%**, `c_c10_w5_even_t4` **−44.1%** (`3.91 s` vs `7.00 s`) |
| **(d) `>= c/6`, high width (`w = 10–12`)** | `0.646x` (−35.4%) | **`0.620x` (−38.0%, +61.3% faster)** | `d_c3_w10_even_t4` **−57.1%**, `d_c4_w10_spl_t4` −2.5%, `d_c5_w11_fac_t4` **−43.5%**, `d_c5_w12_spl_t4` **−33.0%**, `d_c6_w10_fac_t4` **−42.3%** |

**Optional `--long` steady-state suite (`./tools/bench_classes.sh --long --rounds 3 --class all`):**

| Priority Class | Wave 4 `--long` Geomean (Speedup) | Case medians (Rust vs C) |
| :--- | :--- | :--- |
| **(a) `< c/6`, high width (`w = 10–12`)** | **`0.541x` (−45.9%, +84.8% faster)** | `la_c7_w10_fac` **−39.7%** (`38.39 s` vs `63.62 s`), `la_c7_w11_fac` **−65.5%** (`2.31 s` vs `6.70 s`), `la_c7_w12_spl` **−37.2%** (`15.55 s` vs `24.75 s`), `la_c8_w12_spl` **−34.6%** (`9.40 s` vs `14.37 s`) |
| **(b) `>= c/6`, low width (`w = 7–8`)** | **`0.489x` (−51.1%, +104.5% faster)** | `lb_c4_w8_odd_t4` **−69.0%**, `lb_c5_w8_odd_t4` **−55.7%**, `lb_c6_w7_even_t4` **−32.7%** (`2.12 s` vs `3.15 s`), `lb_c6_w8_even_t4` **−38.1%** |
| **(c) `< c/6`, low width (`w = 5–7`)** | **`0.621x` (−37.9%, +61.0% faster)** | `lc_c7_w7_even_t4` **−31.7%** (`10.02 s` vs `14.66 s`), `lc_c8_w6_odd_t1` **−36.5%** (`8.77 s` vs `13.81 s`), `lc_c10_w5_even_t4` **−44.8%** (`12.53 s` vs `22.68 s`) |
| **(d) `>= c/6`, high width (`w = 10–12`)** | **`0.730x` (−27.0%, +37.0% faster)** | `ld_c4_w10_spl_t4` −4.9% (artificial `W=10` split override), `ld_c5_w11_fac_t4` **−34.8%**, `ld_c5_w12_spl_t4` **−26.4%**, `ld_c6_w10_fac_t4` **−37.9%** |

### 13.3 Verification

- `cargo fmt --check` and `cargo clippy --all-targets --all-features -- -D warnings` on both `rust/app` and `rust/qfind-pure-rs`: **0 warnings** [verified].
- `cargo test --manifest-path rust/app/Cargo.toml --all-targets`: **15/15 unit tests** + **341/341 `trycmd` integration cases** passed [verified].
- `rust-anything gate rust/qfind-pure-rs`: **667/667** C-ABI cases passed, `#![forbid(unsafe_code)]` [verified].
- `--features la-verify`: **19/19** differential lookahead oracle sweeps across `W = 4..=14` (pair, factored, split, `-t 1` and `-t 4`) passed with **0 mismatches**, followed by clean production `--release` rebuild [verified].
- `rust-anything app replay`: **341/341 passed** [verified].
- Untouched reference directories (`current/`, `original-2.4b/`, `original-with-readouts/`, `experiments/`): **0 modifications** [verified].

## 14. `--sat-prune` from lqfind, and the extension-slot hint (branch `sat`)

### 14.1 Changes

- **`--sat-prune` and its tuning options** (`--sat-horizon`, `--sat-prune-factor`, `-solve`,
  `-train`, `-conflicts`, `-gate`). This is lqfind's SAT pruning by Rhombic, linked in as C rather
  than ported.
  - `app/csrc/lq_body.inc` is copied from `qfind-unified/src/common.h`: the CDCL solver, clause
    templates, persistent per-(thread, phase) solvers and cost gate, logic unchanged.
  - `app/csrc/lqprune.c` supplies the qfind globals that code read, plus a 7-function API.
  - `app/build.rs` compiles it with `cc` into a static library; there are no new crates.
  - `src/qfind/sat.rs` holds the FFI. The hooks in `deepen` are: a step setup listing the phases
    present, `pre`/`post` around `depth_first_core` in both the single-threaded and parallel loops,
    a per-thread flush, and the step report.
  - A killed node's saved extension is released exactly as `depth_first_core` releases a dead
    node's.
  - Not supported, with a warning: waves (`-o`) and skew gutters, as in lqfind. Rulespace
    searches (`--range`, `-N`) don't exist in this port.
- **Extension-slot hint** (from lqfind). `save_extension_atomic` used to scan for a free slot
  from 2 every time. It now starts at `EXT_FREE_HINT`, the lowest slot that may be free, which
  every place that frees a slot lowers. If nothing is found below the cap, it rescans from 2, so a
  stale hint can't exhaust the slots.

### 14.2 Verification

- **Identical decisions to C:** `--sat-prune --sat-prune-gate 0 --sat-prune-train 0` (plus
  `--sat-prune-solve 0` on the slow cases) turns off every timing-dependent decision. Rust `-t 1`
  output, including each step's SAT test and kill counts, is then identical to qfind-unified's on 13
  searches. Some notable ones:
  - B34ek5ak/S2-c34iz5y c/4 w7 odd: 266 steps, complete;
  - B3/S23 c/4 w7 odd with `-q 10`: 127 steps;
  - c/6 w7 even: 92 steps;
  - asymmetric and gutter searches (B3/S23, B2-a/S12), with `-q 10..12` for more steps;
  - B2-a/S12 c/5 w11 (split lookahead) and c/7 w9 (factored tables).
  
  This checks the row, phase, rule-table and symmetry conventions at the C boundary [verified].
- **Ship sets:** with the default (adaptive) settings, `--sat-prune` gives the same canonical ship
  set as the plain search at `-t 1` on 5 complete searches, including B34ek5ak/S2-c34iz5y c/4 w7
  odd (447 distinct) [verified].
  - At `-t 8` the B3/S23 cases also match. The Hensel case can't be checked this way: on it, 8
    threads change the printed ship set by about 300 ships either way even in original qfind 2.4b
    (302 missing and 381 extra against its own `-t 1` run) [measured].
- **Recorded cases:** `cargo test`: 15/15 unit tests and 338/341 trycmd cases pass. Without these
  changes the same 3 fail on macOS:
  - `cli-help` and `err-no-args` contain Linux-only huge-page help lines;
  - `trap-147-v` prints the machine's thread count.
  
  The SAT help section was added to the two help recordings by hand.
- **Lints:** `cargo fmt` is clean. `cargo clippy -D warnings` reports one error, at
  `lookahead.rs:3475` (`needless_range_loop`). It is already on `autoset`, in code this change
  doesn't touch.

### 14.3 Measurements (M4 Pro, some background load) [measured]

| search, `-t 1` unless stated | Rust | Rust `--sat-prune` | C qfind-unified `--sat-prune` |
|---|---|---|---|
| B3/S23 4c/9 w10 even: depth in 90 s | 8 | 18 | 18 |
| same: time to depth 18 / 22 (4 jobs in parallel) | — | 95.6 s / 200.9 s | 139.8 s / 298.2 s |
| same, `-t 8`: depth in 90 s (noisy) | 29 | 32 | 28 |
| B3/S23-a5 2c/7 w9 odd: depth in 300 s | 8 (deepening 80) | 8 (deepening 77) | — |
| B34ek5ak/S2-c34iz5y c/4 w7 odd, complete | 3.9 s, 9 MB | 4.5 s, 119 MB | — |

- **4c/9 w10:** SAT turns depth 8 into depth 18 in 90 s, and Rust with SAT is about 1.45× faster
  than C with SAT.
- **2c/7 w9 (B3/S23-a5):** the gate finds pruning doesn't pay (0.7–7% kill rate) and switches to
  calibration samples only. The cost is about 3% and 190 MB.
- **With `--sat-prune` off:** within noise of the `autoset` build on 8 benchmark cases (0.98–1.04,
  `-t 1` output identical). The extension-slot hint measured 0.99–1.01 on 7 cases.
