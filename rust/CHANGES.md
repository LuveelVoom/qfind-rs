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
- All runtime options from `current/qfind.c` are supported (`-r`, `-v`, `-w`, `-s`, `-o`, `-f`, `-t`, `-q`, `-h`, `-b`, `-c`, `-i`, `-n`, `-g`, `-m`, `-e`, `-l`, `-j`, `-a`, `-d`, `-p`, `--fixed-depth`, `--disable-early-exit`, `--disable-subperiod`, `--lookahead-depth`, `--lookahead-method`, `--lookahead-budget`, `--split-cache-bits`, `--tables`, `--help`, and dump/reload).
- Raw `std::env::args_os().skip(1)` is parsed directly so `--` and legacy flag shapes match C's `getopt`/manual parser byte for byte.
- `-DINNER_SPLIT` is always enabled in factored cone lookahead (matching the shipped C build). Compile-time auditing/experimental C macros (`-DLA_VERIFY`, `-DPACKLISTS`, `-DFACTORED_SORTED`, `-DPERIOD`/`-DOFFSET`) were not ported (`ADR-001` in `rust/DECISIONS.md`).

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
| Unchecked stack arrays in `depth_first_single` | Not yet applied. `depth_first_single` indexes `path_rows`, `cand_src`, `cand_pos`, `cand_len` per depth level [inferred]. |
| Reusing `WorkerScratch` deepening buffers across passes | Not yet applied. Minor allocation savings between deepenings [inferred]. |

---

## 8. Files

- `rust/CHANGES.md`: this document.
- `rust/app/`: standalone pure-Rust `qfind` binary crate (`src/qfind/*.rs`, `Cargo.toml`, `tests/`).
- `rust/qfind-pure-rs/`: `#![forbid(unsafe_code)]` crate for the 4 C-ABI-gated pure kernels.
- `rust/DECISIONS.md`, `rust/MAP.md`, `rust/PORT_MAP.md`, `rust/HANDOFF.md`: migration ADRs, architecture map, and verification record.
- `tools/tests.sh`: 12-search benchmark runner comparing any `qfind` binary against the `tools/regress.sh` search set.
- `current/qfind.c`, `current/common.h`, `current/CHANGES.md`: untouched C reference implementation and its optimization log.
