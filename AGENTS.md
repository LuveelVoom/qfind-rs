---
description: Guardrails, optimization priorities, verification workflow, and known traps for qfind-rs.
---

# `qfind-rs` Agent Rules

## 1. Untouched Reference Directories
Never modify `current/qfind.c`, `current/common.h`, `original-2.4b/`, `original-with-readouts/`, or `experiments/`. All Rust code lives under `rust/app/` and `rust/qfind-pure-rs/`.

## 2. Hard Invariants
- **Exhaustiveness:** Every optimization must preserve exhaustive search parity with `current/qfind -DINNER_SPLIT`.
- **Portability & memory:** Single binary supporting `x86_64` Linux, `aarch64` Linux, and Apple Silicon macOS; peak RSS must stay `< 10 GiB`.
- **Dump compatibility:** `.dmp` state files must remain bidirectionally compatible with `current/qfind`.
- **Safety:** Keep `#![forbid(unsafe_code)]` in `rust/qfind-pure-rs`. Every `unsafe` block or `unsafe impl` in `rust/app` must be preceded by a `// SAFETY:` comment.

## 3. Optimization Priority Order
When a tradeoff arises, optimize in this strict order ("low speed" = strictly slower than `c/6`, i.e., `period > 6 * offset`):
1. **(a)** Low speed (`< c/6`), high width (`w = 10–14`)
2. **(b)** High speed (`>= c/6`), low width (`w = 5–8`)
3. **(c)** Low speed (`< c/6`), low width (`w = 4–7`)
4. **(d)** High speed (`>= c/6`), high width (`w = 10–14`)

## 4. Build, Verification & Benchmarking
There is no workspace `rust/Cargo.toml`; invoke `cargo` with explicit manifest paths:
- Format & lint:
  - `cargo fmt --manifest-path rust/app/Cargo.toml --check`
  - `cargo clippy --manifest-path rust/app/Cargo.toml --all-targets --all-features -- -D warnings`
  - `cargo clippy --manifest-path rust/qfind-pure-rs/Cargo.toml --all-targets --all-features -- -D warnings`
- Tests & gates:
  - `cargo test --manifest-path rust/app/Cargo.toml --all-targets`
  - `rust-anything gate rust/qfind-pure-rs`
  - `rust-anything app replay` (must pass `341/341`)
- Differential lookahead oracle:
  - Build with `cargo build --manifest-path rust/app/Cargo.toml --release --features la-verify`.
  - **CLI trap (`-d`):** `-d <N>` sets the DFS deepening step, **not** a max-depth cap. On wide searches (`w >= 10`), either stop after `N` `"Deepening"`/`"Queue full"` lines or wrap `la-verify` smoke runs with `timeout 5s` (exit codes `0` and `124` are clean; `101` is a mismatch).
- Benchmarks:
  - Run `./tools/bench_classes.sh --rounds 5 --class all` (or `--class a|b|c|d`) for interleaved comparisons against `current/qfind -DINNER_SPLIT`.
- Environment note: `rg` is not installed; use `grep -n`.

## 5. Known Performance & Correctness Pitfalls
- **Avoid eager startup work on short/hybrid runs:** Keep `PairTables::prebuild_all` capped at `W <= 5` (eager prebuild at `W = 7` adds ~25 ms and regresses short searches by >150%). Only call `split_cache.init_eager()` in pure split mode (`use_split_lookahead == 1`), never in hybrid mode (`== 2`).
- **Incremental lookahead watermarks:** When returning `true` early mid-inner-loop in a memoized level cache (e.g., `U33[i12]` / `done_i13`), store `done = i13` (not `i13 + 1`) so subsequent sibling candidates finish populating that slice.
- **`u8` 256-wrap decode:** In `W = 8` compressed `PairTables` and `FactoredTables` `u8` half-offsets, always guard `fac_wrap_len(start, end)` / wrap-decode behind a non-zero mask check (`mask != 0`) so `0` and `256` never alias.
- **DFS scheduling:** Keep `schedule(dynamic, 1)` in `deepen()`; batch chunking destroys load balance and delays `early_exit` on wide searches.
