# Port Map — qfind-rs

## Goal
Port [current/qfind.c](file:///home/[REDACTED REAL NAME]/code/ca/qfind-rs/current/qfind.c) and [current/common.h](file:///home/[REDACTED REAL NAME]/code/ca/qfind-rs/current/common.h) (`-DINNER_SPLIT`) into a standalone pure-Rust `qfind` CLI in `rust/app`, keeping `current/`, `original-2.4b/`, `original-with-readouts/`, and `experiments/` untouched as reference.

## Decisions Index
See [DECISIONS.md](file:///home/[REDACTED REAL NAME]/code/ca/qfind-rs/rust/DECISIONS.md):
- `ADR-001`: Scope (`current/` only, `-DINNER_SPLIT` runtime features)
- `ADR-002`: Exact deterministic single-threaded equivalence bar
- `ADR-003`: Full CLI and `FILEVERSION 2025090401` dump/extend file compatibility
- `ADR-004`: Dependency replacements (`std::sync::atomic`, scoped threads/`rayon`, `libc`)
- `ADR-005`: Linux + macOS targets, performance parity with C baseline (`30.19s` on `tools/tests.sh`)
- `ADR-006`: Cutover & checkpoints

## Research
- [rust/research/omp.md](research/omp.md) — done
- [rust/research/stdatomic.md](research/stdatomic.md) — done
- [rust/research/sys-resource-mman.md](research/sys-resource-mman.md) — done

## Units & Modules

| Unit / Module | Scope | State | Notes |
| --- | --- | --- | --- |
| `rust/app-cases/` | Recorded CLI cases against `./qfind` | done | 341/341 cases pass on both C reference and Rust release build |
| `rust/app/` (front door) | CLI front door + fallback to `./qfind` | done | 341/341 pass, 0.0% fallback rate |
| `rust/app/src/qfind/` | Pure Rust qfind engine (`sys`, `rule`, `params`, `tables`, `lookahead`, `queue`, `rle`, `dump`, `search`, `mod`) | done | 341/341 replay pass, 0.0% fallback, `cargo fmt`/`clippy -D warnings`/`cargo test` pass, 28.29s vs 30.19s C baseline on `tools/tests.sh` |

## Out of Scope
- `original-2.4b/` (reference only)
- `original-with-readouts/` (reference only)
- `experiments/` (rejected optimization experiments)
- Compile-time-only C macros: `QSIMPLE`, `-DPACKLISTS`, `-DFACTORED_SORTED`, `-DLA_VERIFY`

## Open Questions
- Obligation attestations/waivers for `app lift` (to be reviewed with the user once `obligations --check` runs).
