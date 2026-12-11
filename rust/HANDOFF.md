# Handoff — qfind-rs Whole-App Port

## Current Status
- **Fallback rate:** `0.0%` (`0/341` cases fall back to `./qfind`)
- **Replay:** `341/341` recorded CLI cases pass against `rust/app/target/release/qfind` ([replay-report.md](app-cases/replay-report.md))
- **Quality checks:** `cargo fmt --check`, `cargo clippy --all-targets -- -D warnings`, `cargo test` (6 unit tests), and independent port review (all 10 findings fixed and verified) all pass
- **Benchmark (`./tools/tests.sh`):**
  - C baseline (`gcc -std=c11 -fopenmp -march=native -O3 -DINNER_SPLIT`): `30.19s`
  - Rust release (`RUSTFLAGS="-C target-cpu=native" cargo build --release`): `28.29s` (~6.3% faster)
- **Next step:** User sign-off on the 32 `rust-anything obligations . --check` items (26 C exports + 6 unattested C families) so `rust-anything app lift .` can complete.

## Key Links
- Plan & claims: [MAP.md](MAP.md)
- Measured port map: [PORT_MAP.md](PORT_MAP.md)
- Decisions (ADRs): [DECISIONS.md](DECISIONS.md)
- Glossary: [GLOSSARY.md](GLOSSARY.md)
- Research: [omp.md](research/omp.md), [stdatomic.md](research/stdatomic.md), [sys-resource-mman.md](research/sys-resource-mman.md)
- Latest replay report: [app-cases/replay-report.md](app-cases/replay-report.md)
- Skill to load next: `rust-anything` (`whole-app.md`)
