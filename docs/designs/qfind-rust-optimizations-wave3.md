# qfind-rs Wave 3 Performance Optimizations

* **Author:** NNlk05
* **Status:** Reviewed (Goldfish Round 1 Resolved)
* **Date:** 2026-12-13

---

## Overview

After Wave 2 (`O12`–`O18`), `qfind-rs` outperforms `current/qfind -DINNER_SPLIT` across all four benchmarked search classes on 5-round interleaved medians (`./tools/bench_classes.sh --rounds 5 --class all`):

* **Class (a) (`< c/6`, `w = 10–12`):** `0.813x` (−18.7%)
* **Class (b) (`>= c/6`, `w = 5–8`):** `0.677x` (−32.3%)
* **Class (c) (`< c/6`, `w = 4–7`):** `0.667x` (−33.3%)
* **Class (d) (`>= c/6`, `w = 10–12`):** `0.732x` (−26.8%)

Classes (b) and (c) already exceed a 30% wall-time reduction (`<= 0.700x`), whereas Classes (a) and (d) still trail the `<= 0.700x` target because of five concrete bottlenecks in Factored Cone (`W = 10–11`) and Split (`W = 10–14`) lookahead. Wave 3 defines five surgical optimization tracks (**O19–O23**) to push **every** class below `0.700x` (targeting `<= 0.65x`) while preserving 100% exhaustive search parity, `< 10 GiB` peak RSS, bidirectional `.dmp` compatibility, and single-binary portability across `x86_64` Linux, `aarch64` Linux, and Apple Silicon macOS.

## The Problem

1. **`a_c7_w11_fac` regression (`+6.1%`, `275 MB` vs `15 MB` RSS):** `SPLIT_AUTO_WIDTH_SLOW = 11` (`params.rs:16`) switches slow `W = 11` searches to split mode, eagerly mapping and faulting 275 MB of `SplitCache` pages on short deepening runs while C runs factored cone in 15 MB.
2. **Uncached `i13` / `prepare_inner_23_w` recomputation in `look_ahead_fast_factored_w` (`W = 10–11`):** Across sibling candidates `cand` at the same `cand_row`, `list12`, `list13`, `tables23`, and all `(i12, i13)` `M_l`/`M_h` masks are 100% invariant, yet `look_ahead_fast_factored_w` (`lookahead.rs:3226-3291`) recomputes them from scratch on every sibling.
3. **512 B stack zeroing and scalar `i22` gather loops in `FactoredTables` and `split_half_set_w`:** `prepare_inner_23_w` (`tables.rs:1415-1465`) zero-initializes 512 B of `ml_buf`/`mh_buf` on every call and eagerly computes all `M_l[u]` (even in `look_ahead_c3_factored_w` before checking `m22`), while `factored_inner_with_23_m22_w` and `split_half_set_w` run scalar `i22` byte-gather loops.
4. **Global `SplitCache` atomic/LLC latency on Cartesian-ordered sibling candidates:** `FactoredTables::rows_w` emits candidates in `(outer cand_low, inner cand_high)` order, so consecutive siblings share `cand_low` and repeat `cand_high` with invariant `sl.ctx_l`/`sl.ctx_h` (when `t != p`), yet every candidate re-probes the 1.15 GiB global `SplitCache` with `AtomicU64` + `fence(Acquire)` (`dmb ishld` on `aarch64`).
5. **Split-mode 2× cache-line waste on `known13 == true` phases, 3× redundant hashing, and 16-branch scalar intersect:** When `known13 == true` (`c/4`, `c/5`, `c/6`), `ov13` is constant so 12 of 16 words in `LocalSet` are zero, yet `(ov12 << 2) | ov13` spreads the 4 active words across both 64 B cache lines. Meanwhile, `look_ahead_split_loop[_avx2]_w` hashes `long_slice` elements 3 times and `lookup_and_intersects_w` branches 16 times per hit.

## Goals

* **All four classes `<= 0.700x` (ideally `<= 0.65x`)** on `./tools/bench_classes.sh --rounds 5 --class all`:
  * Class (a): `0.813x` → `<= 0.68x` (flipping `a_c7_w11_fac` from `+6.1%` to `<= -25%` and cutting `a_c7_w10_fac` / `a_c8_w10_fac` to `<= -30%`).
  * Class (b): maintain `<= 0.68x` (no regression).
  * Class (c): maintain `<= 0.68x` (no regression).
  * Class (d): `0.732x` → `<= 0.68x` (cutting `d_c4_w10_spl_t4`, `d_c5_w11_fac_t4`, `d_c5_w12_spl_t4`, `d_c6_w10_fac_t4` by 15–30%).
* **Exhaustiveness & Parity:** 0 mismatches on `--features la-verify` across `W = 4..=14` (pair, factored, split, `-t 1` and `-t 4`), `341/341` on `rust-anything app replay`, `667/667` on `rust-anything gate rust/qfind-pure-rs`.
* **Memory, Portability & Safety:** Peak RSS `< 10 GiB`, single binary (`x86_64` Linux, `aarch64` Linux, Apple Silicon macOS), bidirectional `.dmp` compatibility, `#![forbid(unsafe_code)]` in `rust/qfind-pure-rs`, `// SAFETY:` on every `unsafe` block in `rust/app`, zero `clippy -D warnings` or `cargo fmt` issues.

## Non-Goals

* Modifying `current/qfind.c`, `current/common.h`, `original-2.4b/`, `original-with-readouts/`, or `experiments/`.
* Modifying `PairTables` or `W <= 9` lookahead (Classes (b) and (c) already pass).
* Adding global dense `r22_bits` tables (`36–64 MiB` startup/L3 trap).
* Changing `.dmp` format or `--help` text.

---

## Technical Plan

### Track O19: Revert `SPLIT_AUTO_WIDTH_SLOW` to `12` (`params.rs`)

* Change `SPLIT_AUTO_WIDTH_SLOW` in `rust/app/src/qfind/params.rs` from `11` to `12` (so `auto` uses `SPLIT_AUTO_WIDTH = 12` uniformly, matching C and `--help`).
* Verify `341/341` `rust-anything app replay` parity.

### Track O20: Transposed `ov_masks` (`res_bits <= 6`) + In-Place `MaybeUninit` `FactoredInner23` + Lazy `M_l`/`M_h` (`tables.rs`, `lookahead.rs`)

1. **Compact transposed `ov_masks` in `FactoredTables` (`tables.rs`):**
   * Add `pub low_half_ov_masks: AlignedBuf<[u64; 4]>` and `pub high_half_ov_masks: AlignedBuf<[u64; 4]>` populated inside `build_half_table` whenever `result_bits <= 6` (empty `AlignedBuf` when `result_bits > 6`, e.g., `W = 13` high half and `W = 14` both halves).
   * In the existing `for (r3, &r4)` scatter loop (`tables.rs:991-1006`), set `pair_ov_masks[ov] |= 1u64 << r4u;` (zero extra rule evaluations).
   * Footprint: `num_pairs * 32 B` -> `256 KiB` at `W=10`, `640 KiB` at `W=11`, `1 MiB` at `W=12`, `512 KiB` (`low` only) at `W=13` (`< 1 ms` startup; L2/L3-resident). Keep `memusage` unchanged if `tables+index` MB rounding in `replay` is sensitive.
2. **In-place `MaybeUninit` `FactoredInner23` with lazy `ml_ready`/`mh_ready` (`tables.rs`):**
   * Replace `ml_ptr`/`mh_ptr`/`ml_buf`/`mh_buf` (576 B) with:
     * `ml_ready: u8`, `mh_ready: u8`
     * `ml_bits: [MaybeUninit<[u64; 4]>; 4]` (128 B)
     * `mh_bits: [MaybeUninit<[u64; 4]>; 4]` (128 B)
   * Add `pub fn new_empty() -> Self` initializing only the ~48 B scalar header and setting `ml_bits: [MaybeUninit::uninit(); 4]`, `mh_bits: [MaybeUninit::uninit(); 4]` (0 B `memset` on the 256 B mask arrays).
   * Update non-const `prepare_inner_23` (`tables.rs:1160`) to initialize `ml_ready: 0, mh_ready: 0, ml_bits: [MaybeUninit::uninit(); 4], mh_bits: [MaybeUninit::uninit(); 4]`.
   * Replace `prepare_inner_23_w` with `pub fn prepare_inner_23_into_w<const W: usize>(&self, ref23: u32, row12: usize, row13: usize, out: &mut FactoredInner23) -> bool`, which unconditionally resets `out.ml_ready = 0; out.mh_ready = 0;` whenever `m23 != 0`.
   * In `factored_inner_with_23_m22_w`:
     * Guard the bit-parallel path on `lr <= 6 && hr <= 6` (`W <= 12`).
     * Compute `r22_l_bits: [u64; 4]` on the stack for set bits `v` of `m22` (`b_l |= 1u64 << (usize::from(*e22l.add(i22)) & rm)`).
     * Inside `while mu != 0`: lazily populate `desc.ml_bits[u]` when `(desc.ml_ready & (1 << u)) == 0` by ORing `low_half_ov_masks[l13_shift | r23]` across `s23l..t23l` (4 `u64` ORs per `r23`).
     * Compute `a_l` in 4 register ANDs (`(b_l & ml[0]) != 0`, ..., `(b_l & ml[3]) != 0`) — zero `i22` inner loop.
     * Only if `a_l != 0`: lazily populate `desc.mh_bits[u]` when `(desc.mh_ready & (1 << u)) == 0` from `high_half_ov_masks`, lazily compute `r22_h_bits[v]` (`b_h |= 1u64 << (usize::from(*e22h.add(i22)) >> 1)`, cached in `r22_h_bits: [u64; 4]` with `r22_h_ready: u8`), and test `(b_h & mh[ov33]) != 0` for set bits `ov33` of `a_l`.
   * Keep the existing `W > 12` fallback path intact.
3. **`look_ahead_c3_factored_w` (`lookahead.rs`):**
   * Allocate one `let mut desc23 = FactoredInner23::new_empty();` outside `for i12 in 0..list12.len()` and call `fac.prepare_inner_23_into_w::<W>(table23, row12, cand, &mut desc23)`. Because `ml_ready = 0` is lazy, zero `M_l` unioning occurs unless an `r11` has `m22 != 0`.

### Track O21: Incremental `U33[i12]` Bitset Cache in `look_ahead_fast_factored_w` (`6 <= W <= 11`, `lookahead.rs`)

For `6 <= W <= 11`, `lr <= 5` (`1 << lr <= 32` fits in `u32`) and `3 <= hr <= 6` (`8 <= 1 << hr <= 64`, so `hr_len / 8 >= 1`). The exact set of all `(r22_l, r22_h)` pairs valid for at least one `(i13, r23)` at a fixed `i12` is a bitset `U33[i12]` of `[u32; 1 << hr]` (`128 B` = `16` `u64`s at `W=10`; `256 B` = `32` `u64`s at `W=11`).

Design:
1. **Reuse `LookaheadLevel`'s `u33_bits: Vec<u64>` and `done_i13: Vec<u16>` + add `u33_nonempty_h: Vec<u64>` (8 B per `i12`):**
   * In `built1`: early-return if `list12.is_empty() || list13.is_empty()`. Only grow `u33_bits` if `u33_bits.len() < list12.len() * u33_words` (NO eager full-buffer `memset`!). Clear and resize `done_i13` (`list12.len()`, `0u16`) and `u33_nonempty_h` (`list12.len()`, `0u64`).
   * Lazily zero ONLY the `u33_words` slice for `i12` right before advancing `i13` from `0`.
2. **Hoist `(b_l: u32, b_h: u64)` once per `i12`:**
   * After building `keep11` (`nk > 0`), build a compact stack/scratch list of `(b_l: u32, b_h: u64)` pairs for every `(k, v)` (`b_l |= 1u32 << (usize::from(*e22l.add(i22)) & rm)` using compile-time `rm = (1usize << lr) - 1`, never hardcoded `31`; `b_h |= 1u64 << (usize::from(*e22h.add(i22)) >> 1)`).
   * Fast test function `u33_matches_pairs(u33_u32, nonempty_h, pairs)`: for each `&(b_l, b_h)` in `pairs`, `let mut mh = b_h & nonempty_h; while mh != 0 { let r22h = mh.trailing_zeros() as usize; mh &= mh - 1; if (u33_u32[r22h] & b_l) != 0 { return true; } }`.
3. **Pre-check & incremental `i13` expansion (`AGENTS.md §5` watermark invariant):**
   * If `done > 0`: run `u33_matches_pairs` immediately. On hit, `return true` with 0 `i13` iterations!
   * Else (`done == 0`): zero ONLY `u33_bits[base..base + u33_words]`.
   * Loop `for i13 in done..list13.len()`:
     * Look up `m23 = fac.m22_w::<W>(table23, row12)`. If `m23 == 0`, store `done_i13[i12] = (i13 + 1) as u16` and `continue` (no re-test of `pairs`!).
     * For each set bit `u` of `m23`:
       * Compute `ml: [u32; 4]` from `low_half_ov_masks[l13_shift | r23]` (low 32 bits) across `s23l..t23l`.
       * Build `ml_comb: [u32; 16]` in 12 ORs: `ml_comb[0] = 0; for m in 1..16 { ml_comb[m] = ml_comb[m & (m - 1)] | ml[m.trailing_zeros() as usize]; }`.
       * Compute `mh_nibbles` (length `hr_len`, `8..=64` B): direct pointer if `len_h == 1`, else copy `r23_0` and OR word-wise (`u64`, `words = hr_len / 8 >= 1`).
       * Update `u33_u32[r22h] |= ml_comb[mh_ptr[r22h] as usize]` for `r22h in 0..hr_len` and set bit `r22h` in `nonempty_h` when `u33_u32[r22h] != 0`.
     * Store `done_i13[i12] = (i13 + 1) as u16` and `u33_nonempty_h[i12] = nonempty_h` **before** calling `u33_matches_pairs` and returning `true`.
   * After loop (`done == list13.len()`): if `nonempty_h == 0`, mark `list12[i12] |= 0x8000` (dead `i12`).
4. **Widths `W < 6` or `W >= 12`:** Fall through to O20's `FactoredInner23` path.

### Track O22: `known13` Word Transpose + Worker-Local `SplitLowCache` + SoA `SplitL0Cache` (`lookahead.rs`)

1. **Transpose `LocalSet` word index from `(ov12 << 2) | ov13` to `(ov13 << 2) | ov12`:**
   * Update `split_half_set` (`lookahead.rs:2249`) and `split_half_set_w` (`lookahead.rs:3587`) to write `*set.get_unchecked_mut((ov(u13) << 2) | ov12) |= acc`.
   * **Sound `known13` 4-word hot hit path (zero stale-word aliasing):**
     * Compute `known13_base = usize::from(sl.single13_h & 3) * 4` **after** the `if phases.triple_off[row_phase] == phases.period` block in `look_ahead_split_inner_w`.
     * Specialize `look_ahead_split_loop[_avx2]_w::<W, const KNOWN13: bool>`.
     * On **cold misses** (`compute_and_store_miss[_w]`): continue writing all 16 words (`LocalSet::ZERO` with the 4 active words populated) to `AlignedSet` and `SplitL0Cache` — guaranteeing that all 12 inactive words are always `0` and completely eliminating any aliasing with non-`_w` `look_ahead_split` / `lookup_with_tabs`!
     * On **hot hits** when `KNOWN13 == true`: prefetch only the single 64 B cache line containing `words[known13_base]` (offset `0` if `known13_base < 8`, `64` if `known13_base >= 8`), and load/OR/intersect/zero-check only `words[known13_base..known13_base + 4]` (4× fewer word ops, 1 cache line instead of 2!).
2. **Self-keyed `SplitLowCache` in `WorkerScratch` (~544 B, L1d-resident, zero `SplitLevel` bloat):**
   * Keep `SplitLevel` at ~144 B! Add a single `SplitLowCache` directly to `WorkerScratch`:
     `struct SplitLowCache { low_a: usize, ctx_l: u64, cand_low: u16, ready_mask: u8, nonzero_mask: u8, unions: [LocalSet; 4] }` (initialized with `cand_low: u16::MAX, ready_mask: 0`).
   * Because `union_low[v]` is a pure function of `(low_a, ctx_l, cand_low)`, it needs **zero** `forget_level` invalidation!
   * Concrete 3-branch rule in `look_ahead_split_loop[_avx2]_w` (with `can_cache_low = phases.triple_off[row_phase] != phases.period`):
     * If `can_cache_low` and `(low_cache.low_a, low_cache.ctx_l, low_cache.cand_low) != (sl.low_a, sl.ctx_l, cand_low as u16)`, reset `low_cache.low_a = sl.low_a; low_cache.ctx_l = sl.ctx_l; low_cache.cand_low = cand_low as u16; low_cache.ready_mask = 0; low_cache.nonzero_mask = 0;`.
     * For each set bit `v` of `common`:
       1. If `can_cache_low && (low_cache.ready_mask & (1 << v)) != 0`: if `(low_cache.nonzero_mask & (1 << v)) == 0 { continue; }`; else intersect `slice_h` directly against `&low_cache.unions[v]`.
       2. Else if `can_cache_low && slice_l.len() <= slice_h.len()`: compute `union_short` from `slice_l`, store into `low_cache.unions[v]`, set `ready_mask |= 1 << v` and (if non-zero) `nonzero_mask |= 1 << v`; if zero `continue;`, else intersect `slice_h` against `&low_cache.unions[v]`.
       3. Else: standard `short_slice`/`long_slice` path without touching `low_cache`.
3. **Thread-local SoA `SplitL0Cache` in `WorkerScratch` (`Option<Box<SplitL0Cache>>`, 68 KiB):**
   * `struct SplitL0Half { keys: [u64; 256], sets: [LocalSet; 256] }` (`2 KiB + 32 KiB = 34 KiB/half`, 0 padding, `keys` initialized to `u64::MAX`, lazily boxed on first split call so non-split searches allocate 0 bytes).
   * Index: `l0_idx = (key.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 56) as usize`.
   * On L0 hit (`l0.keys[l0_idx] == key`): direct non-atomic NEON/AVX2 `set_intersects` / `set_or_into` (or 4-word when `KNOWN13 == true`) — 0 atomics, 0 `dmb ishld` fences, 0 global LLC misses.
   * On L0 miss: query global `SplitCache` (preserving cross-thread sharing), write `(key, full 16-word LocalSet)` into `l0`, and return.

### Track O23: `split_half_set_w` Bit-Parallel `ov_masks` + L0-Gated Ring-Buffer Hashing & 4-Word Branchless Intersect (`lookahead.rs`)

1. **Bit-parallel `split_half_set_w` (gated on `res_bits <= 6`, covering `W <= 12` both halves AND `W = 13` low half):**
   * Inside `for &u12_u8 in list12`: hoist `r22_bits: [u64; 4]` once per `u12` (outside `for &u13_u8 in list13`), plus `m22_full_mask: u64` (nibbles `0xF` at each set `ov22 << 4`).
   * Inside `for &u13_u8 in list13`: initialize `acc = *set.get_unchecked((ov(u13) << 2) | ov12)`. Skip `ov23` if `(acc & (m22_full_mask << s23_shift)) == (m22_full_mask << s23_shift)`.
   * For each active `ov23`: union `ov_masks[(u13 << bits) | u23]` across `s23..s23+len23` into `u33_ov: [u64; 4]` (4 `u64` ORs per `u23`). For each active `ov22` in `m22` whose nibble in `acc` is not `0x0F`, compute `nib` via 4 register ANDs `(r22_bits[ov22] & u33_ov[b]) != 0` — zero `i22` inner loop.
   * For `res_bits > 6` (`W = 13` high half, `W = 14` both halves): keep scalar path with hoisted `s22[4]`/`e22[4]` and `if nib == 0x0F { break; }`.
2. **L0-gated 4-entry ring-buffer hashing in `look_ahead_split_loop[_avx2]_w`:**
   * For `long_slice`: check `l0.keys[l0_idx] == key` at `i + PF_DIST`; on L0 hit store `usize::MAX` in `pf_idx[(i + PF_DIST) & 3]` (suppressing global prefetch so L1/L2 is not polluted!); on L0 miss compute global `idx = split_cache_slot_shift(key, shift)` once, prefetch meta, and store `idx` (reusing `pf_idx[(i + PF_SET_DIST) & 3]` for set prefetch and `pf_idx[i & 3]` for lookup).
   * For `short_slice`: store `short_idx: [usize; 64]` (with `usize::MAX` for L0 hits) to avoid double-hashing and suppress global prefetches on L0 hits.
3. **4-word branchless `lookup_and_intersects_w` & `aarch64` NEON `vmaxvq_u32` (KEEP writer `fence(Ordering::Release)`!):**
   * Replace the 16-branch scalar loop in `lookup_and_intersects_w` with 4-word branchless `AtomicU64::load(Ordering::Relaxed)` chunks (1 chunk of 4 words when `KNOWN13 == true`, 4 chunks when `KNOWN13 == false`).
   * **Keep `fence(Ordering::Release)`** at `lookahead.rs:503, 579` (required for `aarch64` seqlock soundness).
   * On `aarch64`, replace `vgetq_lane_u64(any, 0) | vgetq_lane_u64(any, 1)` inside `set_intersects` (`!= 0`) and `set_is_zero` (`== 0`) with `vmaxvq_u32(vreinterpretq_u32_u64(any))`.

---

## Detailed Implementation Plan & Verification Gates

* **Phase 1 (O19 + O20):** `params.rs`, `tables.rs`, `lookahead.rs`.
* **Phase 2 (O21):** `lookahead.rs` (`U33[i12]` for `6 <= W <= 11` + unit test).
* **Phase 3 (O22 + O23):** `lookahead.rs` (`known13` transpose + `SplitLowCache` + `SplitL0Cache` + bit-parallel `split_half_set_w` + L0-gated ring-buffer + 4-word branchless intersect + NEON `vmaxvq_u32`).
* **Verification Commands (per `AGENTS.md §4`):**
  * `cargo fmt --manifest-path rust/app/Cargo.toml --check`
  * `cargo clippy --manifest-path rust/app/Cargo.toml --all-targets --all-features -- -D warnings`
  * `cargo clippy --manifest-path rust/qfind-pure-rs/Cargo.toml --all-targets --all-features -- -D warnings`
  * `cargo test --manifest-path rust/app/Cargo.toml --all-targets`
  * `rust-anything gate rust/qfind-pure-rs`
  * `rust-anything app replay` (341/341)
  * `la-verify` (`--release --features la-verify`): 0 mismatches across `W = 4..=14` (factored `c/3, c/5, c/6, c/7, c/8`, split `c/3, c/4, c/5, c/7, c/8`, `-t 1` and `-t 4`, wrapping wide runs with `timeout 5s`, exit codes `0`/`124` clean).
  * `./tools/bench_classes.sh --rounds 5 --class all` (target: `<= 0.700x` geomean in every class `(a)`, `(b)`, `(c)`, `(d)`).
  * Rollback/tuning rule: if any track regresses any class by `> 1–2%` on 5-round medians, tune (e.g., `SplitL0Cache` size `128/256/512`) or revert that sub-change.
