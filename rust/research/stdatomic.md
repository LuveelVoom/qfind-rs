# Research: `<stdatomic.h>`, Seqlock Memory Ordering, and C Integer/Hash Semantics

## Scope
Complete inventory of `<stdatomic.h>` and GCC `__atomic_*` builtins in `current/common.h` and `current/qfind.c`, formal memory-ordering analysis of the lock-free `SplitCacheEntry` seqlock under `std::sync::atomic`, and subtle C signed/unsigned wrapping, shift, and hash semantics required for exact single-threaded equivalence (ADR-002).

---

## 1. Inventory of `<stdatomic.h>` and `__atomic_*` Operations

### A. `pairTable` Lazy Table Publication
- `common.h:127, 898`: `_Atomic(uint16_t*) *pairTable`, allocated demand-zeroed (`calloc`).
- `common.h:658` (`tableForPair`): `atomic_load_explicit(&pairTable[row12], memory_order_acquire)`.
- `common.h:1157, 1173` (`buildTable`, inside `critical(updateTable)`): `atomic_store_explicit(..., result, memory_order_release)`.
- `common.h:1165, 1021`: relaxed/locked reads during dedupe and rehash.

### B. Deepening Early-Exit Counters (`common.h:2123-2128, 2150`; `qfind.c:1347-1350, 1363, 1389`)
- `remainingItems`: init `SeqCst`, decrement `Relaxed`, poll `Relaxed`.
- `forceExit`: init `SeqCst`, set `SeqCst` on ship limit (`aborting != 0`), poll `Relaxed`.
- `passed`: init `SeqCst`, increment `Relaxed`, poll `Relaxed`.
- Use `AtomicI64` / `AtomicUsize` for `remaining_items` and `passed` (avoids `i32` wrap at `-q 31`), `AtomicBool` for `force_exit`.

### C. `splitCache` & `SplitCacheEntry` Seqlock (`current/qfind.c:781-828`)
- `SplitCacheEntry` MUST store `seq: AtomicU64`, `key: AtomicU64`, `set: [AtomicU64; 16]` so concurrent reader loads and writer stores are 100% data-race-free under Rust's memory model.
- **Reader (`qfind.c:809-818`)**:
  1. `seq = e.seq.load(Ordering::Acquire)`
  2. If `seq != 0 && (seq & 1) == 0 && e.key.load(Ordering::Relaxed) == key`:
  3. Load `got[w] = e.set[w].load(Ordering::Relaxed)` for `w in 0..16`
  4. `fence(Ordering::Acquire)`
  5. If `e.seq.load(Ordering::Relaxed) == seq`, accept `got`.
- **Writer (`qfind.c:822-827`)**:
  1. `old = e.seq.load(Ordering::Relaxed)`
  2. If `(old & 1) == 0` and `e.seq.compare_exchange(old, old.wrapping_add(1), Ordering::Acquire, Ordering::Relaxed).is_ok()`:
  3. **Insert `fence(Ordering::Release)`** before payload stores (closes the formal C11/ARM64 fence-to-fence synchronization gap with the reader's `fence(Acquire)`).
  4. Store `e.key` and `e.set[w]` (`Ordering::Relaxed`).
  5. `e.seq.store(old.wrapping_add(2), Ordering::Release)`.

---

## 2. Subtle C Integer, Shift, Wrapping, and Hash Semantics

1. **`genStatCounts()` (`common.h:1185-1232`)**: MUST use `u32::wrapping_add` (counts overflow 32 bits at width 14) and `usize`/`u32` loop variables because `s = width + 2` reaches `16`.
2. **`seenHashIndex()` (`common.h:1243-1258`)**: MUST use `u64` wrapping arithmetic and **signed** arithmetic right shifts:
   ```rust
   h = h.wrapping_add((((h as i64) >> 16) as u64).wrapping_mul(269));
   h = h.wrapping_add((((h as i64) >> 8) as u64).wrapping_mul(269));
   ```
   Also hashes `r` plus `nRowsInState` (`2*period`) parent rows (`2*period + 1` rows total).
3. **`splitMemoOr` Fibonacci hash (`qfind.c:799, 808`)**: `(key.wrapping_mul(0x9E37_79B9_7F4A_7C15u64) >> (64 - split_cache_bits)) as usize`.
4. **`hashTableWords()` (`common.h:988-1011`)**: 4-lane `u64` `wrapping_mul` with `0x9E37_79B9_7F4A_7C15u64`.
5. **`cacheLookup()` (`common.h:2063-2081`)**: `u64` wrapping arithmetic; empty lists must return 0 before lookup; valid list IDs must be non-zero.
6. **`enqueue()` parent offset (`common.h:1694-1695`)**: `b.checked_sub(base).filter(|&o| o <= max_parent_offset)`.
7. **`buildTable()` `-1` sentinel (`common.h:1082`)**: `low_tab[row3 & lm] | hi_tab[row3 >> hishift] < 0` on `i32`.
8. **`subperiodTest()` (`qfind.c:972`)**: use `i64` + `rem_euclid(period as i64)` so indexing `equivRow` is always non-negative.
9. **`bucketRank()` (`common.h:578`)**: `chunk & ((1u64 << (r & 63)) - 1)` + `.count_ones()`.
