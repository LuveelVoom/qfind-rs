# Research: `<omp.h>`, OpenMP Concurrency, and `_Thread_local` Buffers

## Scope
Complete inventory of `<omp.h>`, `_OPENMP`, `#pragma omp` directives, and `_Thread_local` buffers across `current/common.h` and `current/qfind.c`, mapped to Rust standard-library concurrency primitives (`std::thread::scope`, `std::thread::available_parallelism`, `std::sync::{Mutex, OnceLock, atomic}`), with concrete semantic and performance traps for the port.

---

## 1. Inventory of `<omp.h>` / `_OPENMP` Usage

### Header & Fallback Macros
- `current/common.h:20-26`: Conditionally includes `<omp.h>` under `#ifdef _OPENMP`; otherwise stubs `omp_get_thread_num() -> 0`, `omp_get_num_procs() -> 2`, and `omp_set_num_threads(x) -> (no-op)`.
- `current/common.h:2280-2283, 2292-2296, 2441-2443, 3192-3194, 3218-3221, 3236-3238, 3340-3344`: CLI options (`-t`/`--threads`, `--enable-early-exit`/`--disable-early-exit`), help text, and `echoParams()` guarded by `#ifdef _OPENMP`. In Rust, multithreading is always enabled (equivalent to `_OPENMP` always defined).

### Runtime Functions
| C Call | Location | Behavior in C | Rust Replacement |
| --- | --- | --- | --- |
| `omp_get_num_procs()` | `current/common.h:2994` | Sets default `params[P_NUMTHREADS] = n > 1 ? n - 1 : 1` | `std::thread::available_parallelism()`: `let n = available_parallelism().map(NonZeroUsize::get).unwrap_or(2); if n > 1 { n - 1 } else { 1 }` |
| `omp_set_num_threads(params[P_NUMTHREADS])` | `current/common.h:3672` | Configures OpenMP thread-team size once in `searchSetup()` after CLI/dump parsing and `checkParams()` (`common.h:2744-2745` enforces `> 0`) | Size the worker pool / scoped thread count to `params[P_NUMTHREADS] as usize` |
| `omp_get_thread_num()` | `current/common.h:1035` (`buildTable`), `current/common.h:2073` (`cacheLookup`), `current/common.h:2087` (`cacheStore`) | Dense thread index `0 <= tid < num_threads` used to index `buildScratch` (`common.h:1039`), `tableScratch` (`common.h:1043`), and `cache[tid]` (`common.h:2073, 2087`) | Pass dense `tid: usize` or an owned/mutably borrowed `&mut WorkerScratch` directly into each worker closure — never use `std::thread::current().id()` |

---

## 2. Parallel Regions & Dynamic Scheduling

There are exactly two parallel loops in `current/`:

### Site A: `deepen()` (`current/common.h:2131-2155`)
- `#pragma omp parallel` (`common.h:2131`) creates/resumes the team of `params[P_NUMTHREADS]` threads.
- Each thread allocates private DFS stacks inside the parallel region (`common.h:2133-2143`, freed at `2152-2154`): `candEnd`, `candLeft`, `pathRows` of length `deepeningAmount + 4 * params[P_PERIOD]`.
- `#pragma omp for schedule(dynamic, CHUNK_SIZE)` (`common.h:2146`, where `CHUNK_SIZE = 1` at `common.h:45`) distributes `for (j = qHead; j < qTail; j++)` one node at a time.
- Loop body (`common.h:2148-2150`): skips `EMPTY(j)` nodes, runs `depthFirst()`, sets `MAKEEMPTY(j)` on 0, decrements `remainingItems` (`memory_order_relaxed`).

**Disjoint-Ownership Invariant in `deepen()`**:
- Every active queue node `k` in `[qHead, qTail)` has `PARENT(k) < qHead`.
- Therefore `queueRows[0..qHead]` is strictly read-only during `deepen()`, while each index `j` in `[qHead, qTail)` is exclusively read/written (`MAKEEMPTY(j)`) by the single worker that claims `j`.
- Likewise, `extensionIndex[extQHead + j - qHead]` (`qfind.c:1251, 1298, 1352, 1366`; `common.h:2239`) maps bijectively to `j`.
- **Zero-`unsafe` Rust representation**: Split `queue.rows` at `q_head` (`let (ancestors, active) = queue.rows.split_at_mut(q_head)`), and view `active` and `ext_index[ext_q_head..ext_q_head + len]` through `AtomicU16::from_mut_slice` and `AtomicU32::from_mut_slice`.

### Site B: `bfsPrecompute()` (`current/qfind.c:1066-1086`)
- Short-circuits when `params[P_NUMTHREADS] < 4` (`qfind.c:1067`).
- Collects up to `BFS_BATCH = 256` (`qfind.c:1062`) non-empty, non-zero queue nodes into `preNodes[0..n]` (`qfind.c:1069-1070`).
- `#pragma omp parallel for schedule(dynamic, 1)` (`qfind.c:1071`) evaluates `getSuccessors` + `lookAhead` for each `preNodes[j]` and writes results into disjoint slices `preRes[j * DECODE_CAP .. (j + 1) * DECODE_CAP]`.
- `process()` consumes `preRes` sequentially in exact BFS order (`qfind.c:1105-1106, 1184`); `deepen()` drops the batch (`preN = preCursor = 0`, `common.h:2101`).

### Rust Dynamic-Scheduling Pattern
- Use an `AtomicUsize` cursor initialized to `0`; each worker loops `let idx = cursor.fetch_add(1, Ordering::Relaxed); if idx >= len { break; }`.
- For `num_threads == 1`, bypass threading entirely and run a plain sequential loop on the main thread.

---

## 3. Named `#pragma omp critical(name)` Sections

| Critical Name | Locations | Protected State | Rust Mapping |
| --- | --- | --- | --- |
| `updateTable` | `current/common.h:1144-1174` (`buildTable`) | `tableDedupe`, `tableDedupeCap`, `tableDedupeCount`, `growTableDedupe()`, `tableAlloc()`, `memusage`, `pairTable` writes | `Mutex<PairTableWriter>` |
| `splitCacheAlloc` | `current/qfind.c:784-792` (`splitCacheAlloc`) | One-time lazy allocation of `splitCache[0]` and `splitCache[1]` | `OnceLock<[Box<[SplitCacheEntry]>; 2]>` |
| `findDeepIndex` | `current/qfind.c:1254-1257, 1291-1295`; `current/common.h:2217-2229` | `extensionRows[]` slot lookup, free/clear, and linear scan (`2 .. 1 << (DEPTHLIMIT + 1)`) | `Mutex<Vec<Option<Box<[u16]>>>>` |
| `printWhileDeepening` | `current/qfind.c:1333-1339, 1384-1387` | `longest`, `bufferPattern()` globals, `numFound`, `params[P_NUMSHIPS]`, `aborting`, `stdout` | `Mutex<OutputState>` + `AtomicI64` (`longest`) + `AtomicI32` (`aborting`) |

---

## 4. Concrete Semantic & Performance Traps
1. **Do not spawn fresh OS threads per `bfsPrecompute()` / `deepen()`** — keep reusable `Vec<WorkerScratch>` passed directly down hot functions (no `thread_local! { RefCell<...> }` overhead).
2. **Always invalidate per-level lookahead caches**: `laForgetLevel(currRow)` in `process()` (`qfind.c:1103`), `bfsPrecompute()` (`qfind.c:1078`), `depthFirst()` (`qfind.c:1329`), and `laForgetAll()` at start of `depthFirst()` (`qfind.c:1237`).
3. **Avoid C data races**: `longest` (`qfind.c:1332, 1337`) and `aborting` (`common.h:2223, 2230`, `qfind.c:1388`) must be atomic in Rust.
4. **Never parallelize `isVisited`/`enqueue`/`setVisited`** in `process()` (`qfind.c:1182-1193`).
