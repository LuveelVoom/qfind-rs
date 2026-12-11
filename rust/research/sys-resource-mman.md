# Research: `<sys/resource.h>`, `<unistd.h>`, `<sys/mman.h>`, and Platform Timing/Memory APIs

## Scope
Complete inventory of `<sys/resource.h>`, `<unistd.h>`, `<sys/mman.h>`, and `<time.h>` usage in `current/common.h` and `current/qfind.c`, mapped to Rust `std` and `libc` across Linux and macOS (ADR-004, ADR-005).

---

## 1. Linux `mmap` + 2 MiB-Aligned Transparent Huge Pages (`common.h:934-980`)
- Minimum chunk size: `TABLE_CHUNK_MIN_WORDS = (8 << 20) / 2` = 4,194,304 `u16` words (8 MiB).
- Refill trigger: `if siz + (1 << width) > table_chunk_left`.
- On Linux (`#[cfg(target_os = "linux")]`): over-allocate `bytes + 2 MiB` via `libc::mmap(..., PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0)`, check `raw == libc::MAP_FAILED` (NOT `is_null()`), align via `raw.align_offset(HUGE)` + `raw.byte_add(offset)`, and advise `libc::madvise(aligned, bytes, libc::MADV_HUGEPAGE)`. On failure, fall back to zeroed heap allocation (`vec![0u16; words].into_boxed_slice()`).
- On `Drop`: call `libc::munmap(raw, bytes + HUGE)` (original unaligned pointer and full mapped length).
- Memory accounting: add `2 * table_chunk_left` (bytes) to `memusage`; abort with `"Aborting due to excessive memory usage\n"` + exit 1 if `params[P_MEMLIMIT] >= 0 && memusage > memlimit`.

---

## 2. Linux & macOS RSS and Peak Memory Measurement (`common.h:233-257`)
- **Current RSS**:
  - Linux (`#[cfg(target_os = "linux")]`): parse 2nd field of `/proc/self/statm`, multiply by `libc::sysconf(libc::_SC_PAGESIZE) as f64 / 1_048_576.0` (verify `sysconf > 0`, never hardcode 4096).
  - Non-Linux: return `None`.
- **Peak RSS**:
  - `MaybeUninit::<libc::rusage>::zeroed()` + `libc::getrusage(libc::RUSAGE_SELF, ...)`.
  - **macOS (`#[cfg(target_os = "macos")]`)**: `ru.ru_maxrss as f64 / 1_048_576.0` (bytes -> MiB).
  - **Linux (`#[cfg(not(target_os = "macos"))]`)**: `ru.ru_maxrss as f64 / 1024.0` (KiB -> MiB).
- Format strings (`common.h:255-256, 3711`):
  - Linux: `"  [{:.1}s, mem {:.0} MB (peak {:.0}), tables+index {} MB]"`
  - Non-Linux: `"  [{:.1}s, peak mem {:.0} MB, tables+index {} MB]"`
  - Final: `"Total time {:.1} s, peak memory {:.0} MB, tables+index {} MB\n"`

---

## 3. Monotonic & Wall-Clock Timers (`common.h:211-231, 1774, 2162-2164, 3703`)
- Monotonic elapsed: `std::time::Instant::now()` captured at program entry.
- Local-time log prefix (`"%d/%m/%y %H:%M:%S "`): `libc::time` + thread-safe `libc::localtime_r`.
- `@time` hex stamp: `SystemTime::now().duration_since(UNIX_EPOCH).unwrap_or_default().as_secs() & 0xff_ffff` formatted `{:06x}`.
- Dump interval: `last_dump.elapsed().as_secs() >= dump_interval as u64`.
