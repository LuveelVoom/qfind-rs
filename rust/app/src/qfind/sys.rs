use std::io::Write;
use std::mem::MaybeUninit;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

pub fn format_timestamp() -> String {
    let mut t: libc::time_t = 0;
    let mut tm = MaybeUninit::<libc::tm>::zeroed();
    // SAFETY: `t` and `tm` are valid stack pointers for POSIX `time` and `localtime_r`.
    let ok = unsafe {
        libc::time(&mut t);
        !libc::localtime_r(&t, tm.as_mut_ptr()).is_null()
    };
    if ok {
        // SAFETY: `localtime_r` returned non-null, so `tm` is fully initialized.
        let tm = unsafe { tm.assume_init() };
        format!(
            "{:02}/{:02}/{:02} {:02}:{:02}:{:02} ",
            tm.tm_mday,
            tm.tm_mon + 1,
            tm.tm_year.rem_euclid(100),
            tm.tm_hour,
            tm.tm_min,
            tm.tm_sec
        )
    } else {
        "00/00/00 00:00:00 ".to_string()
    }
}

pub fn print_timestamp() {
    print!("{}", format_timestamp());
}

pub fn unix_time_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

#[cfg(target_os = "linux")]
pub fn current_rss_mb() -> Option<f64> {
    let text = std::fs::read_to_string("/proc/self/statm").ok()?;
    let mut it = text.split_whitespace();
    let _pages: i64 = it.next()?.parse().ok()?;
    let res: i64 = it.next()?.parse().ok()?;
    if res <= 0 {
        return None;
    }
    // SAFETY: `sysconf(_SC_PAGESIZE)` is a read-only POSIX query with no pointer arguments.
    let page_size = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
    if page_size <= 0 {
        return None;
    }
    Some((res as f64) * (page_size as f64) / 1_048_576.0)
}

#[cfg(not(target_os = "linux"))]
pub fn current_rss_mb() -> Option<f64> {
    None
}

pub fn peak_rss_mb() -> f64 {
    let mut ru = MaybeUninit::<libc::rusage>::zeroed();
    // SAFETY: `ru` points to valid writable storage for `getrusage`.
    let rc = unsafe { libc::getrusage(libc::RUSAGE_SELF, ru.as_mut_ptr()) };
    if rc != 0 {
        return 0.0;
    }
    // SAFETY: `getrusage` succeeded (returned 0), initializing `ru`.
    let ru = unsafe { ru.assume_init() };
    #[cfg(target_os = "macos")]
    {
        (ru.ru_maxrss as f64) / 1_048_576.0
    }
    #[cfg(not(target_os = "macos"))]
    {
        (ru.ru_maxrss as f64) / 1024.0
    }
}

pub fn print_progress(start: Instant, memusage: i64) {
    let elapsed = start.elapsed().as_secs_f64();
    let peak = peak_rss_mb();
    let tables_mb = memusage >> 20;
    if let Some(cur) = current_rss_mb() {
        print!("  [{elapsed:.1}s, mem {cur:.0} MB (peak {peak:.0}), tables+index {tables_mb} MB]");
    } else {
        print!("  [{elapsed:.1}s, peak mem {peak:.0} MB, tables+index {tables_mb} MB]");
    }
}

pub fn print_compact_number(mut n: u64) {
    let suffix = if n >= 1_000_000 {
        n /= 100_000;
        'M'
    } else if n >= 1_000 {
        n /= 100;
        'k'
    } else {
        print!("{n}");
        return;
    };
    if n >= 100 {
        print!("{}{suffix}", n / 10);
    } else {
        print!("{}.{}{suffix}", n / 10, n % 10);
    }
}

pub fn flush_stdout() {
    let _ = std::io::stdout().flush();
}

/// Cache-line-isolated wrapper (128 B alignment covers both 64 B x86_64 and 128 B Apple Silicon/ARM).
#[allow(dead_code)]
#[repr(align(128))]
pub struct CachePadded<T>(pub T);

#[allow(dead_code)]
impl<T> CachePadded<T> {
    #[inline(always)]
    pub const fn new(value: T) -> Self {
        Self(value)
    }
}

impl<T> std::ops::Deref for CachePadded<T> {
    type Target = T;
    #[inline(always)]
    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

impl<T> std::ops::DerefMut for CachePadded<T> {
    #[inline(always)]
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.0
    }
}

pub const HUGE_PAGE_SIZE: usize = 2usize << 20;

/// Demand-zeroed anonymous memory mapping with 2 MiB alignment and `MADV_HUGEPAGE` on Linux
/// for allocations `>= 2 MiB`, falling back cleanly to 4 KiB pages if `madvise` fails.
pub struct AlignedMmap {
    #[cfg(unix)]
    raw_ptr: *mut libc::c_void,
    #[cfg(unix)]
    raw_len: usize,
    aligned_ptr: *mut u8,
    len: usize,
    #[cfg(not(unix))]
    layout: std::alloc::Layout,
}

// SAFETY: `AlignedMmap` uniquely owns its anonymous mapping until `Drop`.
unsafe impl Send for AlignedMmap {}
// SAFETY: Shared references only expose immutable access unless elements provide interior mutability.
unsafe impl Sync for AlignedMmap {}

impl AlignedMmap {
    /// Allocate `byte_len` demand-zeroed bytes using standard 4 KiB pages (no `MADV_HUGEPAGE`).
    /// Ideal for sparsely-touched per-worker caches (matching C's `calloc` without 2 MiB fault tax).
    pub fn new_zeroed_4k(byte_len: usize) -> Option<Self> {
        if byte_len == 0 {
            return None;
        }
        #[cfg(unix)]
        {
            // SAFETY: Anonymous private RW mapping of `byte_len > 0` bytes; checked against `MAP_FAILED`.
            let raw_ptr = unsafe {
                libc::mmap(
                    std::ptr::null_mut(),
                    byte_len,
                    libc::PROT_READ | libc::PROT_WRITE,
                    libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
                    -1,
                    0,
                )
            };
            if raw_ptr == libc::MAP_FAILED {
                return None;
            }
            Some(Self {
                raw_ptr,
                raw_len: byte_len,
                aligned_ptr: raw_ptr.cast::<u8>(),
                len: byte_len,
            })
        }
        #[cfg(not(unix))]
        {
            Self::new_zeroed(byte_len)
        }
    }

    /// Allocate `byte_len` demand-zeroed bytes. Returns `None` if allocation fails or `byte_len == 0`.
    pub fn new_zeroed(byte_len: usize) -> Option<Self> {
        if byte_len == 0 {
            return None;
        }
        #[cfg(target_os = "linux")]
        {
            if byte_len >= HUGE_PAGE_SIZE {
                let aligned_len = (byte_len + HUGE_PAGE_SIZE - 1) & !(HUGE_PAGE_SIZE - 1);
                let raw_len = aligned_len.checked_add(HUGE_PAGE_SIZE)?;
                // SAFETY: Anonymous private RW mapping of `raw_len > 0` bytes; checked against
                // `MAP_FAILED`, aligned via `align_offset`, and unmapped in `Drop`.
                let raw_ptr = unsafe {
                    libc::mmap(
                        std::ptr::null_mut(),
                        raw_len,
                        libc::PROT_READ | libc::PROT_WRITE,
                        libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
                        -1,
                        0,
                    )
                };
                if raw_ptr == libc::MAP_FAILED {
                    return None;
                }
                let offset = raw_ptr.align_offset(HUGE_PAGE_SIZE);
                // SAFETY: `offset < HUGE_PAGE_SIZE`, so `aligned_ptr..aligned_ptr + aligned_len`
                // lies strictly within `raw_ptr..raw_ptr + raw_len`.
                let aligned_ptr = unsafe { raw_ptr.byte_add(offset) }.cast::<u8>();
                // SAFETY: `aligned_ptr` and `aligned_len` are both 2 MiB-aligned within the mapping.
                // Failure is non-fatal (degrades cleanly to 4 KiB pages).
                unsafe {
                    let _ = libc::madvise(
                        aligned_ptr.cast::<libc::c_void>(),
                        aligned_len,
                        libc::MADV_HUGEPAGE,
                    );
                }
                return Some(Self {
                    raw_ptr,
                    raw_len,
                    aligned_ptr,
                    len: byte_len,
                });
            }
            // SAFETY: Anonymous private RW mapping of `byte_len > 0` bytes; checked against `MAP_FAILED`.
            let raw_ptr = unsafe {
                libc::mmap(
                    std::ptr::null_mut(),
                    byte_len,
                    libc::PROT_READ | libc::PROT_WRITE,
                    libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
                    -1,
                    0,
                )
            };
            if raw_ptr == libc::MAP_FAILED {
                return None;
            }
            Some(Self {
                raw_ptr,
                raw_len: byte_len,
                aligned_ptr: raw_ptr.cast::<u8>(),
                len: byte_len,
            })
        }
        #[cfg(all(unix, not(target_os = "linux")))]
        {
            // SAFETY: Anonymous private RW mapping of `byte_len > 0` bytes; checked against `MAP_FAILED`.
            let raw_ptr = unsafe {
                libc::mmap(
                    std::ptr::null_mut(),
                    byte_len,
                    libc::PROT_READ | libc::PROT_WRITE,
                    libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
                    -1,
                    0,
                )
            };
            if raw_ptr == libc::MAP_FAILED {
                return None;
            }
            Some(Self {
                raw_ptr,
                raw_len: byte_len,
                aligned_ptr: raw_ptr.cast::<u8>(),
                len: byte_len,
            })
        }
        #[cfg(not(unix))]
        {
            let layout = std::alloc::Layout::from_size_align(byte_len, 128).ok()?;
            // SAFETY: `byte_len > 0`, so `layout` has non-zero size.
            let aligned_ptr = unsafe { std::alloc::alloc_zeroed(layout) };
            if aligned_ptr.is_null() {
                return None;
            }
            Some(Self {
                aligned_ptr,
                len: byte_len,
                layout,
            })
        }
    }

    #[inline(always)]
    pub fn as_mut_ptr(&self) -> *mut u8 {
        self.aligned_ptr
    }

    #[allow(dead_code)]
    #[inline(always)]
    pub fn len(&self) -> usize {
        self.len
    }
}

impl Drop for AlignedMmap {
    fn drop(&mut self) {
        #[cfg(unix)]
        // SAFETY: `raw_ptr` and `raw_len` came directly from a successful `libc::mmap` call
        // and `AlignedMmap` uniquely owns the mapping.
        unsafe {
            libc::munmap(self.raw_ptr, self.raw_len);
        }
        #[cfg(not(unix))]
        // SAFETY: `aligned_ptr` was allocated with `self.layout` via `alloc_zeroed`.
        unsafe {
            std::alloc::dealloc(self.aligned_ptr, self.layout);
        }
    }
}

/// Typed buffer backed by `AlignedMmap` (2 MiB hugepages on Linux for `>= 2 MiB`), falling back to `Vec<T>`.
pub enum AlignedBuf<T> {
    Mmap { map: AlignedMmap, len: usize },
    Vec(Vec<T>),
}

impl<T: Copy + Default> AlignedBuf<T> {
    pub fn new_zeroed(len: usize) -> Self {
        let byte_len = len.saturating_mul(std::mem::size_of::<T>());
        if byte_len >= HUGE_PAGE_SIZE
            && std::mem::align_of::<T>() <= 4096
            && let Some(map) = AlignedMmap::new_zeroed(byte_len)
        {
            debug_assert_eq!((map.as_mut_ptr() as usize) % std::mem::align_of::<T>(), 0);
            return Self::Mmap { map, len };
        }
        Self::Vec(vec![T::default(); len])
    }

    pub fn new_zeroed_4k(len: usize) -> Self {
        let byte_len = len.saturating_mul(std::mem::size_of::<T>());
        if byte_len >= 65_536
            && std::mem::align_of::<T>() <= 4096
            && let Some(map) = AlignedMmap::new_zeroed_4k(byte_len)
        {
            debug_assert_eq!((map.as_mut_ptr() as usize) % std::mem::align_of::<T>(), 0);
            return Self::Mmap { map, len };
        }
        Self::Vec(vec![T::default(); len])
    }
}

impl<T> std::ops::Deref for AlignedBuf<T> {
    type Target = [T];
    #[inline(always)]
    fn deref(&self) -> &Self::Target {
        match self {
            Self::Mmap { map, len } => {
                // SAFETY: `map` holds `len * size_of::<T>()` initialized zeroed bytes aligned for `T`.
                unsafe { std::slice::from_raw_parts(map.as_mut_ptr().cast::<T>(), *len) }
            }
            Self::Vec(v) => v.as_slice(),
        }
    }
}

impl<T> std::ops::DerefMut for AlignedBuf<T> {
    #[inline(always)]
    fn deref_mut(&mut self) -> &mut Self::Target {
        match self {
            Self::Mmap { map, len } => {
                // SAFETY: `&mut self` guarantees exclusive access; `map` holds `len` aligned elements.
                unsafe { std::slice::from_raw_parts_mut(map.as_mut_ptr().cast::<T>(), *len) }
            }
            Self::Vec(v) => v.as_mut_slice(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_aligned_mmap_and_buf() {
        assert!(AlignedMmap::new_zeroed(0).is_none());

        let small = AlignedMmap::new_zeroed(4096).expect("small mmap");
        assert_eq!(small.len(), 4096);
        assert_eq!((small.as_mut_ptr() as usize) % 128, 0);

        let large = AlignedMmap::new_zeroed(HUGE_PAGE_SIZE + 4096).expect("large mmap");
        assert_eq!(large.len(), HUGE_PAGE_SIZE + 4096);
        #[cfg(target_os = "linux")]
        assert_eq!((large.as_mut_ptr() as usize) % HUGE_PAGE_SIZE, 0);

        let mut buf: AlignedBuf<u16> = AlignedBuf::new_zeroed((HUGE_PAGE_SIZE / 2) + 16);
        assert_eq!(buf.len(), (HUGE_PAGE_SIZE / 2) + 16);
        assert_eq!(buf[0], 0);
        let last = buf.len() - 1;
        buf[0] = 42;
        buf[last] = 99;
        assert_eq!(buf[0], 42);
        assert_eq!(buf[last], 99);
    }
}
