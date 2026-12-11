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
