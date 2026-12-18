//! `--sat-prune`: lqfind's SAT pruning (by Rhombic), linked from `csrc/lqprune.c`.
//!
//! The C side keeps one persistent CDCL solver per (thread, phase) with the rows a horizon
//! ahead unrolled; before a node's depth-first search, unit propagation of its 2P boundary
//! rows (plus clauses learned from earlier nodes) may prove it dead.  Kills are exact: a real
//! ship continues for ever with empty rows, so it satisfies every horizon.
//!
//! Boundary conventions (same as the C qfind it came from):
//! - `table3x3[(r1 << 6) | (r2 << 3) | r3]`, r1 the row 2P back, r3 the newest; bit k of a
//!   3-bit group is column j - 1 + k.  `Rule::table3x3` uses this layout.
//! - rows: bit j = column j; the 2P+1 rows ending at the node, oldest first (`fill_path_rows`).
//! - `ph0 = (peek_phase(node) + 1) % period`.
//!
//! State is thread-local on the C side: a thread that calls `pre` must call `post` before its
//! next `pre`, and every thread that ran nodes calls `thread_flush` at the end of the step.

use std::ffi::{CStr, c_char, c_int, c_long, c_void};

use super::params::{Config, MAXPERIOD, SatPruneOpts};

#[repr(C)]
struct LqpConfig {
    width: c_int,
    period: c_int,
    sym: c_int,
    nthreads: c_int,
    table3x3: *const i8,
    backoff: *const c_int,
    horizon: c_int,
    factor: c_int,
    train_k: c_long,
    train_conf: c_long,
    solve_conf: c_long,
    gate: f64,
    verbose: c_int,
}

/// Per-node scratch passed from `pre` to `post`.
#[repr(C)]
pub struct Ctx {
    prs: *mut c_void,
    pna: c_int,
    prop_killed: c_int,
    sample: c_int,
    do_test: c_int,
    solve_tried: c_int,
    solve_killed: c_int,
    prop_time: f64,
    solve_time: f64,
    t_dfs0: f64,
}

impl Default for Ctx {
    fn default() -> Self {
        Self {
            prs: std::ptr::null_mut(),
            pna: 0,
            prop_killed: 0,
            sample: 0,
            do_test: 0,
            solve_tried: 0,
            solve_killed: 0,
            prop_time: 0.0,
            solve_time: 0.0,
            t_dfs0: 0.0,
        }
    }
}

unsafe extern "C" {
    fn lqp_init(c: *const LqpConfig);
    fn lqp_step(how_deep: c_int, need: *const u8);
    fn lqp_pre(x: *mut Ctx, tid: c_int, known: *const u16, ph0: c_int) -> c_int;
    fn lqp_post(x: *mut Ctx, alive: c_int) -> c_int;
    fn lqp_thread_flush();
    fn lqp_step_end(region_wall: f64) -> *const c_char;
    fn lqp_final_report();
}

/// Why `--sat-prune` cannot run on this search, if it cannot.
pub fn unsupported(cfg: &Config, boundary_sym_set: bool) -> Option<&'static str> {
    if boundary_sym_set {
        Some("wave searches (-o) are not supported by the SAT encoding")
    } else if cfg.gutter_skew != 0 {
        Some("this gutter configuration is not supported by the SAT encoding")
    } else {
        None
    }
}

#[allow(clippy::too_many_arguments)]
pub fn init(
    o: &SatPruneOpts,
    width: usize,
    period: usize,
    sym: i32,
    nthreads: usize,
    table3x3: &[i8; 512],
    back_off: &[usize; MAXPERIOD],
) {
    let mut bo = [0 as c_int; MAXPERIOD];
    for (d, s) in bo.iter_mut().zip(back_off.iter()) {
        *d = *s as c_int;
    }
    let c = LqpConfig {
        width: width as c_int,
        period: period as c_int,
        sym,
        nthreads: nthreads as c_int,
        table3x3: table3x3.as_ptr(),
        backoff: bo.as_ptr(),
        horizon: o.horizon,
        factor: o.factor,
        train_k: o.train_k as c_long,
        train_conf: o.train_conf as c_long,
        solve_conf: o.solve_conf as c_long,
        gate: o.gate,
        verbose: c_int::from(o.verbose),
    };
    // SAFETY: `c` and the arrays it points to outlive the call; the C side copies them.
    unsafe { lqp_init(&c) };
}

/// Once per deepening step, before the per-node loop. `need[ph0]` marks the phases present.
pub fn step(how_deep: usize, need: &[u8; MAXPERIOD]) {
    // SAFETY: `need` has MAXPERIOD entries, the C side reads at most `period`.
    unsafe { lqp_step(how_deep as c_int, need.as_ptr()) };
}

/// Returns true if the node is refuted: skip its depth-first search and kill it.
pub fn pre(x: &mut Ctx, tid: usize, known: &[u16], ph0: usize) -> bool {
    // SAFETY: `known` holds the 2P+1 boundary rows; `x` is exclusively ours.
    unsafe { lqp_pre(x, tid as c_int, known.as_ptr(), ph0 as c_int) != 0 }
}

/// After the depth-first search; returns true if the node must be killed anyway
/// (a calibration sample that SAT refuted).
pub fn post(x: &mut Ctx, alive: bool) -> bool {
    // SAFETY: `x` came from `pre` on this thread.
    unsafe { lqp_post(x, c_int::from(alive)) != 0 }
}

pub fn thread_flush() {
    // SAFETY: merges this thread's counters under a C mutex.
    unsafe { lqp_thread_flush() };
}

/// After the per-node loop; returns the step report (empty when there is nothing to say).
pub fn step_end(region_wall: f64) -> String {
    // SAFETY: returns a pointer to a static NUL-terminated buffer, copied before the next call.
    unsafe { CStr::from_ptr(lqp_step_end(region_wall)) }
        .to_string_lossy()
        .into_owned()
}

pub fn final_report() {
    use std::io::Write;
    let _ = std::io::stdout().flush();
    // SAFETY: prints with C stdio; Rust's stdout was flushed first.
    unsafe { lqp_final_report() };
}
