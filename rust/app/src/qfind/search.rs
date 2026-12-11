use std::cell::UnsafeCell;
use std::sync::atomic::{
    AtomicBool, AtomicI32, AtomicI64, AtomicU8, AtomicU16, AtomicU32, AtomicUsize, Ordering,
};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::JoinHandle;
use std::time::Instant;

use super::dump::{DumpTracker, do_compact_with_dump};
use super::lookahead::{
    LookaheadConfig, SplitCache, WorkerScratch, look_ahead, look_ahead_factored_w,
    look_ahead_pair_w, look_ahead_split_w,
};
use super::params::{
    Config, D_DISABLED, D_OVERWRITE, DUMPFAILURE, DUMPLIMIT, DUMPPENDING, DUMPRESET, DUMPSUCCESS,
    MAXPERIOD, P_DEPTHLIMIT, P_DUMPINTERVAL, P_DUMPMODE, P_EARLYEXIT, P_EVERYDEPTH, P_FIRSTDEEP,
    P_LONGEST, P_MINEXTENSION, P_NUMTHREADS, P_PERIOD, P_PRINTDEEP,
};
use super::queue::{Node, Queue, Row};
use super::rle::OutputState;
use super::rule::Phases;
use super::sys::{
    flush_stdout, print_compact_number, print_progress, print_timestamp, unix_time_secs,
};
use super::tables::Tables;

const BFS_BATCH: usize = 256;
const MODE_DYNAMIC: u8 = 0;
const MODE_PAIR: u8 = 1;
const MODE_FACTORED: u8 = 2;
const MODE_SPLIT: u8 = 3;

/// Persistent thread pool matching OpenMP's warm worker-pool reuse (main thread runs `tid = 0`,
/// helper threads run `tid = 1..num_threads`).
struct PoolJob {
    func: fn(*const (), usize),
    data: *const (),
}

struct PoolShared {
    generation: AtomicUsize,
    done: AtomicUsize,
    parked: AtomicUsize,
    shutdown: AtomicBool,
    job: UnsafeCell<Option<PoolJob>>,
    lock: Mutex<()>,
    cvar: Condvar,
}

// SAFETY: `PoolShared` is shared via `Arc` across pool threads; `job` is synchronized by
// `generation` and `done`.
unsafe impl Send for PoolShared {}
// SAFETY: `job` is only written by the main thread while all helper threads are idle (`done ==
// num_helpers`), published via `generation` Release/SeqCst store, and read by helper threads only
// after observing the new `generation` with Acquire/SeqCst load.
unsafe impl Sync for PoolShared {}

struct PersistentPool {
    num_threads: usize,
    shared: Arc<PoolShared>,
    handles: Vec<JoinHandle<()>>,
}

impl PersistentPool {
    fn new(num_threads: usize) -> Self {
        let shared = Arc::new(PoolShared {
            generation: AtomicUsize::new(0),
            done: AtomicUsize::new(0),
            parked: AtomicUsize::new(0),
            shutdown: AtomicBool::new(false),
            job: UnsafeCell::new(None),
            lock: Mutex::new(()),
            cvar: Condvar::new(),
        });
        let mut handles = Vec::with_capacity(num_threads.saturating_sub(1));
        for tid in 1..num_threads {
            let s = Arc::clone(&shared);
            handles.push(std::thread::spawn(move || {
                let mut local_gen = 0usize;
                loop {
                    let mut spins = 0u32;
                    let next_gen = loop {
                        let g = s.generation.load(Ordering::Acquire);
                        if g != local_gen {
                            break g;
                        }
                        if spins < 2048 {
                            std::hint::spin_loop();
                            spins += 1;
                        } else {
                            let mut guard = s.lock.lock().expect("pool lock");
                            s.parked.fetch_add(1, Ordering::SeqCst);
                            let g = loop {
                                let cur = s.generation.load(Ordering::SeqCst);
                                if cur != local_gen {
                                    break cur;
                                }
                                guard = s.cvar.wait(guard).expect("pool condvar");
                            };
                            s.parked.fetch_sub(1, Ordering::Relaxed);
                            drop(guard);
                            break g;
                        }
                    };
                    local_gen = next_gen;
                    if s.shutdown.load(Ordering::Relaxed) {
                        break;
                    }
                    // SAFETY: Main thread wrote `job` before incrementing `generation` with SeqCst
                    // and will not overwrite it until all helpers increment `done`.
                    let job = unsafe { (*s.job.get()).as_ref().expect("pool job") };
                    let func = job.func;
                    let data = job.data;
                    func(data, tid);
                    s.done.fetch_add(1, Ordering::Release);
                }
            }));
        }
        Self {
            num_threads,
            shared,
            handles,
        }
    }

    fn run<F: Fn(usize) + Sync>(&self, f: F) {
        if self.num_threads <= 1 {
            f(0);
            return;
        }
        fn trampoline<F: Fn(usize) + Sync>(data: *const (), tid: usize) {
            // SAFETY: `data` points to `f: F` on the caller's stack, which remains live until all
            // helpers finish and increment `done`.
            let f = unsafe { &*data.cast::<F>() };
            f(tid);
        }
        let num_helpers = self.num_threads - 1;
        self.shared.done.store(0, Ordering::Relaxed);
        // SAFETY: All helpers are idle between generations, so main thread has exclusive access.
        unsafe {
            *self.shared.job.get() = Some(PoolJob {
                func: trampoline::<F>,
                data: (&f as *const F).cast::<()>(),
            });
        }
        self.shared.generation.fetch_add(1, Ordering::SeqCst);
        if self.shared.parked.load(Ordering::SeqCst) != 0 {
            let _guard = self.shared.lock.lock().expect("pool lock");
            self.shared.cvar.notify_all();
        }
        f(0);
        let mut spins = 0u32;
        while self.shared.done.load(Ordering::Acquire) < num_helpers {
            if spins < 4096 {
                std::hint::spin_loop();
                spins += 1;
            } else {
                std::thread::yield_now();
            }
        }
    }
}

impl Drop for PersistentPool {
    fn drop(&mut self) {
        if self.handles.is_empty() {
            return;
        }
        self.shared.shutdown.store(true, Ordering::Relaxed);
        self.shared.generation.fetch_add(1, Ordering::SeqCst);
        {
            let _guard = self.shared.lock.lock().expect("pool lock");
            self.shared.cvar.notify_all();
        }
        for handle in self.handles.drain(..) {
            let _ = handle.join();
        }
    }
}

struct WorkerPtr(*mut WorkerScratch);

// SAFETY: Each thread `tid` in `PersistentPool::run` exclusively accesses `self.0.add(tid)` for
// its unique `tid < num_threads`.
unsafe impl Sync for WorkerPtr {}

impl WorkerPtr {
    #[inline(always)]
    unsafe fn ptr_at(&self, tid: usize) -> *mut WorkerScratch {
        // SAFETY: Caller guarantees `tid < workers.len()`.
        unsafe { self.0.add(tid) }
    }
}

/// Per-worker reusable DFS stack buffers (O8), kept separate from `WorkerScratch` to avoid
/// overlapping mutable borrows with `look_ahead(&mut WorkerScratch, &path_rows)`.
struct DfsScratch {
    cand_src: Vec<CandSrc>,
    cand_pos: Vec<usize>,
    cand_len: Vec<usize>,
    path_rows: Vec<Row>,
}

impl DfsScratch {
    fn new() -> Self {
        Self {
            cand_src: Vec::new(),
            cand_pos: Vec::new(),
            cand_len: Vec::new(),
            path_rows: Vec::new(),
        }
    }

    #[inline]
    fn ensure_len(&mut self, stack_len: usize) {
        if self.cand_src.len() < stack_len {
            self.cand_src.resize(stack_len, CandSrc::Empty);
            self.cand_pos.resize(stack_len, 0);
            self.cand_len.resize(stack_len, 0);
            self.path_rows.resize(stack_len, 0);
        }
    }
}

struct DfsScratchPtr(*mut DfsScratch);

// SAFETY: Each thread `tid` in `PersistentPool::run` exclusively accesses `self.0.add(tid)` for
// its unique `tid < num_threads`.
unsafe impl Sync for DfsScratchPtr {}

impl DfsScratchPtr {
    #[inline(always)]
    unsafe fn ptr_at(&self, tid: usize) -> *mut DfsScratch {
        // SAFETY: Caller guarantees `tid < dfs_scratches.len()`.
        unsafe { self.0.add(tid) }
    }
}

#[inline]
fn as_atomic_u8_slice(slice: &mut [u8]) -> &[AtomicU8] {
    // SAFETY: `AtomicU8` has identical size and alignment to `u8`, and `&mut [u8]` guarantees
    // exclusive access for the returned shared borrow's lifetime.
    unsafe { std::slice::from_raw_parts(slice.as_ptr().cast::<AtomicU8>(), slice.len()) }
}

#[inline]
fn as_atomic_u16_slice(slice: &mut [u16]) -> &[AtomicU16] {
    // SAFETY: `AtomicU16` has identical size and alignment to `u16`, and `&mut [u16]` guarantees
    // exclusive access for the returned shared borrow's lifetime.
    unsafe { std::slice::from_raw_parts(slice.as_ptr().cast::<AtomicU16>(), slice.len()) }
}

#[inline]
fn as_atomic_u32_slice(slice: &mut [u32]) -> &[AtomicU32] {
    // SAFETY: `AtomicU32` has identical size and alignment to `u32`, and `&mut [u32]` guarantees
    // exclusive access for the returned shared borrow's lifetime.
    unsafe { std::slice::from_raw_parts(slice.as_ptr().cast::<AtomicU32>(), slice.len()) }
}

#[derive(Copy, Clone)]
enum CandSrc {
    Empty,
    Arena(*const u16, usize),
    LevelBuf(usize),
}

// SAFETY: `CandSrc` is thread-local inside `depth_first`; `Arena` pointers refer only to the
// immutable `PairTables` arena.
unsafe impl Send for CandSrc {}

impl CandSrc {
    #[inline(always)]
    fn get_at<'a>(&self, level_bufs: &'a [Box<[u16]>], level: usize) -> &'a [u16] {
        match *self {
            CandSrc::Empty => &[],
            CandSrc::Arena(ptr, len) => {
                // SAFETY: `ptr..ptr + len` points into the immutable `PairTables` arena.
                unsafe { std::slice::from_raw_parts(ptr, len) }
            }
            CandSrc::LevelBuf(len) => &level_bufs[level][..len],
        }
    }
}

pub struct SearchContext {
    pub start: Instant,
    pub cfg: Config,
    pub phases: Phases,
    pub tables: Tables,
    pub la_cfg: LookaheadConfig,
    pub split_cache: SplitCache,
    pub queue: Queue,
    pub output: Mutex<OutputState>,
    pub longest: AtomicI64,
    pub aborting: AtomicI32,
    pub memusage: AtomicI64,
    pub last_deep: i32,
    pub dump_tracker: DumpTracker,
    pub workers: Vec<WorkerScratch>,
    dfs_scratches: Vec<DfsScratch>,
    pool: PersistentPool,
    pre_nodes: Vec<Node>,
    pre_res: Vec<u8>,
    pre_n: usize,
    pre_cursor: usize,
}

impl SearchContext {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        start: Instant,
        cfg: Config,
        phases: Phases,
        tables: Tables,
        la_cfg: LookaheadConfig,
        split_cache: SplitCache,
        queue: Queue,
        output: OutputState,
        memusage: AtomicI64,
        last_deep: i32,
        dump_tracker: DumpTracker,
        workers: Vec<WorkerScratch>,
    ) -> Self {
        let num_threads = (cfg.params[P_NUMTHREADS].max(1) as usize).min(workers.len().max(1));
        let dfs_scratches = (0..workers.len().max(1))
            .map(|_| DfsScratch::new())
            .collect();
        let pool = PersistentPool::new(num_threads);
        Self {
            start,
            cfg,
            phases,
            tables,
            la_cfg,
            split_cache,
            queue,
            output: Mutex::new(output),
            longest: AtomicI64::new(0),
            aborting: AtomicI32::new(0),
            memusage,
            last_deep,
            dump_tracker,
            workers,
            dfs_scratches,
            pool,
            pre_nodes: vec![0; BFS_BATCH],
            pre_res: Vec::new(),
            pre_n: 0,
            pre_cursor: 0,
        }
    }

    pub fn breadth_first(&mut self) {
        let depth_limit = 1u32 << (self.cfg.params[P_DEPTHLIMIT] as u32);
        let q_full_thresh = (self.queue.q_size - self.queue.q_size / 16) as u32;
        while self.aborting.load(Ordering::Relaxed) == 0 && !self.queue.q_is_empty() {
            if self.queue.q_tail - self.queue.q_head >= depth_limit
                || self.queue.q_tail >= q_full_thresh
            {
                print_timestamp();
                print!("Queue full, depth ");
                self.deepen();
            } else if self.cfg.params[P_EVERYDEPTH] != 0
                && self.queue.q_head == self.queue.next_rephase
            {
                print_timestamp();
                print!("Depth ");
                self.deepen();
            } else {
                if self.pre_cursor >= self.pre_n {
                    self.bfs_precompute();
                }
                let node = self.queue.dequeue();
                self.process(node);
            }
        }
    }

    fn bfs_precompute(&mut self) {
        let num_threads = self.cfg.params[P_NUMTHREADS] as usize;
        if num_threads < 4 {
            return;
        }
        let decode_cap = self.tables.decode_cap;
        if self.pre_res.is_empty() {
            self.pre_res = vec![0u8; BFS_BATCH * decode_cap];
        }
        let mut n = 0usize;
        let mut x = self.queue.q_head;
        while x < self.queue.q_tail && n < BFS_BATCH {
            if !self.queue.is_empty_cell(x) && x != 0 {
                self.pre_nodes[n] = x;
                n += 1;
            }
            x += 1;
        }
        if n == 0 {
            self.pre_n = 0;
            self.pre_cursor = 0;
            return;
        }

        let period = self.phases.period;
        let queue = &self.queue;
        let tables = &self.tables;
        let phases = &self.phases;
        let la_cfg = &self.la_cfg;
        let split_cache = &self.split_cache;
        let memusage = &self.memusage;
        let pre_nodes = &self.pre_nodes[..n];
        let pre_res_atomic = as_atomic_u8_slice(&mut self.pre_res);
        let cursor = AtomicUsize::new(0);
        let workers_ptr = WorkerPtr(self.workers.as_mut_ptr());

        macro_rules! run_precompute {
            ($w:literal, $mode:expr) => {
                self.pool.run(|tid| {
                    // SAFETY: `tid < num_threads <= self.workers.len()` and each thread has a unique `tid`.
                    let worker = unsafe { &mut *workers_ptr.ptr_at(tid) };
                    bfs_precompute_worker::<$w, $mode>(
                        queue,
                        tables,
                        phases,
                        la_cfg,
                        split_cache,
                        memusage,
                        pre_nodes,
                        pre_res_atomic,
                        decode_cap,
                        period,
                        &cursor,
                        worker,
                    );
                })
            };
        }

        if la_cfg.lookahead_depth == 3 && !la_cfg.use_cache {
            match (
                tables.width,
                la_cfg.use_split_lookahead,
                tables.use_factored,
            ) {
                (4, 0, false) => run_precompute!(4, MODE_PAIR),
                (5, 0, false) => run_precompute!(5, MODE_PAIR),
                (6, 0, false) => run_precompute!(6, MODE_PAIR),
                (7, 0, false) => run_precompute!(7, MODE_PAIR),
                (8, 0, false) => run_precompute!(8, MODE_PAIR),
                (9, 0, false) => run_precompute!(9, MODE_PAIR),
                (10, 0, false) => run_precompute!(10, MODE_PAIR),
                (10, 0, true) => run_precompute!(10, MODE_FACTORED),
                (11, 0, true) => run_precompute!(11, MODE_FACTORED),
                (12, 0, true) => run_precompute!(12, MODE_FACTORED),
                (10, 1, _) => run_precompute!(10, MODE_SPLIT),
                (11, 1, _) => run_precompute!(11, MODE_SPLIT),
                (12, 1, _) => run_precompute!(12, MODE_SPLIT),
                (13, 1, _) => run_precompute!(13, MODE_SPLIT),
                (14, 1, _) => run_precompute!(14, MODE_SPLIT),
                _ => run_precompute!(0, MODE_DYNAMIC),
            }
        } else {
            run_precompute!(0, MODE_DYNAMIC);
        }

        self.pre_n = n;
        self.pre_cursor = 0;
    }

    fn process(&mut self, the_node: Node) {
        let period = self.phases.period;
        let curr_row = 2 * period + 1;
        let mut path_rows = [0u16; 2 * MAXPERIOD + 2];
        let mut row_phase = self.queue.peek_phase(the_node);
        let mut x = the_node;
        for i in (0..curr_row).rev() {
            path_rows[i] = self.queue.row(x);
            x = self.queue.parent(x);
        }
        self.workers[0].forget_level(curr_row);

        let pre_offset =
            if self.pre_cursor < self.pre_n && self.pre_nodes[self.pre_cursor] == the_node {
                let off = self.pre_cursor * self.tables.decode_cap;
                self.pre_cursor += 1;
                Some(off)
            } else {
                None
            };

        row_phase += 1;
        if row_phase == period {
            row_phase = 0;
        }

        let (cand_src, num_candidates) = fetch_successors(
            &self.tables,
            &mut self.workers[0],
            &self.memusage,
            usize::from(path_rows[curr_row - 2 * period]),
            usize::from(path_rows[curr_row - period]),
            usize::from(path_rows[curr_row - period + self.phases.back_off[row_phase]]),
            curr_row,
        );

        let deep_index = self.queue.ext_index[self.queue.prev_ext_q_head as usize];
        let mut first_row = 0usize;

        if the_node == 0 {
            first_row = 1;
        } else if deep_index > 1 {
            let di = deep_index as usize;
            let mut match_flag = true;
            {
                let mut ext_rows = self.queue.ext_rows.lock().expect("ext_rows mutex");
                let mut y = the_node;
                if let Some(ref er) = ext_rows[di] {
                    let start_row = usize::from(er[1]) + 1;
                    for i in 0..(2 * period) {
                        if er[start_row - i] != self.queue.row(y) {
                            eprintln!(
                                "Warning: non-matching rows detected at node {the_node} in process()"
                            );
                            match_flag = false;
                            break;
                        }
                        y = self.queue.parent(y);
                    }
                } else {
                    match_flag = false;
                }
                if !match_flag {
                    ext_rows[di] = None;
                }
            }

            if match_flag {
                let (saved_row, ext_done_after) = {
                    let mut ext_rows = self.queue.ext_rows.lock().expect("ext_rows mutex");
                    let er = ext_rows[di].as_mut().expect("extension row present");
                    let deep_start = usize::from(er[1]) + 2;
                    er[1] += 1;
                    (er[deep_start], er[1] > er[0])
                };
                let mut dropped = false;
                {
                    let cands = cand_src.get_at(&self.workers[0].level_decode_bufs, curr_row);
                    while first_row < num_candidates && cands[first_row] != saved_row {
                        first_row += 1;
                    }
                }
                if first_row == num_candidates {
                    eprintln!("Warning: invalid extension row at node {the_node} in process()");
                    self.queue.ext_rows.lock().expect("ext_rows mutex")[di] = None;
                    first_row = 0;
                    dropped = true;
                } else {
                    let cand_val =
                        cand_src.get_at(&self.workers[0].level_decode_bufs, curr_row)[first_row];
                    let (visited, hash_idx) = self.queue.is_visited(the_node, cand_val);
                    if !visited {
                        self.queue.enqueue(the_node, cand_val, &self.aborting);
                        let tail_ext_idx = (self.queue.ext_q_tail - 1) as usize;
                        self.queue.ext_index[tail_ext_idx] = deep_index;
                        let cur_d = self.queue.current_depth();
                        if cur_d > self.longest.load(Ordering::Relaxed) {
                            if self.cfg.params[P_LONGEST] != 0 {
                                self.output.lock().expect("output mutex").buffer_pattern(
                                    &self.queue,
                                    self.queue.q_tail - 1,
                                    None,
                                    0,
                                    0,
                                    false,
                                    &self.aborting,
                                );
                            }
                            self.longest.store(cur_d, Ordering::Relaxed);
                        }
                        let new_node = self.queue.q_tail - 1;
                        if self.queue.terminal(new_node, &self.tables.causes_birth)
                            && !self
                                .queue
                                .terminal(self.queue.parent(new_node), &self.tables.causes_birth)
                        {
                            self.output.lock().expect("output mutex").success(
                                &self.queue,
                                &self.phases,
                                new_node,
                                None,
                                0,
                                0,
                                &self.aborting,
                            );
                        }
                        self.queue.set_visited_at(new_node, hash_idx);
                        if ext_done_after {
                            self.queue.ext_index[tail_ext_idx] = 0;
                        }
                    } else {
                        let mut ext_rows = self.queue.ext_rows.lock().expect("ext_rows mutex");
                        if let Some(ref mut er) = ext_rows[di] {
                            er[1] = er[0] + 1;
                        }
                    }
                }
                if !dropped {
                    let mut ext_rows = self.queue.ext_rows.lock().expect("ext_rows mutex");
                    if let Some(ref er) = ext_rows[di]
                        && er[1] > er[0]
                    {
                        ext_rows[di] = None;
                    }
                    first_row += 1;
                }
            }
        }

        self.queue.ext_index[self.queue.prev_ext_q_head as usize] = 0;

        for i in first_row..num_candidates {
            let cand_val = cand_src.get_at(&self.workers[0].level_decode_bufs, curr_row)[i];
            path_rows[curr_row] = cand_val;
            let (visited, hash_idx) = self.queue.is_visited(the_node, cand_val);
            if visited {
                continue;
            }
            let ok = if let Some(off) = pre_offset {
                self.pre_res[off + i] != 0
            } else {
                look_ahead(
                    &self.tables,
                    &self.phases,
                    &self.la_cfg,
                    &self.split_cache,
                    &mut self.workers[0],
                    &self.memusage,
                    &path_rows,
                    curr_row,
                    row_phase,
                )
            };
            if ok {
                self.queue.enqueue(the_node, cand_val, &self.aborting);
                let cur_d = self.queue.current_depth();
                if cur_d > self.longest.load(Ordering::Relaxed) {
                    if self.cfg.params[P_LONGEST] != 0 {
                        self.output.lock().expect("output mutex").buffer_pattern(
                            &self.queue,
                            self.queue.q_tail - 1,
                            None,
                            0,
                            0,
                            false,
                            &self.aborting,
                        );
                    }
                    self.longest.store(cur_d, Ordering::Relaxed);
                }
                let new_node = self.queue.q_tail - 1;
                if self.queue.terminal(new_node, &self.tables.causes_birth)
                    && !self
                        .queue
                        .terminal(self.queue.parent(new_node), &self.tables.causes_birth)
                {
                    self.output.lock().expect("output mutex").success(
                        &self.queue,
                        &self.phases,
                        new_node,
                        None,
                        0,
                        0,
                        &self.aborting,
                    );
                }
                self.queue.set_visited_at(new_node, hash_idx);
            }
        }
    }

    fn deepen(&mut self) {
        self.pre_n = 0;
        self.pre_cursor = 0;

        let cur_depth = self.queue.current_depth() as i32;
        let min_deep = self.cfg.min_deep();
        let mut deepening_amount = if cur_depth >= self.last_deep {
            min_deep
        } else {
            self.last_deep + min_deep - cur_depth
        };
        if self.cfg.params[P_FIRSTDEEP] != 0 {
            deepening_amount = self.cfg.params[P_FIRSTDEEP];
            self.cfg.params[P_FIRSTDEEP] = 0;
        }
        self.last_deep = cur_depth + deepening_amount;

        print!("{cur_depth}, deepening {deepening_amount}, ");
        print_compact_number(u64::from(self.queue.q_tail - self.queue.q_head));
        print!("/");
        print_compact_number(u64::from(self.queue.q_tail));
        flush_stdout();

        let q_head = self.queue.q_head;
        let q_tail = self.queue.q_tail;
        let active_len = (q_tail - q_head) as usize;
        let num_threads = self.cfg.params[P_NUMTHREADS] as usize;
        let stack_len = deepening_amount as usize + 4 * (self.cfg.params[P_PERIOD] as usize);
        let early_exit_thresh = num_threads.min(active_len / 4) as i64;

        let remaining_items = AtomicI64::new(active_len as i64);
        let force_exit = AtomicBool::new(false);
        let passed = AtomicI64::new(0);

        let params = &self.cfg.params;
        let phases = &self.phases;
        let tables = &self.tables;
        let la_cfg = &self.la_cfg;
        let split_cache = &self.split_cache;
        let output = &self.output;
        let longest = &self.longest;
        let aborting = &self.aborting;
        let memusage = &self.memusage;
        let ext_q_head = self.queue.ext_q_head as usize;
        let next_rephase = self.queue.next_rephase;
        let mut base_depth = 1i64;
        for idx in 0..active_len {
            let j = q_head + idx as u32;
            if !self.queue.is_empty_cell(j) {
                base_depth = self.queue.node_depth(j) - i64::from(j >= next_rephase);
                break;
            }
        }

        if num_threads <= 1 {
            let worker = &mut self.workers[0];
            let dfs_scratch = &mut self.dfs_scratches[0];
            dfs_scratch.ensure_len(stack_len);

            macro_rules! run_single {
                ($w:literal, $mode:expr) => {
                    deepen_single_mode::<$w, $mode>(
                        &mut self.queue,
                        params,
                        phases,
                        tables,
                        la_cfg,
                        split_cache,
                        output,
                        longest,
                        aborting,
                        memusage,
                        worker,
                        dfs_scratch,
                        q_head,
                        active_len,
                        next_rephase,
                        base_depth,
                        deepening_amount as usize,
                        early_exit_thresh,
                        &remaining_items,
                        &force_exit,
                        &passed,
                    )
                };
            }

            if la_cfg.lookahead_depth == 3 && !la_cfg.use_cache {
                match (
                    tables.width,
                    la_cfg.use_split_lookahead,
                    tables.use_factored,
                ) {
                    (4, 0, false) => run_single!(4, MODE_PAIR),
                    (5, 0, false) => run_single!(5, MODE_PAIR),
                    (6, 0, false) => run_single!(6, MODE_PAIR),
                    (7, 0, false) => run_single!(7, MODE_PAIR),
                    (8, 0, false) => run_single!(8, MODE_PAIR),
                    (9, 0, false) => run_single!(9, MODE_PAIR),
                    (10, 0, false) => run_single!(10, MODE_PAIR),
                    (10, 0, true) => run_single!(10, MODE_FACTORED),
                    (11, 0, true) => run_single!(11, MODE_FACTORED),
                    (12, 0, true) => run_single!(12, MODE_FACTORED),
                    (10, 1, _) => run_single!(10, MODE_SPLIT),
                    (11, 1, _) => run_single!(11, MODE_SPLIT),
                    (12, 1, _) => run_single!(12, MODE_SPLIT),
                    (13, 1, _) => run_single!(13, MODE_SPLIT),
                    (14, 1, _) => run_single!(14, MODE_SPLIT),
                    _ => run_single!(0, MODE_DYNAMIC),
                }
            } else {
                run_single!(0, MODE_DYNAMIC);
            }
        } else {
            // Split `queue.rows` into immutable ancestors [0..q_head) and atomic active [q_head..q_tail)
            // and view `ext_index[ext_q_head..ext_q_head + active_len]` atomically.
            let (ancestors, active_tail) = self.queue.rows.split_at_mut(q_head as usize);
            let active_rows = as_atomic_u16_slice(&mut active_tail[..active_len]);
            let active_ext_idx =
                as_atomic_u32_slice(&mut self.queue.ext_index[ext_q_head..ext_q_head + active_len]);
            let queue_view = ParallelQueueView {
                ancestors,
                active_rows,
                q_head,
                base: &self.queue.base,
                base_bits: self.queue.base_bits,
                width: self.queue.width,
                row_bits: self.queue.row_bits,
                period: self.queue.period,
                offset: self.queue.offset,
                queue_phase: self.queue.queue_phase,
                next_rephase: self.queue.next_rephase,
                full_period: self.queue.full_period,
                ext_rows: &self.queue.ext_rows,
                active_ext_idx,
                symmetry: self.queue.symmetry,
                n_rows_in_state: self.queue.n_rows_in_state,
                q_size: self.queue.q_size,
                flip_row: &self.queue.flip_row,
            };
            let cursor = AtomicUsize::new(0);
            let qv_ref = &queue_view;
            let workers_ptr = WorkerPtr(self.workers.as_mut_ptr());
            let dfs_ptr = DfsScratchPtr(self.dfs_scratches.as_mut_ptr());

            macro_rules! run_parallel {
                ($w:literal, $mode:expr) => {
                    self.pool.run(|tid| {
                        // SAFETY: `tid < num_threads <= self.workers.len()` and each thread has a unique `tid`.
                        let worker = unsafe { &mut *workers_ptr.ptr_at(tid) };
                        // SAFETY: `tid < num_threads <= self.dfs_scratches.len()` and each thread has a unique `tid`.
                        let dfs_scratch = unsafe { &mut *dfs_ptr.ptr_at(tid) };
                        dfs_scratch.ensure_len(stack_len);
                        deepen_parallel_worker::<$w, $mode>(
                            qv_ref,
                            params,
                            phases,
                            tables,
                            la_cfg,
                            split_cache,
                            output,
                            longest,
                            aborting,
                            memusage,
                            worker,
                            dfs_scratch,
                            q_head,
                            active_len,
                            num_threads,
                            next_rephase,
                            base_depth,
                            deepening_amount as usize,
                            early_exit_thresh,
                            &cursor,
                            &remaining_items,
                            &force_exit,
                            &passed,
                        );
                    })
                };
            }

            if la_cfg.lookahead_depth == 3 && !la_cfg.use_cache {
                match (
                    tables.width,
                    la_cfg.use_split_lookahead,
                    tables.use_factored,
                ) {
                    (4, 0, false) => run_parallel!(4, MODE_PAIR),
                    (5, 0, false) => run_parallel!(5, MODE_PAIR),
                    (6, 0, false) => run_parallel!(6, MODE_PAIR),
                    (7, 0, false) => run_parallel!(7, MODE_PAIR),
                    (8, 0, false) => run_parallel!(8, MODE_PAIR),
                    (9, 0, false) => run_parallel!(9, MODE_PAIR),
                    (10, 0, false) => run_parallel!(10, MODE_PAIR),
                    (10, 0, true) => run_parallel!(10, MODE_FACTORED),
                    (11, 0, true) => run_parallel!(11, MODE_FACTORED),
                    (12, 0, true) => run_parallel!(12, MODE_FACTORED),
                    (10, 1, _) => run_parallel!(10, MODE_SPLIT),
                    (11, 1, _) => run_parallel!(11, MODE_SPLIT),
                    (12, 1, _) => run_parallel!(12, MODE_SPLIT),
                    (13, 1, _) => run_parallel!(13, MODE_SPLIT),
                    (14, 1, _) => run_parallel!(14, MODE_SPLIT),
                    _ => run_parallel!(0, MODE_DYNAMIC),
                }
            } else {
                run_parallel!(0, MODE_DYNAMIC);
            }
        }

        print!(" -> ");
        flush_stdout();

        let now = unix_time_secs();
        if self.cfg.params[P_DUMPMODE] != D_DISABLED
            && now.saturating_sub(self.dump_tracker.last_dump_time)
                >= self.cfg.params[P_DUMPINTERVAL] as u64
        {
            self.dump_tracker.dump_flag = DUMPPENDING;
            self.dump_tracker.last_dump_time = now;
        }

        do_compact_with_dump(
            &mut self.cfg,
            &mut self.queue,
            self.last_deep,
            &mut self.dump_tracker,
            &self.aborting,
        );

        print_compact_number(u64::from(self.queue.q_tail - self.queue.q_head));
        print!("/");
        print_compact_number(u64::from(self.queue.q_tail));
        print_progress(self.start, self.memusage.load(Ordering::Relaxed));
        println!();

        if self.dump_tracker.dump_flag == DUMPSUCCESS {
            print_timestamp();
            println!("State dumped to {}", self.dump_tracker.dump_file);
            if self.dump_tracker.dump_num == DUMPLIMIT {
                print_timestamp();
                println!("Sequential dump limit reached.  Changing to overwrite mode.");
            }
        } else if self.dump_tracker.dump_flag == DUMPFAILURE {
            print_timestamp();
            println!("State dump unsuccessful");
            if self.cfg.dump_mode == D_OVERWRITE {
                self.dump_tracker.dump_num -= 1;
            }
        }
        self.dump_tracker.dump_flag = DUMPRESET;
        flush_stdout();
    }
}

#[inline(always)]
fn fetch_successors(
    tables: &Tables,
    worker: &mut WorkerScratch,
    memusage: &AtomicI64,
    row1: usize,
    row2: usize,
    row3: usize,
    level: usize,
) -> (CandSrc, usize) {
    if tables.use_factored {
        let fac = tables.factored.as_ref().expect("factored tables");
        let t = fac.table_ref(row1, row2);
        let buf = worker.level_decode_buf(level);
        let len = fac.rows(t, row3, buf).len();
        (CandSrc::LevelBuf(len), len)
    } else {
        let pt = tables.pair.as_ref().expect("pair tables");
        let t = pt.table_for(
            row1,
            row2,
            &tables.rule_eval,
            &tables.row_order,
            &mut worker.build_scratch,
            memusage,
        );
        let slice = pt.bucket_entries(t, row3);
        (CandSrc::Arena(slice.as_ptr(), slice.len()), slice.len())
    }
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn fetch_successors_mode<const W: usize, const MODE: u8>(
    tables: &Tables,
    worker: &mut WorkerScratch,
    memusage: &AtomicI64,
    row1: usize,
    row2: usize,
    row3: usize,
    level: usize,
) -> (CandSrc, usize) {
    if MODE == MODE_PAIR {
        let pt = tables.pair.as_ref().expect("pair tables");
        let t = pt.table_for_w::<W>(
            row1,
            row2,
            &tables.rule_eval,
            &tables.row_order,
            &mut worker.build_scratch,
            memusage,
        );
        let slice = pt.bucket_entries_w::<W>(t, row3);
        (CandSrc::Arena(slice.as_ptr(), slice.len()), slice.len())
    } else if MODE == MODE_FACTORED || MODE == MODE_SPLIT {
        let fac = tables.factored.as_ref().expect("factored tables");
        let t = fac.table_ref_w::<W>(row1, row2);
        let buf = worker.level_decode_buf(level);
        let len = fac.rows_w::<W>(t, row3, buf).len();
        (CandSrc::LevelBuf(len), len)
    } else {
        fetch_successors(tables, worker, memusage, row1, row2, row3, level)
    }
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn look_ahead_mode<const W: usize, const MODE: u8>(
    tables: &Tables,
    phases: &Phases,
    la_cfg: &LookaheadConfig,
    split_cache: &SplitCache,
    worker: &mut WorkerScratch,
    memusage: &AtomicI64,
    path_rows: &[Row],
    cand_row: usize,
    row_phase: usize,
) -> bool {
    if MODE == MODE_PAIR {
        look_ahead_pair_w::<W>(
            tables, phases, worker, memusage, path_rows, cand_row, row_phase,
        )
    } else if MODE == MODE_FACTORED {
        look_ahead_factored_w::<W>(
            tables, phases, worker, memusage, path_rows, cand_row, row_phase,
        )
    } else if MODE == MODE_SPLIT {
        look_ahead_split_w::<W>(
            tables,
            phases,
            split_cache,
            worker,
            memusage,
            path_rows,
            cand_row,
            row_phase,
        )
    } else {
        look_ahead(
            tables,
            phases,
            la_cfg,
            split_cache,
            worker,
            memusage,
            path_rows,
            cand_row,
            row_phase,
        )
    }
}

#[allow(clippy::too_many_arguments)]
fn bfs_precompute_worker<const W: usize, const MODE: u8>(
    queue: &Queue,
    tables: &Tables,
    phases: &Phases,
    la_cfg: &LookaheadConfig,
    split_cache: &SplitCache,
    memusage: &AtomicI64,
    pre_nodes: &[Node],
    pre_res_atomic: &[AtomicU8],
    decode_cap: usize,
    period: usize,
    cursor: &AtomicUsize,
    worker: &mut WorkerScratch,
) {
    let n = pre_nodes.len();
    let mut path_rows = [0u16; 2 * MAXPERIOD + 2];
    let curr_row = 2 * period + 1;
    loop {
        let j = cursor.fetch_add(1, Ordering::Relaxed);
        if j >= n {
            break;
        }
        let mut node = pre_nodes[j];
        let mut row_phase = queue.peek_phase(node);
        for i in (0..curr_row).rev() {
            path_rows[i] = queue.row(node);
            node = queue.parent(node);
        }
        worker.forget_level(curr_row);
        row_phase += 1;
        if row_phase == period {
            row_phase = 0;
        }
        let (cand_src, nc) = fetch_successors_mode::<W, MODE>(
            tables,
            worker,
            memusage,
            usize::from(path_rows[curr_row - 2 * period]),
            usize::from(path_rows[curr_row - period]),
            usize::from(path_rows[curr_row - period + phases.back_off[row_phase]]),
            curr_row,
        );
        let base = j * decode_cap;
        for i in 0..nc {
            let c = cand_src.get_at(&worker.level_decode_bufs, curr_row)[i];
            path_rows[curr_row] = c;
            let ok = look_ahead_mode::<W, MODE>(
                tables,
                phases,
                la_cfg,
                split_cache,
                worker,
                memusage,
                &path_rows,
                curr_row,
                row_phase,
            );
            pre_res_atomic[base + i].store(u8::from(ok), Ordering::Relaxed);
        }
    }
}

#[cold]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn reload_extension(
    tables: &Tables,
    phases: &Phases,
    worker: &mut WorkerScratch,
    memusage: &AtomicI64,
    start_row: usize,
    mut row_phase: usize,
    how_deep: usize,
    ext: &[Row],
    cand_src: &mut [CandSrc],
    cand_pos: &mut [usize],
    cand_len: &mut [usize],
    path_rows: &mut [Row],
) -> i32 {
    let p = phases.period;
    if usize::from(ext[0]) >= how_deep + usize::from(ext[1]) {
        return 1;
    }
    let count = usize::from(ext[0]) - usize::from(ext[1]) + 1;
    let src_start = 2 + usize::from(ext[1]);
    path_rows[start_row..start_row + count].copy_from_slice(&ext[src_start..src_start + count]);

    for curr_row in start_row..start_row + count {
        let (src, len) = fetch_successors(
            tables,
            worker,
            memusage,
            usize::from(path_rows[curr_row - 2 * p]),
            usize::from(path_rows[curr_row - p]),
            usize::from(path_rows[curr_row - p + phases.back_off[row_phase]]),
            curr_row,
        );
        cand_src[curr_row] = src;
        cand_len[curr_row] = len;

        let target = path_rows[curr_row];
        let mut pos = 0usize;
        {
            let slice = src.get_at(&worker.level_decode_bufs, curr_row);
            while pos < len && slice[pos] != target {
                pos += 1;
            }
        }
        if pos == len {
            return -1;
        }
        cand_pos[curr_row] = pos + 1;

        row_phase += 1;
        if row_phase == p {
            row_phase = 0;
        }
    }
    0
}

trait DfsQueue {
    fn row(&self, i: Node) -> Row;
    fn parent(&self, i: Node) -> Node;
    fn peek_phase(&self, i: Node) -> usize;
    fn ext_index_load(&self, active_idx: usize) -> u32;
    fn ext_index_store(&mut self, active_idx: usize, val: u32);
    fn ext_rows_lock(&self) -> &Mutex<Vec<Option<Vec<Row>>>>;
    fn save_extension(
        &mut self,
        active_idx: usize,
        start_row: usize,
        how_deep: usize,
        path_rows: &[Row],
        aborting: &AtomicI32,
    );
    #[allow(clippy::too_many_arguments)]
    fn record_longest_partial(
        &self,
        output: &Mutex<OutputState>,
        longest: &AtomicI64,
        reached: i64,
        params_longest: i32,
        the_node: Node,
        path_rows: &[Row],
        start_row: usize,
        curr_row: usize,
        aborting: &AtomicI32,
    );
    #[allow(clippy::too_many_arguments)]
    fn report_success(
        &self,
        output: &Mutex<OutputState>,
        phases: &Phases,
        the_node: Node,
        path_rows: &[Row],
        start_row: usize,
        last_row: u32,
        aborting: &AtomicI32,
    );
}

struct SingleQueueView<'a> {
    queue: &'a mut Queue,
    ext_q_head: usize,
}

impl DfsQueue for SingleQueueView<'_> {
    #[inline(always)]
    fn row(&self, i: Node) -> Row {
        self.queue.row(i)
    }

    #[inline(always)]
    fn parent(&self, i: Node) -> Node {
        self.queue.parent(i)
    }

    #[inline(always)]
    fn peek_phase(&self, i: Node) -> usize {
        self.queue.peek_phase(i)
    }

    #[inline(always)]
    fn ext_index_load(&self, active_idx: usize) -> u32 {
        self.queue.ext_index[self.ext_q_head + active_idx]
    }

    #[inline(always)]
    fn ext_index_store(&mut self, active_idx: usize, val: u32) {
        self.queue.ext_index[self.ext_q_head + active_idx] = val;
    }

    #[inline(always)]
    fn ext_rows_lock(&self) -> &Mutex<Vec<Option<Vec<Row>>>> {
        &self.queue.ext_rows
    }

    #[cold]
    #[inline(never)]
    fn save_extension(
        &mut self,
        active_idx: usize,
        start_row: usize,
        how_deep: usize,
        path_rows: &[Row],
        aborting: &AtomicI32,
    ) {
        let slot_idx = self.ext_q_head + active_idx;
        let slot =
            &as_atomic_u32_slice(std::slice::from_mut(&mut self.queue.ext_index[slot_idx]))[0];
        Queue::save_extension_atomic(
            &self.queue.ext_rows,
            slot,
            start_row,
            how_deep,
            path_rows,
            aborting,
        );
    }

    #[cold]
    #[inline(never)]
    fn record_longest_partial(
        &self,
        output: &Mutex<OutputState>,
        longest: &AtomicI64,
        reached: i64,
        params_longest: i32,
        the_node: Node,
        path_rows: &[Row],
        start_row: usize,
        curr_row: usize,
        aborting: &AtomicI32,
    ) {
        let mut out = output.lock().expect("output mutex");
        if reached > longest.load(Ordering::Relaxed) {
            if params_longest != 0 {
                out.buffer_pattern(
                    self.queue,
                    the_node,
                    Some(path_rows),
                    (start_row - 1) as i32,
                    (curr_row - 1) as u32,
                    false,
                    aborting,
                );
            }
            longest.store(reached, Ordering::Relaxed);
        }
    }

    #[cold]
    #[inline(never)]
    fn report_success(
        &self,
        output: &Mutex<OutputState>,
        phases: &Phases,
        the_node: Node,
        path_rows: &[Row],
        start_row: usize,
        last_row: u32,
        aborting: &AtomicI32,
    ) {
        let mut out = output.lock().expect("output mutex");
        out.success(
            self.queue,
            phases,
            the_node,
            Some(path_rows),
            (start_row - 1) as i32,
            last_row,
            aborting,
        );
    }
}

#[allow(clippy::too_many_arguments)]
fn deepen_single_mode<const W: usize, const MODE: u8>(
    queue: &mut Queue,
    params: &[i32],
    phases: &Phases,
    tables: &Tables,
    la_cfg: &LookaheadConfig,
    split_cache: &SplitCache,
    output: &Mutex<OutputState>,
    longest: &AtomicI64,
    aborting: &AtomicI32,
    memusage: &AtomicI64,
    worker: &mut WorkerScratch,
    dfs_scratch: &mut DfsScratch,
    q_head: Node,
    active_len: usize,
    next_rephase: Node,
    base_depth: i64,
    how_deep: usize,
    early_exit: i64,
    remaining_items: &AtomicI64,
    force_exit: &AtomicBool,
    passed: &AtomicI64,
) {
    let ext_q_head = queue.ext_q_head as usize;
    for idx in 0..active_len {
        let j = q_head + idx as u32;
        if !queue.is_empty_cell(j) {
            let node_depth = base_depth + i64::from(j >= next_rephase);
            let mut view = SingleQueueView { queue, ext_q_head };
            let survived = depth_first_core::<_, W, MODE>(
                &mut view,
                params,
                phases,
                tables,
                la_cfg,
                split_cache,
                output,
                longest,
                aborting,
                memusage,
                worker,
                dfs_scratch,
                j,
                idx,
                node_depth,
                how_deep,
                early_exit,
                remaining_items,
                force_exit,
                passed,
            );
            if !survived {
                queue.make_empty(j);
            }
        }
        remaining_items.fetch_sub(1, Ordering::Relaxed);
    }
}

#[allow(clippy::too_many_arguments)]
fn deepen_parallel_worker<const W: usize, const MODE: u8>(
    qv_ref: &ParallelQueueView<'_>,
    params: &[i32],
    phases: &Phases,
    tables: &Tables,
    la_cfg: &LookaheadConfig,
    split_cache: &SplitCache,
    output: &Mutex<OutputState>,
    longest: &AtomicI64,
    aborting: &AtomicI32,
    memusage: &AtomicI64,
    worker: &mut WorkerScratch,
    dfs_scratch: &mut DfsScratch,
    q_head: Node,
    active_len: usize,
    num_threads: usize,
    next_rephase: Node,
    base_depth: i64,
    how_deep: usize,
    early_exit: i64,
    cursor: &AtomicUsize,
    remaining_items: &AtomicI64,
    force_exit: &AtomicBool,
    passed: &AtomicI64,
) {
    let mut qv = qv_ref;
    let _ = num_threads;
    loop {
        let idx = cursor.fetch_add(1, Ordering::Relaxed);
        if idx >= active_len {
            break;
        }
        let j = q_head + idx as u32;
        if qv_ref.active_rows[idx].load(Ordering::Relaxed) != u16::MAX {
            let node_depth = base_depth + i64::from(j >= next_rephase);
            let survived = depth_first_core::<_, W, MODE>(
                &mut qv,
                params,
                phases,
                tables,
                la_cfg,
                split_cache,
                output,
                longest,
                aborting,
                memusage,
                worker,
                dfs_scratch,
                j,
                idx,
                node_depth,
                how_deep,
                early_exit,
                remaining_items,
                force_exit,
                passed,
            );
            if !survived {
                qv_ref.active_rows[idx].store(u16::MAX, Ordering::Relaxed);
            }
        }
        remaining_items.fetch_sub(1, Ordering::Relaxed);
    }
}

#[allow(clippy::too_many_arguments)]
fn depth_first_core<Q: DfsQueue, const W: usize, const MODE: u8>(
    q: &mut Q,
    params: &[i32],
    phases: &Phases,
    tables: &Tables,
    la_cfg: &LookaheadConfig,
    split_cache: &SplitCache,
    output: &Mutex<OutputState>,
    longest: &AtomicI64,
    aborting: &AtomicI32,
    memusage: &AtomicI64,
    worker: &mut WorkerScratch,
    dfs: &mut DfsScratch,
    the_node: Node,
    active_idx: usize,
    node_depth: i64,
    how_deep: usize,
    early_exit: i64,
    remaining_items: &AtomicI64,
    force_exit: &AtomicBool,
    passed: &AtomicI64,
) -> bool {
    let p = phases.period;
    let mut row_phase = q.peek_phase(the_node);
    let start_row = 2 * p + 1;
    let mut curr_row = start_row;

    worker.forget_all();

    #[cfg(debug_assertions)]
    {
        let mut check_depth = 1i64;
        let mut y = the_node;
        while y != 0 {
            y = q.parent(y);
            check_depth += 1;
        }
        debug_assert_eq!(node_depth, check_depth);
    }

    let cand_src = dfs.cand_src.as_mut_slice();
    let cand_pos = dfs.cand_pos.as_mut_slice();
    let cand_len = dfs.cand_len.as_mut_slice();
    let path_rows = dfs.path_rows.as_mut_slice();

    let mut x = the_node;
    for i in (0..curr_row).rev() {
        path_rows[i] = q.row(x);
        x = q.parent(x);
    }
    row_phase += 1;
    if row_phase == p {
        row_phase = 0;
    }

    let ext_index = q.ext_index_load(active_idx) as usize;
    if ext_index > 1 {
        let ext_copy = {
            let guard = q.ext_rows_lock().lock().expect("ext_rows mutex");
            guard[ext_index].clone()
        };
        if let Some(ext_rows) = ext_copy {
            let mut match_flag = true;
            let mut y = the_node;
            let s_row = usize::from(ext_rows[1]) + 1;
            for i in 0..(2 * p) {
                if ext_rows[s_row - i] != q.row(y) {
                    eprintln!(
                        "Warning: non-matching rows detected at node {the_node} in depthFirst()"
                    );
                    match_flag = false;
                    break;
                }
                y = q.parent(y);
            }
            let reload = if match_flag {
                reload_extension(
                    tables, phases, worker, memusage, start_row, row_phase, how_deep, &ext_rows,
                    cand_src, cand_pos, cand_len, path_rows,
                )
            } else {
                -1
            };
            if reload == 1 {
                return true;
            }
            if reload == 0 {
                curr_row = start_row + usize::from(ext_rows[0]) - usize::from(ext_rows[1]) + 1;
                row_phase = (row_phase + curr_row - start_row) % p;
            } else if match_flag {
                eprintln!("Warning: invalid extension row at node {the_node} in depthFirst()");
            }
            q.ext_rows_lock().lock().expect("ext_rows mutex")[ext_index] = None;
        }
    }
    q.ext_index_store(active_idx, 0);

    let (src, len) = fetch_successors_mode::<W, MODE>(
        tables,
        worker,
        memusage,
        usize::from(path_rows[curr_row - 2 * p]),
        usize::from(path_rows[curr_row - p]),
        usize::from(path_rows[curr_row - p + phases.back_off[row_phase]]),
        curr_row,
    );
    cand_src[curr_row] = src;
    cand_pos[curr_row] = 0;
    cand_len[curr_row] = len;

    let max_row = start_row + how_deep;
    debug_assert!(max_row + 1 < path_rows.len());

    loop {
        debug_assert!(curr_row < cand_pos.len());
        // SAFETY: `curr_row` stays within `start_row..=max_row`, strictly `< stack_len`.
        let (pos, clen) = unsafe {
            (
                *cand_pos.get_unchecked(curr_row),
                *cand_len.get_unchecked(curr_row),
            )
        };
        if pos >= clen {
            curr_row -= 1;
            if row_phase == 0 {
                row_phase = p;
            }
            row_phase -= 1;
            if curr_row < start_row {
                return false;
            }
            continue;
        }

        // SAFETY: `curr_row < cand_pos.len()`, `pos < clen`.
        let cand_val = unsafe {
            *cand_pos.get_unchecked_mut(curr_row) = pos + 1;
            if MODE == MODE_PAIR {
                match *cand_src.get_unchecked(curr_row) {
                    CandSrc::Arena(ptr, _) => *ptr.add(pos),
                    _ => std::hint::unreachable_unchecked(),
                }
            } else if MODE == MODE_FACTORED || MODE == MODE_SPLIT {
                *worker
                    .level_decode_bufs
                    .get_unchecked(curr_row)
                    .get_unchecked(pos)
            } else {
                match *cand_src.get_unchecked(curr_row) {
                    CandSrc::Arena(ptr, _) => *ptr.add(pos),
                    CandSrc::LevelBuf(_) => *worker
                        .level_decode_bufs
                        .get_unchecked(curr_row)
                        .get_unchecked(pos),
                    CandSrc::Empty => unreachable!(),
                }
            }
        };
        // SAFETY: `curr_row <= max_row < path_rows.len()`.
        unsafe {
            *path_rows.get_unchecked_mut(curr_row) = cand_val;
        }
        if !look_ahead_mode::<W, MODE>(
            tables,
            phases,
            la_cfg,
            split_cache,
            worker,
            memusage,
            path_rows,
            curr_row,
            row_phase,
        ) {
            continue;
        }

        curr_row += 1;
        worker.forget_level(curr_row);
        let reached = node_depth + (curr_row - start_row) as i64;
        if reached > longest.load(Ordering::Relaxed) {
            q.record_longest_partial(
                output,
                longest,
                reached,
                params[P_LONGEST],
                the_node,
                path_rows,
                start_row,
                curr_row,
                aborting,
            );
        }

        row_phase += 1;
        if row_phase == p {
            row_phase = 0;
        }

        if force_exit.load(Ordering::Relaxed)
            || (params[P_EARLYEXIT] != 0
                && remaining_items.load(Ordering::Relaxed) < early_exit
                && passed.load(Ordering::Relaxed) != 0)
        {
            q.ext_index_store(active_idx, 1);
            let early_how_deep = (curr_row - start_row) as i32 - 1;
            if early_how_deep >= params[P_MINEXTENSION] {
                q.save_extension(
                    active_idx,
                    start_row,
                    early_how_deep as usize,
                    path_rows,
                    aborting,
                );
            }
            return true;
        }

        if curr_row > max_row {
            passed.fetch_add(1, Ordering::Relaxed);
            q.ext_index_store(active_idx, 1);
            if (how_deep as i32) >= params[P_MINEXTENSION] {
                q.save_extension(active_idx, start_row, how_deep, path_rows, aborting);
            }
            if params[P_PRINTDEEP] == 0 {
                return true;
            }
            for i in 1..=p {
                if path_rows[curr_row - i] != 0 {
                    return true;
                }
            }
            let base_row = curr_row - p;
            for i in 1..=p {
                if tables.causes_birth[usize::from(path_rows[base_row - i])] != 0 {
                    return true;
                }
            }
            q.report_success(
                output,
                phases,
                the_node,
                path_rows,
                start_row,
                (base_row + p - 1) as u32,
                aborting,
            );
            if aborting.load(Ordering::Relaxed) != 0 {
                force_exit.store(true, Ordering::SeqCst);
            }
            return true;
        }

        // SAFETY: `curr_row <= max_row < path_rows.len()`, and `curr_row >= start_row = 2 * p + 1`.
        let (r1, r2, r3) = unsafe {
            (
                usize::from(*path_rows.get_unchecked(curr_row - 2 * p)),
                usize::from(*path_rows.get_unchecked(curr_row - p)),
                usize::from(
                    *path_rows
                        .get_unchecked(curr_row - p + *phases.back_off.get_unchecked(row_phase)),
                ),
            )
        };
        let (src, len) =
            fetch_successors_mode::<W, MODE>(tables, worker, memusage, r1, r2, r3, curr_row);
        // SAFETY: `curr_row <= max_row < stack_len`.
        unsafe {
            *cand_src.get_unchecked_mut(curr_row) = src;
            *cand_pos.get_unchecked_mut(curr_row) = 0;
            *cand_len.get_unchecked_mut(curr_row) = len;
        }
    }
}

/// Read-only ancestor view + per-node atomic active view used during multi-threaded `deepen()`.
struct ParallelQueueView<'a> {
    ancestors: &'a [Row],
    active_rows: &'a [AtomicU16],
    q_head: Node,
    base: &'a [Node],
    base_bits: usize,
    width: usize,
    row_bits: Row,
    period: usize,
    offset: usize,
    queue_phase: usize,
    next_rephase: Node,
    full_period: bool,
    ext_rows: &'a Mutex<Vec<Option<Vec<Row>>>>,
    active_ext_idx: &'a [AtomicU32],
    symmetry: i32,
    n_rows_in_state: usize,
    q_size: usize,
    flip_row: &'a [Row],
}

impl ParallelQueueView<'_> {
    #[inline(always)]
    fn raw_cell(&self, i: Node) -> Row {
        if i < self.q_head {
            self.ancestors[i as usize]
        } else {
            self.active_rows[(i - self.q_head) as usize].load(Ordering::Relaxed)
        }
    }

    #[inline(always)]
    fn row(&self, i: Node) -> Row {
        self.raw_cell(i) & self.row_bits
    }

    #[inline(always)]
    fn parent(&self, i: Node) -> Node {
        let cell = self.raw_cell(i);
        self.base[(i as usize) >> self.base_bits] + u32::from(cell >> self.width)
    }

    #[inline(always)]
    fn peek_phase(&self, i: Node) -> usize {
        if i < self.next_rephase {
            self.queue_phase
        } else {
            (self.queue_phase + 1) % self.period
        }
    }

    /// Snapshot ancestor chain of `the_node` into a lightweight temporary `Queue` for `OutputState`
    /// (called only on rare new-longest or spaceship-found events under `output` mutex).
    fn snapshot_for_output(&self, the_node: Node) -> (Queue, Node) {
        let mut chain = Vec::new();
        let mut cur = the_node;
        loop {
            chain.push(self.row(cur));
            if cur == 0 {
                break;
            }
            cur = self.parent(cur);
        }
        chain.reverse();
        let len = chain.len();
        let mut rows = vec![0u16; len];
        let mut base = vec![0u32; len];
        for (idx, &r) in chain.iter().enumerate() {
            base[idx] = if idx == 0 { 0 } else { (idx - 1) as u32 };
            rows[idx] = r;
        }
        let q = Queue {
            width: self.width,
            period: self.period,
            offset: self.offset,
            n_rows_in_state: self.n_rows_in_state,
            q_size: self.q_size,
            base_bits: 0,
            row_bits: self.row_bits,
            max_parent_offset: 0,
            hash_mask: 0,
            symmetry: self.symmetry,
            full_period: self.full_period,
            rows,
            base,
            seen_hash: None,
            q_head: 0,
            q_tail: len as u32,
            q_start: 0,
            q_end: len as u32,
            queue_phase: self.peek_phase(the_node),
            next_rephase: len as u32,
            ext_rows: Mutex::new(Vec::new()),
            ext_index: Vec::new(),
            ext_q_head: 0,
            ext_q_tail: 0,
            prev_ext_q_head: 0,
            flip_row: self.flip_row.to_vec(),
        };
        (q, (len - 1) as u32)
    }
}

impl DfsQueue for &ParallelQueueView<'_> {
    #[inline(always)]
    fn row(&self, i: Node) -> Row {
        ParallelQueueView::row(self, i)
    }

    #[inline(always)]
    fn parent(&self, i: Node) -> Node {
        ParallelQueueView::parent(self, i)
    }

    #[inline(always)]
    fn peek_phase(&self, i: Node) -> usize {
        ParallelQueueView::peek_phase(self, i)
    }

    #[inline(always)]
    fn ext_index_load(&self, active_idx: usize) -> u32 {
        self.active_ext_idx[active_idx].load(Ordering::Relaxed)
    }

    #[inline(always)]
    fn ext_index_store(&mut self, active_idx: usize, val: u32) {
        self.active_ext_idx[active_idx].store(val, Ordering::Relaxed);
    }

    #[inline(always)]
    fn ext_rows_lock(&self) -> &Mutex<Vec<Option<Vec<Row>>>> {
        self.ext_rows
    }

    #[cold]
    #[inline(never)]
    fn save_extension(
        &mut self,
        active_idx: usize,
        start_row: usize,
        how_deep: usize,
        path_rows: &[Row],
        aborting: &AtomicI32,
    ) {
        Queue::save_extension_atomic(
            self.ext_rows,
            &self.active_ext_idx[active_idx],
            start_row,
            how_deep,
            path_rows,
            aborting,
        );
    }

    #[cold]
    #[inline(never)]
    fn record_longest_partial(
        &self,
        output: &Mutex<OutputState>,
        longest: &AtomicI64,
        reached: i64,
        params_longest: i32,
        the_node: Node,
        path_rows: &[Row],
        start_row: usize,
        curr_row: usize,
        aborting: &AtomicI32,
    ) {
        let mut out = output.lock().expect("output mutex");
        if reached > longest.load(Ordering::Relaxed) {
            if params_longest != 0 {
                let (snap_q, snap_node) = self.snapshot_for_output(the_node);
                out.buffer_pattern(
                    &snap_q,
                    snap_node,
                    Some(path_rows),
                    (start_row - 1) as i32,
                    (curr_row - 1) as u32,
                    false,
                    aborting,
                );
            }
            longest.store(reached, Ordering::Relaxed);
        }
    }

    #[cold]
    #[inline(never)]
    fn report_success(
        &self,
        output: &Mutex<OutputState>,
        phases: &Phases,
        the_node: Node,
        path_rows: &[Row],
        start_row: usize,
        last_row: u32,
        aborting: &AtomicI32,
    ) {
        let mut out = output.lock().expect("output mutex");
        let (snap_q, snap_node) = self.snapshot_for_output(the_node);
        out.success(
            &snap_q,
            phases,
            snap_node,
            Some(path_rows),
            (start_row - 1) as i32,
            last_row,
            aborting,
        );
    }
}
