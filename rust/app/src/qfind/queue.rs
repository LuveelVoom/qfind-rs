use std::sync::Mutex;
use std::sync::atomic::{AtomicI32, AtomicU32, Ordering};

use super::params::{
    P_BASEBITS, P_DEPTHLIMIT, P_FULLPERIOD, P_HASHBITS, P_QBITS, P_SYMMETRY, SYM_ASYM,
};
use super::rule::{Phases, gcd, make_flip};
use super::sys::flush_stdout;

/// Lowest extension slot that may be free: `save_extension_atomic` starts its search here
/// instead of at 2 (from lqfind).  Every place that frees a slot lowers it.
static EXT_FREE_HINT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(2);

#[inline]
pub fn note_ext_free(i: usize) {
    EXT_FREE_HINT.fetch_min(i, Ordering::Relaxed);
}

pub type Node = u32;
pub type Row = u16;

/// Precomputed ancestor hash & zero-state flags for a popped BFS node (O16).
#[derive(Copy, Clone)]
pub struct VisitedPrefix {
    pub tail_hash: u64,
    pub all_zero_ancestors: bool,
}

pub struct Queue {
    pub width: usize,
    pub period: usize,
    pub offset: usize,
    pub n_rows_in_state: usize,
    pub q_size: usize,
    pub base_bits: usize,
    pub base_mask: usize,
    pub row_bits: u16,
    pub max_parent_offset: u32,
    pub hash_mask: usize,
    pub hash_r_mult: u64,
    pub symmetry: i32,
    pub full_period: bool,
    pub flat_parents: bool,

    pub rows: Vec<Row>,
    pub base: Vec<Node>,
    pub parents: Vec<Node>,
    pub seen_hash: Option<Vec<Node>>,

    pub q_head: Node,
    pub q_tail: Node,
    pub q_start: Node,
    pub q_end: Node,

    pub queue_phase: usize,
    pub next_rephase: Node,
    pub head_depth: i64,
    pub tail_depth: i64,

    pub ext_rows: Mutex<Vec<Option<Vec<Row>>>>,
    pub ext_rows_cap: usize,
    pub ext_index: Vec<u32>,
    pub ext_q_head: u32,
    pub ext_q_tail: u32,
    pub prev_ext_q_head: u32,

    pub flip_row: Vec<Row>,
}

/// Allocates a zero-initialized `Vec<T>` via `alloc_zeroed` (`calloc`) so the OS provides
/// demand-zeroed anonymous pages without eagerly faulting untouched memory at startup.
fn try_alloc_zeroed_vec<T: Copy>(len: usize) -> Option<Vec<T>> {
    if len == 0 {
        return Some(Vec::new());
    }
    let layout = std::alloc::Layout::array::<T>(len).ok()?;
    // SAFETY: `len > 0` and `T` is `u16`/`u32` (non-ZST, valid when zero-initialized).
    let ptr = unsafe { std::alloc::alloc_zeroed(layout) }.cast::<T>();
    if ptr.is_null() {
        return None;
    }
    // SAFETY: `ptr` was allocated with `layout` for `len` elements of `T` via the global
    // allocator and zero-initialized, which is a valid bit pattern for `T`.
    Some(unsafe { Vec::from_raw_parts(ptr, len, len) })
}

impl Queue {
    pub fn allocate(
        params: &[i32],
        width: usize,
        period: usize,
        offset: usize,
        flat_parents: bool,
    ) -> Result<Self, u8> {
        let q_bits = params[P_QBITS] as usize;
        let base_bits = params[P_BASEBITS] as usize;
        let hash_bits = params[P_HASHBITS] as usize;
        let depth_limit = params[P_DEPTHLIMIT] as usize;
        let q_size = 1usize << q_bits;
        let base_len = if flat_parents { 0 } else { q_size >> base_bits };
        let parents_len = if flat_parents { q_size } else { 0 };

        let (Some(rows), Some(base), Some(parents)) = (
            try_alloc_zeroed_vec::<u16>(q_size),
            try_alloc_zeroed_vec::<Node>(base_len),
            try_alloc_zeroed_vec::<Node>(parents_len),
        ) else {
            println!("Unable to allocate BFS queue!");
            return Err(1);
        };

        let (seen_hash, hash_mask) = if hash_bits == 0 {
            (None, 0)
        } else {
            let hash_size = 1usize << hash_bits;
            if let Some(v) = try_alloc_zeroed_vec::<Node>(hash_size) {
                (Some(v), hash_size - 1)
            } else {
                println!("Unable to allocate hash table, duplicate elimination disabled");
                (None, 0)
            }
        };

        let ext_rows_cap = 1usize << (depth_limit + 1);
        let ext_index_len = q_size + 1;
        let row_bits = ((1u32 << width) - 1) as u16;
        let max_parent_offset = u32::from(u16::MAX >> width) - 1;
        let n_rows_in_state = period + period;
        let hash_r_mult = 269u64.wrapping_pow(n_rows_in_state as u32);

        Ok(Self {
            width,
            period,
            offset,
            n_rows_in_state,
            q_size,
            base_bits,
            base_mask: (1usize << base_bits) - 1,
            row_bits,
            max_parent_offset,
            hash_mask,
            hash_r_mult,
            symmetry: params[P_SYMMETRY],
            full_period: params[P_FULLPERIOD] != 0,
            flat_parents,
            rows,
            base,
            parents,
            seen_hash,
            q_head: 0,
            q_tail: 0,
            q_start: 0,
            q_end: 0,
            queue_phase: 0,
            next_rephase: 0,
            head_depth: 0,
            tail_depth: 0,
            ext_rows: Mutex::new(Vec::new()),
            ext_rows_cap,
            ext_index: try_alloc_zeroed_vec::<u32>(ext_index_len)
                .unwrap_or_else(|| vec![0; ext_index_len]),
            ext_q_head: 0,
            ext_q_tail: 0,
            prev_ext_q_head: 0,
            flip_row: make_flip(width),
        })
    }

    pub fn clone_for_split(&self) -> Self {
        let ext_rows_cloned = self.ext_rows.lock().expect("ext_rows mutex").clone();
        Self {
            width: self.width,
            period: self.period,
            offset: self.offset,
            n_rows_in_state: self.n_rows_in_state,
            q_size: self.q_size,
            base_bits: self.base_bits,
            base_mask: self.base_mask,
            row_bits: self.row_bits,
            max_parent_offset: self.max_parent_offset,
            hash_mask: self.hash_mask,
            hash_r_mult: self.hash_r_mult,
            symmetry: self.symmetry,
            full_period: self.full_period,
            flat_parents: self.flat_parents,
            rows: self.rows.clone(),
            base: self.base.clone(),
            parents: self.parents.clone(),
            seen_hash: self.seen_hash.clone(),
            q_head: self.q_head,
            q_tail: self.q_tail,
            q_start: self.q_start,
            q_end: self.q_end,
            queue_phase: self.queue_phase,
            next_rephase: self.next_rephase,
            head_depth: self.head_depth,
            tail_depth: self.tail_depth,
            ext_rows: Mutex::new(ext_rows_cloned),
            ext_rows_cap: self.ext_rows_cap,
            ext_index: self.ext_index.clone(),
            ext_q_head: self.ext_q_head,
            ext_q_tail: self.ext_q_tail,
            prev_ext_q_head: self.prev_ext_q_head,
            flip_row: self.flip_row.clone(),
        }
    }

    #[inline(always)]
    pub fn row(&self, i: Node) -> Row {
        self.rows[i as usize] & self.row_bits
    }

    #[inline(always)]
    pub fn parent_offset(&self, i: Node) -> u32 {
        u32::from(self.rows[i as usize] >> self.width)
    }

    #[inline(always)]
    pub fn is_empty_cell(&self, i: Node) -> bool {
        self.rows[i as usize] == u16::MAX
    }

    #[inline(always)]
    pub fn make_empty(&mut self, i: Node) {
        self.rows[i as usize] = u16::MAX;
    }

    #[inline(always)]
    pub fn parent(&self, i: Node) -> Node {
        if self.flat_parents {
            self.parents[i as usize]
        } else {
            self.base[(i as usize) >> self.base_bits] + self.parent_offset(i)
        }
    }

    #[inline(always)]
    fn first_base(&self, i: Node) -> bool {
        ((i as usize) & self.base_mask) == 0
    }

    pub fn reset_q(&mut self) {
        self.q_head = 0;
        self.q_tail = 0;
        self.ext_q_head = 0;
        self.ext_q_tail = 0;
        self.head_depth = 0;
        self.tail_depth = 0;
    }

    pub fn reset_hash(&mut self) {
        if let Some(ref mut h) = self.seen_hash {
            h.fill(0);
        }
    }

    pub fn rephase(&mut self) {
        while self.q_head < self.q_tail && self.is_empty_cell(self.q_head) {
            self.q_head += 1;
        }
        let mut x = self.q_head;
        let mut ph = self.period - 1;
        let mut hd = 1i64;
        while x != 0 {
            x = self.parent(x);
            ph += 1;
            hd += 1;
        }
        self.queue_phase = ph % self.period;
        self.head_depth = if self.q_head < self.q_tail { hd } else { 0 };
        self.tail_depth = if self.q_tail > 0 {
            self.node_depth(self.q_tail - 1)
        } else {
            0
        };

        let mut x = 0u32;
        let mut y = 0u32;
        while y <= self.q_head {
            x += 1;
            if x >= self.q_tail || (!self.is_empty_cell(x) && self.parent(x) >= y) {
                y = x;
            }
        }
        self.next_rephase = y;
    }

    #[inline(always)]
    pub fn peek_phase(&self, i: Node) -> usize {
        if i < self.next_rephase {
            self.queue_phase
        } else {
            (self.queue_phase + 1) % self.period
        }
    }

    #[inline(always)]
    pub fn q_is_empty(&mut self) -> bool {
        while self.q_head < self.q_tail && self.is_empty_cell(self.q_head) {
            self.q_head += 1;
            self.ext_q_head += 1;
        }
        self.q_tail == self.q_head
    }

    fn q_full(&self, aborting: &AtomicI32) {
        if aborting.load(Ordering::Relaxed) != 2 {
            println!("Exceeded {} node limit, search aborted", self.q_size);
            flush_stdout();
            aborting.store(2, Ordering::Relaxed);
        }
    }

    #[inline(always)]
    fn enqueue_raw(&mut self, b: Node, r: Row, aborting: &AtomicI32) -> u32 {
        if (self.q_tail as usize) >= self.q_size {
            self.q_full(aborting);
            return 0;
        }
        let temp_q_tail = self.q_tail;
        let mut i = self.q_tail;
        self.q_tail += 1;
        if self.flat_parents {
            self.parents[i as usize] = b;
            self.rows[i as usize] = r;
        } else if self.first_base(i) {
            self.base[(i as usize) >> self.base_bits] = b;
            self.rows[i as usize] = r;
        } else {
            let base_val = self.base[(i as usize) >> self.base_bits];
            let valid_offset = b
                .checked_sub(base_val)
                .filter(|&o| o <= self.max_parent_offset);
            if let Some(o) = valid_offset {
                self.rows[i as usize] = ((o as u16) << self.width) + r;
            } else {
                while !self.first_base(i) {
                    self.rows[i as usize] = u16::MAX;
                    if (self.q_tail as usize) >= self.q_size {
                        break;
                    }
                    i = self.q_tail;
                    self.q_tail += 1;
                }
                if self.first_base(i) && (i as usize) < self.q_size {
                    self.base[(i as usize) >> self.base_bits] = b;
                    self.rows[i as usize] = r;
                } else {
                    self.q_full(aborting);
                }
            }
        }
        if temp_q_tail == 0 {
            self.tail_depth = 1;
            self.head_depth = 1;
        } else if self.head_depth > 0 {
            self.tail_depth = self.head_depth + 1;
        }
        self.q_tail - temp_q_tail
    }

    #[inline(always)]
    pub fn enqueue(&mut self, b: Node, r: Row, aborting: &AtomicI32) {
        let delta = self.enqueue_raw(b, r, aborting);
        if delta > 0 {
            self.ext_q_tail += delta;
            self.ext_index[self.ext_q_tail as usize] = 0;
        }
    }

    #[inline(always)]
    pub fn dequeue(&mut self) -> Node {
        self.prev_ext_q_head = self.ext_q_head;
        while self.q_head < self.q_tail && self.is_empty_cell(self.q_head) {
            self.q_head += 1;
            self.ext_q_head += 1;
        }
        if self.q_head >= self.next_rephase {
            self.queue_phase = (self.queue_phase + 1) % self.period;
            self.next_rephase = self.q_tail;
            if self.q_head > 0 {
                self.head_depth += 1;
            }
        }
        self.ext_q_head += 1;
        let res = self.q_head;
        self.q_head += 1;
        res
    }

    #[inline(always)]
    pub fn current_depth(&self) -> i64 {
        debug_assert_eq!(self.tail_depth, self.node_depth(self.q_tail - 1));
        self.tail_depth
    }

    #[inline]
    pub fn node_depth(&self, mut x: Node) -> i64 {
        let mut i = 1i64;
        while x != 0 {
            x = self.parent(x);
            i += 1;
        }
        i
    }

    #[cfg(test)]
    #[inline]
    pub fn seen_hash_index(&self, mut b: Node, r: Row) -> usize {
        let mut h = u64::from(r);
        if self.symmetry == SYM_ASYM {
            h = h.wrapping_add(u64::from(self.flip_row[r as usize]));
        }
        for _ in 0..self.n_rows_in_state {
            let rb = self.row(b);
            h = h.wrapping_mul(269).wrapping_add(u64::from(rb));
            if self.symmetry == SYM_ASYM {
                h = h.wrapping_add(u64::from(self.flip_row[rb as usize]));
            }
            b = self.parent(b);
        }
        h = h.wrapping_add((((h as i64) >> 16) as u64).wrapping_mul(269));
        h = h.wrapping_add((((h as i64) >> 8) as u64).wrapping_mul(269));
        (h as usize) & self.hash_mask
    }

    #[inline]
    pub fn tail_hash_from_node(&self, mut b: Node) -> u64 {
        let mut h = 0u64;
        for _ in 0..self.n_rows_in_state {
            let rb = self.row(b);
            h = h.wrapping_mul(269).wrapping_add(u64::from(rb));
            if self.symmetry == SYM_ASYM {
                h = h.wrapping_add(u64::from(self.flip_row[rb as usize]));
            }
            b = self.parent(b);
        }
        h
    }

    #[inline(always)]
    pub fn seen_hash_from_tail(&self, tail_hash: u64, r: Row) -> usize {
        let mut r_eff = u64::from(r);
        if self.symmetry == SYM_ASYM {
            r_eff = r_eff.wrapping_add(u64::from(self.flip_row[r as usize]));
        }
        let mut h = r_eff.wrapping_mul(self.hash_r_mult).wrapping_add(tail_hash);
        h = h.wrapping_add((((h as i64) >> 16) as u64).wrapping_mul(269));
        h = h.wrapping_add((((h as i64) >> 8) as u64).wrapping_mul(269));
        (h as usize) & self.hash_mask
    }

    #[inline]
    pub fn visited_prefix_from_path(&self, path_rows: &[Row], curr_row: usize) -> VisitedPrefix {
        let k = self.n_rows_in_state;
        let mut tail_hash = 0u64;
        let mut all_zero = true;
        for step in 0..k {
            let rb = path_rows[curr_row - 1 - step];
            if step + 1 < k && rb != 0 {
                all_zero = false;
            }
            tail_hash = tail_hash.wrapping_mul(269).wrapping_add(u64::from(rb));
            if self.symmetry == SYM_ASYM {
                tail_hash = tail_hash.wrapping_add(u64::from(self.flip_row[rb as usize]));
            }
        }
        VisitedPrefix {
            tail_hash,
            all_zero_ancestors: all_zero,
        }
    }

    #[inline]
    fn same_state_with_path(
        &self,
        mut p: Node,
        path_rows: &[Row],
        curr_row: usize,
        r: Row,
    ) -> bool {
        let k = self.n_rows_in_state;
        let mut expected = r;
        for step in 0..k {
            if (p as usize) >= self.q_size || self.is_empty_cell(p) {
                return false;
            }
            if self.row(p) != expected {
                return false;
            }
            p = self.parent(p);
            if step + 1 < k {
                expected = path_rows[curr_row - 1 - step];
            }
        }
        true
    }

    #[inline]
    fn same_state_flipped_with_path(
        &self,
        mut p: Node,
        path_rows: &[Row],
        curr_row: usize,
        r: Row,
    ) -> bool {
        let k = self.n_rows_in_state;
        let mut expected = r;
        for step in 0..k {
            if (p as usize) >= self.q_size || self.is_empty_cell(p) {
                return false;
            }
            if self.flip_row[self.row(p) as usize] != expected {
                return false;
            }
            p = self.parent(p);
            if step + 1 < k {
                expected = path_rows[curr_row - 1 - step];
            }
        }
        true
    }

    #[inline]
    pub fn is_visited_with_prefix(
        &self,
        prefix: VisitedPrefix,
        path_rows: &[Row],
        curr_row: usize,
        r: Row,
    ) -> (bool, usize) {
        if r == 0 && prefix.all_zero_ancestors {
            return (true, 0);
        }
        if let Some(ref seen) = self.seen_hash {
            let hash_val = self.seen_hash_from_tail(prefix.tail_hash, r);
            let hash_node = seen[hash_val];
            if hash_node == 0 {
                return (false, hash_val);
            }
            if self.same_state_with_path(hash_node, path_rows, curr_row, r)
                || (self.symmetry == SYM_ASYM
                    && self.same_state_flipped_with_path(hash_node, path_rows, curr_row, r))
            {
                return (true, hash_val);
            }
            return (false, hash_val);
        }
        (false, 0)
    }

    #[cfg(test)]
    #[inline]
    fn same_state(&self, mut p: Node, mut q: Node, mut r: Row) -> bool {
        for _ in 0..self.n_rows_in_state {
            if (p as usize) >= self.q_size
                || (q as usize) >= self.q_size
                || self.is_empty_cell(p)
                || self.is_empty_cell(q)
            {
                return false;
            }
            if self.row(p) != r {
                return false;
            }
            p = self.parent(p);
            r = self.row(q);
            q = self.parent(q);
        }
        true
    }

    #[cfg(test)]
    #[inline]
    fn same_state_flipped(&self, mut p: Node, mut q: Node, mut r: Row) -> bool {
        for _ in 0..self.n_rows_in_state {
            if (p as usize) >= self.q_size
                || (q as usize) >= self.q_size
                || self.is_empty_cell(p)
                || self.is_empty_cell(q)
            {
                return false;
            }
            if self.flip_row[self.row(p) as usize] != r {
                return false;
            }
            p = self.parent(p);
            r = self.row(q);
            q = self.parent(q);
        }
        true
    }

    #[cfg(test)]
    #[inline]
    pub fn is_visited(&self, b: Node, r: Row) -> (bool, usize) {
        if self.same_state(0, b, r) {
            return (true, 0);
        }
        if let Some(ref seen) = self.seen_hash {
            let hash_val = self.seen_hash_index(b, r);
            let hash_node = seen[hash_val];
            if hash_node == 0 {
                return (false, hash_val);
            }
            if self.same_state(hash_node, b, r)
                || (self.symmetry == SYM_ASYM && self.same_state_flipped(hash_node, b, r))
            {
                return (true, hash_val);
            }
            return (false, hash_val);
        }
        (false, 0)
    }

    #[inline]
    pub fn set_visited_at(&mut self, b: Node, idx: usize) {
        if let Some(ref mut seen) = self.seen_hash {
            seen[idx] = b;
        }
    }

    #[inline]
    pub fn terminal_with_path(
        &self,
        path_rows: &[Row],
        curr_row: usize,
        causes_birth: &[u8],
    ) -> bool {
        let p = self.period;
        for i in 0..p {
            if path_rows[curr_row - i] != 0 {
                return false;
            }
        }
        for i in 0..p {
            if causes_birth[usize::from(path_rows[curr_row - p - i])] != 0 {
                return false;
            }
        }
        true
    }

    pub fn terminal(&self, mut n: Node, causes_birth: &[u8]) -> bool {
        for _ in 0..self.period {
            if self.row(n) != 0 {
                return false;
            }
            n = self.parent(n);
        }
        for _ in 0..self.period {
            if causes_birth[self.row(n) as usize] != 0 {
                return false;
            }
            n = self.parent(n);
        }
        true
    }

    pub fn subperiod_test(
        &self,
        phases: &Phases,
        x: Node,
        div_num: usize,
        path_rows: Option<&[Row]>,
        node_row: i32,
        last_row: u32,
    ) -> bool {
        let p = self.period as i64;
        let mut row_phase = (self.peek_phase(x) as i64 + i64::from(last_row) - i64::from(node_row))
            .rem_euclid(p)
            + p;
        let mut a = i64::from(last_row);
        while phases.equiv_row[div_num][(row_phase.rem_euclid(p)) as usize] >= 0 {
            row_phase -= 1;
            a -= 1;
        }

        let (mut y, mut z) = if let Some(pr) = path_rows {
            let eq = i64::from(phases.equiv_row[div_num][(row_phase.rem_euclid(p)) as usize]);
            let mut b = a + eq;
            let nr = i64::from(node_row);
            while b > nr {
                if pr[a as usize] != pr[b as usize] {
                    return false;
                }
                a -= p;
                b -= p;
            }
            let mut z = x;
            for _ in 0..(nr - b) {
                z = self.parent(z);
            }
            if a > nr {
                if pr[a as usize] != self.row(z) {
                    return false;
                }
                a -= p;
                for _ in 0..self.period {
                    z = self.parent(z);
                }
            }
            let mut y = x;
            for _ in 0..(nr - a) {
                y = self.parent(y);
            }
            (y, z)
        } else {
            let mut y = x;
            for _ in 0..(-a) {
                y = self.parent(y);
            }
            let mut z = y;
            let eq = i64::from(phases.equiv_row[div_num][(row_phase.rem_euclid(p)) as usize]);
            for _ in 0..(-eq) {
                z = self.parent(z);
            }
            (y, z)
        };

        while z != 0 {
            if self.row(y) != self.row(z) {
                return false;
            }
            for _ in 0..self.period {
                y = self.parent(y);
                z = self.parent(z);
            }
        }
        true
    }

    pub fn subperiodic(
        &self,
        phases: &Phases,
        x: Node,
        path_rows: Option<&[Row]>,
        node_row: i32,
        last_row: u32,
    ) -> bool {
        if !self.full_period || gcd(self.period as i32, self.offset as i32) == 1 {
            return false;
        }
        self.subperiod_test(phases, x, 0, path_rows, node_row, last_row)
            || self.subperiod_test(phases, x, 1, path_rows, node_row, last_row)
    }

    pub fn do_compact_part1(&mut self) {
        self.q_end = self.q_tail;

        let mut x = self.q_tail - 1;
        let mut y = self.q_head - 1;
        while y > 0 {
            if !self.is_empty_cell(y) {
                if y > self.parent(x) {
                    self.rows[y as usize] = u16::MAX;
                } else {
                    while self.is_empty_cell(x) || self.parent(x) == y {
                        x -= 1;
                    }
                }
            }
            y -= 1;
        }

        let mut y = 0u32;
        for x in 0..self.q_tail {
            if !self.is_empty_cell(x) {
                let r = self.row(x);
                if self.parent(x) == y {
                    self.rows[x as usize] = r;
                } else {
                    y = self.parent(x);
                    self.rows[x as usize] = (1u16 << self.width) + r;
                }
            }
        }

        let mut x = self.q_tail - 1;
        let mut y = self.q_tail - 1;
        loop {
            if self.q_head == y {
                self.q_head = x;
            }
            if !self.is_empty_cell(y) {
                self.rows[x as usize] = self.rows[y as usize];
                x = x.wrapping_sub(1);
            }
            if y == 0 {
                break;
            }
            y -= 1;
        }
        self.q_start = x.wrapping_add(1);
    }

    pub fn do_compact_part2(&mut self, aborting: &AtomicI32) {
        let old_ext_q_tail = self.ext_q_tail;
        self.q_tail = 0;
        let mut y = 0u32;
        self.reset_hash();
        let has_hash = self.seen_hash.is_some();
        let mut cached_y = u32::MAX;
        let mut cached_tail = 0u64;
        for x in self.q_start..self.q_end {
            if self.parent_offset(x) != 0 {
                y += 1;
                while self.is_empty_cell(y) {
                    y += 1;
                }
            }
            let rx = self.row(x);
            self.enqueue_raw(y, rx, aborting);
            if self.q_head == x {
                self.q_head = self.q_tail - 1;
            }
            if has_hash {
                if y != cached_y {
                    cached_y = y;
                    cached_tail = self.tail_hash_from_node(y);
                }
                let idx = self.seen_hash_from_tail(cached_tail, rx);
                let node = self.q_tail - 1;
                if let Some(ref mut seen) = self.seen_hash {
                    seen[idx] = node;
                }
            }
        }
        self.rephase();

        let q_size = self.q_size;
        let limit = (old_ext_q_tail as usize).min(q_size);
        let mut j = q_size - 1;
        for i in (1..=limit).rev() {
            let val = self.ext_index[i - 1];
            if val != 0 {
                self.ext_index[i - 1] = 0;
                self.ext_index[j] = val;
                j = j.wrapping_sub(1);
            }
        }
        if self.ext_index[0] != 0 {
            eprintln!("Error: extension queue has too many elements.");
            std::process::exit(1);
        }

        let mut i = 0usize;
        let mut j = 0usize;
        while j < q_size && self.ext_index[j] == 0 {
            j += 1;
        }
        let mut ext_rows = self.ext_rows.lock().expect("ext_rows mutex");
        let mut x = self.q_head;
        while x < self.q_tail && j < q_size {
            if self.is_empty_cell(x) {
                i += 1;
                x += 1;
                continue;
            }
            self.ext_index[i] = self.ext_index[j];
            let ej = self.ext_index[j] as usize;
            if ej > 1 {
                let mut y = x;
                let mut mismatch = false;
                if let Some(Some(er)) = ext_rows.get(ej) {
                    let start_row = usize::from(er[1]) + 1;
                    for k in 0..(2 * self.period) {
                        if er[start_row - k] != self.row(y) {
                            mismatch = true;
                            break;
                        }
                        y = self.parent(y);
                    }
                }
                if mismatch {
                    eprintln!(
                        "Warning: non-matching rows detected at node {x} in doCompactPart2()"
                    );
                    if let Some(slot) = ext_rows.get_mut(ej) {
                        *slot = None;
                        note_ext_free(ej);
                    }
                    self.ext_index[i] = 0;
                }
            }
            if j > i {
                self.ext_index[j] = 0;
            }
            i += 1;
            j += 1;
            x += 1;
        }
        drop(ext_rows);
        for slot in &mut self.ext_index[(self.q_tail - self.q_head) as usize..q_size] {
            *slot = 0;
        }
        self.ext_q_head = 0;
        self.ext_q_tail = self.q_tail - self.q_head;
    }

    #[cold]
    #[inline(never)]
    pub fn save_extension_atomic(
        ext_rows_lock: &Mutex<Vec<Option<Vec<Row>>>>,
        ext_rows_cap: usize,
        ext_index_slot: &AtomicU32,
        start_row: usize,
        how_deep: usize,
        path_rows: &[Row],
        aborting: &AtomicI32,
    ) {
        let total_depth = ((start_row + how_deep) & 0xFFFF) as u16;
        let mut buf = vec![0u16; usize::from(total_depth) + 3];
        buf[0] = total_depth;
        buf[1] = start_row as u16;
        buf[2..usize::from(total_depth) + 3]
            .copy_from_slice(&path_rows[..usize::from(total_depth) + 1]);

        let ext_idx = {
            let mut rows = ext_rows_lock.lock().expect("ext_rows mutex");
            if aborting.load(Ordering::Relaxed) != 0 {
                return;
            }
            // Start at the lowest slot that may be free (EXT_FREE_HINT); if that finds
            // nothing below the cap, rescan from 2 so a missed hint can never lose a slot.
            let hint = EXT_FREE_HINT
                .load(Ordering::Relaxed)
                .clamp(2, rows.len().max(2));
            let mut idx = hint;
            while idx < rows.len() && rows[idx].is_some() {
                idx += 1;
            }
            if idx >= ext_rows_cap && hint > 2 {
                idx = 2;
                while idx < rows.len() && rows[idx].is_some() {
                    idx += 1;
                }
            }
            EXT_FREE_HINT.store(idx + 1, Ordering::Relaxed);
            if idx >= ext_rows_cap {
                eprintln!("Error: no available extension indices.");
                let _ = aborting.compare_exchange(0, 1, Ordering::Relaxed, Ordering::Relaxed);
                return;
            }
            if idx >= rows.len() {
                rows.resize_with(idx + 1, || None);
            }
            rows[idx] = Some(buf);
            idx as u32
        };
        ext_index_slot.store(ext_idx, Ordering::Relaxed);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::units::qfind_pure::qfind::dump::{DumpTracker, dump_state, load_state};
    use crate::units::qfind_pure::qfind::params::{
        Config, D_SEQUENTIAL, P_DEPTHLIMIT, P_DUMPMODE, P_QBITS, P_SYMMETRY, SYM_ASYM, SYM_EVEN,
    };

    fn make_test_queue(sym: i32, flat_parents: bool) -> Queue {
        let mut cfg = Config::new_defaults();
        cfg.params[P_QBITS] = 8;
        cfg.params[P_DEPTHLIMIT] = 5;
        cfg.params[P_SYMMETRY] = sym;
        let mut q = Queue::allocate(&cfg.params, 6, 4, 1, flat_parents).expect("alloc queue");
        q.reset_q();
        let aborting = AtomicI32::new(0);
        q.enqueue(0, 0, &aborting);
        q.rephase();
        q
    }

    #[test]
    fn test_visited_prefix_and_queue_depth_parity() {
        for sym in [SYM_EVEN, SYM_ASYM] {
            for flat in [false, true] {
                let mut q = make_test_queue(sym, flat);
                let aborting = AtomicI32::new(0);
                // Build a small multi-level BFS tree
                let mut nodes = vec![0u32];
                for step in 0..12u16 {
                    let parent = q.dequeue();
                    assert_eq!(q.current_depth(), q.node_depth(q.q_tail - 1));
                    let mut path = [0u16; 16];
                    let curr_row = 2 * q.period + 1;
                    let mut x = parent;
                    for i in (0..curr_row).rev() {
                        path[i] = q.row(x);
                        x = q.parent(x);
                    }
                    let prefix = q.visited_prefix_from_path(&path, curr_row);
                    for cand in [0u16, 1, 5, (step * 7 + 3) & q.row_bits] {
                        path[curr_row] = cand;
                        let (v1, h1) = q.is_visited(parent, cand);
                        let (v2, h2) = q.is_visited_with_prefix(prefix, &path, curr_row, cand);
                        assert_eq!(v1, v2, "sym={sym} flat={flat} step={step} cand={cand}");
                        if !v1 {
                            assert_eq!(h1, h2, "sym={sym} flat={flat} step={step} cand={cand}");
                            q.enqueue(parent, cand, &aborting);
                            let nn = q.q_tail - 1;
                            q.set_visited_at(nn, h2);
                            nodes.push(nn);
                            assert_eq!(q.current_depth(), q.node_depth(q.q_tail - 1));
                        }
                    }
                }
                assert!(nodes.len() > 10);
            }
        }
    }

    #[test]
    fn test_ext_index_last_slot_compaction_regression() {
        let mut q = make_test_queue(SYM_EVEN, false);
        let aborting = AtomicI32::new(0);
        let p0 = q.dequeue();
        q.enqueue(p0, 3, &aborting);
        q.enqueue(p0, 5, &aborting);
        // Simulate ext_index entry at q_size - 1 (last slot)
        let last = q.q_size - 1;
        q.ext_index[last] = 1;
        q.ext_q_tail = q.q_size as u32;
        q.do_compact_part1();
        q.do_compact_part2(&aborting);
        // Must survive compaction without overwriting ext_index[last] with 0
        assert_eq!(q.ext_index[0], 1);
    }

    #[test]
    fn test_flat_parents_paged_base_dmp_roundtrip() {
        let mut cfg = Config::new_defaults();
        cfg.params[P_QBITS] = 8;
        cfg.params[P_DEPTHLIMIT] = 5;
        cfg.params[P_DUMPMODE] = D_SEQUENTIAL;
        cfg.dump_mode = D_SEQUENTIAL;
        cfg.flat_parents = true;

        let tmp_dir = std::env::temp_dir();
        let unique = format!("qfind_test_flat_dmp_{}_", std::process::id());
        cfg.dump_root = tmp_dir.join(&unique).to_string_lossy().into_owned();

        let aborting = AtomicI32::new(0);
        let mut q_flat = Queue::allocate(&cfg.params, 6, 4, 1, true).expect("alloc flat");
        q_flat.reset_q();
        q_flat.enqueue(0, 0, &aborting);
        q_flat.rephase();
        for step in 0..8u16 {
            let p = q_flat.dequeue();
            q_flat.enqueue(p, (step * 5 + 1) & q_flat.row_bits, &aborting);
            q_flat.enqueue(p, (step * 5 + 2) & q_flat.row_bits, &aborting);
        }
        q_flat.ext_index[q_flat.ext_q_head as usize] = 1;

        let mut tracker = DumpTracker::new();
        q_flat.do_compact_part1();
        dump_state(&mut cfg, &q_flat, 5, &mut tracker);
        q_flat.do_compact_part2(&aborting);

        // Load into PagedBase
        let dump_path = tracker.dump_file.clone();
        cfg.load_file = dump_path.clone();
        cfg.flat_parents = false;
        let mut load_tracker = DumpTracker::new();
        let (q_paged, last_deep) =
            load_state(&mut cfg, &mut load_tracker, &aborting).expect("load paged");
        assert_eq!(last_deep, 5);
        assert_eq!(q_paged.current_depth(), q_flat.current_depth());
        assert_eq!(q_paged.q_head, q_flat.q_head);
        assert_eq!(q_paged.q_tail, q_flat.q_tail);
        for i in q_paged.q_head..q_paged.q_tail {
            assert_eq!(q_paged.row(i), q_flat.row(i));
            assert_eq!(q_paged.parent(i), q_flat.parent(i));
        }
        let _ = std::fs::remove_file(&dump_path);
    }
}
