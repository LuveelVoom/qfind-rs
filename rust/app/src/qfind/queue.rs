use std::sync::Mutex;
use std::sync::atomic::{AtomicI32, AtomicU32, Ordering};

use super::params::{
    P_BASEBITS, P_DEPTHLIMIT, P_FULLPERIOD, P_HASHBITS, P_QBITS, P_SYMMETRY, SYM_ASYM,
};
use super::rule::{Phases, gcd, make_flip};
use super::sys::flush_stdout;

pub type Node = u32;
pub type Row = u16;

pub struct Queue {
    pub width: usize,
    pub period: usize,
    pub offset: usize,
    pub n_rows_in_state: usize,
    pub q_size: usize,
    pub base_bits: usize,
    pub row_bits: u16,
    pub max_parent_offset: u32,
    pub hash_mask: usize,
    pub symmetry: i32,
    pub full_period: bool,

    pub rows: Vec<Row>,
    pub base: Vec<Node>,
    pub seen_hash: Option<Vec<Node>>,

    pub q_head: Node,
    pub q_tail: Node,
    pub q_start: Node,
    pub q_end: Node,

    pub queue_phase: usize,
    pub next_rephase: Node,

    pub ext_rows: Mutex<Vec<Option<Vec<Row>>>>,
    pub ext_index: Vec<u32>,
    pub ext_q_head: u32,
    pub ext_q_tail: u32,
    pub prev_ext_q_head: u32,

    pub flip_row: Vec<Row>,
}

impl Queue {
    pub fn allocate(
        params: &[i32],
        width: usize,
        period: usize,
        offset: usize,
    ) -> Result<Self, u8> {
        let q_bits = params[P_QBITS] as usize;
        let base_bits = params[P_BASEBITS] as usize;
        let hash_bits = params[P_HASHBITS] as usize;
        let depth_limit = params[P_DEPTHLIMIT] as usize;
        let q_size = 1usize << q_bits;
        let base_len = q_size >> base_bits;

        let mut rows = Vec::new();
        let mut base = Vec::new();
        if rows.try_reserve_exact(q_size).is_err() || base.try_reserve_exact(base_len).is_err() {
            println!("Unable to allocate BFS queue!");
            return Err(1);
        }
        rows.resize(q_size, 0);
        base.resize(base_len, 0);

        let (seen_hash, hash_mask) = if hash_bits == 0 {
            (None, 0)
        } else {
            let hash_size = 1usize << hash_bits;
            let mut v = Vec::new();
            if v.try_reserve_exact(hash_size).is_err() {
                println!("Unable to allocate hash table, duplicate elimination disabled");
                (None, 0)
            } else {
                v.resize(hash_size, 0);
                (Some(v), hash_size - 1)
            }
        };

        let ext_rows_len = 1usize << (depth_limit + 1);
        let ext_index_len = 2 * q_size + 1;
        let row_bits = ((1u32 << width) - 1) as u16;
        let max_parent_offset = u32::from(u16::MAX >> width) - 1;

        Ok(Self {
            width,
            period,
            offset,
            n_rows_in_state: period + period,
            q_size,
            base_bits,
            row_bits,
            max_parent_offset,
            hash_mask,
            symmetry: params[P_SYMMETRY],
            full_period: params[P_FULLPERIOD] != 0,
            rows,
            base,
            seen_hash,
            q_head: 0,
            q_tail: 0,
            q_start: 0,
            q_end: 0,
            queue_phase: 0,
            next_rephase: 0,
            ext_rows: Mutex::new(vec![None; ext_rows_len]),
            ext_index: vec![0; ext_index_len],
            ext_q_head: 0,
            ext_q_tail: 0,
            prev_ext_q_head: 0,
            flip_row: make_flip(width),
        })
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
        self.base[(i as usize) >> self.base_bits] + self.parent_offset(i)
    }

    #[inline(always)]
    fn first_base(&self, i: Node) -> bool {
        ((i as usize) & ((1usize << self.base_bits) - 1)) == 0
    }

    pub fn reset_q(&mut self) {
        self.q_head = 0;
        self.q_tail = 0;
        self.ext_q_head = 0;
        self.ext_q_tail = 0;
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
        while x != 0 {
            x = self.parent(x);
            ph += 1;
        }
        self.queue_phase = ph % self.period;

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
    pub fn enqueue(&mut self, b: Node, r: Row, aborting: &AtomicI32) {
        if (self.q_tail as usize) >= self.q_size {
            self.q_full(aborting);
            return;
        }
        let temp_q_tail = self.q_tail;
        let mut i = self.q_tail;
        self.q_tail += 1;
        if self.first_base(i) {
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
        self.ext_q_tail += self.q_tail - temp_q_tail;
        self.ext_index[self.ext_q_tail as usize] = 0;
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
        }
        self.ext_q_head += 1;
        let res = self.q_head;
        self.q_head += 1;
        res
    }

    pub fn current_depth(&self) -> i64 {
        self.node_depth(self.q_tail - 1)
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
    pub fn set_visited(&mut self, b: Node) {
        if self.seen_hash.is_some() {
            let idx = self.seen_hash_index(self.parent(b), self.row(b));
            if let Some(ref mut seen) = self.seen_hash {
                seen[idx] = b;
            }
        }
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
        self.q_tail = 0;
        let mut y = 0u32;
        self.reset_hash();
        for x in self.q_start..self.q_end {
            if self.parent_offset(x) != 0 {
                y += 1;
                while self.is_empty_cell(y) {
                    y += 1;
                }
            }
            let rx = self.row(x);
            self.enqueue(y, rx, aborting);
            if self.q_head == x {
                self.q_head = self.q_tail - 1;
            }
            self.set_visited(self.q_tail - 1);
        }
        self.rephase();

        let q_size = self.q_size;
        let mut j = q_size - 1;
        for i in (1..=q_size).rev() {
            if self.ext_index[i - 1] != 0 {
                self.ext_index[j] = self.ext_index[i - 1];
                self.ext_index[i - 1] = 0;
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
                if let Some(ref er) = ext_rows[ej] {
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
                    ext_rows[ej] = None;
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
            let mut idx = 2usize;
            while idx < rows.len() && rows[idx].is_some() {
                idx += 1;
            }
            if idx == rows.len() {
                eprintln!("Error: no available extension indices.");
                let _ = aborting.compare_exchange(0, 1, Ordering::Relaxed, Ordering::Relaxed);
                return;
            }
            rows[idx] = Some(buf);
            idx as u32
        };
        ext_index_slot.store(ext_idx, Ordering::Relaxed);
    }
}
