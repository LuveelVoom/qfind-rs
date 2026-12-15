use std::fmt::Write;
use std::sync::atomic::{AtomicI32, Ordering};

use super::params::{MAXWIDTH, SYM_ASYM, SYM_EVEN, SYM_GUTTER, SYM_ODD};
use super::queue::{Node, Queue, Row};
use super::rule::Phases;
use super::sys::flush_stdout;

const MAXRLELINEWIDTH: i32 = 63;

pub struct OutputState {
    pub num_found: i32,
    pub num_ships_remaining: i32,
    pub symmetry: i32,
    pub gutter_skew: i32,
    pub base_rule: String,
    pub pattern_buf: Option<String>,
    prev_out_rows_low: Vec<u64>,
    prev_out_rows_high: Vec<u64>,
    rle_count: i32,
    rle_line_width: i32,
    rle_char: char,
}

impl OutputState {
    pub fn new(num_ships: i32, symmetry: i32, gutter_skew: i32, base_rule: String) -> Self {
        Self {
            num_found: 0,
            num_ships_remaining: num_ships,
            symmetry,
            gutter_skew,
            base_rule,
            pattern_buf: None,
            prev_out_rows_low: Vec::new(),
            prev_out_rows_high: Vec::new(),
            rle_count: 0,
            rle_line_width: 0,
            rle_char: '\0',
        }
    }

    fn buf_rle(&mut self, buf: &mut String, c: char) {
        if self.rle_count > 0 && c != self.rle_char {
            let cur_w = self.rle_line_width;
            self.rle_line_width += 1;
            if cur_w >= MAXRLELINEWIDTH {
                if self.rle_char != '\n' {
                    buf.push('\n');
                }
                self.rle_line_width = 0;
            }
            if self.rle_count == 1 {
                buf.push(self.rle_char);
            } else {
                let _ = write!(buf, "{}{}", self.rle_count, self.rle_char);
                self.rle_line_width += 1;
                if self.rle_count > 9 {
                    self.rle_line_width += 1;
                }
            }
            self.rle_count = 0;
            if self.rle_char == '\n' {
                self.rle_line_width = 0;
            }
        }
        if c != '\0' {
            self.rle_count += 1;
            self.rle_char = c;
        } else {
            self.rle_line_width = 0;
        }
    }

    fn buf_row(&mut self, buf: &mut String, mut rr: u64, mut r: u64, mut shift: i32) {
        while (r | rr) != 0 {
            if shift == 0 {
                self.buf_rle(buf, if (r & 1) != 0 { 'o' } else { 'b' });
            } else {
                shift -= 1;
            }
            r >>= 1;
            if (rr & 1) != 0 {
                r |= 1u64 << 31;
            }
            rr >>= 1;
        }
        self.buf_rle(buf, '$');
    }

    fn safe_shift(r: u64, mut i: i32) -> u64 {
        let mut rr = r;
        while i > 16 {
            rr >>= 16;
            i -= 16;
        }
        rr >> (i as u32)
    }

    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    pub fn buffer_pattern(
        &mut self,
        queue: &Queue,
        mut b: Node,
        path_rows: Option<&[Row]>,
        mut node_row: i32,
        last_row: u32,
        print_expected: bool,
        aborting: &AtomicI32,
    ) -> bool {
        let period = queue.period;
        let mut curr_row = last_row;
        let mut n_deep_rows: i32 = 0;
        let mut num_rows: i32 = 0;

        if let Some(pr) = path_rows {
            while pr[curr_row as usize] == 0 {
                if curr_row == 0 {
                    if !print_expected {
                        return false;
                    }
                    println!("Success called on search root!");
                    aborting.store(1, Ordering::Relaxed);
                    return false;
                }
                curr_row -= 1;
            }
            n_deep_rows = (curr_row as i32 / period as i32) - 1;
            let node_diff = node_row - period as i32 - (curr_row as i32 % period as i32);
            node_row -= node_diff;
            let _ = node_row;
            for _ in 0..node_diff {
                b = queue.parent(b);
            }
            curr_row = curr_row.wrapping_add(1).wrapping_sub(period as u32);
            num_rows = n_deep_rows;
        } else {
            while queue.row(b) == 0 {
                b = queue.parent(b);
                if b == 0 {
                    if !print_expected {
                        return false;
                    }
                    println!("Success called on search root!");
                    aborting.store(1, Ordering::Relaxed);
                    return false;
                }
            }
        }
        if num_rows < 0 {
            num_rows = 0;
        }

        for _ in 0..(period - 1) {
            b = queue.parent(b);
        }
        if b == 0 {
            if !print_expected {
                return false;
            }
            println!("Success called on search root!");
            aborting.store(1, Ordering::Relaxed);
            return false;
        }

        let mut c = b;
        while c != 0 {
            for _ in 0..period {
                c = queue.parent(c);
            }
            num_rows += 1;
        }

        let num_rows_u = num_rows as usize;
        let out_rows_needed = num_rows_u + MAXWIDTH + 1;
        let mut rows_low = vec![0u64; out_rows_needed];
        let mut rows_high = vec![0u64; out_rows_needed];

        for i in (0..num_rows_u).rev() {
            let r: u64 = if n_deep_rows > 0 {
                let pr = path_rows.expect("path_rows present");
                let v = u64::from(pr[curr_row as usize]);
                curr_row = curr_row.wrapping_sub(period as u32);
                n_deep_rows -= 1;
                v
            } else {
                let v = u64::from(queue.row(b));
                for _ in 0..period {
                    b = queue.parent(b);
                }
                v
            };

            match self.symmetry {
                SYM_ASYM => {
                    rows_low[i] = r;
                }
                SYM_ODD => {
                    rows_low[i] = r << (MAXWIDTH - 1);
                    rows_high[i] = r >> (32 - (MAXWIDTH - 1));
                    for j in 1..MAXWIDTH {
                        if (r & (1u64 << j)) != 0 {
                            rows_low[i] |= 1u64 << (MAXWIDTH - 1 - j);
                        }
                    }
                }
                SYM_EVEN => {
                    rows_low[i] = r << MAXWIDTH;
                    rows_high[i] = r >> (32 - MAXWIDTH);
                    for j in 0..MAXWIDTH {
                        if (r & (1u64 << j)) != 0 {
                            rows_low[i] |= 1u64 << (MAXWIDTH - 1 - j);
                        }
                    }
                }
                SYM_GUTTER => {
                    rows_low[i] = r << (MAXWIDTH + 1);
                    rows_high[i] = r >> (32 - (MAXWIDTH + 1));
                    for j in 0..MAXWIDTH {
                        if (r & (1u64 << j)) != 0 {
                            rows_low[i + self.gutter_skew as usize] |= 1u64 << (MAXWIDTH - 1 - j);
                        }
                    }
                }
                _ => {
                    eprintln!("Error: unexpected symmetry type in success()");
                    aborting.store(1, Ordering::Relaxed);
                    return false;
                }
            }
        }

        let mut end = num_rows_u + MAXWIDTH;
        while end > 0 && rows_low[end - 1] == 0 && rows_high[end - 1] == 0 {
            end -= 1;
        }
        let mut start = 0usize;
        while start < end && rows_low[start] == 0 && rows_high[start] == 0 {
            start += 1;
        }
        let nr = end - start;
        // Include one trailing zero slot (index `nr`) matching C's `while (theBufRow++ < numRows)`.
        let slice_low = &mut rows_low[start..=end];
        let slice_high = &mut rows_high[start..=end];

        if slice_low[..nr].iter().all(|&v| v == 0) {
            self.pattern_buf = None;
            return false;
        }

        loop {
            if slice_low[..nr].iter().any(|&v| (v & 1) != 0) {
                break;
            }
            for i in 0..nr {
                slice_low[i] >>= 1;
                if (slice_high[i] & 1) != 0 {
                    slice_low[i] |= 1u64 << 31;
                }
                slice_high[i] >>= 1;
            }
        }

        let mut pattern_width = 0i32;
        for &h in &slice_high[..nr] {
            while Self::safe_shift(h, pattern_width) != 0 {
                pattern_width += 1;
            }
        }
        if pattern_width != 0 {
            pattern_width += 32;
        }
        for &l in &slice_low[..nr] {
            while Self::safe_shift(l, pattern_width) != 0 {
                pattern_width += 1;
            }
        }

        if print_expected {
            if nr == self.prev_out_rows_low.len()
                && slice_low[..nr] == self.prev_out_rows_low[..]
                && slice_high[..nr] == self.prev_out_rows_high[..]
            {
                return false;
            }
            self.prev_out_rows_low.clear();
            self.prev_out_rows_low.extend_from_slice(&slice_low[..nr]);
            self.prev_out_rows_high.clear();
            self.prev_out_rows_high.extend_from_slice(&slice_high[..nr]);
        }

        let mut buf = String::with_capacity((2 * MAXWIDTH + 4) * out_rows_needed + 300);
        let _ = writeln!(
            buf,
            "x = {}, y = {}, rule = {}",
            pattern_width, nr, self.base_rule
        );

        self.rle_count = 0;
        self.rle_line_width = 0;
        self.rle_char = '\0';
        for i in 0..=nr {
            self.buf_row(&mut buf, slice_high[i], slice_low[i], 0);
        }
        self.rle_count = 1;
        self.rle_char = '!';
        self.buf_rle(&mut buf, '\0');
        buf.push('\n');

        self.pattern_buf = Some(buf);

        if print_expected {
            self.num_found += 1;
            if self.num_ships_remaining > 0 {
                self.num_ships_remaining -= 1;
                if self.num_ships_remaining == 0 {
                    aborting.store(3, Ordering::Relaxed);
                }
            }
        }
        true
    }

    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    pub fn success(
        &mut self,
        queue: &Queue,
        phases: &Phases,
        b: Node,
        path_rows: Option<&[Row]>,
        node_row: i32,
        last_row: u32,
        aborting: &AtomicI32,
    ) {
        if queue.subperiodic(phases, b, path_rows, node_row, last_row) {
            return;
        }
        if self.buffer_pattern(queue, b, path_rows, node_row, last_row, true, aborting)
            && let Some(ref s) = self.pattern_buf
        {
            println!("\n{s}");
        }
        flush_stdout();
    }

    pub fn preview(&mut self, queue: &Queue, phases: &Phases, aborting: &AtomicI32) {
        let mut i = queue.q_head;
        while i < queue.q_tail && queue.is_empty_cell(i) {
            i += 1;
        }
        if i >= queue.q_tail {
            return;
        }
        let mut j = queue.q_tail - 1;
        while j > i && queue.is_empty_cell(j) {
            j -= 1;
        }
        if j < i {
            return;
        }

        loop {
            if aborting.load(Ordering::Relaxed) != 0 {
                break;
            }
            if !queue.is_empty_cell(j) {
                let ext_idx =
                    queue.ext_index[(queue.ext_q_head + j - queue.q_head) as usize] as usize;
                if ext_idx > 1 {
                    let ext_copy = {
                        let guard = queue.ext_rows.lock().expect("ext_rows mutex");
                        guard.get(ext_idx).cloned().flatten()
                    };
                    if let Some(er) = ext_copy {
                        let p2 = 2 * queue.period;
                        let ext_len = usize::from(er[0]) - usize::from(er[1]) + 1;
                        let mut path_rows = vec![0u16; p2 + 1 + ext_len];
                        let mut x = j;
                        for m in (0..=p2).rev() {
                            path_rows[m] = queue.row(x);
                            x = queue.parent(x);
                        }
                        let start = 2 + usize::from(er[1]);
                        path_rows[p2 + 1..p2 + 1 + ext_len]
                            .copy_from_slice(&er[start..start + ext_len]);
                        let curr_row = (p2 + 1 + ext_len) as u32;
                        self.success(
                            queue,
                            phases,
                            j,
                            Some(&path_rows),
                            p2 as i32,
                            curr_row - 1,
                            aborting,
                        );
                    }
                } else {
                    self.success(queue, phases, j, None, 0, 0, aborting);
                }
            }
            if j == i {
                break;
            }
            j -= 1;
        }
    }
}
