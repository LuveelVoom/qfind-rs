use std::fs::{File, OpenOptions};
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::sync::atomic::AtomicI32;

use super::params::{
    Config, D_OVERWRITE, D_SEQUENTIAL, DUMPFAILURE, DUMPLIMIT, DUMPPENDING, DUMPRESET, DUMPSUCCESS,
    FILEVERSION, NUM_PARAMS, P_DEPTHLIMIT, P_DUMPMODE, P_QBITS, echo_params,
};
use super::queue::{Node, Queue, Row};
use super::rule::make_flip;
use super::sys::{flush_stdout, unix_time_secs};

pub struct DumpTracker {
    pub dump_num: i32,
    pub dump_file: String,
    pub dump_flag: i32,
    pub last_dump_time: u64,
}

impl DumpTracker {
    pub fn new() -> Self {
        Self {
            dump_num: 1,
            dump_file: String::new(),
            dump_flag: DUMPRESET,
            last_dump_time: unix_time_secs(),
        }
    }
}

fn truncate_utf8(s: &str, max_bytes: usize) -> String {
    if s.len() <= max_bytes {
        return s.to_string();
    }
    let mut end = max_bytes;
    while end > 0 && !s.is_char_boundary(end) {
        end -= 1;
    }
    s[..end].to_string()
}

pub fn parse_dump_root(cfg: &mut Config) {
    let mut s = if let Some(pos) = cfg.dump_root.find("@time") {
        let hex = format!("{:06x}", unix_time_secs() & 0xff_ffff);
        let out = format!(
            "{}{}{}",
            &cfg.dump_root[..pos],
            hex,
            &cfg.dump_root[pos + 5..]
        );
        if out.len() >= 251 {
            eprintln!("Warning: dump root truncated");
            truncate_utf8(&out, 250)
        } else {
            out
        }
    } else {
        cfg.dump_root.clone()
    };

    if let Some(pos) = s.find("@rule") {
        let mut rule_rep = cfg.rule.clone();
        if let Some(slash) = rule_rep.find('/') {
            rule_rep.replace_range(slash..=slash, "_");
        }
        let out = format!("{}{}{}", &s[..pos], rule_rep, &s[pos + 5..]);
        if out.len() >= 251 {
            eprintln!("Warning: dump root truncated");
            s = truncate_utf8(&out, 250);
        } else {
            s = out;
        }
    }

    s = s.replace('@', "_");
    cfg.true_dump_root = s.clone();
    cfg.dump_root = s;
}

fn open_dump_file(cfg: &mut Config, tracker: &mut DumpTracker) -> Option<File> {
    if cfg.dump_mode == D_OVERWRITE {
        tracker.dump_num += 1;
        let suffix = if tracker.dump_num % 2 != 0 {
            "gold"
        } else {
            "blue"
        };
        tracker.dump_file = format!("{}{}", cfg.dump_root, suffix);
        File::create(&tracker.dump_file).ok()
    } else if cfg.dump_mode == D_SEQUENTIAL {
        while tracker.dump_num < DUMPLIMIT {
            let name = format!("{}{:05}", cfg.dump_root, tracker.dump_num);
            tracker.dump_num += 1;
            tracker.dump_file = name;
            if File::open(&tracker.dump_file).is_ok() {
                continue;
            }
            return OpenOptions::new()
                .write(true)
                .create(true)
                .truncate(true)
                .open(&tracker.dump_file)
                .ok();
        }
        if tracker.dump_num == DUMPLIMIT {
            cfg.dump_mode = D_OVERWRITE;
            return open_dump_file(cfg, tracker);
        }
        None
    } else {
        None
    }
}

pub fn dump_state(cfg: &mut Config, queue: &Queue, last_deep: i32, tracker: &mut DumpTracker) {
    tracker.dump_flag = DUMPFAILURE;
    let Some(file) = open_dump_file(cfg, tracker) else {
        return;
    };
    let write_all = || -> std::io::Result<()> {
        let mut fp = BufWriter::new(file);
        writeln!(fp, "{FILEVERSION}")?;
        writeln!(fp, "{}", cfg.rule)?;
        if cfg.split_num > 1 {
            writeln!(fp, "{}{:05}-", cfg.dump_root, tracker.dump_num - 1)?;
        } else {
            writeln!(fp, "{}", cfg.dump_root)?;
        }
        for &p in &cfg.params {
            writeln!(fp, "{p}")?;
        }
        writeln!(fp, "{}", queue.width)?;
        writeln!(fp, "{}", queue.period)?;
        writeln!(fp, "{}", queue.offset)?;
        writeln!(fp, "{last_deep}")?;
        if cfg.params[P_DUMPMODE] == D_SEQUENTIAL {
            writeln!(fp, "1")?;
        } else {
            writeln!(fp, "{}", tracker.dump_num % 2)?;
        }
        writeln!(fp, "{}", queue.q_head - queue.q_start)?;
        writeln!(fp, "{}", queue.q_end - queue.q_start)?;
        for i in queue.q_start..queue.q_end {
            writeln!(fp, "{}", queue.rows[i as usize])?;
        }

        let ext_rows = queue.ext_rows.lock().expect("ext_rows mutex");
        let mut i = 0usize;
        while i < queue.q_size {
            let idx = queue.ext_index[i];
            if idx != 0 {
                if idx > 1 {
                    if let Some(Some(er)) = ext_rows.get(idx as usize) {
                        let count = usize::from(er[0]) + 3;
                        for &v in &er[..count] {
                            writeln!(fp, "{v}")?;
                        }
                    }
                } else {
                    writeln!(fp, "0")?;
                    let mut count = 0u64;
                    while i < queue.q_size && queue.ext_index[i] <= 1 {
                        if queue.ext_index[i] == 1 {
                            count += 1;
                        }
                        i += 1;
                    }
                    writeln!(fp, "{count}")?;
                    if i == queue.q_size {
                        break;
                    }
                    continue;
                }
            }
            i += 1;
        }
        fp.flush()
    };
    if write_all().is_ok() {
        tracker.dump_flag = DUMPSUCCESS;
    }
}

pub fn do_compact_with_dump(
    cfg: &mut Config,
    queue: &mut Queue,
    last_deep: i32,
    tracker: &mut DumpTracker,
    aborting: &AtomicI32,
) {
    if queue.q_is_empty() {
        queue.q_tail = 0;
        queue.q_head = 0;
        return;
    }
    while queue.is_empty_cell(queue.q_tail - 1) {
        queue.q_tail -= 1;
    }
    queue.do_compact_part1();
    if tracker.dump_flag == DUMPPENDING {
        dump_state(cfg, queue, last_deep, tracker);
    }
    queue.do_compact_part2(aborting);
}

fn load_fail(path: &str) -> u8 {
    eprintln!("Load from file {path} failed");
    1
}

fn read_next_line_trimmed(
    reader: &mut BufReader<File>,
    buf: &mut String,
    path: &str,
) -> Result<bool, u8> {
    buf.clear();
    let n = reader.read_line(buf).map_err(|_| load_fail(path))?;
    Ok(n > 0)
}

fn read_next_token(
    reader: &mut BufReader<File>,
    line: &mut String,
    tok_buf: &mut Vec<String>,
    path: &str,
) -> Result<String, u8> {
    loop {
        if let Some(tok) = tok_buf.pop() {
            return Ok(tok);
        }
        if !read_next_line_trimmed(reader, line, path)? {
            return Err(load_fail(path));
        }
        tok_buf.extend(line.split_whitespace().rev().map(str::to_owned));
    }
}

pub fn load_params(cfg: &mut Config) -> Result<(), u8> {
    let path = cfg.load_file.clone();
    let file = File::open(&path).map_err(|_| load_fail(&path))?;
    let mut reader = BufReader::new(file);
    let mut line = String::new();
    let mut tok_buf = Vec::new();

    let ver: u64 = read_next_token(&mut reader, &mut line, &mut tok_buf, &path)?
        .parse()
        .map_err(|_| load_fail(&path))?;
    if ver != FILEVERSION {
        println!("Incompatible file version");
        return Err(1);
    }

    let rule_tok = read_next_token(&mut reader, &mut line, &mut tok_buf, &path)?;
    cfg.rule = rule_tok.chars().take(150).collect();

    let dump_tok = read_next_token(&mut reader, &mut line, &mut tok_buf, &path)?;
    cfg.dump_root = dump_tok.chars().take(250).collect();

    for slot in &mut cfg.params {
        *slot = read_next_token(&mut reader, &mut line, &mut tok_buf, &path)?
            .parse()
            .map_err(|_| load_fail(&path))?;
    }
    Ok(())
}

pub fn load_state(
    cfg: &mut Config,
    tracker: &mut DumpTracker,
    aborting: &AtomicI32,
) -> Result<(Queue, i32), u8> {
    let path = cfg.load_file.clone();
    let file = File::open(&path).map_err(|_| load_fail(&path))?;
    let mut reader = BufReader::new(file);
    let mut line = String::new();

    fn read_next_i32(
        reader: &mut BufReader<File>,
        buf: &mut String,
        path: &str,
    ) -> Result<i32, u8> {
        if !read_next_line_trimmed(reader, buf, path)? {
            return Err(load_fail(path));
        }
        buf.trim().parse().map_err(|_| load_fail(path))
    }
    fn read_next_u64(
        reader: &mut BufReader<File>,
        buf: &mut String,
        path: &str,
    ) -> Result<u64, u8> {
        if !read_next_line_trimmed(reader, buf, path)? {
            return Err(load_fail(path));
        }
        buf.trim().parse().map_err(|_| load_fail(path))
    }

    // Skip lines loaded in load_params(): version, rule, dump_root, NUM_PARAMS
    let _ver = read_next_u64(&mut reader, &mut line, &path)?;
    if !read_next_line_trimmed(&mut reader, &mut line, &path)? {
        return Err(load_fail(&path));
    }
    if !read_next_line_trimmed(&mut reader, &mut line, &path)? {
        return Err(load_fail(&path));
    }
    for _ in 0..NUM_PARAMS {
        let _ = read_next_i32(&mut reader, &mut line, &path)?;
    }

    let width_i = read_next_i32(&mut reader, &mut line, &path)?;
    let period_i = read_next_i32(&mut reader, &mut line, &path)?;
    let offset_i = read_next_i32(&mut reader, &mut line, &path)?;
    if width_i <= 0
        || width_i > super::params::MAXWIDTH as i32
        || period_i <= 0
        || period_i > super::params::MAXPERIOD as i32
        || offset_i <= 0
    {
        return Err(load_fail(&path));
    }
    let width = width_i as usize;
    let period = period_i as usize;
    let offset = offset_i as usize;
    let last_deep = read_next_i32(&mut reader, &mut line, &path)?;
    if cfg.split_num == 0 {
        tracker.dump_num = read_next_i32(&mut reader, &mut line, &path)?;
    } else if !read_next_line_trimmed(&mut reader, &mut line, &path)? {
        return Err(load_fail(&path));
    }
    if cfg.params[P_DUMPMODE] == D_SEQUENTIAL {
        tracker.dump_num = 1;
    }

    cfg.aborting = 0;
    cfg.params[P_DEPTHLIMIT] = cfg.params[P_QBITS] - 3;

    let mut queue = Queue::allocate(&cfg.params, width, period, offset, cfg.flat_parents)?;

    let q_head_rel_u64 = read_next_u64(&mut reader, &mut line, &path)?;
    let q_end_rel_u64 = read_next_u64(&mut reader, &mut line, &path)?;
    let q_size = queue.q_size as u32;
    if q_end_rel_u64 > u64::from(q_size) || q_head_rel_u64 > u64::from(q_size) {
        println!("BFS queue is too small for saved state");
        return Err(1);
    }
    let q_head_rel = q_head_rel_u64 as u32;
    let q_end_rel = q_end_rel_u64 as u32;
    let q_start = q_size - q_end_rel;
    let q_end = q_size;
    let Some(q_head) = q_head_rel.checked_add(q_start) else {
        println!("BFS queue is too small for saved state");
        return Err(1);
    };
    if q_start > q_size || q_start < q_size / 16 || q_head > q_end {
        println!("BFS queue is too small for saved state");
        return Err(1);
    }
    queue.q_start = q_start;
    queue.q_end = q_end;
    queue.q_head = q_head;

    for i in q_start..q_end {
        queue.rows[i as usize] = read_next_u64(&mut reader, &mut line, &path)? as Row;
    }

    let mut ext_index = 2u32;
    queue.ext_q_tail = 0;
    let max_ext_rows = 1usize << (cfg.params[P_DEPTHLIMIT] as usize + 1);
    {
        let mut ext_rows = queue.ext_rows.lock().expect("ext_rows mutex");
        while read_next_line_trimmed(&mut reader, &mut line, &path)? {
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            let j: u64 = trimmed.parse().map_err(|_| load_fail(&path))?;
            if j == 0 {
                let count = read_next_u64(&mut reader, &mut line, &path)?;
                if count > (queue.q_size as u64) - u64::from(queue.ext_q_tail) {
                    return Err(load_fail(&path));
                }
                for _ in 0..count {
                    queue.ext_index[queue.ext_q_tail as usize] = 1;
                    queue.ext_q_tail += 1;
                }
                continue;
            }
            if (queue.ext_q_tail as usize) >= queue.q_size
                || (ext_index as usize) >= max_ext_rows
                || j > u64::from(u16::MAX)
            {
                return Err(load_fail(&path));
            }
            let len = (j as usize) + 3;
            let mut er = vec![0u16; len];
            er[0] = j as u16;
            for slot in &mut er[1..len] {
                let v = read_next_u64(&mut reader, &mut line, &path)?;
                *slot = v as u16;
            }
            if (ext_index as usize) >= ext_rows.len() {
                ext_rows.resize_with((ext_index as usize) + 1, || None);
            }
            ext_rows[ext_index as usize] = Some(er);
            queue.ext_index[queue.ext_q_tail as usize] = ext_index;
            ext_index += 1;
            queue.ext_q_tail += 1;
        }
    }

    queue.flip_row = make_flip(width);
    queue.do_compact_part2(aborting);

    if cfg.split_num == 0 {
        println!("State successfully loaded from file {}", cfg.load_file);
    }
    flush_stdout();

    Ok((queue, last_deep))
}

fn print_row(the_row: Row, width: usize) {
    for i in (0..width).rev() {
        print!(
            "{}",
            if (the_row & (1u16 << i)) != 0 {
                'o'
            } else {
                '.'
            }
        );
    }
    println!();
}

pub fn load_init_rows(file: &str, queue: &mut Queue, aborting: &AtomicI32) -> Result<(), u8> {
    let content = std::fs::read_to_string(file).map_err(|_| load_fail(file))?;
    let mut tokens = content.split_whitespace();
    println!("Starting search from rows in {file}:");
    let width = queue.width;
    for _ in 0..(2 * queue.period) {
        let tok = tokens.next().ok_or_else(|| load_fail(file))?;
        let bytes = tok.as_bytes();
        if bytes.len() < width {
            return Err(load_fail(file));
        }
        let mut the_row: Row = 0;
        for j in 0..width {
            if bytes[width - j - 1] != b'.' {
                the_row |= 1u16 << j;
            }
        }
        print_row(the_row, width);
        let parent = queue.dequeue();
        queue.enqueue(parent, the_row, aborting);
    }
    Ok(())
}

pub fn split_state(
    cfg: &mut Config,
    queue: &mut Queue,
    last_deep: i32,
    tracker: &mut DumpTracker,
    aborting: &AtomicI32,
) -> Result<(), u8> {
    cfg.dump_mode = D_SEQUENTIAL;

    let cur_depth = if queue.q_tail > 0 {
        queue.current_depth()
    } else {
        0
    };
    echo_params(cfg, queue.period, queue.offset, last_deep, cur_depth);
    println!();

    if !cfg.load_dump_flag || queue.q_head == 0 || cfg.split_num == 1 {
        tracker.dump_flag = DUMPPENDING;
        if queue.q_head == 0 {
            queue.q_start = queue.q_head;
            queue.q_end = queue.q_tail;
            dump_state(cfg, queue, last_deep, tracker);
        } else {
            do_compact_with_dump(cfg, queue, last_deep, tracker, aborting);
        }
        if tracker.dump_flag == DUMPSUCCESS {
            println!("State dumped to {}", tracker.dump_file);
            return Ok(());
        } else {
            eprintln!("Error: dump failed.");
            return Err(1);
        }
    }

    if cfg.dump_root.len() > 244 {
        eprintln!("Error: dump root too long.");
        return Err(1);
    }
    if cfg.split_num >= 100000 {
        eprintln!("Warning: queue cannot be split into more than 99999 files.");
        cfg.split_num = 99999;
    }

    let mut total_nodes = 0i32;
    for x in queue.q_head..queue.q_tail {
        if !queue.is_empty_cell(x) {
            total_nodes += 1;
        }
    }
    let nodes_per_file = ((total_nodes - 1) / cfg.split_num + 1) as u64;
    println!("Splitting search state with {nodes_per_file} queue nodes per file");

    let fixed_q_head = queue.q_head;
    let fixed_q_tail = queue.q_tail;
    let mut curr_node: Node = fixed_q_head;
    tracker.dump_num = 1;
    let mut first_dump_num = 0i32;

    while curr_node < fixed_q_tail {
        let mut piece_q = queue.clone_for_split();
        let piece_last_deep = last_deep;
        let mut j = piece_q.ext_q_head as usize;
        for x in fixed_q_head..curr_node {
            piece_q.make_empty(x);
            piece_q.ext_index[j] = 0;
            j += 1;
        }
        let mut i = 0u64;
        let mut x = curr_node;
        while i < nodes_per_file && x < fixed_q_tail {
            if !piece_q.is_empty_cell(x) {
                i += 1;
            }
            x += 1;
            j += 1;
        }
        curr_node = x;
        while x < fixed_q_tail {
            piece_q.make_empty(x);
            piece_q.ext_index[j] = 0;
            x += 1;
            j += 1;
        }

        tracker.dump_flag = DUMPPENDING;
        do_compact_with_dump(cfg, &mut piece_q, piece_last_deep, tracker, aborting);

        if first_dump_num == 0 {
            first_dump_num = tracker.dump_num - 1;
        }
        if tracker.dump_flag != DUMPSUCCESS {
            println!("Failed to save {}", tracker.dump_file);
            return Err(1);
        }
        if tracker.dump_num >= DUMPLIMIT {
            eprintln!("Error: dump file number limit ({DUMPLIMIT}) reached.");
            eprintln!("       Try splitting the queue in a new directory.");
            return Err(1);
        }
    }

    println!(
        "Saved pieces in files {}{:05} to {}",
        cfg.dump_root, first_dump_num, tracker.dump_file
    );
    Ok(())
}
