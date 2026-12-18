pub mod dump;
pub mod lookahead;
pub mod params;
pub mod queue;
pub mod rle;
pub mod rule;
pub mod sat;
pub mod search;
pub mod sys;
pub mod tables;

use std::ffi::OsString;
use std::process::ExitCode;
use std::sync::atomic::{AtomicI32, AtomicI64, Ordering};
use std::time::Instant;

use dump::{DumpTracker, load_init_rows, load_state, parse_dump_root, split_state};
use lookahead::{CacheEntry, LookaheadConfig, SplitCache, WorkerScratch};
use params::{
    BANNER, Config, P_BOUNDARYSYM, P_CACHEMEM, P_DEPTHLIMIT, P_DUMPMODE, P_FIRSTDEEP, P_LONGEST,
    P_MEMLIMIT, P_MINEXTENSION, P_NUMSHIPS, P_NUMTHREADS, P_OFFSET, P_PERIOD, P_QBITS, P_SYMMETRY,
    P_WIDTH, SYM_UNDEF, check_params, echo_params, parse_options,
};
use queue::Queue;
use rle::OutputState;
use rule::{Phases, RuleEval};
use search::SearchContext;
use sys::{flush_stdout, peak_rss_mb, print_timestamp, unix_time_secs};
use tables::Tables;

pub fn run(args_os: &[OsString]) -> ExitCode {
    let start = Instant::now();
    let args: Vec<String> = args_os
        .iter()
        .map(|s| s.to_string_lossy().into_owned())
        .collect();

    println!("{BANNER}");

    let mut cfg = Config::new_defaults();
    match parse_options(&mut cfg, &args) {
        Ok(true) => return ExitCode::SUCCESS,
        Ok(false) => {}
        Err(code) => return ExitCode::from(code),
    }

    if cfg.params[P_CACHEMEM] < 0 {
        if 5 * cfg.params[P_OFFSET] > cfg.params[P_PERIOD] {
            cfg.params[P_CACHEMEM] *= -1;
        } else {
            cfg.params[P_CACHEMEM] = 0;
        }
    }

    check_params(&mut cfg);
    if cfg.aborting != 0 {
        eprintln!("\nUse --help for a list of available options.");
        return ExitCode::from(1);
    }

    let mut tracker = DumpTracker::new();
    let aborting = AtomicI32::new(0);
    let (mut queue, last_deep) = if cfg.load_dump_flag {
        match load_state(&mut cfg, &mut tracker, &aborting) {
            Ok(v) => v,
            Err(code) => return ExitCode::from(code),
        }
    } else {
        let width = cfg.params[P_WIDTH] as usize;
        let period = cfg.params[P_PERIOD] as usize;
        let offset = cfg.params[P_OFFSET] as usize;
        cfg.params[P_DEPTHLIMIT] = cfg.params[P_QBITS] - 3;

        let mut queue = match Queue::allocate(&cfg.params, width, period, offset, cfg.flat_parents)
        {
            Ok(q) => q,
            Err(code) => return ExitCode::from(code),
        };
        queue.reset_q();
        queue.enqueue(0, 0, &aborting);
        if cfg.init_rows_flag {
            let init_file = cfg.init_rows.clone();
            if let Err(code) = load_init_rows(&init_file, &mut queue, &aborting) {
                return ExitCode::from(code);
            }
        }
        (queue, 0)
    };

    let width = queue.width;
    let period = queue.period;
    let offset = queue.offset;
    let phases = Phases::new(period, offset);

    // Strip forbidden '~...' conditions from `rule` into `base_rule`.
    let mut keep = true;
    let mut base_rule = String::with_capacity(cfg.rule.len());
    for ch in cfg.rule.chars() {
        if ch == '~' {
            keep = false;
        } else if ch == '/' {
            keep = true;
        }
        if keep {
            base_rule.push(ch);
        }
    }
    cfg.base_rule = base_rule;

    if cfg.preview_flag {
        cfg.params[P_NUMSHIPS] = 0;
        let mut out = OutputState::new(
            0,
            cfg.params[P_SYMMETRY],
            cfg.gutter_skew,
            cfg.base_rule.clone(),
        );
        out.preview(&queue, &phases, &aborting);
        return ExitCode::SUCCESS;
    }

    if cfg.params[P_MINEXTENSION] < 0 {
        cfg.params[P_MINEXTENSION] = 0;
    }
    if cfg.params[P_FIRSTDEEP] < 0 {
        cfg.params[P_FIRSTDEEP] = 0;
    }
    cfg.dump_mode = cfg.params[P_DUMPMODE];

    if cfg.split_num > 0 {
        return match split_state(&mut cfg, &mut queue, last_deep, &mut tracker, &aborting) {
            Ok(()) => ExitCode::SUCCESS,
            Err(code) => ExitCode::from(code),
        };
    }

    let mem_limit_bytes = if cfg.params[P_MEMLIMIT] >= 0 {
        i64::from(cfg.params[P_MEMLIMIT]) << 20
    } else {
        0
    };
    let memusage = AtomicI64::new(0);

    // Lookahead cache sizing (matches C common.h:3678-3685)
    let mut cache_size: usize = 32768;
    let entry_size = std::mem::size_of::<CacheEntry>() as i64;
    while (cache_size as i64) * entry_size < 550_000 * i64::from(cfg.params[P_CACHEMEM]) {
        cache_size <<= 1;
    }
    let num_threads = cfg.params[P_NUMTHREADS] as usize;
    let cache_mem = if cfg.params[P_CACHEMEM] != 0 {
        entry_size * ((cache_size + 5) as i64) * (num_threads as i64)
    } else {
        0
    };
    let total_mem = memusage.fetch_add(cache_mem, Ordering::Relaxed) + cache_mem;
    if cfg.params[P_MEMLIMIT] >= 0 && total_mem > mem_limit_bytes {
        println!("Not enough memory to allocate lookahead cache");
        return ExitCode::from(1);
    }

    cfg.choose_table_mode(width);
    let cur_depth = if queue.q_tail > 0 {
        queue.current_depth()
    } else {
        0
    };
    echo_params(&cfg, period, offset, last_deep, cur_depth);

    let rule_eval = RuleEval::new(
        &cfg.rule_table,
        width,
        cfg.params[P_SYMMETRY],
        cfg.params[P_BOUNDARYSYM],
        cfg.gutter_skew,
    );
    let sat_on = if cfg.sat.enabled {
        match sat::unsupported(&cfg, cfg.params[P_BOUNDARYSYM] != params::SYM_UNDEF) {
            Some(why) => {
                eprintln!("Warning: SAT pruning disabled: {why}.");
                false
            }
            None => {
                sat::init(
                    &cfg.sat,
                    width,
                    period,
                    cfg.params[P_SYMMETRY],
                    num_threads,
                    &rule_eval.table3x3,
                    &phases.back_off,
                );
                println!(
                    "SAT prune (built-in CDCL solver): horizon {}",
                    if cfg.sat.horizon > 0 {
                        format!("{} rows", cfg.sat.horizon)
                    } else {
                        "scales with the deepening amount".to_string()
                    }
                );
                true
            }
        }
    } else {
        false
    };
    let tables = Tables::build(
        width,
        &cfg.params,
        rule_eval,
        cfg.use_factored,
        cfg.use_split_lookahead,
        mem_limit_bytes,
        &memusage,
    );
    queue.flip_row = tables.flip_row.clone();

    queue.rephase();
    parse_dump_root(&mut cfg);
    tracker.last_dump_time = unix_time_secs();

    print_timestamp();
    println!("Starting search");
    flush_stdout();

    let use_cache = cfg.params[P_CACHEMEM] != 0;
    let la_cfg = LookaheadConfig {
        lookahead_depth: cfg.lookahead_depth,
        use_split_lookahead: cfg.use_split_lookahead,
        lookahead_budget: cfg.lookahead_budget,
        use_cache,
    };
    let split_cache = SplitCache::new(cfg.split_cache_bits);
    if cfg.use_split_lookahead == 1 {
        split_cache.init_eager();
    }

    let workers: Vec<WorkerScratch> = (0..num_threads)
        .map(|_| {
            WorkerScratch::new(
                width,
                tables.hdr_words,
                tables.decode_cap,
                cache_size,
                use_cache,
                tables.use_factored,
            )
        })
        .collect();

    let output = OutputState::new(
        cfg.params[P_NUMSHIPS],
        cfg.params[P_SYMMETRY],
        cfg.gutter_skew,
        cfg.base_rule.clone(),
    );

    let mut ctx = SearchContext::new(
        start,
        cfg,
        phases,
        tables,
        la_cfg,
        split_cache,
        queue,
        output,
        memusage,
        last_deep,
        tracker,
        workers,
    );
    ctx.sat_on = sat_on;
    ctx.breadth_first();

    // finalReport()
    print_timestamp();
    println!("Search complete.\n");
    println!(
        "Total time {:.1} s, peak memory {:.0} MB, tables+index {} MB",
        ctx.start.elapsed().as_secs_f64(),
        peak_rss_mb(),
        ctx.memusage.load(Ordering::Relaxed) >> 20,
    );
    if ctx.sat_on {
        sat::final_report();
    }
    let out = ctx.output.lock().expect("output mutex");
    let kind = if ctx.cfg.params[P_BOUNDARYSYM] == SYM_UNDEF {
        "spaceship"
    } else {
        "wave"
    };
    let plural = if out.num_found == 1 { "" } else { "s" };
    println!("{} {}{} found.", out.num_found, kind, plural);
    println!(
        "Maximum depth reached: {}",
        ctx.longest.load(Ordering::Relaxed)
    );
    if ctx.cfg.params[P_LONGEST] != 0 && ctx.aborting.load(Ordering::Relaxed) != 3 {
        if let Some(ref pat) = out.pattern_buf {
            print!("Longest partial result:\n\n{pat}");
        } else {
            println!("No partial results found.");
        }
    }

    ExitCode::SUCCESS
}

#[cfg(test)]
mod tests {
    use super::params::{Config, P_OFFSET, P_PERIOD, parse_velocity};
    use super::rule::{Phases, RuleEval, check_conditions, gcd, make_flip, parse_rule};
    use super::tables::hash_table_words;

    #[test]
    fn test_parse_rule_life_and_forbidden() {
        let mut tab = [0i32; 512];
        assert!(parse_rule("B3/S23", &mut tab).is_ok());
        assert_eq!(check_conditions("B3", &tab), 1);
        assert_eq!(check_conditions("B0", &tab), 0);
        assert_eq!(check_conditions("S23", &tab), 1);

        assert!(parse_rule("B3~6c7/S23~8", &mut tab).is_ok());
        assert_eq!(check_conditions("B6c", &tab), -1);
        assert_eq!(check_conditions("B7", &tab), -1);
        assert_eq!(check_conditions("S8", &tab), -1);
        assert!(parse_rule("Z3/S23", &mut tab).is_err());
        assert!(parse_rule("B3~~6/S23", &mut tab).is_err());
    }

    #[test]
    fn test_parse_velocity_variants() {
        let (mut per, mut off) = (0, 0);
        assert!(parse_velocity("c/5", &mut per, &mut off).is_ok());
        assert_eq!((per, off), (5, 1));
        assert!(parse_velocity("2c/7o", &mut per, &mut off).is_ok());
        assert_eq!((per, off), (7, 2));
        assert!(parse_velocity("(1,0)c/4", &mut per, &mut off).is_ok());
        assert_eq!((per, off), (4, 1));
        assert!(parse_velocity("c/4d", &mut per, &mut off).is_err());
        assert!(parse_velocity("0c/4", &mut per, &mut off).is_err());
        assert!(parse_velocity("123456789012", &mut per, &mut off).is_err());
    }

    #[test]
    fn test_phases_and_subperiod_tables() {
        let ph = Phases::new(5, 2);
        assert_eq!(ph.period, 5);
        assert_eq!(gcd(6, 2), 2);
        let ph6 = Phases::new(6, 2);
        assert!(ph6.equiv_row[0][..6].iter().any(|&v| v < 0));
    }

    #[test]
    fn test_evolve_and_flip_consistency() {
        let mut tab = [0i32; 512];
        parse_rule("B3/S23", &mut tab).unwrap();
        let ev = RuleEval::new(
            &tab,
            6,
            super::params::SYM_EVEN,
            super::params::SYM_UNDEF,
            0,
        );
        // Empty rows stay empty
        assert_eq!(ev.evolve_row(0, 0, 0), 0);
        let flip = make_flip(6);
        assert_eq!(flip[0b000001], 0b100000);
        assert_eq!(flip[0b101100], 0b001101);
        assert_eq!(
            hash_table_words(&[1, 2, 3, 4]),
            hash_table_words(&[1, 2, 3, 4])
        );
    }

    #[test]
    fn test_config_defaults() {
        let cfg = Config::new_defaults();
        assert_eq!(cfg.params[P_PERIOD], 0);
        assert_eq!(cfg.params[P_OFFSET], 0);
        assert_eq!(cfg.rule, "B3/S23");
    }

    #[test]
    fn test_review_regressions() {
        // 1. Forbidden-condition rule must not overflow in debug `gen_stat_counts`.
        let mut tab = [0i32; 512];
        parse_rule("B3~6c7/S23~8", &mut tab).unwrap();
        let ev = RuleEval::new(
            &tab,
            4,
            super::params::SYM_EVEN,
            super::params::SYM_UNDEF,
            0,
        );
        let mut weights = vec![0u32; 1 << 4];
        ev.gen_stat_counts(&mut weights);
        assert!(weights.iter().any(|&w| w > 0));

        // 2. Width-1 odd boundary symmetry must not underflow shift in evolve_row.
        parse_rule("B3/S23", &mut tab).unwrap();
        let ev1 = RuleEval::new(&tab, 1, super::params::SYM_EVEN, super::params::SYM_ODD, 0);
        let _ = ev1.evolve_row(0, 0, 0);

        // 3. Leading `--` is rejected as an unrecognized option (matching C `my_getopt`).
        let mut cfg = Config::new_defaults();
        let res = super::params::parse_options(&mut cfg, &["--".to_string()]);
        assert_eq!(res, Ok(false));
        assert_eq!(cfg.aborting, 1);

        // 4. UTF-8 truncation in `parse_dump_root` does not panic on multi-byte boundaries.
        let mut cfg = Config::new_defaults();
        cfg.dump_root = format!("{}@time", "é".repeat(130));
        super::dump::parse_dump_root(&mut cfg);
        assert!(cfg.dump_root.len() <= 250);
    }
}
