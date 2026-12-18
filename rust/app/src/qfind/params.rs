use super::dump::load_params;
use super::rule::{check_gutter, check_rule, gcd, parse_rule};

pub const BANNER: &str = "qfind v2.4b by Matthias Merzenich, 8 September 2025";
pub const FILEVERSION: u64 = 2025090401;

pub const MAXPERIOD: usize = 30;
pub const MAXWIDTH: usize = 14;
pub const MAXDUMPROOT: usize = 50;
pub const DUMPLIMIT: i32 = 100000;
pub const QBITS: i32 = 15;
pub const HASHBITS: i32 = 15;
pub const LOOKAHEAD_BUDGET: i64 = 256;
pub const SPLIT_CACHE_BITS: i32 = 22;
pub const SPLIT_AUTO_WIDTH: usize = 12;
/// Auto split threshold at c/6 and slower (`period >= 6 * offset`), where split beat the factored
/// cone 1.1-1.6x at widths 10-11 in steady-state runs; at c/4-c/5 the cone stays faster below 12.
pub const SPLIT_AUTO_WIDTH_SLOW: usize = 10;

pub const P_WIDTH: usize = 0;
pub const P_PERIOD: usize = 1;
pub const P_OFFSET: usize = 2;
pub const P_SYMMETRY: usize = 3;
pub const P_REORDER: usize = 4;
pub const P_DUMPMODE: usize = 5;
pub const P_BASEBITS: usize = 6;
pub const P_QBITS: usize = 7;
pub const P_HASHBITS: usize = 8;
pub const P_DEPTHLIMIT: usize = 9;
pub const P_NUMTHREADS: usize = 10;
pub const P_MINDEEP: usize = 11;
pub const P_MEMLIMIT: usize = 12;
pub const P_CACHEMEM: usize = 13;
pub const P_PRINTDEEP: usize = 14;
pub const P_LONGEST: usize = 15;
pub const P_FIRSTDEEP: usize = 16;
pub const P_NUMSHIPS: usize = 17;
pub const P_MINEXTENSION: usize = 18;
pub const P_FULLPERIOD: usize = 19;
pub const P_BOUNDARYSYM: usize = 20;
pub const P_DUMPINTERVAL: usize = 21;
pub const P_EVERYDEPTH: usize = 22;
pub const P_EARLYEXIT: usize = 23;
pub const NUM_PARAMS: usize = 24;

pub const SYM_UNDEF: i32 = 0;
pub const SYM_ASYM: i32 = 1;
pub const SYM_ODD: i32 = 2;
pub const SYM_EVEN: i32 = 3;
pub const SYM_GUTTER: i32 = 4;

pub const D_DISABLED: i32 = 0;
pub const D_OVERWRITE: i32 = 1;
pub const D_SEQUENTIAL: i32 = 2;

pub const DUMPRESET: i32 = 0;
pub const DUMPPENDING: i32 = 1;
pub const DUMPFAILURE: i32 = 2;
pub const DUMPSUCCESS: i32 = 3;

#[derive(Clone)]
pub struct Config {
    pub params: [i32; NUM_PARAMS],
    pub rule: String,
    pub base_rule: String,
    pub rule_table: [i32; 512],
    pub gutter_skew: i32,
    pub lookahead_depth: i32,
    pub table_mode: i32,
    pub use_factored: bool,
    pub lookahead_method: i32,
    pub use_split_lookahead: i32,
    pub lookahead_budget: i64,
    pub split_cache_bits: i32,
    pub dump_root: String,
    pub true_dump_root: String,
    pub dump_mode: i32,
    pub split_num: i32,
    pub load_file: String,
    pub load_dump_flag: bool,
    pub preview_flag: bool,
    pub init_rows: String,
    pub init_rows_flag: bool,
    pub flat_parents: bool,
    pub aborting: i32,
    pub sat: SatPruneOpts,
}

/// `--sat-prune` and its tuning options (lqfind's SAT pruning, linked from `csrc/lqprune.c`).
/// Negative values mean "keep the C default".
#[derive(Clone)]
pub struct SatPruneOpts {
    pub enabled: bool,
    pub horizon: i32,
    pub factor: i32,
    pub train_k: i64,
    pub train_conf: i64,
    pub solve_conf: i64,
    pub gate: f64,
    pub verbose: bool,
}

impl Default for SatPruneOpts {
    fn default() -> Self {
        Self {
            enabled: false,
            horizon: 0,
            factor: -1,
            train_k: -1,
            train_conf: -1,
            solve_conf: -1,
            gate: -1.0,
            verbose: false,
        }
    }
}

impl Config {
    pub fn new_defaults() -> Self {
        let mut params = [0i32; NUM_PARAMS];
        let ncpus = std::thread::available_parallelism()
            .map(std::num::NonZeroUsize::get)
            .unwrap_or(2) as i32;
        params[P_PERIOD] = 0;
        params[P_OFFSET] = 0;
        params[P_WIDTH] = 0;
        params[P_SYMMETRY] = SYM_UNDEF;
        params[P_REORDER] = 1;
        params[P_DUMPINTERVAL] = 1800;
        params[P_BASEBITS] = 4;
        params[P_QBITS] = QBITS;
        params[P_HASHBITS] = HASHBITS;
        params[P_NUMTHREADS] = if ncpus > 1 { ncpus - 1 } else { 1 };
        params[P_MINDEEP] = 3;
        params[P_CACHEMEM] = 0;
        params[P_MEMLIMIT] = -1;
        params[P_PRINTDEEP] = 1;
        params[P_LONGEST] = 1;
        params[P_FIRSTDEEP] = 0;
        params[P_NUMSHIPS] = 0;
        params[P_MINEXTENSION] = 0;
        params[P_FULLPERIOD] = 0;
        params[P_BOUNDARYSYM] = SYM_UNDEF;
        params[P_DUMPMODE] = D_OVERWRITE;
        params[P_EVERYDEPTH] = 0;
        params[P_EARLYEXIT] = 1;

        Self {
            params,
            rule: "B3/S23".to_string(),
            base_rule: String::new(),
            rule_table: [0; 512],
            gutter_skew: 0,
            lookahead_depth: 3,
            table_mode: 0,
            use_factored: false,
            lookahead_method: 0,
            use_split_lookahead: 0,
            lookahead_budget: LOOKAHEAD_BUDGET,
            split_cache_bits: SPLIT_CACHE_BITS,
            dump_root: "dump-@time-".to_string(),
            true_dump_root: String::new(),
            dump_mode: D_OVERWRITE,
            split_num: 0,
            load_file: String::new(),
            load_dump_flag: false,
            preview_flag: false,
            init_rows: String::new(),
            init_rows_flag: false,
            flat_parents: false,
            sat: SatPruneOpts::default(),
            aborting: 0,
        }
    }

    pub fn min_deep(&self) -> i32 {
        if self.params[P_MINDEEP] > 0 {
            self.params[P_MINDEEP]
        } else {
            3
        }
    }

    pub fn choose_table_mode(&mut self, width: usize) {
        // Auto-select factored tables at `W >= 9`, and also at `W = 8` when multi-threaded (avoids
        // `PairTableWriter` mutex contention and L3 thrashing across worker threads). At `W = 9`
        // factored is faster single-threaded too (1.1-1.5x steady state); at `W = 8` pair is faster
        // single-threaded. Exhaustive either way, but list order differs from per-pair tables, so
        // `-t 1` output at `W = 9` no longer matches C line for line.
        self.use_factored = self.table_mode == 2
            || (self.table_mode == 0
                && (width >= 9 || (width == 8 && self.params[P_NUMTHREADS] > 1)));
        if self.use_factored && width < 4 {
            if self.table_mode == 2 {
                eprintln!("Warning: factored tables need width >= 4; using per-pair tables.");
            }
            self.use_factored = false;
        }
        self.use_split_lookahead = match self.lookahead_method {
            1 => 0,
            2 => 1,
            3 => 2,
            _ => {
                let slow = self.params[P_PERIOD] >= 6 * self.params[P_OFFSET];
                i32::from(width >= SPLIT_AUTO_WIDTH || (slow && width >= SPLIT_AUTO_WIDTH_SLOW))
            }
        };
        if self.use_split_lookahead != 0 && width < 4 {
            self.use_split_lookahead = 0;
        }
    }

    pub fn opt_error(&mut self, msg: &str, opt: &str) {
        eprintln!("Error: {msg}{opt}");
        self.aborting = 1;
    }

    pub fn print_error(&mut self, msg: &str) {
        self.opt_error(msg, "");
    }
}

pub fn print_help() {
    let cache_mb = (288i64 << SPLIT_CACHE_BITS) >> 20;
    print!(
        concat!(
            "Usage:    ./qfind -v <velocity> -w <width> -s <symmetry> [options...]\n",
            "       or\n",
            "          ./qfind -l <file> [options...]\n",
            "\n",
            "qfind is a program that searches for orthogonal spaceships and waves in Life\n",
            "and related cellular automata.  Options are read left to right, with subsequent\n",
            "occurrences of the same option overwriting the previous value.\n",
            "\n",
            "Required (except when loading from a saved state):\n",
            "  -v, --velocity <velocity>     written in the form <translation>c/<period>\n",
            "  -w, --width <number>          logical width (full width depends on symmetry)\n",
            "  -s, --symmetry <(asymmetric|odd|even|gutter)>  spaceship symmetry type\n",
            "\n",
            "Search options:\n",
            "  -r, --rule <rule>             cellular automaton rule written in Hensel\n",
            "                                notation (Default: B3/S23)\n",
            "                                '~' is used to specify a list of forbidden\n",
            "                                conditions.  For example, -r B3~6c7/S23~8\n",
            "                                searches in B3/S23 for ships that never contain\n",
            "                                the B6c, B7, or S8 neighborhoods.\n",
            "  -t, --threads <number>        number of threads during deepening.  Default is\n",
            "                                one less than the number of available cores.\n",
            "  -f, --found <number>          maximum number of spaceships to output\n",
            "  -i, --increment <number>      minimum deepening increment (default: 3)\n",
            "  -g, --min-extension <number>  minimum length of saved extensions\n",
            "  -n, --first-depth <number>    depth of first deepening step\n",
            "      --fixed-depth <number>    deepen at every new depth by the given amount\n",
            "  -e, --extend <filename>       file containing the initial rows for a search.\n",
            "                                Use the Golly script get-rows.lua to easily\n",
            "                                generate the initial rows file.\n",
            "  (--enable-early-exit|--disable-early-exit)\n",
            "                                enable/disable early exit during deepening step\n",
            "                                when threads become idle (default: enabled)\n",
            "  --lookahead-depth <1|2|3>     how much of the lookahead test to apply\n",
            "                                (default: 3, the full test).  1 or 2 prune less\n",
            "                                but cost less per candidate.  The search stays\n",
            "                                exhaustive, though which variants of a ship get\n",
            "                                printed can differ (as with -i or -q).  Measured\n",
            "                                from 25% faster to 60% slower depending on the\n",
            "                                search.\n",
            "  --tables <auto|pair|factored> lookup table representation (default: auto =\n",
            "                                per-pair below width 9, factored from 9; also\n",
            "                                factored at width 8 with more than 1 thread).\n",
            "                                factored needs a few MB instead of about 1.5 GB\n",
            "                                at width 10 (about 7x more per extra width) and\n",
            "                                is faster from width 9; per-pair is faster below\n",
            "                                with 1 thread.  Exhaustive either way.\n",
            "  --lookahead-method <auto|cone|split|hybrid>\n",
            "                                how the full lookahead test is computed (default:\n",
            "                                auto = split from width 12, or from width 10\n",
            "                                at c/6 and slower; cone below).  All\n",
            "                                give the same answers, so the search is the same;\n",
            "                                only speed differs.  cone: whole rows (cost per\n",
            "                                test grows with width); split: low and high half\n",
            "                                rows joined on their 2 overlap bits (cost per test\n",
            "                                does not grow with width); hybrid: cone, switching\n",
            "                                to split when a test gets expensive.\n",
            "  --lookahead-budget <N>        hybrid: work units before switching to split\n",
            "                                (default: 256).\n",
            "  --split-cache-bits <N>        split and hybrid: 2^N cache entries per half,\n",
            "                                shared by all threads (default: {} = {} MB).\n",
            "                                Larger is faster at width 11 and above.\n",
            "\n",
            "SAT pruning (from lqfind by Rhombic):\n",
            "  --sat-prune                   before each node's depth-first search, unit\n",
            "                                propagation in a persistent per-thread SAT solver\n",
            "                                (the rows a horizon ahead, with what it learned\n",
            "                                from earlier nodes) tries to prove the node dead;\n",
            "                                dead nodes skip the search.  Exact.  Turns itself\n",
            "                                off for steps where it does not pay.  Gains on\n",
            "                                deep, slow searches; uses more memory.\n",
            "  --sat-horizon <N>             rows asked of the solver (default:\n",
            "                                --sat-prune-factor x (deepening amount + 1),\n",
            "                                rounded up to 16)\n",
            "  --sat-prune-factor <F>        see --sat-horizon (default: 2)\n",
            "  --sat-prune-solve <C>         conflict limit of a solve tried after propagation\n",
            "                                fails (default: 5000; 0 = never)\n",
            "  --sat-prune-train <K>         after a dead node whose search cost K times the\n",
            "                                average training solve, solve it so the solver\n",
            "                                learns why (default: 4; 0 = never)\n",
            "  --sat-prune-conflicts <C>     conflict limit of a training solve (default: 5000)\n",
            "  --sat-prune-gate <F>          test every node while the estimated saving exceeds\n",
            "                                F times the cost (default: 2; 0 = always)\n",
            "  --sat-prune-verbose           full per-step report (timings, calibration, gate\n",
            "                                decision) instead of one line per step\n",
            "\n",
            "Memory options:\n",
            "  -c, --cache-mem <number>      allocate N megabytes per thread for a lookahead\n",
            "                                cache (default: 0 = disabled).  The cache uses the\n",
            "                                original lookahead code; the uncached fast\n",
            "                                lookahead measured 0-36% faster at every speed\n",
            "                                tested, so caching is no longer on by default.\n",
            "  -m, --mem-limit <number>      limits lookup table memory to N megabytes\n",
            "  -q, --queue-bits <number>     set BFS queue size to 2^N nodes (default: {})\n",
            "  -h, --hash-bits <number>      set hash table size to 2^N nodes (default: {})\n",
            "                                Use -h 0 to disable duplicate elimination.\n",
            "  -b, --base-bits <number>      groups 2^N queue entries to an index node\n",
            "                                (default: 4)\n",
            "\n",
            "Save/load options:\n",
            "  -d, --dump-root <string>      dump filename prefix\n",
            "  -a, --dump-interval <number>  wait at least N seconds between dumps\n",
            "      --dump-mode <(overwrite|sequential|disabled)>\n",
            "                                set dump mode\n",
            "  -l, --load <filename>         load search state from the given dump file\n",
            "  -j, --split <number>          split loaded search state into at most N files\n",
            "  -p, --preview                 preview partial results from the loaded state\n",
            "\n",
            "Output options (enabled by default):\n",
            "  (--enable-subperiod|--disable-subperiod)    enable/disable printing of\n",
            "                                              subperiodic results\n",
            "  (--enable-deep-print|--disable-deep-print)  enable/disable printing ships\n",
            "                                              during deepening step\n",
            "  (--enable-longest|--disable-longest)        enable/disable printing longest\n",
            "                                              partial result at end of search\n",
            "\n",
            "Wave options:\n",
            "  -o, --boundary-sym <(disabled|odd|even|gutter)>  boundary symmetry type for\n",
            "                                                   wave searches\n",
            "\n",
            "Documentation options:\n",
            "  --help                        print usage instructions and exit\n",
            "\n",
            "Performance notes (this build; details in CHANGES.md):\n",
            "  Progress lines end with [elapsed time, memory in use (peak), table memory].\n",
            "  Lookup tables use a compact layout (about 40% less table memory).\n",
            "  For about 24% less table memory (and about 25% slower), recompile with\n",
            "  -DPACKLISTS.\n",
        ),
        SPLIT_CACHE_BITS, cache_mb, QBITS, HASHBITS,
    );
    #[cfg(target_os = "linux")]
    print!(concat!(
        "  Large tables are allocated in 2 MB-aligned blocks with transparent huge\n",
        "  pages requested; check /sys/kernel/mm/transparent_hugepage/enabled\n",
        "  (\"always\" or \"madvise\" lets this take effect).\n",
    ));
    print!(concat!(
        "  Lookahead caching is off by default at all speeds (it used to be on above\n",
        "  c/5): the per-level fast lookahead measured faster.  -c N turns it back on.\n",
        "  Compile with -DLA_VERIFY to cross-check the fast lookahead against the\n",
        "  original on every call (slow; aborts on any mismatch).\n",
        "\n",
        "Example search:\n",
        "    ./qfind -v c/5 -w 9 -s even -r B3/S23 -t 2\n\n",
        "  Searches Life (rule B3/S23) for c/5 orthogonal spaceships with even\n",
        "  bilateral symmetry and logical width 9 (full width 18) using two threads.\n\n",
    ));
}

fn is_c_space(b: u8) -> bool {
    matches!(b, b' ' | b'\t' | b'\n' | b'\r' | 0x0b | 0x0c)
}

/// Faithful C `sscanf` `%d` reader on byte slice.
fn scan_c_int(bytes: &[u8], pos: &mut usize) -> Option<i32> {
    let mut i = *pos;
    while i < bytes.len() && is_c_space(bytes[i]) {
        i += 1;
    }
    if i >= bytes.len() {
        return None;
    }
    let neg = if bytes[i] == b'-' {
        i += 1;
        true
    } else {
        if bytes[i] == b'+' {
            i += 1;
        }
        false
    };
    let start = i;
    let mut val: i64 = 0;
    while i < bytes.len() && bytes[i].is_ascii_digit() {
        val = val
            .wrapping_mul(10)
            .wrapping_add(i64::from(bytes[i] - b'0'));
        i += 1;
    }
    if i == start {
        return None;
    }
    *pos = i;
    let signed = if neg { val.wrapping_neg() } else { val };
    Some(signed as i32)
}

pub fn read_int(cfg: &mut Config, opt: &str, arg: &str) -> i32 {
    if arg.len() > 9 {
        eprintln!("Error: invalid argument {arg} in option {opt}.");
        cfg.aborting = 1;
        return 0;
    }
    let bytes = arg.as_bytes();
    let mut pos = 0;
    if let Some(v) = scan_c_int(bytes, &mut pos)
        && pos == bytes.len()
    {
        return v;
    }
    eprintln!("Error: invalid argument {arg} in option {opt}.");
    cfg.aborting = 1;
    0
}

pub fn parse_velocity(vel: &str, per: &mut i32, off: &mut i32) -> Result<(), &'static str> {
    *per = 1;
    *off = 1;
    if vel.len() > 11 {
        return Err("velocity string too long");
    }
    if vel == "c" {
        return Ok(());
    }
    let bytes = vel.as_bytes();

    // Try "c/%d%c%c"
    if bytes.starts_with(b"c/") {
        let mut pos = 2;
        if let Some(p) = scan_c_int(bytes, &mut pos) {
            *per = p;
            let b = bytes.get(pos).copied().unwrap_or(0);
            let c = bytes.get(pos + 1).copied().unwrap_or(0);
            if b == b'd' && c == 0 {
                return Err("diagonal spaceship searches are not supported.");
            } else if b == 0 || (b == b'o' && c == 0) {
                return Ok(());
            } else {
                return Err("illegal characters after velocity");
            }
        }
    }

    // Try "%dc/%d%c%c"
    {
        let mut pos = 0;
        if let Some(o) = scan_c_int(bytes, &mut pos) {
            *off = o;
            if bytes.get(pos..pos + 2) == Some(b"c/") {
                pos += 2;
                if let Some(p) = scan_c_int(bytes, &mut pos) {
                    *per = p;
                    let b = bytes.get(pos).copied().unwrap_or(0);
                    let c = bytes.get(pos + 1).copied().unwrap_or(0);
                    if *off == 0 {
                        return Err("oscillator searches are not supported.");
                    } else if b == b'd' && c == 0 {
                        return Err("diagonal spaceship searches are not supported.");
                    } else if *off < 0 {
                        return Err("offset must be positive.");
                    } else if b == 0 || (b == b'o' && c == 0) {
                        return Ok(());
                    } else {
                        return Err("illegal characters after velocity");
                    }
                }
            }
        }
    }

    // Try "(%d,%d)c/%d%c"
    if bytes.first() == Some(&b'(') {
        let mut pos = 1;
        if let Some(o) = scan_c_int(bytes, &mut pos) {
            *off = o;
            if bytes.get(pos) == Some(&b',') {
                pos += 1;
                if let Some(xoff) = scan_c_int(bytes, &mut pos)
                    && bytes.get(pos..pos + 3) == Some(b")c/")
                {
                    pos += 3;
                    if let Some(p) = scan_c_int(bytes, &mut pos) {
                        *per = p;
                        let c = bytes.get(pos).copied().unwrap_or(0);
                        if c != 0 && c != b'o' {
                            return Err("illegal characters after velocity");
                        } else if xoff != 0 {
                            if *off == 0 {
                                *off = xoff;
                                return if *off < 0 {
                                    Err("offset must be positive.")
                                } else {
                                    Ok(())
                                };
                            } else if xoff == *off || -xoff == *off {
                                return Err("diagonal spaceship searches are not supported.");
                            } else {
                                return Err("oblique spaceship searches are not supported.");
                            }
                        } else if *off == 0 {
                            return Err("oscillator searches are not supported.");
                        } else if *off < 0 {
                            return Err("offset must be positive.");
                        } else {
                            return Ok(());
                        }
                    }
                }
            }
        }
    }

    Err("Unable to read offset and period.")
}

#[derive(Copy, Clone)]
enum OptCode {
    Short(u8),
    Help,
    EnableSubperiod,
    DisableSubperiod,
    EnableDeepPrint,
    DisableDeepPrint,
    EnableLongest,
    DisableLongest,
    DumpMode,
    FixedDepth,
    EnableEarlyExit,
    DisableEarlyExit,
    LookaheadDepth,
    Tables,
    LookaheadMethod,
    LookaheadBudget,
    SplitCacheBits,
    FlatParents,
    SatPrune,
    SatHorizon,
    SatPruneFactor,
    SatPruneTrain,
    SatPruneConflicts,
    SatPruneSolve,
    SatPruneGate,
    SatPruneVerbose,
    MissingArg,
    Unknown,
}

fn lookup_long_opt(name: &str) -> Option<(OptCode, bool)> {
    let entry = match name {
        "help" => (OptCode::Help, false),
        "rule" => (OptCode::Short(b'r'), true),
        "width" => (OptCode::Short(b'w'), true),
        "symmetry" => (OptCode::Short(b's'), true),
        "boundary-sym" | "boundary-symmetry" => (OptCode::Short(b'o'), true),
        "mem-limit" | "memory-limit" => (OptCode::Short(b'm'), true),
        "cache-mem" | "cache-memory" => (OptCode::Short(b'c'), true),
        "first-depth" => (OptCode::Short(b'n'), true),
        "increment" => (OptCode::Short(b'i'), true),
        "queue-bits" => (OptCode::Short(b'q'), true),
        "hash-bits" => (OptCode::Short(b'h'), true),
        "base-bits" => (OptCode::Short(b'b'), true),
        "threads" => (OptCode::Short(b't'), true),
        "found" => (OptCode::Short(b'f'), true),
        "min-extension" | "minimum-extension" => (OptCode::Short(b'g'), true),
        "extend" => (OptCode::Short(b'e'), true),
        "dump-root" => (OptCode::Short(b'd'), true),
        "load" => (OptCode::Short(b'l'), true),
        "split" => (OptCode::Short(b'j'), true),
        "dump-interval" | "dump-int" => (OptCode::Short(b'a'), true),
        "preview" => (OptCode::Short(b'p'), false),
        "velocity" => (OptCode::Short(b'v'), true),
        "enable-subperiod" | "enable-subperiodic" => (OptCode::EnableSubperiod, false),
        "disable-subperiod" | "disable-subperiodic" => (OptCode::DisableSubperiod, false),
        "enable-deep-print" => (OptCode::EnableDeepPrint, false),
        "disable-deep-print" => (OptCode::DisableDeepPrint, false),
        "enable-longest" => (OptCode::EnableLongest, false),
        "disable-longest" => (OptCode::DisableLongest, false),
        "dump-mode" => (OptCode::DumpMode, true),
        "fixed-depth" => (OptCode::FixedDepth, true),
        "enable-early-exit" => (OptCode::EnableEarlyExit, false),
        "disable-early-exit" => (OptCode::DisableEarlyExit, false),
        "lookahead-depth" => (OptCode::LookaheadDepth, true),
        "tables" => (OptCode::Tables, true),
        "lookahead-method" => (OptCode::LookaheadMethod, true),
        "lookahead-budget" => (OptCode::LookaheadBudget, true),
        "split-cache-bits" => (OptCode::SplitCacheBits, true),
        "flat-parents" => (OptCode::FlatParents, false),
        "sat-prune" => (OptCode::SatPrune, false),
        "sat-horizon" => (OptCode::SatHorizon, true),
        "sat-prune-factor" => (OptCode::SatPruneFactor, true),
        "sat-prune-train" => (OptCode::SatPruneTrain, true),
        "sat-prune-conflicts" => (OptCode::SatPruneConflicts, true),
        "sat-prune-solve" => (OptCode::SatPruneSolve, true),
        "sat-prune-gate" => (OptCode::SatPruneGate, true),
        "sat-prune-verbose" => (OptCode::SatPruneVerbose, false),
        _ => return None,
    };
    Some(entry)
}

fn short_opt_info(c: u8) -> Option<bool> {
    // Returns Some(has_arg) if `c` is a recognized short option.
    let lower = c.to_ascii_lowercase();
    match lower {
        b'p' => Some(false),
        b'a' | b'b' | b'c' | b'd' | b'e' | b'f' | b'g' | b'h' | b'i' | b'j' | b'l' | b'm'
        | b'n' | b'o' | b'q' | b'r' | b's' | b't' | b'v' | b'w' => Some(true),
        _ => None,
    }
}

/// Returns `Ok(true)` if `--help` / no-args already printed help and exited cleanly.
/// Returns `Err(exit_code)` on immediate fatal error (such as `loadParams` failing).
pub fn parse_options(cfg: &mut Config, args: &[String]) -> Result<bool, u8> {
    if args.is_empty() {
        println!();
        print_help();
        return Ok(true);
    }
    print!("Input:");
    for a in args {
        print!(" {a}");
    }
    println!("\n");

    let mut idx = 0usize;
    while idx < args.len() {
        let opt_name = &args[idx];
        let mut opt_arg: Option<&str> = None;
        let bytes = opt_name.as_bytes();

        let code = if bytes.first() == Some(&b'-') {
            if bytes.len() == 1 {
                OptCode::Unknown
            } else if bytes[1] != b'-' && bytes.len() == 2 {
                if let Some(has_arg) = short_opt_info(bytes[1]) {
                    if has_arg {
                        if idx + 1 >= args.len() {
                            OptCode::MissingArg
                        } else {
                            idx += 1;
                            opt_arg = Some(&args[idx]);
                            OptCode::Short(bytes[1].to_ascii_lowercase())
                        }
                    } else {
                        OptCode::Short(bytes[1].to_ascii_lowercase())
                    }
                } else {
                    OptCode::Unknown
                }
            } else if bytes[1] == b'-' {
                if let Some((code, has_arg)) = lookup_long_opt(&opt_name[2..]) {
                    if has_arg {
                        if idx + 1 >= args.len() {
                            OptCode::MissingArg
                        } else {
                            idx += 1;
                            opt_arg = Some(&args[idx]);
                            code
                        }
                    } else {
                        code
                    }
                } else {
                    OptCode::Unknown
                }
            } else {
                OptCode::Unknown
            }
        } else {
            OptCode::Unknown
        };
        idx += 1;

        match code {
            OptCode::Short(b'r') => {
                let arg = opt_arg.unwrap_or("");
                cfg.rule = arg.to_string();
                if cfg.rule.len() > 150 {
                    cfg.print_error(
                        "rule string exceeds maximum allowed length (150).\n       You must write the rule more efficiently.\n",
                    );
                }
            }
            OptCode::Short(b'v') => {
                let arg = opt_arg.unwrap_or("");
                let mut per = 0;
                let mut off = 0;
                if let Err(vel_err) = parse_velocity(arg, &mut per, &mut off) {
                    cfg.opt_error("invalid velocity ", arg);
                    eprintln!("       {vel_err}");
                    per = 2;
                    off = 1;
                }
                if per <= 0 {
                    cfg.opt_error("invalid velocity ", arg);
                    eprintln!("       Period must be positive");
                    per = 2;
                    off = 1;
                }
                cfg.params[P_PERIOD] = per;
                cfg.params[P_OFFSET] = off;
            }
            OptCode::EnableSubperiod => cfg.params[P_FULLPERIOD] = 0,
            OptCode::DisableSubperiod => cfg.params[P_FULLPERIOD] = 1,
            OptCode::Short(b'w') => {
                let arg = opt_arg.unwrap_or("");
                let w = read_int(cfg, opt_name, arg);
                if w <= 0 {
                    cfg.print_error("width must be positive");
                    cfg.params[P_WIDTH] = 1;
                } else {
                    cfg.params[P_WIDTH] = w;
                }
            }
            OptCode::Short(b's') => {
                let arg = opt_arg.unwrap_or("");
                match arg.as_bytes().first().copied().unwrap_or(0) {
                    b'a' | b'A' => cfg.params[P_SYMMETRY] = SYM_ASYM,
                    b'o' | b'O' => cfg.params[P_SYMMETRY] = SYM_ODD,
                    b'e' | b'E' => cfg.params[P_SYMMETRY] = SYM_EVEN,
                    b'g' | b'G' => cfg.params[P_SYMMETRY] = SYM_GUTTER,
                    _ => cfg.opt_error("unrecognized symmetry type ", arg),
                }
            }
            OptCode::Short(b'o') => {
                let arg = opt_arg.unwrap_or("");
                match arg.as_bytes().first().copied().unwrap_or(0) {
                    b'a' | b'A' => cfg.params[P_BOUNDARYSYM] = SYM_ASYM,
                    b'o' | b'O' => cfg.params[P_BOUNDARYSYM] = SYM_ODD,
                    b'e' | b'E' => cfg.params[P_BOUNDARYSYM] = SYM_EVEN,
                    b'g' | b'G' => cfg.params[P_BOUNDARYSYM] = SYM_GUTTER,
                    b'd' | b'D' => cfg.params[P_BOUNDARYSYM] = SYM_UNDEF,
                    _ => cfg.opt_error("unrecognized symmetry type ", arg),
                }
            }
            OptCode::Short(b'm') => {
                cfg.params[P_MEMLIMIT] = read_int(cfg, opt_name, opt_arg.unwrap_or(""));
            }
            OptCode::Short(b'n') => {
                cfg.params[P_FIRSTDEEP] = read_int(cfg, opt_name, opt_arg.unwrap_or(""));
                if cfg.params[P_FIRSTDEEP] <= 0 {
                    cfg.print_error("first depth must be positive.");
                }
            }
            OptCode::Short(b'c') => {
                cfg.params[P_CACHEMEM] = read_int(cfg, opt_name, opt_arg.unwrap_or(""));
            }
            OptCode::Short(b'i') => {
                cfg.params[P_MINDEEP] = read_int(cfg, opt_name, opt_arg.unwrap_or(""));
            }
            OptCode::Short(b'q') => {
                cfg.params[P_QBITS] = read_int(cfg, opt_name, opt_arg.unwrap_or(""));
            }
            OptCode::Short(b'h') => {
                cfg.params[P_HASHBITS] = read_int(cfg, opt_name, opt_arg.unwrap_or(""));
            }
            OptCode::Short(b'b') => {
                cfg.params[P_BASEBITS] = read_int(cfg, opt_name, opt_arg.unwrap_or(""));
            }
            OptCode::Short(b't') => {
                cfg.params[P_NUMTHREADS] = read_int(cfg, opt_name, opt_arg.unwrap_or(""));
            }
            OptCode::Short(b'f') => {
                cfg.params[P_NUMSHIPS] = read_int(cfg, opt_name, opt_arg.unwrap_or(""));
            }
            OptCode::Short(b'g') => {
                cfg.params[P_MINEXTENSION] = read_int(cfg, opt_name, opt_arg.unwrap_or(""));
            }
            OptCode::Short(b'p') => {
                cfg.preview_flag = true;
            }
            OptCode::Short(b'd') => {
                let arg = opt_arg.unwrap_or("");
                cfg.dump_root = arg.to_string();
                if cfg.dump_root.len() > MAXDUMPROOT {
                    cfg.print_error("dump root exceeds maximum allowed length (50)");
                }
            }
            OptCode::Short(b'j') => {
                cfg.split_num = read_int(cfg, opt_name, opt_arg.unwrap_or("")).max(0);
            }
            OptCode::Short(b'e') => {
                cfg.init_rows = opt_arg.unwrap_or("").to_string();
                cfg.init_rows_flag = true;
            }
            OptCode::Short(b'l') => {
                cfg.load_file = opt_arg.unwrap_or("").to_string();
                cfg.load_dump_flag = true;
                load_params(cfg)?;
            }
            OptCode::Short(b'a') => {
                cfg.params[P_DUMPINTERVAL] = read_int(cfg, opt_name, opt_arg.unwrap_or(""));
                if cfg.params[P_DUMPINTERVAL] < 0 {
                    cfg.print_error("dump interval must be nonnegative");
                }
            }
            OptCode::EnableDeepPrint => cfg.params[P_PRINTDEEP] = 1,
            OptCode::DisableDeepPrint => cfg.params[P_PRINTDEEP] = 0,
            OptCode::EnableLongest => cfg.params[P_LONGEST] = 1,
            OptCode::DisableLongest => cfg.params[P_LONGEST] = 0,
            OptCode::DumpMode => {
                let arg = opt_arg.unwrap_or("");
                match arg.as_bytes().first().copied().unwrap_or(0) {
                    b'o' | b'O' => cfg.params[P_DUMPMODE] = D_OVERWRITE,
                    b's' | b'S' => cfg.params[P_DUMPMODE] = D_SEQUENTIAL,
                    b'd' | b'D' => cfg.params[P_DUMPMODE] = D_DISABLED,
                    _ => cfg.opt_error("unrecognized dump mode ", arg),
                }
            }
            OptCode::FixedDepth => {
                cfg.params[P_EVERYDEPTH] = 1;
                cfg.params[P_MINDEEP] = 1;
                cfg.params[P_FIRSTDEEP] = read_int(cfg, opt_name, opt_arg.unwrap_or(""));
                if cfg.params[P_FIRSTDEEP] <= 0 {
                    cfg.print_error("fixed depth must be positive.");
                }
            }
            OptCode::EnableEarlyExit => cfg.params[P_EARLYEXIT] = 1,
            OptCode::DisableEarlyExit => cfg.params[P_EARLYEXIT] = 0,
            OptCode::Tables => {
                let arg = opt_arg.unwrap_or("");
                match arg.as_bytes().first().copied().unwrap_or(0) {
                    b'a' => cfg.table_mode = 0,
                    b'p' => cfg.table_mode = 1,
                    b'f' => cfg.table_mode = 2,
                    _ => cfg.opt_error("unrecognized table mode ", arg),
                }
            }
            OptCode::LookaheadBudget => {
                cfg.lookahead_budget = i64::from(read_int(cfg, opt_name, opt_arg.unwrap_or("")));
                if cfg.lookahead_budget < 0 {
                    cfg.print_error("lookahead budget must be nonnegative.");
                }
            }
            OptCode::SplitCacheBits => {
                cfg.split_cache_bits = read_int(cfg, opt_name, opt_arg.unwrap_or(""));
                if cfg.split_cache_bits < 8 || cfg.split_cache_bits > 30 {
                    cfg.print_error("split cache bits must be between 8 and 30.");
                }
            }
            OptCode::FlatParents => {
                cfg.flat_parents = true;
            }
            OptCode::SatPrune => cfg.sat.enabled = true,
            OptCode::SatHorizon => {
                cfg.sat.horizon = read_int(cfg, opt_name, opt_arg.unwrap_or(""));
                if cfg.sat.horizon < 1 || cfg.sat.horizon > 1000 {
                    cfg.print_error("SAT horizon must be between 1 and 1000.");
                }
            }
            OptCode::SatPruneFactor => {
                cfg.sat.factor = read_int(cfg, opt_name, opt_arg.unwrap_or(""));
                if cfg.sat.factor < 1 {
                    cfg.print_error("--sat-prune-factor must be positive.");
                }
            }
            OptCode::SatPruneTrain => {
                cfg.sat.train_k = i64::from(read_int(cfg, opt_name, opt_arg.unwrap_or("")).max(0));
            }
            OptCode::SatPruneConflicts => {
                cfg.sat.train_conf =
                    i64::from(read_int(cfg, opt_name, opt_arg.unwrap_or("")).max(1));
            }
            OptCode::SatPruneSolve => {
                cfg.sat.solve_conf =
                    i64::from(read_int(cfg, opt_name, opt_arg.unwrap_or("")).max(0));
            }
            OptCode::SatPruneVerbose => cfg.sat.verbose = true,
            OptCode::SatPruneGate => {
                let arg = opt_arg.unwrap_or("");
                match arg.trim().parse::<f64>() {
                    Ok(v) if v >= 0.0 => cfg.sat.gate = v,
                    _ => cfg.opt_error("invalid --sat-prune-gate value ", arg),
                }
            }
            OptCode::LookaheadMethod => {
                let arg = opt_arg.unwrap_or("");
                match arg.as_bytes().first().copied().unwrap_or(0) {
                    b'a' => cfg.lookahead_method = 0,
                    b'c' => cfg.lookahead_method = 1,
                    b's' => cfg.lookahead_method = 2,
                    b'h' => cfg.lookahead_method = 3,
                    _ => cfg.opt_error("unrecognized lookahead method ", arg),
                }
            }
            OptCode::LookaheadDepth => {
                cfg.lookahead_depth = read_int(cfg, opt_name, opt_arg.unwrap_or(""));
                if cfg.lookahead_depth < 1 || cfg.lookahead_depth > 3 {
                    cfg.print_error("lookahead depth must be 1, 2 or 3.");
                }
            }
            OptCode::Help => {
                print_help();
                return Ok(true);
            }
            OptCode::MissingArg => cfg.opt_error("missing argument for option ", opt_name),
            OptCode::Unknown => cfg.opt_error("unrecognized option ", opt_name),
            OptCode::Short(_) => cfg.print_error("option parser failed"),
        }
    }
    Ok(false)
}

pub fn check_params(cfg: &mut Config) {
    let rule_copy = cfg.rule.clone();
    match parse_rule(&rule_copy, &mut cfg.rule_table) {
        Err(rule_err) => {
            cfg.opt_error("failed to parse rule ", &rule_copy);
            eprintln!("       {rule_err}");
        }
        Ok(()) => {
            check_rule(&cfg.params, &cfg.rule_table, &mut cfg.aborting);
        }
    }

    if cfg.params[P_SYMMETRY] == SYM_GUTTER || cfg.params[P_BOUNDARYSYM] == SYM_GUTTER {
        check_gutter(&cfg.rule_table, &mut cfg.gutter_skew, &mut cfg.aborting);
    }

    if cfg.params[P_PERIOD] > MAXPERIOD as i32 {
        cfg.print_error("maximum allowed period (30) exceeded.");
    }
    if cfg.params[P_OFFSET] > cfg.params[P_PERIOD] && cfg.params[P_PERIOD] > 0 {
        cfg.print_error("translation cannot exceed period.");
    }
    if cfg.params[P_OFFSET] == cfg.params[P_PERIOD] && cfg.params[P_PERIOD] > 0 {
        cfg.print_error("photon searches are not supported.");
    }
    if cfg.params[P_PERIOD] == 0 {
        cfg.print_error("you must specify a velocity (-v).");
    }
    if cfg.params[P_WIDTH] == 0 {
        cfg.print_error("you must specify a width (-w).");
    }
    if cfg.params[P_SYMMETRY] == SYM_UNDEF {
        cfg.print_error("you must specify a symmetry type (-s).");
    }
    if cfg.params[P_BOUNDARYSYM] == SYM_ASYM {
        cfg.print_error("asymmetric wave searching is not supported.");
    }
    if cfg.preview_flag && !cfg.load_dump_flag {
        cfg.print_error(
            "the search state must be loaded from a file to preview partial results.\n",
        );
    }
    if cfg.init_rows_flag && cfg.load_dump_flag {
        cfg.print_error(
            "initial rows file cannot be used when the search state is loaded from a\n       saved state.",
        );
    }
    if cfg.params[P_WIDTH] > MAXWIDTH as i32 {
        cfg.print_error("maximum allowed width (14) exceeded.");
    }
    if cfg.params[P_NUMTHREADS] <= 0 {
        cfg.print_error("number of threads (-t) must be positive.");
    }
    if cfg.params[P_QBITS] < 4 {
        cfg.print_error("queue bits (-q) must be at least 4.");
    }
    if cfg.params[P_MINDEEP] > 10000 || cfg.params[P_FIRSTDEEP] > 10000 {
        cfg.print_error("deepening amounts (-i, -n, --fixed-depth) must not exceed 10000.");
    }
    if cfg.params[P_BASEBITS] <= 0 {
        cfg.print_error("base bits (-b) must be positive.");
    }
    if cfg.params[P_BASEBITS] >= cfg.params[P_QBITS] {
        cfg.print_error("base bits (-b) must be less than queue bits (-q).");
    }
    if cfg.params[P_HASHBITS] < 0 {
        cfg.print_error("hash bits (-h) must be nonnegative.");
    }

    // Warnings
    if 2 * cfg.params[P_OFFSET] > cfg.params[P_PERIOD] && cfg.params[P_PERIOD] > 0 {
        eprintln!("Warning: searches for speeds exceeding c/2 may not work correctly.");
    }
    if cfg.params[P_CACHEMEM] > 0 {
        eprintln!(
            "Note: lookahead caching (-c) uses the original lookahead, which measured\n      slower than the uncached fast lookahead.  Use -c 0 to disable it."
        );
        if cfg.lookahead_depth != 3 {
            eprintln!("Warning: --lookahead-depth is ignored while lookahead caching is enabled.");
        }
    }
    if cfg.params[P_SYMMETRY] == SYM_ASYM && cfg.params[P_BOUNDARYSYM] != SYM_UNDEF {
        eprintln!("Warning: the wave symmetry settings are equivalent to a spaceship search.");
        cfg.params[P_SYMMETRY] = cfg.params[P_BOUNDARYSYM];
        cfg.params[P_BOUNDARYSYM] = SYM_UNDEF;
    }
    if cfg.params[P_QBITS] > 31 && cfg.aborting == 0 {
        eprintln!("Warning: queue bits (-q) reduced to 31.");
        cfg.params[P_QBITS] = 31;
        if cfg.params[P_BASEBITS] >= cfg.params[P_QBITS] {
            eprintln!("Warning: base bits (-b) reduced to 30.");
            cfg.params[P_BASEBITS] = 30;
        }
    }
    if cfg.params[P_HASHBITS] > 31 && cfg.aborting == 0 {
        eprintln!("Warning: hash bits (-h) reduced to 31.");
        cfg.params[P_HASHBITS] = 31;
    }
}

pub fn echo_params(cfg: &Config, period: usize, offset: usize, last_deep: i32, cur_depth: i64) {
    use std::fmt::Write as _;
    use std::io::Write as _;
    let mut out = String::with_capacity(512);
    let _ = writeln!(out);
    let _ = writeln!(out, "Rule: {}", cfg.rule);
    out.push_str("speed: ");
    if cfg.params[P_OFFSET] != 1 {
        let _ = write!(out, "{}", cfg.params[P_OFFSET]);
    }
    let _ = writeln!(out, "c/{}", cfg.params[P_PERIOD]);
    let _ = writeln!(out, "Width: {}", cfg.params[P_WIDTH]);
    match cfg.params[P_SYMMETRY] {
        SYM_ASYM => out.push_str("Symmetry: asymmetric\n"),
        SYM_ODD => out.push_str("Symmetry: odd\n"),
        SYM_EVEN => out.push_str("Symmetry: even\n"),
        SYM_GUTTER => out.push_str("Symmetry: gutter\n"),
        _ => {}
    }
    if cfg.params[P_BOUNDARYSYM] != SYM_UNDEF {
        out.push_str("Wave search enabled\nBoundary symmetry: ");
        match cfg.params[P_BOUNDARYSYM] {
            SYM_ODD => out.push_str("odd\n"),
            SYM_EVEN => out.push_str("even\n"),
            SYM_GUTTER => out.push_str("gutter\n"),
            _ => {}
        }
    }
    if cfg.params[P_FULLPERIOD] != 0 && gcd(period as i32, offset as i32) > 1 {
        out.push_str("Suppress subperiodic results\n");
    }
    if cfg.params[P_DUMPMODE] != D_DISABLED {
        let _ = writeln!(
            out,
            "Dump interval: {} second{}",
            cfg.params[P_DUMPINTERVAL],
            if cfg.params[P_DUMPINTERVAL] == 1 {
                ""
            } else {
                "s"
            }
        );
        let _ = writeln!(
            out,
            "Dump mode: {}",
            if cfg.params[P_DUMPMODE] == D_OVERWRITE {
                "overwrite"
            } else {
                "sequential"
            }
        );
    } else {
        out.push_str("Dump disabled\n");
    }
    let _ = writeln!(out, "Queue size: 2^{}", cfg.params[P_QBITS]);
    let _ = writeln!(out, "Hash table size: 2^{}", cfg.params[P_HASHBITS]);
    if cfg.params[P_EVERYDEPTH] != 0 {
        let amt = if cfg.params[P_FIRSTDEEP] != 0 {
            i64::from(cfg.params[P_FIRSTDEEP])
        } else {
            i64::from(last_deep) - cur_depth
        };
        let _ = writeln!(out, "Fixed deepening amount: {amt}");
    } else {
        let _ = writeln!(out, "Minimum deepening increment: {}", cfg.min_deep());
    }
    if cfg.params[P_PRINTDEEP] == 0 {
        out.push_str("Output disabled while deepening\n");
    }
    if cfg.params[P_CACHEMEM] != 0 {
        let _ = writeln!(
            out,
            "Cache memory per thread: {} megabytes",
            cfg.params[P_CACHEMEM]
        );
    } else {
        out.push_str("Lookahead caching disabled\n");
    }
    if cfg.params[P_MEMLIMIT] >= 0 {
        let _ = writeln!(out, "Memory limit: {} megabytes", cfg.params[P_MEMLIMIT]);
    }
    let _ = writeln!(out, "Number of threads: {}", cfg.params[P_NUMTHREADS]);
    if cfg.params[P_MINEXTENSION] != 0 {
        let _ = writeln!(
            out,
            "Save depth-first extensions of length at least {}",
            cfg.params[P_MINEXTENSION]
        );
    }
    if cfg.params[P_LONGEST] == 0 {
        out.push_str("Printing of longest partial result disabled\n");
    }
    if cfg.lookahead_depth != 3 {
        let _ = writeln!(out, "Lookahead depth: {}", cfg.lookahead_depth);
    }
    let _ = writeln!(
        out,
        "Lookup tables: {}",
        if cfg.use_factored {
            "factored (two global half-tables)"
        } else {
            "one per row pair"
        }
    );
    if cfg.lookahead_depth == 3 {
        let method = match cfg.use_split_lookahead {
            1 => "split (half-row cones)",
            2 => "hybrid (cone, split when expensive)",
            _ => "cone (full rows)",
        };
        let _ = writeln!(out, "Lookahead method: {method}");
    }
    if cfg.lookahead_depth == 3 && cfg.use_split_lookahead != 0 {
        let _ = writeln!(
            out,
            "Split lookahead cache: {} MB, shared by all threads (--split-cache-bits {})",
            (288i64 << cfg.split_cache_bits) >> 20,
            cfg.split_cache_bits
        );
    }
    out.push('\n');
    let _ = std::io::stdout().lock().write_all(out.as_bytes());
}
