//! Glue from the front door to `qfind-pure-rs` and the pure-Rust `qfind` engine.

use std::ffi::OsString;
use std::process::ExitCode;

use clap::ArgMatches;

#[path = "../qfind/mod.rs"]
mod qfind;

pub fn run(_command: &str, _matches: &ArgMatches) -> ExitCode {
    // Read raw argv[1..] directly so clap never strips a leading `--` (which qfind treats as an
    // unrecognized option, matching C `my_getopt`).
    let args: Vec<OsString> = std::env::args_os().skip(1).collect();
    qfind::run(&args)
}
