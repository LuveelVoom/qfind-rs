//! Glue from the front door to `qfind-pure-rs` and the pure-Rust `qfind` engine.

use std::ffi::OsString;
use std::process::ExitCode;

#[path = "../qfind/mod.rs"]
mod qfind;

pub fn run_raw() -> ExitCode {
    // Read raw argv[1..] directly so leading `--` is passed straight to qfind's parser
    // (matching C `my_getopt`).
    let args: Vec<OsString> = std::env::args_os().skip(1).collect();
    qfind::run(&args)
}
