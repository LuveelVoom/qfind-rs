//! Written by `rust-anything app lift`: every command is answered in Rust.

use std::process::ExitCode;

mod qfind_pure;

pub fn run_root() -> ExitCode {
    qfind_pure::run_raw()
}
