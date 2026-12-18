// Compiles csrc/lqprune.c (lqfind's --sat-prune, by Rhombic) into a static library.
use std::env;
use std::path::PathBuf;
use std::process::Command;

fn main() {
    println!("cargo:rerun-if-changed=csrc/lqprune.c");
    println!("cargo:rerun-if-changed=csrc/lq_body.inc");
    println!("cargo:rerun-if-env-changed=CC");
    let out = PathBuf::from(env::var("OUT_DIR").expect("OUT_DIR"));
    let cc = env::var("CC").unwrap_or_else(|_| "cc".to_string());
    let obj = out.join("lqprune.o");
    let ok = Command::new(&cc)
        .args(["-std=c11", "-O3", "-fPIC", "-c", "csrc/lqprune.c", "-o"])
        .arg(&obj)
        .status()
        .expect("running the C compiler")
        .success();
    assert!(ok, "compiling csrc/lqprune.c failed");
    let lib = out.join("liblqprune.a");
    let _ = std::fs::remove_file(&lib);
    let ok = Command::new("ar")
        .arg("crs")
        .arg(&lib)
        .arg(&obj)
        .status()
        .expect("running ar")
        .success();
    assert!(ok, "ar failed");
    println!("cargo:rustc-link-search=native={}", out.display());
    println!("cargo:rustc-link-lib=static=lqprune");
}
