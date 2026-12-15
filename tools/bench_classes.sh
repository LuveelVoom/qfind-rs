#!/usr/bin/env bash
# Interleaved 4-class benchmark & perf stat harness comparing current/qfind.c (-DINNER_SPLIT)
# against rust/app/target/release/qfind across search priority classes (a)-(d).
#
# Usage:
#   ./tools/bench_classes.sh [--rounds N] [--class a|b|c|d|all] [--long] [--perf]
#                            [--c-bin PATH] [--rust-bin PATH]
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
C_BIN="$ROOT/qfind"
RUST_BIN="$ROOT/rust/app/target/release/qfind"
ROUNDS=5
CLASS_FILTER="all"
USE_PERF=0
USE_LONG=0

while [ $# -gt 0 ]; do
  case "$1" in
    --rounds) ROUNDS="$2"; shift 2 ;;
    --class) CLASS_FILTER="$2"; shift 2 ;;
    --long) USE_LONG=1; shift ;;
    --perf) USE_PERF=1; shift ;;
    --c-bin) C_BIN="$2"; shift 2 ;;
    --rust-bin) RUST_BIN="$2"; shift 2 ;;
    -h|--help)
      sed -n '2,8p' "$0"
      exit 0
      ;;
    *)
      echo "Unknown argument: $1" >&2
      exit 2
      ;;
  esac
done

if [ ! -x "$C_BIN" ] || [ "$ROOT/current/qfind.c" -nt "$C_BIN" ] || [ "$ROOT/current/common.h" -nt "$C_BIN" ]; then
  echo "Building C reference binary: $C_BIN"
  gcc -std=c11 -fopenmp -march=native -O3 -DINNER_SPLIT -o "$C_BIN" "$ROOT/current/qfind.c"
fi

if [ ! -x "$RUST_BIN" ]; then
  echo "Rust binary not found at $RUST_BIN; build with: cargo build --release --manifest-path rust/app/Cargo.toml" >&2
  exit 1
fi

exec python3 - "$C_BIN" "$RUST_BIN" "$ROUNDS" "$CLASS_FILTER" "$USE_PERF" "$USE_LONG" <<'PYEOF'
import math
import os
import re
import shutil
import statistics
import subprocess
import sys
import time

c_bin, rust_bin, rounds_s, class_filter, use_perf_s, use_long_s = sys.argv[1:7]
rounds = int(rounds_s)
use_long = int(use_long_s) != 0
use_perf = int(use_perf_s) != 0 and shutil.which("perf") is not None
if int(use_perf_s) != 0 and not use_perf:
    print("Note: `perf` not found on PATH; running wall-time + RSS benchmarks without hardware counters.", file=sys.stderr)

# (class_id, name, args_str, stop_after_deepenings)
# stop_after_deepenings == 0 means run to completion and verify ship count / max depth.
SHORT_CASES = [
    # Class (a): Low speed (< c/6), high width (w = 10-14)
    ("a", "a_c7_w10_fac", "-r B3/S23 -v c/7 -w 10 -s odd -t 4 -q 10 -h 10", 4),
    ("a", "a_c7_w11_fac", "-r B3/S23 -v c/7 -w 11 -s even -t 4 -q 10 -h 10", 2),
    ("a", "a_c7_w12_spl", "-r B3/S23 -v c/7 -w 12 -s even -t 4 -q 10 -h 10", 3),
    ("a", "a_c8_w10_fac", "-r B3/S23 -v c/8 -w 10 -s even -t 4 -q 10 -h 10", 4),
    ("a", "a_c8_w12_spl", "-r B3/S23 -v c/8 -w 12 -s even -t 4 -q 10 -h 10", 3),
    # Class (b): High speed (>= c/6), low width (w = 5-8)
    ("b", "b_c2_w7_odd_t1", "-r B3/S23 -v c/2 -w 7 -s odd -f 1 -t 1", 0),
    ("b", "b_c3_w6_even_t1", "-r B3/S23 -v c/3 -w 6 -s even -o odd -f 1 -t 1", 0),
    ("b", "b_c3_w7_odd_t4", "-r B3/S23 -v c/3 -w 7 -s odd -f 1 -t 4", 0),
    ("b", "b_c4_w7_odd_t4", "-r B3/S23 -v c/4 -w 7 -s odd -t 4", 0),
    ("b", "b_c5_w8_odd_t4", "-r B3/S23 -v c/5 -w 8 -s odd -f 1 -t 4", 0),
    ("b", "b_2c5_w6_odd_t1", "-r B3/S23 -v 2c/5 -w 6 -s odd -f 1 -t 1", 0),
    ("b", "b_c6_w7_even_t4", "-r B3/S23 -v c/6 -w 7 -s even -f 1 -t 4", 0),
    # Class (c): Low speed (< c/6), low width (w = 4-8)
    ("c", "c_c7_w6_odd_t1", "-r B3/S23 -v c/7 -w 6 -s odd -f 1 -t 1", 0),
    ("c", "c_2c7_w6_even_t1", "-r B3/S23 -v 2c/7 -w 6 -s even -f 3 -t 1", 0),
    ("c", "c_c7_w7_even_t4", "-r B3/S23 -v c/7 -w 7 -s even -f 1 -t 4", 0),
    ("c", "c_c8_w6_odd_t1", "-r B3/S23 -v c/8 -w 6 -s odd -f 1 -t 1", 0),
    ("c", "c_c10_w4_even_t4", "-r B3/S23 -v c/10 -s e -w 4 -f 1 -t 4", 0),
    ("c", "c_c10_w5_even_t4", "-r B3/S23 -v c/10 -s e -w 5 -f 1 -t 4", 0),
    # Class (d): High speed (>= c/6), high width (w = 10-14)
    ("d", "d_c3_w10_even_t4", "-r B3/S23 -v c/3 -w 10 -s even -f 1 -t 4", 0),
    ("d", "d_c4_w10_spl_t4", "-r B3/S23 -v c/4 -w 10 -s odd -t 4 --tables factored --lookahead-method split -q 11 -h 11", 8),
    ("d", "d_c5_w11_fac_t4", "-r B3/S23 -v c/5 -w 11 -s even -t 4 -q 10 -h 10", 3),
    ("d", "d_c5_w12_spl_t4", "-r B3/S23 -v c/5 -w 12 -s even -t 4 -q 10 -h 10", 3),
    ("d", "d_c6_w10_fac_t4", "-r B3/S23 -v c/6 -w 10 -s odd -t 4 -q 10 -h 10", 4),
]

# Optional long-running steady-state cases (--long) where startup/table-build time is amortized
# (< 1% of runtime), reflecting multi-hour/multi-day qfind searches.
LONG_CASES = [
    # Class (a): Low speed (< c/6), high width (w = 10-12)
    ("a", "la_c7_w10_fac", "-r B3/S23 -v c/7 -w 10 -s odd -t 4 -q 11 -h 11", 5),
    ("a", "la_c7_w11_fac", "-r B3/S23 -v c/7 -w 11 -s even -t 4 -q 11 -h 11", 3),
    ("a", "la_c7_w12_spl", "-r B3/S23 -v c/7 -w 12 -s even -t 4 -q 10 -h 10", 4),
    ("a", "la_c8_w12_spl", "-r B3/S23 -v c/8 -w 12 -s even -t 4 -q 10 -h 10", 4),
    # Class (b): High speed (>= c/6), low width (w = 7-8)
    ("b", "lb_c4_w8_odd_t4", "-r B3/S23 -v c/4 -w 8 -s odd -t 4 -q 12 -h 12", 10),
    ("b", "lb_c5_w8_odd_t4", "-r B3/S23 -v c/5 -w 8 -s odd -t 4 -q 12 -h 12", 8),
    ("b", "lb_c6_w7_even_t4", "-r B3/S23 -v c/6 -w 7 -s even -t 4", 0),
    ("b", "lb_c6_w8_even_t4", "-r B3/S23 -v c/6 -w 8 -s even -t 4 -q 12 -h 12", 10),
    # Class (c): Low speed (< c/6), low width (w = 5-7)
    ("c", "lc_c7_w7_even_t4", "-r B3/S23 -v c/7 -w 7 -s even -t 4", 0),
    ("c", "lc_c8_w6_odd_t1", "-r B3/S23 -v c/8 -w 6 -s odd -t 1", 0),
    ("c", "lc_c10_w5_even_t4", "-r B3/S23 -v c/10 -s e -w 5 -t 4", 0),
    # Class (d): High speed (>= c/6), high width (w = 10-12)
    ("d", "ld_c4_w10_spl_t4", "-r B3/S23 -v c/4 -w 10 -s odd -t 4 --tables factored --lookahead-method split -q 12 -h 12", 12),
    ("d", "ld_c5_w11_fac_t4", "-r B3/S23 -v c/5 -w 11 -s even -t 4 -q 12 -h 12", 7),
    ("d", "ld_c5_w12_spl_t4", "-r B3/S23 -v c/5 -w 12 -s even -t 4 -q 12 -h 12", 5),
    ("d", "ld_c6_w10_fac_t4", "-r B3/S23 -v c/6 -w 10 -s odd -t 4 -q 12 -h 12", 7),
]

CASES = LONG_CASES if use_long else SHORT_CASES

selected = [c for c in CASES if class_filter == "all" or c[0] == class_filter]
if not selected:
    print(f"No cases matched --class {class_filter}", file=sys.stderr)
    sys.exit(2)

PERF_EVENTS = "instructions,cycles,branches,branch-misses,L1-dcache-load-misses,L1-icache-load-misses,LLC-load-misses"
PEAK_RE = re.compile(r"peak\s+(\d+)\)")
SHIPS_RE = re.compile(r"(\d+)\s+spaceships?\s+found|No spaceships found")
DEPTH_RE = re.compile(r"Maximum depth reached:\s*(\d+)")

def run_once(binary, args_str, stop_deeps):
    cmd = [binary] + args_str.split()
    t0 = time.monotonic()
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    deeps = 0
    peak_mb = 0
    ships = None
    max_depth = None
    for line in p.stdout:
        m_peak = PEAK_RE.search(line)
        if m_peak:
            peak_mb = max(peak_mb, int(m_peak.group(1)))
        m_ships = SHIPS_RE.search(line)
        if m_ships:
            ships = int(m_ships.group(1)) if m_ships.group(1) else 0
        m_depth = DEPTH_RE.search(line)
        if m_depth:
            max_depth = int(m_depth.group(1))
        if "Queue full" in line:
            deeps += 1
            if stop_deeps > 0 and deeps >= stop_deeps:
                p.terminate()
                break
    _, err = p.communicate()
    dt = time.monotonic() - t0
    if stop_deeps == 0 and p.returncode != 0:
        raise RuntimeError(f"{binary} {args_str} failed (rc={p.returncode}): {err}")
    return dt, peak_mb, ships, max_depth

def run_perf_insns(binary, args_str, stop_deeps):
    if not use_perf or stop_deeps > 0:
        return None
    cmd = ["perf", "stat", "-x,", "-e", PERF_EVENTS, binary] + args_str.split()
    p = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
    for line in p.stderr.splitlines():
        parts = line.split(",")
        if len(parts) >= 3 and parts[2].startswith("instructions"):
            try:
                return int(parts[0])
            except ValueError:
                return None
    return None

def median_iqr(xs):
    s = sorted(xs)
    med = statistics.median(s)
    if len(s) < 4:
        return med, max(s) - min(s)
    mid = len(s) // 2
    q1 = statistics.median(s[:mid])
    q3 = statistics.median(s[-mid:])
    return med, q3 - q1

suite = "long" if use_long else "short"
print(f"Interleaved 4-class benchmark ({suite}): rounds={rounds}, class={class_filter}, perf={use_perf}")
print(f"  C   : {c_bin}")
print(f"  Rust: {rust_bin}")
print()
hdr = f"{'Case':<18} | {'C med (IQR)':>14} | {'Rust med (IQR)':>14} | {'Delta':>8} | {'Peak MB (C/R)':>13} | {'Check'}"
print(hdr)
print("-" * len(hdr))

class_ratios = {}
mismatches = 0

for cls, name, args_str, stop_deeps in selected:
    c_times, r_times = [], []
    c_peak = r_peak = 0
    c_check = r_check = None
    for r in range(rounds):
        order = [("C", c_bin), ("R", rust_bin)] if (r % 2 == 0) else [("R", rust_bin), ("C", c_bin)]
        for tag, binary in order:
            dt, pk, ships, mdepth = run_once(binary, args_str, stop_deeps)
            if tag == "C":
                c_times.append(dt)
                c_peak = max(c_peak, pk)
                c_check = (ships, mdepth)
            else:
                r_times.append(dt)
                r_peak = max(r_peak, pk)
                r_check = (ships, mdepth)

    c_med, c_iqr = median_iqr(c_times)
    r_med, r_iqr = median_iqr(r_times)
    delta_pct = ((r_med - c_med) / c_med) * 100.0 if c_med > 0 else 0.0
    class_ratios.setdefault(cls, []).append(r_med / c_med if c_med > 0 else 1.0)

    if stop_deeps == 0:
        ok = (c_check[0] == r_check[0])
        if not ok:
            mismatches += 1
        chk = f"ships={r_check[0]} depth={r_check[1]}" + ("" if ok else f" MISMATCH(C={c_check[0]})")
    else:
        chk = f"fixed {stop_deeps} deep"

    if use_perf and stop_deeps == 0:
        ci = run_perf_insns(c_bin, args_str, stop_deeps)
        ri = run_perf_insns(rust_bin, args_str, stop_deeps)
        if ci and ri:
            idelt = ((ri - ci) / ci) * 100.0
            chk += f" | insn {idelt:+.1f}%"

    print(
        f"{name:<18} | {c_med:6.2f}s ({c_iqr:4.2f}) | {r_med:6.2f}s ({r_iqr:4.2f}) | {delta_pct:+7.1f}% | "
        f"{c_peak:5d}/{r_peak:<7d} | {chk}",
        flush=True,
    )

print()
print("Geometric-mean Rust/C ratio by class (< 1.00 = Rust faster):")
for cls in ("a", "b", "c", "d"):
    if cls in class_ratios:
        vals = class_ratios[cls]
        gm = math.exp(sum(math.log(v) for v in vals) / len(vals))
        print(f"  Class ({cls}): {gm:.3f}x ({(gm - 1.0) * 100.0:+.1f}%) over {len(vals)} cases")

if mismatches > 0:
    print(f"ERROR: {mismatches} ship-count mismatch(es) detected!", file=sys.stderr)
    sys.exit(1)
PYEOF
