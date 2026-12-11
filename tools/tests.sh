#!/bin/bash
# Benchmark for current/qfind.c based on the 12 fixed searches in tools/regress.sh.
# Usage: ./tools/tests.sh [path-to-qfind-binary]
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
BIN="${1:-$ROOT/qfind}"

if [ $# -eq 0 ]; then
  if [ ! -x "$BIN" ] || [ "$ROOT/current/qfind.c" -nt "$BIN" ] || [ "$ROOT/current/common.h" -nt "$BIN" ]; then
    gcc -std=c11 -fopenmp -march=native -O3 -DINNER_SPLIT -o "$BIN" "$ROOT/current/qfind.c"
  fi
fi

total_start=$(date +%s.%N)
while read -r args; do
  [ -z "$args" ] && continue
  t0=$(date +%s.%N)
  # shellcheck disable=SC2086
  out=$("$BIN" $args 2>&1)
  t1=$(date +%s.%N)
  summary=$(printf '%s\n' "$out" | grep -E "spaceships? found|Maximum depth" | tr '\n' ' ' | sed 's/ *$//')
  awk -v t0="$t0" -v t1="$t1" -v a="$args" -v s="$summary" \
    'BEGIN{printf "%6.2fs | %-58s | %s\n", t1-t0, a, s}'
done <<'EOT'
-r B3/S23 -v c/5 -w 8 -s odd -f 1 -t 1
-r B3/S23 -v c/4 -w 6 -s even -f 1 -t 1
-r B3/S23 -v 2c/5 -w 6 -s odd -f 1 -t 1
-r B3/S23 -v c/3 -w 5 -s asym -f 1 -t 1
-r B3/S23 -v c/6 -w 7 -s even -f 1 -t 1
-r B36/S23 -v c/4 -w 6 -s odd -f 1 -t 1
-r B3/S23 -v c/7 -w 6 -s odd -f 1 -t 1
-r B3/S23 -v 2c/7 -w 6 -s even -t 1 -f 3
-r B3/S23 -v 2c/6 -w 6 -s even -f 2 -t 1 --disable-subperiod
-r B3/S23 -v c/4 -w 5 -s gutter -f 1 -t 1
-r B3/S23 -v c/3 -w 6 -s even -o odd -f 1 -t 1
-r B3/S23 -v c/4 -w 7 -s odd -t 1
EOT
total_end=$(date +%s.%N)
awk -v t0="$total_start" -v t1="$total_end" 'BEGIN{printf "Total: %.2fs\n", t1-t0}'
