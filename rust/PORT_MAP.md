# Port map: qfind-rs

0 of 4 units have a Rust port.

## Ports

None yet: `rust-anything bridge` starts one.

## Not ported yet

In the order `analyze` suggests.

| Unit | Status | Lines | Exports | Readiness |
| --- | --- | ---: | ---: | ---: |
| `experiments/` | caution | 3096 | 13 | 0 |
| `current/` | keep | 4052 | 5 | 0 |
| `original-2.4b/` | keep | 3022 | 4 | 0 |
| `original-with-readouts/` | keep | 3057 | 4 | 0 |

3 of these units have no port on purpose (0 blocked, 3 kept in the original), so 1 unit is left to port:

- `current/`: keep, Depends on the target (hardware registers, memory layout, inline assembly): keep in C, since a recording on this machine cannot vouch for the target
- `original-2.4b/`: keep, Depends on the target (hardware registers, memory layout, inline assembly): keep in C, since a recording on this machine cannot vouch for the target
- `original-with-readouts/`: keep, Depends on the target (hardware registers, memory layout, inline assembly): keep in C, since a recording on this machine cannot vouch for the target

Regenerate with `rust-anything map --write`. Commit this file: when the original changes upstream, the next map marks every port whose recording it outdated.
