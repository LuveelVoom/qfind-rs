# Glossary — qfind-rs

| Original C Term | Meaning | Rust Name |
| --- | --- | --- |
| `row` (`uint16_t`) | Bitmask of one row of cells (up to `MAXWIDTH = 14` bits) | `Row` (`u16`) |
| `node` (`uint32_t`) | Index of a partial pattern vertex in the BFS queue | `Node` (`u32`) |
| `queueRows[]` | Packed `(parent_offset << width) | row` per queue node; `u16::MAX` means empty | `Queue::rows: Vec<u16>` |
| `queueBase[]` | Base parent index per block of `2^base_bits` queue nodes | `Queue::base: Vec<u32>` |
| `seenHash[]` | Open hash table of recently seen `2*period`-row states for duplicate pruning | `SearchState::seen_hash: Vec<u32>` |
| `pairTable` | Lazy per-`(row1, row2)` lookup table mapping result row -> successor `row3` list | `PairTables` |
| `lowHalf*` / `highHalf*` | Factored half-row lookup tables sharing 2 overlap bits (`highHalfShift..highHalfShift+1`) | `FactoredTables` |
| `TableRef` (`uintptr_t`) | Either pointer to pair table or packed `(high_pair << 16) | low_pair` factored ref | `TableRef` (`usize`) |
| `ruleTable[512]` | 9-cell neighborhood -> next state (`1`, `0`, or `-1` forbidden) | `rule_table: [i8; 512]` |
| `causesBirth[]` | Whether a single row surrounded by dead cells produces any live cell | `causes_birth: Vec<bool>` |
| `rowOrderWeight[]` | Heuristic ordering key per row (heaviest tried first in successor lists) | `row_order_weight: Vec<u32>` |
| `fwdOff`, `backOff`, `doubleOff`, `tripleOff` | Phase-dependent row index offsets for 1/2/3 generations in the interleaved row sequence | `Phases` |
| `equivRow[2][MAXPERIOD]` | Phase offset tables for detecting subperiodic patterns when `gcd(period, offset) > 1` | `SubperiodTables` |
| `LookaheadLevel` | Per-search-tree-level cached stage-0/stage-1 lookahead context | `LookaheadLevel` |
| `SplitLevel` / `SplitCacheEntry` | Per-level half-row context and lock-free seqlock cache of 1024-bit overlap sets | `SplitLevel` / `SplitCache` |
| `extensionRows` / `extensionIndex` | Saved depth-first extensions reused across deepening and BFS steps | `Extensions` |
| `params[NUM_PARAMS]` | Runtime configuration array (24 integer slots, persisted in dump files) | `Params` / `[i32; 24]` |
| `dumpState` / `loadState` | Save/load/split/preview text format (`FILEVERSION 2025090401`) | `dump::save_state` / `dump::load_state` |
