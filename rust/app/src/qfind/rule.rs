use super::params::{
    MAXPERIOD, P_BOUNDARYSYM, P_OFFSET, P_PERIOD, P_SYMMETRY, SYM_ASYM, SYM_EVEN, SYM_GUTTER,
    SYM_ODD, SYM_UNDEF,
};

#[rustfmt::skip]
pub const RULEKEYS: [&str; 256] = [
    "0", "1c", "1e", "2a", "1c", "2c", "2a", "3i",
    "1e", "2k", "2e", "3j", "2a", "3n", "3a", "4a",
    "1c", "2n", "2k", "3q", "2c", "3c", "3n", "4n",
    "2a", "3q", "3j", "4w", "3i", "4n", "4a", "5a",
    "1e", "2k", "2i", "3r", "2k", "3y", "3r", "4t",
    "2e", "3k", "3e", "4j", "3j", "4k", "4r", "5n",
    "2a", "3q", "3r", "4z", "3n", "4y", "4i", "5r",
    "3a", "4q", "4r", "5q", "4a", "5j", "5i", "6a",
    "1c", "2c", "2k", "3n", "2n", "3c", "3q", "4n",
    "2k", "3y", "3k", "4k", "3q", "4y", "4q", "5j",
    "2c", "3c", "3y", "4y", "3c", "4c", "4y", "5e",
    "3n", "4y", "4k", "5k", "4n", "5e", "5j", "6e",
    "2a", "3n", "3r", "4i", "3q", "4y", "4z", "5r",
    "3j", "4k", "4j", "5y", "4w", "5k", "5q", "6k",
    "3i", "4n", "4t", "5r", "4n", "5e", "5r", "6i",
    "4a", "5j", "5n", "6k", "5a", "6e", "6a", "7e",
    "1e", "2a", "2e", "3a", "2k", "3n", "3j", "4a",
    "2i", "3r", "3e", "4r", "3r", "4i", "4r", "5i",
    "2k", "3q", "3k", "4q", "3y", "4y", "4k", "5j",
    "3r", "4z", "4j", "5q", "4t", "5r", "5n", "6a",
    "2e", "3j", "3e", "4r", "3k", "4k", "4j", "5n",
    "3e", "4j", "4e", "5c", "4j", "5y", "5c", "6c",
    "3j", "4w", "4j", "5q", "4k", "5k", "5y", "6k",
    "4r", "5q", "5c", "6n", "5n", "6k", "6c", "7c",
    "2a", "3i", "3j", "4a", "3q", "4n", "4w", "5a",
    "3r", "4t", "4j", "5n", "4z", "5r", "5q", "6a",
    "3n", "4n", "4k", "5j", "4y", "5e", "5k", "6e",
    "4i", "5r", "5y", "6k", "5r", "6i", "6k", "7e",
    "3a", "4a", "4r", "5i", "4q", "5j", "5q", "6a",
    "4r", "5n", "5c", "6c", "5q", "6k", "6n", "7c",
    "4a", "5a", "5n", "6a", "5j", "6e", "6k", "7e",
    "5i", "6a", "6c", "7c", "6a", "7e", "7c", "8",
];

#[inline]
fn rulekey_digit(i: usize) -> u8 {
    RULEKEYS[i].as_bytes()[0]
}

#[inline]
fn rulekey_letter(i: usize) -> u8 {
    RULEKEYS[i].as_bytes().get(1).copied().unwrap_or(0)
}

pub fn parse_rule(the_rule: &str, table: &mut [i32; 512]) -> Result<(), &'static str> {
    let bytes = the_rule.as_bytes();
    let mut pos = 0usize;
    let mut letter_hits = [0i32; 256];
    table.fill(0);

    let peek = |p: usize| -> u8 { bytes.get(p).copied().unwrap_or(0) };

    for rule_offset in [0usize, 256usize] {
        let ch = peek(pos);
        if rule_offset == 0 {
            if ch != b'B' && ch != b'b' {
                return Err("Expected B at start of rule");
            }
        } else if ch != b'S' && ch != b's' {
            return Err("Expected S after slash");
        }
        pos += 1;
        let mut allowed: i32 = 1;
        while peek(pos) != b'/' && peek(pos) != 0 {
            if peek(pos) == b'~' {
                pos += 1;
                if allowed == -1 || peek(pos) == b'~' {
                    if rule_offset != 0 {
                        return Err("Can't have multiple tildes in survival conditions");
                    } else {
                        return Err("Can't have multiple tildes in birth conditions");
                    }
                }
                if peek(pos) == b'/' || peek(pos) == 0 {
                    continue;
                }
                allowed = -1;
            }
            let c = peek(pos);
            if !c.is_ascii_digit() {
                return Err("Missing number in rule");
            }
            if c == b'9' {
                return Err("Unexpected character in rule");
            }
            let digit = c;
            pos += 1;
            let mut negated = false;
            let next = peek(pos);
            if next == b'/'
                || next == 0
                || (next == b'-' && allowed == 1)
                || next == b'~'
                || (b'0'..=b'8').contains(&next)
            {
                for i in 0..256 {
                    if rulekey_digit(i) == digit {
                        table[rule_offset + i] = allowed;
                    }
                }
            }
            let mut forbidden_count = 0i32;
            if peek(pos) == b'-' {
                negated = true;
                letter_hits.fill(0);
                pos += 1;
            }
            while {
                let c = peek(pos);
                c != b'/' && c != 0 && c != b'~' && !(b'0'..=b'8').contains(&c)
            } {
                let c = peek(pos);
                if c == b'-' {
                    return Err("Improperly placed negation sign");
                }
                if c.is_ascii_lowercase() {
                    let mut used = 0i32;
                    for (i, hit) in letter_hits.iter_mut().enumerate() {
                        if rulekey_digit(i) == digit {
                            if rulekey_letter(i) == c {
                                if allowed == 1 {
                                    table[rule_offset + i] = if negated { 0 } else { 1 };
                                } else if !negated {
                                    table[rule_offset + i] = -1;
                                }
                                used += 1;
                            } else if negated && allowed == -1 {
                                *hit += 1;
                            }
                        }
                    }
                    if negated && allowed == -1 {
                        forbidden_count += 1;
                    }
                    if used == 0 {
                        return Err("Unexpected character in rule");
                    }
                } else {
                    return Err("Unexpected character in rule");
                }
                pos += 1;
            }
            if negated && pos > 0 && peek(pos - 1) == b'-' {
                return Err("Negation sign must be followed by at least one letter");
            }
            if negated && allowed == -1 {
                for (i, &hit) in letter_hits.iter().enumerate() {
                    if hit == forbidden_count {
                        table[rule_offset + i] = -1;
                    }
                }
            }
        }
        if rule_offset == 0 {
            if peek(pos) != b'/' {
                return Err("Missing expected slash between B and S");
            }
            pos += 1;
        } else if peek(pos) != 0 {
            return Err("Extra unparsed junk at end of rule string");
        }
    }
    Ok(())
}

pub fn check_conditions(cond: &str, rule_table: &[i32; 512]) -> i32 {
    let bytes = cond.as_bytes();
    let peek = |p: usize| -> u8 { bytes.get(p).copied().unwrap_or(0) };
    let rule_offset = if matches!(peek(0), b's' | b'S') {
        256
    } else {
        0
    };
    let mut pos = 1usize;
    let mut val = -1i32;
    let mut letter_hits = [0i32; 256];

    while peek(pos) != 0 {
        let digit = peek(pos);
        pos += 1;
        let mut neg_count = 0i32;
        let next = peek(pos);
        if next == 0 || (b'0'..=b'8').contains(&next) {
            for i in 0..256 {
                if rulekey_digit(i) == digit && rule_table[rule_offset + i] != -1 {
                    if val == -1 {
                        val = rule_table[rule_offset + i];
                    }
                    if val != rule_table[rule_offset + i] {
                        return 2;
                    }
                }
            }
        } else if next == b'-' {
            pos += 1;
            letter_hits.fill(0);
            while {
                let c = peek(pos);
                c != 0 && !(b'0'..=b'8').contains(&c)
            } {
                let c = peek(pos);
                for (i, hit) in letter_hits.iter_mut().enumerate().skip(1) {
                    if rulekey_digit(i) == digit && c != rulekey_letter(i) {
                        *hit += 1;
                    }
                }
                neg_count += 1;
                pos += 1;
            }
            for (i, &hit) in letter_hits.iter().enumerate() {
                if hit == neg_count && rule_table[rule_offset + i] != -1 {
                    if val == -1 {
                        val = rule_table[rule_offset + i];
                    }
                    if val != rule_table[rule_offset + i] {
                        return 2;
                    }
                }
            }
        } else {
            while {
                let c = peek(pos);
                c != 0 && !(b'0'..=b'8').contains(&c)
            } {
                let c = peek(pos);
                for i in 0..256 {
                    if rulekey_digit(i) == digit
                        && rulekey_letter(i) == c
                        && rule_table[rule_offset + i] != -1
                    {
                        if val == -1 {
                            val = rule_table[rule_offset + i];
                        }
                        if val != rule_table[rule_offset + i] {
                            return 2;
                        }
                    }
                }
                pos += 1;
            }
        }
    }
    val
}

pub fn check_rule(params: &[i32], rule_table: &[i32; 512], aborting: &mut i32) {
    let mut err = |msg: &str| {
        eprintln!("Error: {msg}");
        *aborting = 1;
    };

    if check_conditions("B0", rule_table) == 1 {
        err("rules with B0 are not supported.");
    }
    if check_conditions("B0", rule_table) == -1 {
        err(
            "any pattern that is not infinite in both dimensions must contain the B0\n       neighborhood.",
        );
    }
    if check_conditions("B1c", rule_table) == -1 {
        err("spaceships and waves must contain the B1c neighborhood.");
    } else if check_conditions("B1e2a", rule_table) == -1 {
        err(
            "spaceships and waves must contain at least one of the B1e or B2a\n       neighborhoods.",
        );
    }
    if check_conditions("B1c", rule_table) == 1 && check_conditions("B0", rule_table) == 0 {
        err("patterns in rules with B1c and without B0 expand in all directions.");
    } else if check_conditions("B1e2a", rule_table) == 1 && check_conditions("B0", rule_table) == 0
    {
        err("patterns in rules with B1e2a and without B0 expand in all directions.");
    }

    if params[P_BOUNDARYSYM] == SYM_UNDEF || params[P_SYMMETRY] == SYM_ASYM {
        if check_conditions("B012ac3i", rule_table) <= 0 {
            err(
                "patterns in rules without any of B012ac3i cannot leave their initial\n       bounding box.",
            );
        }
        if check_conditions("B012ae3a", rule_table) <= 0 {
            err(
                "patterns in rules without any of B012ae3a cannot leave their initial\n       bounding diamond.",
            );
        }
        if check_conditions("B01245", rule_table) <= 0
            && check_conditions("S012345", rule_table) <= 0
        {
            err(
                "patterns in rules without any of B01245/S012345 cannot move a distance\n       of more than one cell outside their initial bounding diamond.",
            );
        }
        if check_conditions("B01e2a", rule_table) <= 0
            && 2 * params[P_OFFSET] > params[P_PERIOD]
            && params[P_PERIOD] > 0
        {
            err("orthogonal spaceship speed limit in rules without any of B01e2a is c/2.");
        }
    }

    if params[P_BOUNDARYSYM] == SYM_UNDEF || params[P_SYMMETRY] == SYM_ASYM {
        if check_conditions("B0", rule_table) == 0
            && (check_conditions("B23", rule_table) + 1) % 2 == 0
            && (check_conditions("S0", rule_table) + 1) % 2 == 0
        {
            eprintln!(
                "Warning: no spaceships exist in rules with all of B23/S0 and without B0,\n         because the trailing edge of a pattern cannot die."
            );
        } else if check_conditions("B0", rule_table) == 0
            && check_conditions("B123", rule_table) >= 1
            && (check_conditions("S0123", rule_table) + 1) % 2 == 0
        {
            eprintln!(
                "Warning: no spaceships exist in rules with one of B1, B2, or B3, all of S0123,\n         and without B0, because the trailing edge of a pattern cannot die."
            );
        }
        if (check_conditions("S012acek3aijn4a", rule_table) + 1) % 2 == 0 {
            eprintln!(
                "Warning: no spaceships exist in rules with all of S012acek3aijn4a and\n         without B0, because patterns cannot shrink."
            );
        }
        if (check_conditions("S1234-wz5-aqr6ce", rule_table) + 1) % 2 == 0 {
            eprintln!(
                "Warning: no spaceships exist in rules with all of S1234-wz5-aqr6ce and\n         without B0, because connected patterns cannot shrink."
            );
        }
        if (check_conditions("B34", rule_table) + 1) % 2 == 0
            && (check_conditions("S12345", rule_table) + 1) % 2 == 0
        {
            eprintln!(
                "Warning: no spaceships exist in rules with all of B34/S12345 and without B0,\n         because connected patterns cannot shrink."
            );
        }
        if (check_conditions("B345", rule_table) + 1) % 2 == 0
            && (check_conditions("S1234", rule_table) + 1) % 2 == 0
        {
            eprintln!(
                "Warning: no spaceships exist in rules with all of B345/S1234 and without B0,\n         because connected patterns cannot shrink."
            );
        }
        if check_conditions("B012", rule_table) <= 0
            && (check_conditions("S234567", rule_table) + 1) % 2 == 0
        {
            eprintln!(
                "Warning: no spaceships exist in rules with all of S234567 and none of B012,\n         because patterns cannot escape their bounding diamond without an\n         immortal triangle."
            );
        }
    }
}

pub fn check_gutter(rule_table: &[i32; 512], gutter_skew: &mut i32, aborting: &mut i32) {
    let has_forbidden_birth = rule_table[..256].contains(&-1);
    if check_conditions("B2ci4ci6i", rule_table) <= 0 {
        *gutter_skew = 0;
    } else if check_conditions("B1c2kn3ny4yz5r6i", rule_table) <= 0 {
        *gutter_skew = 1;
    } else if check_conditions("B12aikn3cqr4cnyz5er6i", rule_table) <= 0 {
        *gutter_skew = 2;
    } else {
        eprintln!(
            "Error: gutters do not work with the given birth conditions.\n       The forbidden birth conditions for different gutter types are\n         Skew 0: B2ci4ci6i\n         Skew 1: B1c2kn3ny4yz5r6i\n         Skew 2: B12aikn3cqr4cnyz5er6i"
        );
        *aborting = 1;
    }
    if *gutter_skew != 0 && has_forbidden_birth {
        eprintln!("Warning: forbidden birth conditions cannot be checked along a skew gutter.");
    }
}

#[derive(Clone)]
pub struct RuleEval {
    pub table3x3: [i8; 512],
    pub width: usize,
    pub symmetry: i32,
    pub boundary_sym: i32,
    pub gutter_skew: i32,
    pub has_forbidden: bool,
}

impl RuleEval {
    pub fn new(
        rule_table: &[i32; 512],
        width: usize,
        symmetry: i32,
        boundary_sym: i32,
        gutter_skew: i32,
    ) -> Self {
        let mut table3x3 = [0i8; 512];
        let mut has_forbidden = false;
        let mut p = 0;
        for row1 in 0..8usize {
            for row2 in 0..8usize {
                for row3 in 0..8usize {
                    let idx = ((row2 & 2) << 7)
                        | ((row1 & 2) << 6)
                        | ((row1 & 4) << 4)
                        | ((row2 & 4) << 3)
                        | ((row3 & 7) << 2)
                        | ((row2 & 1) << 1)
                        | (row1 & 1);
                    let v = rule_table[idx] as i8;
                    if v < 0 {
                        has_forbidden = true;
                    }
                    table3x3[p] = v;
                    p += 1;
                }
            }
        }
        Self {
            table3x3,
            width,
            symmetry,
            boundary_sym,
            gutter_skew,
            has_forbidden,
        }
    }

    #[inline(always)]
    pub fn evolve_bit(&self, row1: i32, row2: i32, row3: i32) -> i32 {
        let idx = (((row1 << 6) & 0o700) + ((row2 << 3) & 0o70) + (row3 & 0o7)) as usize;
        i32::from(self.table3x3[idx])
    }

    #[inline(always)]
    pub fn evolve_bit_shift(&self, row1: i32, row2: i32, row3: i32, bshift: usize) -> i32 {
        let idx = ((((row1 << 6) >> bshift) & 0o700)
            + (((row2 << 3) >> bshift) & 0o70)
            + ((row3 >> bshift) & 0o7)) as usize;
        i32::from(self.table3x3[idx])
    }

    pub fn evolve_row(&self, mut row1: i32, mut row2: i32, mut row3: i32) -> i32 {
        let w = self.width;
        if self.boundary_sym == SYM_GUTTER && self.gutter_skew == 0 {
            let the_bit = (row1 >> (w - 1)) + ((row2 >> (w - 1)) << 1) + ((row3 >> (w - 1)) << 2);
            if self.evolve_bit(the_bit, 0, the_bit) != 0 {
                return -1;
            }
        }
        if self.symmetry == SYM_GUTTER && self.gutter_skew == 0 {
            let the_bit = (row1 & 1) + ((row2 & 1) << 1) + ((row3 & 1) << 2);
            if self.evolve_bit(the_bit, 0, the_bit) != 0 {
                return -1;
            }
        }
        let sym_shift = usize::from(self.symmetry == SYM_ODD);
        if self.boundary_sym == SYM_UNDEF && self.evolve_bit_shift(row1, row2, row3, w - 1) != 0 {
            return -1;
        }
        let boundary_shift = usize::from(self.boundary_sym == SYM_ODD);
        if self.symmetry == SYM_ASYM && self.evolve_bit(row1 << 2, row2 << 2, row3 << 2) != 0 {
            return -1;
        }
        let (r1s, r2s, r3s) = if self.symmetry == SYM_ODD || self.symmetry == SYM_EVEN {
            (
                (row1 << 1) + ((row1 >> sym_shift) & 1),
                (row2 << 1) + ((row2 >> sym_shift) & 1),
                (row3 << 1) + ((row3 >> sym_shift) & 1),
            )
        } else {
            (row1 << 1, row2 << 1, row3 << 1)
        };
        if self.boundary_sym == SYM_ODD || self.boundary_sym == SYM_EVEN {
            let bs = w.saturating_sub(1 + boundary_shift);
            row1 += ((row1 >> bs) & 1) << w;
            row2 += ((row2 >> bs) & 1) << w;
            row3 += ((row3 >> bs) & 1) << w;
        }
        let mut row4 = self.evolve_bit(r1s, r2s, r3s);
        if row4 == -1 {
            return -1;
        }
        for j in 1..w {
            let the_bit = self.evolve_bit_shift(row1, row2, row3, j - 1);
            if the_bit == -1 {
                return -1;
            }
            row4 += the_bit << j;
        }
        row4
    }

    /// Batched evolution of `row3 in 0..out.len()` for a fixed `(row1, row2)` pair,
    /// hoisting row1/row2 symmetry and boundary setup out of the inner loop.
    pub fn evolve_row_batch(&self, row1: i32, row2: i32, out: &mut [i32]) {
        let w = self.width;
        let check_b_gutter = self.boundary_sym == SYM_GUTTER && self.gutter_skew == 0;
        let check_s_gutter = self.symmetry == SYM_GUTTER && self.gutter_skew == 0;
        let check_b_undef = self.boundary_sym == SYM_UNDEF;
        let check_s_asym = self.symmetry == SYM_ASYM;
        let sym_mirror = self.symmetry == SYM_ODD || self.symmetry == SYM_EVEN;
        let sym_shift = usize::from(self.symmetry == SYM_ODD);
        let boundary_mirror = self.boundary_sym == SYM_ODD || self.boundary_sym == SYM_EVEN;
        let bs = w.saturating_sub(1 + usize::from(self.boundary_sym == SYM_ODD));

        let r1_top = row1 >> (w - 1);
        let r2_top = row2 >> (w - 1);
        let r1_low = row1 & 1;
        let r2_low = row2 & 1;
        let r1s = if sym_mirror {
            (row1 << 1) + ((row1 >> sym_shift) & 1)
        } else {
            row1 << 1
        };
        let r2s = if sym_mirror {
            (row2 << 1) + ((row2 >> sym_shift) & 1)
        } else {
            row2 << 1
        };
        let r1_ext = if boundary_mirror {
            row1 + (((row1 >> bs) & 1) << w)
        } else {
            row1
        };
        let r2_ext = if boundary_mirror {
            row2 + (((row2 >> bs) & 1) << w)
        } else {
            row2
        };

        for (r3_idx, slot) in out.iter_mut().enumerate() {
            let row3 = r3_idx as i32;
            if check_b_gutter {
                let the_bit = r1_top + (r2_top << 1) + ((row3 >> (w - 1)) << 2);
                if self.evolve_bit(the_bit, 0, the_bit) != 0 {
                    *slot = -1;
                    continue;
                }
            }
            if check_s_gutter {
                let the_bit = r1_low + (r2_low << 1) + ((row3 & 1) << 2);
                if self.evolve_bit(the_bit, 0, the_bit) != 0 {
                    *slot = -1;
                    continue;
                }
            }
            if check_b_undef && self.evolve_bit_shift(row1, row2, row3, w - 1) != 0 {
                *slot = -1;
                continue;
            }
            if check_s_asym && self.evolve_bit(row1 << 2, row2 << 2, row3 << 2) != 0 {
                *slot = -1;
                continue;
            }
            let r3s = if sym_mirror {
                (row3 << 1) + ((row3 >> sym_shift) & 1)
            } else {
                row3 << 1
            };
            let mut row4 = self.evolve_bit(r1s, r2s, r3s);
            if row4 == -1 {
                *slot = -1;
                continue;
            }
            let r3_ext = if boundary_mirror {
                row3 + (((row3 >> bs) & 1) << w)
            } else {
                row3
            };
            for j in 1..w {
                let the_bit = self.evolve_bit_shift(r1_ext, r2_ext, r3_ext, j - 1);
                if the_bit == -1 {
                    row4 = -1;
                    break;
                }
                row4 += the_bit << j;
            }
            *slot = row4;
        }
    }

    #[inline(always)]
    pub fn evolve_row_high(&self, mut row1: i32, mut row2: i32, mut row3: i32, bits: usize) -> i32 {
        let w = self.width;
        if self.boundary_sym == SYM_GUTTER && self.gutter_skew == 0 {
            let the_bit = (row1 >> (w - 1)) + ((row2 >> (w - 1)) << 1) + ((row3 >> (w - 1)) << 2);
            if self.evolve_bit(the_bit, 0, the_bit) != 0 {
                return -1;
            }
        }
        if self.boundary_sym == SYM_UNDEF && self.evolve_bit_shift(row1, row2, row3, w - 1) != 0 {
            return -1;
        }
        let boundary_shift = usize::from(self.boundary_sym == SYM_ODD);
        if self.boundary_sym == SYM_ODD || self.boundary_sym == SYM_EVEN {
            let bs = w.saturating_sub(1 + boundary_shift);
            row1 += ((row1 >> bs) & 1) << w;
            row2 += ((row2 >> bs) & 1) << w;
            row3 += ((row3 >> bs) & 1) << w;
        }
        let mut row4 = 0;
        for j in (w - bits)..w {
            let the_bit = self.evolve_bit_shift(row1, row2, row3, j - 1);
            if the_bit == -1 {
                return -1;
            }
            row4 += the_bit << j;
        }
        row4
    }

    #[inline(always)]
    pub fn evolve_row_low(&self, row1: i32, row2: i32, row3: i32, bits: usize) -> i32 {
        if self.symmetry == SYM_GUTTER && self.gutter_skew == 0 {
            let the_bit = (row1 & 1) + ((row2 & 1) << 1) + ((row3 & 1) << 2);
            if self.evolve_bit(the_bit, 0, the_bit) != 0 {
                return -1;
            }
        }
        let sym_shift = usize::from(self.symmetry == SYM_ODD);
        if self.symmetry == SYM_ASYM && self.evolve_bit(row1 << 2, row2 << 2, row3 << 2) != 0 {
            return -1;
        }
        let (r1s, r2s, r3s) = if self.symmetry == SYM_ODD || self.symmetry == SYM_EVEN {
            (
                (row1 << 1) + ((row1 >> sym_shift) & 1),
                (row2 << 1) + ((row2 >> sym_shift) & 1),
                (row3 << 1) + ((row3 >> sym_shift) & 1),
            )
        } else {
            (row1 << 1, row2 << 1, row3 << 1)
        };
        let mut row4 = self.evolve_bit(r1s, r2s, r3s);
        if row4 == -1 {
            return -1;
        }
        for j in 1..bits {
            let the_bit = self.evolve_bit_shift(row1, row2, row3, j - 1);
            if the_bit == -1 {
                return -1;
            }
            row4 += the_bit << j;
        }
        row4
    }

    /// Batch-compute `evolve_row_low(row1, row2, row3, bits)` for `row3 in 0..out.len()`,
    /// hoisting symmetry/gutter checks and skipping `-1` forbidden branches when `!has_forbidden`.
    #[inline]
    pub fn evolve_row_low_batch(&self, row1: i32, row2: i32, bits: usize, out: &mut [i32]) {
        let check_gutter = self.symmetry == SYM_GUTTER && self.gutter_skew == 0;
        let check_asym = self.symmetry == SYM_ASYM;
        let sym_mirror = self.symmetry == SYM_ODD || self.symmetry == SYM_EVEN;
        let sym_shift = usize::from(self.symmetry == SYM_ODD);
        let r1_low = row1 & 1;
        let r2_low = row2 & 1;
        let (r1s, r2s) = if sym_mirror {
            (
                (row1 << 1) + ((row1 >> sym_shift) & 1),
                (row2 << 1) + ((row2 >> sym_shift) & 1),
            )
        } else {
            (row1 << 1, row2 << 1)
        };
        let r1_a = row1 << 2;
        let r2_a = row2 << 2;
        if !self.has_forbidden {
            for (r3_idx, slot) in out.iter_mut().enumerate() {
                let row3 = r3_idx as i32;
                if check_gutter {
                    let the_bit = r1_low + (r2_low << 1) + ((row3 & 1) << 2);
                    if self.evolve_bit(the_bit, 0, the_bit) != 0 {
                        *slot = -1;
                        continue;
                    }
                }
                if check_asym && self.evolve_bit(r1_a, r2_a, row3 << 2) != 0 {
                    *slot = -1;
                    continue;
                }
                let r3s = if sym_mirror {
                    (row3 << 1) + ((row3 >> sym_shift) & 1)
                } else {
                    row3 << 1
                };
                let mut row4 = self.evolve_bit(r1s, r2s, r3s);
                for j in 1..bits {
                    row4 |= self.evolve_bit_shift(row1, row2, row3, j - 1) << j;
                }
                *slot = row4;
            }
        } else {
            for (r3_idx, slot) in out.iter_mut().enumerate() {
                *slot = self.evolve_row_low(row1, row2, r3_idx as i32, bits);
            }
        }
    }

    /// Batch-compute `evolve_row_high(row1, row2, idx << hishift, bits)` for `idx in 0..out.len()`,
    /// hoisting boundary-symmetry checks and skipping `-1` forbidden branches when `!has_forbidden`.
    #[inline]
    pub fn evolve_row_high_batch(
        &self,
        row1: i32,
        row2: i32,
        hishift: usize,
        bits: usize,
        out: &mut [i32],
    ) {
        let w = self.width;
        let check_gutter = self.boundary_sym == SYM_GUTTER && self.gutter_skew == 0;
        let check_undef = self.boundary_sym == SYM_UNDEF;
        let boundary_mirror = self.boundary_sym == SYM_ODD || self.boundary_sym == SYM_EVEN;
        let boundary_shift = usize::from(self.boundary_sym == SYM_ODD);
        let bs = w.saturating_sub(1 + boundary_shift);
        let r1_top = row1 >> (w - 1);
        let r2_top = row2 >> (w - 1);
        let (r1_ext, r2_ext) = if boundary_mirror {
            (
                row1 + (((row1 >> bs) & 1) << w),
                row2 + (((row2 >> bs) & 1) << w),
            )
        } else {
            (row1, row2)
        };
        if !self.has_forbidden {
            let start_j = w - bits;
            for (idx, slot) in out.iter_mut().enumerate() {
                let row3 = (idx << hishift) as i32;
                if check_gutter {
                    let the_bit = r1_top + (r2_top << 1) + ((row3 >> (w - 1)) << 2);
                    if self.evolve_bit(the_bit, 0, the_bit) != 0 {
                        *slot = -1;
                        continue;
                    }
                }
                if check_undef && self.evolve_bit_shift(row1, row2, row3, w - 1) != 0 {
                    *slot = -1;
                    continue;
                }
                let r3_ext = if boundary_mirror {
                    row3 + (((row3 >> bs) & 1) << w)
                } else {
                    row3
                };
                let mut row4 = 0;
                for j in start_j..w {
                    row4 |= self.evolve_bit_shift(r1_ext, r2_ext, r3_ext, j - 1) << j;
                }
                *slot = row4;
            }
        } else {
            for (idx, slot) in out.iter_mut().enumerate() {
                *slot = self.evolve_row_high(row1, row2, (idx << hishift) as i32, bits);
            }
        }
    }

    pub fn gen_stat_counts(&self, row_order_weight: &mut [u32]) {
        let w = self.width;
        let stride = 2usize << w;
        let mut cnt = vec![0u32; 64 * stride];
        let s: usize = if self.symmetry == SYM_ODD {
            2
        } else if self.symmetry == SYM_EVEN {
            1
        } else {
            w + 2
        };
        for row1 in 0..2usize {
            for row2 in 0..2usize {
                for row3 in 0..2usize {
                    if self.evolve_bit(row1 as i32, row2 as i32, row3 as i32) == 0 {
                        let tail = (row1 << 4) + (row2 << 2) + row3;
                        let idx = tail * stride + 1;
                        cnt[idx] = cnt[idx].wrapping_add(1);
                    }
                }
            }
        }
        for nb in 0..w {
            let base = 1usize << nb;
            for row1 in 0..8usize {
                for row2 in 0..8usize {
                    for row3 in 0..8usize {
                        if nb == w - 1
                            && ((((row1 >> s) ^ row1) & 1) != 0
                                || (((row2 >> s) ^ row2) & 1) != 0
                                || (((row3 >> s) ^ row3) & 1) != 0)
                        {
                            continue;
                        }
                        let row4b = self.evolve_bit(row1 as i32, row2 as i32, row3 as i32);
                        let dst_tail = ((row1 & 3) << 4) + ((row2 & 3) << 2) + (row3 & 3);
                        let src_tail = ((row1 >> 1) << 4) + ((row2 >> 1) << 2) + (row3 >> 1);
                        let src_off = src_tail * stride + base;
                        let dst_off =
                            dst_tail * stride + (((base << 1) as isize + row4b as isize) as usize);
                        // SAFETY: `src_off + row4 < 64 * stride` and `dst_off + 2 * row4 < 64 * stride`
                        // because `base = 1 << nb`, `nb < w`, `row4 < base`, and `stride = 2 << w`.
                        unsafe {
                            let ptr = cnt.as_mut_ptr();
                            for row4 in 0..base {
                                let v = *ptr.add(src_off + row4);
                                let d = ptr.add(dst_off + (row4 << 1));
                                *d = (*d).wrapping_add(v);
                            }
                        }
                    }
                }
            }
        }
        let full = 1usize << w;
        for row1 in 0..4usize {
            for row2 in 0..4usize {
                for row3 in 0..4usize {
                    if self.symmetry != SYM_ASYM
                        || self.evolve_bit(
                            (row1 << 1) as i32,
                            (row2 << 1) as i32,
                            (row3 << 1) as i32,
                        ) == 0
                    {
                        let tail = (row1 << 4) + (row2 << 2) + row3;
                        let src = &cnt[tail * stride + full..tail * stride + full + full];
                        for (slot, &v) in row_order_weight.iter_mut().take(full).zip(src.iter()) {
                            *slot = slot.wrapping_add(v);
                        }
                    }
                }
            }
        }
    }
}

pub fn sort_rows(rows: &mut [u16], weights: &[u32]) {
    rows.sort_by(|&a, &b| weights[b as usize].cmp(&weights[a as usize]));
}

pub fn make_flip(width: usize) -> Vec<u16> {
    let n = 1usize << width;
    let w = width as u32;
    let mut flip = vec![0u16; n];
    for (the_row, slot) in flip.iter_mut().enumerate() {
        *slot = qfind_pure_rs::port::qfind_reverse_row(the_row as u16, w);
    }
    flip
}

pub fn gcd(a: i32, b: i32) -> i32 {
    qfind_pure_rs::port::qfind_gcd(a.unsigned_abs(), b.unsigned_abs()) as i32
}

pub fn smallest_divisor(b: i32) -> i32 {
    let mut c = 2;
    while b % c != 0 {
        c += 1;
    }
    c
}

#[derive(Clone)]
pub struct Phases {
    pub period: usize,
    pub fwd_off: [usize; MAXPERIOD],
    pub back_off: [usize; MAXPERIOD],
    pub double_off: [usize; MAXPERIOD],
    pub triple_off: [usize; MAXPERIOD],
    pub equiv_row: [[i32; MAXPERIOD]; 2],
}

impl Phases {
    pub fn new(period: usize, offset: usize) -> Self {
        let mut back_i = [-1i32; MAXPERIOD];
        let mut i = 0usize;
        loop {
            let mut j = offset;
            while j < period && back_i[(i + j) % period] >= 0 {
                j += 1;
            }
            if j == period {
                back_i[i] = (period - i) as i32;
                break;
            }
            back_i[i] = j as i32;
            i = (i + j) % period;
        }
        let mut back_off = [0usize; MAXPERIOD];
        let mut fwd_off = [0usize; MAXPERIOD];
        let mut double_off = [0usize; MAXPERIOD];
        let mut triple_off = [0usize; MAXPERIOD];
        for i in 0..period {
            back_off[i] = back_i[i] as usize;
        }
        for i in 0..period {
            fwd_off[(i + back_off[i]) % period] = back_off[i];
        }
        for i in 0..period {
            let j = (i + period - fwd_off[i]) % period;
            double_off[i] = fwd_off[i] + fwd_off[j];
        }
        for i in 0..period {
            let j = (i + period - fwd_off[i]) % period;
            triple_off[i] = fwd_off[i] + double_off[j];
        }

        let mut equiv_row = [[0i32; MAXPERIOD]; 2];
        let g = gcd(period as i32, offset as i32);
        if g > 1 {
            let make_eq = |max_factor: usize, dst: &mut [i32; MAXPERIOD]| {
                let mut temp = [0i32; MAXPERIOD];
                for i in 0..period {
                    let mut v = i as i32;
                    for _ in 0..max_factor {
                        v += back_off[(v as usize) % period] as i32;
                    }
                    v -= (offset * max_factor + i) as i32;
                    temp[i] = v;
                    dst[i] = v;
                }
                for (i, &tv) in temp.iter().enumerate().take(period) {
                    if tv > 0 {
                        dst[(i as i32 + tv) as usize] = -tv;
                    }
                }
            };
            let div1 = smallest_divisor(g);
            make_eq((period as i32 / div1) as usize, &mut equiv_row[0]);
            let mut div2 = g;
            while div2 % div1 == 0 {
                div2 /= div1;
            }
            if div2 != 1 {
                let d = smallest_divisor(div2);
                make_eq((period as i32 / d) as usize, &mut equiv_row[1]);
            } else {
                make_eq((period as i32 / div1) as usize, &mut equiv_row[1]);
            }
        }

        Self {
            period,
            fwd_off,
            back_off,
            double_off,
            triple_off,
            equiv_row,
        }
    }
}
