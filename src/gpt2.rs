//! HF `GPT-2` / `qwen2` BPE pre-tokenizer splitter — band B3 `PH-305b` parity.
//!
//! Reference regex (leftmost-first alternation):
//!
//! ```text
//! (?i:'s|'t|'re|'ve|'m|'ll|'d)
//! | [^\r\n\p{L}\p{N}]?\p{L}+
//! | \p{N}{1,3}
//! |  ?[^\s\p{L}\p{N}]+[\r\n]*
//! | \s*[\r\n]+
//! | \s+(?!\S)
//! | \s+
//! ```
//!
//! Implemented with `std` only (no `regex`/dep): `is_alphabetic`≈`\p{L}`,
//! `is_numeric`≈`\p{N}`, `is_whitespace`≈`\s`. Qwen2 reuses the GPT-2 pattern
//! **except the digits alternative**: HF `qwen2` `tokenizer.json` pins `\p{N}`
//! (one digit per piece), not `\p{N}{1,3}` — see [`qwen2_pre_split`].
//! Byte-encoding (`ByteEncoder`) is applied by the caller **after** this split, so
//! a leading single space attaches to the following word — the whole point of the
//! pattern. The matcher backtracks across alternatives exactly as the regex engine
//! would: for a given start position we try each alternative in order and take the
//! first that yields a non-empty match.

/// True for a `\r`/`\n` newline character.
fn is_nl(c: char) -> bool {
    c == '\r' || c == '\n'
}

/// True for a `[^\r\n\p{L}\p{N}]` character (not newline, not letter, not number).
fn is_pseudo_other(c: char) -> bool {
    !is_nl(c) && !c.is_alphabetic() && !c.is_numeric()
}

/// True for a `[^\s\p{L}\p{N}]` character (not whitespace, not letter, not number).
fn is_punct(c: char, marks: bool) -> bool {
    !c.is_whitespace() && !c.is_alphabetic() && !c.is_numeric() && !(marks && is_mark(c))
}

/// Approximate `\p{M}` (combining marks: Mn/Mc/Me). Rust std exposes no Unicode general
/// category, so this covers the common mark blocks; it is a heuristic, not a full table.
fn is_mark(c: char) -> bool {
    let u = c as u32;
    matches!(u,
        0x0300..=0x036F | 0x0483..=0x0489 | 0x0591..=0x05C7 | 0x0610..=0x061A |
        0x064B..=0x065F | 0x0670 | 0x06D6..=0x06DC | 0x06DF..=0x06E4 | 0x06E7..=0x06E8 |
        0x06EA..=0x06ED | 0x0711 | 0x0730..=0x074A | 0x07A6..=0x07B0 | 0x07EB..=0x07F3 |
        0x0816..=0x082D | 0x0859..=0x085B | 0x08D3..=0x08FF | 0x0900..=0x0903 |
        0x093A..=0x094F | 0x0951..=0x0957 | 0x0962..=0x0963 | 0x0981..=0x0983 |
        0x09BC | 0x09BE..=0x09C4 | 0x09C7..=0x09C8 | 0x09CB..=0x09CD | 0x09D7 |
        0x09E2..=0x09E3 | 0x0A01..=0x0A03 | 0x0A3C | 0x0A3E..=0x0A42 |
        0x0A47..=0x0A48 | 0x0A4B..=0x0A4D | 0x0A51 | 0x0A70..=0x0A71 | 0x0A75 |
        0x0A81..=0x0A83 | 0x0ABC | 0x0ABE..=0x0AC5 | 0x0AC7..=0x0AC9 |
        0x0ACB..=0x0ACD | 0x0AE2..=0x0AE3 | 0x0AFA..=0x0AFF | 0x0B01..=0x0B03 |
        0x0B3C | 0x0B3E..=0x0B44 | 0x0B47..=0x0B48 | 0x0B4B..=0x0B4D |
        0x0B55..=0x0B57 | 0x0B62..=0x0B63 | 0x0B82 | 0x0BBE..=0x0BC2 |
        0x0BC6..=0x0BC8 | 0x0BCA..=0x0BCD | 0x0BD7 | 0x0C00..=0x0C04 |
        0x0C3E..=0x0C44 | 0x0C46..=0x0C48 | 0x0C4A..=0x0C4D | 0x0C55..=0x0C56 |
        0x0C62..=0x0C63 | 0x0C81..=0x0C83 | 0x0CBC | 0x0CBE..=0x0CC4 |
        0x0CC6..=0x0CC8 | 0x0CCA..=0x0CCD | 0x0CD5..=0x0CD6 | 0x0CE2..=0x0CE3 |
        0x0D00..=0x0D03 | 0x0D3B..=0x0D3C | 0x0D3E..=0x0D44 | 0x0D46..=0x0D48 |
        0x0D4A..=0x0D4D | 0x0D57 | 0x0D62..=0x0D63 | 0x0D81..=0x0D83 | 0x0DCA |
        0x0DCF..=0x0DD4 | 0x0DD6 | 0x0DD8..=0x0DDF | 0x0DF2..=0x0DF3 |
        0x0E31 | 0x0E34..=0x0E3A | 0x0E47..=0x0E4E | 0x0EB1 | 0x0EB4..=0x0EBC |
        0x0EC8..=0x0ECD | 0x0F18..=0x0F19 | 0x0F35 | 0x0F37 | 0x0F39 | 0x0F3E..=0x0F3F |
        0x0F71..=0x0F84 | 0x0F86..=0x0F87 | 0x0F8D..=0x0F97 | 0x0F99..=0x0FBC |
        0x0FC6 | 0x102B..=0x103E | 0x1056..=0x1059 | 0x105E..=0x1060 |
        0x1062..=0x1064 | 0x1067..=0x106D | 0x1071..=0x1074 | 0x1082..=0x108D |
        0x108F | 0x109A..=0x109D | 0x135D..=0x135F | 0x1712..=0x1714 |
        0x1732..=0x1734 | 0x1752..=0x1753 | 0x1772..=0x1773 | 0x17B4..=0x17D3 |
        0x17DD | 0x180B..=0x180D | 0x1885..=0x1886 | 0x18A9 | 0x1920..=0x192B |
        0x1930..=0x193B | 0x1A17..=0x1A1B | 0x1A55..=0x1A5E | 0x1A60..=0x1A7C |
        0x1A7F | 0x1AB0..=0x1AFF | 0x1B00..=0x1B04 | 0x1B34..=0x1B44 |
        0x1B6B..=0x1B73 | 0x1B80..=0x1B82 | 0x1BA1..=0x1BAD | 0x1BE6..=0x1BF3 |
        0x1C24..=0x1C37 | 0x1CD0..=0x1CE8 | 0x1CED | 0x1CF4 | 0x1CF7..=0x1CF9 |
        0x1DC0..=0x1DFF | 0x20D0..=0x20F0 | 0x2CEF..=0x2CF1 | 0x2D7F | 0x2DE0..=0x2DFF |
        0x302A..=0x302F | 0x3099..=0x309A | 0xA66F..=0xA67D | 0xA69E..=0xA69F |
        0xA6F0..=0xA6F1 | 0xA802 | 0xA806 | 0xA80B | 0xA823..=0xA827 |
        0xA880..=0xA881 | 0xA8B4..=0xA8C5 | 0xA8E0..=0xA8F1 | 0xA8FF |
        0xA926..=0xA92D | 0xA947..=0xA953 | 0xA980..=0xA983 | 0xA9B3..=0xA9C0 |
        0xA9E5 | 0xAA29..=0xAA36 | 0xAA43 | 0xAA4C..=0xAA4D | 0xAA7B..=0xAA7D |
        0xAAB0 | 0xAAB2..=0xAAB4 | 0xAAB7..=0xAAB8 | 0xAABE..=0xAABF | 0xAAC1 |
        0xAAEB..=0xAAEF | 0xAAF5..=0xAAF6 | 0xABE3..=0xABEA | 0xABEC..=0xABED |
        0xFB1E | 0xFE00..=0xFE0F | 0xFE20..=0xFE2F)
}

/// The lowercase contraction tails the first alternative matches after `'`.
const CONTRACTIONS: [&str; 7] = ["s", "t", "re", "ve", "m", "ll", "d"];

/// Alternative 1 length at `i` (with apostrophe) if a contraction tail follows, else 0.
fn contraction(cs: &[char], i: usize) -> usize {
    if cs[i] != '\'' {
        return 0;
    }
    let mut low = String::new();
    let mut j = i + 1;
    // char count, not byte count — a multibyte prefix char must not truncate early
    while j < cs.len() && low.chars().count() < 2 {
        let c = cs[j];
        if c.is_alphabetic() {
            low.extend(c.to_lowercase());
            j += 1;
        } else {
            break;
        }
    }
    let mut best = 0usize; // in chars
    let low_chars: Vec<char> = low.chars().collect();
    for k in CONTRACTIONS {
        let kc: Vec<char> = k.chars().collect();
        if low_chars.len() >= kc.len() && low_chars[..kc.len()] == kc[..] && kc.len() > best {
            best = kc.len();
        }
    }
    if best == 0 {
        0
    } else {
        best + 1
    }
}

/// `\p{L}` for the qwen2 pattern, `[\p{L}\p{M}]` for qwen35/qwen4 (`marks`).
fn is_letter(c: char, marks: bool) -> bool {
    c.is_alphabetic() || (marks && is_mark(c))
}

/// Alternative 2 length at `i`: `[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+` (optional one prefix
/// char, then one or more letters). Returns the match length, or 0 if no letters follow.
fn letters_with_optional_prefix(cs: &[char], i: usize, marks: bool) -> usize {
    let n = cs.len();
    // case a: starts directly on a letter
    if i < n && is_letter(cs[i], marks) {
        let mut j = i;
        while j < n && is_letter(cs[j], marks) {
            j += 1;
        }
        return j - i;
    }
    // case b: optional single [^\r\n LN] prefix, then a letter
    if i < n && is_pseudo_other(cs[i]) {
        let j = i + 1;
        if j < n && is_letter(cs[j], marks) {
            let mut k = j;
            while k < n && is_letter(cs[k], marks) {
                k += 1;
            }
            return k - i;
        }
    }
    0
}

/// Split `text` into the pieces the **GPT-2** pre-tokenizer would hand to BPE
/// (digits grouped in runs of up to three: `\p{N}{1,3}`).
pub fn gpt2_pre_split(text: &str) -> Vec<String> {
    pre_split(text, 3, false)
}

/// Split `text` into the pieces the HF **qwen2** pre-tokenizer would hand to
/// BPE: same alternation as GPT-2 but `\p{N}` — every digit is its own piece.
pub fn qwen2_pre_split(text: &str) -> Vec<String> {
    pre_split(text, 1, false)
}

/// Split `text` for the **qwen35/qwen4** pre-tokenizer: qwen2's alternation with
/// `[\p{L}\p{M}]+` (combining marks stay inside the letter run).
pub fn qwen35_pre_split(text: &str) -> Vec<String> {
    pre_split(text, 1, true)
}

/// Shared splitter; `digit_max` is the `\p{N}` repetition cap (3 = GPT-2, 1 = Qwen2)
/// and `marks` folds `\p{M}` into the letter class.
fn pre_split(text: &str, digit_max: usize, marks: bool) -> Vec<String> {
    let cs: Vec<char> = text.chars().collect();
    let n = cs.len();
    let mut out = Vec::new();
    let mut i = 0;
    while i < n {
        // A: contraction ('s|'t|'re|'ve|'m|'ll|'d, case-insensitive tail)
        let len = contraction(&cs, i);
        if len > 0 {
            out.push(cs[i..i + len].iter().collect());
            i += len;
            continue;
        }
        // B: [^\r\n LN]?L+  (this is what attaches a single leading space to a word)
        let len = letters_with_optional_prefix(&cs, i, marks);
        if len > 0 {
            out.push(cs[i..i + len].iter().collect());
            i += len;
            continue;
        }
        // C: N{1,digit_max}
        if cs[i].is_numeric() {
            let end = (i + digit_max).min(n);
            let mut j = i;
            while j < end && cs[j].is_numeric() {
                j += 1;
            }
            out.push(cs[i..j].iter().collect());
            i = j;
            continue;
        }
        // D:  ?[^ LN]+[\r\n]*
        {
            let mut j = i;
            if j < n && cs[j] == ' ' {
                j += 1;
            }
            if j < n && is_punct(cs[j], marks) {
                while j < n && is_punct(cs[j], marks) {
                    j += 1;
                }
                while j < n && is_nl(cs[j]) {
                    j += 1;
                }
                out.push(cs[i..j].iter().collect());
                i = j;
                continue;
            }
        }
        // E / F / G: whitespace handling, in the regex's alternation order
        if cs[i].is_whitespace() {
            let mut run = i;
            while run < n && cs[run].is_whitespace() {
                run += 1;
            }
            // E: \s*[\r\n]+  → through the last newline in the run
            if let Some(l) = (i..run).rev().find(|&k| is_nl(cs[k])) {
                out.push(cs[i..=l].iter().collect());
                i = l + 1;
                continue;
            }
            // F: \s+(?!\S)  → all of the run at end-of-string ...
            if run == n {
                out.push(cs[i..run].iter().collect());
                i = run;
                continue;
            }
            // ... otherwise greedy match backtracks by one so the next
            // iteration can attach the last space to a following word (B)
            if run - i >= 2 {
                out.push(cs[i..run - 1].iter().collect());
                i = run - 1;
                continue;
            }
            // G: \s+  → a single space before a non-space
            out.push(cs[i..i + 1].iter().collect());
            i += 1;
            continue;
        }
        // Fallback: single char (covers a lone `'` that was not a contraction tail).
        out.push(cs[i..i + 1].iter().collect());
        i += 1;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn multibyte_contraction_tail_does_not_panic() {
        // Regression: slicing a multibyte-first-char accumulator at byte offsets
        // panicked ("end byte index 1 is not a char boundary").
        assert_eq!(qwen2_pre_split("витягти").join(""), "витягти");
        assert_eq!(qwen2_pre_split("don'я").join(""), "don'я");
        assert_eq!(
            qwen2_pre_split("Яка ймовірність витягти червону?").join(""),
            "Яка ймовірність витягти червону?"
        );
        assert_eq!(qwen2_pre_split("ə's curve")[0], "ə");
    }

    #[test]
    fn hello_world_matches_gpt2() {
        assert_eq!(
            gpt2_pre_split("Hello, world!"),
            vec!["Hello", ",", " world", "!"]
        );
    }

    #[test]
    fn contractions_split_out() {
        assert_eq!(gpt2_pre_split("don't"), vec!["don", "'t"]);
        assert_eq!(gpt2_pre_split("it's"), vec!["it", "'s"]);
        assert_eq!(gpt2_pre_split("we'll"), vec!["we", "'ll"]);
    }

    #[test]
    fn digits_grouped_in_threes() {
        assert_eq!(gpt2_pre_split("1234567"), vec!["123", "456", "7"]);
        assert_eq!(gpt2_pre_split("a12b"), vec!["a", "12", "b"]);
    }

    #[test]
    fn qwen2_splits_each_digit_alone() {
        // HF qwen2 tokenizer.json pins the digits alternative to \p{N} (no {1,3}).
        assert_eq!(
            qwen2_pre_split("1234567"),
            vec!["1", "2", "3", "4", "5", "6", "7"]
        );
        assert_eq!(qwen2_pre_split("a12b"), vec!["a", "1", "2", "b"]);
        assert_eq!(
            qwen2_pre_split("2+2="),
            vec!["2", "+", "2", "="],
            "digit runs never join across punctuation in either split"
        );
    }

    #[test]
    fn leading_space_attaches_to_word() {
        assert_eq!(gpt2_pre_split(" hi"), vec![" hi"]);
    }

    #[test]
    fn newline_groups_are_their_own_piece() {
        assert_eq!(gpt2_pre_split("a\n\nb"), vec!["a", "\n\n", "b"]);
    }

    #[test]
    fn symbol_runs_collapse() {
        assert_eq!(gpt2_pre_split("!!"), vec!["!!"]);
    }

    // The cases below were verified against llama.cpp on the real Qwen4 vocab
    // (pure-C++ oracle, `\s+(?!\S)` backtracks by one so the last space can
    // attach to the next word).
    #[test]
    fn qwen35_whitespace_matches_oracle() {
        assert_eq!(
            qwen35_pre_split("multiple   spaces"),
            vec!["multiple", "  ", " spaces"]
        );
        assert_eq!(
            qwen35_pre_split("  x\n  y"),
            vec![" ", " x", "\n", " ", " y"]
        );
        assert_eq!(qwen35_pre_split(" x"), vec![" x"]);
        assert_eq!(qwen35_pre_split("  "), vec!["  "]);
        assert_eq!(qwen35_pre_split("a 5"), vec!["a", " ", "5"]);
        assert_eq!(qwen35_pre_split("5x"), vec!["5", "x"]);
    }

    #[test]
    fn qwen35_letters_keep_multibyte_and_marks() {
        assert_eq!(qwen35_pre_split("你好"), vec!["你好"]);
        assert_eq!(qwen35_pre_split("Привіт"), vec!["Привіт"]);
        // e + combining acute stays inside the letter run ([\p{L}\p{M}]+).
        assert_eq!(qwen35_pre_split("e\u{0301}x"), vec!["e\u{0301}x"]);
    }
}
