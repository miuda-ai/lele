//! Minimal lexicon-based G2P for tiny-voca, ported from the dizione data
//! format (`phonemizer/lexicon.tsv`, CMUdict-derived; symbol inventory from
//! dizione.symbols.SYMBOLS — append-only ids the model was trained on).
//!
//! Covers: dictionary words, punctuation, single digits spelled out, and
//! `<sp>` between words. Not covered (dizione-only features): number/date/
//! money normalization, homograph disambiguation (uses the first lexicon
//! entry), and the g2p.npz unknown-word model — those are future ports.
//!
//! Symbol ids (from dizione.symbols):
//!   specials `<pad> <bos> <eos> <sp> <unk>` = 0..5,
//!   punctuation `, . ? ! ; : " ' ( ) — …` = 5..17,
//!   consonants `p b t d k ɡ f v θ ð s z ʃ ʒ h m n ŋ l ɹ j w tʃ dʒ ɾ ʔ` = 17..43,
//!   vowels `ə ɐ ɚ ᵻ ɪ i iː ɛ æ ʌ ɑː ɔ ɔː ʊ uː ɜː eɪ aɪ ɔɪ oʊ aʊ iə oː
//!   ɑːɹ ɔːɹ oːɹ ɪɹ ɛɹ ʊɹ aɪɚ aɪə əl n̩` = 43..76.

pub const BOS: i64 = 1;
pub const EOS: i64 = 2;
pub const SP: i64 = 3;

const PUNCTUATION: &[&str] = &[",", ".", "?", "!", ";", ":", "\"", "'", "(", ")", "—", "…"];
const PHONES: &[&str] = &[
    // consonants
    "p", "b", "t", "d", "k", "ɡ", "f", "v", "θ", "ð", "s", "z", "ʃ", "ʒ", "h",
    "m", "n", "ŋ", "l", "ɹ", "j", "w", "tʃ", "dʒ", "ɾ", "ʔ",
    // vowels
    "ə", "ɐ", "ɚ", "ᵻ", "ɪ", "i", "iː", "ɛ", "æ", "ʌ", "ɑː", "ɔ", "ɔː", "ʊ",
    "uː", "ɜː", "eɪ", "aɪ", "ɔɪ", "oʊ", "aʊ", "iə", "oː", "ɑːɹ", "ɔːɹ", "oːɹ",
    "ɪɹ", "ɛɹ", "ʊɹ", "aɪɚ", "aɪə", "əl", "n̩",
];

fn symbol_id(sym: &str) -> Option<i64> {
    if let Some(i) = PUNCTUATION.iter().position(|p| *p == sym) {
        return Some((5 + i) as i64);
    }
    PHONES.iter().position(|p| *p == sym).map(|i| (17 + i) as i64)
}

const DIGIT_WORDS: [&str; 10] = [
    "zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine",
];


// ---------------------------------------------------------------------------
// Text normalization (numbers, money, time, ordinals) — ported from
// dizione.normalize (cardinal/ordinal/digits/year/pairs are faithful ports).
// ---------------------------------------------------------------------------

const ONES: [&str; 20] = [
    "zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten",
    "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen",
    "nineteen",
];
const TENS: [&str; 9] = [
    "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety", "",
];
const SCALES: [&str; 6] = [
    "thousand", "million", "billion", "trillion", "quadrillion", "quintillion",
];
const MONTHS: [&str; 12] = [
    "January", "February", "March", "April", "May", "June", "July", "August", "September",
    "October", "November", "December",
];

fn is_plural_word(w: &str) -> bool { w.ends_with('s') && w != "s" }

/// dizione `cardinal`: `1234` -> "one thousand two hundred thirty four".
fn cardinal(number: u64) -> String {
    if number < 20 {
        return ONES[number as usize].to_string();
    }
    if number < 100 {
        let (tens, ones) = (number / 10, number % 10);
        let mut s = TENS[(tens - 2) as usize].to_string();
        if ones != 0 {
            s.push(' ');
            s.push_str(ONES[ones as usize]);
        }
        return s;
    }
    if number < 1000 {
        let (hundreds, rest) = (number / 100, number % 100);
        let mut s = format!("{} hundred", ONES[hundreds as usize]);
        if rest != 0 {
            s.push(' ');
            s.push_str(&cardinal(rest));
        }
        return s;
    }
    if number >= 1000u64.pow(SCALES.len() as u32 + 1) {
        return digits_str(&number.to_string(), "zero");
    }
    let mut parts = Vec::new();
    let mut n = number;
    for power in (1..=SCALES.len()).rev() {
        let unit = 1000u64.pow(power as u32);
        let (count, rest) = (n / unit, n % unit);
        n = rest;
        if count != 0 {
            parts.push(format!("{} {}", cardinal(count), SCALES[(power - 1) as usize]));
        }
    }
    if n != 0 {
        parts.push(cardinal(n));
    }
    parts.join(" ")
}

const ORDINAL_IRREGULAR: [(&str, &str); 6] = [
    ("one", "first"),
    ("two", "second"),
    ("three", "third"),
    ("five", "fifth"),
    ("eight", "eighth"),
    ("nine", "ninth"),
    ];

/// dizione `ordinal` (of a cardinal string).
fn ordinal_words(words: &[&str]) -> String {
    let mut out: Vec<String> = words.iter().map(|w| w.to_string()).collect();
    if let Some(last) = out.last_mut() {
        let irregular = ORDINAL_IRREGULAR
            .iter()
            .find(|(w, _)| *w == last.as_str())
            .map(|(_, o)| o.to_string());
        *last = irregular.unwrap_or_else(|| {
            if let Some(stem) = last.strip_suffix('y') {
                format!("{stem}ieth")
            } else {
                format!("{last}th")
            }
        });
    }
    out.join(" ")
}

fn digits_str(text: &str, zero: &str) -> String {
    text.chars()
        .filter(|c| c.is_ascii_digit())
        .map(|c| {
            if c == '0' { zero.to_string() } else { ONES[c as usize - '0' as usize].to_string() }
        })
        .collect::<Vec<_>>()
        .join(" ")
}

/// dizione `year`: 1984 -> "nineteen eighty four", 2005 -> "two thousand five".
fn year_words(number: u64) -> String {
    if !(1000..=2999).contains(&number) {
        return cardinal(number);
    }
    let (high, low) = (number / 100, number % 100);
    if low == 0 {
        return if high % 10 == 0 { cardinal(number) } else { format!("{} hundred", cardinal(high)) };
    }
    if high == 20 && low < 10 {
        return format!("two thousand {}", ONES[low as usize]);
    }
    if low < 10 {
        format!("{} oh {}", cardinal(high), ONES[low as usize])
    } else {
        format!("{} {}", cardinal(high), cardinal(low))
    }
}

/// dizione `pairs`: model numbers — 4070 "forty seventy", 9001 "ninety oh one".
fn pairs_words(number: u64) -> String {
    let (high, low) = (number / 100, number % 100);
    if !(100..=9999).contains(&number) || (low == 0 && (high < 10 || high % 10 == 0)) {
        return cardinal(number);
    }
    if low == 0 {
        return format!("{} hundred", cardinal(high));
    }
    if low < 10 {
        format!("{} oh {}", cardinal(high), ONES[low as usize])
    } else {
        format!("{} {}", cardinal(high), cardinal(low))
    }
}

pub struct G2p {
    /// The lexicon file's text; `lexicon` indexes into it (zero copies).
    lexicon_text: String,
    /// `[word_start, word_end, phones_start, phones_end]` per entry, sorted by
    /// the word (ASCII-case-insensitively; the shipped file is pre-sorted).
    lexicon: Vec<[u32; 4]>,
    oov: crate::oov::Oov,
}

/// Lexicographic order over ASCII-lowercased bytes: the sort order of the
/// shipped lexicon (python's `word.lower()`, identical for its ASCII words).
fn cmp_word(a: &str, b: &str) -> std::cmp::Ordering {
    a.bytes()
        .map(|c| c.to_ascii_lowercase())
        .cmp(b.bytes().map(|c| c.to_ascii_lowercase()))
}



fn month_from_word(w: &str) -> Option<usize> {
    // dizione's _MONTH_PATTERN: full names + Jan|Feb|Mar|Apr|Jun|Jul|Aug|Sept|Sep|Oct|Nov|Dec
    let m = match w {
        "jan" | "january" => 1,
        "feb" | "february" => 2,
        "mar" | "march" => 3,
        "apr" | "april" => 4,
        "may" => 5,
        "jun" | "june" => 6,
        "jul" | "july" => 7,
        "aug" | "august" => 8,
        "sep" | "sept" | "september" => 9,
        "oct" | "october" => 10,
        "nov" | "november" => 11,
        "dec" | "december" => 12,
        _ => return None,
    };
    Some(m)
}

fn ordinal_suffix_of(n: u64) -> &'static str {
    if n % 100 >= 11 && n % 100 <= 13 {
        "th"
    } else {
        match n % 10 {
            1 => "st",
            2 => "nd",
            3 => "rd",
            _ => "th",
        }
    }
}

/// dizione `_date`: "March third" (or "the third of March" style is
/// dizione's alternative; we use the month-first form), plus the year.
fn date_words(month: usize, day: u64, year_digits: Option<&str>) -> Option<Vec<String>> {
    if !(1..=12).contains(&month) || !(1..=31).contains(&day) {
        return None;
    }
    let mut words = vec![MONTHS[month - 1].to_string()];
    words.push(ordinal_words(&cardinal(day).split(' ').collect::<Vec<_>>()));
    if let Some(y) = year_digits {
        let n: u64 = y.parse().unwrap_or(u64::MAX);
        if y.len() == 4 {
            words.push(year_words(n));
        } else {
            let mut c = cardinal(n);
            if n < 10 {
                c = format!("oh {c}");
            }
            words.push(c);
        }
    }
    Some(words)
}


impl G2p {
    /// Text -> normalized word list (dizione normalize's common cases):
    /// grouped integers, decimals, money, percent, times, ordinal suffixes,
    /// 4-digit years, model-style digit pairs. Letters pass through.
    pub fn normalize(text: &str) -> Vec<(bool, String)> {
        let mut words: Vec<(bool, String)> = Vec::new();
        let chars: Vec<char> = text.chars().collect();
        let mut i = 0usize;
        let is_digit = |c: char| c.is_ascii_digit();
        let is_word = |c: char| c.is_ascii_lowercase() || c.is_ascii_uppercase() || c == '\'';

        let push_word = |words: &mut Vec<(bool, String)>, w: &str| {
            for part in w.split_whitespace() {
                words.push((true, part.to_string()));
            }
        };

        while i < chars.len() {
            let c = chars[i];
            if is_word(c) {
                let start = i;
                while i < chars.len() && is_word(chars[i]) { i += 1; }
                words.push((true, chars[start..i].iter().collect::<String>().to_lowercase()));
                continue;
            }
            if c.is_ascii_digit() {
                let start = i;
                while i < chars.len() && is_digit(chars[i]) { i += 1; }
                let num_text: String = chars[start..i].iter().collect();

                // --- ordinal suffix (1st, 2nd, 3rd, 4th, 21st ...) ---
                let suffix: String = chars[i..].iter().take(2).collect();
                let ordinal_kind = match suffix.as_str() {
                    "st" | "ST" => Some(1u32),
                    "nd" | "ND" => Some(2),
                    "rd" | "RD" => Some(3),
                    "th" | "TH" => Some(0),
                    _ => None,
                };
                if let Some(kind) = ordinal_kind {
                    if let Ok(n) = num_text.parse::<u64>() {
                        let words_o = ordinal_words(&cardinal(n).split(' ').collect::<Vec<_>>());
                        push_word(&mut words, &words_o);
                        i += 2;
                        continue;
                    }
                    let _ = kind;
                }

                let n: u64 = num_text.parse().unwrap_or(u64::MAX);

                // --- money ($ / € / £ before the number) ---
                let mut sign = "";
                if i > 0 {
                    match chars[i - 1] {
                        '$' => sign = "dollar",
                        '€' => sign = "euro",
                        '£' => sign = "pound",
                        _ => {}
                    }
                }

                // --- decimal (3.14) ---
                if i < chars.len() && chars[i] == '.' && i + 1 < chars.len() && is_digit(chars[i + 1]) {
                    i += 1; // the dot
                    let dstart = i;
                    while i < chars.len() && is_digit(chars[i]) { i += 1; }
                    let frac: String = chars[dstart..i].iter().collect();
                    let whole = if sign.is_empty() { cardinal(n) } else { cardinal(n) };
                    push_word(&mut words, &whole);
                    push_word(&mut words, "point");
                    push_word(&mut words, &digits_str(&frac, "zero"));
                    if !sign.is_empty() {
                        // $3.14 -> "three point one four dollars" stays odd;
                        // the common case $12.99 (no "point") is handled in the
                        // money branch below.
                        words.push((true, sign.to_string()));
                        words.push((true, "cents".to_string()));
                    }
                    continue;
                }

                // --- comma grouping (1,234,567) ---
                if i < chars.len() && chars[i] == ',' && i + 1 < chars.len() && is_digit(chars[i + 1]) {
                    let mut all_grouped = true;
                    let mut j = i;
                    while j < chars.len() && is_digit(chars[j]) {
                        while j < chars.len() && (is_digit(chars[j]) || chars[j] == ',') { j += 1; }
                        if j < chars.len() && chars[j] == '.' {
                            all_grouped = false;
                            break;
                        }
                        if j < chars.len() && chars[j] == ',' && j + 1 < chars.len() && is_digit(chars[j + 1]) {
                            j += 1;
                        } else {
                            break;
                        }
                    }
                    if all_grouped {
                        let cleaned: String = num_text.chars().chain(
                            chars[start + num_text.len()..j].iter().filter(|c| **c != ',').map(|c| *c),
                        ).collect();
                        let _ = cleaned;
                        let full: String = chars[start..j].iter().filter(|c| **c != ',').collect();
                        let spoken = if !sign.is_empty() {
                            format!("{} {}", cardinal(full.parse::<u64>().unwrap_or(0)), sign)
                        } else {
                            cardinal(full.parse::<u64>().unwrap_or(0))
                        };
                        push_word(&mut words, &spoken);
                        i = j;
                        continue;
                    }
                }

                // --- time 3:14 ---
                if i < chars.len() && chars[i] == ':' && i + 1 < chars.len() && is_digit(chars[i + 1]) {
                    let dstart = i + 1;
                    let mut dend = dstart;
                    while dend < chars.len() && is_digit(chars[dend]) { dend += 1; }
                    let minutes = chars[dstart..dend].iter().collect::<String>();
                    if minutes.len() == 2 {
                        if n <= 12 {
                            push_word(&mut words, &cardinal(n));
                        } else {
                            push_word(&mut words, &pairs_words(n));
                        }
                        let m: u64 = minutes.parse().unwrap_or(0);
                        push_word(&mut words, &if m == 0 { "o'clock".to_string() } else { cardinal(m) });
                        i = dend;
                        continue;
                    }
                }

                // --- percent (50%) ---
                if i < chars.len() && chars[i] == '%' {
                    push_word(&mut words, &cardinal(n));
                    push_word(&mut words, "percent");
                    i += 1;
                    continue;
                }

                // --- bare number: 4-digit year vs pairs vs cardinal ---
                let spoken = if num_text.len() == 4 && (1000..=2999).contains(&n) && sign.is_empty() {
                    year_words(n)
                } else if sign.is_empty() {
                    pairs_words(n)
                } else {
                    format!("{} {}", cardinal(n), sign)
                };
                push_word(&mut words, &spoken);
                continue;
            }
            i += 1;
        }
        words
    }
}

impl G2p {
    /// Loads `phonemizer/lexicon.tsv` (`word<TAB>phones`, ~125k entries). The
    /// file ships sorted, so loading is one pass over the text building an
    /// offset index: no per-entry allocations, no hashing. (The old
    /// HashMap<String, String> load cost ~0.4s in SipHash + 250k String
    /// allocations - more than the model inference itself.)
    pub fn load(tsv_path: &str) -> Self {
        let lexicon_text = std::fs::read_to_string(tsv_path).unwrap_or_else(|e| panic!("open {tsv_path}: {e}"));
        let mut lexicon: Vec<[u32; 4]> = Vec::with_capacity(124_926);
        let mut pos = 0usize;
        for line in lexicon_text.split('\n') {
            if let Some((word, phones)) = line.split_once('\t') {
                let w0 = pos as u32;
                let w1 = w0 + word.len() as u32;
                let p0 = w1 + 1;
                let p1 = p0 + phones.len() as u32;
                lexicon.push([w0, w1, p0, p1]);
            }
            pos += line.len() + 1;
        }
        // The shipped file is sorted; sort defensively if it drifted.
        let sorted = lexicon.windows(2).all(|w| {
            let (a, b) = (
                &lexicon_text[w[0][0] as usize..w[0][1] as usize],
                &lexicon_text[w[1][0] as usize..w[1][1] as usize],
            );
            cmp_word(a, b) != std::cmp::Ordering::Greater
        });
        if !sorted {
            lexicon.sort_by(|a, b| {
                cmp_word(
                    &lexicon_text[a[0] as usize..a[1] as usize],
                    &lexicon_text[b[0] as usize..b[1] as usize],
                )
            });
        }
        let oov = crate::oov::Oov::load("models/tiny-voca/phonemizer/g2p_weights.bin")
            .or_else(|_| crate::oov::Oov::load("src/g2p_weights.bin"))
            .unwrap_or_else(|e| panic!("open g2p_weights.bin: {e}"));
        Self { lexicon_text, lexicon, oov }
    }

    /// Text -> (ids including BOS/EOS, parallel stress levels 0/1/2).
    pub fn phonemize(&self, text: &str) -> (Vec<i64>, Vec<i64>) {
        let mut syms: Vec<(i64, i64)> = vec![(BOS, 0)];
        let mut first_word = true;
        let toks = Self::normalize(text);
        let toks = Self::expand_dates(toks);
        for (is_word, token) in toks {
            if is_word {
                if token == "<sp>" {
                    syms.push((SP, 0));
                    continue;
                }
                let phones = match self.lookup(&token) {
                    Some(p) => p,
                    None => {
                        if token.chars().all(|c| c.is_ascii_digit()) {
                            let spoken = digits_str(&token, "zero");
                            syms.extend(self.tokenize_phones(&spoken));
                            continue;
                        }
                        // Unknown word: the g2p.npz model (letters -> ARPAbet,
                        // CTC greedy) -> IPA phones string.
                        let arpa = self.oov.predict_arpa(&token);
                        let arpa_refs: Vec<&str> = arpa.iter().copied().collect();
                        let mut phones = String::new();
                        for (ipa, stress) in crate::oov::arpa_to_ipa(&arpa_refs) {
                            match stress {
                                1 => phones.push('ˈ'),
                                2 => phones.push('ˌ'),
                                _ => {}
                            }
                            phones.push_str(&ipa);
                            phones.push(' ');
                        }
                        syms.extend(self.tokenize_phones(phones.trim()));
                        continue;
                    }
                };
                if !first_word {
                    syms.push((SP, 0));
                }
                syms.extend(self.tokenize_phones(&phones));
                first_word = false;
            } else {
                if let Some(id) = symbol_id(&token) {
                    syms.push((id, 0));
                }
            }
        }
        syms.push((EOS, 0));
        syms.into_iter().unzip()
    }


    /// Expands month abbreviations and numeric dates into spoken words.
    /// Tokens: (is_word, text). Returns the final word/punct token list.
    fn expand_dates(toks: Vec<(bool, String)>) -> Vec<(bool, String)> {
        let mut out: Vec<(bool, String)> = Vec::new();
        let mut i = 0usize;
        while i < toks.len() {
            let (is_word, ref txt) = toks[i];

            // month abbreviation -> full month name
            if is_word && txt.len() == 3 && month_from_word(txt).is_some() && txt != "may" {
                out.push((true, MONTHS[month_from_word(txt).unwrap() - 1].to_lowercase()));
                i += 1;
                continue;
            }

            // slash date: D / D [/ D]
            if !is_word
                && txt.chars().all(|c| c.is_ascii_digit())
                && i + 2 < toks.len()
                && toks[i + 1] == (false, "/".to_string())
                && toks[i + 2].1.chars().all(|c| c.is_ascii_digit())
            {
                let first: u64 = txt.parse().unwrap_or(u64::MAX);
                let second: u64 = toks[i + 2].1.parse().unwrap_or(u64::MAX);
                let mut third: Option<String> = None;
                let mut consumed = 3usize;
                if i + 4 < toks.len()
                    && toks[i + 3] == (false, "/".to_string())
                    && toks[i + 4].1.chars().all(|c| c.is_ascii_digit())
                {
                    third = Some(toks[i + 4].1.clone());
                    consumed = 5usize;
                }
                let mut month = first;
                let mut day = second;
                // US-style: month first unless impossible
                if first > 12 && second <= 12 {
                    month = second;
                    day = first;
                }
                if let Some(mut words) = date_words(month as usize, day, third.as_deref()) {
                    if !out.is_empty() && out.last().map(|(w, _)| *w).unwrap_or(false) {
                        out.push((true, "<sp>".to_string()));
                    }
                    for w in words {
                        out.push((true, w));
                    }
                    // mark month words so phonemize's OOV skip doesn't drop them —
                    // they're lexicon words anyway.
                    i += consumed;
                    continue;
                }
                let _ = (month, day);
            }

            // dot date: D . D . D(4) — day first
            if !is_word
                && txt.chars().all(|c| c.is_ascii_digit())
                && i + 4 < toks.len()
                && toks[i + 1] == (false, ".".to_string())
                && toks[i + 2].1.chars().all(|c| c.is_ascii_digit())
                && toks[i + 3] == (false, ".".to_string())
                && toks[i + 4].1.chars().all(|c| c.is_ascii_digit())
                && toks[i + 4].1.len() == 4
            {
                let d1: u64 = txt.parse().unwrap_or(u64::MAX);
                let d2: u64 = toks[i + 2].1.parse().unwrap_or(u64::MAX);
                let mut day = d1;
                let mut month = d2;
                if month > 12 && day <= 12 {
                    day = month;
                    month = d1;
                }
                if let Some(words) = date_words(month as usize, day, Some(&toks[i + 4].1)) {
                    if !out.is_empty() && out.last().map(|(w, _)| *w).unwrap_or(false) {
                        out.push((true, "<sp>".to_string()));
                    }
                    for w in words {
                        out.push((true, w));
                    }
                    i += 5;
                    continue;
                }
            }

            out.push((is_word, txt.clone()));
            i += 1;
        }
        out
    }

    fn lookup(&self, word: &str) -> Option<&str> {
        self.lexicon
            .binary_search_by(|e| cmp_word(&self.lexicon_text[e[0] as usize..e[1] as usize], word))
            .ok()
            .map(|i| {
                let e = &self.lexicon[i];
                &self.lexicon_text[e[2] as usize..e[3] as usize]
            })
    }

    /// Splits a lexicon phone string (`h ə l ˈoʊ`) into (id, stress) pairs,
    /// longest-match over the phone inventory, honouring ˈ/ˌ stress marks.
    fn tokenize_phones(&self, phones: &str) -> Vec<(i64, i64)> {
        let mut out = Vec::new();
        let mut rest = phones.trim();
        while !rest.is_empty() {
            let mut stress = 0i64;
            if let Some(r) = rest.strip_prefix('ˈ') {
                stress = 1;
                rest = r;
            } else if let Some(r) = rest.strip_prefix('ˌ') {
                stress = 2;
                rest = r;
            }
            let mut matched = None;
            for p in PHONES.iter() {
                if let Some(r) = rest.strip_prefix(p) {
                    matched = Some((symbol_id(p).unwrap_or(4), r));
                    break;
                }
            }
            match matched {
                Some((id, r)) => {
                    out.push((id, stress));
                    rest = r.trim_start();
                }
                None => {
                    // unknown phone token: drop one char and continue
                    let mut it = rest.char_indices();
                    it.next();
                    rest = match it.next() {
                        Some((i, _)) => &rest[i..],
                        None => "",
                    };
                }
            }
        }
        out
    }
}
