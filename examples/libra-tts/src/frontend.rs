//! Text front end: sentence/language splitting and utterance budgeting.
//! English reads directly; the lexicon/acronym hints of the Python frontend
//! are a quality add-on for proper names.

pub const MAX_SECONDS: f64 = 20.0;

fn script_count(s: &str, lo: char, hi: char) -> usize {
    s.chars().filter(|&c| c >= lo && c <= hi).count()
}

fn han_count(s: &str) -> usize {
    s.chars().filter(|c| ('一'..='鿿').contains(c) || *c == '々').count()
}

pub fn detect_language(text: &str) -> &'static str {
    let checks: &[(&str, char, char)] = &[
        ("ja", '぀', 'ヿ'),
        ("ko", '가', '힯'),
        ("zh", '一', '鿿'),
        ("hi", 'ऀ', 'ॣ'),
        ("pa", '਀', '੿'),
        ("bn", 'ঀ', '৿'),
        ("ur", 'ٹ', 'ۿ'),
        ("ru", 'Ѐ', 'ӿ'),
    ];
    for (lang, lo, hi) in checks {
        if script_count(text, *lo, *hi) > 0 {
            return lang;
        }
    }
    "en"
}

fn is_abbrev_end(s: &str) -> bool {
    const ABBREV: &[&str] = &[
        "mr", "mrs", "ms", "dr", "st", "prof", "sr", "jr", "vs", "etc", "e.g", "i.e", "no", "fig", "vol", "mt", "approx",
    ];
    if !s.ends_with('.') {
        return false;
    }
    let last = s.split_whitespace().last().unwrap_or("");
    let w = &last[..last.len() - 1];
    (w.len() == 1 && w.chars().all(|c| c.is_uppercase()))
        || ABBREV.contains(&w.to_lowercase().as_str())
        || (w.contains('.') && w.split('.').all(|x| x.len() == 1))
}

pub fn sentences(text: &str) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    let mut cur = String::new();
    let mut sentence_end = false;
    for c in text.trim().chars() {
        cur.push(c);
        if ".!?…".contains(c) {
            sentence_end = true;
            while let Some(&nc) = text.trim()[cur.len()..].chars().collect::<Vec<_>>().first() {
                if "\"'”’)］]".contains(nc) || ".!?…".contains(nc) {
                    cur.push(nc);
                } else {
                    break;
                }
            }
        } else if "。！？؟।॥".contains(c) {
            sentence_end = true;
            while let Some(&nc) = text.trim()[cur.len()..].chars().collect::<Vec<_>>().first() {
                if "」』”’)）".contains(nc) {
                    cur.push(nc);
                } else {
                    break;
                }
            }
        }
        if sentence_end {
            let s = cur.trim().to_string();
            if !s.is_empty() && !out.is_empty() && is_abbrev_end(out.last().unwrap()) {
                out.last_mut().unwrap().push(' ');
                out.last_mut().unwrap().push_str(&s);
            } else if !s.is_empty() {
                out.push(s);
            }
            cur.clear();
            sentence_end = false;
        }
    }
    let tail = cur.trim().to_string();
    if !tail.is_empty() {
        if !out.is_empty() && is_abbrev_end(out.last().unwrap()) {
            out.last_mut().unwrap().push(' ');
            out.last_mut().unwrap().push_str(&tail);
        } else {
            out.push(tail);
        }
    }
    out
}

pub fn sentence_language(s: &str, ja: bool, ur: bool) -> Option<&'static str> {
    let mut counts: Vec<(&'static str, usize)> = vec![
        ("ko", script_count(s, '가', '힯')),
        ("hi", script_count(s, 'ऀ', 'ॣ')),
        ("pa", script_count(s, '਀', '੿')),
        ("bn", script_count(s, 'ঀ', '৿')),
        ("ar", script_count(s, '؀', 'ۿ')),
        ("ru", script_count(s, 'Ѐ', 'ӿ')),
        ("zh", han_count(s)),
        ("en", s.chars().filter(|c| c.is_ascii_alphabetic()).count()),
    ];
    if ja || script_count(s, '぀', 'ヿ') > 0 {
        for c in counts.iter_mut() {
            if c.0 == "zh" {
                c.1 += script_count(s, '぀', 'ヿ');
            }
        }
    }
    if ur {
        // Arabic-script letters only Urdu uses tilt the call.
        if s.chars().any(|c| "ٹڈڑںےۓہھ".contains(c)) {
            for c in counts.iter_mut() {
                if c.0 == "ar" {
                    c.1 += 1000;
                }
            }
        }
    }
    counts.sort_by_key(|(_, c)| std::cmp::Reverse(*c));
    let (lang, n) = counts[0];
    if n == 0 {
        return None;
    }
    Some(if lang == "ar" && ur { "ur" } else { lang })
}

pub fn language_runs(text: &str) -> Vec<(&'static str, String)> {
    let ja = script_count(text, '぀', 'ヿ') > 0;
    let ur = text.chars().any(|c| "ٹڈڑںےۓہھ".contains(c));
    let mut runs: Vec<(&'static str, Vec<String>)> = Vec::new();
    let mut lead: Vec<String> = Vec::new();
    for line in text.lines() {
        for s in sentences(line) {
            let lang = sentence_language(&s, ja, ur);
            match lang {
                None if runs.is_empty() => lead.push(s),
                None => runs.last_mut().unwrap().1.push(s),
                Some(l) => {
                    if let Some(last) = runs.last_mut() {
                        if last.0 == l {
                            last.1.push(s);
                            continue;
                        }
                    }
                    let mut texts = std::mem::take(&mut lead);
                    texts.push(s);
                    runs.push((l, texts));
                }
            }
        }
    }
    if runs.len() <= 1 {
        let lang = runs.first().map(|(l, _)| *l).unwrap_or_else(|| detect_language(text));
        let joined = runs
            .first()
            .map(|(_, p)| p.join(" "))
            .unwrap_or_else(|| text.to_string());
        return if text.trim().is_empty() { vec![] } else { vec![(lang, joined)] };
    }
    runs.into_iter()
        .map(|(l, p)| (l, p.join(if l == "ja" || l == "zh" { "" } else { " " })))
        .collect()
}

fn pieces(s: &str, budget: usize) -> Vec<String> {
    if s.chars().count() <= budget {
        return vec![s.to_string()];
    }
    let mut parts: Vec<String> = Vec::new();
    let mut cur = String::new();
    for c in s.chars() {
        cur.push(c);
        if ",;:，、；：".contains(c) {
            parts.push(std::mem::take(&mut cur));
        }
    }
    if !cur.is_empty() {
        parts.push(cur);
    }
    parts.retain(|p| !p.trim().is_empty());
    if parts.len() <= 1 {
        let s = parts.first().cloned().unwrap_or_else(|| s.to_string());
        let mut out = Vec::new();
        let mut cur = String::new();
        for w in s.split(' ') {
            if !cur.is_empty() && cur.chars().count() + w.chars().count() + 1 > budget {
                out.push(std::mem::take(&mut cur));
            }
            if cur.is_empty() {
                cur = w.to_string();
            } else {
                cur.push(' ');
                cur.push_str(w);
            }
        }
        if !cur.is_empty() {
            out.push(cur);
        }
        return out;
    }
    let mut out = Vec::new();
    for p in parts {
        if p.chars().count() > budget {
            out.extend(pieces(&p, budget));
        } else {
            out.push(p);
        }
    }
    out
}

pub fn split_utterances(text: &str, chars_per_second: f64, max_seconds: f64) -> Vec<String> {
    let budget = ((chars_per_second * max_seconds) as usize).max(20);
    let mut units = Vec::new();
    for s in sentences(text) {
        units.extend(pieces(&s, budget));
    }
    let mut out: Vec<String> = Vec::new();
    let mut cur = String::new();
    for u in units {
        let cjk = u.chars().next().map(|c| ('぀'..='ヿ').contains(&c) || ('一'..='鿿').contains(&c)).unwrap_or(false);
        let sep = if cjk { "" } else { " " };
        if !cur.is_empty() && cur.chars().count() + sep.chars().count() + u.chars().count() > budget {
            out.push(std::mem::take(&mut cur));
        }
        if cur.is_empty() {
            cur = u;
        } else {
            cur.push_str(sep);
            cur.push_str(&u);
        }
    }
    if !cur.is_empty() {
        out.push(cur);
    }
    out
}
