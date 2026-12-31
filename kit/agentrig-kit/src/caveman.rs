use serde::Serialize;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CavemanMode {
    Lite,
    Full,
    Ultra,
}

impl CavemanMode {
    pub fn parse(s: &str) -> Result<Self, String> {
        match s.trim().to_ascii_lowercase().as_str() {
            "lite" => Ok(Self::Lite),
            "full" | "default" | "standard" => Ok(Self::Full),
            "ultra" | "caveman" => Ok(Self::Ultra),
            other => Err(format!("unknown caveman mode '{}' (expected lite|full|ultra)", other)),
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Lite => "lite",
            Self::Full => "full",
            Self::Ultra => "ultra",
        }
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct CavemanStats {
    pub mode: String,
    pub orig_chars: usize,
    pub comp_chars: usize,
    pub orig_est_tokens: usize,
    pub comp_est_tokens: usize,
    pub saved_pct: f64,
    pub preserved_spans: usize,
}

#[derive(Debug, Clone, Serialize)]
pub struct CavemanResult {
    pub text: String,
    pub stats: CavemanStats,
}

fn estimate_tokens(chars: usize) -> usize {
    if chars == 0 {
        0
    } else {
        (chars + 3) / 4
    }
}

fn pick_sentinel_prefix(input: &str) -> String {
    let mut prefix = String::from("CVMSPANA");
    while input.contains(&prefix) {
        prefix.push('X');
    }
    prefix
}

fn make_token(prefix: &str, idx: usize) -> String {
    format!("{}{}Z", prefix, idx)
}

fn protect_spans(input: &str, prefix: &str) -> (String, Vec<String>) {
    let mut spans: Vec<String> = Vec::new();
    let mut out = String::with_capacity(input.len());
    let bytes = input.as_bytes();
    let n = bytes.len();
    let mut i = 0usize;

    let push_span = |spans: &mut Vec<String>, s: &str, out: &mut String| {
        let idx = spans.len();
        spans.push(s.to_string());
        out.push_str(&make_token(prefix, idx));
    };

    while i < n {
        // 1. Fenced code block ```...``` at start of line (or preceded by whitespace)
        if i + 2 < n
            && &bytes[i..i + 3] == b"```"
            && (i == 0 || bytes[i - 1] == b'\n' || bytes[i - 1] == b' ')
        {
            let start = i;
            i += 3;
            // advance past opening info line
            while i < n && bytes[i] != b'\n' {
                i += 1;
            }
            if i < n {
                i += 1;
            }
            let mut closed = false;
            while i < n {
                if i + 2 < n && &bytes[i..i + 3] == b"```" && (bytes[i - 1] == b'\n' || i == start + 3) {
                    i += 3;
                    while i < n && bytes[i] != b'\n' {
                        i += 1;
                    }
                    closed = true;
                    break;
                }
                i += 1;
            }
            let end = if closed { i } else { n };
            push_span(&mut spans, &input[start..end], &mut out);
            i = end;
            continue;
        }

        // 2. Inline backtick code span `...` on single line
        if bytes[i] == b'`' {
            let start = i;
            let mut j = i + 1;
            while j < n && bytes[j] != b'`' && bytes[j] != b'\n' {
                j += 1;
            }
            if j < n && bytes[j] == b'`' {
                push_span(&mut spans, &input[start..=j], &mut out);
                i = j + 1;
                continue;
            }
        }

        // 3. URLs https:// or http://
        if (input[i..].starts_with("https://") || input[i..].starts_with("http://"))
            && (i == 0 || !bytes[i - 1].is_ascii_alphanumeric())
        {
            let start = i;
            while i < n
                && !bytes[i].is_ascii_whitespace()
                && !matches!(bytes[i], b')' | b']' | b'>' | b'"' | b'\'')
            {
                i += 1;
            }
            // strip trailing punctuation from URL unless '/'
            while i > start && matches!(bytes[i - 1], b'.' | b',' | b';' | b':') {
                i -= 1;
            }
            push_span(&mut spans, &input[start..i], &mut out);
            continue;
        }

        // 4. Compact single-line numeric vectors / JSON snippets `[...]` or `{...}`
        if (bytes[i] == b'[' || bytes[i] == b'{') && (i == 0 || bytes[i - 1] != b'[') {
            let open = bytes[i];
            let close = if open == b'[' { b']' } else { b'}' };
            let mut j = i + 1;
            let mut depth = 1usize;
            let mut has_data = false;
            while j < n && j - i <= 240 && bytes[j] != b'\n' && depth > 0 {
                if bytes[j] == open {
                    depth += 1;
                } else if bytes[j] == close {
                    depth -= 1;
                } else if bytes[j].is_ascii_digit() || matches!(bytes[j], b'"' | b':' | b'=') {
                    has_data = true;
                }
                j += 1;
            }
            // Skip protecting markdown links `[label](url)` label text if followed by `(`
            let is_md_link = open == b'[' && j < n && bytes[j] == b'(';
            if depth == 0 && has_data && !is_md_link {
                push_span(&mut spans, &input[i..j], &mut out);
                i = j;
                continue;
            }
        }

        // 5. CLI flags `--foo`, file paths `a/b.py`, numeric tokens `>=0.24`, `ALL_CAPS_VARS`
        if !bytes[i].is_ascii_whitespace()
            && (i == 0 || bytes[i - 1].is_ascii_whitespace() || matches!(bytes[i - 1], b'(' | b'=' | b':' | b','))
        {
            let mut j = i;
            while j < n
                && !bytes[j].is_ascii_whitespace()
                && !matches!(bytes[j], b')' | b']' | b',' | b';')
            {
                j += 1;
            }
            // trim trailing sentence dot if token isn't an extension
            let mut end = j;
            while end > i && matches!(bytes[end - 1], b'.' | b':' | b'!' | b'?') {
                end -= 1;
            }
            if end > i {
                let tok = &input[i..end];
                if should_protect_token(tok) {
                    push_span(&mut spans, tok, &mut out);
                    i = end;
                    continue;
                }
            }
        }

        // Copy one UTF-8 char
        let ch = input[i..].chars().next().unwrap();
        out.push(ch);
        i += ch.len_utf8();
    }

    (out, spans)
}

fn should_protect_token(tok: &str) -> bool {
    if tok.starts_with("--") && tok.len() >= 3 {
        return true;
    }
    if tok.contains('/') && tok.len() >= 3 && !tok.starts_with('/') {
        return true;
    }
    if tok.starts_with('/') && tok.len() >= 4 && tok.matches('/').count() >= 1 {
        return true;
    }
    if tok.contains("::") || tok.contains("->") || tok.contains("=>") {
        return true;
    }
    if tok.len() >= 4
        && tok.chars().all(|c| c.is_ascii_uppercase() || c.is_ascii_digit() || c == '_')
        && tok.contains('_')
    {
        return true;
    }
    if tok.contains('.') {
        let lower = tok.to_ascii_lowercase();
        for ext in [
            ".rs", ".py", ".yml", ".yaml", ".json", ".glb", ".gltf", ".png", ".jpg", ".mjs",
            ".js", ".ts", ".sh", ".gd", ".cs", ".toml", ".md", ".usda", ".tscn",
        ] {
            if lower.ends_with(ext) && tok.len() > ext.len() {
                return true;
            }
        }
    }
    // Any token containing a digit (versions, coordinates, numbers, comparators)
    if tok.chars().any(|c| c.is_ascii_digit()) {
        return true;
    }
    false
}

fn apply_phrase_rewrites(line: &str) -> String {
    let mut s = line.to_string();
    let replacements: &[(&str, &str)] = &[
        ("due to the fact that", "because"),
        ("for the purpose of", "for"),
        ("that can be used to", "to"),
        ("it is important to", "must"),
        ("keep in mind that", ""),
        ("please note that", ""),
        ("make sure that", "ensure"),
        ("make sure to", "ensure"),
        ("make sure", "ensure"),
        ("be sure to", ""),
        ("in order to", "to"),
        ("as well as", "+"),
        ("this means that", "->"),
        ("in addition,", ""),
        ("in addition", ""),
        ("furthermore,", ""),
        ("furthermore", ""),
        ("essentially,", ""),
        ("essentially", ""),
        ("basically,", ""),
        ("basically", ""),
        ("you should ", ""),
        ("we should ", ""),
        ("there are ", ""),
        ("there is ", ""),
        ("you are ", ""),
        ("I will ", ""),
        ("let us ", ""),
    ];
    for (pat, rep) in replacements {
        s = replace_ci_boundary(&s, pat, rep);
    }
    s
}

fn replace_ci_boundary(text: &str, pat: &str, rep: &str) -> String {
    let lower_text = text.to_ascii_lowercase();
    let lower_pat = pat.to_ascii_lowercase();
    let plen = lower_pat.len();
    if plen == 0 || lower_text.len() < plen {
        return text.to_string();
    }
    let mut out = String::with_capacity(text.len());
    let mut i = 0usize;
    let bytes = text.as_bytes();
    while i < bytes.len() {
        if i + plen <= lower_text.len() && &lower_text[i..i + plen] == lower_pat.as_str() {
            let left_ok = i == 0 || !bytes[i - 1].is_ascii_alphanumeric();
            let right_idx = i + plen;
            let right_ok = right_idx >= bytes.len()
                || !bytes[right_idx].is_ascii_alphanumeric()
                || lower_pat.ends_with(' ');
            if left_ok && right_ok {
                out.push_str(rep);
                i += plen;
                continue;
            }
        }
        let ch = text[i..].chars().next().unwrap();
        out.push(ch);
        i += ch.len_utf8();
    }
    out
}

fn is_protected_keyword(lower: &str) -> bool {
    matches!(
        lower,
        "not"
            | "no"
            | "never"
            | "none"
            | "nothing"
            | "zero"
            | "must"
            | "always"
            | "only"
            | "without"
            | "unless"
            | "except"
            | "before"
            | "after"
            | "above"
            | "below"
            | "min"
            | "max"
            | "exact"
            | "exactly"
            | "verbatim"
            | "if"
            | "else"
            | "and"
            | "or"
            | "to"
            | "for"
            | "from"
            | "by"
            | "with"
            | "on"
            | "in"
            | "at"
            | "of"
            | "into"
            | "onto"
            | "per"
            | "vs"
            | "via"
            | "warn"
            | "error"
            | "fail"
            | "all"
            | "every"
            | "any"
    )
}

fn should_drop_word(word: &str, mode: CavemanMode, prev_word: Option<&str>, next_word: Option<&str>) -> bool {
    let lower = word.to_ascii_lowercase();
    if is_protected_keyword(&lower) {
        return false;
    }
    // Only drop uppercase "A" at sentence boundary when starting a lowercase noun phrase ("A box is...")
    if word == "A" {
        let at_sent_start = match prev_word {
            None => true,
            Some(pw) => pw.ends_with('.') || pw.ends_with('!') || pw.ends_with('?') || pw.ends_with(':'),
        };
        let next_lower = next_word
            .and_then(|nw| nw.chars().next())
            .map(|c| c.is_ascii_lowercase())
            .unwrap_or(false);
        if !(at_sent_start && next_lower) {
            return false;
        }
    }

    let in_lite = matches!(
        lower.as_str(),
        "please" | "just" | "really" | "quite" | "rather" | "simply" | "actually" | "currently" | "specifically"
    );
    if in_lite {
        return true;
    }
    if matches!(mode, CavemanMode::Lite) {
        return false;
    }

    let in_full = matches!(
        lower.as_str(),
        "the" | "a" | "an" | "is" | "are" | "was" | "were" | "be" | "been" | "being" | "that" | "which"
    );
    if in_full {
        return true;
    }
    if matches!(mode, CavemanMode::Full) {
        return false;
    }

    // Ultra mode adds weak modal / connector trimming while preserving negated modals ("can not", "would never")
    if matches!(lower.as_str(), "will" | "would" | "could" | "should" | "can") {
        if let Some(nw) = next_word {
            let nl = nw.to_ascii_lowercase();
            if matches!(nl.as_str(), "not" | "never" | "only") {
                return false;
            }
        }
        return true;
    }
    matches!(lower.as_str(), "also" | "then" | "typically" | "generally" | "overall")
}

fn filter_words_in_line(line: &str, mode: CavemanMode, sentinel_prefix: &str) -> String {
    let trimmed_start = line.trim_start();
    let indent_len = line.len() - trimmed_start.len();
    let indent = &line[..indent_len];

    // Preserve markdown table dividers or pure code lines
    if trimmed_start.starts_with("|---") || trimmed_start.starts_with("```") {
        return line.to_string();
    }

    // Tokenize into alternating word/non-word runs on trimmed_start
    let raw_tokens: Vec<&str> = trimmed_start.split_inclusive(|c: char| c.is_ascii_whitespace()).collect();
    let mut words_only: Vec<String> = Vec::with_capacity(raw_tokens.len());
    for t in &raw_tokens {
        words_only.push(t.trim().to_string());
    }

    let mut out = String::with_capacity(line.len());
    out.push_str(indent);

    for (idx, tok) in raw_tokens.iter().enumerate() {
        let stripped = tok.trim();
        if stripped.is_empty() {
            continue;
        }
        if stripped.contains(sentinel_prefix) {
            out.push_str(tok);
            continue;
        }
        // Only test pure alphabetic words without punctuation attached on left/middle
        let is_plain_alpha = stripped.chars().all(|c| c.is_ascii_alphabetic());
        if is_plain_alpha {
            let prev_w = if idx > 0 { words_only.get(idx - 1).map(|s| s.as_str()) } else { None };
            let next_w = words_only.get(idx + 1).map(|s| s.as_str());
            if should_drop_word(stripped, mode, prev_w, next_w) {
                continue;
            }
        }
        out.push_str(tok);
    }

    // Collapse multiple internal spaces (after indent) and tidy space before punctuation
    let body = &out[indent.len()..];
    let mut clean_body = String::with_capacity(body.len());
    let mut prev_space = false;
    for ch in body.chars() {
        if ch == ' ' {
            if !prev_space && !clean_body.is_empty() {
                clean_body.push(' ');
            }
            prev_space = true;
        } else {
            if matches!(ch, ',' | '.' | ';' | ':' | ')') && clean_body.ends_with(' ') {
                clean_body.pop();
            }
            clean_body.push(ch);
            prev_space = false;
        }
    }
    let clean_trimmed = clean_body.trim_end();
    format!("{}{}", indent, clean_trimmed)
}

pub fn compress(input: &str, mode: CavemanMode) -> CavemanResult {
    let orig_chars = input.chars().count();
    let prefix = pick_sentinel_prefix(input);
    let (masked, spans) = protect_spans(input, &prefix);

    let mut lines: Vec<String> = Vec::new();
    let mut prev_blank = false;
    for raw_line in masked.lines() {
        let phrased = apply_phrase_rewrites(raw_line);
        let compressed_line = filter_words_in_line(&phrased, mode, &prefix);
        let is_blank = compressed_line.trim().is_empty();
        if is_blank {
            if !prev_blank && !lines.is_empty() {
                lines.push(String::new());
            }
            prev_blank = true;
        } else {
            lines.push(compressed_line);
            prev_blank = false;
        }
    }
    while lines.last().map(|l| l.is_empty()).unwrap_or(false) {
        lines.pop();
    }

    let mut restored = lines.join("\n");
    for (idx, span) in spans.iter().enumerate() {
        let tok = make_token(&prefix, idx);
        restored = restored.replacen(&tok, span, 1);
    }

    let comp_chars = restored.chars().count();
    let saved_pct = if orig_chars == 0 {
        0.0
    } else {
        let pct = ((orig_chars as f64 - comp_chars as f64) / (orig_chars as f64)) * 100.0;
        (pct * 10.0).round() / 10.0
    };

    CavemanResult {
        text: restored,
        stats: CavemanStats {
            mode: mode.as_str().to_string(),
            orig_chars,
            comp_chars,
            orig_est_tokens: estimate_tokens(orig_chars),
            comp_est_tokens: estimate_tokens(comp_chars),
            saved_pct,
            preserved_spans: spans.len(),
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn preserves_code_paths_coords_and_negations() {
        let src = "In order to verify the mesh, please make sure that you never drop `chassis_base`.\n\
                   Use verify/improve/cloud_local_handoff.py with --split-cloud-local and coords [1.4, 0.85, 0.34].\n\
                   Keep Variant A intact and do not emit any extra prose.\n\
                   ```rust\n\
                   fn keep_me(x: f32) -> f32 { x * 2.0 }\n\
                   ```\n\
                   Visit https://github.com/rachel1hen/agentrig for the details.";
        let res = compress(src, CavemanMode::Ultra);
        assert!(res.text.contains("`chassis_base`"), "lost inline code: {}", res.text);
        assert!(res.text.contains("verify/improve/cloud_local_handoff.py"), "lost path: {}", res.text);
        assert!(res.text.contains("--split-cloud-local"), "lost CLI flag: {}", res.text);
        assert!(res.text.contains("[1.4, 0.85, 0.34]"), "lost coords: {}", res.text);
        assert!(res.text.contains("never"), "lost negation never: {}", res.text);
        assert!(res.text.contains("not"), "lost negation not: {}", res.text);
        assert!(res.text.contains("Variant A"), "mangled Variant A: {}", res.text);
        assert!(res.text.contains("fn keep_me(x: f32) -> f32 { x * 2.0 }"), "mangled fenced block: {}", res.text);
        assert!(res.text.contains("https://github.com/rachel1hen/agentrig"), "lost URL: {}", res.text);
        assert!(res.stats.saved_pct >= 5.0 && res.stats.preserved_spans >= 6, "expected >=5% savings & >=6 spans, got {:?}: {}", res.stats, res.text);
    }

    #[test]
    fn saves_tokens_on_verbose_plan_prose() {
        let verbose = "In order to build a really clean cyberpunk car asset, you should make sure that the chassis is grounded at Z=0.0. Furthermore, please note that the four wheels should be positioned symmetrically along the X and Y axes, and essentially you should simply run the validation pipeline before promoting the final asset.";
        let res = compress(verbose, CavemanMode::Full);
        assert!(res.stats.comp_chars < res.stats.orig_chars);
        assert!(res.stats.saved_pct >= 25.0, "saved_pct={}", res.stats.saved_pct);
        assert!(res.text.contains("Z=0.0"));
        assert!(res.text.contains("before"));
    }
}
