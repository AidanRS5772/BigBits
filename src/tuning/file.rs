// The tuning-file format: a subset of TOML that presets, user files and the tuner share. `#`
// comments, `[section]` headers and `key = value` lines, where a value is an integer (`_`
// allowed), a float (`inf` included), `true` or `false`, a double-quoted string without
// escapes, or a flat array of numbers that may span lines. Shared by build.rs: std only,
// parsed by hand so users don't compile a TOML parser.

use std::fmt::Write as _;

/// One number in an array: tables hold integers, step functions may hold floats.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Num {
    Int(i128),
    Float(f64),
}

#[derive(Clone, Debug, PartialEq)]
pub enum Raw {
    Int(i128),
    Float(f64),
    Bool(bool),
    Str(String),
    Array(Vec<Num>),
}

#[derive(Clone, Debug, PartialEq)]
pub struct Entry {
    pub key: String,
    pub value: Raw,
    /// The trailing comment, without its `#`: a value's evidence (invariant 9).
    pub comment: Option<String>,
    pub line: usize,
}

#[derive(Clone, Debug, PartialEq, Default)]
pub struct FileSection {
    pub name: String,
    pub entries: Vec<Entry>,
}

impl FileSection {
    pub fn get(&self, key: &str) -> Option<&Entry> {
        self.entries.iter().find(|e| e.key == key)
    }
    /// The value of `key`, if the section sets it.
    pub fn value(&self, key: &str) -> Option<&Raw> {
        self.get(key).map(|e| &e.value)
    }
    /// Sets `key`, replacing an existing entry in place, else appending.
    pub fn set(&mut self, key: &str, value: Raw, comment: Option<String>) {
        match self.entries.iter_mut().find(|e| e.key == key) {
            Some(e) => {
                e.value = value;
                e.comment = comment;
            }
            None => self.entries.push(Entry {
                key: key.to_string(),
                value,
                comment,
                line: 0,
            }),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Default)]
pub struct File {
    /// Comment lines before the first section, without their `#`.
    pub header: Vec<String>,
    pub sections: Vec<FileSection>,
}

impl File {
    pub fn section(&self, name: &str) -> Option<&FileSection> {
        self.sections.iter().find(|s| s.name == name)
    }
    pub fn section_mut(&mut self, name: &str) -> &mut FileSection {
        if let Some(i) = self.sections.iter().position(|s| s.name == name) {
            return &mut self.sections[i];
        }
        self.sections.push(FileSection {
            name: name.to_string(),
            entries: Vec::new(),
        });
        self.sections.last_mut().unwrap()
    }
    /// Replaces (or adds) each of `other`'s sections whole, keeping the rest of `self`: how the
    /// tuner merges a finished section into an existing file.
    pub fn merge(&mut self, other: &File) {
        for s in &other.sections {
            match self.sections.iter().position(|t| t.name == s.name) {
                Some(i) => self.sections[i] = s.clone(),
                None => self.sections.push(s.clone()),
            }
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct ParseError {
    pub line: usize,
    pub msg: String,
}

impl std::fmt::Display for ParseError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "line {}: {}", self.line, self.msg)
    }
}

// Splits `line` at a `#` outside a string using `TomlScanner`.
fn split_comment(line: &str) -> (&str, Option<&str>) {
    let scanned = TomlScanner::default()
        .scan_line(line)
        .expect("fresh scanner never starts in multiline string");
    let comment = scanned.comment.strip_prefix('#');
    (scanned.code, comment)
}

/// Whether `b` is allowed in a bare TOML key (`A-Z`, `a-z`, `0-9`, `_`, `-`).
pub fn is_bare_key_byte(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_' || b == b'-'
}

/// Whether `s` is a non-empty bare TOML key.
pub fn is_bare_key(s: &str) -> bool {
    !s.is_empty() && s.bytes().all(is_bare_key_byte)
}

/// Escapes `s` for a TOML basic string (`"..."`).
pub fn toml_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for c in s.chars() {
        match c {
            '\\' => out.push_str("\\\\"),
            '"' => out.push_str("\\\""),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            _ => out.push(c),
        }
    }
    out
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
enum MultilineState {
    #[default]
    None,
    Basic,   // inside """..."""
    Literal, // inside '''...'''
}

/// Stateful line-by-line TOML scanner that tracks multiline strings (`"""..."""`, `'''...'''`)
/// and bracket nesting across lines, shared by `file::parse` and `cargo-bigbits`.
#[derive(Debug, Default)]
pub struct TomlScanner {
    multiline: MultilineState,
    bracket_depth: usize,
}

pub struct ScannedLine<'a> {
    pub code: &'a str,
    pub comment: &'a str,
    pub at_top: bool,
}

impl TomlScanner {
    /// Scans one TOML line. Returns `None` if the line started inside a multiline string
    /// (so it cannot begin a header or key/value pair).
    pub fn scan_line<'a>(&mut self, line: &'a str) -> Option<ScannedLine<'a>> {
        let started_in_multiline = self.multiline != MultilineState::None;
        let started_depth = self.bracket_depth;
        let b = line.as_bytes();
        let mut i = 0;
        let mut code_end = b.len();
        let mut in_single = false;
        let mut in_double = false;
        let mut esc = false;

        while i < b.len() {
            match self.multiline {
                MultilineState::Basic => {
                    if esc {
                        esc = false;
                        i += 1;
                    } else if b[i] == b'\\' {
                        esc = true;
                        i += 1;
                    } else if b[i] == b'"' {
                        let mut q = 0;
                        while i + q < b.len() && b[i + q] == b'"' {
                            q += 1;
                        }
                        if q >= 3 {
                            self.multiline = MultilineState::None;
                            i += q.min(5);
                        } else {
                            i += q;
                        }
                    } else {
                        i += 1;
                    }
                }
                MultilineState::Literal => {
                    if b[i] == b'\'' {
                        let mut q = 0;
                        while i + q < b.len() && b[i + q] == b'\'' {
                            q += 1;
                        }
                        if q >= 3 {
                            self.multiline = MultilineState::None;
                            i += q.min(5);
                        } else {
                            i += q;
                        }
                    } else {
                        i += 1;
                    }
                }
                MultilineState::None => {
                    if in_double {
                        if esc {
                            esc = false;
                        } else if b[i] == b'\\' {
                            esc = true;
                        } else if b[i] == b'"' {
                            in_double = false;
                        }
                        i += 1;
                    } else if in_single {
                        if b[i] == b'\'' {
                            in_single = false;
                        }
                        i += 1;
                    } else if b[i] == b'#' {
                        code_end = i;
                        break;
                    } else if b[i..].starts_with(b"\"\"\"") {
                        self.multiline = MultilineState::Basic;
                        i += 3;
                    } else if b[i..].starts_with(b"'''") {
                        self.multiline = MultilineState::Literal;
                        i += 3;
                    } else if b[i] == b'"' {
                        in_double = true;
                        i += 1;
                    } else if b[i] == b'\'' {
                        in_single = true;
                        i += 1;
                    } else if matches!(b[i], b'[' | b'{') {
                        self.bracket_depth += 1;
                        i += 1;
                    } else if matches!(b[i], b']' | b'}') {
                        self.bracket_depth = self.bracket_depth.saturating_sub(1);
                        i += 1;
                    } else {
                        i += 1;
                    }
                }
            }
        }

        if started_in_multiline {
            None
        } else {
            Some(ScannedLine {
                code: &line[..code_end],
                comment: &line[code_end..],
                at_top: started_depth == 0,
            })
        }
    }
}

#[derive(Debug, PartialEq, Eq)]
pub enum Header {
    Table(Vec<String>),
    ArrayTable(Vec<String>),
}

fn unescape_basic_string(inner: &str, multiline: bool) -> Option<String> {
    let mut out = String::with_capacity(inner.len());
    let mut chars = inner.chars();
    while let Some(c) = chars.next() {
        if !multiline && (c == '"' || c == '\n' || c == '\r') {
            return None;
        }
        if c == '\\' {
            match chars.next()? {
                '\\' => out.push('\\'),
                '"' => out.push('"'),
                'n' => out.push('\n'),
                'r' => out.push('\r'),
                't' => out.push('\t'),
                'b' => out.push('\u{0008}'),
                'f' => out.push('\u{000c}'),
                other => out.push(other),
            }
        } else {
            out.push(c);
        }
    }
    Some(out)
}

/// Parses a TOML bare, quoted, or dotted key path (such as `profile."release"` or
/// `patch.'https://example.com/a.git'.foo`) into its unescaped segments.
pub fn parse_toml_key_path(s: &str) -> Option<Vec<String>> {
    let b = s.as_bytes();
    let mut i = 0;
    let skip_ws = |i: &mut usize| {
        while *i < b.len() && matches!(b[*i], b' ' | b'\t') {
            *i += 1;
        }
    };
    skip_ws(&mut i);
    if i >= b.len() {
        return None;
    }
    let mut segs = Vec::new();
    loop {
        skip_ws(&mut i);
        if i >= b.len() {
            return None;
        }
        let seg = if b[i] == b'"' {
            i += 1;
            let start = i;
            let mut esc = false;
            let mut closed = false;
            while i < b.len() {
                if esc {
                    esc = false;
                    i += 1;
                } else if b[i] == b'\\' {
                    esc = true;
                    i += 1;
                } else if b[i] == b'"' {
                    closed = true;
                    break;
                } else {
                    i += 1;
                }
            }
            if !closed {
                return None;
            }
            let inner = &s[start..i];
            i += 1;
            unescape_basic_string(inner, false)?
        } else if b[i] == b'\'' {
            i += 1;
            let start = i;
            while i < b.len() && b[i] != b'\'' {
                i += 1;
            }
            if i >= b.len() {
                return None;
            }
            let inner = s[start..i].to_string();
            i += 1;
            inner
        } else {
            let start = i;
            while i < b.len() && is_bare_key_byte(b[i]) {
                i += 1;
            }
            if i == start {
                return None;
            }
            s[start..i].to_string()
        };
        segs.push(seg);
        skip_ws(&mut i);
        if i == b.len() {
            return Some(segs);
        }
        if b[i] != b'.' {
            return None;
        }
        i += 1;
    }
}

pub fn parse_header(trimmed: &str) -> Option<Header> {
    if trimmed.starts_with("[[") && trimmed.ends_with("]]") && trimmed.len() >= 4 {
        let inner = trimmed[2..trimmed.len() - 2].trim();
        parse_toml_key_path(inner).map(Header::ArrayTable)
    } else if trimmed.starts_with('[') && trimmed.ends_with(']') && trimmed.len() >= 2 {
        let inner = trimmed[1..trimmed.len() - 1].trim();
        parse_toml_key_path(inner).map(Header::Table)
    } else {
        None
    }
}

pub fn parse_toml_sections(toml_text: &str) -> Vec<(Vec<String>, Vec<&str>)> {
    let mut sections: Vec<(Vec<String>, Vec<&str>)> = Vec::new();
    let mut cur_name: Option<Vec<String>> = Some(Vec::new()); // empty vec = root table before first header
    let mut cur_lines: Vec<&str> = Vec::new();
    let mut scanner = TomlScanner::default();

    for line in toml_text.lines() {
        let hdr = scanner
            .scan_line(line)
            .filter(|s| s.at_top)
            .and_then(|s| parse_header(s.code.trim()));
        match hdr {
            Some(Header::Table(segs)) => {
                if let Some(prev) = cur_name.take() {
                    if !prev.is_empty() || !cur_lines.is_empty() {
                        sections.push((prev, std::mem::take(&mut cur_lines)));
                    }
                }
                cur_name = Some(segs);
                cur_lines.push(line);
            }
            Some(Header::ArrayTable(_)) => {
                // `[[array-of-tables]]` terminates any preceding `[table]` section.
                if let Some(prev) = cur_name.take() {
                    if !prev.is_empty() || !cur_lines.is_empty() {
                        sections.push((prev, std::mem::take(&mut cur_lines)));
                    }
                }
                cur_lines.clear();
            }
            None => {
                if cur_name.is_some() {
                    cur_lines.push(line);
                }
            }
        }
    }
    if let Some(prev) = cur_name {
        if !prev.is_empty() || !cur_lines.is_empty() {
            sections.push((prev, cur_lines));
        }
    }
    sections
}

pub fn split_kv(trimmed: &str) -> Option<(&str, &str)> {
    let b = trimmed.as_bytes();
    let mut in_single = false;
    let mut in_double = false;
    let mut esc = false;
    let mut eq_pos = None;
    for (i, &c) in b.iter().enumerate() {
        if in_double {
            if esc {
                esc = false;
            } else if c == b'\\' {
                esc = true;
            } else if c == b'"' {
                in_double = false;
            }
        } else if in_single {
            if c == b'\'' {
                in_single = false;
            }
        } else if c == b'"' {
            in_double = true;
        } else if c == b'\'' {
            in_single = true;
        } else if c == b'=' {
            eq_pos = Some(i);
            break;
        }
    }
    let pos = eq_pos?;
    let k = trimmed[..pos].trim();
    let v = trimmed[pos + 1..].trim();
    if k.is_empty() || k.starts_with('[') {
        return None;
    }
    Some((k, v))
}

pub fn parse_toml_string(val: &str) -> Option<String> {
    let v = val.trim();
    if let Some(inner) = v
        .strip_prefix("\"\"\"")
        .and_then(|s| s.strip_suffix("\"\"\""))
    {
        let inner = inner
            .strip_prefix("\r\n")
            .or_else(|| inner.strip_prefix('\n'))
            .unwrap_or(inner);
        return unescape_basic_string(inner, true);
    }
    if let Some(inner) = v.strip_prefix("'''").and_then(|s| s.strip_suffix("'''")) {
        let inner = inner
            .strip_prefix("\r\n")
            .or_else(|| inner.strip_prefix('\n'))
            .unwrap_or(inner);
        return Some(inner.to_string());
    }
    if v.len() >= 2 && v.starts_with('"') && v.ends_with('"') {
        return unescape_basic_string(&v[1..v.len() - 1], false);
    }
    if v.len() >= 2 && v.starts_with('\'') && v.ends_with('\'') {
        let inner = &v[1..v.len() - 1];
        if inner.contains('\'') {
            return None;
        }
        return Some(inner.to_string());
    }
    None
}

pub fn split_inline_table(inner: &str) -> Vec<&str> {
    let mut parts = Vec::new();
    let mut start = 0;
    let mut in_single = false;
    let mut in_double = false;
    let mut esc = false;
    let mut depth: usize = 0;
    for (i, c) in inner.char_indices() {
        if in_double {
            if esc {
                esc = false;
            } else if c == '\\' {
                esc = true;
            } else if c == '"' {
                in_double = false;
            }
        } else if in_single {
            if c == '\'' {
                in_single = false;
            }
        } else if c == '"' {
            in_double = true;
        } else if c == '\'' {
            in_single = true;
        } else if matches!(c, '[' | '{') {
            depth += 1;
        } else if matches!(c, ']' | '}') {
            depth = depth.saturating_sub(1);
        } else if c == ',' && depth == 0 {
            parts.push(&inner[start..i]);
            start = i + 1;
        }
    }
    parts.push(&inner[start..]);
    parts
}

fn parse_num(t: &str) -> Option<Num> {
    let t = t.trim();
    if t.is_empty() {
        return None;
    }
    let clean: String = t.chars().filter(|&c| c != '_').collect();
    match clean.as_str() {
        "inf" | "+inf" => return Some(Num::Float(f64::INFINITY)),
        "-inf" => return Some(Num::Float(f64::NEG_INFINITY)),
        _ => {}
    }
    let is_float = clean.contains(['.', 'e', 'E']);
    if !is_float {
        if let Ok(v) = clean.parse::<i128>() {
            return Some(Num::Int(v));
        }
        return None;
    }
    // TOML requires digits on both sides of a decimal point.
    let mantissa = clean.split(['e', 'E']).next().unwrap();
    if let Some((a, b)) = mantissa.split_once('.') {
        let a = a.trim_start_matches(['+', '-']);
        if a.is_empty() || b.is_empty() {
            return None;
        }
    }
    clean
        .parse::<f64>()
        .ok()
        .filter(|v| !v.is_nan())
        .map(Num::Float)
}

fn parse_scalar(t: &str, line: usize) -> Result<Raw, ParseError> {
    let t = t.trim();
    let err = |msg: String| ParseError { line, msg };
    if t == "true" {
        return Ok(Raw::Bool(true));
    }
    if t == "false" {
        return Ok(Raw::Bool(false));
    }
    if let Some(rest) = t.strip_prefix('"') {
        let body = rest
            .strip_suffix('"')
            .ok_or_else(|| err(format!("unterminated string `{t}`")))?;
        if body.contains(['"', '\\']) {
            return Err(err(format!(
                "strings may not contain quotes or escapes: `{t}`"
            )));
        }
        return Ok(Raw::Str(body.to_string()));
    }
    match parse_num(t) {
        Some(Num::Int(v)) => Ok(Raw::Int(v)),
        Some(Num::Float(v)) => Ok(Raw::Float(v)),
        None => Err(err(format!("not a value in this format: `{t}`"))),
    }
}

fn parse_array(body: &str, line: usize) -> Result<Raw, ParseError> {
    let mut out = Vec::new();
    for part in body.split(',') {
        let p = part.trim();
        if p.is_empty() {
            continue; // a trailing comma, or a line break
        }
        if p.starts_with('[') {
            return Err(ParseError {
                line,
                msg: "nested arrays are not allowed".into(),
            });
        }
        out.push(parse_num(p).ok_or_else(|| ParseError {
            line,
            msg: format!("array elements must be numbers: `{p}`"),
        })?);
    }
    Ok(Raw::Array(out))
}

pub fn parse(text: &str) -> Result<File, ParseError> {
    let mut file = File::default();
    let mut lines = text.lines().enumerate().map(|(i, l)| (i + 1, l));
    while let Some((n, raw)) = lines.next() {
        let (content, comment) = split_comment(raw);
        let content = content.trim();
        if content.is_empty() {
            if file.sections.is_empty() {
                if let Some(c) = comment {
                    file.header.push(c.trim().to_string());
                }
            }
            continue;
        }
        if let Some(rest) = content.strip_prefix('[') {
            let name = rest
                .strip_suffix(']')
                .map(str::trim)
                .filter(|s| is_bare_key(s))
                .ok_or(ParseError {
                    line: n,
                    msg: format!("bad section header `{content}`"),
                })?;
            if file.section(name).is_some() {
                return Err(ParseError {
                    line: n,
                    msg: format!("section [{name}] appears twice"),
                });
            }
            file.sections.push(FileSection {
                name: name.to_string(),
                entries: Vec::new(),
            });
            continue;
        }
        let (key, value) = content.split_once('=').ok_or(ParseError {
            line: n,
            msg: format!("expected `key = value`: `{content}`"),
        })?;
        let key = key.trim();
        if !is_bare_key(key) {
            return Err(ParseError {
                line: n,
                msg: format!("bad key `{key}`"),
            });
        }
        let section = file.sections.last_mut().ok_or(ParseError {
            line: n,
            msg: format!("`{key}` comes before any [section]"),
        })?;
        if section.get(key).is_some() {
            return Err(ParseError {
                line: n,
                msg: format!("`{key}` appears twice in [{}]", section.name),
            });
        }
        let value = value.trim();
        let mut comment = comment.map(|c| c.trim().to_string());
        let parsed = if let Some(rest) = value.strip_prefix('[') {
            // A flat array, possibly over several lines; the comment of its last line is kept.
            let mut body = rest.to_string();
            while !body.contains(']') {
                let (_, next) = lines.next().ok_or(ParseError {
                    line: n,
                    msg: format!("unterminated array for `{key}`"),
                })?;
                let (c, cm) = split_comment(next);
                body.push(',');
                body.push_str(c);
                if cm.is_some() {
                    comment = cm.map(|c| c.trim().to_string());
                }
            }
            let (inner, after) = body.split_once(']').unwrap();
            if !after.trim().is_empty() {
                return Err(ParseError {
                    line: n,
                    msg: format!("text after the array for `{key}`"),
                });
            }
            parse_array(inner, n)?
        } else {
            parse_scalar(value, n)?
        };
        section.entries.push(Entry {
            key: key.to_string(),
            value: parsed,
            comment,
            line: n,
        });
    }
    Ok(file)
}

/// A float in the format: shortest round-trip, always with a `.` or exponent so it reads back as
/// a float, and `inf` spelled as TOML spells it.
pub fn float_text(v: f64) -> String {
    if v == f64::INFINITY {
        return "inf".into();
    }
    if v == f64::NEG_INFINITY {
        return "-inf".into();
    }
    format!("{v:?}")
}

pub fn raw_text(r: &Raw) -> String {
    match r {
        Raw::Int(v) => v.to_string(),
        Raw::Float(v) => float_text(*v),
        Raw::Bool(v) => v.to_string(),
        Raw::Str(s) => format!("\"{s}\""),
        Raw::Array(a) => {
            let items: Vec<String> = a
                .iter()
                .map(|n| match *n {
                    Num::Int(v) => v.to_string(),
                    Num::Float(v) => float_text(v),
                })
                .collect();
            format!("[{}]", items.join(", "))
        }
    }
}

/// Writes a file that `parse` reads back to the same `File` (line numbers aside). Values line up
/// their evidence comments within each section.
pub fn write(file: &File) -> String {
    let mut out = String::new();
    for h in &file.header {
        let _ = writeln!(out, "# {h}");
    }
    for (i, s) in file.sections.iter().enumerate() {
        if i > 0 || !file.header.is_empty() {
            out.push('\n');
        }
        let _ = writeln!(out, "[{}]", s.name);
        let lines: Vec<String> = s
            .entries
            .iter()
            .map(|e| format!("{} = {}", e.key, raw_text(&e.value)))
            .collect();
        let width = lines.iter().map(|l| l.len()).max().unwrap_or(0).min(40);
        for (l, e) in lines.iter().zip(&s.entries) {
            match &e.comment {
                Some(c) => {
                    let _ = writeln!(out, "{l:<width$}  # {c}");
                }
                None => {
                    let _ = writeln!(out, "{l}");
                }
            }
        }
    }
    out
}
