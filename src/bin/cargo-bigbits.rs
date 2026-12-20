//! `cargo-bigbits`: user-facing tuning driver for projects depending on `big_bits`
//! (docs/tuning_system.md, "Phase 3").
//!
//! Uses `std` alone, has no `required-features`, and measures nothing itself: it discovers the
//! project's own `big_bits` dependency via `cargo metadata`, generates a small harness crate under
//! `<target_dir>/bigbits-tune/` with `features = ["tune", ...]` and the project's
//! `[profile.release]` and `Cargo.lock`, and runs `big_bits::tuning::cli()` from the project's
//! directory so the project's `rustflags` and `.cargo/config.toml` apply.

use std::env;
use std::ffi::OsString;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, ExitCode};

const VERSION: &str = env!("CARGO_PKG_VERSION");
const DEFAULT_TUNING_FILE: &str = "bigbits-tuning.toml";

const USAGE: &str = "usage: cargo bigbits [DRIVER OPTIONS] <COMMAND> [COMMAND ARGS...]

Tune `big_bits` performance cutoffs and neural-network dispatchers for this machine.

Commands:
  init [--file FILE]       Configure BIGBITS_TUNING in .cargo/config.toml
                           (default: bigbits-tuning.toml, relative = true)
  tune [SECTION ...] [...] Measure knobs for this machine and write the tuning file
                           (defaults to BIGBITS_TUNING or bigbits-tuning.toml)
  status [--file FILE]     Show resolved layers, active features, and section status
  check [--file FILE] ...  Run the end-to-end check against the layers below
  list [SECTION]           List knobs, kinds, and resolved values
  dispatch | division | mul | mul-static | mid | mid-static | bnm1 |
  batch | batch-static | bz-top | ln | series | rect ...
                           Forwarded directly to `big_bits::tuning::cli()`
  help                     Show this help (`cargo bigbits tuner-help` shows all tuner flags)

Driver options:
  --allow-cross            Allow running even when the project target differs from the host
  --target TRIPLE          Explicit target triple (checked against host unless --allow-cross)
  --gpu                    Enable `big_bits/gpu` in the tuning harness
  --no-gpu                 Disable `big_bits/gpu` even if enabled by the project
  --fft-verify TIER        Override FFT verification tier: exact, 40, 80, 120, 160, 200
  --features LIST          Extra comma-separated `big_bits` features for the harness
  --manifest-path PATH     Path to the project's Cargo.toml
  --offline                Run Cargo without accessing the network
  --frozen                 Require Cargo.lock and cache are up to date
  --locked                 Require Cargo.lock is up to date
  -q, --quiet              Quiet harness compilation output
  -v, --verbose            Print generated harness details and Cargo commands
  -V, --version            Print version

Typical workflow:
  cargo add big_bits
  cargo install big_bits
  cargo bigbits tune       # or: cargo bigbits tune --level thorough
  cargo bigbits init       # writes BIGBITS_TUNING to .cargo/config.toml
  cargo build --release";

fn main() -> ExitCode {
    let raw: Vec<String> = env::args().skip(1).collect();
    // Cargo invokes `cargo bigbits ...` as `cargo-bigbits bigbits ...`.
    let args = match raw.first().map(String::as_str) {
        Some("bigbits") => &raw[1..],
        _ => &raw[..],
    };
    match run(args) {
        Ok(code) => code,
        Err(e) => {
            eprintln!("cargo bigbits: {e}");
            ExitCode::from(2)
        }
    }
}

#[derive(Default, Debug, Clone, PartialEq, Eq)]
struct DriverOpts {
    allow_cross: bool,
    target: Option<String>,
    gpu_override: Option<bool>,
    fft_verify_override: Option<Option<u16>>, // Some(None) = exact, Some(Some(bits)) = fft-verify-bits
    extra_features: Vec<String>,
    manifest_path: Option<PathBuf>,
    offline: bool,
    frozen: bool,
    locked: bool,
    quiet: bool,
    verbose: bool,
    show_version: bool,
    show_help: bool,
}

fn parse_args(args: &[String]) -> Result<(DriverOpts, Vec<String>), String> {
    let mut opts = DriverOpts::default();
    let mut pass = Vec::new();
    let mut i = 0;
    let mut after_dd = false;
    while i < args.len() {
        let a = args[i].as_str();
        if after_dd {
            pass.push(args[i].clone());
            i += 1;
            continue;
        }
        if a == "--" {
            after_dd = true;
            i += 1;
            continue;
        }
        match a {
            "--allow-cross" => opts.allow_cross = true,
            "--gpu" => opts.gpu_override = Some(true),
            "--no-gpu" => opts.gpu_override = Some(false),
            "--offline" => opts.offline = true,
            "--frozen" => opts.frozen = true,
            "--locked" => opts.locked = true,
            "-q" | "--quiet" => opts.quiet = true,
            "-v" | "--verbose" => opts.verbose = true,
            "-V" | "--version" => opts.show_version = true,
            "-h" | "--help" if pass.is_empty() => opts.show_help = true,
            "--target" => {
                let v = args.get(i + 1).ok_or("--target requires a target triple")?;
                if v.is_empty() {
                    return Err("--target requires a target triple".into());
                }
                opts.target = Some(v.clone());
                i += 1;
            }
            "--manifest-path" => {
                let v = args.get(i + 1).ok_or("--manifest-path requires a path")?;
                if v.is_empty() {
                    return Err("--manifest-path requires a path".into());
                }
                opts.manifest_path = Some(PathBuf::from(v));
                i += 1;
            }
            "--fft-verify" => {
                let v = args.get(i + 1).ok_or("--fft-verify requires one of: exact, 40, 80, 120, 160, 200")?;
                opts.fft_verify_override = Some(parse_verify_tier(v)?);
                i += 1;
            }
            "--features" => {
                let v = args.get(i + 1).ok_or("--features requires a comma-separated list")?;
                for feat in v.split([',', ' ']).map(str::trim).filter(|s| !s.is_empty()) {
                    opts.extra_features.push(feat.to_string());
                }
                i += 1;
            }
            _ if a.starts_with("--target=") => {
                let v = &a["--target=".len()..];
                if v.is_empty() {
                    return Err("--target requires a target triple".into());
                }
                opts.target = Some(v.to_string());
            }
            _ if a.starts_with("--manifest-path=") => {
                let v = &a["--manifest-path=".len()..];
                if v.is_empty() {
                    return Err("--manifest-path requires a path".into());
                }
                opts.manifest_path = Some(PathBuf::from(v));
            }
            _ if a.starts_with("--fft-verify=") => {
                opts.fft_verify_override = Some(parse_verify_tier(&a["--fft-verify=".len()..])?);
            }
            _ if a.starts_with("--features=") => {
                for feat in a["--features=".len()..].split([',', ' ']).map(str::trim).filter(|s| !s.is_empty()) {
                    opts.extra_features.push(feat.to_string());
                }
            }
            _ => pass.push(args[i].clone()),
        }
        i += 1;
    }
    Ok((opts, pass))
}

fn parse_verify_tier(s: &str) -> Result<Option<u16>, String> {
    match s.to_ascii_lowercase().as_str() {
        "exact" | "0" | "none" => Ok(None),
        "40" => Ok(Some(40)),
        "80" => Ok(Some(80)),
        "120" => Ok(Some(120)),
        "160" => Ok(Some(160)),
        "200" => Ok(Some(200)),
        _ => Err(format!("unknown --fft-verify tier `{s}` (expected exact, 40, 80, 120, 160, or 200)")),
    }
}

fn run(args: &[String]) -> Result<ExitCode, String> {
    let (opts, pass) = parse_args(args)?;
    if opts.show_version {
        println!("cargo-bigbits {VERSION}");
        return Ok(ExitCode::SUCCESS);
    }
    if opts.show_help || pass.is_empty() || pass[0] == "help" {
        if pass.get(1).map(String::as_str) == Some("tuner") {
            return run_harness(&opts, &["help".to_string()]);
        }
        println!("{USAGE}");
        return Ok(ExitCode::SUCCESS);
    }
    match pass[0].as_str() {
        "init" => cmd_init(&opts, &pass[1..]).map(|()| ExitCode::SUCCESS),
        "tuner-help" => run_harness(&opts, &["help".to_string()]),
        _ => run_harness(&opts, &pass),
    }
}

fn cargo_bin() -> OsString {
    env::var_os("CARGO").unwrap_or_else(|| OsString::from("cargo"))
}

fn rustc_host_triple() -> Result<String, String> {
    let rustc = env::var_os("RUSTC").unwrap_or_else(|| OsString::from("rustc"));
    let out = Command::new(&rustc)
        .arg("-vV")
        .output()
        .map_err(|e| format!("failed to run `{}` -vV: {e}", Path::new(&rustc).display()))?;
    if !out.status.success() {
        return Err(format!("`rustc -vV` failed: {}", String::from_utf8_lossy(&out.stderr).trim()));
    }
    let text = String::from_utf8_lossy(&out.stdout);
    text.lines()
        .find_map(|l| l.strip_prefix("host:").map(|v| v.trim().to_string()))
        .ok_or_else(|| "could not determine host target triple from `rustc -vV`".to_string())
}

fn run_metadata(opts: &DriverOpts, no_deps: bool) -> Result<json::Value, String> {
    let mut cmd = Command::new(cargo_bin());
    cmd.args(["metadata", "--format-version", "1"]);
    if no_deps {
        cmd.arg("--no-deps");
    }
    if let Some(m) = &opts.manifest_path {
        cmd.arg("--manifest-path").arg(m);
    }
    if opts.offline {
        cmd.arg("--offline");
    }
    if opts.frozen {
        cmd.arg("--frozen");
    }
    if opts.locked {
        cmd.arg("--locked");
    }
    let out = cmd.output().map_err(|e| format!("failed to run `cargo metadata`: {e}"))?;
    if !out.status.success() {
        let stderr = String::from_utf8_lossy(&out.stderr);
        return Err(format!("`cargo metadata` failed:\n{}", stderr.trim()));
    }
    let text = String::from_utf8(out.stdout).map_err(|e| format!("non-UTF-8 `cargo metadata` output: {e}"))?;
    json::parse(&text).map_err(|e| format!("failed to parse `cargo metadata` JSON: {e}"))
}

// --- `cargo bigbits init` ---

fn cmd_init(opts: &DriverOpts, args: &[String]) -> Result<(), String> {
    let mut file_arg: Option<String> = None;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "-h" | "--help" => {
                println!(
                    "usage: cargo bigbits init [--file FILE]\n\n\
                     Adds `BIGBITS_TUNING = {{ value = FILE, relative = true }}` under `[env]` in\n\
                     `.cargo/config.toml` at the workspace root (default FILE: `{DEFAULT_TUNING_FILE}`)."
                );
                return Ok(());
            }
            "--file" => {
                let v = args.get(i + 1).ok_or("init: --file requires a path")?;
                if v.is_empty() || v == "-h" || v.starts_with("--") {
                    return Err("init: --file requires a path".into());
                }
                file_arg = Some(v.clone());
                i += 2;
            }
            a if a.starts_with("--file=") => {
                let v = &a["--file=".len()..];
                if v.is_empty() {
                    return Err("init: --file requires a path".into());
                }
                file_arg = Some(v.to_string());
                i += 1;
            }
            other => return Err(format!("init: unknown argument `{other}` (expected `--file FILE`)")),
        }
    }

    let meta = run_metadata(opts, true)?;
    let ws_root = PathBuf::from(meta.get_str("workspace_root").ok_or("missing `workspace_root` in cargo metadata")?);

    // Prefer `.cargo/config.toml`, unless legacy `.cargo/config` already exists alone.
    let dot_cargo = ws_root.join(".cargo");
    let config_toml = dot_cargo.join("config.toml");
    let config_legacy = dot_cargo.join("config");
    let config_path = if !config_toml.exists() && config_legacy.exists() {
        config_legacy
    } else {
        config_toml
    };

    let desired = file_arg.as_deref().unwrap_or(DEFAULT_TUNING_FILE);
    let explicit = file_arg.is_some();
    let existing = match fs::read_to_string(&config_path) {
        Ok(text) => text,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => String::new(),
        Err(e) => return Err(format!("failed to read {}: {e}", config_path.display())),
    };

    match upsert_env_config(&existing, desired, explicit) {
        UpsertOutcome::AlreadySet(current) => {
            println!("BIGBITS_TUNING is already configured in {} ({current})", config_path.display());
            if !explicit {
                println!("pass `--file <path>` to change it.");
            }
        }
        UpsertOutcome::Updated(new_text) => {
            fs::create_dir_all(&dot_cargo).map_err(|e| format!("failed to create {}: {e}", dot_cargo.display()))?;
            fs::write(&config_path, new_text).map_err(|e| format!("failed to write {}: {e}", config_path.display()))?;
            println!("configured BIGBITS_TUNING = \"{desired}\" in {}", config_path.display());
            let tuning_path = if Path::new(desired).is_absolute() {
                PathBuf::from(desired)
            } else {
                ws_root.join(desired)
            };
            println!("tip: tuning files are machine-specific; consider adding `{desired}` to .gitignore.");
            if tuning_path.exists() {
                println!("next: run `cargo build --release` to rebuild `big_bits` with your tuned values.");
            } else {
                println!("next: run `cargo bigbits tune` to measure this machine (builds without it use the target preset or defaults).");
            }
        }
    }
    Ok(())
}

#[derive(Debug, PartialEq, Eq)]
enum UpsertOutcome {
    AlreadySet(String),
    Updated(String),
}

fn toml_escape(s: &str) -> String {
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

fn env_entry_line(file: &str) -> String {
    let esc = toml_escape(file);
    if Path::new(file).is_absolute() {
        format!("BIGBITS_TUNING = \"{esc}\"")
    } else {
        format!("BIGBITS_TUNING = {{ value = \"{esc}\", relative = true }}")
    }
}

/// Inserts or updates `BIGBITS_TUNING` under `[env]` in a `.cargo/config.toml` document while
/// preserving existing sections, comments, and formatting.
fn upsert_env_config(text: &str, file: &str, force_update: bool) -> UpsertOutcome {
    let entry_line = env_entry_line(file);
    let lines: Vec<&str> = text.lines().collect();
    let mut scanner = TomlScanner::default();
    let mut cur_section: Option<Vec<String>> = Some(Vec::new()); // Some(vec![]) = root, None = [[array]]
    let mut env_section_range: Option<(usize, usize)> = None; // (header_line, end_exclusive)
    let mut existing_key: Option<(usize, String)> = None;
    let mut env_subtable_range: Option<(usize, usize)> = None;

    for (idx, line) in lines.iter().enumerate() {
        let Some(scanned) = scanner.scan_line(line) else {
            continue;
        };
        if !scanned.at_top {
            continue;
        }
        let trimmed = scanned.code.trim();
        if let Some(hdr) = parse_header(trimmed) {
            if let Some((start, end)) = env_section_range {
                if end == lines.len() && start < idx {
                    env_section_range = Some((start, idx));
                }
            }
            if let Some((start, end)) = env_subtable_range {
                if end == lines.len() && start < idx {
                    env_subtable_range = Some((start, idx));
                }
            }
            match hdr {
                Header::Table(segs) => {
                    if segs.len() == 1 && segs[0] == "env" {
                        env_section_range = Some((idx, lines.len()));
                    } else if segs.len() == 2 && segs[0] == "env" && segs[1] == "BIGBITS_TUNING" {
                        env_subtable_range = Some((idx, lines.len()));
                    }
                    cur_section = Some(segs);
                }
                Header::ArrayTable(_) => {
                    cur_section = None;
                }
            }
            continue;
        }
        if let Some((key, val)) = split_kv(trimmed) {
            if let Some(k_segs) = parse_toml_key_path(key) {
                let is_match = match cur_section.as_deref() {
                    Some([s]) if s == "env" => k_segs.len() == 1 && k_segs[0] == "BIGBITS_TUNING",
                    Some([]) => k_segs.len() == 2 && k_segs[0] == "env" && k_segs[1] == "BIGBITS_TUNING",
                    _ => false,
                };
                if is_match {
                    existing_key = Some((idx, val.to_string()));
                }
            }
        }
    }

    if let Some((idx, raw_val)) = existing_key {
        if !force_update || raw_val.trim() == entry_line.split_once('=').unwrap().1.trim() {
            return UpsertOutcome::AlreadySet(raw_val);
        }
        let mut out_lines: Vec<String> = lines.iter().map(|s| (*s).to_string()).collect();
        out_lines[idx] = if cur_section_at(&lines, idx).as_deref() == Some(&[][..]) {
            format!("env.{entry_line}")
        } else {
            entry_line
        };
        return UpsertOutcome::Updated(join_lines(&out_lines));
    }

    if let Some((start, end)) = env_subtable_range {
        if !force_update {
            return UpsertOutcome::AlreadySet("[env.BIGBITS_TUNING]".to_string());
        }
        if env_section_range.is_some() {
            // Another `[env]` header already exists; rewrite `[env.BIGBITS_TUNING]` in place to
            // avoid emitting a duplicate `[env]` table header.
            let esc = toml_escape(file);
            let mut out_lines: Vec<String> = Vec::with_capacity(lines.len());
            out_lines.extend(lines[..start].iter().map(|s| (*s).to_string()));
            out_lines.push("[env.BIGBITS_TUNING]".to_string());
            out_lines.push(format!("value = \"{esc}\""));
            if !Path::new(file).is_absolute() {
                out_lines.push("relative = true".to_string());
            }
            out_lines.extend(lines[end..].iter().map(|s| (*s).to_string()));
            return UpsertOutcome::Updated(join_lines(&out_lines));
        }
        let mut out_lines: Vec<String> = Vec::with_capacity(lines.len());
        out_lines.extend(lines[..start].iter().map(|s| (*s).to_string()));
        out_lines.push("[env]".to_string());
        out_lines.push(entry_line);
        out_lines.extend(lines[end..].iter().map(|s| (*s).to_string()));
        return UpsertOutcome::Updated(join_lines(&out_lines));
    }

    if let Some((start, end)) = env_section_range {
        // Insert before trailing blank lines at the end of `[env]`.
        let mut insert_at = end;
        while insert_at > start + 1 && lines[insert_at - 1].trim().is_empty() {
            insert_at -= 1;
        }
        let mut out_lines: Vec<String> = Vec::with_capacity(lines.len() + 1);
        out_lines.extend(lines[..insert_at].iter().map(|s| (*s).to_string()));
        out_lines.push(entry_line);
        out_lines.extend(lines[insert_at..].iter().map(|s| (*s).to_string()));
        return UpsertOutcome::Updated(join_lines(&out_lines));
    }

    let mut out = text.to_string();
    if !out.is_empty() {
        if !out.ends_with('\n') {
            out.push('\n');
        }
        if !out.ends_with("\n\n") {
            out.push('\n');
        }
    }
    out.push_str("[env]\n");
    out.push_str(&entry_line);
    out.push('\n');
    UpsertOutcome::Updated(out)
}

fn cur_section_at(lines: &[&str], target_idx: usize) -> Option<Vec<String>> {
    let mut cur: Option<Vec<String>> = Some(Vec::new());
    let mut scanner = TomlScanner::default();
    for line in &lines[..target_idx] {
        if let Some(scanned) = scanner.scan_line(line) {
            if scanned.at_top {
                match parse_header(scanned.code.trim()) {
                    Some(Header::Table(segs)) => cur = Some(segs),
                    Some(Header::ArrayTable(_)) => cur = None,
                    None => {}
                }
            }
        }
    }
    cur
}

fn join_lines(lines: &[String]) -> String {
    let mut out = lines.join("\n");
    out.push('\n');
    out
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
enum MultilineState {
    #[default]
    None,
    Basic,   // inside """..."""
    Literal, // inside '''...'''
}

#[derive(Debug, Default)]
struct TomlScanner {
    multiline: MultilineState,
    bracket_depth: usize,
}

struct ScannedLine<'a> {
    code: &'a str,
    comment: &'a str,
    at_top: bool,
}

impl TomlScanner {
    /// Scans one TOML line while tracking multiline strings (`"""..."""`, `'''...'''`) and
    /// bracket nesting across lines. Returns `None` if the line started inside a multiline string
    /// (so it cannot begin a header or key/value pair).
    fn scan_line<'a>(&mut self, line: &'a str) -> Option<ScannedLine<'a>> {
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
enum Header {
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

/// Parses a TOML bare, quoted, or dotted key path (such as `profile."release"`,
/// `patch.'https://example.com/a.git'.foo`, or `"foo:0.1.0".path`) into its unescaped segments.
fn parse_toml_key_path(s: &str) -> Option<Vec<String>> {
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
            while i < b.len()
                && (b[i].is_ascii_alphanumeric() || b[i] == b'_' || b[i] == b'-')
            {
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

fn parse_header(trimmed: &str) -> Option<Header> {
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

fn parse_toml_sections(toml_text: &str) -> Vec<(Vec<String>, Vec<&str>)> {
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
                // `[[array-of-tables]]` terminates any preceding `[table]` section and is never
                // copied as a `[profile.*]` / `[patch.*]` / `[replace]` section.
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

fn split_kv(trimmed: &str) -> Option<(&str, &str)> {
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

fn parse_toml_string(val: &str) -> Option<String> {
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

// --- Cargo config inspection (target & BIGBITS_TUNING) ---

#[derive(Default, Debug, Clone, PartialEq, Eq)]
struct CargoConfigInfo {
    build_target: Option<String>,
    bigbits_tuning: Option<PathBuf>,
}

fn parse_cargo_config_toml(text: &str, config_base_dir: &Path) -> CargoConfigInfo {
    let mut info = CargoConfigInfo::default();
    let mut scanner = TomlScanner::default();
    let mut cur_section: Option<Vec<String>> = Some(Vec::new());
    let mut subtable_val: Option<String> = None;
    let mut subtable_rel = false;
    let is_env_sub = |sec: &Option<Vec<String>>| {
        matches!(sec.as_deref(), Some([a, b]) if a == "env" && b == "BIGBITS_TUNING")
    };

    for line in text.lines() {
        let Some(scanned) = scanner.scan_line(line) else {
            continue;
        };
        if !scanned.at_top {
            continue;
        }
        let trimmed = scanned.code.trim();
        if trimmed.is_empty() {
            continue;
        }
        if let Some(hdr) = parse_header(trimmed) {
            if is_env_sub(&cur_section) {
                if let Some(v) = subtable_val.take() {
                    info.bigbits_tuning = Some(resolve_config_path(&v, subtable_rel, config_base_dir));
                }
                subtable_rel = false;
            }
            cur_section = match hdr {
                Header::Table(segs) => Some(segs),
                Header::ArrayTable(_) => None,
            };
            continue;
        }
        let Some((key, val)) = split_kv(trimmed) else { continue };
        let Some(k_segs) = parse_toml_key_path(key) else { continue };
        let is_build_target = match cur_section.as_deref() {
            Some([s]) if s == "build" => k_segs.len() == 1 && k_segs[0] == "target",
            Some([]) => k_segs.len() == 2 && k_segs[0] == "build" && k_segs[1] == "target",
            _ => false,
        };
        let is_env_tuning = match cur_section.as_deref() {
            Some([s]) if s == "env" => k_segs.len() == 1 && k_segs[0] == "BIGBITS_TUNING",
            Some([]) => k_segs.len() == 2 && k_segs[0] == "env" && k_segs[1] == "BIGBITS_TUNING",
            _ => false,
        };
        if is_build_target {
            if let Some(s) = parse_toml_string(val) {
                info.build_target = Some(s);
            }
        } else if is_env_tuning {
            if let Some(s) = parse_toml_string(val) {
                info.bigbits_tuning = Some(PathBuf::from(s));
            } else if val.starts_with('{') && val.ends_with('}') {
                let (mut v, mut rel) = (None, false);
                for part in split_inline_table(&val[1..val.len() - 1]) {
                    if let Some((ik, iv)) = split_kv(part.trim()) {
                        if let Some(ik_segs) = parse_toml_key_path(ik) {
                            if ik_segs.len() == 1 && ik_segs[0] == "value" {
                                v = parse_toml_string(iv);
                            } else if ik_segs.len() == 1 && ik_segs[0] == "relative" {
                                rel = iv.trim() == "true";
                            }
                        }
                    }
                }
                if let Some(s) = v {
                    info.bigbits_tuning = Some(resolve_config_path(&s, rel, config_base_dir));
                }
            }
        } else if is_env_sub(&cur_section) {
            if k_segs.len() == 1 && k_segs[0] == "value" {
                subtable_val = parse_toml_string(val);
            } else if k_segs.len() == 1 && k_segs[0] == "relative" {
                subtable_rel = val.trim() == "true";
            }
        }
    }
    if is_env_sub(&cur_section) {
        if let Some(v) = subtable_val {
            info.bigbits_tuning = Some(resolve_config_path(&v, subtable_rel, config_base_dir));
        }
    }
    info
}

fn split_inline_table(inner: &str) -> Vec<&str> {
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

fn resolve_config_path(val: &str, relative: bool, base_dir: &Path) -> PathBuf {
    let p = PathBuf::from(val);
    if relative && !p.is_absolute() {
        base_dir.join(p)
    } else {
        p
    }
}

fn discover_cargo_config(start_dir: &Path) -> CargoConfigInfo {
    let mut merged = CargoConfigInfo::default();
    let mut dir = Some(start_dir);
    while let Some(d) = dir {
        for cand in [d.join(".cargo/config.toml"), d.join(".cargo/config")] {
            if let Ok(text) = fs::read_to_string(&cand) {
                let info = parse_cargo_config_toml(&text, d);
                if merged.build_target.is_none() {
                    merged.build_target = info.build_target;
                }
                if merged.bigbits_tuning.is_none() {
                    merged.bigbits_tuning = info.bigbits_tuning;
                }
                break;
            }
        }
        dir = d.parent();
    }
    merged
}

// --- Release profile and `[patch]`/`[replace]` extraction from project Cargo.toml ---

#[derive(Debug, Default, PartialEq, Eq)]
struct ExtractedProfiles {
    root: String,
    sections: String,
}

#[derive(Debug, Default, PartialEq, Eq)]
struct ExtractedPatches {
    root: String,
    sections: String,
    sources: Vec<String>,
}

/// Extracts `[profile.release]`, any `[profile.release.*]` subsections, top-level dotted
/// `profile.release.*` keys, and any custom base profile named via `inherits = "..."`.
fn extract_release_profiles_parts(cargo_toml: &str) -> ExtractedProfiles {
    let sections = parse_toml_sections(cargo_toml);

    let mut wanted: Vec<String> = vec!["release".to_string()];
    let mut idx = 0;
    while idx < wanted.len() {
        let prof = wanted[idx].clone();
        for (hdr, lines) in &sections {
            if hdr.is_empty() {
                let mut scanner = TomlScanner::default();
                for line in lines {
                    if let Some(scanned) = scanner.scan_line(line) {
                        if scanned.at_top {
                            if let Some((k, v)) = split_kv(scanned.code.trim()) {
                                if let Some(k_segs) = parse_toml_key_path(k) {
                                    if k_segs.len() == 3
                                        && k_segs[0] == "profile"
                                        && k_segs[1] == prof
                                        && k_segs[2] == "inherits"
                                    {
                                        if let Some(parent) = parse_toml_string(v) {
                                            if !matches!(
                                                parent.as_str(),
                                                "dev" | "release" | "test" | "bench"
                                            ) && !wanted.contains(&parent)
                                            {
                                                wanted.push(parent);
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            } else if hdr.len() == 2 && hdr[0] == "profile" && hdr[1] == prof {
                let mut scanner = TomlScanner::default();
                for line in lines.iter().skip(1) {
                    if let Some(scanned) = scanner.scan_line(line) {
                        if scanned.at_top {
                            if let Some((k, v)) = split_kv(scanned.code.trim()) {
                                if parse_toml_key_path(k).as_deref() == Some(&["inherits".to_string()][..]) {
                                    if let Some(parent) = parse_toml_string(v) {
                                        if !matches!(
                                            parent.as_str(),
                                            "dev" | "release" | "test" | "bench"
                                        ) && !wanted.contains(&parent)
                                        {
                                            wanted.push(parent);
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        idx += 1;
    }

    let mut root = String::new();
    let mut out = String::new();
    for (hdr, lines) in &sections {
        if hdr.is_empty() {
            let mut scanner = TomlScanner::default();
            let mut keeping = false;
            for line in lines {
                match scanner.scan_line(line) {
                    Some(scanned) if scanned.at_top => {
                        let matched = split_kv(scanned.code.trim())
                            .and_then(|(k, _)| parse_toml_key_path(k))
                            .is_some_and(|k_segs| {
                                k_segs.len() >= 2
                                    && k_segs[0] == "profile"
                                    && wanted.contains(&k_segs[1])
                            });
                        keeping = matched;
                        if keeping {
                            root.push_str(line);
                            root.push('\n');
                        }
                    }
                    _ => {
                        if keeping {
                            root.push_str(line);
                            root.push('\n');
                        }
                    }
                }
            }
            continue;
        }
        let keep = hdr.len() >= 2 && hdr[0] == "profile" && wanted.contains(&hdr[1]);
        if keep {
            if !out.is_empty() {
                out.push('\n');
            }
            for l in lines {
                out.push_str(l);
                out.push('\n');
            }
        }
    }
    ExtractedProfiles {
        root: root.trim_end().to_string(),
        sections: out.trim_end().to_string(),
    }
}

#[cfg(test)]
fn extract_release_profiles(cargo_toml: &str) -> String {
    let p = extract_release_profiles_parts(cargo_toml);
    match (p.root.is_empty(), p.sections.is_empty()) {
        (true, _) => p.sections,
        (_, true) => p.root,
        (false, false) => format!("{}\n\n{}", p.root, p.sections),
    }
}

fn normalize_patch_source(src: &str) -> String {
    let trimmed = src.trim().trim_end_matches('/');
    let stripped = trimmed.strip_suffix(".git").unwrap_or(trimmed);
    stripped.trim_end_matches('/').to_string()
}

fn is_path_key(key: &str) -> bool {
    parse_toml_key_path(key)
        .and_then(|segs| segs.last().cloned())
        .is_some_and(|last| last == "path")
}

fn rebase_patch_line(line: &str, scanned: &ScannedLine<'_>, workspace_root: &Path) -> String {
    if !scanned.at_top {
        return line.to_string();
    }
    let trimmed = scanned.code.trim();
    let Some((key, val)) = split_kv(trimmed) else {
        return line.to_string();
    };
    let indent_len = line.len() - line.trim_start().len();
    let indent = &line[..indent_len];
    let trailing_comment = if scanned.comment.is_empty() {
        String::new()
    } else {
        format!(" {}", scanned.comment)
    };

    if is_path_key(key) {
        if let Some(p) = parse_toml_string(val) {
            if !Path::new(&p).is_absolute() {
                let abs = workspace_root.join(&p);
                return format!(
                    "{indent}{key} = \"{}\"{trailing_comment}",
                    toml_escape(&abs.display().to_string())
                );
            }
        }
        return line.to_string();
    }

    if val.starts_with('{') && val.ends_with('}') {
        let mut changed = false;
        let mut new_parts = Vec::new();
        for part in split_inline_table(&val[1..val.len() - 1]) {
            let p_trim = part.trim();
            if let Some((ik, iv)) = split_kv(p_trim) {
                if is_path_key(ik) {
                    if let Some(p) = parse_toml_string(iv) {
                        if !Path::new(&p).is_absolute() {
                            let abs = workspace_root.join(&p);
                            new_parts.push(format!(
                                "{ik} = \"{}\"",
                                toml_escape(&abs.display().to_string())
                            ));
                            changed = true;
                            continue;
                        }
                    }
                }
            }
            if !p_trim.is_empty() {
                new_parts.push(p_trim.to_string());
            }
        }
        if changed {
            return format!(
                "{indent}{key} = {{ {} }}{trailing_comment}",
                new_parts.join(", ")
            );
        }
    }
    line.to_string()
}

/// Extracts workspace `[patch]` / `[patch.*]` and `[replace]` sections (as well as any top-level
/// dotted `patch.*` / `replace.*` entries), rebasing relative `path` entries against
/// `workspace_root` so they remain valid inside `target/bigbits-tune/Cargo.toml`.
/// Also returns the normalized `[patch.<source>]` source names already present so `local_patches`
/// won't emit duplicate table headers.
fn extract_patch_and_replace_parts(cargo_toml: &str, workspace_root: &Path) -> ExtractedPatches {
    let sections = parse_toml_sections(cargo_toml);
    let mut root = String::new();
    let mut out = String::new();
    let mut patch_sources = Vec::new();
    let mut push_source = |src: &str| {
        let norm = normalize_patch_source(src);
        if !patch_sources.contains(&norm) {
            patch_sources.push(norm);
        }
    };

    for (hdr, lines) in &sections {
        if hdr.is_empty() {
            let mut scanner = TomlScanner::default();
            let mut keeping = false;
            for line in lines {
                match scanner.scan_line(line) {
                    Some(ref scanned) if scanned.at_top => {
                        let k_segs = split_kv(scanned.code.trim())
                            .and_then(|(k, _)| parse_toml_key_path(k));
                        let matched = k_segs
                            .as_ref()
                            .and_then(|s| s.first())
                            .is_some_and(|s| s == "patch" || s == "replace");
                        keeping = matched;
                        if keeping {
                            if let Some(segs) = &k_segs {
                                if segs[0] == "patch" {
                                    if let Some(src) = segs.get(1) {
                                        push_source(src);
                                    }
                                }
                            }
                            root.push_str(&rebase_patch_line(line, scanned, workspace_root));
                            root.push('\n');
                        }
                    }
                    _ => {
                        if keeping {
                            root.push_str(line);
                            root.push('\n');
                        }
                    }
                }
            }
            continue;
        }

        let keep = hdr
            .first()
            .is_some_and(|s| s == "patch" || s == "replace");
        if !keep {
            continue;
        }
        if hdr[0] == "patch" {
            if let Some(src) = hdr.get(1) {
                push_source(src);
            }
        }
        if !out.is_empty() {
            out.push('\n');
        }
        let mut scanner = TomlScanner::default();
        for (i, l) in lines.iter().enumerate() {
            let scanned = scanner.scan_line(l);
            if i == 0 {
                out.push_str(l);
            } else if let Some(ref s) = scanned {
                if hdr.len() == 1 && hdr[0] == "patch" && s.at_top {
                    if let Some(k_segs) =
                        split_kv(s.code.trim()).and_then(|(k, _)| parse_toml_key_path(k))
                    {
                        if let Some(src) = k_segs.first() {
                            push_source(src);
                        }
                    }
                }
                out.push_str(&rebase_patch_line(l, s, workspace_root));
            } else {
                out.push_str(l);
            }
            out.push('\n');
        }
    }
    ExtractedPatches {
        root: root.trim_end().to_string(),
        sections: out.trim_end().to_string(),
        sources: patch_sources,
    }
}

#[cfg(test)]
fn extract_patch_and_replace_sections(
    cargo_toml: &str,
    workspace_root: &Path,
) -> (String, Vec<String>) {
    let p = extract_patch_and_replace_parts(cargo_toml, workspace_root);
    let combined = match (p.root.is_empty(), p.sections.is_empty()) {
        (true, _) => p.sections,
        (_, true) => p.root,
        (false, false) => format!("{}\n\n{}", p.root, p.sections),
    };
    (combined, p.sources)
}

// --- Harness discovery, feature forwarding, and execution ---

#[derive(Debug)]
struct ProjectInfo {
    workspace_root: PathBuf,
    target_directory: PathBuf,
    big_bits_dir: PathBuf,
    big_bits_version: String,
    project_features: Vec<String>,
    local_patches: Vec<(String, String, PathBuf)>, // (git_url, crate_name, local_dir)
}

fn discover_project(opts: &DriverOpts) -> Result<ProjectInfo, String> {
    let meta = run_metadata(opts, false)?;
    let workspace_root = PathBuf::from(meta.get_str("workspace_root").ok_or("missing `workspace_root` in cargo metadata")?);
    let target_directory = PathBuf::from(meta.get_str("target_directory").ok_or("missing `target_directory` in cargo metadata")?);
    let packages = meta.get_array("packages").ok_or("missing `packages` in cargo metadata")?;

    let mut bb_pkgs: Vec<&json::Value> = packages
        .iter()
        .filter(|p| p.get_str("name") == Some("big_bits"))
        .collect();
    if bb_pkgs.is_empty() {
        return Err(
            "this workspace does not depend on `big_bits` (run `cargo add big_bits` first, or invoke `cargo bigbits` from a project using `big_bits`)"
                .to_string(),
        );
    }

    let ws_members: Vec<&str> = meta
        .get_array("workspace_members")
        .map(|a| a.iter().filter_map(|v| v.as_str()).collect())
        .unwrap_or_default();

    let bb = if bb_pkgs.len() == 1 {
        bb_pkgs.remove(0)
    } else {
        // Prefer a workspace member itself, then a direct dependency of a workspace member.
        if let Some(pos) = bb_pkgs.iter().position(|p| p.get_str("id").is_some_and(|id| ws_members.contains(&id))) {
            bb_pkgs.remove(pos)
        } else {
            let ids: Vec<String> = bb_pkgs
                .iter()
                .filter_map(|p| p.get_str("id").map(String::from))
                .collect();
            return Err(format!("multiple versions of `big_bits` found in dependency graph:\n  {}", ids.join("\n  ")));
        }
    };

    let bb_id = bb.get_str("id").ok_or("missing `id` for `big_bits`")?;
    let bb_version = bb.get_str("version").unwrap_or("0.0.0").to_string();
    let bb_manifest = PathBuf::from(bb.get_str("manifest_path").ok_or("missing `manifest_path` for `big_bits`")?);
    let big_bits_dir = bb_manifest
        .parent()
        .ok_or("invalid `manifest_path` for `big_bits`")?
        .to_path_buf();

    // Read resolved features enabled on `big_bits` by this project.
    let mut project_features = Vec::new();
    if let Some(nodes) = meta.get("resolve").and_then(|r| r.get_array("nodes")) {
        if let Some(node) = nodes.iter().find(|n| n.get_str("id") == Some(bb_id)) {
            if let Some(feats) = node.get_array("features") {
                for f in feats.iter().filter_map(|v| v.as_str()) {
                    project_features.push(f.to_string());
                }
            }
        }
    }

    // Forward any local path `[patch]` on `bigbits-fft` or `bigbits-ntt` so patched checkouts work.
    let mut local_patches = Vec::new();
    for (dep_name, git_url) in [
        ("bigbits-fft", "https://github.com/AidanRS5772/bigbits-fft"),
        ("bigbits-ntt", "https://github.com/AidanRS5772/bigbits-ntt"),
    ] {
        if let Some(pkg) = packages
            .iter()
            .find(|p| p.get_str("name") == Some(dep_name) && p.get("source").is_some_and(json::Value::is_null))
        {
            if let Some(dir) = pkg.get_str("manifest_path").and_then(|p| Path::new(p).parent()) {
                local_patches.push((git_url.to_string(), dep_name.to_string(), dir.to_path_buf()));
            }
        }
    }

    Ok(ProjectInfo {
        workspace_root,
        target_directory,
        big_bits_dir,
        big_bits_version: bb_version,
        project_features,
        local_patches,
    })
}

fn resolve_harness_features(project_features: &[String], opts: &DriverOpts) -> Vec<String> {
    let mut out: Vec<String> = vec!["tune".to_string()];
    let mut push_unique = |f: String| {
        if !out.contains(&f) {
            out.push(f);
        }
    };

    // GPU feature: follow project unless explicitly overridden.
    let want_gpu = match opts.gpu_override {
        Some(v) => v,
        None => project_features.iter().any(|f| f == "gpu"),
    };
    if want_gpu {
        push_unique("gpu".to_string());
    }

    // FFT verification tier: follow project unless overridden via --fft-verify.
    match opts.fft_verify_override {
        Some(None) => {}
        Some(Some(bits)) => push_unique(format!("fft-verify-{bits}")),
        None => {
            for tier in ["fft-verify-40", "fft-verify-80", "fft-verify-120", "fft-verify-160", "fft-verify-200"] {
                if project_features.iter().any(|f| f == tier) {
                    push_unique(tier.to_string());
                }
            }
        }
    }

    for f in &opts.extra_features {
        if f != "_bench_internals" {
            push_unique(f.clone());
        }
    }
    out
}

fn is_timing_command(cmd: &str) -> bool {
    !matches!(cmd, "list" | "status" | "help" | "--help" | "-h")
}

fn has_flag(args: &[String], name: &str) -> bool {
    let prefix = format!("{name}=");
    for a in args {
        if a == "--" {
            break;
        }
        if a == name || a.starts_with(&prefix) {
            return true;
        }
    }
    false
}

fn extract_out_arg(args: &[String]) -> Option<PathBuf> {
    let mut found = None;
    let mut i = 0;
    while i < args.len() {
        let a = args[i].as_str();
        if a == "--" {
            break;
        }
        if a == "--out" {
            if let Some(v) = args.get(i + 1) {
                if !v.is_empty() && !v.starts_with("--") && v != "-h" {
                    found = Some(PathBuf::from(v));
                }
                i += 2;
                continue;
            }
        } else if let Some(v) = a.strip_prefix("--out=") {
            if !v.is_empty() {
                found = Some(PathBuf::from(v));
            }
        }
        i += 1;
    }
    found
}

fn locked_failure_hint(opts: &DriverOpts) -> Option<String> {
    let flag = match (opts.frozen, opts.locked) {
        (true, true) => "`--frozen` and `--locked`",
        (true, false) => "`--frozen`",
        (false, true) => "`--locked`",
        (false, false) => return None,
    };
    let alt = if opts.frozen {
        "`--offline` (without `--frozen`)"
    } else {
        "re-running without `--locked`"
    };
    Some(format!(
        "note: the tuning harness failed with {flag}. Building the temporary `bigbits-tune` \
         harness crate enables `big_bits/tune` (which adds optional dependencies such as \
         `nalgebra`) and introduces a temporary harness root package, so the project's \
         `Cargo.lock` usually cannot satisfy {flag} verbatim.\n\
         note: try {alt} so Cargo can resolve the harness lockfile under `target/bigbits-tune/` \
         without modifying your project's `Cargo.lock`."
    ))
}

fn fnv1a(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x100_0000_01b3);
    }
    h
}

fn write_if_changed(path: &Path, content: &str) -> Result<bool, String> {
    if fs::read_to_string(path).ok().as_deref() == Some(content) {
        return Ok(false);
    }
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).map_err(|e| format!("failed to create {}: {e}", parent.display()))?;
    }
    fs::write(path, content).map_err(|e| format!("failed to write {}: {e}", path.display()))?;
    Ok(true)
}

fn run_harness(opts: &DriverOpts, pass: &[String]) -> Result<ExitCode, String> {
    let cmd_name = pass.first().map(String::as_str).unwrap_or("");
    let info = discover_project(opts)?;
    let cfg = discover_cargo_config(&info.workspace_root);

    // Cross-compilation guard: refuse timing commands when target != host unless --allow-cross.
    let host = rustc_host_triple()?;
    let env_target = env::var("CARGO_BUILD_TARGET").ok().filter(|s| !s.is_empty());
    let effective_target = opts.target.clone().or(env_target).or(cfg.build_target.clone());
    if let Some(ref tgt) = effective_target {
        if tgt != &host && is_timing_command(cmd_name) && !opts.allow_cross {
            return Err(format!(
                "refusing to run `{cmd_name}` for target `{tgt}` on host `{host}`: timings must be measured on the target machine.\n\
                 Run `cargo bigbits {cmd_name}` on `{tgt}`, or pass `--allow-cross` to override."
            ));
        }
    }

    let features = resolve_harness_features(&info.project_features, opts);
    let ws_cargo_toml = fs::read_to_string(info.workspace_root.join("Cargo.toml")).unwrap_or_default();
    let release_profiles = extract_release_profiles_parts(&ws_cargo_toml);
    let patches = extract_patch_and_replace_parts(&ws_cargo_toml, &info.workspace_root);

    let harness_dir = info.target_directory.join("bigbits-tune");
    let harness_manifest = harness_dir.join("Cargo.toml");
    let harness_main = harness_dir.join("src/main.rs");
    let harness_target = harness_dir.join("target");

    let feats_toml = features
        .iter()
        .map(|f| format!("\"{}\"", toml_escape(f)))
        .collect::<Vec<_>>()
        .join(", ");
    let mut manifest = format!(
        "# Generated by `cargo bigbits` for big_bits v{}.\n\
         # Safe to delete (`cargo clean` removes it).\n",
        info.big_bits_version,
    );
    if !patches.root.is_empty() {
        manifest.push_str(&patches.root);
        manifest.push('\n');
    }
    if !release_profiles.root.is_empty() {
        manifest.push_str(&release_profiles.root);
        manifest.push('\n');
    }
    if !patches.root.is_empty() || !release_profiles.root.is_empty() {
        manifest.push('\n');
    }
    manifest.push_str(&format!(
        "[package]\n\
         name = \"bigbits-tune\"\n\
         version = \"0.0.0\"\n\
         edition = \"2021\"\n\
         publish = false\n\n\
         [workspace]\n\n\
         [dependencies]\n\
         big_bits = {{ path = \"{}\", default-features = false, features = [{feats_toml}] }}\n",
        toml_escape(&info.big_bits_dir.display().to_string()),
    ));
    if !patches.sections.is_empty() {
        manifest.push('\n');
        manifest.push_str(&patches.sections);
        manifest.push('\n');
    }
    for (git_url, dep_name, local_dir) in &info.local_patches {
        let norm_url = normalize_patch_source(git_url);
        if patches.sources.contains(&norm_url) {
            continue;
        }
        manifest.push_str(&format!(
            "\n[patch.\"{}\"]\n{dep_name} = {{ path = \"{}\" }}\n",
            toml_escape(git_url),
            toml_escape(&local_dir.display().to_string()),
        ));
    }
    if !release_profiles.sections.is_empty() {
        manifest.push('\n');
        manifest.push_str(&release_profiles.sections);
        manifest.push('\n');
    }

    let main_rs = "fn main() {\n    big_bits::tuning::cli();\n}\n";
    let manifest_changed = write_if_changed(&harness_manifest, &manifest)?;
    write_if_changed(&harness_main, main_rs)?;

    // Seed the harness Cargo.lock from the project's Cargo.lock (when first created or when the
    // project's lockfile changed) so dependency versions match the project verbatim.
    let src_lock = info.workspace_root.join("Cargo.lock");
    let dst_lock = harness_dir.join("Cargo.lock");
    let stamp_path = harness_dir.join(".lock-stamp");
    if let Ok(lock_bytes) = fs::read(&src_lock) {
        let stamp = format!("{:016x}", fnv1a(&lock_bytes));
        let prev = fs::read_to_string(&stamp_path).ok();
        if !dst_lock.exists() || manifest_changed || prev.as_deref() != Some(stamp.as_str()) {
            fs::write(&dst_lock, &lock_bytes).map_err(|e| format!("failed to copy Cargo.lock: {e}"))?;
            let _ = fs::write(&stamp_path, &stamp);
        }
    }

    // Effective BIGBITS_TUNING configured by env or `.cargo/config.toml`.
    let env_tuning = env::var_os("BIGBITS_TUNING").filter(|p| !p.is_empty()).map(PathBuf::from);
    let configured_tuning = env_tuning.or(cfg.bigbits_tuning);

    // Prepare forwarded CLI args. For `tune` when BIGBITS_TUNING is not configured yet and no
    // explicit `--out` or `--write-preset` was passed, write directly to `<ws_root>/bigbits-tuning.toml`
    // so a subsequent `cargo bigbits init` picks up the exact same file.
    let mut forwarded = pass.to_vec();
    let default_out = info.workspace_root.join(DEFAULT_TUNING_FILE);
    let mut auto_out: Option<PathBuf> = None;
    let is_help = has_flag(&forwarded, "--help") || has_flag(&forwarded, "-h");
    let watched_out = if cmd_name == "tune" && !is_help && !has_flag(&forwarded, "--write-preset") {
        if let Some(explicit) = extract_out_arg(&forwarded) {
            Some(if explicit.is_absolute() {
                explicit
            } else {
                info.workspace_root.join(explicit)
            })
        } else if has_flag(&forwarded, "--out") {
            // Malformed `--out` (missing/empty value): let the tuner report the error cleanly.
            None
        } else if let Some(ref p) = configured_tuning {
            Some(p.clone())
        } else {
            forwarded.push("--out".to_string());
            forwarded.push(default_out.display().to_string());
            auto_out = Some(default_out.clone());
            Some(default_out.clone())
        }
    } else {
        None
    };
    let existed_before = watched_out.as_ref().is_some_and(|p| p.exists());

    let mut cargo = Command::new(cargo_bin());
    cargo
        .current_dir(&info.workspace_root)
        .env("BIGBITS_TUNE_HARNESS", "1")
        .env("CARGO_TARGET_DIR", &harness_target)
        .args(["run", "--release", "--manifest-path"])
        .arg(&harness_manifest);
    if opts.quiet {
        cargo.arg("--quiet");
    }
    if opts.offline {
        cargo.arg("--offline");
    }
    if opts.frozen {
        cargo.arg("--frozen");
    }
    if opts.locked {
        cargo.arg("--locked");
    }
    // If project sets a cross target for a non-timing command (like `list` or `status`), build the
    // harness for the host so it can actually run unless the user explicitly passed `--target`.
    if let Some(ref t) = opts.target {
        cargo.arg("--target").arg(t);
    } else if effective_target.as_deref().is_some_and(|t| t != host) && !is_timing_command(cmd_name) {
        cargo.arg("--target").arg(&host);
    }
    cargo.arg("--").args(&forwarded);

    if opts.verbose {
        eprintln!("--- harness Cargo.toml ({}) ---\n{manifest}---", harness_manifest.display());
        eprintln!("running: {cargo:?}");
    }

    let status = cargo
        .status()
        .map_err(|e| format!("failed to build/run tuning harness: {e}"))?;

    if status.success() {
        if let Some(out_path) = auto_out {
            if out_path.exists() {
                eprintln!(
                    "note: wrote {}, but BIGBITS_TUNING is not configured yet.\n\
                     note: run `cargo bigbits init` so `cargo build` picks it up.",
                    out_path.display()
                );
            }
        } else if cmd_name == "tune" && !existed_before {
            if let Some(ref out_path) = watched_out {
                if out_path.exists() && configured_tuning.is_some() {
                    // If `big_bits` was built before the tuning file existed, its build script
                    // had no `rerun-if-changed` on that path yet; clean `big_bits` so the next
                    // `cargo build` re-runs `build.rs` with the newly created tuning file.
                    let mut clean = Command::new(cargo_bin());
                    clean
                        .current_dir(&info.workspace_root)
                        .args(["clean", "-p", "big_bits"]);
                    if let Some(m) = &opts.manifest_path {
                        clean.arg("--manifest-path").arg(m);
                    }
                    if opts.offline {
                        clean.arg("--offline");
                    }
                    let _ = clean.output();
                }
            }
        }
        if cmd_name == "status"
            && !has_flag(pass, "--file")
            && configured_tuning.is_none()
            && default_out.exists()
        {
            eprintln!(
                "note: {} exists, but BIGBITS_TUNING is not configured; run `cargo bigbits init` so `cargo build` uses it.",
                default_out.display()
            );
        }
        Ok(ExitCode::SUCCESS)
    } else {
        if status.code() != Some(2) {
            if let Some(hint) = locked_failure_hint(opts) {
                eprintln!("{hint}");
            }
        }
        Ok(ExitCode::from(status.code().and_then(|c| u8::try_from(c).ok()).unwrap_or(1)))
    }
}

// --- Minimal pure-`std` JSON parser for `cargo metadata --format-version 1` ---

mod json {
    use std::collections::BTreeMap;

    #[derive(Debug, Clone, PartialEq)]
    pub enum Value {
        Null,
        Bool(bool),
        Num(f64),
        Str(String),
        Arr(Vec<Value>),
        Obj(BTreeMap<String, Value>),
    }

    impl Value {
        pub fn is_null(&self) -> bool {
            matches!(self, Value::Null)
        }
        pub fn as_str(&self) -> Option<&str> {
            match self {
                Value::Str(s) => Some(s),
                _ => None,
            }
        }
        pub fn get(&self, key: &str) -> Option<&Value> {
            match self {
                Value::Obj(m) => m.get(key),
                _ => None,
            }
        }
        pub fn get_str(&self, key: &str) -> Option<&str> {
            self.get(key).and_then(Value::as_str)
        }
        pub fn get_array(&self, key: &str) -> Option<&[Value]> {
            match self.get(key) {
                Some(Value::Arr(a)) => Some(a),
                _ => None,
            }
        }
    }

    struct Parser<'a> {
        b: &'a [u8],
        i: usize,
    }

    pub fn parse(input: &str) -> Result<Value, String> {
        let mut p = Parser { b: input.as_bytes(), i: 0 };
        let v = p.value()?;
        p.ws();
        if p.i != p.b.len() {
            return Err(format!("trailing bytes at offset {}", p.i));
        }
        Ok(v)
    }

    impl<'a> Parser<'a> {
        fn ws(&mut self) {
            while self.i < self.b.len() && matches!(self.b[self.i], b' ' | b'\t' | b'\r' | b'\n') {
                self.i += 1;
            }
        }
        fn peek(&self) -> Option<u8> {
            self.b.get(self.i).copied()
        }
        fn bump(&mut self) -> Result<u8, String> {
            let c = self.peek().ok_or_else(|| format!("unexpected EOF at {}", self.i))?;
            self.i += 1;
            Ok(c)
        }
        fn expect(&mut self, lit: &[u8]) -> Result<(), String> {
            if self.b[self.i..].starts_with(lit) {
                self.i += lit.len();
                Ok(())
            } else {
                Err(format!("expected {:?} at offset {}", String::from_utf8_lossy(lit), self.i))
            }
        }
        fn value(&mut self) -> Result<Value, String> {
            self.ws();
            match self.peek() {
                Some(b'n') => {
                    self.expect(b"null")?;
                    Ok(Value::Null)
                }
                Some(b't') => {
                    self.expect(b"true")?;
                    Ok(Value::Bool(true))
                }
                Some(b'f') => {
                    self.expect(b"false")?;
                    Ok(Value::Bool(false))
                }
                Some(b'"') => self.string().map(Value::Str),
                Some(b'[') => self.array().map(Value::Arr),
                Some(b'{') => self.object().map(Value::Obj),
                Some(b'-' | b'0'..=b'9') => self.number().map(Value::Num),
                Some(c) => Err(format!("unexpected byte {:?} at offset {}", c as char, self.i)),
                None => Err("unexpected EOF".to_string()),
            }
        }
        fn string(&mut self) -> Result<String, String> {
            if self.bump()? != b'"' {
                return Err(format!("expected '\"' at {}", self.i));
            }
            let mut out = String::new();
            loop {
                let start = self.i;
                while self.i < self.b.len() && self.b[self.i] != b'"' && self.b[self.i] != b'\\' {
                    self.i += 1;
                }
                let chunk = std::str::from_utf8(&self.b[start..self.i]).map_err(|e| e.to_string())?;
                out.push_str(chunk);
                match self.bump()? {
                    b'"' => return Ok(out),
                    b'\\' => match self.bump()? {
                        b'"' => out.push('"'),
                        b'\\' => out.push('\\'),
                        b'/' => out.push('/'),
                        b'b' => out.push('\u{0008}'),
                        b'f' => out.push('\u{000c}'),
                        b'n' => out.push('\n'),
                        b'r' => out.push('\r'),
                        b't' => out.push('\t'),
                        b'u' => {
                            let u1 = self.hex4()?;
                            if (0xD800..=0xDBFF).contains(&u1) {
                                self.expect(b"\\u")?;
                                let u2 = self.hex4()?;
                                if !(0xDC00..=0xDFFF).contains(&u2) {
                                    return Err(format!("invalid UTF-16 surrogate pair at {}", self.i));
                                }
                                let cp = 0x10000 + (((u1 as u32 - 0xD800) << 10) | (u2 as u32 - 0xDC00));
                                out.push(char::from_u32(cp).ok_or("invalid Unicode scalar")?);
                            } else {
                                out.push(char::from_u32(u1 as u32).ok_or("invalid Unicode scalar")?);
                            }
                        }
                        other => return Err(format!("invalid escape \\{} at {}", other as char, self.i)),
                    },
                    _ => unreachable!(),
                }
            }
        }
        fn hex4(&mut self) -> Result<u16, String> {
            if self.i + 4 > self.b.len() {
                return Err("truncated \\uXXXX escape".to_string());
            }
            let s = std::str::from_utf8(&self.b[self.i..self.i + 4]).map_err(|e| e.to_string())?;
            self.i += 4;
            u16::from_str_radix(s, 16).map_err(|_| format!("bad hex escape `{s}`"))
        }
        fn number(&mut self) -> Result<f64, String> {
            let start = self.i;
            if self.peek() == Some(b'-') {
                self.i += 1;
            }
            while matches!(self.peek(), Some(b'0'..=b'9')) {
                self.i += 1;
            }
            if self.peek() == Some(b'.') {
                self.i += 1;
                while matches!(self.peek(), Some(b'0'..=b'9')) {
                    self.i += 1;
                }
            }
            if matches!(self.peek(), Some(b'e' | b'E')) {
                self.i += 1;
                if matches!(self.peek(), Some(b'+' | b'-')) {
                    self.i += 1;
                }
                while matches!(self.peek(), Some(b'0'..=b'9')) {
                    self.i += 1;
                }
            }
            let s = std::str::from_utf8(&self.b[start..self.i]).map_err(|e| e.to_string())?;
            s.parse::<f64>().map_err(|_| format!("invalid number `{s}`"))
        }
        fn array(&mut self) -> Result<Vec<Value>, String> {
            self.bump()?; // '['
            let mut out = Vec::new();
            self.ws();
            if self.peek() == Some(b']') {
                self.i += 1;
                return Ok(out);
            }
            loop {
                out.push(self.value()?);
                self.ws();
                match self.bump()? {
                    b',' => continue,
                    b']' => return Ok(out),
                    c => return Err(format!("expected ',' or ']' in array, got {:?} at {}", c as char, self.i)),
                }
            }
        }
        fn object(&mut self) -> Result<BTreeMap<String, Value>, String> {
            self.bump()?; // '{'
            let mut map = BTreeMap::new();
            self.ws();
            if self.peek() == Some(b'}') {
                self.i += 1;
                return Ok(map);
            }
            loop {
                self.ws();
                let key = self.string()?;
                self.ws();
                if self.bump()? != b':' {
                    return Err(format!("expected ':' after key `{key}` at {}", self.i));
                }
                let val = self.value()?;
                map.insert(key, val);
                self.ws();
                match self.bump()? {
                    b',' => continue,
                    b'}' => return Ok(map),
                    c => return Err(format!("expected ',' or '}}' in object, got {:?} at {}", c as char, self.i)),
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_json_parser() {
        let v = json::parse(r#"{"a": [1, -2.5, true, false, null, "hi\n\"\\u0041\u0042\uD83D\uDE00"], "b": {}}"#).unwrap();
        let arr = v.get_array("a").unwrap();
        assert_eq!(arr.len(), 6);
        assert_eq!(arr[0], json::Value::Num(1.0));
        assert_eq!(arr[1], json::Value::Num(-2.5));
        assert_eq!(arr[2], json::Value::Bool(true));
        assert_eq!(arr[3], json::Value::Bool(false));
        assert!(arr[4].is_null());
        assert_eq!(arr[5].as_str(), Some("hi\n\"\\u0041B\u{1F600}"));
        assert!(v.get("b").unwrap().get("missing").is_none());
    }

    #[test]
    fn test_upsert_env_config_cases() {
        // Fresh empty file.
        assert_eq!(
            upsert_env_config("", "bigbits-tuning.toml", false),
            UpsertOutcome::Updated("[env]\nBIGBITS_TUNING = { value = \"bigbits-tuning.toml\", relative = true }\n".into())
        );

        // Existing other section, no [env].
        let orig = "[build]\nrustflags = [\"-C\", \"target-cpu=native\"]\n";
        let UpsertOutcome::Updated(with_env) = upsert_env_config(orig, "bigbits-tuning.toml", false) else {
            panic!("expected Updated");
        };
        assert!(with_env.contains("rustflags"));
        assert!(with_env.contains("[env]\nBIGBITS_TUNING = { value = \"bigbits-tuning.toml\", relative = true }\n"));

        // Idempotent when already set without explicit --file.
        assert!(matches!(upsert_env_config(&with_env, "bigbits-tuning.toml", false), UpsertOutcome::AlreadySet(_)));
        // Protects existing custom path (like BigBits' presets/local.toml) when --file isn't forced.
        let checkout = "[alias]\ntune = \"x\"\n\n[env]\nBIGBITS_TUNING = { value = \"presets/local.toml\", relative = true }\n";
        assert!(matches!(upsert_env_config(checkout, "bigbits-tuning.toml", false), UpsertOutcome::AlreadySet(_)));
        // Explicit --file updates in place.
        let UpsertOutcome::Updated(changed) = upsert_env_config(checkout, "custom.toml", true) else {
            panic!("expected Updated");
        };
        assert!(changed.contains("BIGBITS_TUNING = { value = \"custom.toml\", relative = true }"));
        assert!(changed.contains("[alias]\ntune = \"x\""));

        // Existing [env] with other variables keeps them and inserts before next section.
        let mixed = "[env]\nFOO = \"bar\" # comment\n\n[target.x86_64-unknown-linux-gnu]\nlinker = \"clang\"\n";
        let UpsertOutcome::Updated(inserted) = upsert_env_config(mixed, "bigbits-tuning.toml", false) else {
            panic!("expected Updated");
        };
        let env_pos = inserted.find("[env]").unwrap();
        let bb_pos = inserted.find("BIGBITS_TUNING").unwrap();
        let tgt_pos = inserted.find("[target.").unwrap();
        assert!(env_pos < bb_pos && bb_pos < tgt_pos, "{inserted}");
    }

    #[test]
    fn test_parse_cargo_config_toml() {
        let base = Path::new("/work/app");
        let cfg = parse_cargo_config_toml(
            "# comment\n[build]\ntarget = \"aarch64-unknown-none\" # embedded\n\n[env]\nBIGBITS_TUNING = { value = \"bigbits-tuning.toml\", relative = true }\n",
            base,
        );
        assert_eq!(cfg.build_target.as_deref(), Some("aarch64-unknown-none"));
        assert_eq!(cfg.bigbits_tuning, Some(PathBuf::from("/work/app/bigbits-tuning.toml")));

        let sub = parse_cargo_config_toml("[env.BIGBITS_TUNING]\nvalue = \"t/my.toml\"\nrelative = true\n", base);
        assert_eq!(sub.bigbits_tuning, Some(PathBuf::from("/work/app/t/my.toml")));
    }

    #[test]
    fn test_extract_release_profiles() {
        let toml = "\
[package]
name = \"app\"
version = \"0.1.0\"

[profile.dev]
opt-level = 1

[profile.custom-base]
opt-level = 3

[profile.release]
inherits = \"custom-base\"
lto = \"fat\"
codegen-units = 1

[profile.release.package.big_bits]
opt-level = 3

[dependencies]
big_bits = \"0.1\"
";
        let got = extract_release_profiles(toml);
        assert!(got.contains("[profile.custom-base]"), "{got}");
        assert!(got.contains("[profile.release]"), "{got}");
        assert!(got.contains("lto = \"fat\""), "{got}");
        assert!(got.contains("[profile.release.package.big_bits]"), "{got}");
        assert!(!got.contains("[profile.dev]"), "{got}");
        assert!(!got.contains("[dependencies]"), "{got}");
    }

    #[test]
    fn test_resolve_harness_features() {
        let proj = vec!["default".into(), "std".into(), "gpu".into(), "fft-verify-120".into()];
        let f = resolve_harness_features(&proj, &DriverOpts::default());
        assert_eq!(f, vec!["tune", "gpu", "fft-verify-120"]);

        let override_opts = DriverOpts {
            gpu_override: Some(false),
            fft_verify_override: Some(None),
            extra_features: vec!["_bench_internals".into()],
            ..Default::default()
        };
        assert_eq!(resolve_harness_features(&proj, &override_opts), vec!["tune"]);

        let verify_opts = DriverOpts {
            gpu_override: Some(true),
            fft_verify_override: Some(Some(200)),
            ..Default::default()
        };
        assert_eq!(resolve_harness_features(&[], &verify_opts), vec!["tune", "gpu", "fft-verify-200"]);
    }

    #[test]
    fn test_parse_args_mixed_positions() {
        let raw: Vec<String> = ["--offline", "tune", "fft", "--gpu", "--level", "quick", "--fft-verify=120"]
            .into_iter()
            .map(String::from)
            .collect();
        let (opts, pass) = parse_args(&raw).unwrap();
        assert!(opts.offline);
        assert_eq!(opts.gpu_override, Some(true));
        assert_eq!(opts.fft_verify_override, Some(Some(120)));
        assert_eq!(pass, vec!["tune", "fft", "--level", "quick"]);

        // Empty `=` values are rejected cleanly.
        assert!(parse_args(&["--target=".into()]).is_err());
        assert!(parse_args(&["--manifest-path=".into()]).is_err());
        assert!(parse_args(&["--fft-verify=".into()]).is_err());
    }

    #[test]
    fn test_extract_release_profiles_stops_at_array_of_tables() {
        let toml = "\
[package]
name = \"app\"
version = \"0.1.0\"

[profile.release]
lto = \"thin\"
opt-level = 3

[[bench]]
name = \"my_bench\"
harness = false

[[bin]]
name = \"my_bin\"
path = \"src/main.rs\"

[profile.release.package.big_bits]
codegen-units = 1

[[test]]
name = \"integration\"
";
        let got = extract_release_profiles(toml);
        assert!(got.contains("[profile.release]"), "{got}");
        assert!(got.contains("lto = \"thin\""), "{got}");
        assert!(got.contains("[profile.release.package.big_bits]"), "{got}");
        assert!(got.contains("codegen-units = 1"), "{got}");
        assert!(!got.contains("[[bench]]"), "[[bench]] leaked: {got}");
        assert!(!got.contains("my_bench"), "bench body leaked: {got}");
        assert!(!got.contains("[[bin]]"), "[[bin]] leaked: {got}");
        assert!(!got.contains("my_bin"), "bin body leaked: {got}");
        assert!(!got.contains("[[test]]"), "[[test]] leaked: {got}");
        assert!(!got.contains("integration"), "test body leaked: {got}");
    }

    #[test]
    fn test_extract_release_profiles_ignores_multiline_strings() {
        let toml = "\
[package]
name = \"app\"
description = \"\"\"
Fake header inside multiline basic string:
[profile.release]
opt-level = 0
inherits = \"fake-parent\"
escaped \\\"\"\" still inside
\"\"\"
notes = '''
[profile.release]
lto = false
[[bench]]
'''

[profile.real-base]
opt-level = 3

[profile.release]
inherits = \"real-base\"
lto = \"fat\"
";
        let got = extract_release_profiles(toml);
        assert!(got.contains("[profile.real-base]"), "{got}");
        assert!(got.contains("lto = \"fat\""), "{got}");
        assert!(!got.contains("opt-level = 0"), "multiline basic leaked: {got}");
        assert!(!got.contains("lto = false"), "multiline literal leaked: {got}");
        assert!(!got.contains("fake-parent"), "{got}");
    }

    #[test]
    fn test_config_scanner_handles_multiline_and_array_tables() {
        let base = Path::new("/work/app");
        let text = "\
[build]
description = \"\"\"
[env]
BIGBITS_TUNING = \"fake.toml\"
\"\"\"
target = \"x86_64-unknown-linux-gnu\"

[env]
FOO = \"1\"

[[custom_array]]
BIGBITS_TUNING = \"ignored.toml\"
";
        let cfg = parse_cargo_config_toml(text, base);
        assert_eq!(cfg.build_target.as_deref(), Some("x86_64-unknown-linux-gnu"));
        assert_eq!(cfg.bigbits_tuning, None);

        let UpsertOutcome::Updated(updated) = upsert_env_config(text, "bigbits-tuning.toml", false) else {
            panic!("expected Updated");
        };
        let env_pos = updated.find("\n[env]\n").unwrap();
        let bb_pos = updated.find("BIGBITS_TUNING = { value = \"bigbits-tuning.toml\"").unwrap();
        let arr_pos = updated.find("[[custom_array]]").unwrap();
        assert!(env_pos < bb_pos && bb_pos < arr_pos, "{updated}");
    }

    #[test]
    fn test_extract_patch_and_replace_sections_rebases_relative_paths() {
        let ws = Path::new("/work/proj");
        let toml = "\
[package]
name = \"app\"
description = \"\"\"
[patch.crates-io]
fake = { path = \"../fake\" }
\"\"\"

[patch.crates-io]
rayon = { path = \"../local-rayon\", version = \"1.10\" } # local fork
abs_dep = { path = \"/opt/abs-dep\" }
git_dep = { git = \"https://example.com/repo.git\", branch = \"main\" }

[patch.\"https://github.com/AidanRS5772/bigbits-fft\"]
bigbits-fft = { path = 'vendor/bigbits-fft' }

[patch.crates-io.sub_crate]
path = \"sub/crate\"

[replace]
\"foo:0.1.0\" = { path = \"../foo-patched\" }

[[bench]]
name = \"bench_after_replace\"
";
        let (got, sources) = extract_patch_and_replace_sections(toml, ws);
        assert!(!got.contains("fake"), "multiline string leaked: {got}");
        assert!(!got.contains("bench_after_replace"), "[[bench]] leaked: {got}");
        assert!(
            got.contains("rayon = { path = \"/work/proj/../local-rayon\", version = \"1.10\" } # local fork"),
            "{got}"
        );
        assert!(got.contains("abs_dep = { path = \"/opt/abs-dep\" }"), "{got}");
        assert!(got.contains("git_dep = { git = \"https://example.com/repo.git\", branch = \"main\" }"), "{got}");
        assert!(
            got.contains("bigbits-fft = { path = \"/work/proj/vendor/bigbits-fft\" }"),
            "{got}"
        );
        assert!(got.contains("path = \"/work/proj/sub/crate\""), "{got}");
        assert!(
            got.contains("\"foo:0.1.0\" = { path = \"/work/proj/../foo-patched\" }"),
            "{got}"
        );
        assert!(sources.contains(&"crates-io".to_string()), "{sources:?}");
        assert!(
            sources.contains(&"https://github.com/AidanRS5772/bigbits-fft".to_string()),
            "{sources:?}"
        );
    }

    #[test]
    fn test_extract_out_arg_and_locked_hint() {
        let a1: Vec<String> = ["tune", "--out=a.toml"].into_iter().map(String::from).collect();
        assert_eq!(extract_out_arg(&a1), Some(PathBuf::from("a.toml")));
        let a2: Vec<String> = ["tune", "--out", "a.toml", "--out=b.toml"]
            .into_iter()
            .map(String::from)
            .collect();
        assert_eq!(extract_out_arg(&a2), Some(PathBuf::from("b.toml")));
        let a3: Vec<String> = ["tune", "--", "--out=ignored.toml"]
            .into_iter()
            .map(String::from)
            .collect();
        assert_eq!(extract_out_arg(&a3), None);
        let a4: Vec<String> = ["tune", "--out="].into_iter().map(String::from).collect();
        assert_eq!(extract_out_arg(&a4), None);

        assert!(locked_failure_hint(&DriverOpts::default()).is_none());
        let h_locked = locked_failure_hint(&DriverOpts { locked: true, ..Default::default() }).unwrap();
        assert!(h_locked.contains("--locked") && h_locked.contains("nalgebra") && h_locked.contains("big_bits/tune"), "{h_locked}");
        let h_frozen = locked_failure_hint(&DriverOpts { frozen: true, ..Default::default() }).unwrap();
        assert!(h_frozen.contains("--frozen") && h_frozen.contains("--offline") && h_frozen.contains("Cargo.lock"), "{h_frozen}");
    }

    #[test]
    fn test_toml_adversarial_quoted_headers_dotted_keys_and_git_url_dedup() {
        // parse_toml_string handles single-line multiline strings cleanly and rejects bare triple quotes.
        assert_eq!(parse_toml_string("\"\"\"../foo\"\"\"").as_deref(), Some("../foo"));
        assert_eq!(parse_toml_string("'''../bar'''").as_deref(), Some("../bar"));
        assert_eq!(parse_toml_string("\"\"\""), None);
        assert_eq!(parse_toml_string("'''"), None);

        // Quoted/spaced headers, top-level dotted profile/patch keys, dotted `path` keys, `=` in quoted key,
        // and `.git`/trailing-slash normalization for local_patches deduplication.
        let ws = Path::new("/work/ws");
        let toml = "\
profile.release.lto = \"fat\"
profile.release.inherits = \"my-base\"
patch.crates-io.root_dep.path = \"../root-dep\"

[package]
name = \"app\"

[profile . \"my-base\"]
opt-level = 3

[profile.'release'.package.\"big_bits\"]
codegen-units = 1

[[bin]]
name = \"app\"

[patch . 'https://github.com/AidanRS5772/bigbits-fft.git/']
bigbits-fft.path = \"vendor/fft\"
\"foo=bar\" = { \"path\" = \"\"\"vendor/eq\"\"\" }

[patch]
\"https://github.com/AidanRS5772/bigbits-ntt.git\".bigbits-ntt.path = 'vendor/ntt'

[replace]
\"baz:0.1.0\".path = \"../baz\"
";
        let profs = extract_release_profiles_parts(toml);
        assert!(profs.root.contains("profile.release.lto = \"fat\""), "{profs:?}");
        assert!(profs.root.contains("profile.release.inherits = \"my-base\""), "{profs:?}");
        assert!(profs.sections.contains("[profile . \"my-base\"]"), "{profs:?}");
        assert!(profs.sections.contains("[profile.'release'.package.\"big_bits\"]"), "{profs:?}");
        assert!(!profs.sections.contains("[[bin]]"), "{profs:?}");

        let patches = extract_patch_and_replace_parts(toml, ws);
        assert!(
            patches.root.contains("patch.crates-io.root_dep.path = \"/work/ws/../root-dep\""),
            "{patches:?}"
        );
        assert!(
            patches.sections.contains("bigbits-fft.path = \"/work/ws/vendor/fft\""),
            "{patches:?}"
        );
        assert!(
            patches.sections.contains("\"foo=bar\" = { \"path\" = \"/work/ws/vendor/eq\" }"),
            "{patches:?}"
        );
        assert!(
            patches.sections.contains("\"https://github.com/AidanRS5772/bigbits-ntt.git\".bigbits-ntt.path = \"/work/ws/vendor/ntt\""),
            "{patches:?}"
        );
        assert!(
            patches.sections.contains("\"baz:0.1.0\".path = \"/work/ws/../baz\""),
            "{patches:?}"
        );
        assert!(
            patches.sources.contains(&normalize_patch_source("https://github.com/AidanRS5772/bigbits-fft")),
            "{:?}",
            patches.sources
        );
        assert!(
            patches.sources.contains(&normalize_patch_source("https://github.com/AidanRS5772/bigbits-ntt")),
            "{:?}",
            patches.sources
        );

        // Quoted/spaced `[env . "BIGBITS_TUNING"]` and no duplicate `[env]` header when updating
        // `[env.BIGBITS_TUNING]` alongside an existing `[env]` section.
        let cfg_text = "[env]\nFOO = \"1\"\n\n[env . \"BIGBITS_TUNING\"]\nvalue = \"old.toml\"\nrelative = true\n";
        let cfg = parse_cargo_config_toml(cfg_text, ws);
        assert_eq!(cfg.bigbits_tuning, Some(PathBuf::from("/work/ws/old.toml")));
        let UpsertOutcome::Updated(updated) = upsert_env_config(cfg_text, "new.toml", true) else {
            panic!("expected Updated");
        };
        assert_eq!(updated.matches("\n[env]\n").count() + usize::from(updated.starts_with("[env]\n")), 1, "{updated}");
        assert!(updated.contains("value = \"new.toml\""), "{updated}");

        // Empty `--target ""` and `--manifest-path ""` are rejected just like `--target=`.
        assert!(parse_args(&["--target".into(), "".into()]).is_err());
        assert!(parse_args(&["--manifest-path".into(), "".into()]).is_err());
    }
}
