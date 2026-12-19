//! The tuner (docs/tuning_system.md), in tune builds only: `cargo tune` runs `cli()` through
//! `examples/tune.rs`. It measures each section's knobs, sets them live, and merges them into a
//! tuning file with their evidence.

pub mod check;
mod check_items;
pub mod council;
pub mod design;
pub mod dispatch;
pub mod fit;
pub mod measure;
pub mod net;
pub mod out;
pub mod sections;
pub mod sweep;
pub mod synth;
pub mod tables;

use crate::tuning::{self, file, resolve, schema_types::Kind, Value};
use measure::Level;
use std::path::PathBuf;

/// The machine the tuner runs on: tuning files are resolved for it and record it.
pub(crate) const HOST: resolve::Target<'static> = resolve::Target {
    arch: std::env::consts::ARCH,
    os: std::env::consts::OS,
};

const USAGE: &str = "usage: cargo tune <command>
  tune [SECTION ...] [--level quick|normal|thorough] [--out FILE] [--write-preset] [--threads N] [--no-gate] [--analyze] [--tables]
      measure the sections' knobs (all registered sections when none are named), and their
      dispatchers' tables after them (mul.kara, div_small.dyn_small and div_small.dyn_rem_small,
      series.small: each index of a table timed, and a row ended where the dispatcher's decision
      past it, its network, is within 5% of the call), and merge them into FILE. The pick
      networks (mul_pick, mul_static_pick, mid_pick, mid_static_pick, bnm1_pick, batch_pick,
      batch_static_pick, bz_top_pick, series_pick, div_pick, ln_pick) are trained by their own sections
      after the leaf sections they depend on. --tables measures only the
      tables of the sections named (after a change to a table's layout). --share X on tune,
      or dispatch puts another number in the rule's place for the run (0.02 for 2%):
      what the tables would be under it. The default is this machine's own file, the one BIGBITS_TUNING names
      (presets/local.toml in a checkout), which the next build layers over the target's preset;
      --write-preset writes the target's preset itself (the file a build resolves:
      presets/<arch>-<os>.toml, else presets/<arch>.toml; the first when neither exists). Each section ends with the end-to-end
      check as a gate: if its values make its workloads slower on average than the values
      before it, by more than 3% (quick), 2% (normal) or 1% (thorough), the section is dropped
      and those values stay (--no-gate: keep it anyway). --analyze is for whoever writes an
      equation, not for tuning a machine: each fit also prints which of its form's terms the
      timings need (each constant against its standard error, and every form short of some terms)
  check [--file FILE] [SECTION ...] [--level L]
      the end-to-end check on its own: public calls timed under FILE's values (default: this
      machine's own file) and under the layers below it, the preset and the defaults
  dispatch [--level L]
      the rule every dispatcher is held to, checked: for mul_dyn, div_dyn, div_rem_dyn and the
      series' entry, on indices where each decides past its table under the values in force, what
      that decision costs against the call (at most 5%: an index past it belongs in a table)
  mul --net [--level L] [--analyze] [--timings FILE] [--collect FILE]
                       dynamic product/square pick network (mul_pick.net, 5-way: School/Kara/Toom3/FFT/NTT)
  mul-static --net [--level L] [--analyze] [--timings FILE] [--collect FILE]
                       static (`no_std`) product/square pick network (mul_static_pick.net, 5-way)
  mid --net [--level L] [--analyze] [--timings FILE] [--collect FILE]
                       dynamic middle-product pick network (mid_pick.net, 3-way: School/FFT/NTT)
  mid-static --net [--level L] [--analyze] [--timings FILE] [--collect FILE]
                       static (`no_std`) middle-product pick network (mid_static_pick.net, 3-way)
  bnm1 --net [--level L] [--analyze] [--timings FILE] [--collect FILE]
                       dynamic cyclic-square mod B^m - 1 pick network (bnm1_pick.net, 3-way)
  batch-static --net [--level L] [--analyze] [--timings FILE] [--collect FILE]
                       static (`no_std`) batch pick network (batch_static_pick.net, 3-way)
  bz-top --net [--level L] [--analyze] [--timings FILE] [--collect FILE]
                       dynamic BZ top-block pick network (bz_top_pick.net, 2-way: Knuth/Padded)
  ln --net [--level L] [--analyze] [--timings FILE] [--collect FILE]
                       dynamic ln_dyn pick network (ln_pick.net, 2-way: Series/AGM)
  division [--level L] [--out FILE]
                       Knuth, BZ and NR forced over quotient and divisor widths, for div_dyn and
                       div_rem_dyn: timings to FILE, and measured time lost by div_pick.net,
                       the entries themselves, and bz_top_pick.net against the static cutoff rule
  division --net [--level L] [--analyze] [--timings FILE]
                       division's pick network (div_pick.net) for div_dyn and div_rem_dyn past
                       their tables: a council trained on forced divisions timed over the level's
                       range (quotients and divisors to 4,096, 8,192 or 16,384 limbs), grown where
                       it splits, and one network copying its vote; the time its picks lose against
                       the live dispatch's on held-out and unseen divisions. --analyze, --timings:
                       as for the series
  division --net --collect FILE [--level L]
                       time every division of the level's range into FILE for --timings to read
  series --net [--level L] [--analyze] [--timings FILE] [--set 'PATH=VALUE;...']
                       the series' pick network (series.pick_net): a council of networks
                       trained on synthetic series timed over the level's range (frames to 1,024,
                       2,048 or 4,096 limbs), the timed set grown where the council splits, and one
                       network trained to copy its vote; the time its picks lose against the live
                       dispatch's on held-out and unseen series, and where the council still
                       splits. --analyze: also what each group of inputs is worth.
                       --timings: nothing is timed, the shapes' times are read from FILE
  series --net --collect FILE [--level L]
                       time every shape of the level's range into FILE for --timings to read: the
                       one step that wants the machine to itself. Stopped, it resumes where it was
  rect --net [--level L] [--analyze] [--timings FILE]
                       rect's block length network (rect_len.net): a council trained on the series
                       family's shapes rect can sum, rect timed at each rung of a ladder of lengths
                       about sqrt 2 apart near its best (frames to 1,024, 2,048 or 4,096 limbs),
                       grown where its members pick further apart than neighbouring rungs, and one
                       network copying its vote; the time its lengths lose against the live
                       network's on held-out and unseen series. --analyze, --timings: as for the
                       series
  rect --net --collect FILE [--level L]
                       time every shape of the level's range into FILE for --timings to read
  batch --net [--level L] [--analyze] [--timings FILE]
                       the batch's pick network (batch_pick.net) for a component past batch's floors:
                       a council trained on the batch section's form sets timed over the level's
                       range (longest inputs to 8,192, 16,384 or 32,768 limbs), grown where it
                       splits, and one network copying its vote; the time its picks lose against
                       the live network's on held-out and unseen batches. --analyze, --timings: as
                       for the series
  batch --net --collect FILE [--level L]
                       time every batch of the level's range into FILE for --timings to read
  list [SECTION]       every knob: kind, valid range, live value
  status [--file FILE] the layers a build of this checkout resolves (the target's preset, then
                       this machine's file) and which supplies each section; with --file, that
                       one file against this crate's schema";

fn flag(args: &[String], name: &str) -> Option<String> {
    args.iter()
        .position(|a| a == name)
        .and_then(|i| args.get(i + 1).cloned())
}

// The flags that take no value; every other `--flag` is followed by one.
const SWITCHES: [&str; 6] = [
    "--write-preset",
    "--refit",
    "--no-gate",
    "--analyze",
    "--tables",
    "--net",
];

fn switch(args: &[String], name: &str) -> bool {
    debug_assert!(
        SWITCHES.contains(&name),
        "`positional` must know {name} takes no value"
    );
    args.iter().any(|a| a == name)
}

fn level_flag(args: &[String]) -> Result<Level, String> {
    match flag(args, "--level") {
        Some(l) => Level::parse(&l).ok_or_else(|| format!("unknown level `{l}`")),
        None => Ok(Level::Normal),
    }
}

fn positional(args: &[String]) -> Vec<String> {
    let mut out = Vec::new();
    let mut i = 0;
    while i < args.len() {
        if args[i].starts_with("--") {
            i += if SWITCHES.contains(&args[i].as_str()) {
                1
            } else {
                2
            };
        } else {
            out.push(args[i].clone());
            i += 1;
        }
    }
    out
}

fn in_harness() -> bool {
    std::env::var_os("BIGBITS_TUNE_HARNESS").is_some()
}

fn prog_name() -> &'static str {
    if in_harness() {
        "cargo bigbits"
    } else {
        "cargo tune"
    }
}

/// The tuner's entry point, reading the process's arguments.
pub fn cli() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if let Err(e) = run(&args) {
        let prog = prog_name();
        let usage = if in_harness() {
            USAGE.replace("cargo tune", prog)
        } else {
            USAGE.to_string()
        };
        eprintln!("{prog}: {e}\n\n{usage}");
        std::process::exit(2);
    }
}

pub fn run(args: &[String]) -> Result<(), String> {
    let Some(cmd) = args.first() else {
        return Err("no command".into());
    };
    let rest = &args[1..];
    // --share X: the rule's number for this run, in place of 5%.
    if let Some(v) = flag(rest, "--share") {
        let share: f64 = v
            .parse()
            .ok()
            .filter(|s: &f64| *s > 0.0 && *s < 1.0)
            .ok_or_else(|| format!("bad --share `{v}` (a fraction of the call, as 0.05)"))?;
        tables::set_share(share);
    }
    // A command that times something: its level, on the pool.
    let ready = || -> Result<Level, String> {
        let level = level_flag(rest)?;
        setup_pool(None)?;
        Ok(level)
    };
    match cmd.as_str() {
        "tune" => tune(rest),
        "list" => {
            load_live_in_force()?;
            list(positional(rest).first().map(String::as_str));
            Ok(())
        }
        "derive" => Err("nothing is derived any more: the tables are measured (`cargo tune tune SECTION --tables` measures a section's alone)".into()),
        "dispatch" => {
            let level = ready()?;
            load_live_in_force()?;
            measure::settle_counts();
            let ok = dispatch::report(level);
            fit_line();
            if ok {
                Ok(())
            } else {
                Err("a dispatcher's decision is past the rule's share of its call: measure its table again (`cargo tune tune SECTION --tables`)".into())
            }
        }
        "mul" | "mul-static" | "mid" | "mid-static" | "bnm1" | "batch-static" | "bz-top" | "ln" => {
            let level = ready()?;
            if !switch(rest, "--net") {
                return Err(format!("{cmd}: pass `--net` (or run `tune <section>` to tune and merge into the tuning file)"));
            }
            load_live_in_force()?;
            measure::settle_counts();
            let collect_file = flag(rest, "--collect").map(PathBuf::from);
            let timings_file = flag(rest, "--timings").map(PathBuf::from);
            let analyze = switch(rest, "--analyze");
            match (cmd.as_str(), collect_file.as_deref()) {
                ("mul", Some(p)) => sections::mul_net::collect(level, p)?,
                ("mul", None) => { sections::mul_net::report(level, analyze, timings_file.as_deref())?; }
                ("mul-static", Some(p)) => sections::mul_net::collect_static(level, p)?,
                ("mul-static", None) => { sections::mul_net::report_static(level, analyze, timings_file.as_deref())?; }
                ("mid", Some(p)) => sections::mid_net::collect(level, p)?,
                ("mid", None) => { sections::mid_net::report(level, analyze, timings_file.as_deref())?; }
                ("mid-static", Some(p)) => sections::mid_net::collect_static(level, p)?,
                ("mid-static", None) => { sections::mid_net::report_static(level, analyze, timings_file.as_deref())?; }
                ("bnm1", Some(p)) => sections::bnm1_net::collect(level, p)?,
                ("bnm1", None) => { sections::bnm1_net::report(level, analyze, timings_file.as_deref())?; }
                ("batch-static", Some(p)) => sections::batch_net::collect_static(level, p)?,
                ("batch-static", None) => { sections::batch_net::report_static(level, analyze, timings_file.as_deref())?; }
                ("bz-top", Some(p)) => sections::bz_top_net::collect(level, p)?,
                ("bz-top", None) => { sections::bz_top_net::report(level, analyze, timings_file.as_deref())?; }
                ("ln", Some(p)) => sections::ln_net::collect(level, p)?,
                ("ln", None) => { sections::ln_net::report(level, analyze, timings_file.as_deref())?; }
                _ => unreachable!(),
            }
            fit_line();
            Ok(())
        }
        "equations" => Err("`equations` has been removed: mul_dyn now dispatches via mul_pick.net (`cargo tune mul --net`)".into()),
        "division" => {
            let level = ready()?;
            load_live_in_force()?;
            if switch(rest, "--net") {
                measure::settle_counts();
                match flag(rest, "--collect") {
                    Some(file) => sections::div_net::collect(level, &PathBuf::from(file))?,
                    None => sections::div_net::report(level, switch(rest, "--analyze"), flag(rest, "--timings").map(PathBuf::from).as_deref()).map(|_| ())?,
                }
                fit_line();
                return Ok(());
            }
            let out = flag(rest, "--out").unwrap_or_else(|| "target/tuning/division.tsv".into());
            measure::settle_counts();
            sections::div::division(level, std::path::Path::new(&out), switch(rest, "--refit")).map_err(|e| e.to_string())?;
            fit_line();
            Ok(())
        }
        "series" => {
            let level = ready()?;
            if !switch(rest, "--net") {
                return Err("series: only `series --net ...` (the series has no equations since 2026-12-01; the section is tuned by `tune series`)".into());
            }
            load_live_in_force()?;
            // --set 'path=value;...': knob values for this run.
            if let Some(set) = flag(rest, "--set") {
                tuning::apply(&set).map_err(|e| e.to_string())?;
            }
            measure::settle_counts();
            match flag(rest, "--collect") {
                Some(file) => sections::series_net::collect(level, &PathBuf::from(file))?,
                None => sections::series_net::report(level, switch(rest, "--analyze"), flag(rest, "--timings").map(PathBuf::from).as_deref()).map(|_| ())?,
            }
            fit_line();
            Ok(())
        }
        "batch" => {
            let level = ready()?;
            if !switch(rest, "--net") {
                return Err("batch: only `batch --net ...` (the section is tuned by `tune batch`, its network by `tune batch_pick`)".into());
            }
            load_live_in_force()?;
            measure::settle_counts();
            match flag(rest, "--collect") {
                Some(file) => sections::batch_net::collect(level, &PathBuf::from(file))?,
                None => sections::batch_net::report(level, switch(rest, "--analyze"), flag(rest, "--timings").map(PathBuf::from).as_deref()).map(|_| ())?,
            }
            fit_line();
            Ok(())
        }
        "rect" => {
            let level = ready()?;
            if !switch(rest, "--net") {
                return Err("rect: only `rect --net ...` (its network is tuned by `tune rect_len`)".into());
            }
            load_live_in_force()?;
            measure::settle_counts();
            match flag(rest, "--collect") {
                Some(file) => sections::rect_len::collect(level, &PathBuf::from(file))?,
                None => sections::rect_len::report(level, switch(rest, "--analyze"), flag(rest, "--timings").map(PathBuf::from).as_deref()).map(|_| ())?,
            }
            fit_line();
            Ok(())
        }
        "check" => check_file(flag(rest, "--file"), &positional(rest), ready()?),
        "status" => match flag(rest, "--file") {
            Some(f) => status(&f),
            None => status_layers(),
        },
        "help" | "--help" | "-h" => {
            if in_harness() {
                println!("{}", USAGE.replace("cargo tune", prog_name()));
            } else {
                println!("{USAGE}");
            }
            Ok(())
        }
        other => Err(format!("unknown command `{other}`")),
    }
}

fn tune(args: &[String]) -> Result<(), String> {
    let level = level_flag(args)?;
    let named = positional(args);
    for n in &named {
        if !sections::sections().iter().any(|s| s.name == n) {
            return Err(format!("section `{n}` has nothing to measure yet"));
        }
    }
    let local = machine_file();
    let out = if switch(args, "--write-preset") {
        if in_harness() {
            let cwd = std::env::current_dir()
                .ok()
                .and_then(|p| std::fs::canonicalize(p).ok());
            let crate_dir = std::fs::canonicalize(env!("CARGO_MANIFEST_DIR")).ok();
            if cwd != crate_dir {
                return Err(
                    "--write-preset is only for BigBits' own checkout, not a dependent project"
                        .into(),
                );
            }
        }
        if let Some(l) = local.as_ref().filter(|l| l.exists()) {
            eprintln!(
                "warning: {} is in force over the preset in this checkout: this tune starts from its values, and builds keep using it until it is deleted",
                l.display()
            );
        }
        // The preset a build of this target resolves; `<arch>-<os>.toml` for a target's first.
        let paths = HOST.preset_paths();
        PathBuf::from(
            paths
                .iter()
                .find(|p| std::path::Path::new(p).exists())
                .unwrap_or(&paths[0]),
        )
    } else {
        match flag(args, "--out") {
            Some(o) => PathBuf::from(o),
            None => local
                .clone()
                .unwrap_or_else(|| PathBuf::from("target/tuning/latest.toml")),
        }
    };
    let threads: usize = match flag(args, "--threads") {
        Some(t) => t.parse().map_err(|_| format!("bad --threads `{t}`"))?,
        None => std::thread::available_parallelism().map_or(1, |c| c.get()),
    };
    // The file merged into is the top layer, over those a build has below it: sections not
    // measured now keep its values, and a section it lacks the preset's. (Set live from the file
    // alone, such a section ran at the schema's defaults under every fit and sweep.) A file of
    // another machine's target isn't this machine's to merge into.
    if out.exists() {
        let name = out.to_string_lossy();
        let f = read_file(&name)?;
        resolve::layer_target_ok(&f, &HOST)
            .map_err(|why| format!("{name}: {why}; delete it or name another file with --out"))?;
        let mut layers = layers_below(&out)?;
        layers.push((name.to_string(), f));
        for w in set_live(&layers)? {
            eprintln!("warning: {w}");
        }
    } else {
        for w in set_live(&layers_below(&out)?)? {
            eprintln!("warning: {w}");
        }
    }
    setup_pool(Some(threads))?;
    fit::set_analyze(switch(args, "--analyze"));
    measure::settle_counts();
    measure::fit_noise();
    sweep::stability_counts();
    sweep::edge_count();
    // Each rejected fit's evidence, each noisy fit's, and each rejected network's (separately).
    let (mut rejected_fits, mut noisy_fits, mut rejected_nets): (
        Vec<String>,
        Vec<String>,
        Vec<String>,
    ) = (Vec::new(), Vec::new(), Vec::new());
    let mut note = |section: &crate::tuning::schema_types::Section, tuned: &[out::Tuned]| {
        for t in tuned {
            let line = format!("{}.{}: {}", section.name, t.key, t.evidence);
            let is_net = section
                .knobs
                .iter()
                .find(|k| k.name == t.key)
                .is_some_and(|k| matches!(k.kind, Kind::Net));
            if is_net {
                if t.evidence.contains(fit::REJECTED)
                    && !rejected_nets.iter().any(|r| r.ends_with(&t.evidence))
                {
                    rejected_nets.push(line);
                }
            } else {
                for (mark, list) in [
                    (fit::REJECTED, &mut rejected_fits),
                    (fit::NOISY, &mut noisy_fits),
                ] {
                    if t.evidence.contains(mark) && !list.iter().any(|r| r.ends_with(&t.evidence)) {
                        list.push(line.clone());
                    }
                }
            }
        }
    };
    // The gate: each section's values against those before it, on its workloads and those built on it.
    let gate = !switch(args, "--no-gate");
    let tables_only = switch(args, "--tables");
    let mut dropped: Vec<(String, String)> = Vec::new();
    let mut kept = 0;
    for tuner in sections::sections() {
        let name = tuner.name;
        if !named.is_empty() && !named.iter().any(|n| n == name) {
            continue;
        }
        // `--tables`: only the sections that have one.
        if tables_only && tuner.tables.is_empty() {
            continue;
        }
        eprintln!(
            "{} {name} ({})...",
            if tables_only {
                "measuring the tables of"
            } else {
                "tuning"
            },
            level.name()
        );
        let (before, file_before) = (tuning::snapshot(), std::fs::read_to_string(&out).ok());
        let section = tuning::schema()
            .iter()
            .find(|s| s.name == name)
            .expect("the tuner's sections are declared");
        if !tables_only {
            let tuned = (tuner.tune)(level);
            set_tuned(name, &tuned)?;
            note(section, &tuned);
            let values: Vec<Value> = tuning::PATHS
                .iter()
                .map(|p| tuning::get(p).unwrap())
                .collect();
            let fs = out::section(section, &tuned, level.name(), &values);
            // Written as soon as it finishes: an interrupted tune keeps it.
            out::merge_into(&out, fs, threads).map_err(|e| e.to_string())?;
        }
        // The tables are measured once the section's other values are in force, and are in force for
        // its second phase (mul's equations fitted again on the shapes its table leaves them, the
        // series' network), for the gate and for the sections built on it.
        for &(key, table) in tuner.tables {
            let (table, evidence) = table(level);
            let tuned = [out::Tuned {
                key,
                value: Value::Table(table),
                evidence,
            }];
            tuned[0].set_live(name)?;
            eprintln!("  {name}.{key}: {}", tuned[0].evidence);
            out::set_in_section(&out, section, &tuned).map_err(|e| e.to_string())?;
        }
        if let Some(late) = tuner.late.filter(|_| !tables_only) {
            eprintln!("tuning {name}, second phase ({})...", level.name());
            let tuned = late(level);
            set_tuned(name, &tuned)?;
            note(section, &tuned);
            out::set_in_section(&out, section, &tuned).map_err(|e| e.to_string())?;
        }
        let after = tuning::snapshot();
        if gate && after == before {
            // Every sweep kept its value: both sides would time the same values.
            eprintln!(
                "  check {name}: its values are the ones before it, so there is nothing to compare"
            );
        } else if gate {
            let rounds = check::compare(&before, &after, level, &|it| {
                check::in_gate(tuning::schema(), name, it.section)
            });
            let v = check::verdict(&rounds, level.gate());
            check::report(name, &v);
            if v.dropped {
                // The values and the file go back.
                tuning::restore(&before);
                match &file_before {
                    Some(text) => std::fs::write(&out, text),
                    None => std::fs::remove_file(&out),
                }
                .map_err(|e| format!("{}: {e}", out.display()))?;
                let why = if v.differ.is_empty() {
                    format!("its workloads ran {:.1}% slower than under the values before it [{:.4}, {:.4}]", 100.0 * (v.all.ratio - 1.0), v.all.lo, v.all.hi)
                } else {
                    format!(
                        "exact outputs differ under its values ({})",
                        v.differ.join(", ")
                    )
                };
                eprintln!("  DROPPED {name}: {why}; the values before it stay");
                dropped.push((name.to_string(), why));
                continue;
            }
        }
        kept += 1;
    }
    if out.exists() {
        eprintln!("wrote {}", out.display());
    } else {
        eprintln!("nothing written: no section was kept");
    }
    if local.as_ref() == Some(&out) && out.exists() {
        eprintln!("  it is this machine's own file: the next build of this checkout layers it over the preset (delete it to build with the preset again)");
    }
    if gate {
        eprintln!(
            "gate: {} of {} sections dropped (more than {:.0}% slower on average than the values before them, which stay in force)",
            dropped.len(),
            dropped.len() + kept,
            100.0 * level.gate()
        );
        for (name, why) in &dropped {
            eprintln!("  {name}: {why}");
        }
    }
    // The rule the tables were measured by, checked under the values now in force.
    for v in dispatch::check(level) {
        eprintln!("dispatch: {}", dispatch::line(&v));
    }
    samples_line(level);
    fit_line();
    let (whole, unstable) = sweep::stability_counts();
    eprintln!("stability: {unstable} of {whole} whole-algorithm sweeps disagreed between their two measurements (the previous value is kept)");
    let edges = sweep::edge_count();
    if edges > 0 {
        eprintln!("edges: {edges} cutoff sweeps chose a value at an end of the sizes they timed, so the real crossover may lie outside (their evidence says which end)");
    }
    eprintln!(
        "fits: {} rejected (relative rms above {:.0}%: report each with a proposed form and wait); {} noisy but accepted (above it after one revision of the model: marked problems)",
        rejected_fits.len(),
        100.0 * fit::ACCEPT_RMS,
        noisy_fits.len()
    );
    for r in rejected_fits.iter().chain(&noisy_fits) {
        eprintln!("  {r}");
    }
    eprintln!(
        "networks: {} rejected (unseen loss above threshold)",
        rejected_nets.len()
    );
    for r in &rejected_nets {
        eprintln!("  {r}");
    }
    Ok(())
}

// Sets `section`'s tuned values live and prints each with its evidence.
fn set_tuned(section: &str, tuned: &[out::Tuned]) -> Result<(), String> {
    for t in tuned {
        t.set_live(section)?;
        eprintln!(
            "  {section}.{} = {}   # {}",
            t.key,
            t.value.text(),
            t.evidence
        );
    }
    Ok(())
}

fn read_file(path: &str) -> Result<file::File, String> {
    let text = std::fs::read_to_string(path).map_err(|e| format!("{path}: {e}"))?;
    file::parse(&text).map_err(|e| format!("{path}: {e}"))
}

// What `files` resolve to on this machine, lowest layer first.
fn resolve_host(files: &[(String, file::File)]) -> Result<resolve::Resolved, String> {
    let layers: Vec<resolve::Layer> = files
        .iter()
        .map(|(name, file)| resolve::Layer { name, file })
        .collect();
    resolve::resolve(tuning::schema(), &layers, &HOST).map_err(|e| e.join("\n"))
}

fn list(section: Option<&str>) {
    for f in resolve::flat(tuning::schema()) {
        if section.is_some_and(|s| s != f.section.name) {
            continue;
        }
        let kind = match f.knob.kind {
            Kind::Interim => "interim".to_string(),
            Kind::Model { .. } => "model".into(),
            Kind::Sweep => "sweep".into(),
            Kind::Table => "table (measured)".into(),
            Kind::Net => "network (trained)".into(),
        };
        let v = tuning::get(&f.path).map(|v| v.text()).unwrap_or_default();
        let v = if v.len() > 60 {
            format!("{}…", &v[..60])
        } else {
            v
        };
        println!("{:<44} {:<18} {v}", f.path, kind);
    }
}

// Sets every value `files` resolve to live; returns the resolver's warnings.
fn set_live(files: &[(String, file::File)]) -> Result<Vec<String>, String> {
    let r = resolve_host(files)?;
    for (p, v) in tuning::PATHS.iter().zip(r.values) {
        tuning::set(p, v).map_err(|e| e.to_string())?;
    }
    Ok(r.warnings)
}

// Resolves the host's active tuning layers (bundled preset + BIGBITS_TUNING) and installs them live.
fn load_live_in_force() -> Result<(), String> {
    let files = layers_in_force()?;
    for w in set_live(&files)? {
        eprintln!("warning: {w}");
    }
    Ok(())
}

// `cargo tune check`: FILE's values (default: this machine's own file) against the layers below
// it, over every workload or those of the named sections' gates.
fn check_file(path: Option<String>, named: &[String], level: Level) -> Result<(), String> {
    for n in named {
        if !tuning::schema().iter().any(|s| s.name == n) {
            return Err(format!("no section `{n}`"));
        }
    }
    let machine = machine_file();
    let path = match (path, &machine) {
        (Some(p), _) => PathBuf::from(p),
        (None, Some(m)) => m.clone(),
        (None, None) => {
            return Err(if in_harness() {
                "no --file, and BIGBITS_TUNING isn't configured yet (run `cargo bigbits init` or pass --file)".into()
            } else {
                "no --file, and BIGBITS_TUNING isn't set here (run through `cargo tune`)".into()
            });
        }
    };
    let name = path.display().to_string();
    let f = read_file(&name)?;
    let mut layers = layers_below(&path)?;
    let below = if layers.is_empty() {
        "the schema's defaults".to_string()
    } else {
        layers
            .iter()
            .map(|(n, _)| n.as_str())
            .collect::<Vec<_>>()
            .join(", ")
    };
    set_live(&layers)?;
    let before = tuning::snapshot();
    layers.push((name.clone(), f));
    set_live(&layers)?;
    let after = tuning::snapshot();
    println!(
        "check ({}): {name} against {below}; ratios are time under {name} over time under {below}",
        level.name()
    );
    let rounds = check::compare(&before, &after, level, &|it| {
        named.is_empty()
            || named
                .iter()
                .any(|n| check::in_gate(tuning::schema(), n, it.section))
    });
    for (sec, _) in check::ITEM_SECTIONS {
        let of: Vec<check::Rounds> = rounds
            .iter()
            .filter(|r| r.section == sec)
            .cloned()
            .collect();
        if !of.is_empty() {
            check::report(sec, &check::verdict(&of, level.gate()));
        }
    }
    let v = check::verdict(&rounds, level.gate());
    check::report("all", &v);
    if v.dropped {
        println!("{name} loses to {below} on these workloads");
    }
    Ok(())
}

// This machine's own tuning file: the one BIGBITS_TUNING names.
fn machine_file() -> Option<PathBuf> {
    std::env::var_os("BIGBITS_TUNING")
        .filter(|p| !p.is_empty())
        .map(PathBuf::from)
}

// The layers below `path` when it is a build's top layer: the preset, unless `path` is the
// preset. The machine's file is left out: `path` stands in its place.
fn layers_below(path: &std::path::Path) -> Result<Vec<(String, file::File)>, String> {
    let same_path = |a: &std::path::Path, b: &std::path::Path| match (
        std::fs::canonicalize(a),
        std::fs::canonicalize(b),
    ) {
        (Ok(x), Ok(y)) => x == y,
        _ => a == b,
    };
    let same = |a: &str, b: &std::path::Path| {
        same_path(std::path::Path::new(a), b)
            || same_path(&std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join(a), b)
    };
    let machine = machine_file();
    let mut layers = layers_in_force()?;
    layers.retain(|(n, _)| !same(n, path) && !machine.as_ref().is_some_and(|m| same(n, m)));
    Ok(layers)
}

// The layers a build resolves, as build.rs finds them: the crate's bundled preset (in
// `CARGO_MANIFEST_DIR/presets/`), then the machine's file (`BIGBITS_TUNING`).
fn layers_in_force() -> Result<Vec<(String, file::File)>, String> {
    let parse = |name: &str, text: &str| file::parse(text).map_err(|e| format!("{name}: {e}"));
    let mut files = Vec::new();
    let manifest_dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
    for name in HOST.preset_paths() {
        let bundled = manifest_dir.join(&name);
        if let Ok(text) =
            std::fs::read_to_string(&bundled).or_else(|_| std::fs::read_to_string(&name))
        {
            files.push((name.clone(), parse(&name, &text)?));
            break;
        }
    }
    if let Some(path) = machine_file() {
        let name = path.display().to_string();
        if let Ok(text) = std::fs::read_to_string(&path) {
            let f = parse(&name, &text)?;
            match resolve::layer_target_ok(&f, &HOST) {
                Ok(()) => {
                    if let Err(why) = resolve::layer_features_ok(&f, &out::current_features()) {
                        eprintln!("warning: {name}: {why}");
                    }
                    files.push((name, f));
                }
                Err(why) => eprintln!("{name}: {why}; builds ignore it"),
            }
        }
    }
    Ok(files)
}

fn status_layers() -> Result<(), String> {
    let files = layers_in_force()?;
    let prog = prog_name();
    println!(
        "layers for {} ({}), lowest first: the schema's defaults{}",
        HOST.name(),
        out::current_features(),
        files
            .iter()
            .map(|(n, _)| format!(", {n}"))
            .collect::<String>()
    );
    match machine_file() {
        Some(p) if !p.exists() => println!("no file of this machine's own yet ({}): `{prog} tune` writes it", p.display()),
        None if in_harness() => println!("BIGBITS_TUNING isn't configured yet: run `cargo bigbits init` so `cargo build` reads your tuning file"),
        None => println!("BIGBITS_TUNING isn't set here (run through `{prog}`), so no machine file is looked for"),
        _ => {}
    }
    let r = resolve_host(&files)?;
    for sec in tuning::schema() {
        // The top layer that holds the section at the crate's version supplies it.
        let from = files.iter().rev().find_map(|(name, f)| {
            let fs = f.section(sec.name)?;
            matches!(fs.value("version"), Some(file::Raw::Int(v)) if *v == sec.version as i128)
                .then_some((name, fs))
        });
        match from {
            Some((name, fs)) => {
                let text = |key: &str| {
                    fs.get(key)
                        .map(|e| file::raw_text(&e.value))
                        .unwrap_or_else(|| "?".into())
                };
                println!(
                    "[{}] {name}: tuned {} at {}",
                    sec.name,
                    text("tuned"),
                    text("level")
                );
            }
            None => println!("[{}] defaults", sec.name),
        }
    }
    for w in r.warnings {
        println!("warning: {w}");
    }
    Ok(())
}

fn status(path: &str) -> Result<(), String> {
    let files = [(path.to_string(), read_file(path)?)];
    let r = resolve_host(&files)?;
    for s in files[0].1.sections.iter().filter(|s| s.name != "meta") {
        let tuned = s
            .get("tuned")
            .map(|e| file::raw_text(&e.value))
            .unwrap_or_default();
        println!("[{}] tuned {tuned}, {} values", s.name, s.entries.len());
    }
    for w in r.warnings {
        println!("warning: {w}");
    }
    Ok(())
}

// Measurements run as a caller's code does: on the calling thread, parallel entries on rayon's
// global pool, which gets `threads` workers (all CPUs when None) on performance cores, with
// stacks for static entries' arrays. Only the first call configures it.
fn setup_pool(threads: Option<usize>) -> Result<(), String> {
    static DONE: std::sync::Once = std::sync::Once::new();
    let mut result = Ok(());
    DONE.call_once(|| {
        #[cfg(target_os = "macos")]
        {
            // Keep macOS awake and out of App Nap for the lifetime of this tuner process (`-w <pid>`
            // exits automatically when this process ends, even on signals). Silently ignored if a
            // sandbox blocks sleep assertions.
            let _ = std::process::Command::new("caffeinate")
                .args([
                    "-d",
                    "-i",
                    "-m",
                    "-s",
                    "-w",
                    &std::process::id().to_string(),
                ])
                .stdin(std::process::Stdio::null())
                .stdout(std::process::Stdio::null())
                .stderr(std::process::Stdio::null())
                .spawn();
        }
        measure::prefer_fast_cores();
        let mut b = rayon::ThreadPoolBuilder::new()
            .stack_size(64 << 20)
            .start_handler(|_| measure::prefer_fast_cores());
        if let Some(t) = threads {
            b = b.num_threads(t);
        }
        result = b.build_global().map_err(|e| e.to_string());
        if result.is_ok() {
            measure::warmup_cpu();
        }
    });
    measure::prefer_fast_cores();
    result
}

// The fits' check of the machine: how far apart the two passes of every fit probe since the last call were.
fn fit_line() {
    let (probes, noise) = measure::fit_noise();
    if probes > 0 {
        eprintln!(
            "fit probes: {probes} measured twice, the passes differ {:.1}% rms{}",
            100.0 * noise,
            if noise > fit::ACCEPT_RMS {
                " -- more than the 5% a fit is judged at: the machine was busy or changing speed, so don't trust these fits"
            } else {
                ""
            },
        );
    }
}

// The sweeps' check: how many of their measurements since the last call never settled.
fn samples_line(level: Level) {
    let (probes, unsettled) = measure::settle_counts();
    eprintln!(
        "samples: {unsettled} of {probes} sweep measurements unsettled (above a {:.1}% spread after {} rounds or {:.2} s){}",
        100.0 * level.spread(),
        level.max_rounds(),
        level.probe_budget_ns() / 1e9,
        if unsettled * 20 > probes { " -- more than 5%: the machine was busy or changing speed, so don't trust these numbers; measure again when it is quiet and on full power" } else { "" },
    );
}
