// Generates the knob accessors from the schema (docs/tuning_system.md, "build.rs"). It checks the
// schema, layers the values (the schema's defaults, then the target's preset, then the machine's
// own file, which `BIGBITS_TUNING` names), and writes $OUT_DIR/tuning.rs, which
// `src/tuning/mod.rs` includes. The shared files are the crate's own `src/tuning` modules, so
// there is one source of truth and no build dependency.
#![allow(dead_code)]

#[path = "src/tuning/file.rs"]
mod file;
#[path = "src/tuning/hash.rs"]
mod hash;
#[path = "src/tuning/resolve.rs"]
mod resolve;
#[path = "src/tuning/schema.rs"]
mod schema;
#[path = "src/tuning/schema_types.rs"]
mod schema_types;
#[path = "src/tuning/table.rs"]
mod table;

#[path = "build/codegen.rs"]
mod codegen;

use std::{env, fs, path::PathBuf};

fn main() {
    for p in [
        "build.rs",
        "build/codegen.rs",
        "src/tuning/file.rs",
        "src/tuning/hash.rs",
        "src/tuning/resolve.rs",
        "src/tuning/schema.rs",
        "src/tuning/mul_pick_net.in",
        "src/tuning/mul_static_pick_net.in",
        "src/tuning/mid_pick_net.in",
        "src/tuning/mid_static_pick_net.in",
        "src/tuning/bnm1_pick_net.in",
        "src/tuning/batch_pick_net.in",
        "src/tuning/batch_static_pick_net.in",
        "src/tuning/bz_top_pick_net.in",
        "src/tuning/div_pick_net.in",
        "src/tuning/rect_len_net.in",
        "src/tuning/series_pick_net.in",
        "src/tuning/ln_pick_net.in",
        "src/tuning/schema_types.rs",
        "src/tuning/table.rs",
    ] {
        println!("cargo:rerun-if-changed={p}");
    }

    if let Err(errs) = resolve::check_schema(schema::SCHEMA) {
        panic!(
            "src/tuning/schema.rs has {} error(s):\n  {}",
            errs.len(),
            errs.join("\n  ")
        );
    }
    let arch = env::var("CARGO_CFG_TARGET_ARCH").unwrap_or_default();
    let os = env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();
    let target = resolve::Target {
        arch: &arch,
        os: &os,
    };
    let gpu = env::var_os("CARGO_FEATURE_GPU").is_some();
    let verify_bits: u16 = if env::var_os("CARGO_FEATURE_FFT_VERIFY_200").is_some() {
        200
    } else if env::var_os("CARGO_FEATURE_FFT_VERIFY_160").is_some() {
        160
    } else if env::var_os("CARGO_FEATURE_FFT_VERIFY_120").is_some() {
        120
    } else if env::var_os("CARGO_FEATURE_FFT_VERIFY_80").is_some() {
        80
    } else if env::var_os("CARGO_FEATURE_FFT_VERIFY_40").is_some() {
        40
    } else {
        0
    };
    let build_features = resolve::build_features(gpu, verify_bits);
    // Warn if `tune` is enabled outside `cargo bigbits` in a downstream project: Cargo unifies
    // features across the graph, so an accidental `tune` dependency turns every knob into a live
    // atomic read instead of a constant.
    println!("cargo:rerun-if-env-changed=BIGBITS_TUNE_HARNESS");
    println!("cargo:rerun-if-env-changed=BIGBITS_DEV_CHECKOUT");
    if env::var_os("CARGO_FEATURE_TUNE").is_some()
        && env::var_os("BIGBITS_TUNE_HARNESS").is_none()
        && env::var_os("BIGBITS_DEV_CHECKOUT").is_none()
    {
        println!(
            "cargo:warning=big_bits: the `tune` feature is enabled outside `cargo bigbits`; \
             knobs will read live atomics instead of constants (remove `tune` from Cargo.toml \
             and run `cargo bigbits tune` instead)"
        );
    }
    // The target's preset, if one exists (presets/<arch>-<os>.toml, else <arch>.toml).
    println!("cargo:rerun-if-changed=presets");
    let mut files = Vec::new();
    for name in target.preset_paths() {
        if let Ok(text) = fs::read_to_string(&name) {
            let file = file::parse(&text).unwrap_or_else(|e| panic!("{name}: {e}"));
            files.push((name, file));
            break;
        }
    }
    // Then the machine's own tuning file, the one BIGBITS_TUNING names. This checkout's
    // .cargo/config.toml points it at presets/local.toml, which `cargo tune tune` writes and git
    // ignores, so a machine that has tuned itself builds with its own values and any other with
    // the preset. A file tuned on another target (a cross build would find the host's) is skipped.
    println!("cargo:rerun-if-env-changed=BIGBITS_TUNING");
    if let Some(path) = env::var_os("BIGBITS_TUNING")
        .filter(|p| !p.is_empty())
        .map(PathBuf::from)
    {
        let name = path.display().to_string();
        // Watch the configured tuning path (and its parent directory when absent) before reading
        // so Cargo re-runs build.rs as soon as a newly tuned file is created or updated.
        println!("cargo:rerun-if-changed={name}");
        if !path.exists() {
            let mut ancestor = path.parent();
            while let Some(dir) = ancestor.filter(|d| !d.as_os_str().is_empty()) {
                if dir.exists() {
                    println!("cargo:rerun-if-changed={}", dir.display());
                    break;
                }
                ancestor = dir.parent();
            }
        }
        match fs::read_to_string(&path) {
            Ok(text) => {
                let file = file::parse(&text).unwrap_or_else(|e| panic!("{name}: {e}"));
                match resolve::layer_target_ok(&file, &target) {
                    Ok(()) => {
                        if let Err(why) = resolve::layer_features_ok(&file, &build_features) {
                            println!("cargo:warning={name}: {why}; re-tune with matching features for best performance");
                        }
                        files.push((name, file));
                    }
                    Err(why) => println!("cargo:warning={name}: {why}; the file is ignored"),
                }
            }
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                // No file yet. Inside presets/ (this checkout's local.toml) or a default project
                // file (`bigbits-tuning.toml` written by `cargo bigbits init`), a machine that has
                // not tuned yet falls back to the preset or defaults silently. Any other missing
                // path is reported so typos aren't silent.
                let in_presets = path.parent().and_then(|d| fs::canonicalize(d).ok())
                    == fs::canonicalize("presets").ok();
                let is_default_name =
                    path.file_name().and_then(|n| n.to_str()) == Some("bigbits-tuning.toml");
                if !in_presets && !is_default_name {
                    println!("cargo:warning=BIGBITS_TUNING names {name}, which doesn't exist; the preset or the defaults apply");
                }
            }
            Err(e) => {
                panic!("failed to read BIGBITS_TUNING file {name}: {e}");
            }
        }
    }
    let layers: Vec<resolve::Layer> = files
        .iter()
        .map(|(name, file)| resolve::Layer { name, file })
        .collect();
    let resolved = resolve::resolve(schema::SCHEMA, &layers, &target).unwrap_or_else(|errs| {
        panic!("tuning values don't resolve:\n  {}", errs.join("\n  "));
    });
    for w in &resolved.warnings {
        println!("cargo:warning={w}");
    }
    let out = PathBuf::from(env::var("OUT_DIR").expect("cargo sets OUT_DIR")).join("tuning.rs");
    let generated = codegen::generate(schema::SCHEMA, &resolved);
    if fs::read_to_string(&out).ok().as_deref() != Some(generated.as_str()) {
        fs::write(&out, generated).expect("write tuning.rs");
    }
}
