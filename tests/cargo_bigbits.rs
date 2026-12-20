//! End-to-end integration tests for `cargo-bigbits` (Phase 3, docs/tuning_system.md).
//!
//! Creates temporary downstream Cargo projects that depend on this checkout of `big_bits` by path
//! (seeding `Cargo.lock` from this checkout so every test works 100% offline), and verifies:
//! 1. `cargo bigbits init` (.cargo/config.toml creation, preservation, idempotency, `--file`).
//! 2. Error reporting when a workspace does not depend on `big_bits`.
//! 3. Cross-compilation refusal (`--target` / `.cargo/config.toml [build] target`) unless `--allow-cross`.
//! 4. `build.rs` warning when `big_bits/tune` is enabled directly in a downstream crate, and no
//!    warning when `BIGBITS_TUNE_HARNESS=1` is set.
//! 5. Full downstream workflow: harness generation (including `[profile.release]` copy and feature
//!    auto-forwarding for `fft-verify-120`), `list`, `status`, `tune fft --level quick --no-gate`,
//!    `init`, and rebuilding the downstream crate cleanly with the generated `bigbits-tuning.toml`.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::sync::atomic::{AtomicUsize, Ordering};

const BIN: &str = env!("CARGO_BIN_EXE_cargo-bigbits");
const REPO_ROOT: &str = env!("CARGO_MANIFEST_DIR");

static SEQ: AtomicUsize = AtomicUsize::new(0);

struct TempProject {
    dir: PathBuf,
}

impl TempProject {
    fn new(label: &str) -> Self {
        let id = SEQ.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!("bigbits-p3-{label}-{}-{id}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(dir.join("src")).expect("create temp project");
        Self { dir }
    }

    fn write(&self, rel: &str, content: &str) {
        let p = self.dir.join(rel);
        if let Some(parent) = p.parent() {
            fs::create_dir_all(parent).expect("create parent");
        }
        fs::write(&p, content).expect("write file");
    }

    fn seed_lockfile(&self) {
        let lock = Path::new(REPO_ROOT).join("Cargo.lock");
        if lock.exists() {
            fs::copy(&lock, self.dir.join("Cargo.lock")).expect("copy Cargo.lock");
        }
    }

    fn make_downstream(&self, dep_extra: &str, extra_toml: &str) {
        let root_esc = REPO_ROOT.replace('\\', "\\\\").replace('"', "\\\"");
        let cargo_toml = format!(
            "[package]\n\
             name = \"downstream-app\"\n\
             version = \"0.1.0\"\n\
             edition = \"2021\"\n\n\
             [workspace]\n\n\
             [dependencies]\n\
             big_bits = {{ path = \"{root_esc}\"{dep_extra} }}\n\
             {extra_toml}\n"
        );
        self.write("Cargo.toml", &cargo_toml);
        self.write(
            "src/main.rs",
            "fn main() {\n\
                 let a = [3u64, 5];\n\
                 let b = [7u64, 11];\n\
                 let mut out = [0u64; 4];\n\
                 let _ = big_bits::utils::mul::mul_dyn(&a, &b, &mut out);\n\
                 println!(\"{:?}\", out);\n\
             }\n",
        );
        self.seed_lockfile();
    }

    fn run_driver(&self, args: &[&str]) -> Output {
        Command::new(BIN)
            .current_dir(&self.dir)
            .env_remove("BIGBITS_TUNING")
            .env_remove("BIGBITS_TUNE_HARNESS")
            .env_remove("BIGBITS_DEV_CHECKOUT")
            .env_remove("CARGO_BUILD_TARGET")
            .env_remove("CARGO_TARGET_DIR")
            .args(args)
            .output()
            .expect("spawn cargo-bigbits")
    }
}

impl Drop for TempProject {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.dir);
    }
}

#[test]
fn test_help_and_version_work_without_project() {
    let out = Command::new(BIN).args(["bigbits", "--help"]).output().unwrap();
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(stdout.contains("cargo bigbits"), "{stdout}");
    assert!(stdout.contains("init [--file FILE]"), "{stdout}");

    let out = Command::new(BIN).args(["--version"]).output().unwrap();
    assert!(out.status.success());
    assert!(String::from_utf8_lossy(&out.stdout).contains("cargo-bigbits "));
}

#[test]
fn test_init_creates_preserves_and_updates_config() {
    let proj = TempProject::new("init");
    proj.write(
        "Cargo.toml",
        "[package]\nname = \"plain\"\nversion = \"0.1.0\"\nedition = \"2021\"\n[workspace]\n",
    );
    proj.write("src/lib.rs", "");

    // 1. Fresh project: creates .cargo/config.toml.
    let out = proj.run_driver(&["bigbits", "--offline", "init"]);
    assert!(out.status.success(), "stderr: {}", String::from_utf8_lossy(&out.stderr));
    let cfg = fs::read_to_string(proj.dir.join(".cargo/config.toml")).unwrap();
    assert_eq!(cfg, "[env]\nBIGBITS_TUNING = { value = \"bigbits-tuning.toml\", relative = true }\n");

    // 2. Second init without --file is a no-op and preserves custom config.
    proj.write(
        ".cargo/config.toml",
        "# keep me\n[build]\njobs = 4\n\n[env]\nFOO = \"bar\"\nBIGBITS_TUNING = { value = \"custom.toml\", relative = true }\n",
    );
    let out2 = proj.run_driver(&["--offline", "init"]);
    assert!(out2.status.success(), "stderr: {}", String::from_utf8_lossy(&out2.stderr));
    let stdout2 = String::from_utf8_lossy(&out2.stdout);
    assert!(stdout2.contains("already configured"), "{stdout2}");
    let cfg2 = fs::read_to_string(proj.dir.join(".cargo/config.toml")).unwrap();
    assert!(cfg2.contains("custom.toml"), "must not overwrite without --file: {cfg2}");

    // 3. Explicit --file updates in place while preserving comments and other sections.
    let out3 = proj.run_driver(&["--offline", "init", "--file", "tuning/machine.toml"]);
    assert!(out3.status.success(), "stderr: {}", String::from_utf8_lossy(&out3.stderr));
    let cfg3 = fs::read_to_string(proj.dir.join(".cargo/config.toml")).unwrap();
    assert!(cfg3.contains("# keep me"), "{cfg3}");
    assert!(cfg3.contains("jobs = 4"), "{cfg3}");
    assert!(cfg3.contains("FOO = \"bar\""), "{cfg3}");
    assert!(cfg3.contains("BIGBITS_TUNING = { value = \"tuning/machine.toml\", relative = true }"), "{cfg3}");
}

#[test]
fn test_missing_big_bits_dependency_reports_clear_error() {
    let proj = TempProject::new("nodep");
    proj.write(
        "Cargo.toml",
        "[package]\nname = \"no-bb\"\nversion = \"0.1.0\"\nedition = \"2021\"\n[workspace]\n",
    );
    proj.write("src/lib.rs", "");

    let out = proj.run_driver(&["--offline", "status"]);
    assert!(!out.status.success());
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(stderr.contains("does not depend on `big_bits`"), "{stderr}");
}

#[test]
fn test_cross_target_is_refused_without_allow_cross() {
    let proj = TempProject::new("cross");
    proj.make_downstream("", "");

    // Via explicit --target.
    let out = proj.run_driver(&["--offline", "--target", "aarch64-unknown-none", "tune", "fft"]);
    assert!(!out.status.success());
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(stderr.contains("refusing to run `tune` for target `aarch64-unknown-none`"), "{stderr}");
    assert!(stderr.contains("--allow-cross"), "{stderr}");

    // Via .cargo/config.toml [build] target.
    proj.write(".cargo/config.toml", "[build]\ntarget = \"wasm32-unknown-unknown\"\n");
    let out2 = proj.run_driver(&["--offline", "tune", "fft"]);
    assert!(!out2.status.success());
    let stderr2 = String::from_utf8_lossy(&out2.stderr);
    assert!(stderr2.contains("wasm32-unknown-unknown"), "{stderr2}");
    assert!(stderr2.contains("--allow-cross"), "{stderr2}");
}

#[test]
fn test_build_rs_warns_when_tune_enabled_outside_harness() {
    let proj = TempProject::new("tunewarn");
    proj.make_downstream(", features = [\"tune\"]", "");

    // Without BIGBITS_TUNE_HARNESS: build.rs must emit a warning.
    let out = Command::new(env!("CARGO"))
        .current_dir(&proj.dir)
        .env_remove("BIGBITS_TUNING")
        .env_remove("BIGBITS_TUNE_HARNESS")
        .env_remove("BIGBITS_DEV_CHECKOUT")
        .env_remove("CARGO_TARGET_DIR")
        .args(["check", "--offline", "-vv"])
        .output()
        .expect("cargo check");
    assert!(out.status.success(), "stderr:\n{}", String::from_utf8_lossy(&out.stderr));
    let combined = format!(
        "{}\n{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    assert!(
        combined.contains("the `tune` feature is enabled outside `cargo bigbits`"),
        "expected tune-outside-harness warning, got:\n{combined}"
    );

    // With BIGBITS_TUNE_HARNESS=1: no warning.
    let out2 = Command::new(env!("CARGO"))
        .current_dir(&proj.dir)
        .env_remove("BIGBITS_TUNING")
        .env("BIGBITS_TUNE_HARNESS", "1")
        .env_remove("BIGBITS_DEV_CHECKOUT")
        .env_remove("CARGO_TARGET_DIR")
        .args(["check", "--offline", "-vv"])
        .output()
        .expect("cargo check with harness env");
    assert!(out2.status.success(), "stderr:\n{}", String::from_utf8_lossy(&out2.stderr));
    let combined2 = format!(
        "{}\n{}",
        String::from_utf8_lossy(&out2.stdout),
        String::from_utf8_lossy(&out2.stderr)
    );
    assert!(
        !combined2.contains("the `tune` feature is enabled outside `cargo bigbits`"),
        "unexpected tune-outside-harness warning when BIGBITS_TUNE_HARNESS=1:\n{combined2}"
    );
}

#[test]
fn test_downstream_end_to_end_status_tune_init_and_rebuild() {
    let proj = TempProject::new("e2e");
    // Depend on big_bits with `fft-verify-120` and a custom [profile.release] so we verify both
    // feature auto-forwarding and release profile inheritance in one build!
    proj.make_downstream(
        ", features = [\"fft-verify-120\"]",
        "\n[profile.release]\nopt-level = 3\n",
    );

    // 1. `cargo bigbits status` before init/tune: builds harness with `tune` + `fft-verify-120`.
    let st = proj.run_driver(&["bigbits", "--offline", "status"]);
    assert!(
        st.status.success(),
        "status failed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&st.stdout),
        String::from_utf8_lossy(&st.stderr)
    );
    let st_out = String::from_utf8_lossy(&st.stdout);
    let st_err = String::from_utf8_lossy(&st.stderr);
    assert!(st_out.contains("cpu,verify-120"), "expected auto-forwarded feature in status:\n{st_out}");
    assert!(st_out.contains("cargo bigbits init"), "expected init hint:\n{st_out}");
    assert!(!st_err.contains("outside `cargo bigbits`"), "harness must silence tune warning:\n{st_err}");

    // Verify generated harness Cargo.toml copied [profile.release] and enabled `fft-verify-120`.
    let harness_toml = fs::read_to_string(proj.dir.join("target/bigbits-tune/Cargo.toml")).unwrap();
    assert!(harness_toml.contains("[workspace]"), "{harness_toml}");
    assert!(harness_toml.contains("fft-verify-120"), "{harness_toml}");
    assert!(harness_toml.contains("[profile.release]"), "{harness_toml}");
    assert!(harness_toml.contains("opt-level = 3"), "{harness_toml}");

    // 2. `cargo bigbits list fft` reuses the already-compiled harness binary quickly.
    let ls = proj.run_driver(&["--offline", "--quiet", "list", "fft"]);
    assert!(ls.status.success(), "list failed: {}", String::from_utf8_lossy(&ls.stderr));
    let ls_out = String::from_utf8_lossy(&ls.stdout);
    assert!(ls_out.contains("fft.enabled"), "{ls_out}");

    // 3. `cargo bigbits tune exp --level quick --no-gate` BEFORE init: writes bigbits-tuning.toml
    //    and prints the `cargo bigbits init` hint. (`exp` is a DAG leaf, so overriding it on top
    //    of an up-to-date bundled preset produces zero upstream-mismatch warnings.)
    let tn = proj.run_driver(&["--offline", "--quiet", "tune", "exp", "--level", "quick", "--no-gate"]);
    assert!(
        tn.status.success(),
        "tune failed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&tn.stdout),
        String::from_utf8_lossy(&tn.stderr)
    );
    let tuning_file = proj.dir.join("bigbits-tuning.toml");
    assert!(tuning_file.exists(), "expected bigbits-tuning.toml to be written");
    let tuning_text = fs::read_to_string(&tuning_file).unwrap();
    assert!(tuning_text.contains("features = \"cpu,verify-120\""), "{tuning_text}");
    assert!(tuning_text.contains("[exp]"), "{tuning_text}");
    let tn_err = String::from_utf8_lossy(&tn.stderr);
    assert!(tn_err.contains("cargo bigbits init"), "expected init hint after tune before init:\n{tn_err}");

    // 4. `cargo bigbits init`: configures .cargo/config.toml to point at bigbits-tuning.toml.
    let init = proj.run_driver(&["--offline", "init"]);
    assert!(init.status.success(), "init failed: {}", String::from_utf8_lossy(&init.stderr));

    // 5. `cargo bigbits status` after init: sees bigbits-tuning.toml supplying [exp] with 0 warnings.
    let st2 = proj.run_driver(&["--offline", "--quiet", "status"]);
    assert!(st2.status.success(), "status2 failed: {}", String::from_utf8_lossy(&st2.stderr));
    let st2_out = String::from_utf8_lossy(&st2.stdout);
    assert!(st2_out.contains("[exp]") && st2_out.contains("bigbits-tuning.toml"), "{st2_out}");
    assert!(!st2_out.contains("warning:"), "unexpected warning in status:\n{st2_out}");

    // 6. Downstream project builds cleanly with the tuned file and zero warnings from big_bits!
    let chk = Command::new(env!("CARGO"))
        .current_dir(&proj.dir)
        .env_remove("BIGBITS_TUNING")
        .env_remove("BIGBITS_TUNE_HARNESS")
        .env_remove("BIGBITS_DEV_CHECKOUT")
        .env_remove("CARGO_TARGET_DIR")
        .args(["check", "--offline"])
        .output()
        .expect("downstream cargo check");
    assert!(chk.status.success(), "downstream check failed:\n{}", String::from_utf8_lossy(&chk.stderr));
    let chk_err = String::from_utf8_lossy(&chk.stderr);
    assert!(!chk_err.contains("warning: big_bits"), "unexpected big_bits warning:\n{chk_err}");
    assert!(!chk_err.contains("re-tune with matching features"), "features must match:\n{chk_err}");

    // 7. Refuses `--write-preset` in a downstream project!
    let wp = proj.run_driver(&["--offline", "--quiet", "tune", "fft", "--write-preset"]);
    assert!(!wp.status.success());
    let wp_err = String::from_utf8_lossy(&wp.stderr);
    assert!(wp_err.contains("--write-preset is only for BigBits' own checkout"), "{wp_err}");
}
