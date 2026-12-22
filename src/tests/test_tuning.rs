// The tuning system's own tests (docs/tuning_system.md, "Validation"): the schema, the resolver
// and the file format in every build; the live store and the random-knob test with `tune`.
//
// Invariant 5: nothing may change a live knob while a library call runs. `cargo test` runs tests
// on many threads, so tests in this process only read knobs or set them to the value they already
// hold. Everything that changes them runs in `random_knobs_child`, which `random_knobs` starts in
// its own process.

use crate::tuning::file::{self, Num, Raw};
use crate::tuning::resolve::{self, check_table, flat, Layer, Origin, Target, Value};
use crate::tuning::schema_types::{Alg, Kind, Knob, Range, Section, Threads, Ty};
use crate::tuning::{self, PATHS, RESOLVED_BITS};

#[test]
fn test_schema_checks_pass() {
    if let Err(errs) = resolve::check_schema(tuning::schema()) {
        panic!("schema errors:\n  {}", errs.join("\n  "));
    }
    let paths: Vec<String> = flat(tuning::schema()).into_iter().map(|f| f.path).collect();
    assert_eq!(paths, PATHS.to_vec());
}

// A value's entry in RESOLVED_BITS: a scalar's bits, a table's or a network's hash.
fn value_bits(v: &Value) -> u64 {
    match v {
        Value::Table(t) => crate::tuning::hash::table_bits(t),
        Value::Net(w) => crate::tuning::hash::net_bits(w),
        v => v.bits().unwrap(),
    }
}

// The layers build.rs resolved with: the target's preset, if there is one.
fn build_layers() -> Vec<(String, file::File)> {
    let (arch, os) = (std::env::consts::ARCH, std::env::consts::OS);
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
    let mut layers: Vec<(String, file::File)> = [
        format!("presets/{arch}-{os}.toml"),
        format!("presets/{arch}.toml"),
    ]
    .into_iter()
    .find_map(|n| {
        std::fs::read_to_string(root.join(&n))
            .ok()
            .map(|t| (n, file::parse(&t).unwrap()))
    })
    .into_iter()
    .collect();
    // Then the machine's own file, as build.rs layers it: the one BIGBITS_TUNING named when this
    // was built (presets/local.toml in a checkout, which `cargo tune tune` writes), unless it
    // was tuned on another target. Without it this file's first test failed on any machine
    // that had tuned itself.
    if let Some(path) = option_env!("BIGBITS_TUNING").filter(|p| !p.is_empty()) {
        if let Ok(text) = std::fs::read_to_string(path) {
            let f = file::parse(&text).unwrap();
            if resolve::layer_target_ok(&f, &Target { arch, os }).is_ok() {
                layers.push((path.to_string(), f));
            }
        }
    }
    layers
}

// Every accessor returns the resolved value (in a tune build too: nothing here changes the cells).
#[test]
fn test_accessors_match_resolved() {
    assert_eq!(tuning::all_accessor_bits(), RESOLVED_BITS);
    let files = build_layers();
    let layers: Vec<Layer> = files
        .iter()
        .map(|(n, f)| Layer { name: n, file: f })
        .collect();
    let target = Target {
        arch: std::env::consts::ARCH,
        os: std::env::consts::OS,
    };
    let r =
        resolve::resolve(tuning::schema(), &layers, &target).expect("the build's values resolve");
    let bits: Vec<u64> = r.values.iter().map(value_bits).collect();
    assert_eq!(bits, RESOLVED_BITS.to_vec());
    for (p, want) in PATHS.iter().zip(&r.values) {
        assert_eq!(&tuning::get(p).unwrap(), want, "{p}");
    }
    // The spec of the current values parses back to them.
    let parsed = tuning::parse_spec(&tuning::spec()).unwrap();
    assert_eq!(parsed.len(), PATHS.len());
    for (i, v) in parsed {
        assert_eq!(value_bits(&v), RESOLVED_BITS[i]);
    }
}

// `src/utils` must read knobs through accessors: `resolved::` would bypass live values.
#[test]
fn test_utils_never_read_resolved() {
    fn walk(dir: &std::path::Path, hits: &mut Vec<String>) {
        for e in std::fs::read_dir(dir).unwrap() {
            let p = e.unwrap().path();
            if p.is_dir() {
                walk(&p, hits);
            } else if p.extension().is_some_and(|x| x == "rs") {
                let text = std::fs::read_to_string(&p).unwrap();
                for (n, line) in text.lines().enumerate() {
                    if line.contains("resolved::") {
                        hits.push(format!("{}:{}", p.display(), n + 1));
                    }
                }
            }
        }
    }
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src/utils");
    let mut hits = Vec::new();
    walk(&root, &mut hits);
    // The scan itself must be able to find a name it looks for.
    assert!(std::fs::read_to_string(root.join("mod.rs"))
        .unwrap()
        .contains("DynScratch"));
    assert!(hits.is_empty(), "src/utils reads `resolved::` at {hits:?}");
}

#[test]
fn test_sqrt_wrapped_rem_default() {
    let r = resolve::resolve(
        tuning::schema(),
        &[],
        &Target {
            arch: std::env::consts::ARCH,
            os: "",
        },
    )
    .unwrap();
    let v = |p: &str| r.values[tuning::index(p).unwrap()].clone();
    assert_eq!(v("sqrt.dyn_wrapped_rem"), Value::Int(341));
    assert_eq!(v("mul_floors.bnm1_floor"), Value::Int(128));
}

// mul.kara's default is the old is_school boundary exactly, at every shape the recursion and the
// dispatchers can ask about (from s = 64 on every row is Karatsuba).
// `Table2::pick` without the row index (a binary search for the row): the lookup's oracle.
fn pick2(t: &[u32], s: u64, l: u64) -> usize {
    assert!(t.len() >= 3 && t.len() % 3 == 0);
    let (mut lo, mut hi) = (0, t.len() / 3);
    while lo < hi {
        let mid = (lo + hi) / 2;
        if t[3 * mid] as u64 <= s {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    if hi == 0 {
        return t[2] as usize;
    }
    let mut i = hi - 1;
    let row = t[3 * i];
    while t[3 * i + 1] as u64 > l && i > 0 && t[3 * (i - 1)] == row {
        i -= 1;
    }
    t[3 * i + 2] as usize
}

#[test]
fn test_kara_default_is_todays_boundary() {
    use crate::tuning::resolve::row_index;
    use crate::tuning::resolved::mul::{KARA as RESOLVED, KARA_ROWS};
    use crate::tuning::schema_types::DefaultValue;
    use crate::tuning::table::Table2;
    use crate::utils::mul::{is_school_at, school_at};
    assert_eq!(
        row_index(RESOLVED),
        KARA_ROWS,
        "the generated index is the resolved table's"
    );
    // The schema's default, whatever a preset resolves it to.
    let DefaultValue::Table(table) = tuning::knob("mul.kara").unwrap().default else {
        panic!("mul.kara is a table")
    };
    let rows: &'static [u32] = Box::leak(row_index(table).into_boxed_slice());
    let kara = Table2 { t: table, rows };
    for s in 3..300 {
        for l in s..2000 {
            let want = is_school_at(l, s, 63, 52.0);
            assert_eq!(school_at(&kara, l, s), want, "{l}x{s}");
            assert_eq!(pick2(table, s as u64, l as u64) == 0, want, "pick2 {l}x{s}");
        }
    }
}

// --- The NTT crate's tuning (section `ntt`) ---

// The crate's `Tuning` fields the `ntt` section sets, a cut's two parts by the crate's names for
// them, each with a distinct valid value to tell it by.
const NTT_SET: [(&str, usize); 13] = [
    ("pool_from", 1001),
    ("pool_from64", 1002),
    ("split_from", 1003),
    ("cut_light.least", 1004),
    ("cut_light.count", 1005),
    ("load_top_from", 1006),
    ("chunk_from", 1007),
    ("wide", 1008),
    ("trip", 1009),
    ("device_from", 1010),
    ("device_group", 64),
    ("device_wide", 1012),
    ("device_native64", 1),
];

// Fields left to the crate's preset (`turn64`, `leaf_roots64`, `line`, `device_memory64`).
const NTT_LEFT: [&str; 4] = ["turn64", "line", "leaf_roots64", "device_memory64"];

// Every field the crate's `Tuning` names is one the section sets or one this file lists as left
// alone, so a field the crate adds fails here until someone decides which it is.
#[test]
fn test_ntt_knobs_cover_the_crates_fields() {
    use crate::utils::{NttKnobs, GPU_ENABLED, NTT_NEVER};
    use bigbits_ntt::Tuning;
    let parts = |name: &str| -> Vec<String> {
        match Tuning::preset(4).named(name) {
            Some(_) => vec![name.to_string()],
            None => vec![format!("{name}.least"), format!("{name}.count")],
        }
    };
    let names: Vec<String> = Tuning::NAMES.iter().flat_map(|n| parts(n)).collect();
    for name in &names {
        let set = NTT_SET.iter().any(|(n, _)| n == name);
        assert!(
            set != NTT_LEFT.contains(&name.as_str()),
            "`{name}` must be set by the section or listed as left, and not both"
        );
    }
    for (name, _) in NTT_SET {
        assert!(
            names.iter().any(|n| n == name),
            "the crate has no field `{name}`"
        );
    }
    for name in NTT_LEFT {
        assert!(
            names.iter().any(|n| n == name),
            "the crate has no field `{name}`"
        );
    }

    let knobs = |threads| NttKnobs {
        threads,
        pool_from: 1001,
        pool_from64: 1002,
        split_from: 1003,
        cut_light: (1004, 1005),
        load_top_from: 1006,
        chunk_from: 1007,
        wide: 1008,
        trip: 1009,
        device_from: 1010,
        device_group: 64,
        device_wide: 1012,
        device_native64: 1,
        device_spec_from: NTT_NEVER,
    };
    for width in [1usize, 2, 4, 6, 8, 12, 64] {
        let preset = Tuning::preset(width);
        assert_eq!(knobs(0).at(width), preset, "untuned at {width} thread(s)");
        for tuned_at in [1usize, 2, 4, 8, 12] {
            let t = knobs(tuned_at).at(width);
            let same_w = width == tuned_at;
            let pool = width > 1 && same_w;
            for name in &names {
                let want = match NTT_SET.iter().find(|(n, _)| n == name) {
                    Some(&("load_top_from" | "chunk_from" | "wide", v)) => Some(Some(v)),
                    Some(&(
                        "pool_from" | "pool_from64" | "split_from" | "cut_light.least"
                        | "cut_light.count" | "trip",
                        v,
                    )) if pool => Some(Some(v)),
                    Some(&("device_group" | "device_wide" | "device_native64", v))
                        if GPU_ENABLED =>
                    {
                        Some(Some(v))
                    }
                    Some(&("device_from", v)) if GPU_ENABLED && same_w => Some(Some(v)),
                    _ => preset.named(name),
                };
                assert_eq!(
                    t.named(name),
                    want,
                    "`{name}` on {width} thread(s), tuned at {tuned_at}"
                );
            }
        }
    }
}

// The schema's valid ranges for the section are the crate's own clamps: every valid value reaches
// the crate's field as it is (power-of-two for `device_group`), and the first value under a range
// is one the crate would move.
#[test]
fn test_ntt_knob_ranges_are_the_crates_clamps() {
    use bigbits_ntt::Tuning;
    let base = Tuning::preset(4);
    for (field, knob) in [
        ("pool_from", "ntt.pool_from"),
        ("pool_from64", "ntt.pool_from64"),
        ("split_from", "ntt.split_from"),
        ("cut_light.least", "ntt.cut_light_least"),
        ("cut_light.count", "ntt.cut_light_count"),
        ("load_top_from", "ntt.load_top_from"),
        ("chunk_from", "ntt.chunk_from"),
        ("wide", "ntt.wide"),
        ("trip", "ntt.trip"),
        ("device_from", "ntt.device_from"),
        ("device_group", "ntt.device_group"),
        ("device_wide", "ntt.device_wide"),
        ("device_native64", "ntt.device_native64"),
    ] {
        let Range::Int { min, max } = tuning::knob(knob)
            .unwrap_or_else(|| panic!("no knob `{knob}`"))
            .valid
        else {
            panic!("`{knob}` is an integer knob");
        };
        let probes: Vec<u64> = if field == "device_group" {
            vec![1, 2, 16, 64, 128, 256]
        } else if field == "device_native64" {
            vec![0, 1]
        } else {
            vec![
                min,
                min + 1,
                4096.clamp(min, max),
                (usize::MAX as u64).min(max),
            ]
        };
        for v in probes {
            let set = base
                .with_named(field, Some(v as usize))
                .unwrap_or_else(|| panic!("the crate has no field `{field}`"));
            assert_eq!(
                set.named(field),
                Some(Some(v as usize)),
                "`{knob}` = {v} reaches `{field}` unclamped"
            );
        }
        if min > 0 {
            let under = base.with_named(field, Some(min as usize - 1)).unwrap();
            assert_ne!(
                under.named(field),
                Some(Some(min as usize - 1)),
                "`{knob}`'s range starts above the crate's clamp"
            );
        }
        if max < usize::MAX as u64 && field != "device_group" {
            let over = base.with_named(field, Some(max as usize + 1)).unwrap();
            assert_ne!(
                over.named(field),
                Some(Some(max as usize + 1)),
                "`{knob}`'s range ends below the crate's clamp"
            );
        }
    }
}

// A call `utils::ntt_tuning` keeps off the pool without asking its width reaches no floor: at
// the most coefficients NttKnobs::calm allows, a 30-bit product's work (27/8 times its plan's
// points, including CRT) is under every pool width's preset floor, and under the section's own
// floor where it is tuned.
#[test]
fn test_ntt_calm_calls_reach_no_pool_floor() {
    use crate::utils::{NttKnobs, NTT_NEVER};
    use bigbits_ntt::{Bound, Product, SpectrumPlan, Tuning};
    let knobs = |threads, pool_from| NttKnobs {
        threads,
        pool_from,
        pool_from64: 25920,
        split_from: 4096,
        cut_light: (4096, 4),
        load_top_from: 512,
        chunk_from: 16384,
        wide: NTT_NEVER,
        trip: NTT_NEVER,
        device_from: NTT_NEVER,
        device_group: 128,
        device_wide: NTT_NEVER,
        device_native64: 0,
        device_spec_from: NTT_NEVER,
    };
    for kn in [
        knobs(0, 49152),
        knobs(4, 49152),
        knobs(8, 3000),
        knobs(8, 200),
        knobs(2, 0),
        knobs(1, 0),
    ] {
        let calm = kn.calm();
        let floors = (2..=128usize)
            .filter_map(|w| kn.at(w).pool_from())
            .min()
            .expect("a pool has a floor");
        for coefs in [calm, calm.saturating_sub(1), calm / 2, 2] {
            if coefs < 2 || coefs > calm {
                continue;
            }
            for la in [1, coefs / 2] {
                let points = Product::table_len(la, coefs - la, &Tuning::preset(1)).unwrap();
                let work = 3 * points + points * 3 / 8;
                assert!(
                    work < floors,
                    "{kn:?}: a product of {coefs} coefficients has {work} of work, floor {floors}"
                );
            }
            for bound in [Bound::Terms(coefs as u64), Bound::Signed(176)] {
                let points = SpectrumPlan::table_len32(coefs, bound).unwrap();
                assert!(
                    3 * points < floors,
                    "{kn:?}: a middle spectrum of {coefs} coefficients has {} work, floor {floors}",
                    3 * points
                );
            }
        }
    }
    let untuned = knobs(0, 0);
    assert!(
        untuned.calm() > 64,
        "calm is {} coefficients",
        untuned.calm()
    );
}

// --- The FFT crate's tuning (section `fft`) ---

const FFT_SET: [(&str, usize); 5] = [
    ("par_fft_grain", 4096),
    ("par_fft_from", 16384),
    ("par_pair_from", 8192),
    ("par_chunk_from", 12288),
    ("par_linear_from", 24576),
];
const FFT_LEFT: [&str; 1] = ["line"];

#[test]
fn test_fft_knobs_cover_the_crates_fields() {
    use crate::utils::FftKnobs;
    use bigbits_fft::Tuning;
    for &name in Tuning::NAMES {
        let set = FFT_SET.iter().any(|&(n, _)| n == name);
        assert!(
            set != FFT_LEFT.contains(&name),
            "`{name}` must be set by section `fft` or listed as left"
        );
    }
    for (name, _) in FFT_SET {
        assert!(
            Tuning::NAMES.contains(&name),
            "bigbits-fft has no field `{name}`"
        );
    }
    for name in FFT_LEFT {
        assert!(
            Tuning::NAMES.contains(&name),
            "bigbits-fft has no field `{name}`"
        );
    }
    let kn = |enabled| FftKnobs {
        enabled,
        par_fft_grain: 4096,
        par_fft_from: 16384,
        par_pair_from: 8192,
        par_chunk_from: 12288,
        par_linear_from: 24576,
    };
    assert_eq!(kn(true).at(1), Tuning::preset(1));
    assert_eq!(kn(false).at(1), Tuning::preset(1));
    for width in [2usize, 4, 8, 12] {
        let preset = Tuning::preset(width);
        assert_eq!(kn(false).at(width), preset, "untuned at {width}");
        let t = kn(true).at(width);
        for &(name, v) in &FFT_SET {
            assert_eq!(t.named(name), Some(Some(v)), "`{name}` at {width}");
        }
        assert_eq!(t.named("line"), preset.named("line"));
    }
}

#[test]
fn test_fft_knob_ranges_are_the_crates_clamps() {
    use bigbits_fft::Tuning;
    let base = Tuning::preset(4);
    for (field, knob, crate_max) in [
        ("par_fft_grain", "fft.par_fft_grain", 1u64 << 24),
        ("par_fft_from", "fft.par_fft_from", 1u64 << 30),
        ("par_pair_from", "fft.par_pair_from", 1u64 << 30),
        ("par_chunk_from", "fft.par_chunk_from", 1u64 << 30),
        ("par_linear_from", "fft.par_linear_from", 1u64 << 30),
    ] {
        let Range::Int { min, .. } = tuning::knob(knob)
            .unwrap_or_else(|| panic!("no knob `{knob}`"))
            .valid
        else {
            panic!("`{knob}` is an integer knob");
        };
        for v in [min, min + 1, 4096, crate_max] {
            let set = base.with_named(field, Some(v as usize)).unwrap();
            assert_eq!(set.named(field), Some(Some(v as usize)), "`{knob}` = {v}");
        }
        let under = base.with_named(field, Some(min as usize - 1)).unwrap();
        assert_ne!(
            under.named(field),
            Some(Some(min as usize - 1)),
            "`{knob}` min above clamp"
        );
    }
}

#[test]
fn test_fft_calm_calls_reach_no_pool_floor() {
    use crate::utils::{FftKnobs, FFT_NEVER};
    let untuned = FftKnobs {
        enabled: false,
        par_fft_grain: 8192,
        par_fft_from: 24576,
        par_pair_from: 24576,
        par_chunk_from: 6144,
        par_linear_from: 32768,
    };
    let tuned = FftKnobs {
        enabled: true,
        ..untuned
    };
    let never = FftKnobs {
        enabled: true,
        par_fft_grain: 8192,
        par_fft_from: FFT_NEVER,
        par_pair_from: FFT_NEVER,
        par_chunk_from: FFT_NEVER,
        par_linear_from: FFT_NEVER,
    };
    for kn in [untuned, tuned, never] {
        let calm = kn.calm_points();
        let t = kn.at(4);
        for floor in [t.par_pair_from(), t.par_fft_from(), t.par_chunk_from()] {
            if let Some(f) = floor {
                assert!(calm <= f, "{kn:?}: calm {calm} exceeds floor {f}");
            }
        }
        if let Some(f) = t.par_linear_from() {
            assert!(calm * 4 <= f, "{kn:?}: calm*4 exceeds par_linear_from {f}");
        }
    }
}

// --- The runtime prediction layer (Phase 2) ---

#[test]
fn test_table_lookups() {
    use crate::tuning::table::pick1;
    let t = [1, 0, 9, 1, 40, 2];
    for (n, want) in [
        (0, 0),
        (1, 0),
        (8, 0),
        (9, 1),
        (39, 1),
        (40, 2),
        (u64::MAX, 2),
    ] {
        assert_eq!(pick1(&t, n), want, "pick1 at {n}");
    }
    // Rows s = 1, 4, 10: within a row, the last change point at or below l.
    let t2 = [1, 1, 0, 4, 4, 0, 4, 12, 1, 10, 10, 0, 10, 20, 1, 10, 50, 2];
    for ((s, l), want) in [
        ((1, 1), 0),
        ((3, 100), 0), // row 1
        ((4, 11), 0),
        ((4, 12), 1), // row 4
        ((9, 1000), 1),
        ((10, 19), 0),
        ((10, 20), 1),
        ((12, 50), 2), // row 10
        ((0, 0), 0),   // below every row: the first row's first
    ] {
        assert_eq!(pick2(&t2, s, l), want, "pick2 at ({s}, {l})");
        let rows = crate::tuning::resolve::row_index(&t2);
        let leaked = crate::tuning::table::Table2 {
            t: Box::leak(Box::new(t2)),
            rows: Box::leak(rows.into_boxed_slice()),
        };
        assert_eq!(
            leaked.pick(s as usize, l as usize),
            want,
            "Table2::pick at ({s}, {l})"
        );
    }
}

// --- The tuner (tune builds) ---

// A parameter sweep takes the candidate losing least against the best one at each size.
#[cfg(feature = "tune")]
#[test]
fn test_param_sweep_choice() {
    use crate::tuning::tuner::sweep::pick_param;
    let cands = [Value::Int(0), Value::Int(1), Value::Int(2)];
    // Two sizes: candidate 1 is 5% off at the first and best at the second; 0 and 2 each win one
    // size and lose 30% at the other.
    let t = [100.0, 105.0, 130.0, 130.0, 100.0, 100.0];
    let (best, ev) = pick_param(2, &cands, &t, Some(&Value::Int(0)), 0.0);
    assert_eq!(best, 1, "{ev}");
    assert!(
        ev.contains("mean 2.50%") && ev.contains("the previous value 0 lost 15.00%"),
        "{ev}"
    );
    // A previous value outside the candidates is left out of the evidence.
    assert!(!pick_param(2, &cands, &t, Some(&Value::Int(9)), 0.0)
        .1
        .contains("previous"));
    // The previous value stays when it is within the tie band of the best (15% - 2.5% here),
    // and not when the band is narrower.
    let (kept, ev) = pick_param(2, &cands, &t, Some(&Value::Int(0)), 0.13);
    assert!(
        kept == 0 && ev.contains("kept") && ev.contains("mean 15.00%"),
        "{ev}"
    );
    assert_eq!(pick_param(2, &cands, &t, Some(&Value::Int(0)), 0.12).0, 1);
}

// A pool's floor sits one past the last size at which the pooled side loses in any reading, each
// reading less its own harness: a size that gains back to back and loses apart is under it, and
// a gain at a smaller size does not bring it down.
#[cfg(feature = "tune")]
#[test]
fn test_roof_sweep_rule() {
    use crate::tuning::tuner::sweep::roof;
    let sizes = [10usize, 20, 30, 40];
    // Apart, a call holds 100 ns of the probe's own.
    let harness = |_: usize, reading: usize| if reading == 0 { 0.0 } else { 100.0 };
    // (lower, upper) back to back, then apart, a size.
    let t = [
        5.0, 4.0, 105.0, 104.0, // 10: a gain both ways
        10.0, 9.0, 110.0, 113.0, // 20: a gain back to back, 30% lost apart (13 against 10)
        20.0, 15.0, 120.0, 114.0, // 30: a gain both ways
        30.0, 20.0, 130.0, 119.0, // 40: the same
    ];
    assert_eq!(roof(&sizes, 2, &harness, &t, 0.03), 21);
    // With the wait left in, 113 against 110 is inside the band and the loss is not seen.
    assert_eq!(roof(&sizes, 2, &|_, _| 0.0, &t, 0.03), 10);
    // Back to back alone, nothing loses: the sweep's bottom.
    let back: Vec<f64> = t.chunks(4).flat_map(|c| [c[0], c[1]]).collect();
    assert_eq!(roof(&sizes, 1, &harness, &back, 0.03), 10);
    // A loss at the top puts the floor past the sweep, and one inside the band is no loss.
    let mut top = t;
    top[13] = 31.0;
    assert_eq!(roof(&sizes, 2, &harness, &top, 0.02), 41);
    assert_eq!(roof(&sizes, 2, &harness, &top, 0.04), 21);
}

// Low-discrepancy designs scatter shapes over their area, deduplicate, and hold out every other
// one; two-pass measurements measure pass noise cleanly.
#[cfg(feature = "tune")]
#[test]
fn test_fit_designs_cover_their_area() {
    use crate::tuning::tuner::design::{scatter, Design};
    use crate::tuning::tuner::measure::pass_noise;
    // The points stay inside the area and fill it in both coordinates: every quarter of each
    // coordinate's log range holds about a quarter of them, as does each quadrant.
    let pts = scatter(0, 200, (10.0, 1000.0), (1.0, 8.0));
    // A report's points are further along the same sequence: none of a tune's.
    let unseen = scatter(
        crate::tuning::tuner::design::UNSEEN,
        200,
        (10.0, 1000.0),
        (1.0, 8.0),
    );
    assert!(unseen.iter().all(|p| !pts.contains(p)));
    assert!(pts
        .iter()
        .all(|&(x, y)| (10.0..=1000.0).contains(&x) && (1.0..=8.0).contains(&y)));
    let (u, v): (Vec<f64>, Vec<f64>) = pts
        .iter()
        .map(|&(x, y)| ((x / 10.0).log(100.0), y.log(8.0)))
        .unzip();
    for q in 0..4 {
        let band = |w: &[f64]| {
            w.iter()
                .filter(|&&z| (0.25 * q as f64..0.25 * (q + 1) as f64).contains(&z))
                .count()
        };
        assert!(
            (40..=60).contains(&band(&u)) && (40..=60).contains(&band(&v)),
            "quarter {q}: {} {}",
            band(&u),
            band(&v)
        );
        let quadrant = pts
            .iter()
            .zip(u.iter().zip(&v))
            .filter(|(_, (&a, &b))| (a < 0.5) == (q % 2 == 0) && (b < 0.5) == (q / 2 == 0))
            .count();
        assert!((40..=60).contains(&quadrant), "quadrant {q}: {quadrant}");
    }
    // Three dials: each coordinate's quarters and each octant take their share.
    let pts3 =
        crate::tuning::tuner::design::scatter3(0, 400, (4.0, 1024.0), (1.0, 2.0), (1.0, 2.0));
    let unit: Vec<[f64; 3]> = pts3
        .iter()
        .map(|&(x, y, z)| [(x / 4.0).log(256.0), y.log2(), z.log2()])
        .collect();
    assert!(unit
        .iter()
        .all(|p| p.iter().all(|c| (0.0..=1.0).contains(c))));
    for c in 0..3 {
        for q in 0..4 {
            let n = unit
                .iter()
                .filter(|p| (0.25 * q as f64..0.25 * (q + 1) as f64).contains(&p[c]))
                .count();
            assert!((85..=115).contains(&n), "coordinate {c}, quarter {q}: {n}");
        }
    }
    for o in 0..8 {
        let n = unit
            .iter()
            .filter(|p| (0..3).all(|c| (p[c] < 0.5) == (o >> c & 1 == 0)))
            .count();
        assert!((35..=65).contains(&n), "octant {o}: {n}");
    }
    // Design::of keeps only matching shapes, each once, and holds out every other one; the
    // held-out half spans the same sizes and ratios as the fitted half.
    let d = Design::of(0, 120, (24.0, 96.0), (1.0, 2.0), |s, r| {
        let s = s.round() as usize;
        let l = ((s as f64 * r).round() as usize).max(s);
        (s > (l + 1) / 2).then_some((l, s))
    });
    assert!(d.shapes.len() > 80 && d.shapes.len() == d.held.len());
    assert!(d
        .shapes
        .iter()
        .all(|&(l, s)| (24..=96).contains(&s) && l >= s && s > (l + 1) / 2));
    assert!(d
        .shapes
        .iter()
        .enumerate()
        .all(|(i, a)| !d.shapes[..i].contains(a)));
    for half in [false, true] {
        let of: Vec<(usize, usize)> = d
            .shapes
            .iter()
            .zip(&d.held)
            .filter(|(_, &h)| h == half)
            .map(|(s, _)| *s)
            .collect();
        let (lo, hi) = (
            of.iter().map(|x| x.1).min().unwrap(),
            of.iter().map(|x| x.1).max().unwrap(),
        );
        let ratios: Vec<f64> = of.iter().map(|&(l, s)| l as f64 / s as f64).collect();
        assert!(
            of.len() * 2 + 1 >= d.shapes.len() && lo <= 30 && hi >= 85,
            "held {half}: {} shapes, s {lo}-{hi}",
            of.len()
        );
        assert!(
            ratios.iter().any(|&r| r < 1.15) && ratios.iter().any(|&r| r > 1.8),
            "held {half}"
        );
    }
    // Two passes 2% apart at every probe read 2% / √2 of noise each; equal passes read none.
    let a = [100.0, 2000.0, 3.0e6];
    assert!(pass_noise(&a, &a) == 0.0);
    let n = pass_noise(&a, &a.map(|x| x * 1.02));
    assert!((n - 1.02f64.ln() / 2f64.sqrt()).abs() < 1e-12, "{n}");
}

// The synthetic family the series section is tuned on: each member's shift (`Synth::decay`)
// gives about the terms asked for, whether the convergence is the shift's alone, a
// denominator's or a factorial's; and its series sum to the same value by Horner, by rect where
// it can run and by binary splitting, to within their error.
#[cfg(feature = "tune")]
#[test]
fn test_synthetic_series_converge_and_agree() {
    use crate::tuning::tuner::synth::{x_of, Big, Den, Fact, Geo, Odd, Synth};
    use crate::utils::series::{
        series_eval_dyn_at, Bbp, Engel, Hyper, Series, SeriesAlg, SeriesNode,
    };
    use crate::utils::utils::{buf_len, cmp_buf, sub_buf};
    fn check<C: Series>(what: &str, ctx: C, w: usize, t: u64) {
        let zeros = ctx.zeros();
        let len = w - zeros;
        let (a, b) = ctx.range(64 * w as u64);
        // The terms asked for, give or take the floor in the shift and the tail bound's slack.
        assert!(
            (b - a) * 2 >= t && b - a <= t + t / 4 + 3,
            "{what}: {} terms for {t}",
            b - a
        );
        let ok = <C::Dyn as SeriesNode>::eligible(&ctx.dyn_ctx(), a, b, len, zeros);
        assert!(ok.horner, "{what}");
        let mut tree = vec![0u64; len];
        series_eval_dyn_at(&ctx, &mut tree, SeriesAlg::BinSplit);
        assert!(buf_len(&tree) > 0, "{what}: a sum of nothing");
        for alg in [SeriesAlg::Horner, SeriesAlg::Rect] {
            if !ok.allows(alg) {
                continue;
            }
            let mut out = vec![0u64; len];
            series_eval_dyn_at(&ctx, &mut out, alg);
            let (hi, lo) = if cmp_buf(&out, &tree) == std::cmp::Ordering::Less {
                (&tree, &out)
            } else {
                (&out, &tree)
            };
            let mut d = hi.clone();
            sub_buf(&mut d, lo);
            assert!(
                buf_len(&d) <= 1 && d[0] <= 2,
                "{what}: {alg:?} is {} units off",
                d[0]
            );
        }
    }
    fn hyper<S: crate::utils::series::HyperSeries + Synth>((w, t, xb): (usize, u64, u64)) {
        let x = if xb == 0 {
            vec![1]
        } else {
            x_of(xb, 7 * xb + 1)
        };
        assert!(xb == 0 || crate::utils::utils::bits(&x) == xb && x[0] & 1 == 1);
        check(
            &format!("hyper {} w{w} t{t} x{xb}", S::name()),
            Hyper::<S>::new(&x, xb + S::decay(64 * w as u64, t)).unwrap(),
            w,
            t,
        );
    }
    for shape in [
        (12, 30, 200),
        (40, 400, 64),
        (40, 20, 2560),
        (30, 6, 0),
        (60, 900, 1000),
    ] {
        hyper::<Geo<8>>(shape);
        hyper::<Geo<56>>(shape);
        hyper::<Fact>(shape);
    }
    // A 32-bit denominator fixes 31 bits a term before any shift: at most a term to those.
    for shape in [(12, 10, 200), (40, 60, 64), (40, 20, 2560), (30, 6, 0)] {
        hyper::<Den<32>>(shape);
    }
    for (w, t) in [(12, 30), (40, 60), (60, 100)] {
        check(
            &format!("engel fact w{w} t{t}"),
            Engel::<Fact>::new(Fact::decay(64 * w as u64, t)),
            w,
            t,
        );
        check(
            &format!("engel den32 w{w} t{t}"),
            Engel::<Den<32>>::new(<Den<32>>::decay(64 * w as u64, t)),
            w,
            t,
        );
        check(
            &format!("bbp odd w{w} t{t}"),
            Bbp::<Odd>::new(Odd::decay(64 * w as u64, t)),
            w,
            t,
        );
        check(
            &format!("bbp big40 w{w} t{t}"),
            Bbp::<Big<40>>::new(<Big<40>>::decay(64 * w as u64, t)),
            w,
            t,
        );
    }
    // The members the pick network's family adds (`series_net`): a p of some size under its q,
    // whose bits come off the tail bound and go into the shift's aim, and terms of alternating
    // sign.
    use crate::tuning::tuner::sections::series_net::{Alt, Num};
    for shape in [(12, 30, 200), (40, 400, 64), (40, 20, 2560), (30, 6, 0)] {
        hyper::<Num<Geo<32>, 8>>(shape);
        hyper::<Num<Geo<56>, 40>>(shape);
        hyper::<Alt<Geo<32>>>(shape);
        hyper::<Alt<Fact>>(shape);
    }
    for shape in [(12, 10, 200), (40, 60, 64), (40, 20, 2560), (30, 6, 0)] {
        hyper::<Num<Den<32>, 24>>(shape);
        hyper::<Alt<Den<32>>>(shape);
    }
    for (w, t) in [(12, 30), (40, 60), (60, 100)] {
        type P8 = Num<Den<32>, 8>;
        type P40 = Num<Big<56>, 40>;
        check(
            &format!("engel den32-p8 w{w} t{t}"),
            Engel::<P8>::new(P8::decay(64 * w as u64, t)),
            w,
            t,
        );
        check(
            &format!("bbp big56-p40 w{w} t{t}"),
            Bbp::<P40>::new(P40::decay(64 * w as u64, t)),
            w,
            t,
        );
        check(
            &format!("bbp odd-alt w{w} t{t}"),
            Bbp::<Alt<Odd>>::new(<Alt<Odd>>::decay(64 * w as u64, t)),
            w,
            t,
        );
    }
}

// The rule every table is measured by (`tuner/tables.rs`), on made-up timings: an index is the
// table's while the decision costs more than the share of the call, and takes the fastest
// algorithm timed there; the pick before stays within the tie band; a pick of one cell between
// two of another is dropped; the row ends at the first index within the share; and a larger
// share ends it sooner, from the same timings.
#[cfg(feature = "tune")]
#[test]
fn test_table_rule_on_made_up_timings() {
    use crate::tuning::tuner::tables::{assemble, row, rows_at, Cell, Row, SHARE};
    let cell =
        |size: u32, ns: &[(u32, f64)], decide: f64| Cell::one(size, ns.to_vec(), Some(decide));
    // A decision of 50 ns. Algorithm 0 is the faster to 4 terms, 1 from 6; at 5 they are within
    // 2% of each other. The call passes 1000 ns (20 decisions) at 9.
    let cells = vec![
        cell(1, &[(0, 100.0), (1, 180.0)], 50.0),
        cell(2, &[(0, 200.0), (1, 260.0)], 50.0),
        cell(4, &[(0, 400.0), (1, 420.0)], 50.0),
        cell(5, &[(0, 505.0), (1, 500.0)], 50.0),
        cell(6, &[(0, 640.0), (1, 560.0)], 50.0),
        cell(8, &[(0, 900.0), (1, 760.0)], 50.0),
        cell(9, &[(0, 1100.0), (1, 1001.0)], 50.0),
        cell(12, &[(0, 1500.0), (1, 1300.0)], 50.0),
    ];
    assert_eq!(SHARE, 0.05);
    assert_eq!(
        row(&cells, Some(9), 0.03, SHARE),
        [(1, 0), (6, 1), (9, 9)],
        "0 holds at 5 within the tie band, and 9 is the equations'"
    );
    assert_eq!(
        row(&cells, Some(9), 0.0, SHARE),
        [(1, 0), (5, 1), (9, 9)],
        "with no tie band the faster at 5 takes it"
    );
    // At a share of 10% the call only has to pass 500 ns, which the cell at 5 misses by a hair
    // (500 is the fastest there, and 50 / 500 is the share exactly: within it).
    assert_eq!(row(&cells, Some(9), 0.03, 0.10), [(1, 0), (5, 9)]);
    assert_eq!(
        row(&cells, Some(9), 0.03, 0.60),
        [(1, 9)],
        "a decision under the share from the first index: the row is the equations'"
    );
    // A table with no equations (it decides at every size) reads every cell.
    assert_eq!(row(&cells, None, 0.03, SHARE), [(1, 0), (6, 1)]);
    // A pick that lasts one cell between two of another is dropped.
    let blip = vec![
        cell(1, &[(0, 100.0), (1, 150.0)], 50.0),
        cell(2, &[(0, 300.0), (1, 200.0)], 50.0),
        cell(3, &[(0, 300.0), (1, 450.0)], 50.0),
        cell(4, &[(0, 400.0), (1, 600.0)], 50.0),
    ];
    assert_eq!(row(&blip, Some(9), 0.03, SHARE), [(1, 0)]);
    // An index nothing can run at, or with no decision to read, never ends a row on its own.
    let bare = vec![
        Cell::one(1, vec![(0, 10.0)], None),
        Cell::one(2, vec![(0, 1e6)], None),
    ];
    assert_eq!(row(&bare, Some(9), 0.03, SHARE), [(1, 0)]);
    assert!(!bare[1].past(SHARE) && cells[6].past(SHARE) && !cells[5].past(SHARE));
    // A cell's pick and its cost, the time under it over the fastest algorithm's: 1 where one
    // call was timed.
    assert_eq!(cells[0].fastest(), Some((0, 1.0)));
    assert_eq!((cells[0].cost(1), cells[0].cost(7)), (Some(1.8), None));
    assert_eq!(cells[0].share(), Some(0.5));
    // An index that stands for several kinds of call times one of each, and its pick is the one
    // that costs them least together: here 0, at 1.0 and 1.2 of the two calls' own bests, where
    // 1 is at 1.5 and 1.0. The decision's share is the largest among them, so the index is the
    // equations' only when it is within the share of every call.
    use crate::tuning::tuner::tables::Timed;
    let call = |ns: &[(u32, f64)], decide: f64| Timed {
        ns: ns.to_vec(),
        decide: Some(decide),
        note: Vec::new(),
    };
    let two = Cell {
        size: 3,
        of: vec![
            call(&[(0, 100.0), (1, 150.0)], 50.0),
            call(&[(0, 240.0), (1, 200.0)], 50.0),
        ],
        least: 1.0,
    };
    assert_eq!(two.fastest().map(|f| f.0), Some(0));
    assert!(
        (two.cost(0).unwrap() - 1.1).abs() < 1e-12 && (two.cost(1).unwrap() - 1.25).abs() < 1e-12
    );
    assert_eq!(two.share(), Some(0.5));
    assert!(
        !two.past(0.3) && two.past(0.5),
        "the first call's decision is half of it, the second's a quarter"
    );
    // A pick one of the calls can't run leaves that call to the equations: their pick taken as
    // its fastest, and the decision paid. Here 1 still costs least (1.0 and 1.1 against 1.67
    // and 1.0).
    let part = Cell {
        size: 3,
        of: vec![
            call(&[(0, 100.0), (1, 60.0)], 10.0),
            call(&[(0, 100.0)], 10.0),
        ],
        least: 1.0,
    };
    assert_eq!(part.fastest().map(|f| f.0), Some(1));
    assert!(
        (part.cost(1).unwrap() - 1.05).abs() < 1e-12
            && (part.cost(0).unwrap() - (100.0 / 60.0 + 1.0) / 2.0).abs() < 1e-12
    );
    assert!(
        !Cell::one(1, vec![(0, 10.0)], None).bare()
            && Cell {
                size: 1,
                of: Vec::new(),
                least: 1.0
            }
            .bare()
            && Cell::one(1, Vec::new(), Some(5.0)).bare()
    );
    // Reading the equations is a pick of an index too, at its own cost: the decision paid on
    // every call. With one call the fastest algorithm always costs less (1 against 1 + its
    // share). Where an index stands for calls that no one algorithm serves, it costs least:
    // here either algorithm is 3x off for one call (a cost of 2), and the decision is a fifth
    // of each (1.2), so the index is the equations', and the row goes on to the next.
    let split = |size: u32| Cell {
        size,
        of: vec![
            call(&[(0, 100.0), (1, 300.0)], 20.0),
            call(&[(0, 300.0), (1, 100.0)], 20.0),
        ],
        least: 1.0,
    };
    assert!(
        (split(1).read().unwrap() - 1.2).abs() < 1e-12
            && (split(1).cost(0).unwrap() - 2.0).abs() < 1e-12
    );
    assert_eq!(cells[0].read(), Some(1.5));
    let mixed = vec![
        cell(1, &[(0, 100.0), (1, 180.0)], 50.0),
        split(2),
        split(3),
        cell(4, &[(0, 400.0), (1, 300.0)], 50.0),
        cell(40, &[(0, 4000.0), (1, 3000.0)], 50.0),
    ];
    assert_eq!(
        row(&mixed, Some(9), 0.03, SHARE),
        [(1, 0), (2, 9), (4, 1), (40, 9)]
    );
    // Such a row doesn't end at its first index, though it may start as the equations'.
    let starts = Row {
        key: 0,
        sizes: vec![2, 3, 4],
        points: row(&mixed[1..4], Some(9), 0.03, SHARE),
        cells: mixed[1..4].to_vec(),
    };
    assert_eq!(starts.points, [(2, 9), (4, 1)]);
    assert!(!starts.all_equations(Some(9)));
    let ends = Row {
        key: 0,
        sizes: vec![40],
        points: row(&mixed[4..], Some(9), 0.03, SHARE),
        cells: mixed[4..].to_vec(),
    };
    assert!(ends.points == [(40, 9)] && ends.all_equations(Some(9)));
    // A step of a coarse grid stands for calls shorter than the one timed: the rule is read at
    // the shortest. At 12 terms timed for a step from 10, the call that counts is 10 / 12 of it.
    let step = Cell {
        least: 10.0 / 12.0,
        ..cell(10, &[(0, 1100.0)], 50.0)
    };
    assert!(
        cell(10, &[(0, 1100.0)], 50.0).past(SHARE)
            && !step.past(SHARE)
            && (step.share().unwrap() - 50.0 / (1100.0 * 10.0 / 12.0)).abs() < 1e-12
    );
    // Rows into a table: a row that repeats the one before it is left out where the keys are of
    // one family, and the same rows at a larger share are a smaller table.
    let rows: Vec<Row> = [16u32, 17, 32]
        .iter()
        .map(|&key| Row {
            key,
            sizes: vec![1, 2, 4, 5, 6, 8, 9, 12],
            points: row(&cells, Some(9), 0.03, SHARE),
            cells: cells.clone(),
        })
        .collect();
    let family = |a: u32, b: u32| a / 16 == b / 16;
    assert_eq!(
        assemble(&rows, family),
        [16, 1, 0, 16, 6, 1, 16, 9, 9, 32, 1, 0, 32, 6, 1, 32, 9, 9]
    );
    assert_eq!(
        assemble(&rows_at(&rows, Some(9), 0.03, 0.10), family),
        [16, 1, 0, 16, 5, 9, 32, 1, 0, 32, 5, 9]
    );
    // A row whose grid ended inside the table hands what is past the grid to the equations.
    let short = vec![Row {
        key: 1,
        sizes: vec![1, 2],
        points: vec![],
        cells: cells[..2].to_vec(),
    }];
    assert_eq!(
        assemble(&rows_at(&short, Some(9), 0.03, SHARE), family),
        [1, 1, 0, 1, 3, 9]
    );
}

// The rule is system-wide: the schema's table knobs are exactly the tables of the dispatchers
// that read fitted equations (`dispatch::TABLES`), each measured by `tables::measure` and
// checked by `cargo tune dispatch`; and no knob is derived from the fits any more.
#[cfg(feature = "tune")]
#[test]
fn test_every_table_is_a_dispatchers() {
    use crate::tuning::tuner::dispatch::TABLES;
    let flat = resolve::flat(tuning::schema());
    let tables: Vec<&str> = flat
        .iter()
        .filter(|f| f.knob.kind == Kind::Table)
        .map(|f| f.path.as_str())
        .collect();
    let mut listed: Vec<&str> = TABLES.iter().map(|t| t.1).collect();
    listed.sort_unstable();
    let mut found = tables.clone();
    found.sort_unstable();
    assert_eq!(
        found, listed,
        "a table knob and a dispatcher's table are the same thing"
    );
    for f in &flat {
        assert_eq!(
            matches!(f.knob.ty, Ty::Table { .. }),
            f.knob.kind == Kind::Table,
            "{}",
            f.path
        );
        assert_eq!(
            matches!(f.knob.ty, Ty::Net { .. }),
            f.knob.kind == Kind::Net,
            "{}",
            f.path
        );
    }
}

// Every class of the small-series table that a series can have is measured on a synthetic
// series of that class: the algorithms that can sum it (binary splitting always, rect with an x
// of two limbs or more) and the decision.
#[cfg(feature = "tune")]
#[test]
fn test_series_table_cells_are_of_their_class() {
    use crate::tuning::tuner::sections::series::{member_cell, member_kind, MEMBERS};
    use crate::utils::series::SMALL_KINDS;
    let (mut seen, mut kinds) = (0, vec![0usize; SMALL_KINDS]);
    for member in 0..MEMBERS {
        // A member is a width of x (ten of them, the first two BBP and Engel), q's bits (four)
        // and an r past 1 or not.
        let (rc, width) = (member % 2, member / 2 / 4);
        for (len, n) in [(1usize, 1u64), (20, 30), (300, 5)] {
            let mut probes = Vec::new();
            let plan = member_cell(member, len, n, &mut probes);
            assert_eq!(
                plan.is_some(),
                !(width < 2 && rc == 1),
                "member {member} at {len} limbs, {n} terms"
            );
            let Some(plan) = plan else { continue };
            assert!(
                plan.decide && !plan.harness && plan.picks.contains(&2) && plan.picks.contains(&0),
                "member {member}: {plan:?}"
            );
            assert_eq!(
                plan.picks.contains(&1),
                width >= 5,
                "member {member}: rect needs an x of two limbs"
            );
            assert_eq!(probes.len(), plan.picks.len() + 1);
            // Its series' numbers and two ratios are kept with it, for the dump.
            assert_eq!(plan.note.len(), 15);
            // Each probe runs: the algorithms forced over the explicit range, and the decision.
            for p in probes.iter_mut() {
                (p.run)();
            }
            seen += 1;
        }
        if !(width < 2 && rc == 1) {
            kinds[member_kind(member)] += 1;
        }
    }
    assert_eq!(seen, 3 * 72);
    // Every kind of the table is timed on a spread of members: BBP and Engel on their four
    // sizes of q, Hyper on eight a width of x (two widths to a limb and at 3-16 limbs, one else).
    assert_eq!(kinds, [4, 4, 8, 16, 8, 16, 8, 8]);
}

// Which cores the tuner pins itself to on Linux, from each CPU's sysfs rating: the ones within
// 15% of the best, and nothing at all on a uniform machine.
#[cfg(feature = "tune")]
#[test]
fn test_fastest_cores_from_ratings() {
    use crate::tuning::tuner::measure::fastest_of;
    let rate = |r: &[u64]| -> Vec<(usize, u64)> { r.iter().cloned().enumerate().collect() };
    assert_eq!(fastest_of(&[]), None);
    assert_eq!(fastest_of(&rate(&[3_600_000; 8])), None, "a uniform CPU");
    // A hybrid Intel CPU: eight performance threads, two of them favored, and four efficiency cores.
    let intel = rate(&[
        5_300_000, 5_300_000, 5_100_000, 5_100_000, 5_100_000, 5_100_000, 5_100_000, 5_100_000,
        3_900_000, 3_900_000, 3_900_000, 3_900_000,
    ]);
    assert_eq!(fastest_of(&intel), Some((0..8).collect()));
    // ARM capacities: one prime core, three big, four little.
    assert_eq!(
        fastest_of(&rate(&[250, 250, 250, 250, 800, 800, 800, 1024])),
        Some(vec![7])
    );
    assert_eq!(fastest_of(&rate(&[1024, 1024, 512, 512])), Some(vec![0, 1]));
    // Ratings a few percent apart are one kind of core.
    assert_eq!(
        fastest_of(&rate(&[4_000_000, 3_900_000, 3_800_000, 3_700_000])),
        None
    );
}

// The end-to-end gate's verdict, on made-up rounds (ln of time after over time before): values
// that change nothing are never dropped; a section is dropped when its mean is past the tie band
// with an interval that excludes 1, or when an exact output differs; one slow item among
// unchanged ones is listed, not a reason to drop. And which workloads each section's gate holds.
#[cfg(feature = "tune")]
#[test]
fn test_check_gate_verdicts() {
    use crate::tuning::tuner::check::{exact, in_gate, verdict, Rounds};
    let item = |name: &str, logs: &[f64], same: bool| Rounds {
        section: "mul",
        name: name.to_string(),
        logs: logs.to_vec(),
        same,
    };
    let noise = [0.004, -0.003, 0.001, -0.002, 0.0, 0.002, -0.002];
    let unchanged = vec![
        item("mul_dyn 30x30", &noise, true),
        item("sqr_dyn 60", &noise.map(|x| -x), true),
    ];
    for eps in [0.0, 0.005, 0.03] {
        let v = verdict(&unchanged, eps);
        assert!(
            !v.dropped && v.slower.is_empty() && v.differ.is_empty(),
            "eps {eps}: {v:?}"
        );
    }

    // 5% slower on every round.
    let slow = [0.050, 0.047, 0.052, 0.049, 0.051];
    let v = verdict(&[item("mul_dyn 30x30", &slow, true)], 0.01);
    assert!(
        v.dropped && v.slower.len() == 1 && (v.all.ratio - 1.051).abs() < 0.002 && v.all.lo > 1.04,
        "{v:?}"
    );
    assert!(
        !verdict(&[item("mul_dyn 30x30", &slow, true)], 0.10).dropped,
        "inside a 10% tie band"
    );
    // Slower on average, but the rounds disagree too much to say so.
    let noisy = [0.20, -0.15, 0.18, -0.12, 0.10];
    let v = verdict(&[item("mul_dyn 30x30", &noisy, true)], 0.01);
    assert!(v.all.ratio > 1.01 && v.all.lo < 1.0 && !v.dropped, "{v:?}");
    // One item 5% slower among nine unchanged: the mean stays inside the band.
    let mut mixed: Vec<Rounds> = (0..9)
        .map(|i| item(&format!("sqr_dyn {i}"), &noise[..5], true))
        .collect();
    mixed.push(item("mul_dyn 400x400", &slow, true));
    let v = verdict(&mixed, 0.01);
    assert!(
        !v.dropped && v.slower.len() == 1 && v.slower[0].name == "mul_dyn 400x400",
        "{v:?}"
    );

    // An exact output that differs is a correctness failure, whatever the times say; an entry
    // specified only to within its error may differ with the algorithm chosen.
    let v = verdict(&[item("div_rem_dyn 200/100", &noise, false)], 0.03);
    assert!(v.dropped && v.differ == ["div_rem_dyn 200/100"], "{v:?}");
    assert!(!verdict(&[item("hi_mul_dyn 300", &noise, false)], 0.03).dropped);
    for name in [
        "mul_dyn 30x30",
        "mul_static<2048> 64x64",
        "sqr_dyn 60",
        "sqr_static<8192> 60",
        "sqr_mod_bnm1_dyn 300",
        "div_dyn 120/60",
        "div_rem_static<2048> 200/100",
        "sqrt_dyn 16",
        "sqrt_static<4096> 16",
        "sqrt_only_dyn 16",
        "sqrt_only_static<4096> 16",
    ] {
        assert!(exact(name), "{name}");
    }
    for name in [
        "hi_mul_dyn 30",
        "hi_sqr_dyn 30",
        "mid_mul_dyn 100",
        "rcp_dyn 100",
        "sqrt_approx_dyn 16",
        "sqrt_approx_static<4096> 16",
        "exp_dyn 8",
        "ln2_static<1100> 1030",
    ] {
        assert!(!exact(name), "{name}");
    }
    assert!(verdict(&[], 0.01).items == 0 && !verdict(&[], 0.01).dropped);

    // A section's gate: the workloads that read its knobs, directly or through a section built on it.
    let s = crate::tuning::schema();
    for sec in ["mul", "div", "divgrid", "sqrt", "series", "consts", "trans"] {
        assert!(in_gate(s, "mul", sec), "everything is built on mul: {sec}");
    }
    // The NTT's tuning is under mul, so its gate holds every item, its own among them; its own
    // items call the NTT's entries, which no other section's knob reaches.
    for sec in [
        "ntt", "mul", "batch", "div", "divgrid", "sqrt", "series", "consts", "trans",
    ] {
        assert!(
            in_gate(s, "ntt", sec),
            "everything is built on the NTT's tuning: {sec}"
        );
    }
    assert!(!in_gate(s, "mul", "ntt") && !in_gate(s, "batch", "ntt"));
    assert!(
        in_gate(s, "div", "divgrid")
            && in_gate(s, "div", "sqrt")
            && in_gate(s, "div", "trans")
            && !in_gate(s, "div", "mul")
    );
    assert!(
        in_gate(s, "bin_split", "series")
            && in_gate(s, "bin_split", "consts")
            && in_gate(s, "bin_split", "trans")
            && !in_gate(s, "bin_split", "sqrt")
    );
    assert!(in_gate(s, "ln", "trans") && !in_gate(s, "ln", "consts") && !in_gate(s, "ln", "sqrt"));
    // The series' own items are series evaluations, which no transcendental knob reaches; the
    // series section's gate holds them and everything built on it.
    assert!(!in_gate(s, "ln", "series") && !in_gate(s, "exp", "series"));
    assert!(
        in_gate(s, "series", "series")
            && in_gate(s, "series", "trans")
            && in_gate(s, "series", "consts")
            && !in_gate(s, "series", "sqrt")
    );
    // Every registered tuner section must hit at least one gate workload (including standalone NN
    // sections like `batch_pick`, `div_pick`, `rect_len`, and `fft`).
    for sec in crate::tuning::tuner::sections::sections() {
        let hits = crate::tuning::tuner::check::ITEM_SECTIONS
            .iter()
            .filter(|(item_sec, _)| in_gate(s, sec.name, item_sec))
            .count();
        assert!(
            hits > 0,
            "tuner section `{}` has 0 gate workloads",
            sec.name
        );
    }
    assert!(in_gate(s, "fft", "fft") && in_gate(s, "fft", "mul") && !in_gate(s, "mul", "fft"));
    // BUG-TUNING-12: regression gate `after` coverage for static mul/mid picks, bnm1_pick, rect_len.
    assert!(in_gate(s, "mul_static_pick", "div") && in_gate(s, "mid_static_pick", "div"));
    assert!(in_gate(s, "bnm1_pick", "sqrt"));
    assert!(
        in_gate(s, "rect_len", "series")
            && in_gate(s, "rect_len", "consts")
            && in_gate(s, "rect_len", "trans")
    );
}

#[test]
fn test_meta_features_validation() {
    assert_eq!(resolve::build_features(false, 0), "cpu,exact");
    assert_eq!(resolve::build_features(true, 0), "gpu,exact");
    assert_eq!(resolve::build_features(false, 120), "cpu,verify-120");
    assert_eq!(resolve::build_features(true, 200), "gpu,verify-200");

    let plain = file::parse("[meta]\nformat = 1\n").unwrap();
    assert!(resolve::layer_features_ok(&plain, "cpu,exact").is_ok());

    let matching = file::parse("[meta]\nformat = 1\nfeatures = \"gpu,verify-120\"\n").unwrap();
    assert!(resolve::layer_features_ok(&matching, "gpu,verify-120").is_ok());
    let err = resolve::layer_features_ok(&matching, "cpu,exact").unwrap_err();
    assert!(
        err.contains("gpu,verify-120") && err.contains("cpu,exact"),
        "{err}"
    );
}

#[cfg(feature = "tune")]
#[test]
fn test_tuner_output_resolves() {
    use crate::tuning::tuner::out::{merge_into, section, Tuned};
    let path =
        std::env::temp_dir().join(format!("bigbits-tuning-test-{}.toml", std::process::id()));
    let _ = std::fs::remove_file(&path);
    // The values the file will be resolved over (the defaults), which its upstream hash records.
    let target = Target {
        arch: std::env::consts::ARCH,
        os: std::env::consts::OS,
    };
    let values = resolve::resolve(tuning::schema(), &[], &target)
        .unwrap()
        .values;
    let mul = tuning::schema().iter().find(|s| s.name == "mul").unwrap();
    let tuned = vec![Tuned {
        key: "karatsuba_sqr",
        value: Value::Int(68),
        evidence: "sweep: test".into(),
    }];
    merge_into(&path, section(mul, &tuned, "quick", &values), 8).unwrap();
    let f = file::parse(&std::fs::read_to_string(&path).unwrap()).unwrap();
    std::fs::remove_file(&path).unwrap();
    assert_eq!(f.sections[0].name, "meta");
    let r = resolve::resolve(
        tuning::schema(),
        &[Layer {
            name: "test",
            file: &f,
        }],
        &target,
    )
    .unwrap();
    assert!(r.warnings.is_empty(), "{:?}", r.warnings);
    let i = tuning::index("mul.karatsuba_sqr").unwrap();
    assert_eq!(r.values[i], Value::Int(68));
    assert_eq!(
        f.section("mul")
            .unwrap()
            .get("karatsuba_sqr")
            .unwrap()
            .comment
            .as_deref(),
        Some("sweep: test")
    );
}

#[cfg(feature = "tune")]
#[test]
fn test_net_trainer_learns_repeats_and_folds() {
    use crate::tuning::tuner::net::{
        copy, council, picks, split, Mlp, Rng, Samples, COUNCIL, HIDDEN,
    };
    // Algorithm 0 is the faster where the first input is the greater, by half again; a third
    // input never varies.
    let mut rng = Rng::new(7);
    let mut unit = || (rng.next() >> 40) as f32 / (1u64 << 24) as f32;
    let mut s = Samples::new(3, 2);
    let mut truth = Vec::new();
    for _ in 0..120 {
        let (a, b) = (8.0 * unit(), 8.0 * unit());
        truth.push((a < b) as usize);
        s.push_times(
            &[a, b, 5.0],
            if a >= b {
                &[100.0, 150.0]
            } else {
                &[150.0, 100.0]
            },
        );
    }
    let net = Mlp::train(&s, 3);
    // The same samples and seed: the same weights.
    assert_eq!(net.weights(4), Mlp::train(&s, 3).weights(4));
    let z = net.logits(&s.x);
    let right = picks(&z, &s.can, 2)
        .iter()
        .zip(&truth)
        .filter(|(a, b)| a == b)
        .count();
    assert!(right >= 112, "{right} of 120");
    // The input that never varied has no weight ...
    assert_eq!(net.flat, vec![2]);
    let w = net.weights(4);
    assert!(w[2 * HIDDEN..3 * HIDDEN].iter().all(|&v| v == 0.0));
    // ... and the flat weights are the network on the inputs as they are: the first layer a row
    // an input, its biases, the second a row a hidden unit padded to four logits, its biases.
    assert_eq!(w.len(), 3 * HIDDEN + HIDDEN + 4 * HIDDEN + 4);
    let (w1, rest) = w.split_at(3 * HIDDEN);
    let (b1, rest) = rest.split_at(HIDDEN);
    let (w2, b2) = rest.split_at(4 * HIDDEN);
    assert!(
        (0..HIDDEN).all(|h| w2[4 * h + 2] == 0.0 && w2[4 * h + 3] == 0.0) && b2[2..] == [0.0, 0.0]
    );
    for (x, z) in s.x.chunks(3).zip(z.chunks(2)).take(20) {
        let hid: Vec<f32> = (0..HIDDEN)
            .map(|h| (b1[h] + (0..3).map(|i| w1[i * HIDDEN + h] * x[i]).sum::<f32>()).max(0.0))
            .collect();
        for k in 0..2 {
            let out = b2[k] + (0..HIDDEN).map(|h| w2[4 * h + k] * hid[h]).sum::<f32>();
            assert!(
                (out - z[k]).abs() <= 2e-3 * (1.0 + z[k].abs()),
                "{out} against {}",
                z[k]
            );
        }
    }
    // The run-time kernel on those weights gives the trainer's logits and its picks.
    for (x, z) in s.x.chunks(3).zip(z.chunks(2)).take(200) {
        let x: [f32; 3] = x.try_into().unwrap();
        let out = crate::utils::net::logits::<3, HIDDEN, 4>(&w, &x);
        for k in 0..2 {
            assert!(
                (out[k] - z[k]).abs() <= 2e-3 * (1.0 + z[k].abs()),
                "{} against {}",
                out[k],
                z[k]
            );
        }
        if (z[0] - z[1]).abs() > 1e-2 {
            assert_eq!(
                crate::utils::net::pick::<3, HIDDEN, 4, 2>(&w, &x, [true, true]),
                (z[1] > z[0]) as usize
            );
        }
    }
    // An algorithm that can't run is never the pick.
    assert_eq!(picks(&[9.0, 1.0], &[false, true], 2), vec![1]);
    // A council's members differ, agree far from the boundary, and a copy picks as their vote does there.
    let members = council(&s, 0);
    assert_eq!(members.len(), COUNCIL);
    assert_ne!(members[0].weights(4), members[1].weights(4));
    let (far, can) = ([7.0f32, 1.0, 5.0, 1.0, 7.0, 5.0], [true; 4]);
    assert_eq!(split(&members, &far, &can), vec![false, false]);
    assert_eq!(
        picks(&copy(&members, &s.x, &s.can, 100).logits(&far), &can, 2),
        vec![0, 1]
    );
}

#[cfg(feature = "tune")]
#[test]
fn test_net_trainer_hidden_sizes_convergence_and_determinism() {
    use crate::tuning::tuner::net::{
        copy_hidden, council_hidden, lost_by, picks, split_and_vote, split_by, vote, Mlp, Rng,
        Samples,
    };
    // Build a deterministic nonlinear multi-class dataset with correlated features (like real
    // dispatcher shape features), an eligibility mask, and a flat feature, exercising H = 24,
    // H = 32 (specialized 4x8 kernels), and H = 12 (generic fallback).
    let make_data = |seed: u64, n: usize, f: usize, k: usize| -> (Samples, Vec<f64>) {
        let mut rng = Rng::new(seed);
        let mut unit = || (rng.next() >> 40) as f32 / (1u64 << 24) as f32;
        let mut s = Samples::new(f, k);
        let mut all_ns = Vec::with_capacity(n * k);
        for i in 0..n {
            let a = 4.0 * unit() - 2.0;
            let b = 4.0 * unit() - 2.0;
            let d = 2.0 * unit() - 1.0;
            let mut x = vec![0.0f32; f];
            for c in 0..f {
                x[c] = if c == f - 1 {
                    3.25 // flat feature
                } else {
                    match c % 6 {
                        0 => a,
                        1 => b,
                        2 => d,
                        3 => a + b,
                        4 => a - b,
                        _ => 0.5 * (a * a + b * b),
                    }
                };
            }
            let r2 = a * a + b * b;
            let mut ns = vec![0.0f64; k];
            for c in 0..k {
                // Masked algorithm 0 on every 5th sample where a < 0.
                if c == 0 && i % 5 == 0 && a < 0.0 {
                    ns[c] = f64::NAN;
                    continue;
                }
                let score = match c {
                    0 => r2 as f64,
                    1 => ((a - 1.2).powi(2) + (b + 0.6).powi(2)) as f64,
                    2 => ((a + 1.0).powi(2) + (b - 1.1).powi(2)) as f64,
                    _ => ((a - b).powi(2) + 0.4 * d.abs()) as f64,
                };
                ns[c] = 100.0 * (1.0 + 0.5 * score);
            }
            s.push_times(&x, &ns);
            all_ns.extend_from_slice(&ns);
        }
        (s, all_ns)
    };

    for (f, h, k, check_copy) in [
        (10usize, 24usize, 4usize, true),
        (15, 32, 4, true),
        (6, 12, 3, false),
    ] {
        let (train, _) = make_data(42 + h as u64, 80, f, k);
        let (val, val_ns) = make_data(999 + h as u64, 120, f, k);

        // Determinism: identical seed + samples yield bit-identical weights.
        let m1 = Mlp::train_hidden(&train, 7, h);
        let m2 = Mlp::train_hidden(&train, 7, h);
        assert_eq!(m1.weights(k), m2.weights(k), "h={h} nondeterministic");
        assert_eq!(m1.flat, vec![f - 1], "h={h} flat feature");
        assert!(m1.loss.is_finite() && m1.loss >= 0.0);

        // Convergence: single model achieves low time loss on held-out shapes.
        let z = m1.logits(&val.x);
        let (mean_loss, _, total_loss) = lost_by(&picks(&z, &val.can, k), &val_ns, k);
        assert!(
            mean_loss < 0.04 && total_loss < 0.04,
            "h={h} poor convergence: mean={mean_loss:.4}, total={total_loss:.4}"
        );

        if check_copy {
            // Council + split_and_vote exact parity with (split_by, vote).
            let members = council_hidden(&train, 10, h);
            let (sp_fused, vt_fused) = split_and_vote(&members, &val.x, &val.can, 0);
            let sp_ref = split_by(&members, &val.x, &val.can, 0);
            let vt_ref = vote(&members, &val.x, &val.can);
            assert_eq!(sp_fused, sp_ref, "h={h} split_and_vote split mismatch");
            for (a, b) in vt_fused.iter().zip(&vt_ref) {
                assert!(
                    (a - b).abs() <= 1e-5,
                    "h={h} split_and_vote vote mismatch: {a} vs {b}"
                );
            }

            // Student distillation (`copy_hidden`) with staged restart pruning:
            // deterministic and matches council vote quality closely on held-out data.
            let vote_loss = lost_by(&picks(&vt_ref, &val.can, k), &val_ns, k).0;
            let cp1 = copy_hidden(&members, &train.x, &train.can, 100, h);
            let cp2 = copy_hidden(&members, &train.x, &train.can, 100, h);
            assert_eq!(
                cp1.weights(k),
                cp2.weights(k),
                "h={h} copy_hidden nondeterministic"
            );
            let cp_loss = lost_by(&picks(&cp1.logits(&val.x), &val.can, k), &val_ns, k).0;
            assert!(
                cp_loss <= vote_loss + 0.015,
                "h={h} copy_hidden degraded quality: copy={cp_loss:.4} vs vote={vote_loss:.4}"
            );
        }
    }
}

#[cfg(feature = "tune")]
#[test]
#[ignore = "reproducible wall-clock timing probe for OPT-TUNING-06 (run in --release)"]
fn bench_opt_tuning_06_net_training() {
    use crate::tuning::tuner::net::{
        copy_hidden, council_hidden, lost_by, picks, split_by, vote, Rng, Samples,
    };
    use std::time::Instant;

    let (f, h, k) = (15usize, 32usize, 4usize);
    let make = |seed: u64, n: usize| -> (Samples, Vec<f64>) {
        let mut rng = Rng::new(seed);
        let mut unit = || (rng.next() >> 40) as f32 / (1u64 << 24) as f32;
        let mut s = Samples::new(f, k);
        let mut ns_all = Vec::with_capacity(n * k);
        for i in 0..n {
            let a = 4.0 * unit() - 2.0;
            let b = 4.0 * unit() - 2.0;
            let c0 = 2.0 * unit() - 1.0;
            let c1 = 2.0 * unit() - 1.0;
            let x = [
                a,
                b,
                c0,
                c1,
                a + b,
                a - b,
                a * a,
                b * b,
                a * b,
                c0.abs(),
                c1.abs(),
                (a + c0).abs(),
                (b - c1).abs(),
                0.5 * (a * a + b * b),
                1.0,
            ];
            let mut ns = [0.0f64; 4];
            for c in 0..k {
                if c == 0 && i % 7 == 0 {
                    ns[c] = f64::NAN;
                    continue;
                }
                let d = match c {
                    0 => a * a + b * b + 0.2 * c0,
                    1 => (a - 1.1).powi(2) + (b + 0.7).powi(2) - 0.15 * c1,
                    2 => (a + 1.0).powi(2) + (b - 1.0).powi(2) + 0.1 * a * b,
                    _ => (a - b).powi(2) + 0.25 * (c0 + c1).abs(),
                };
                ns[c] = 100.0 * (1.0 + 0.4 * d.max(0.0) as f64);
            }
            s.push_times(&x, &ns);
            ns_all.extend_from_slice(&ns);
        }
        (s, ns_all)
    };

    let (train, _) = make(1, 600);
    let (pool, _) = make(2, 6000);
    let (val, val_ns) = make(3, 1000);

    let t0 = Instant::now();
    let members = council_hidden(&train, 0, h);
    let council_s = t0.elapsed().as_secs_f64();

    let t1 = Instant::now();
    let _sp = split_by(&members, &pool.x, &pool.can, 0);
    let _vt = vote(&members, &pool.x, &pool.can);
    let infer_s = t1.elapsed().as_secs_f64();

    let t2 = Instant::now();
    let copied = copy_hidden(&members, &pool.x, &pool.can, 100, h);
    let copy_s = t2.elapsed().as_secs_f64();

    let vote_l = lost_by(
        &picks(&vote(&members, &val.x, &val.can), &val.can, k),
        &val_ns,
        k,
    );
    let copy_l = lost_by(&picks(&copied.logits(&val.x), &val.can, k), &val_ns, k);
    println!(
        "OPT-TUNING-06 probe: council={council_s:.3}s infer={infer_s:.3}s copy={copy_s:.3}s total={:.3}s | vote_loss={:.3}% copy_loss={:.3}%",
        council_s + infer_s + copy_s,
        100.0 * vote_l.0,
        100.0 * copy_l.0
    );
    assert!(copy_l.0 < 0.02, "copy loss regressed: {:.4}", copy_l.0);
}

// --- The file format ---

const SAMPLE: &str = "# BigBits tuning file.\n# Second line.\n[meta]\nformat = 1\ncpu = \"Apple M1\"\n\n\
[sqrt]\nversion = 1\nderive = 2\nscale = 0.41        # fit: 9 shapes\nbig = 1_000_000\nneg = -3\n\
ext = inf\nflag = true\nexp = 1.5e-3\nstage = [1, 0,\n  12, 1]   # derived (table)\nsteps = [1, 5, 8, 10.5]\n";

#[test]
fn test_file_parses_the_format() {
    let f = file::parse(SAMPLE).unwrap();
    assert_eq!(f.header, vec!["BigBits tuning file.", "Second line."]);
    let meta = f.section("meta").unwrap();
    assert_eq!(meta.get("format").unwrap().value, Raw::Int(1));
    assert_eq!(meta.get("cpu").unwrap().value, Raw::Str("Apple M1".into()));
    let s = f.section("sqrt").unwrap();
    assert_eq!(s.get("scale").unwrap().value, Raw::Float(0.41));
    assert_eq!(
        s.get("scale").unwrap().comment.as_deref(),
        Some("fit: 9 shapes")
    );
    assert_eq!(s.get("big").unwrap().value, Raw::Int(1_000_000));
    assert_eq!(s.get("neg").unwrap().value, Raw::Int(-3));
    assert_eq!(s.get("ext").unwrap().value, Raw::Float(f64::INFINITY));
    assert_eq!(s.get("flag").unwrap().value, Raw::Bool(true));
    assert_eq!(s.get("exp").unwrap().value, Raw::Float(1.5e-3));
    let stage = s.get("stage").unwrap();
    assert_eq!(
        stage.value,
        Raw::Array(vec![Num::Int(1), Num::Int(0), Num::Int(12), Num::Int(1)])
    );
    assert_eq!(stage.comment.as_deref(), Some("derived (table)"));
    assert_eq!(
        s.get("steps").unwrap().value,
        Raw::Array(vec![
            Num::Int(1),
            Num::Int(5),
            Num::Int(8),
            Num::Float(10.5)
        ])
    );
}

fn without_lines(mut f: file::File) -> file::File {
    for s in &mut f.sections {
        for e in &mut s.entries {
            e.line = 0;
        }
    }
    f
}

#[test]
fn test_file_round_trips() {
    let f = without_lines(file::parse(SAMPLE).unwrap());
    let text = file::write(&f);
    assert_eq!(without_lines(file::parse(&text).unwrap()), f, "{text}");
    // Floats keep their type and exact value; integral floats keep a decimal point.
    for v in [52.0, 0.1, 1e300, 5e-324, f64::INFINITY, 0.30000000000000004] {
        let t = file::float_text(v);
        assert_eq!(
            file::parse(&format!("[s]\nk = {t}\n")).unwrap().sections[0].entries[0].value,
            Raw::Float(v)
        );
    }
}

#[test]
fn test_file_merge_replaces_whole_sections() {
    let mut a = file::parse("[meta]\nformat = 1\n[mul]\nx = 1\ny = 2\n[div]\nz = 3\n").unwrap();
    let b = file::parse("[mul]\nx = 5\n[sqrt]\nw = 4\n").unwrap();
    a.merge(&b);
    let names: Vec<&str> = a.sections.iter().map(|s| s.name.as_str()).collect();
    assert_eq!(names, ["meta", "mul", "div", "sqrt"]);
    assert_eq!(
        a.section("mul").unwrap().entries.len(),
        1,
        "y goes with the old section"
    );
    assert_eq!(
        a.section("mul").unwrap().get("x").unwrap().value,
        Raw::Int(5)
    );
}

#[test]
fn test_file_rejects_what_the_format_excludes() {
    for bad in [
        "k = 1\n",               // before any section
        "[a]\nk = [1, [2]]\n",   // nested array
        "[a]\nk = [1, 2\n",      // unterminated array
        "[a]\nk = 1.\n",         // TOML needs digits after the point
        "[a]\nk = \"a\\\"b\"\n", // escapes
        "[a]\nk = 1\nk = 2\n",   // duplicate key
        "[a]\n[a]\n",            // duplicate section
        "[a b]\n",               // bad header
        "[a]\nk = {x = 1}\n",    // inline table
        "[a]\nk = nan\n",
        "[a]\nk = [\"s\"]\n", // arrays hold numbers
    ] {
        assert!(file::parse(bad).is_err(), "accepted {bad:?}");
    }
}

// --- The resolver, on a schema of its own ---

const ALGS: &[Alg] = &[
    Alg {
        name: "school",
        min: 1,
    },
    Alg {
        name: "kara",
        min: 4,
    },
];

static TEST_SCHEMA: &[Section] = &[
    Section {
        name: "a",
        version: 2,
        derive: 3,
        after: &[],
        doc: "",
        knobs: &[
            Knob::usize("i", "OLD_I", 10).int_range(1, 100),
            Knob::f64("f", "", 0.5).float_range(0.0, 1.0),
            Knob::bool("b", "", false),
            Knob::usize("fol", "", 0).follows("a.i", 1),
            Knob::usize("adx", "", 20).arch("x86_64"),
            Knob::new(
                "t",
                "",
                Ty::Table {
                    algs: ALGS,
                    measure: "n",
                    inputs: 1,
                },
                crate::tuning::schema_types::DefaultValue::Table(&[1, 0, 9, 1]),
            )
            .kind(Kind::Table),
            Knob::new(
                "st",
                "",
                Ty::U64,
                crate::tuning::schema_types::DefaultValue::Steps(&[(1, 5.0), (8, 11.0)]),
            )
            .threads(Threads::Pool),
            // One input, four units, four logits: 28 weights.
            Knob::new(
                "n",
                "",
                Ty::Net {
                    inputs: 1,
                    hidden: 4,
                    outputs: 4,
                },
                crate::tuning::schema_types::DefaultValue::Net(&[0.0; 28]),
            )
            .kind(Kind::Net),
        ],
    },
    Section {
        name: "c",
        version: 1,
        derive: 1,
        after: &["a"],
        doc: "",
        knobs: &[
            Knob::u64("x", "", 3),
            Knob::u64("chain", "", 0).follows("a.fol", 2),
        ],
    },
];

fn res(text: &str) -> Result<resolve::Resolved, Vec<String>> {
    let f = file::parse(text).unwrap();
    resolve::resolve(
        TEST_SCHEMA,
        &[Layer {
            name: "test",
            file: &f,
        }],
        &Target {
            arch: "aarch64",
            os: "macos",
        },
    )
}

fn val(r: &resolve::Resolved, path: &str) -> Value {
    let i = flat(TEST_SCHEMA)
        .iter()
        .position(|f| f.path == path)
        .unwrap();
    r.values[i].clone()
}

#[test]
fn test_resolver_layers_and_follows() {
    resolve::check_schema(TEST_SCHEMA).unwrap();
    let r = resolve::resolve(
        TEST_SCHEMA,
        &[],
        &Target {
            arch: "aarch64",
            os: "macos",
        },
    )
    .unwrap();
    assert_eq!(val(&r, "a.fol"), Value::Int(11));
    assert_eq!(
        val(&r, "c.chain"),
        Value::Int(13),
        "a Follows chain resolves in order"
    );
    assert_eq!(val(&r, "a.st"), Value::Steps(vec![(1, 5.0), (8, 11.0)]));

    let r = res("[a]\nversion = 2\nderive = 3\ni = 20\nf = 1\n").unwrap();
    assert_eq!(val(&r, "a.i"), Value::Int(20));
    assert_eq!(
        val(&r, "a.f"),
        Value::Float(1.0),
        "a float knob reads an integer"
    );
    assert_eq!(
        val(&r, "a.fol"),
        Value::Int(21),
        "Follows tracks the layered value"
    );
    assert_eq!(val(&r, "c.chain"), Value::Int(23));
    assert!(r.warnings.is_empty(), "{:?}", r.warnings);

    let r = res("[a]\nversion = 2\nderive = 3\nfol = 5\n").unwrap();
    assert_eq!(
        val(&r, "a.fol"),
        Value::Int(5),
        "a layer overrides a Follows default"
    );

    // A later layer wins, key by key.
    let f1 = file::parse("[a]\nversion = 2\nderive = 3\ni = 20\nb = true\n").unwrap();
    let f2 = file::parse("[a]\nversion = 2\nderive = 3\ni = 30\n").unwrap();
    let layers = [
        Layer {
            name: "preset",
            file: &f1,
        },
        Layer {
            name: "user",
            file: &f2,
        },
    ];
    let r = resolve::resolve(
        TEST_SCHEMA,
        &layers,
        &Target {
            arch: "aarch64",
            os: "",
        },
    )
    .unwrap();
    assert_eq!(val(&r, "a.i"), Value::Int(30));
    assert_eq!(val(&r, "a.b"), Value::Bool(true));
    let i = flat(TEST_SCHEMA)
        .iter()
        .position(|f| f.path == "a.i")
        .unwrap();
    assert_eq!(r.origin[i], Origin::Layer(1));
}

#[test]
fn test_resolver_versions_fall_through() {
    let r = res("[a]\nversion = 1\nderive = 3\ni = 20\n").unwrap();
    assert_eq!(
        val(&r, "a.i"),
        Value::Int(10),
        "another version falls through whole"
    );
    assert!(r.warnings.iter().any(|w| w.contains("falls through")));

    // A table's layout is the section's `derive` number: under another it would be misread, so
    // it falls through alone and the section's other values stay.
    let r = res("[a]\nversion = 2\nderive = 2\ni = 20\nt = [1, 0, 5, 1]\n").unwrap();
    assert_eq!(
        val(&r, "a.i"),
        Value::Int(20),
        "a stale layout number keeps the section's values"
    );
    assert_eq!(
        val(&r, "a.t"),
        Value::Table(vec![1, 0, 9, 1]),
        "and drops its table"
    );
    assert!(r.warnings.iter().any(|w| w.contains("derive")));
    let r = res("[a]\nversion = 2\nderive = 3\nt = [1, 0, 5, 1]\n").unwrap();
    assert_eq!(val(&r, "a.t"), Value::Table(vec![1, 0, 5, 1]));

    // A network's inputs and widths are that number too: it falls through with the tables.
    let net: Vec<String> = (0..28).map(|i| format!("{}.5", i)).collect();
    let text = |derive: u32| {
        format!(
            "[a]\nversion = 2\nderive = {derive}\ni = 20\nn = [{}]\n",
            net.join(", ")
        )
    };
    let r = res(&text(2)).unwrap();
    assert_eq!(
        (val(&r, "a.i"), val(&r, "a.n")),
        (Value::Int(20), Value::Net(vec![0.0; 28])),
        "a stale layout number drops the network alone"
    );
    assert!(r.warnings.iter().any(|w| w.contains("derive")));
    assert_eq!(
        val(&res(&text(3)).unwrap(), "a.n"),
        Value::Net((0..28).map(|i| i as f32 + 0.5).collect())
    );
}

// A network knob's value: its type's number of weights, each finite, and nothing else is asked
// of it (its mask is outside it). Its text reads back to the same bits, whatever the weights.
#[test]
fn test_network_knob_values() {
    use crate::tuning::schema_types::net_len;
    let k = &TEST_SCHEMA[0].knobs.iter().find(|k| k.name == "n").unwrap();
    assert_eq!(net_len(1, 4, 4), 28);
    for (i, h, o) in [(1, 4, 4), (26, 32, 4), (3, 8, 4)] {
        assert_eq!(
            net_len(i, h, o),
            crate::utils::net::len(i as usize, h as usize, o as usize)
        );
    }
    assert!(
        resolve::check_value(k, &Value::Net(vec![f32::MAX; 28])).is_ok(),
        "any finite weights"
    );
    assert!(
        resolve::check_value(k, &Value::Net(vec![0.0; 27])).is_err(),
        "another length"
    );
    for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        let mut w = vec![0.0; 28];
        w[9] = bad;
        assert!(resolve::check_value(k, &Value::Net(w)).is_err(), "{bad}");
    }
    assert!(resolve::check_value(k, &Value::Table(vec![1, 0])).is_err());
    // Weights whose shortest decimals are awkward, and many at random by their bits.
    let mut awkward = vec![
        0.1f32,
        -0.0,
        1.0,
        f32::MAX,
        f32::MIN,
        f32::MIN_POSITIVE,
        f32::from_bits(1),
        16_777_217.0,
        3.4e-39,
        -7.006e-45,
        1e10,
        0.3,
        2.5e-8,
    ];
    let mut bits = 0x1234_5678u32;
    while awkward.len() < 28 * 40 {
        bits = bits.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        let w = f32::from_bits(bits);
        if w.is_finite() {
            awkward.push(w);
        }
    }
    for w in awkward.chunks(28).filter(|w| w.len() == 28) {
        let v = Value::Net(w.to_vec());
        let parsed = file::parse(&format!("[s]\nk = {}\n", v.text())).unwrap();
        let Value::Net(back) = resolve::parse_raw(k, &parsed.sections[0].entries[0].value).unwrap()
        else {
            panic!("a network")
        };
        assert_eq!(
            back.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
            w.iter().map(|x| x.to_bits()).collect::<Vec<_>>()
        );
        assert_eq!(
            crate::tuning::hash::net_bits(&back),
            crate::tuning::hash::net_bits(w)
        );
    }
    // The series' own: its default is of its type, and the accessor returns it.
    let Some(Value::Net(live)) = tuning::get("series.pick_net") else {
        panic!("series.pick_net is a network")
    };
    let (i, h, o) = crate::tuning::schema::SERIES_NET;
    assert_eq!(live.len(), net_len(i, h, o));
    assert_eq!(crate::tuning::k::series::pick_net(), &live[..]);
    let Some(Value::Net(ln_live)) = tuning::get("ln_pick.net") else {
        panic!("ln_pick.net is a network")
    };
    let (li, lh, lo) = crate::tuning::schema::LN_NET;
    assert_eq!(ln_live.len(), net_len(li, lh, lo));
    assert_eq!(crate::tuning::k::ln_pick::net(), &ln_live[..]);
}

#[test]
fn test_resolver_warnings_and_errors() {
    let r = res("[zzz]\nk = 1\n[a]\nversion = 2\nderive = 3\nnope = 1\nadx = 9\n").unwrap();
    assert_eq!(r.warnings.len(), 3, "{:?}", r.warnings);
    assert_eq!(
        val(&r, "a.adx"),
        Value::Int(20),
        "another architecture's value is ignored"
    );
    for bad in [
        "[a]\nversion = 2\nderive = 3\ni = 0\n", // below the valid range
        "[a]\nversion = 2\nderive = 3\ni = 101\n", // above it
        "[a]\nversion = 2\nderive = 3\ni = 1.5\n", // an integer knob doesn't read a float
        "[a]\nversion = 2\nderive = 3\nb = 1\n", // nor a bool an integer
        "[a]\nversion = 2\nderive = 3\nt = [1, 0, 3, 1]\n", // kara picked below its minimum
        "[a]\nversion = 2\nderive = 3\nst = [2, 5]\n", // steps start at one thread
        "[meta]\nformat = 2\n",
    ] {
        assert!(res(bad).is_err(), "accepted {bad:?}");
    }
}

#[test]
fn test_resolver_upstream_hash() {
    let fl = flat(TEST_SCHEMA);
    let r0 = resolve::resolve(
        TEST_SCHEMA,
        &[],
        &Target {
            arch: "aarch64",
            os: "",
        },
    )
    .unwrap();
    let up = resolve::upstream_text(&fl, &r0.values, &TEST_SCHEMA[1]);
    assert!(up.starts_with("a:"), "{up}");
    let ok = res(&format!(
        "[c]\nversion = 1\nderive = 1\nupstream = \"{up}\"\n"
    ))
    .unwrap();
    assert!(ok.warnings.is_empty(), "{:?}", ok.warnings);
    let stale = res(&format!(
        "[a]\nversion = 2\nderive = 3\ni = 50\n[c]\nversion = 1\nderive = 1\nupstream = \"{up}\"\n"
    ))
    .unwrap();
    assert!(
        stale.warnings.iter().any(|w| w.contains("upstream")),
        "{:?}",
        stale.warnings
    );
}

// A machine's own tuning file is a second layer over the target's preset. Its sections replace
// the preset's, and only the top layer's upstream record of a section is checked: a preset's
// section under the machine's own is not stale, while one left standing over the machine's
// upstream values is. A file tuned on another target is refused.
#[test]
fn test_resolver_machine_layer_over_a_preset() {
    let fl = flat(TEST_SCHEMA);
    let target = Target {
        arch: "aarch64",
        os: "macos",
    };
    // A preset whose [c] was measured over its own [a].
    let preset_a = "[a]\nversion = 2\nderive = 3\nf = 0.25\n";
    let under_a = resolve::resolve(
        TEST_SCHEMA,
        &[Layer {
            name: "preset",
            file: &file::parse(preset_a).unwrap(),
        }],
        &target,
    )
    .unwrap();
    let up_preset = resolve::upstream_text(&fl, &under_a.values, &TEST_SCHEMA[1]);
    let preset = file::parse(&format!(
        "{preset_a}[c]\nversion = 1\nderive = 1\nupstream = \"{up_preset}\"\nx = 4\n"
    ))
    .unwrap();
    let alone = resolve::resolve(
        TEST_SCHEMA,
        &[Layer {
            name: "preset",
            file: &preset,
        }],
        &target,
    )
    .unwrap();
    assert!(alone.warnings.is_empty(), "{:?}", alone.warnings);
    let two = |machine: &file::File| {
        resolve::resolve(
            TEST_SCHEMA,
            &[
                Layer {
                    name: "preset",
                    file: &preset,
                },
                Layer {
                    name: "machine",
                    file: machine,
                },
            ],
            &target,
        )
        .unwrap()
    };

    // The machine tuned [a] only: its values win knob by knob, and the preset's [c], measured
    // over other upstream values, is reported.
    let only_a =
        file::parse("[meta]\ntarget = \"aarch64-macos\"\n[a]\nversion = 2\nderive = 3\ni = 50\n")
            .unwrap();
    let r = two(&only_a);
    assert_eq!(
        (val(&r, "a.i"), val(&r, "a.f"), val(&r, "c.x")),
        (Value::Int(50), Value::Float(0.25), Value::Int(4))
    );
    assert!(
        r.warnings
            .iter()
            .any(|w| w.starts_with("preset") && w.contains("[c]") && w.contains("upstream")),
        "{:?}",
        r.warnings
    );

    // The machine tuned [c] as well, over its own [a]: nothing is stale.
    let up_machine = resolve::upstream_text(&fl, &r.values, &TEST_SCHEMA[1]);
    assert_ne!(up_machine, up_preset);
    let both = file::parse(&format!("[a]\nversion = 2\nderive = 3\ni = 50\n[c]\nversion = 1\nderive = 1\nupstream = \"{up_machine}\"\nx = 9\n")).unwrap();
    let r = two(&both);
    assert_eq!(val(&r, "c.x"), Value::Int(9));
    assert!(r.warnings.is_empty(), "{:?}", r.warnings);

    // Whose machine a file is: its [meta] target, when it has one.
    assert!(resolve::layer_target_ok(&only_a, &target).is_ok());
    assert!(
        resolve::layer_target_ok(&both, &target).is_ok(),
        "a file with no [meta] target is taken as it is"
    );
    let err = resolve::layer_target_ok(
        &only_a,
        &Target {
            arch: "x86_64",
            os: "macos",
        },
    )
    .unwrap_err();
    assert!(
        err.contains("aarch64-macos") && err.contains("x86_64-macos"),
        "{err}"
    );
    assert!(resolve::layer_target_ok(
        &only_a,
        &Target {
            arch: "aarch64",
            os: "linux"
        }
    )
    .is_err());
}

#[test]
fn test_schema_checks_catch_errors() {
    static BAD: &[(&str, &[Section])] = &[
        (
            "dup knob",
            &[Section {
                name: "a",
                version: 1,
                derive: 1,
                after: &[],
                doc: "",
                knobs: &[Knob::usize("i", "", 1), Knob::usize("i", "", 1)],
            }],
        ),
        (
            "default out of range",
            &[Section {
                name: "a",
                version: 1,
                derive: 1,
                after: &[],
                doc: "",
                knobs: &[Knob::usize("i", "", 0).min(1)],
            }],
        ),
        (
            "search outside valid",
            &[Section {
                name: "a",
                version: 1,
                derive: 1,
                after: &[],
                doc: "",
                knobs: &[Knob::usize("i", "", 5)
                    .int_range(1, 9)
                    .search(Range::Int { min: 0, max: 9 })],
            }],
        ),
        (
            "default type",
            &[Section {
                name: "a",
                version: 1,
                derive: 1,
                after: &[],
                doc: "",
                knobs: &[Knob::new(
                    "i",
                    "",
                    Ty::Usize,
                    crate::tuning::schema_types::DefaultValue::Float(1.0),
                )],
            }],
        ),
        (
            "unknown after",
            &[Section {
                name: "a",
                version: 1,
                derive: 1,
                after: &["b"],
                doc: "",
                knobs: &[],
            }],
        ),
        (
            "after cycle",
            &[
                Section {
                    name: "a",
                    version: 1,
                    derive: 1,
                    after: &["b"],
                    doc: "",
                    knobs: &[],
                },
                Section {
                    name: "b",
                    version: 1,
                    derive: 1,
                    after: &["a"],
                    doc: "",
                    knobs: &[],
                },
            ],
        ),
        (
            "follows unknown",
            &[Section {
                name: "a",
                version: 1,
                derive: 1,
                after: &[],
                doc: "",
                knobs: &[Knob::usize("i", "", 0).follows("a.z", 0)],
            }],
        ),
        (
            "follows cycle",
            &[Section {
                name: "a",
                version: 1,
                derive: 1,
                after: &[],
                doc: "",
                knobs: &[
                    Knob::usize("i", "", 0).follows("a.j", 0),
                    Knob::usize("j", "", 0).follows("a.i", 0),
                ],
            }],
        ),
        (
            "follows another type",
            &[Section {
                name: "a",
                version: 1,
                derive: 1,
                after: &[],
                doc: "",
                knobs: &[
                    Knob::f64("f", "", 1.0),
                    Knob::usize("i", "", 0).follows("a.f", 0),
                ],
            }],
        ),
        (
            "bad name",
            &[Section {
                name: "a",
                version: 1,
                derive: 1,
                after: &[],
                doc: "",
                knobs: &[Knob::usize("Bad", "", 0)],
            }],
        ),
        (
            "unknown arch",
            &[Section {
                name: "a",
                version: 1,
                derive: 1,
                after: &[],
                doc: "",
                knobs: &[Knob::usize("i", "", 0).arch("vax")],
            }],
        ),
        (
            "steps on one thread",
            &[Section {
                name: "a",
                version: 1,
                derive: 1,
                after: &[],
                doc: "",
                knobs: &[Knob::new(
                    "s",
                    "",
                    Ty::U64,
                    crate::tuning::schema_types::DefaultValue::Steps(&[(1, 1.0)]),
                )],
            }],
        ),
        (
            "meta key collision",
            &[Section {
                name: "a",
                version: 1,
                derive: 1,
                after: &[],
                doc: "",
                knobs: &[Knob::bool("tuned", "", false)],
            }],
        ),
        (
            "version meta collision",
            &[Section {
                name: "a",
                version: 1,
                derive: 1,
                after: &[],
                doc: "",
                knobs: &[Knob::usize("version", "", 1)],
            }],
        ),
    ];
    for (what, schema) in BAD {
        assert!(
            resolve::check_schema(schema).is_err(),
            "check_schema accepted: {what}"
        );
    }
}

#[test]
fn test_check_table() {
    assert!(check_table(ALGS, 1, &[1, 0, 9, 1]).is_ok());
    assert!(check_table(ALGS, 1, &[1, 0]).is_ok());
    assert!(check_table(ALGS, 1, &[1, 0, 9]).is_err(), "odd length");
    assert!(check_table(ALGS, 1, &[]).is_err());
    assert!(
        check_table(ALGS, 1, &[9, 0, 9, 1]).is_err(),
        "not ascending"
    );
    assert!(check_table(ALGS, 1, &[1, 2]).is_err(), "no third algorithm");
    assert!(
        check_table(ALGS, 1, &[1, 1]).is_err(),
        "kara below its minimum"
    );
    assert!(check_table(ALGS, 2, &[1, 1, 0, 4, 1, 0, 4, 10, 1, 5, 2, 0]).is_ok());
    let err_l = check_table(ALGS, 2, &[1, 1, 0, 4, 10, 1, 4, 9, 0]).unwrap_err();
    assert!(
        err_l.contains("ascend"),
        "l must ascend within a row: {err_l}"
    );
    let err_s = check_table(ALGS, 2, &[1, 1, 0, 4, 10, 1, 3, 1, 0]).unwrap_err();
    assert!(err_s.contains("ascend"), "s must not descend: {err_s}");

    // BUG-TUNING-06: implicit first interval below t[0] must satisfy alg.min down to domain floor.
    assert!(
        check_table(ALGS, 1, &[4, 1]).is_err(),
        "pick1 serves 1..4 with kara (min 4) when first entry is [4, 1]"
    );
    assert!(
        check_table(ALGS, 2, &[4, 4, 1]).is_err(),
        "Table2::pick serves s=1..4 with kara (min 4) when first entry is [4, 4, 1]"
    );
    assert!(
        check_table(ALGS, 2, &[4, 4, 1, 5, 5, 0]).is_err(),
        "first entry kara is still served below s=4"
    );
    assert!(
        check_table(ALGS, 1, &[4, 0, 9, 1]).is_ok(),
        "school (min 1) is eligible below n=4 down to floor 1"
    );
    assert!(
        check_table(ALGS, 2, &[4, 4, 0, 10, 10, 1]).is_ok(),
        "school (min 1) is eligible below s=4 down to floor 1"
    );
    // Unsorted algs list: minimum across all algs is 0, not algs[0].min.
    const UNSORTED: &[Alg] = &[
        Alg {
            name: "fast",
            min: 4,
        },
        Alg {
            name: "base",
            min: 0,
        },
    ];
    assert!(check_table(UNSORTED, 1, &[4, 0]).is_err());
    assert!(check_table(UNSORTED, 1, &[4, 1, 10, 0]).is_ok());

    // Actual schema tables: mul.kara and mul.sqr_small reject invalid first picks, while defaults
    // and shipped presets pass.
    assert!(tuning::parse_spec("mul.kara=[4, 4, 1]").is_err());
    assert!(tuning::parse_spec("mul.sqr_small=[6, 1]").is_err());
    assert!(tuning::parse_spec("mul.sqr_small=[5, 2]").is_err());
    assert!(tuning::parse_spec("mul.sqr_small=[6, 3]").is_err());
    assert!(tuning::parse_spec("mul.kara=[1, 1, 0, 4, 4, 1]").is_ok());
    assert!(tuning::parse_spec("mul.sqr_small=[1, 0, 5, 2, 6, 1, 10, 3]").is_ok());

    // BUG-TUNING-07: cap two-input row index to avoid unbounded allocation in row_index.
    assert!(
        check_table(ALGS, 2, &[1, 1, 0, resolve::MAX_TABLE_ROW, 1, 0]).is_ok(),
        "MAX_TABLE_ROW itself is accepted"
    );
    assert!(
        check_table(ALGS, 2, &[1, 1, 0, resolve::MAX_TABLE_ROW + 1, 1, 0]).is_err(),
        "row above MAX_TABLE_ROW must be rejected"
    );
    assert!(
        check_table(ALGS, 2, &[1, 1, 0, u32::MAX, u32::MAX, 0]).is_err(),
        "u32::MAX row must be rejected"
    );
}

// BUG-TUNING-07: linear O(last) row_index matches reference oracle across edge cases.
#[test]
fn test_row_index_linear_matches_oracle() {
    fn oracle(t: &[u32]) -> Vec<u32> {
        if t.is_empty() {
            return Vec::new();
        }
        let last = t[t.len() - 3] as usize;
        let mut rows = vec![u32::MAX; last + 1];
        for i in 0..t.len() / 3 {
            let s = t[3 * i] as usize;
            if i == 0 || t[3 * (i - 1)] as usize != s {
                for r in rows[s..].iter_mut() {
                    *r = i as u32;
                }
            }
        }
        rows
    }
    for tbl in [
        &[][..],
        &[0, 0, 3][..],
        &[3, 9, 0, 3, 81, 3][..],
        &[1, 1, 0, 4, 4, 0, 4, 12, 1, 10, 10, 0, 10, 20, 1, 10, 50, 2][..],
        &[5, 1, 0, 100, 2, 1, 100, 5, 0, 1000, 1, 1][..],
    ] {
        assert_eq!(resolve::row_index(tbl), oracle(tbl));
    }
}

// BUG-TUNING-05: Follows overflow/underflow outside u64 (or destination valid range) returns an
// explicit resolve error instead of silently clamping.
#[test]
fn test_resolver_follows_out_of_range_errors() {
    static UNDERFLOW_SCHEMA: &[Section] = &[Section {
        name: "s",
        version: 1,
        derive: 1,
        after: &[],
        doc: "",
        knobs: &[
            Knob::u64("src", "", 10),
            Knob::u64("fol", "", 0).follows("s.src", -5),
            Knob::u64("chain", "", 0).follows("s.fol", 1),
        ],
    }];
    resolve::check_schema(UNDERFLOW_SCHEMA).unwrap();
    let target = Target {
        arch: "aarch64",
        os: "macos",
    };
    let ok = resolve::resolve(UNDERFLOW_SCHEMA, &[], &target).unwrap();
    assert_eq!(ok.values[1], Value::Int(5));
    assert_eq!(ok.values[2], Value::Int(6));

    // Underflow: src = 2, fol = 2 - 5 = -3 -> explicit error (not clamped to 0!).
    let under_f = file::parse("[s]\nversion = 1\nderive = 1\nsrc = 2\n").unwrap();
    let errs = resolve::resolve(
        UNDERFLOW_SCHEMA,
        &[Layer {
            name: "under",
            file: &under_f,
        }],
        &target,
    )
    .unwrap_err();
    assert_eq!(errs.len(), 1, "should report one clean error: {errs:?}");
    assert!(
        errs[0].contains("s.fol") && errs[0].contains("-3"),
        "{errs:?}"
    );

    // Overflow above u64::MAX: src = u64::MAX, fol = src + 1 -> explicit error (not clamped!).
    static OVERFLOW_SCHEMA: &[Section] = &[Section {
        name: "s",
        version: 1,
        derive: 1,
        after: &[],
        doc: "",
        knobs: &[
            Knob::u64("src", "", 10),
            Knob::u64("fol", "", 0).follows("s.src", 1),
        ],
    }];
    let over_f = file::parse(&format!(
        "[s]\nversion = 1\nderive = 1\nsrc = {}\n",
        u64::MAX
    ))
    .unwrap();
    let errs = resolve::resolve(
        OVERFLOW_SCHEMA,
        &[Layer {
            name: "over",
            file: &over_f,
        }],
        &target,
    )
    .unwrap_err();
    assert_eq!(errs.len(), 1, "{errs:?}");
    assert!(errs[0].contains("s.fol"), "{errs:?}");

    // Destination valid range check: src = 100, plus = 1, dest range 1..=100 -> error.
    static RANGE_SCHEMA: &[Section] = &[Section {
        name: "s",
        version: 1,
        derive: 1,
        after: &[],
        doc: "",
        knobs: &[
            Knob::u64("src", "", 10),
            Knob::u64("fol", "", 0)
                .int_range(1, 100)
                .follows("s.src", 1),
        ],
    }];
    let range_f = file::parse("[s]\nversion = 1\nderive = 1\nsrc = 100\n").unwrap();
    assert!(resolve::resolve(
        RANGE_SCHEMA,
        &[Layer {
            name: "range",
            file: &range_f,
        }],
        &target,
    )
    .is_err());
}

// BUG-TUNING-08: Snapshot compares by slice contents (not pointer addresses) so equal reinstalls
// compare equal, and reset() matches the initial snapshot.
#[cfg(feature = "tune")]
#[test]
fn test_snapshot_compares_by_value_and_prepare_handle() {
    let before = tuning::snapshot();
    // Reinstall identical table and network values (each leaks a fresh allocation at a new address).
    let kara = tuning::get("mul.kara").unwrap();
    let sqr = tuning::get("mul.sqr_small").unwrap();
    let net = tuning::get("mul_pick.net").unwrap();
    tuning::install(tuning::prepare("mul.kara", &kara).unwrap());
    tuning::install(tuning::prepare("mul.sqr_small", &sqr).unwrap());
    tuning::install(tuning::prepare("mul_pick.net", &net).unwrap());
    let after = tuning::snapshot();
    assert_eq!(
        before, after,
        "reinstalling equal table/network slices must compare equal"
    );

    // `reset()` must also produce a snapshot equal to the resolved state.
    tuning::reset();
    let after_reset = tuning::snapshot();
    assert_eq!(before, after_reset);

    // `prepare` rejects invalid values and unknown paths.
    assert!(tuning::prepare("no.such", &Value::Int(1)).is_err());
    assert!(tuning::prepare("mul.kara", &Value::Table(vec![4, 4, 1])).is_err());
}

// BUG-TUNING-03 + Missed Assessment #5 + BUG-TUNING-14: strict CLI parser, `--out=PATH`,
// subcommand `--help`/`-h`, removal of `equations` and `tune --analyze`, preservation of `--analyze`
// on all `--net` subcommands, and `--threads 0` rejection.
#[cfg(feature = "tune")]
#[test]
fn test_tuner_cli_strict_parser_and_threads_zero() {
    use crate::tuning::tuner::measure::Level;
    use crate::tuning::tuner::{parse_command, setup_pool, ParsedCommand};

    let parse = |args: &[&str]| {
        let v: Vec<String> = args.iter().map(|s| (*s).to_string()).collect();
        parse_command(&v)
    };

    // Subcommand help never falls through to tuning.
    assert_eq!(parse(&["tune", "--help"]).unwrap(), ParsedCommand::Help);
    assert_eq!(parse(&["tune", "-h"]).unwrap(), ParsedCommand::Help);
    assert_eq!(
        parse(&["tune", "mul", "--help"]).unwrap(),
        ParsedCommand::Help
    );
    assert_eq!(parse(&["status", "--help"]).unwrap(), ParsedCommand::Help);
    assert_eq!(parse(&["list", "-h"]).unwrap(), ParsedCommand::Help);
    assert_eq!(parse(&["mul", "--help"]).unwrap(), ParsedCommand::Help);

    // `--out=PATH` and `--out PATH` work identically, alongside other `--flag=VAL` forms.
    let eq = parse(&[
        "tune",
        "--out=custom.toml",
        "--level=quick",
        "--threads=4",
        "--share=0.02",
        "--no-gate",
        "--tables",
        "mul",
    ])
    .unwrap();
    let sp = parse(&[
        "tune",
        "--out",
        "custom.toml",
        "--level",
        "quick",
        "--threads",
        "4",
        "--share",
        "0.02",
        "--no-gate",
        "--tables",
        "mul",
    ])
    .unwrap();
    assert_eq!(eq, sp);
    let ParsedCommand::Tune(t) = eq else {
        panic!("expected Tune")
    };
    assert_eq!(t.out.as_deref(), Some(std::path::Path::new("custom.toml")));
    assert_eq!(t.level, Level::Quick);
    assert_eq!(t.threads, Some(4));
    assert_eq!(t.share, Some(0.02));
    assert!(t.no_gate && t.tables_only);
    assert_eq!(t.named, vec!["mul"]);

    // Dead `equations` subcommand and dead `tune --analyze` no-op are rejected.
    assert!(
        parse(&["equations"]).is_err(),
        "`equations` must be rejected"
    );
    assert!(
        parse(&["tune", "--analyze"]).is_err(),
        "`tune --analyze` must be rejected"
    );

    // `--analyze` MUST remain accepted on ALL `--net` subcommands.
    for cmd in [
        "mul",
        "mul-static",
        "mid",
        "mid-static",
        "bnm1",
        "batch-static",
        "bz-top",
        "ln",
        "division",
        "series",
        "batch",
        "rect",
    ] {
        let parsed = parse(&[cmd, "--net", "--analyze", "--level=quick"]).unwrap();
        let ParsedCommand::Net(n) = parsed else {
            panic!("{cmd} --net expected Net")
        };
        assert!(n.analyze, "{cmd} --net must keep --analyze");
        assert_eq!(n.level, Level::Quick);
    }

    // Unknown options, missing values, switch with value, conflicting flags, and `--threads 0`.
    for bad in [
        &["tune", "--bogus"][..],
        &["tune", "-x"][..],
        &["tune", "--out"][..],
        &["tune", "--out="][..],
        &["tune", "--out", "--no-gate"][..],
        &["tune", "--no-gate=true"][..],
        &["tune", "--write-preset", "--out=a.toml"][..],
        &["tune", "--threads", "0"][..],
        &["tune", "--threads=0"][..],
        &["status", "--unknown"][..],
        &["status", "--file"][..],
        &["status", "extra_pos"][..],
        &["list", "a", "b"][..],
        &["division", "--analyze"][..],
        &["division", "--refit"][..],
        &["division", "--net", "--out=x.tsv"][..],
        &["mul", "--net", "--collect=a", "--timings=b"][..],
    ] {
        assert!(parse(bad).is_err(), "expected error for {bad:?}");
    }

    // Declarative `NETS` registry covers every `Ty::Net` schema section, matches `usage()`,
    // and routes `--analyze` cleanly.
    let mut schema_net_secs: Vec<&str> = tuning::schema()
        .iter()
        .filter(|s| s.knobs.iter().any(|k| matches!(k.ty, Ty::Net { .. })))
        .map(|s| s.name)
        .collect();
    let mut reg_net_secs: Vec<&str> = crate::tuning::tuner::sections::NETS
        .iter()
        .map(|n| n.section)
        .collect();
    schema_net_secs.sort();
    reg_net_secs.sort();
    assert_eq!(reg_net_secs, schema_net_secs);
    let help = crate::tuning::tuner::usage("cargo tune");
    let driver_src = std::fs::read_to_string(
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src/bin/cargo-bigbits.rs"),
    )
    .expect("read src/bin/cargo-bigbits.rs");
    assert!(
        driver_src.contains("division [--level L] [--out FILE]")
            && driver_src.contains("--net [...]"),
        "cargo-bigbits USAGE must list standalone division and required --net for network commands"
    );
    for net in crate::tuning::tuner::sections::NETS {
        assert!(
            help.contains(&format!("  {} --net", net.cmd)) && help.contains(net.section),
            "usage missing `{}` / `{}`:\n{help}",
            net.cmd,
            net.section
        );
        assert!(
            driver_src.contains(net.cmd),
            "cargo-bigbits USAGE missing `{}`",
            net.cmd
        );
        assert!(crate::tuning::tuner::sections::net_tuner(net.cmd).is_some());
        let parsed = parse(&[net.cmd, "--net", "--analyze"]).unwrap();
        let ParsedCommand::Net(n) = parsed else {
            panic!("{} --net expected Net", net.cmd);
        };
        assert!(n.analyze && n.cmd == net.cmd);
    }
    for sec in crate::tuning::tuner::sections::sections() {
        assert!(
            crate::tuning::tuner::sections::section_tuner(sec.name).is_some(),
            "section_tuner missing `{}`",
            sec.name
        );
    }

    // BUG-TUNING-14: `setup_pool(Some(0))` rejects 0 cleanly, and `OnceLock` persists init
    // results across repeated calls (instead of returning `Ok(())` on the second call after error).
    assert!(setup_pool(Some(0)).is_err());
    let _ = rayon::current_num_threads();
    let r1 = setup_pool(None);
    let r2 = setup_pool(None);
    assert!(r1.is_err(), "expected already-initialized error: {r1:?}");
    assert_eq!(r1, r2, "OnceLock must persist setup_pool's result");
}

// BUG-TUNING-09 & BUG-TUNING-10: `out::set_in_section` populates `[meta]` on new files, rejects
// version mismatches and stale sibling `derive` items, `out::open` propagates non-NotFound errors,
// and atomic writes leave no stray temp files.
#[cfg(feature = "tune")]
#[test]
fn test_out_set_in_section_and_open_error_handling() {
    use crate::tuning::tuner::out::{
        check_set_in_section, merge_into, section, set_in_section, Tuned,
    };

    let dir = std::env::temp_dir().join(format!("bigbits-out-test-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();

    let mul = tuning::schema().iter().find(|s| s.name == "mul").unwrap();
    let series = tuning::schema()
        .iter()
        .find(|s| s.name == "series")
        .unwrap();
    let target = Target {
        arch: std::env::consts::ARCH,
        os: std::env::consts::OS,
    };

    // (a) New output file via `set_in_section` populates `[meta]` and resolves cleanly.
    let new_path = dir.join("new.toml");
    let kara_tuned = [Tuned {
        key: "kara",
        value: Value::Table(vec![1, 1, 0, 4, 4, 1]),
        evidence: "test table".into(),
    }];
    set_in_section(&new_path, mul, &kara_tuned, 4).unwrap();
    let f = file::parse(&std::fs::read_to_string(&new_path).unwrap()).unwrap();
    assert_eq!(f.sections[0].name, "meta");
    assert_eq!(
        f.section("meta").unwrap().value("format"),
        Some(&Raw::Int(1))
    );
    assert_eq!(
        f.section("meta").unwrap().value("threads"),
        Some(&Raw::Int(4))
    );
    let r = resolve::resolve(
        tuning::schema(),
        &[Layer {
            name: "new",
            file: &f,
        }],
        &target,
    )
    .unwrap();
    assert!(r.warnings.is_empty(), "{:?}", r.warnings);
    assert_eq!(
        r.values[tuning::index("mul.kara").unwrap()],
        Value::Table(vec![1, 1, 0, 4, 4, 1])
    );

    // (b) Existing section with mismatched `version` is rejected and file is untouched.
    let ver_path = dir.join("bad_ver.toml");
    let bad_ver_text = format!(
        "[meta]\nformat = 1\n\n[mul]\nversion = {}\nderive = {}\n",
        mul.version - 1,
        mul.derive
    );
    std::fs::write(&ver_path, &bad_ver_text).unwrap();
    assert!(check_set_in_section(&ver_path, mul, &["kara"]).is_err());
    assert!(set_in_section(&ver_path, mul, &kara_tuned, 4).is_err());
    assert_eq!(std::fs::read_to_string(&ver_path).unwrap(), bad_ver_text);

    // (c) Existing `[series]` with stale `derive` and sibling `pick_net`: updating only `small`
    // must NOT bump `derive` over the stale `pick_net`.
    let series_path = dir.join("stale_series.toml");
    let stale_series = format!(
        "[meta]\nformat = 1\n\n[series]\nversion = {}\nderive = {}\nsmall = [0, 0, 3]\npick_net = [0.0]\n",
        series.version,
        series.derive - 1
    );
    std::fs::write(&series_path, &stale_series).unwrap();
    let small_tuned = [Tuned {
        key: "small",
        value: Value::Table(vec![0, 0, 3]),
        evidence: "test".into(),
    }];
    assert!(check_set_in_section(&series_path, series, &["small"]).is_err());
    assert!(set_in_section(&series_path, series, &small_tuned, 4).is_err());
    assert_eq!(std::fs::read_to_string(&series_path).unwrap(), stale_series);

    // Existing `[mul]` with stale `derive` and BOTH `kara` & `sqr_small`: updating only `kara`
    // fails, while updating BOTH together succeeds and bumps `derive`.
    let mul_path = dir.join("stale_mul.toml");
    let stale_mul = format!(
        "[meta]\nformat = 1\n\n[mul]\nversion = {}\nderive = {}\nkara = [1, 1, 0]\nsqr_small = [1, 0]\n",
        mul.version,
        mul.derive - 1
    );
    std::fs::write(&mul_path, &stale_mul).unwrap();
    assert!(set_in_section(&mul_path, mul, &kara_tuned, 4).is_err());
    let both_mul = [
        kara_tuned[0].clone(),
        Tuned {
            key: "sqr_small",
            value: Value::Table(vec![1, 0, 72, 3]),
            evidence: "test".into(),
        },
    ];
    set_in_section(&mul_path, mul, &both_mul, 4).unwrap();
    let updated_mul = file::parse(&std::fs::read_to_string(&mul_path).unwrap()).unwrap();
    assert_eq!(
        updated_mul.section("mul").unwrap().value("derive"),
        Some(&Raw::Int(mul.derive as i128))
    );

    // Existing `[series]` with MATCHING `derive`: updating `small` preserves `pick_net`.
    let ok_series = format!(
        "[meta]\nformat = 1\n\n[series]\nversion = {}\nderive = {}\nsmall = [0, 0, 3]\npick_net = [0.0]\n",
        series.version,
        series.derive
    );
    std::fs::write(&series_path, &ok_series).unwrap();
    set_in_section(&series_path, series, &small_tuned, 4).unwrap();
    let parsed_ok = file::parse(&std::fs::read_to_string(&series_path).unwrap()).unwrap();
    assert!(parsed_ok
        .section("series")
        .unwrap()
        .get("pick_net")
        .is_some());

    // (d) Non-NotFound I/O error (directory path) propagates cleanly instead of masking as absent,
    // including through `tuner::run`.
    let vals: Vec<Value> = PATHS.iter().map(|p| tuning::get(p).unwrap()).collect();
    assert!(check_set_in_section(&dir, mul, &["kara"]).is_err());
    assert!(set_in_section(&dir, mul, &kara_tuned, 4).is_err());
    assert!(merge_into(&dir, section(mul, &[], "quick", &vals), 4).is_err());
    let run_dir_err = crate::tuning::tuner::run(&[
        "tune".into(),
        "exp".into(),
        "--out".into(),
        dir.display().to_string(),
    ])
    .unwrap_err();
    assert!(
        run_dir_err.contains(&dir.display().to_string()),
        "expected directory I/O error from tuner::run, got: {run_dir_err}"
    );

    // Multi-section `--tables` fails fast BEFORE mutating earlier sections when a later section
    // has a stale sibling derived item.
    let multi_path = dir.join("multi_stale.toml");
    let multi_text = format!(
        "[meta]\nformat = 1\ntarget = \"{}-{}\"\n\n[mul]\nversion = {}\nderive = {}\n\n[series]\nversion = {}\nderive = {}\nsmall = [0, 0, 3]\npick_net = [0.0]\n",
        target.arch,
        target.os,
        mul.version,
        mul.derive,
        series.version,
        series.derive - 1
    );
    std::fs::write(&multi_path, &multi_text).unwrap();
    let multi_err = crate::tuning::tuner::run(&[
        "tune".into(),
        "--tables".into(),
        "mul".into(),
        "series".into(),
        "--out".into(),
        multi_path.display().to_string(),
    ])
    .unwrap_err();
    assert!(
        multi_err.contains("stale derived") && multi_err.contains("pick_net"),
        "expected fail-fast stale-sibling error, got: {multi_err}"
    );
    assert_eq!(
        std::fs::read_to_string(&multi_path).unwrap(),
        multi_text,
        "fail-fast `--tables` must not modify the file on disk"
    );

    // BUG-TUNING-14: passing 0 threads to merge_into records actual rayon pool width (>= 1), never 0.
    let zero_thr_path = dir.join("zero_thr.toml");
    merge_into(&zero_thr_path, section(mul, &[], "quick", &vals), 0).unwrap();
    let zf = file::parse(&std::fs::read_to_string(&zero_thr_path).unwrap()).unwrap();
    assert_eq!(
        zf.section("meta").unwrap().value("threads"),
        Some(&Raw::Int(rayon::current_num_threads() as i128))
    );

    // (e) Atomic writes leave no stray `.tmp.` files behind.
    let leftover: Vec<_> = std::fs::read_dir(&dir)
        .unwrap()
        .filter_map(|e| e.ok())
        .filter(|e| e.file_name().to_string_lossy().contains(".tmp."))
        .collect();
    assert!(leftover.is_empty(), "stray temp files: {leftover:?}");

    let _ = std::fs::remove_dir_all(&dir);
}

// BUG-TUNING-13: `council::Saved::load` counts/warns on malformed lines and propagates I/O errors;
// `sanitize_partial_last_line` truncates unterminated trailing partial lines on resume; and
// `council::report` returns an explicit error on empty datasets before hitting `Mlp::train_hidden`.
#[cfg(feature = "tune")]
#[test]
fn test_council_replay_and_resume_hardening() {
    use crate::tuning::tuner::council::{sanitize_partial_last_line, Saved};
    use crate::tuning::tuner::measure::Level;

    let dir = std::env::temp_dir().join(format!("bigbits-council-test-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();

    // k = 2 ways -> w = 2 + 3*2 = 8 fields per Run -> 2 + 16 = 18 tab-separated fields per row.
    let valid_row = "shape_a\t0.1\t0\t10.0\t10.0\t20.0\t10.0\t20.0\t10.0\t20.0\t0\t10.0\t10.0\t20.0\t10.0\t20.0\t10.0\t20.0";
    let path = dir.join("saved.tsv");
    std::fs::write(
        &path,
        format!(
            "# test timings, a pool of 4\n\
             {valid_row}\n\
             bad_short\t0.1\t0\n\
             bad_nan\tNaN\t0\t10.0\t10.0\t20.0\t10.0\t20.0\t10.0\t20.0\t0\t10.0\t10.0\t20.0\t10.0\t20.0\t10.0\t20.0\n\
             bad_neg_secs\t-0.5\t0\t10.0\t10.0\t20.0\t10.0\t20.0\t10.0\t20.0\t0\t10.0\t10.0\t20.0\t10.0\t20.0\t10.0\t20.0\n\
             bad_nan_entry\t0.1\t0\tNaN\t10.0\t20.0\t10.0\t20.0\t10.0\t20.0\t0\t10.0\t10.0\t20.0\t10.0\t20.0\t10.0\t20.0\n\
             bad_all_nan_ns\t0.1\t0\t10.0\tNaN\tNaN\tNaN\tNaN\tNaN\tNaN\t0\t10.0\t10.0\t20.0\t10.0\t20.0\t10.0\t20.0\n\
             bad_neg_ns\t0.1\t0\t10.0\t-1.0\t20.0\t10.0\t20.0\t10.0\t20.0\t0\t10.0\t10.0\t20.0\t10.0\t20.0\t10.0\t20.0\n\
             {valid_row}\textra_col\n"
        ),
    )
    .unwrap();
    let loaded = Saved::load(&path, "test", 2).unwrap().unwrap();
    assert_eq!(loaded.threads, 4);
    assert_eq!(loaded.runs.len(), 1);
    assert!(loaded.runs.contains_key("shape_a"));
    assert_eq!(loaded.skipped, 7);

    // Non-NotFound error (directory) returns Err, not Ok(None).
    assert!(Saved::load(&dir, "test", 2).is_err());

    // Header with 0 threads is rejected.
    let zero_hdr = dir.join("zero.tsv");
    std::fs::write(&zero_hdr, "# test timings, a pool of 0\n").unwrap();
    assert!(Saved::load(&zero_hdr, "test", 2).is_err());

    // Resume truncation: unterminated partial last line is truncated cleanly to the last newline.
    let resume_path = dir.join("resume.tsv");
    std::fs::write(
        &resume_path,
        format!("# test timings, a pool of 4\n{valid_row}\npartial_row\t0.05\t1.0"),
    )
    .unwrap();
    let dropped = sanitize_partial_last_line(&resume_path).unwrap();
    assert!(dropped > 0);
    let after = std::fs::read_to_string(&resume_path).unwrap();
    assert!(
        after.ends_with('\n') && !after.contains("partial_row"),
        "{after:?}"
    );
    // Subsequent call is a no-op.
    assert_eq!(sanitize_partial_last_line(&resume_path).unwrap(), 0);
    let reloaded = Saved::load(&resume_path, "test", 2).unwrap().unwrap();
    assert_eq!(reloaded.runs.len(), 1);
    assert_eq!(reloaded.skipped, 0);

    // Header-only file without trailing newline gets terminated rather than erased.
    let hdr_only = dir.join("hdr_only.tsv");
    std::fs::write(&hdr_only, "# test timings, a pool of 4").unwrap();
    assert_eq!(sanitize_partial_last_line(&hdr_only).unwrap(), 0);
    assert_eq!(
        std::fs::read_to_string(&hdr_only).unwrap(),
        "# test timings, a pool of 4\n"
    );

    // Empty dataset passed to `report` returns explicit Err instead of panicking in Mlp::train_hidden.
    let empty_bz = dir.join("empty_bz_top.tsv");
    std::fs::write(&empty_bz, "# bz_top pick network timings, a pool of 4\n").unwrap();
    let err =
        crate::tuning::tuner::sections::bz_top_net::report(Level::Quick, false, Some(&empty_bz))
            .err()
            .expect("empty dataset must return Err instead of panicking");
    assert!(err.contains("no candidates"), "{err}");

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn test_parse_spec_checks_values() {
    assert!(tuning::parse_spec("nope.nope=1").is_err());
    assert!(tuning::parse_spec("garbage").is_err());
    assert_eq!(tuning::parse_spec(" ; ").unwrap(), vec![]);
    for p in PATHS {
        let k = tuning::knob(p).unwrap();
        // A value outside the valid range, where one exists, is rejected.
        let outside = match k.valid {
            Range::Int { min, .. } if min > 0 => Some((min - 1).to_string()),
            Range::Int { max, .. } if max < u64::MAX => Some((max as u128 + 1).to_string()),
            Range::Float { min, .. } if min > f64::MIN => {
                Some(file::float_text(min - min.abs() - 1.0))
            }
            _ => None,
        };
        if let Some(v) = outside {
            assert!(
                tuning::parse_spec(&format!("{p}={v}")).is_err(),
                "{p}={v} accepted"
            );
        }
    }
}

// --- The live store (tune builds) ---

// Only no-op sets here (each knob to the value it holds); see the note at the top.
#[cfg(feature = "tune")]
#[test]
fn test_live_store_rejects_bad_values() {
    assert!(matches!(
        tuning::set("nope.nope", Value::Int(1)),
        Err(tuning::KnobError::Unknown(_))
    ));
    for p in PATHS {
        let k = tuning::knob(p).unwrap();
        let v = tuning::get(p).unwrap();
        tuning::set(p, v.clone()).unwrap();
        let wrong = match k.ty {
            Ty::Bool => Value::Int(1),
            _ => Value::Bool(true),
        };
        assert!(
            tuning::set(p, wrong).is_err(),
            "{p} took a value of the wrong type"
        );
        assert_eq!(tuning::get(p).unwrap(), v);
    }
    // Setting every knob to its own value changes no value (a table's cell may point at a new copy).
    let before: Vec<Value> = PATHS.iter().map(|p| tuning::get(p).unwrap()).collect();
    tuning::apply(&tuning::spec()).unwrap();
    assert_eq!(
        PATHS
            .iter()
            .map(|p| tuning::get(p).unwrap())
            .collect::<Vec<_>>(),
        before
    );
    assert_eq!(tuning::all_accessor_bits(), RESOLVED_BITS);
}

#[cfg(feature = "tune")]
#[test]
fn test_fft_section_write_and_resolve_roundtrip() {
    use crate::tuning::tuner::out::{self, Tuned};
    let sec = tuning::schema()
        .iter()
        .find(|s| s.name == "fft")
        .expect("fft section");
    let vals: Vec<Value> = PATHS.iter().map(|p| tuning::get(p).unwrap()).collect();
    let tuned = vec![
        Tuned {
            key: "enabled",
            value: Value::Bool(true),
            evidence: "tuned on 8 thread(s)".into(),
        },
        Tuned {
            key: "par_fft_grain",
            value: Value::Int(4096),
            evidence: "swept".into(),
        },
        Tuned {
            key: "par_fft_from",
            value: Value::Int(16384),
            evidence: "swept".into(),
        },
        Tuned {
            key: "par_pair_from",
            value: Value::Int(8192),
            evidence: "swept".into(),
        },
        Tuned {
            key: "par_chunk_from",
            value: Value::Int(12288),
            evidence: "swept".into(),
        },
        Tuned {
            key: "par_linear_from",
            value: Value::Int(24576),
            evidence: "swept".into(),
        },
    ];
    let fs = out::section(sec, &tuned, "quick", &vals);
    assert!(
        matches!(fs.get("tuned").map(|e| &e.value), Some(Raw::Str(_))),
        "metadata date `tuned` must remain a string"
    );
    assert_eq!(fs.get("enabled").map(|e| &e.value), Some(&Raw::Bool(true)));
    let mut f = file::File::default();
    f.sections.push(fs);
    let text = file::write(&f);
    let parsed = file::parse(&text).unwrap();
    let res = resolve::resolve(
        tuning::schema(),
        &[Layer {
            name: "test",
            file: &parsed,
        }],
        &crate::tuning::tuner::HOST,
    )
    .unwrap();
    assert!(
        res.warnings.is_empty(),
        "unexpected warnings: {:?}",
        res.warnings
    );
    let idx = PATHS.iter().position(|&p| p == "fft.enabled").unwrap();
    assert_eq!(res.values[idx], Value::Bool(true));
}

#[cfg(feature = "tune")]
#[test]
fn test_sweep_settle_unstable_preserves_evidence_on_equal_prev() {
    use crate::tuning::tuner::out::Tuned;
    use crate::tuning::tuner::sweep::{settle, stability_counts};
    let _ = stability_counts();
    let picked = Tuned {
        key: "k",
        value: Value::Int(42),
        evidence: "sweep 8-64: mean 0.1%".to_string(),
    };
    let out = settle(picked.clone(), false, Some(Value::Int(42)));
    assert_eq!(out.value, Value::Int(42));
    assert!(
        out.evidence.contains("sweep 8-64: mean 0.1%")
            && out
                .evidence
                .contains("; UNSTABLE: two measurements disagreed"),
        "unexpected evidence: {}",
        out.evidence
    );
    assert!(stability_counts().1 >= 1);

    let out_diff = settle(picked, false, Some(Value::Int(10)));
    assert_eq!(out_diff.value, Value::Int(10));
    assert!(out_diff.evidence.contains("UNSTABLE:"));
}

#[cfg(feature = "tune")]
#[test]
fn test_whole_sweep_stability_allows_tie_band_headroom_and_catches_conflict() {
    use crate::tuning::tuner::measure::Level;
    use crate::tuning::tuner::sweep::{cutoff_stable, param_stable, stability_eps};

    for level in [Level::Quick, Level::Normal, Level::Thorough] {
        assert!((stability_eps(level) - 2.0 * level.eps()).abs() < 1e-12);
    }

    let tol = stability_eps(Level::Thorough); // 1.0% vs 0.5% selection tie band
                                              // Flat curve: candidate 1 (chosen at +0.4% tie-band edge on least) reads +0.7% on pass 0
                                              // and +0.6% on pass 1 -> stable at 2*eps (would have tripped UNSTABLE at 1*eps).
    let flat_runs = [
        vec![100.0, 100.7, 100.0, 100.7],
        vec![100.0, 100.6, 100.0, 100.6],
    ];
    assert!(param_stable(2, 2, &flat_runs, 1, tol));
    assert!(!param_stable(2, 2, &flat_runs, 1, Level::Thorough.eps()));

    // Conflicting passes: pass 0 strongly favors candidate 0, pass 1 strongly favors candidate 1.
    let conflict_runs = [
        vec![100.0, 105.0, 100.0, 105.0],
        vec![105.0, 100.0, 105.0, 100.0],
    ];
    assert!(!param_stable(2, 2, &conflict_runs, 0, tol));
    assert!(!param_stable(2, 2, &conflict_runs, 1, tol));

    // Whole-algorithm cutoff stability: mild single-pass jitter (+0.7%) passes; 4% reversal fails.
    let sizes = [10usize, 20];
    let mild_cut = [
        vec![100.0, 100.0, 101.4, 100.0],
        vec![100.0, 100.0, 101.2, 100.0],
    ];
    // value = 21 keeps both sizes on lower side -> loses 0.7% mean on pass 0, 0.6% on pass 1.
    assert!(cutoff_stable(&sizes, &mild_cut, 1, 21, tol));
    assert!(!cutoff_stable(
        &sizes,
        &mild_cut,
        1,
        21,
        Level::Thorough.eps()
    ));

    let bad_cut = [
        vec![100.0, 110.0, 100.0, 110.0],
        vec![110.0, 100.0, 110.0, 100.0],
    ];
    assert!(!cutoff_stable(&sizes, &bad_cut, 1, 21, tol));
    assert!(!cutoff_stable(&sizes, &bad_cut, 1, 10, tol));
}

#[cfg(feature = "tune")]
#[test]
fn test_council_time_ways_hooks_and_floor() {
    use crate::tuning::tuner::council::time_ways;
    use crate::tuning::tuner::measure::{Level, Probe};
    use std::cell::Cell;
    use std::hint::black_box;

    let setup_calls = Cell::new(0usize);
    let floored_built = Cell::new(false);
    let shapes = vec![
        (1usize, vec![true, true, false]),
        (2usize, vec![true, true, true]),
    ];
    let runs = time_ways(
        Level::Quick,
        3,
        &shapes,
        |id, _| {
            setup_calls.set(setup_calls.get() + 1);
            id * 10
        },
        |id, &state, w| {
            assert_eq!(state, id * 10);
            // Charge way 0 on shape 2 a giant hopeless floor so it is never probed.
            (id == 2 && w == 0).then_some(1e12)
        },
        |id, &state| {
            assert_eq!(state, id * 10);
            id - 1
        },
        |id, _, _| {
            (id == 2).then(|| {
                Probe::new("entry", || {
                    black_box(1u64.wrapping_add(2));
                })
            })
        },
        |id, &state, w, _| {
            assert_eq!(state, id * 10);
            if id == 2 && w == 0 {
                floored_built.set(true);
            }
            Probe::new("way", move || {
                let mut acc = state as u64;
                for i in 0..8u64 {
                    acc = acc.wrapping_add(i ^ w as u64);
                }
                black_box(acc);
            })
        },
    );
    assert_eq!(setup_calls.get(), 2, "setup must run once per shape");
    assert!(
        !floored_built.get(),
        "hopeless_floor way must not be probed"
    );
    assert_eq!(runs.len(), 2);
    assert_eq!(runs[0].live, 0);
    assert_eq!(runs[0].entry, 0.0);
    assert!(runs[0].ns[0].is_finite() && runs[0].ns[1].is_finite() && runs[0].ns[2].is_nan());
    assert_eq!(runs[1].live, 1);
    assert!(runs[1].entry > 0.0 && runs[1].entry.is_finite());
    assert_eq!(runs[1].ns[0], 1e12);
    assert!(runs[1].ns[1].is_finite() && runs[1].ns[2].is_finite());
    assert!(runs[1].pass[0][1].is_finite() && runs[1].pass[1][1].is_finite());

    // Wave 3A (OPT-TUNING-07) zero-clone hook: `time_ways_with` must allow probes to borrow
    // non-`'static` local per-shape buffers (`'p = 's`) without cloning.
    use crate::tuning::tuner::council::time_ways_with;
    use std::cell::RefCell;
    struct LocalBuf {
        input: Vec<u64>,
        scratch: RefCell<Vec<u64>>,
    }
    let local_states = vec![
        LocalBuf {
            input: vec![1, 2, 3, 4],
            scratch: RefCell::new(vec![0; 4]),
        },
        LocalBuf {
            input: vec![5, 6, 7, 8],
            scratch: RefCell::new(vec![0; 4]),
        },
    ];
    let borrowed_runs = time_ways_with(
        Level::Quick,
        3,
        &shapes,
        &local_states,
        |_, _, _| None,
        |id, _| id - 1,
        |_, _, _| None,
        |_, state: &LocalBuf, w, _| {
            let input: &[u64] = &state.input;
            let scratch: &RefCell<Vec<u64>> = &state.scratch;
            Probe::new("borrowed", move || {
                let mut dst = scratch.borrow_mut();
                for (d, &s) in dst.iter_mut().zip(input) {
                    *d = s.wrapping_add(w as u64);
                }
                black_box(dst[0]);
            })
        },
    );
    assert_eq!(borrowed_runs.len(), 2);
    assert!(borrowed_runs[0].ns[0].is_finite() && borrowed_runs[0].ns[2].is_nan());
    assert!(borrowed_runs[1].ns.iter().all(|v| v.is_finite()));
    assert_eq!(local_states[0].scratch.borrow()[0], 1 + 1);
}

#[cfg(feature = "tune")]
#[test]
fn test_measure_seeded_calibration_rescaling_and_accuracy() {
    use crate::tuning::tuner::measure::{
        calibrate_seeded, time_fixed_seeded, time_min, Level, Probe,
    };
    use std::cell::Cell;
    use std::hint::black_box;
    use std::rc::Rc;
    use std::time::{Duration, Instant};

    // Busy-wait helper for deterministic synthetic probe durations without OS sleep jitter.
    let spin_us = |us: u64| {
        let t = Instant::now();
        let dur = Duration::from_micros(us);
        let mut x = 1u64;
        while t.elapsed() < dur {
            x = x.wrapping_mul(6364136223846793005).wrapping_add(1);
            black_box(x);
        }
    };

    // 1. Steady seed calibrates accurately in fewer invocations than unseeded ramp-up.
    let fast_work = |calls: Rc<Cell<u64>>| {
        Probe::new("fast", move || {
            calls.set(calls.get() + 1);
            let mut acc = 1u64;
            for i in 0..64u64 {
                acc = acc.wrapping_mul(3).wrapping_add(i);
            }
            black_box(acc);
        })
    };
    let c_unseeded = Rc::new(Cell::new(0u64));
    let it_unseeded = calibrate_seeded(&mut fast_work(c_unseeded.clone()), Level::Quick, None);
    assert!(it_unseeded >= 10, "expected >=10 iters, got {it_unseeded}");

    let c_seeded = Rc::new(Cell::new(0u64));
    let it_seeded = calibrate_seeded(
        &mut fast_work(c_seeded.clone()),
        Level::Quick,
        Some(it_unseeded),
    );
    let ratio = it_seeded as f64 / it_unseeded as f64;
    assert!(
        (0.25..=4.0).contains(&ratio),
        "seeded iters {it_seeded} drifted far from unseeded {it_unseeded}"
    );
    assert!(
        c_seeded.get() <= c_unseeded.get() + it_unseeded,
        "seeded calibration ran excessive calls: {} vs unseeded {}",
        c_seeded.get(),
        c_unseeded.get()
    );

    // 2. Sudden slowdown (huge seed on a ~15 us probe) rescales DOWN immediately without stalling.
    let c_down = Rc::new(Cell::new(0u64));
    let mut slow_probe = Probe::new("slow", {
        let c = c_down.clone();
        move || {
            c.set(c.get() + 1);
            spin_us(15);
        }
    });
    let t0 = Instant::now();
    let it_down = calibrate_seeded(&mut slow_probe, Level::Quick, Some(500_000));
    assert!(
        t0.elapsed() < Duration::from_millis(200),
        "downward rescaling stalled: {:?}",
        t0.elapsed()
    );
    assert!(
        (1..=64).contains(&it_down),
        "expected small iters for 15us probe at Quick (200us batch), got {it_down}"
    );
    assert!(
        c_down.get() < 100,
        "downward rescaling executed too many calls: {}",
        c_down.get()
    );

    // 3. Sudden speedup (tiny seed = 2 on a fast probe) rescales UP cleanly.
    let c_up = Rc::new(Cell::new(0u64));
    let it_up = calibrate_seeded(&mut fast_work(c_up.clone()), Level::Quick, Some(2));
    let ratio_up = it_up as f64 / it_unseeded as f64;
    assert!(
        (0.2..=5.0).contains(&ratio_up),
        "upward rescaling failed: got {it_up} vs unseeded {it_unseeded}"
    );

    // 4. Probe already slower than batch_ns / 4 (70 us at Quick = 50 us floor) finishes in 2 calls.
    let c_huge = Rc::new(Cell::new(0u64));
    let mut very_slow = Probe::new("very_slow", {
        let c = c_huge.clone();
        move || {
            c.set(c.get() + 1);
            spin_us(70);
        }
    });
    let it_huge = calibrate_seeded(&mut very_slow, Level::Quick, Some(1_000_000));
    assert_eq!(c_huge.get(), 2, "must do only warmup + single-call check");
    assert!((1..=4).contains(&it_huge), "got {it_huge}");

    // 5. `time_min` and `time_fixed_seeded` produce positive ordered timings across passes.
    let t_min = time_min(Level::Quick, |_| {
        vec![
            Probe::new("step", || spin_us(5)),
            Probe::new("step", || spin_us(25)),
        ]
    });
    assert_eq!(t_min.len(), 2);
    assert!(t_min[0] > 0.0 && t_min[1] > t_min[0], "t_min={t_min:?}");

    let (t_f0, iters0) = time_fixed_seeded(
        &mut [
            Probe::new("p0", || spin_us(5)),
            Probe::new("p1", || spin_us(25)),
        ],
        Level::Quick,
        None,
    );
    let (t_f1, _) = time_fixed_seeded(
        &mut [
            Probe::new("p0", || spin_us(5)),
            Probe::new("p1", || spin_us(25)),
        ],
        Level::Quick,
        Some(&iters0),
    );
    assert!(t_f0[0] > 0.0 && t_f0[1] > t_f0[0], "t_f0={t_f0:?}");
    assert!(t_f1[0] > 0.0 && t_f1[1] > t_f1[0], "t_f1={t_f1:?}");
}

#[cfg(feature = "tune")]
#[test]
fn test_series_net_cached_probe_parity() {
    use crate::tuning::tuner::council::Stack;
    use crate::tuning::tuner::measure::{on_one_thread, Level};
    use crate::tuning::tuner::sections::series_net::{
        time_here_with_cache, SeriesStack, ShapeCache,
    };

    let cands = SeriesStack.candidates(Level::Quick, false);
    // Pick 4 small candidates covering multiple series families (Hyper, Engel, BBP) with >=2 ways.
    let mut chosen = Vec::new();
    for prefix in ["hyper ", "hyper x0", "engel ", "bbp "] {
        if let Some(c) = cands
            .iter()
            .filter(|c| c.name.starts_with(prefix) && c.can.iter().filter(|&&ok| ok).count() >= 2)
            .min_by(|a, b| a.size.total_cmp(&b.size))
        {
            chosen.push((c.id, c.can.clone()));
        }
    }
    assert_eq!(chosen.len(), 4, "expected 4 diverse series candidates");

    // 1. Fresh cache (uncached builds) vs warm cache hit on the pool.
    let cache = ShapeCache::new();
    let pool_cold = time_here_with_cache(&cache, Level::Quick, &chosen, true);
    assert_eq!(cache.builds(), 4, "cold call should build each shape once");
    let pool_warm = time_here_with_cache(&cache, Level::Quick, &chosen, true);
    assert_eq!(
        cache.builds(),
        4,
        "warm pool call must reuse cached shapes with 0 rebuilds"
    );

    // 2. Single-thread call reuses the exact same cached shapes across thread counts and matches
    //    a brand-new uncached single-thread build in `live` pick and finite masks.
    let one_warm = on_one_thread(|| time_here_with_cache(&cache, Level::Quick, &chosen, false));
    assert_eq!(
        cache.builds(),
        4,
        "1-thread call must reuse cached shapes with 0 rebuilds"
    );
    let fresh_one_cache = ShapeCache::new();
    let one_cold =
        on_one_thread(|| time_here_with_cache(&fresh_one_cache, Level::Quick, &chosen, false));
    assert_eq!(fresh_one_cache.builds(), 4);

    for i in 0..chosen.len() {
        assert_eq!(
            pool_warm[i].live, pool_cold[i].live,
            "pool live mismatch #{i}"
        );
        assert_eq!(
            one_warm[i].live, one_cold[i].live,
            "1-thread live mismatch #{i}"
        );
        assert!(pool_warm[i].entry > 0.0 && pool_warm[i].entry.is_finite());
        assert_eq!(one_warm[i].entry, 0.0);
        for w in 0..3 {
            assert_eq!(
                pool_warm[i].ns[w].is_finite(),
                pool_cold[i].ns[w].is_finite(),
                "pool finite mask mismatch #{i} way {w}"
            );
            assert_eq!(
                one_warm[i].ns[w].is_finite(),
                one_cold[i].ns[w].is_finite(),
                "1-thread finite mask mismatch #{i} way {w}"
            );
        }
    }
}

#[cfg(feature = "tune")]
#[test]
#[ignore = "reproducible wall-clock timing probe for OPT-TUNING-07 (run in --release)"]
fn bench_opt_tuning_07_calibrate_and_series_cache() {
    use crate::tuning::tuner::council::Stack;
    use crate::tuning::tuner::measure::{on_one_thread, pad, time_min, Level, Probe};
    use crate::tuning::tuner::sections::series_net::SeriesStack;
    use crate::utils::mul::{karatsuba_split, karatsuba_sqr_core, sqr_buf};
    use std::hint::black_box;
    use std::time::Instant;

    // Part A: multi-pass calibration over 60 adjacent sizes at Normal (3 passes).
    let sizes: Vec<usize> = (40..=99).collect();
    let t0 = Instant::now();
    let times = time_min(Level::Normal, |pass| {
        sizes
            .iter()
            .flat_map(|&n| {
                let (h, cross_len) = karatsuba_split(n, n);
                let (a, a2) = (pad(n, n as u64 * 47, pass), pad(n, n as u64 * 47, pass));
                let (mut o, mut o2) = (pad(2 * n - 1, 25, pass), pad(2 * n - 1, 27, pass));
                let (mut cross, mut scratch) = (pad(cross_len, 29, pass), pad(4 * n, 31, pass));
                [
                    Probe::new("sqr_buf", move || {
                        black_box(sqr_buf(black_box(&a), &mut o));
                    }),
                    Probe::new("level", move || {
                        black_box(karatsuba_sqr_core(
                            black_box(&a2),
                            h,
                            &mut o2,
                            &mut cross,
                            &mut scratch,
                        ));
                    }),
                ]
            })
            .collect()
    });
    let sweep_s = t0.elapsed().as_secs_f64();
    assert_eq!(times.len(), 2 * sizes.len());

    // Part B: `sections::mul::tune_late(Level::Quick)` (exercises buffer reuse + seeded calibration).
    let saved = crate::tuning::snapshot();
    let t_mul = Instant::now();
    let tuned = crate::tuning::tuner::sections::mul::tune_late(Level::Quick);
    let mul_late_s = t_mul.elapsed().as_secs_f64();
    crate::tuning::restore(&saved);
    assert_eq!(tuned.len(), 5);

    // Part C: `SeriesStack::time_here` on pool + 1-thread (twice, mimicking retries / multi-mode).
    let cands = SeriesStack.candidates(Level::Quick, false);
    let mut small: Vec<_> = cands
        .iter()
        .filter(|c| c.size <= 32.0 && c.can.iter().filter(|&&ok| ok).count() >= 2)
        .take(16)
        .map(|c| (c.id, c.can.clone()))
        .collect();
    small.truncate(16);
    let t1 = Instant::now();
    for _ in 0..2 {
        let r_pool = SeriesStack.time_here(Level::Quick, &small, true);
        let r_one = on_one_thread(|| SeriesStack.time_here(Level::Quick, &small, false));
        assert_eq!(r_pool.len(), small.len());
        assert_eq!(r_one.len(), small.len());
    }
    let series_s = t1.elapsed().as_secs_f64();
    println!(
        "OPT-TUNING-07 probe: sweep_normal_60={sweep_s:.3}s mul_tune_late_quick={mul_late_s:.3}s series_pool_and_1t_x2={series_s:.3}s total={:.3}s",
        sweep_s + mul_late_s + series_s
    );
}

#[cfg(feature = "tune")]
#[test]
fn test_all_twelve_stacks_candidates_and_time_here_smoke() {
    use crate::tuning::tuner::council::{Run, Stack};
    use crate::tuning::tuner::measure::Level;
    use crate::tuning::tuner::sections::{
        batch_net::BatchStack, bnm1_net::Bnm1Stack, bz_top_net::BzTopStack, div_net::DivStack,
        ln_net::LnStack, mid_net::MidStack, mul_net::MulStack, rect_len::RectStack,
        series_net::SeriesStack,
    };

    fn smoke<S: Stack>(stack: &S) {
        let k = S::WAYS.len();
        assert!(
            k > 0 && k <= S::OUTPUTS,
            "{}: WAYS ({k}) must fit OUTPUTS ({})",
            S::TAG,
            S::OUTPUTS
        );
        if let Some(t) = S::THREADS {
            assert!(
                t < S::inputs().len(),
                "{}: THREADS ({t}) out of range for inputs ({})",
                S::TAG,
                S::inputs().len()
            );
        }
        let cands = stack.candidates(Level::Quick, false);
        assert!(!cands.is_empty(), "{}: produced 0 candidates", S::TAG);
        // Pick the smallest candidate with at least 2 eligible ways (so timing exercises real work
        // quickly even in debug builds).
        let pick = cands
            .iter()
            .filter(|c| c.can.iter().filter(|&&ok| ok).count() >= 2)
            .min_by(|a, b| a.size.total_cmp(&b.size))
            .unwrap_or(&cands[0]);
        assert_eq!(
            pick.x.len(),
            S::inputs().len(),
            "{}: input width mismatch",
            S::TAG
        );
        assert_eq!(pick.can.len(), k, "{}: can mask width mismatch", S::TAG);
        let mut x1 = pick.x.clone();
        S::adjust_inputs(pick, &mut x1, 1);
        assert!(
            x1.iter().all(|v| v.is_finite()),
            "{}: non-finite x1",
            S::TAG
        );
        let mut x4 = pick.x.clone();
        S::adjust_inputs(pick, &mut x4, 4);
        assert!(
            x4.iter().all(|v| v.is_finite()),
            "{}: non-finite x4",
            S::TAG
        );

        let runs = stack.time_here(Level::Quick, &[(pick.id, pick.can.clone())], true);
        assert_eq!(runs.len(), 1, "{}: expected 1 run", S::TAG);
        let run = &runs[0];
        assert!(
            run.entry.is_finite() && run.entry >= 0.0,
            "{}: invalid entry {}",
            S::TAG,
            run.entry
        );
        assert!(run.live < k, "{}: live {} >= {k}", S::TAG, run.live);
        assert!(
            run.ns.iter().any(|v| v.is_finite() && *v > 0.0),
            "{}: no finite positive timing in {:?}",
            S::TAG,
            run.ns
        );
        // Verify `--collect` / `--timings` TSV serialization round-trip succeeds for every stack
        // (catches e.g. NaN `entry` regressions like the old BatchStack bug).
        let line = run.fields();
        let fields: Vec<&str> = line.split('\t').collect();
        let parsed =
            Run::of(&fields, k).unwrap_or_else(|| panic!("{}: Run::of failed on `{line}`", S::TAG));
        assert_eq!(parsed.live, run.live, "{}: round-trip live", S::TAG);
    }

    smoke(&MulStack::<false>);
    smoke(&MulStack::<true>);
    smoke(&MidStack::<false>);
    smoke(&MidStack::<true>);
    smoke(&BatchStack::<false>);
    smoke(&BatchStack::<true>);
    smoke(&Bnm1Stack);
    smoke(&BzTopStack);
    smoke(&DivStack);
    smoke(&LnStack);
    smoke(&RectStack);
    smoke(&SeriesStack);
}

#[cfg(feature = "tune")]
#[test]
fn test_council_settle_step_cap_and_reanchor() {
    use crate::tuning::tuner::council::settle_step;
    // 1. Two full 60 s settles stabilizing within 2% in (1.05, 1.25] re-anchor baseline.
    let (mut first, mut drift, mut waited, mut prev, mut warned) = (100.0, 1.0, 0.0, None, false);
    settle_step(
        &mut first,
        &mut drift,
        &mut waited,
        &mut prev,
        &mut warned,
        180.0,
        || 115.0,
        |_, _| (60.0, 1.15),
    );
    assert_eq!(first, 100.0);
    assert_eq!(prev, Some(1.15));
    settle_step(
        &mut first,
        &mut drift,
        &mut waited,
        &mut prev,
        &mut warned,
        180.0,
        || 116.0,
        |_, _| (60.0, 1.16),
    );
    assert!((first - 116.0).abs() < 1e-9, "first={first}");
    assert_eq!(prev, None);
    assert_eq!(waited, 120.0);

    // 2. Spike past 1.25x refuses to re-anchor and clears prev_warm.
    let (mut first, mut drift, mut waited, mut prev, mut warned) =
        (100.0, 1.0, 0.0, Some(1.15), false);
    settle_step(
        &mut first,
        &mut drift,
        &mut waited,
        &mut prev,
        &mut warned,
        180.0,
        || 180.0,
        |_, _| (60.0, 1.80),
    );
    assert_eq!(first, 100.0);
    assert_eq!(prev, None);
    assert!(drift >= 1.80);

    // 3. Cumulative wait cap prevents further waiting once reached.
    let (mut first, mut drift, mut waited, mut prev, mut warned) = (100.0, 1.0, 120.0, None, false);
    settle_step(
        &mut first,
        &mut drift,
        &mut waited,
        &mut prev,
        &mut warned,
        120.0,
        || 120.0,
        |_, _| panic!("must not wait past cap"),
    );
    assert!(warned);
    assert_eq!(waited, 120.0);
    assert!((drift - 1.20).abs() < 1e-9);
}

#[cfg(feature = "tune")]
#[test]
fn test_tables_row_from_min_end() {
    use crate::tuning::tuner::tables::{row_from, Cell, SHARE};
    let cell = |size: u32, pick: u32, cost: f64, decide: f64| {
        Cell::one(size, vec![(pick, cost)], Some(decide))
    };
    // q = 2..7: slow Knuth (decide <= 5% -> past SHARE) must NOT terminate row below min_end = 8;
    // q = 8..9: NR activates and is fast (decide > 5% -> stays in table as NR=2);
    // q = 10: NR grows slow enough that decide <= 5% -> closes row to MODEL=3.
    let cells = vec![
        cell(2, 0, 5000.0, 50.0),
        cell(4, 0, 5000.0, 50.0),
        cell(7, 0, 5000.0, 50.0),
        cell(8, 2, 400.0, 50.0),
        cell(9, 2, 500.0, 50.0),
        cell(10, 2, 2000.0, 50.0),
    ];
    let pts = row_from(&cells, Some(3), 0.03, SHARE, 8);
    assert_eq!(pts, vec![(2, 3), (8, 2), (10, 3)]);
}

#[cfg(feature = "tune")]
#[test]
fn test_tables_cell_and_capacity_reservations() {
    use crate::tuning::tuner::tables::{assemble, octave_steps, row_from, Cell, Row, Timed, SHARE};

    // Empty cell & empty-Timed filtering in `Cell::cost` and `Cell::read`.
    let empty = Cell {
        size: 1,
        of: vec![Timed {
            ns: vec![],
            decide: Some(10.0),
            note: vec![],
        }],
        least: 1.0,
    };
    assert_eq!(empty.cost(0), None);
    assert_eq!(empty.read(), None);
    assert_eq!(empty.fastest(), None);

    // Multi-call cell: pick 1 present on first call, absent on second (uses `decide` fallback).
    let mixed = Cell {
        size: 16,
        of: vec![
            Timed {
                ns: vec![],
                decide: Some(5.0),
                note: vec![],
            },
            Timed {
                ns: vec![(0, 100.0), (1, 120.0)],
                decide: Some(20.0),
                note: vec![],
            },
            Timed {
                ns: vec![(0, 200.0)],
                decide: Some(20.0),
                note: vec![],
            },
        ],
        least: 1.0,
    };
    assert!((mixed.cost(0).unwrap() - 1.0).abs() < 1e-12);
    // Call 1: 120/100 = 1.2; Call 2: (200+20)/200 = 1.1 -> mean = 1.15.
    assert!((mixed.cost(1).unwrap() - 1.15).abs() < 1e-12);
    // Pick 2 absent from all calls -> None even though `decide` is Some.
    assert_eq!(mixed.cost(2), None);
    // Read cost: ((1 + 20/100) + (1 + 20/200)) / 2 = (1.2 + 1.1) / 2 = 1.15.
    assert!((mixed.read().unwrap() - 1.15).abs() < 1e-12);
    assert_eq!(mixed.fastest().unwrap().0, 0);

    // `octave_steps` edge cases (from > top, from == top, general range).
    assert!(octave_steps(10, 5, 4.0).is_empty());
    assert_eq!(octave_steps(8, 8, 4.0), vec![8]);
    let steps = octave_steps(1, 256, 8.0);
    assert_eq!(steps.first().copied(), Some(1));
    assert!(*steps.last().unwrap() <= 256);
    assert!(steps.windows(2).all(|w| w[0] < w[1]));

    // `row_from` + `assemble` capacity reservation produces exact change points.
    let cells: Vec<Cell> = (1..=64u32)
        .map(|s| {
            Cell::one(
                s,
                vec![(0, (s * s) as f64), (1, 40.0 * s as f64)],
                Some(10.0),
            )
        })
        .collect();
    let pts = row_from(&cells, Some(2), 0.01, SHARE, 0);
    assert_eq!(pts[0], (1, 0));
    assert_eq!(pts.last().unwrap().1, 2);
    let rows = vec![Row {
        key: 8,
        sizes: (1..=64).collect(),
        points: pts.clone(),
        cells,
    }];
    let flat = assemble(&rows, |_, _| false);
    assert_eq!(flat.len(), pts.len() * 3);
}

#[cfg(feature = "tune")]
#[test]
#[ignore = "reproducible wall-clock timing probe for OPT-TUNING-08 (run in --release)"]
fn bench_opt_tuning_08_tables_assemble_and_rows() {
    use crate::tuning::tuner::tables::{assemble, octave_steps, row_from, Cell, Row, Timed, SHARE};
    use std::hint::black_box;
    use std::time::Instant;

    // Synthetic 2D multi-call table workload (~64 rows x 120 cells x 4 calls each, repeated).
    let sizes = octave_steps(1, 4096, 16.0);
    let cells: Vec<Cell> = sizes
        .iter()
        .map(|&sz| {
            let of = (0..4u32)
                .map(|m| {
                    let s = sz as f64 * (1.0 + 0.1 * m as f64);
                    Timed {
                        ns: vec![(0, 2.0 * s * s), (1, 90.0 * s), (2, 160.0 * s.powf(0.85))],
                        decide: Some(35.0),
                        note: vec![],
                    }
                })
                .collect();
            Cell {
                size: sz,
                of,
                least: 0.9,
            }
        })
        .collect();

    let t0 = Instant::now();
    let mut checksum = 0usize;
    for _ in 0..200 {
        let mut rows = Vec::with_capacity(32);
        for key in 1..=32u32 {
            let pts = row_from(&cells, Some(3), 0.02, SHARE, 8);
            checksum += pts.len();
            rows.push(Row {
                key,
                sizes: sizes.clone(),
                points: pts,
                cells: Vec::new(),
            });
        }
        let flat = assemble(&rows, |_, _| false);
        checksum += black_box(flat.len());
    }
    let secs = t0.elapsed().as_secs_f64();
    println!("OPT-TUNING-08 probe: 200x32 rows+assemble={secs:.4}s checksum={checksum}");
    assert!(checksum > 0);
}

#[test]
fn test_fft_and_ntt_calm_floors() {
    use crate::utils::{FftKnobs, NttKnobs};
    // Untuned FftKnobs must NOT quarter par_fft_from/par_pair_from/par_chunk_from.
    let untuned_fft = FftKnobs {
        enabled: false,
        par_fft_grain: 8192,
        par_fft_from: 24576,
        par_pair_from: 24576,
        par_chunk_from: 6144,
        par_linear_from: 32768,
    };
    // The crate's preset differs by target (Apple's floors are higher), so its own values are the
    // reference: the least of them, with par_linear_from alone quartered.
    let preset = bigbits_fft::Tuning::preset(2);
    let expect = [
        preset.par_pair_from(),
        preset.par_fft_from(),
        preset.par_chunk_from(),
        preset.par_linear_from().map(|v| v / 4),
    ]
    .into_iter()
    .flatten()
    .min()
    .unwrap();
    assert_eq!(
        untuned_fft.calm_points(),
        expect,
        "untuned fft calm_points must not quarter non-linear floors"
    );
    // The same rule on tuned knobs, at fixed values: 6144 whole, under 32768 / 4 = 8192.
    let tuned_fft = FftKnobs {
        enabled: true,
        ..untuned_fft
    };
    assert_eq!(tuned_fft.calm_points(), 6144);

    // NttKnobs::calm() incorporates pool_from64 when wide enables the 60-bit tier below calm32.
    let base_ntt = NttKnobs {
        threads: 8,
        pool_from: 60_000,
        pool_from64: 1000,
        split_from: 4096,
        cut_light: (4096, 4),
        load_top_from: 512,
        chunk_from: 16384,
        wide: 1 << 40,
        trip: 1 << 40,
        device_from: 1 << 40,
        device_group: 128,
        device_wide: 1 << 40,
        device_native64: 0,
        device_spec_from: 1 << 40,
    };
    let calm32 = base_ntt.calm();
    assert!(calm32 > 500, "calm32={calm32}");
    let ntt_wide = NttKnobs {
        wide: 500,
        ..base_ntt
    };
    assert_eq!(ntt_wide.calm(), 499);

    // Static NN input arrays match schema widths (checked in std tests so static code holds no cfg(std)).
    assert_eq!(
        crate::utils::mul::MUL_STATIC_NET_INPUTS.len(),
        crate::tuning::schema::MUL_STATIC_NET.0 as usize
    );
    assert_eq!(
        crate::utils::mul::MID_STATIC_NET_INPUTS.len(),
        crate::tuning::schema::MID_STATIC_NET.0 as usize
    );
    assert_eq!(
        crate::utils::mul::BATCH_STATIC_NET_INPUTS.len(),
        crate::tuning::schema::BATCH_STATIC_NET.0 as usize
    );
}

#[test]
fn test_sqr_small_table_dispatch() {
    use crate::utils::mul::{
        dyn_sqr_dispatch_at, static_sqr_dispatch_at, MulDynDispatch, MulPickKnobs,
        MulStaticPickKnobs, StaticDispatch,
    };
    let make_prefer_toom = |in_w: usize, h: usize, o: usize| -> Vec<f32> {
        let mut w = vec![0.0f32; crate::utils::net::len(in_w, h, o)];
        let b = in_w * h + h + h * o;
        w[b..b + 5].copy_from_slice(&[0.0, 0.5, 5.0, 1.0, 1.0]);
        w
    };
    let tbl: [u32; 8] = [1, 0, 48, 1, 64, 2, 96, 3];
    let (mi, mh, mo) = crate::tuning::schema::MUL_NET;
    let dnet = make_prefer_toom(mi as usize, mh as usize, mo as usize);
    let dkn = MulPickKnobs {
        sqr_small: &tbl,
        toom3_sqr_leaf: 59,
        net: &dnet,
        ..MulPickKnobs::read()
    };
    assert_eq!(dyn_sqr_dispatch_at(47, &dkn), MulDynDispatch::School);
    assert_eq!(dyn_sqr_dispatch_at(48, &dkn), MulDynDispatch::Karatsuba);
    assert_eq!(dyn_sqr_dispatch_at(64, &dkn), MulDynDispatch::Toom3);
    assert_eq!(dyn_sqr_dispatch_at(96, &dkn), MulDynDispatch::Toom3);

    let (si, sh, so) = crate::tuning::schema::MUL_STATIC_NET;
    let snet = make_prefer_toom(si as usize, sh as usize, so as usize);
    let skn = MulStaticPickKnobs {
        sqr_small: &tbl,
        toom3_sqr_leaf: 59,
        net: &snet,
        ..MulStaticPickKnobs::read()
    };
    assert_eq!(static_sqr_dispatch_at(47, &skn), StaticDispatch::School);
    assert_eq!(static_sqr_dispatch_at(48, &skn), StaticDispatch::Karatsuba);
    assert_eq!(static_sqr_dispatch_at(64, &skn), StaticDispatch::Toom3);
    assert_eq!(static_sqr_dispatch_at(96, &skn), StaticDispatch::Toom3);
}

#[test]
fn test_mul_net_inputs_use_product_transform_len() {
    use crate::utils::mul::{mul_net_inputs, MulPickKnobs, MUL_NET_INPUTS};
    use crate::utils::FFT_ONE;
    let kn = MulPickKnobs {
        fft_calm: 64,
        ..MulPickKnobs::read()
    };
    let pad_i = MUL_NET_INPUTS.iter().position(|&n| n == "fft_pad").unwrap();
    let odd_i = MUL_NET_INPUTS.iter().position(|&n| n == "fft_odd").unwrap();
    for (l, s) in [(512usize, 512), (2049, 2048), (4000, 1000)] {
        let x = mul_net_inputs(l, s, l == s, &kn, || 4);
        let pts = bigbits_fft::Product::new(l, s, &FFT_ONE)
            .unwrap()
            .transform_len();
        let want_pad = (pts as f32 / (2 * (l + s)) as f32) - 1.0;
        let odd = pts >> pts.trailing_zeros();
        let want_odd = crate::utils::net::plog2(odd as u64);
        assert!(
            (x[pad_i] - want_pad).abs() < 1e-6,
            "{l}x{s}: got fft_pad {}, want {want_pad}",
            x[pad_i]
        );
        assert!(
            (x[odd_i] - want_odd).abs() < 1e-6,
            "{l}x{s}: got fft_odd {}, want {want_odd}",
            x[odd_i]
        );
    }
}

#[test]
fn test_gpu_can_zeroed_on_one_thread_and_mul_net_pool_aligned() {
    use crate::utils::mul::{
        bnm1_net_inputs, mid_net_inputs, mul_net_inputs, mul_net_pool, Bnm1PickKnobs, MidPickKnobs,
        MulPickKnobs, BNM1_NET_INPUTS, MID_NET_INPUTS, MUL_NET_INPUTS,
    };
    let kn = MulPickKnobs {
        fft_calm: 16_384,
        ntt_calm: 30_000,
        ntt_threads: 8,
        gpu_from: Some(10_000),
        ..MulPickKnobs::read()
    };
    // Aligned 2 * sum check: 2 * 8191 = 16382 < 16384 (false); 2 * 8192 = 16384 (true).
    assert!(!mul_net_pool(4096, 4095, &kn));
    assert!(mul_net_pool(4096, 4096, &kn));

    let gpu_i = MUL_NET_INPUTS.iter().position(|&n| n == "gpu_can").unwrap();
    let x8 = mul_net_inputs(6000, 6000, false, &kn, || 8);
    let x1 = mul_net_inputs(6000, 6000, false, &kn, || 1);
    assert_eq!(x8[gpu_i], 1.0);
    assert_eq!(x1[gpu_i], 0.0, "1-thread call must have gpu_can = 0");
    // Exact 1-limb GPU boundary: sum - 1 >= gpu_from (`sum == 10000` has `sum - 1 = 9999 < 10000`).
    assert_eq!(mul_net_inputs(5000, 5000, false, &kn, || 8)[gpu_i], 0.0);
    assert_eq!(mul_net_inputs(5001, 5000, false, &kn, || 8)[gpu_i], 1.0);

    let mkn = MidPickKnobs {
        fft_calm: 16_384,
        ntt_calm: 30_000,
        ntt_threads: 8,
        gpu_spec_from: Some(10_000),
        ..MidPickKnobs::read()
    };
    let mgpu_i = MID_NET_INPUTS.iter().position(|&n| n == "gpu_can").unwrap();
    assert_eq!(mid_net_inputs(5000, &mkn, || 8)[mgpu_i], 1.0);
    assert_eq!(mid_net_inputs(5000, &mkn, || 1)[mgpu_i], 0.0);
    // Exact 1-limb mid GPU boundary: `2*s + 1 >= gpu_spec_from` (`s = 4999` -> `9999 < 10000`, `s = 5000` -> `10001`).
    assert_eq!(mid_net_inputs(4999, &mkn, || 8)[mgpu_i], 0.0);

    let bkn = Bnm1PickKnobs {
        fft_calm: 16_384,
        ntt_calm: 30_000,
        ntt_threads: 8,
        gpu_spec_from: Some(10_000),
        ..Bnm1PickKnobs::read()
    };
    let bgpu_i = BNM1_NET_INPUTS
        .iter()
        .position(|&n| n == "gpu_can")
        .unwrap();
    assert_eq!(bnm1_net_inputs(10_000, 12_288, &bkn, || 8)[bgpu_i], 1.0);
    assert_eq!(bnm1_net_inputs(10_000, 12_288, &bkn, || 1)[bgpu_i], 0.0);

    // `div_net_pool` gates `threads()` so small divisions never touch rayon's pool.
    let dkn = crate::utils::div::DivKnobs {
        fft_calm: 16_384,
        ntt_calm: 30_000,
        ..crate::utils::div::DivKnobs::read()
    };
    assert!(!crate::utils::div::div_net_pool(100, 100, &dkn));
    let small_div = crate::utils::div::div_net_inputs(100, 100, false, &dkn, || {
        panic!("small division must not query pool_width")
    });
    assert_eq!(small_div[12], 0.0);
    assert!(crate::utils::div::div_net_pool(5000, 5000, &dkn));
    let big_div = crate::utils::div::div_net_inputs(5000, 5000, false, &dkn, || 8);
    assert!(big_div[12] > 0.0);
}

#[test]
fn test_all_net_pool_helpers_match_engine_arguments() {
    use crate::utils::div::{
        bz_top_net_pool, div_net_pool, div_rem_bnm1_spec_len, BzTopKnobs, DivKnobs,
    };
    use crate::utils::mul::{
        batch_facts_at, batch_fft_points, batch_ntt_work, bnm1_fft_points, bnm1_net_pool,
        fft_batch_shape, mid_fft_points, mid_net_pool, mid_ntt_len, mul_fft_points, mul_net_pool,
        mul_ntt_coefs, nr_quo_shared_fft_points, nr_quo_shared_plan_len, ntt_batch_shape,
        BatchKnobs, Bnm1PickKnobs, Coef, Form, MidPickKnobs, MulPickKnobs, HI_MUL_GUARD_LIMBS,
    };

    // 1. `mul_net_pool` agrees with `fft_tuning(mul_fft_points(l, s))` and `ntt_tuning(mul_ntt_coefs(l, s))`.
    for &(l, s) in &[(64usize, 64usize), (500, 500), (4096, 4095), (5001, 5000)] {
        let fft_pts = mul_fft_points(l, s);
        let ntt_coefs = mul_ntt_coefs(l, s);
        let base = MulPickKnobs {
            fft_calm: usize::MAX,
            ntt_calm: usize::MAX,
            gpu_from: None,
            ..MulPickKnobs::read()
        };
        assert!(!mul_net_pool(
            l,
            s,
            &MulPickKnobs {
                fft_calm: fft_pts + 1,
                ..base
            }
        ));
        assert!(mul_net_pool(
            l,
            s,
            &MulPickKnobs {
                fft_calm: fft_pts,
                ..base
            }
        ));
        assert!(!mul_net_pool(
            l,
            s,
            &MulPickKnobs {
                ntt_calm: ntt_coefs,
                ..base
            }
        ));
        assert!(mul_net_pool(
            l,
            s,
            &MulPickKnobs {
                ntt_calm: ntt_coefs - 1,
                ..base
            }
        ));
        assert!(!mul_net_pool(
            l,
            s,
            &MulPickKnobs {
                gpu_from: Some(ntt_coefs + 1),
                ..base
            }
        ));
        assert!(mul_net_pool(
            l,
            s,
            &MulPickKnobs {
                gpu_from: Some(ntt_coefs),
                ..base
            }
        ));
    }

    // 2. `mid_net_pool` agrees with `fft_mid_mul_dyn` (`4*s`) and `ntt_mid_mul_dyn` (`2*s + 1`).
    for &s in &[64usize, 500, 4096] {
        let fft_pts = mid_fft_points(s);
        let ntt_coefs = mid_ntt_len(s);
        let base = MidPickKnobs {
            fft_calm: usize::MAX,
            ntt_calm: usize::MAX,
            gpu_spec_from: None,
            ..MidPickKnobs::read()
        };
        assert!(!mid_net_pool(
            s,
            &MidPickKnobs {
                fft_calm: fft_pts + 1,
                ..base
            }
        ));
        assert!(mid_net_pool(
            s,
            &MidPickKnobs {
                fft_calm: fft_pts,
                ..base
            }
        ));
        assert!(!mid_net_pool(
            s,
            &MidPickKnobs {
                ntt_calm: ntt_coefs,
                ..base
            }
        ));
        assert!(mid_net_pool(
            s,
            &MidPickKnobs {
                ntt_calm: ntt_coefs - 1,
                ..base
            }
        ));
        assert!(!mid_net_pool(
            s,
            &MidPickKnobs {
                gpu_spec_from: Some(ntt_coefs + 1),
                ..base
            }
        ));
        assert!(mid_net_pool(
            s,
            &MidPickKnobs {
                gpu_spec_from: Some(ntt_coefs),
                ..base
            }
        ));
    }

    // 3. `bnm1_net_pool` agrees with `CyclicFft` (`2*m`), `SqrFold` (`4*a_len` / `2*a_len`),
    // and `CyclicNtt` (`m` / `gpu_spec_from` when `ntt_can`).
    for &(a_len, m, ntt_can) in &[
        (100usize, 8192usize, true),
        (4096, 6144, true),
        (100, 8192, false),
    ] {
        let fft_pts = bnm1_fft_points(m).max(mul_fft_points(a_len, a_len));
        let ntt_coefs = if ntt_can {
            mul_ntt_coefs(a_len, a_len).max(m)
        } else {
            mul_ntt_coefs(a_len, a_len)
        };
        let base = Bnm1PickKnobs {
            fft_calm: usize::MAX,
            ntt_calm: usize::MAX,
            gpu_spec_from: None,
            ..Bnm1PickKnobs::read()
        };
        assert!(!bnm1_net_pool(
            a_len,
            m,
            ntt_can,
            &Bnm1PickKnobs {
                fft_calm: fft_pts + 1,
                ..base
            }
        ));
        assert!(bnm1_net_pool(
            a_len,
            m,
            ntt_can,
            &Bnm1PickKnobs {
                fft_calm: fft_pts,
                ..base
            }
        ));
        assert!(!bnm1_net_pool(
            a_len,
            m,
            ntt_can,
            &Bnm1PickKnobs {
                ntt_calm: ntt_coefs,
                ..base
            }
        ));
        assert!(bnm1_net_pool(
            a_len,
            m,
            ntt_can,
            &Bnm1PickKnobs {
                ntt_calm: ntt_coefs - 1,
                ..base
            }
        ));
        assert_eq!(
            bnm1_net_pool(
                a_len,
                m,
                ntt_can,
                &Bnm1PickKnobs {
                    gpu_spec_from: Some(m),
                    ..base
                }
            ),
            ntt_can
        );
    }

    // 4. `batch_net_pool` agrees with `fft_tuning(batch_fft_points)`, `ntt_tuning(batch_ntt_work)`,
    // and `ntt_batch_dyn` (`gpu_spec_from` at `ntt.digits`).
    let x0 = vec![u64::MAX; 128];
    let x1 = vec![u64::MAX; 128];
    let inputs = [&x0[..], &x1[..]];
    let forms = [
        Form::<2>::zero()
            .with::<0, 0>(Coef::ONE)
            .with::<0, 1>(Coef {
                sh: 128,
                neg: false,
            }),
        Form::<2>::zero().with::<1, 1>(Coef::ONE),
    ];
    let full = [usize::MAX; 2];
    let fft_s = fft_batch_shape(&inputs, &forms);
    let ntt_s = ntt_batch_shape(&inputs, &forms);
    let b_fft_pts = batch_fft_points(fft_s.digits).max(mul_fft_points(128, 128));
    let b_ntt_work = batch_ntt_work(ntt_s.digits, 2, 2).max(mul_ntt_coefs(128, 128));
    let b_base = BatchKnobs {
        terms_to: 0,
        sparse_to: 0,
        par: (usize::MAX, usize::MAX),
        gpu_from: None,
        gpu_spec_from: None,
        ..BatchKnobs::read()
    };
    assert!(
        !batch_facts_at(
            &inputs,
            &forms,
            &full,
            &BatchKnobs {
                par: (b_fft_pts + 1, usize::MAX),
                ..b_base
            }
        )[0]
        .pool
    );
    assert!(
        batch_facts_at(
            &inputs,
            &forms,
            &full,
            &BatchKnobs {
                par: (b_fft_pts, usize::MAX),
                ..b_base
            }
        )[0]
        .pool
    );
    assert!(
        !batch_facts_at(
            &inputs,
            &forms,
            &full,
            &BatchKnobs {
                par: (usize::MAX, b_ntt_work),
                ..b_base
            }
        )[0]
        .pool
    );
    assert!(
        batch_facts_at(
            &inputs,
            &forms,
            &full,
            &BatchKnobs {
                par: (usize::MAX, b_ntt_work - 1),
                ..b_base
            }
        )[0]
        .pool
    );
    assert!(
        !batch_facts_at(
            &inputs,
            &forms,
            &full,
            &BatchKnobs {
                gpu_from: Some(b_ntt_work + 1),
                ..b_base
            }
        )[0]
        .pool
    );
    assert!(
        batch_facts_at(
            &inputs,
            &forms,
            &full,
            &BatchKnobs {
                gpu_from: Some(b_ntt_work),
                ..b_base
            }
        )[0]
        .pool
    );
    assert!(
        !batch_facts_at(
            &inputs,
            &forms,
            &full,
            &BatchKnobs {
                gpu_spec_from: Some(ntt_s.digits as usize + 1),
                ..b_base
            }
        )[0]
        .pool
    );
    assert!(
        batch_facts_at(
            &inputs,
            &forms,
            &full,
            &BatchKnobs {
                gpu_spec_from: Some(ntt_s.digits as usize),
                ..b_base
            }
        )[0]
        .pool
    );

    // 5. `bz_top_net_pool` agrees with `mul_net_pool(ceil(d/2), floor(d/2))`.
    for &d in &[200usize, 1729, 5000] {
        let (lo, hi) = (d / 2, d - d / 2);
        let fft_pts = mul_fft_points(hi, lo);
        let ntt_coefs = mul_ntt_coefs(hi, lo);
        let bz_base = BzTopKnobs {
            fft_calm: usize::MAX,
            ntt_calm: usize::MAX,
            gpu_from: None,
            ..BzTopKnobs::read()
        };
        assert!(!bz_top_net_pool(
            d,
            &BzTopKnobs {
                fft_calm: fft_pts + 1,
                ..bz_base
            }
        ));
        assert!(bz_top_net_pool(
            d,
            &BzTopKnobs {
                fft_calm: fft_pts,
                ..bz_base
            }
        ));
        assert!(!bz_top_net_pool(
            d,
            &BzTopKnobs {
                ntt_calm: ntt_coefs,
                ..bz_base
            }
        ));
        assert!(bz_top_net_pool(
            d,
            &BzTopKnobs {
                ntt_calm: ntt_coefs - 1,
                ..bz_base
            }
        ));
        assert!(!bz_top_net_pool(
            d,
            &BzTopKnobs {
                gpu_from: Some(ntt_coefs + 1),
                ..bz_base
            }
        ));
        assert!(bz_top_net_pool(
            d,
            &BzTopKnobs {
                gpu_from: Some(ntt_coefs),
                ..bz_base
            }
        ));
    }

    // 6. `div_net_pool` agrees with the exact union of eligible BZ + NR engine arguments.
    let d_base = DivKnobs {
        bz_leaf: 91,
        fft_calm: usize::MAX,
        ntt_calm: usize::MAX,
        gpu_from: None,
        gpu_spec_from: None,
        ..DivKnobs::read()
    };
    for &(q, d) in &[(1016usize, 4usize), (1000, 100), (2000, 12_000)] {
        let h = q / 2 + 1;
        let mid_s = h + 1;
        let quo_plan = nr_quo_shared_plan_len((2 * h + 1).min(h + 2 + HI_MUL_GUARD_LIMBS), h + 3);
        let fft_pts = mul_fft_points(q, d)
            .max(mid_fft_points(mid_s))
            .max(nr_quo_shared_fft_points(quo_plan));
        let ntt_coefs = mul_ntt_coefs(q, d).max(mid_ntt_len(mid_s)).max(quo_plan);
        let gpu_prod = mul_ntt_coefs(q, d).max(quo_plan);
        let gpu_spec = mid_ntt_len(mid_s).max(div_rem_bnm1_spec_len(q, d));
        assert!(!div_net_pool(
            q,
            d,
            &DivKnobs {
                fft_calm: fft_pts + 1,
                ..d_base
            }
        ));
        assert!(div_net_pool(
            q,
            d,
            &DivKnobs {
                fft_calm: fft_pts,
                ..d_base
            }
        ));
        assert!(!div_net_pool(
            q,
            d,
            &DivKnobs {
                ntt_calm: ntt_coefs,
                ..d_base
            }
        ));
        assert!(div_net_pool(
            q,
            d,
            &DivKnobs {
                ntt_calm: ntt_coefs - 1,
                ..d_base
            }
        ));
        assert!(!div_net_pool(
            q,
            d,
            &DivKnobs {
                gpu_from: Some(gpu_prod + 1),
                ..d_base
            }
        ));
        assert!(div_net_pool(
            q,
            d,
            &DivKnobs {
                gpu_from: Some(gpu_prod),
                ..d_base
            }
        ));
        assert!(!div_net_pool(
            q,
            d,
            &DivKnobs {
                gpu_spec_from: Some(gpu_spec + 1),
                ..d_base
            }
        ));
        assert!(div_net_pool(
            q,
            d,
            &DivKnobs {
                gpu_spec_from: Some(gpu_spec),
                ..d_base
            }
        ));
    }
}

#[cfg(feature = "tune")]
#[test]
fn test_schema_and_tuner_dag_acyclic_and_ordered() {
    let schema = tuning::schema();
    // Every `after` edge must point to a strictly earlier section in `SCHEMA` (implies acyclic).
    let pos: std::collections::HashMap<&str, usize> = schema
        .iter()
        .enumerate()
        .map(|(i, s)| (s.name, i))
        .collect();
    for (i, s) in schema.iter().enumerate() {
        for &dep in s.after {
            let j = *pos
                .get(dep)
                .unwrap_or_else(|| panic!("unknown dep `{dep}` in `{}`", s.name));
            assert!(
                j < i,
                "DAG cycle or misordered dep: `{}` ({i}) depends on `{dep}` ({j})",
                s.name
            );
        }
    }
    // Registered tuner sections must also respect topological order of `SCHEMA`.
    let tuner_pos: std::collections::HashMap<&str, usize> =
        crate::tuning::tuner::sections::sections()
            .into_iter()
            .enumerate()
            .map(|(i, s)| (s.name, i))
            .collect();
    for s in schema {
        if let Some(&ti) = tuner_pos.get(s.name) {
            for &dep in s.after {
                if let Some(&tj) = tuner_pos.get(dep) {
                    assert!(
                        tj < ti,
                        "tuner section `{}` ({ti}) runs before dependency `{dep}` ({tj})",
                        s.name
                    );
                }
            }
        }
    }
}

#[cfg(feature = "tune")]
pub(super) mod random {
    //! The random-knob test (docs/tuning_system.md, "Validation" 1): invariant 1 as a test. Every
    //! value in a knob's valid range must give correct results, so for each knob vector the
    //! sections' checks run their operations against the suite's oracles.

    use super::*;
    use rand::rngs::StdRng;
    use rand::{Rng, SeedableRng};

    /// One section's check: operations of that section, against oracles, under the live knobs.
    pub(crate) type Check = fn(&mut StdRng);

    /// Each migrated section adds its check here.
    pub(crate) const SECTION_CHECKS: &[(&str, Check)] = &[
        ("base", crate::tests::test_mul::base_random_knob_check),
        ("fft", crate::tests::test_mul::fft_random_knob_check),
        ("ntt", crate::tests::test_mul::ntt_random_knob_check),
        ("mul", crate::tests::test_mul::random_knob_check),
        ("batch", crate::tests::test_batch::random_knob_check),
        ("div", crate::tests::test_div::random_knob_check),
        ("sqrt", crate::tests::test_sqrt::random_knob_check),
        ("bin_split", crate::tests::test_bin_split::random_knob_check),
        ("series", crate::tests::test_series::random_knob_check),
        (
            "consts",
            crate::tests::test_bin_split::consts_random_knob_check,
        ),
        (
            "exp, ln, ln_pick, agm, theta",
            crate::tests::test_trans::random_knob_check,
        ),
    ];

    /// Sampling caps for integer knobs, by path: random values stay at or below the cap so that
    /// they fall among the checks' sizes; the knob's true maximum is still tried as an extreme.
    pub(crate) const CAPS: &[(&str, u64)] = &[
        ("base.prim_adx", 64),
        ("base.limb_adx", 64),
        ("base.mid_row_min", 64),
        ("base.four_row_max", 64),
        ("base.sqr_doubled_max", 64),
        ("base.simd_mul_min", 96),
        ("base.simd_sqr_min", 96),
        ("base.simd_mid_min", 96),
        ("base.simd_hi_min", 96),
        ("mul.chunking_karatsuba", 300),
        ("mul.kara", 200),
        ("mul.sqr_small", 200),
        ("div_small.dyn_small", 300),
        ("div_small.dyn_rem_small", 300),
        ("batch.terms_to", 300),
        ("batch.sparse_to", 300),
        ("batch.static_terms_to", 300),
        ("fft.par_fft_grain", 16384),
        ("fft.par_fft_from", 65536),
        ("fft.par_pair_from", 65536),
        ("fft.par_chunk_from", 65536),
        ("fft.par_linear_from", 65536),
        ("ntt.threads", 16),
        ("ntt.pool_from", 65536),
        ("ntt.pool_from64", 65536),
        ("ntt.split_from", 8192),
        ("ntt.cut_light_least", 8192),
        ("ntt.cut_light_count", 64),
        ("ntt.load_top_from", 8192),
        ("ntt.chunk_from", 65536),
        ("ntt.wide", 65536),
        ("ntt.trip", 4096),
        ("mul.karatsuba_sqr", 300),
        ("mul.toom3_leaf", 300),
        ("mul.toom3_sqr_leaf", 300),
        ("mul_floors.dyn_partial_mul", 600),
        ("mul_floors.static_partial_mul", 600),
        ("mul_floors.dyn_partial_sqr", 600),
        ("mul_floors.static_partial_sqr", 600),
        ("mul.hi_mul_row", 300),
        ("mul.hi_sqr_row", 300),
        ("mul.mid_floor", 300),
        ("mul.mid_static_floor", 300),
        ("mul_floors.bnm1_floor", 300),
        ("div.knuth", 300),
        ("div.bz", 300),
        ("div.static_div_karatsuba_ntt_nr_bz", 600),
        ("div.static_div_rem_karatsuba_ntt_nr_bz", 600),
        ("div.dyn_rcp_knuth_nr", 300),
        ("div.static_rcp_knuth_nr", 300),
        ("sqrt.leaf", 48),
        ("sqrt.dyn_rem", 48),
        ("sqrt.dyn_only", 48),
        ("sqrt.dyn_approx", 48),
        ("sqrt.static_rem", 48),
        ("sqrt.static_only", 48),
        ("sqrt.static_approx", 48),
        ("sqrt.dyn_wrapped_rem", 320),
        ("sqrt.dyn_rcp_carry", 320),
        ("bin_split.dyn_bbp_leaf_limbs", 600),
        ("bin_split.static_bbp_leaf_limbs", 600),
        ("bin_split.dyn_engel_leaf_limbs", 600),
        ("bin_split.static_engel_leaf_limbs", 600),
        ("bin_split.dyn_hyper_leaf_limbs", 600),
        ("bin_split.dyn_hyper_leaf_terms", 64),
        ("bin_split.static_hyper_leaf_limbs", 600),
        ("bin_split.static_hyper_leaf_terms", 64),
        ("bin_split.dyn_par", 512),
        ("series.horner_limbs", 64),
        ("series.horner_terms", 64),
        ("consts.dyn_ln2_par", 1100),
        ("consts.dyn_ln2_par_half", 1100),
        ("consts.dyn_pi_par", 1100),
        ("consts.dyn_pi_par_half", 1100),
        ("theta.dyn_par_limbs", 64),
        ("agm.dyn_tail_terms", 19),
        ("agm.static_tail_terms", 19),
        ("exp.dyn_chunk_par_work", 4096),
        ("exp.dyn_chunk_min_bits", 64),
        ("exp.static_chunk_min_bits", 64),
        ("ln.dyn_chunk_min_bits", 64),
        ("ln.static_chunk_min_bits", 64),
        ("ln.dyn_chunk_par_work", 4096),
        ("ln.static_agm_limbs", 64),
    ];
    const DEFAULT_CAP: u64 = 1024;

    fn cap(path: &str) -> u64 {
        CAPS.iter()
            .find(|(p, _)| *p == path)
            .map_or(DEFAULT_CAP, |&(_, c)| c)
    }

    // A table's algorithms and inputs.
    fn table_ty(k: &Knob) -> (&'static [Alg], u8) {
        match k.ty {
            Ty::Table { algs, inputs, .. } => (algs, inputs),
            _ => unreachable!("only table knobs have a table range"),
        }
    }

    // A network knob's number of weights.
    fn net_weights(k: &Knob) -> usize {
        match k.ty {
            Ty::Net {
                inputs,
                hidden,
                outputs,
            } => crate::tuning::schema_types::net_len(inputs, hidden, outputs),
            _ => unreachable!("only network knobs have a network's range"),
        }
    }

    // One change point (or row entry) for algorithm `a` at size `n`, in the table's layout.
    fn point(inputs: u8, n: u32, l: u32, a: u32) -> Vec<u32> {
        if inputs == 1 {
            vec![n, a]
        } else {
            vec![n, l, a]
        }
    }

    fn low(k: &Knob) -> Value {
        match k.valid {
            Range::Int { min, .. } => Value::Int(min),
            Range::Float { min, .. } => Value::Float(min),
            Range::Bool => Value::Bool(false),
            // The first algorithm everywhere.
            Range::Table => {
                let (algs, inputs) = table_ty(k);
                Value::Table(point(inputs, algs[0].min, algs[0].min, 0))
            }
            // Every logit zero: the first algorithm that can run.
            Range::Net => Value::Net(vec![0.0; net_weights(k)]),
        }
    }

    fn high(k: &Knob, path: &str, capped: bool) -> Value {
        match k.valid {
            Range::Int { min, max } => Value::Int(if capped {
                max.min(cap(path).max(min))
            } else {
                max
            }),
            Range::Float { min, max } => Value::Float(if capped {
                max.min(min.max(1.0) * 1e3)
            } else {
                max
            }),
            Range::Bool => Value::Bool(true),
            // The last algorithm wherever it is eligible, the first below.
            Range::Table => {
                let (algs, inputs) = table_ty(k);
                let last = algs.len() - 1;
                let mut t = point(inputs, algs[0].min, algs[0].min, 0);
                t.extend(point(
                    inputs,
                    algs[last].min.max(algs[0].min + 1),
                    algs[last].min.max(algs[0].min + 1),
                    last as u32,
                ));
                Value::Table(t)
            }
            // Weights of both signs, large; at the maximum the logits overflow and compare with
            // nothing, which is still a pick that can run.
            Range::Net => Value::Net(
                (0..net_weights(k))
                    .map(|i| {
                        if capped {
                            [1e3, -1e3][i % 2]
                        } else {
                            [f32::MAX, f32::MIN][i % 3 % 2]
                        }
                    })
                    .collect(),
            ),
        }
    }

    // A random valid table: a few rows (two inputs) or change points (one), ascending, each pick
    // eligible at its size.
    fn random_table(k: &Knob, path: &str, rng: &mut StdRng) -> Value {
        let (algs, inputs) = table_ty(k);
        let top = cap(path).max(8) as u32;
        let mut sizes: Vec<u32> = (0..rng.gen_range(1..5))
            .map(|_| rng.gen_range(algs[0].min..top))
            .collect();
        sizes.push(algs[0].min);
        sizes.sort_unstable();
        sizes.dedup();
        let mut t = Vec::new();
        for (i, &n) in sizes.iter().enumerate() {
            let ok: Vec<u32> = (0..algs.len() as u32)
                .filter(|&a| algs[a as usize].min <= n)
                .collect();
            let pick = |rng: &mut StdRng| {
                if i == 0 {
                    0
                } else {
                    ok[rng.gen_range(0..ok.len())]
                }
            };
            if inputs == 1 {
                t.extend([n, pick(rng)]);
            } else {
                let mut ls: Vec<u32> = (0..rng.gen_range(1..4))
                    .map(|_| rng.gen_range(n..n.saturating_mul(4).max(n + 1)))
                    .collect();
                ls.push(n);
                ls.sort_unstable();
                ls.dedup();
                for l in ls {
                    t.extend([n, l, pick(rng)]);
                }
            }
        }
        Value::Table(t)
    }

    fn random(k: &Knob, path: &str, rng: &mut StdRng) -> Value {
        match k.valid {
            Range::Int { min, max } => {
                let hi = max.min(cap(path).max(min));
                // Log-uniform, so small values (where algorithms switch) are well covered.
                let (a, b) = ((min as f64 + 1.0).ln(), (hi as f64 + 1.0).ln());
                let v = (rng.gen_range(a..=b).exp() - 1.0).round() as u64;
                Value::Int(v.clamp(min, hi))
            }
            Range::Float { min, max } => {
                let hi = max.min(min.max(1.0) * 1e3);
                Value::Float(rng.gen_range(min..=hi))
            }
            Range::Bool => Value::Bool(rng.gen()),
            Range::Table => random_table(k, path, rng),
            Range::Net => Value::Net(
                (0..net_weights(k))
                    .map(|_| rng.gen_range(-2.0f32..2.0))
                    .collect(),
            ),
        }
    }

    fn knobs() -> Vec<(&'static str, &'static Knob)> {
        PATHS
            .iter()
            .map(|&p| (p, tuning::knob(p).unwrap()))
            .collect()
    }

    /// The knob vectors to try, each as `(name, values)`: everything low, everything high (capped
    /// and true maxima), the defaults, each knob alone at each extreme, then random vectors.
    fn vectors(seed: u64, n: usize) -> Vec<(String, Vec<Value>)> {
        let ks = knobs();
        let default: Vec<Value> = PATHS.iter().map(|p| tuning::get(p).unwrap()).collect();
        let mut out = vec![
            ("defaults".to_string(), default.clone()),
            (
                "everything low".to_string(),
                ks.iter().map(|(_, k)| low(k)).collect(),
            ),
            (
                "everything high".to_string(),
                ks.iter().map(|(p, k)| high(k, p, true)).collect(),
            ),
            (
                "everything at its maximum".to_string(),
                ks.iter().map(|(p, k)| high(k, p, false)).collect(),
            ),
        ];
        for (i, (p, k)) in ks.iter().enumerate() {
            for (what, v) in [
                ("low", low(k)),
                ("high", high(k, p, true)),
                ("max", high(k, p, false)),
            ] {
                let mut vec = default.clone();
                vec[i] = v;
                out.push((format!("{p} {what}"), vec));
            }
        }
        // Exercise School -> Kara -> Toom3 -> Model transitions inside recursive small squares.
        if let Some(i) = tuning::index("mul.sqr_small") {
            let mut vec = default.clone();
            vec[i] = Value::Table(vec![1, 0, 12, 1, 24, 2, 100, 3]);
            out.push(("mul.sqr_small multi-tier".to_string(), vec));
        }
        let mut rng = StdRng::seed_from_u64(seed);
        for r in 0..n {
            out.push((
                format!("random {r}"),
                ks.iter().map(|(p, k)| random(k, p, &mut rng)).collect(),
            ));
        }
        out
    }

    fn spec_of(values: &[Value]) -> String {
        PATHS
            .iter()
            .zip(values)
            .map(|(p, v)| format!("{p}={}", v.text()))
            .collect::<Vec<_>>()
            .join(";")
    }

    fn env_u64(name: &str, default: u64) -> u64 {
        std::env::var(name)
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(default)
    }

    /// Runs every vector in this process. Only `random_knobs_child` may call it.
    fn run_vectors() {
        let seed = env_u64("BIGBITS_KNOB_SEED", 0x5eed);
        let list = match std::env::var("BIGBITS_KNOB_VECTOR") {
            Ok(spec) => {
                tuning::apply(&spec).expect("BIGBITS_KNOB_VECTOR is a valid spec");
                let v: Vec<Value> = PATHS.iter().map(|p| tuning::get(p).unwrap()).collect();
                tuning::reset();
                vec![("replayed".to_string(), v)]
            }
            Err(_) => vectors(seed, env_u64("BIGBITS_KNOB_VECTORS", 12) as usize),
        };
        for (name, values) in &list {
            let spec = spec_of(values);
            // Named first: a stack overflow aborts the process before catch_unwind can report.
            eprintln!("random-knob vector `{name}`: BIGBITS_KNOB_VECTOR='{spec}'");
            tuning::apply(&spec).unwrap_or_else(|e| panic!("vector {name}: {e}"));
            // The inputs depend only on the seed and the knob values, so a replay reproduces them.
            let vector_seed = seed ^ crate::tuning::hash::fnv1a(spec.bytes());
            for (section, check) in SECTION_CHECKS {
                let mut rng = StdRng::seed_from_u64(vector_seed);
                let result =
                    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| check(&mut rng)));
                if let Err(e) = result {
                    eprintln!(
                        "random-knob failure in section `{section}`, vector `{name}`; replay with"
                    );
                    eprintln!("BIGBITS_KNOB_VECTOR='{spec}' BIGBITS_KNOB_SEED={seed}");
                    std::panic::resume_unwind(e);
                }
            }
            tuning::reset();
        }
        println!(
            "random-knob vectors passed: {} vectors x {} sections",
            list.len(),
            SECTION_CHECKS.len()
        );

        // BUG-TUNING-12: verify exact sqrt / sqrt_only check_items agree across Binomial vs
        // Zimmermann (proving sqrt_only hashes only promised root outputs, not input workspace).
        let set_sqrt_cutoffs = |v: u64| {
            for p in [
                "sqrt.leaf",
                "sqrt.dyn_rem",
                "sqrt.dyn_only",
                "sqrt.static_rem",
                "sqrt.static_only",
            ] {
                tuning::set(p, Value::Int(v)).unwrap();
            }
        };
        set_sqrt_cutoffs(3);
        let zimm = tuning::snapshot();
        set_sqrt_cutoffs(10_000);
        let binom = tuning::snapshot();
        let rounds = crate::tuning::tuner::check::compare(
            &zimm,
            &binom,
            crate::tuning::tuner::measure::Level::Quick,
            &|it| {
                it.section == "sqrt"
                    && (it.name.ends_with(" 32") || it.name.ends_with(" 200"))
                    && crate::tuning::tuner::check::exact(&it.name)
            },
        );
        assert_eq!(rounds.len(), 8, "expected 4 exact sqrt modes x 2 sizes");
        let v = crate::tuning::tuner::check::verdict(&rounds, 1.0);
        assert!(
            v.differ.is_empty(),
            "exact sqrt/sqrt_only hashes differed between Zimmermann and Binomial: {:?}",
            v.differ
        );
        tuning::reset();
    }

    // Starts `random_knobs_child` in its own process, so no other test runs while knobs change.
    // BIGBITS_KNOB_SEED, BIGBITS_KNOB_VECTORS (random vectors, default 12) and
    // BIGBITS_KNOB_VECTOR (one spec to replay) pass through.
    #[test]
    fn random_knobs() {
        let out = std::process::Command::new(std::env::current_exe().unwrap())
            .args([
                "tests::test_tuning::random::random_knobs_child",
                "--exact",
                "--ignored",
            ])
            .args(["--test-threads=1", "--nocapture"])
            .env("BIGBITS_KNOB_CHILD", "1")
            .output()
            .expect("start the random-knob child");
        let stdout = String::from_utf8_lossy(&out.stdout);
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(
            out.status.success(),
            "random-knob child failed:\n{stdout}\n{stderr}"
        );
        assert!(
            stdout.contains("random-knob vectors passed"),
            "the child ran no vectors:\n{stdout}\n{stderr}"
        );
    }

    #[test]
    #[ignore = "run by random_knobs in its own process"]
    fn random_knobs_child() {
        if std::env::var("BIGBITS_KNOB_CHILD").is_err() {
            return; // run directly with --ignored, other tests may be running
        }
        // Static entries keep [u64; N] buffers on the stack, and extreme knobs recurse deeply
        // (Karatsuba down to a few limbs), so the vectors run on a thread with a large stack.
        std::thread::Builder::new()
            .stack_size(1 << 30)
            .spawn(run_vectors)
            .unwrap()
            .join()
            .unwrap_or_else(|e| std::panic::resume_unwind(e));
    }
}
