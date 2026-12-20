//! Each section's tuner, in dependency order: what it measures (fits and sweeps), its dispatch
//! tables, and what it fits again once those are in force, plus the declarative `--net` registry
//! (`NETS`) used by the CLI parser, dispatcher, and help formatter.

pub mod agm;
pub mod base;
pub mod batch;
pub mod batch_net;
pub mod bin_split;
pub mod bnm1_net;
pub mod bz_top_net;
pub mod div;
pub mod div_net;
pub mod fft;
pub mod ln_net;
pub mod mid_net;
pub mod mul;
pub mod mul_net;
pub mod ntt;
pub mod rect_len;
pub mod series;
pub mod series_net;
pub mod sqrt;
pub mod trans;

use super::council::Trained;
use super::measure::Level;
use super::out::Tuned;
use std::path::Path;

pub type Tune = fn(Level) -> Vec<Tuned>;
/// A dispatch table's measurement: its change points and its evidence.
pub type Table = fn(Level) -> (Vec<u32>, String);
pub type NetReport = fn(Level, bool, Option<&Path>) -> Result<Trained, String>;
pub type NetCollect = fn(Level, &Path) -> Result<(), String>;

/// A section's tuner, in the order the tune loop runs it: `tune`; then each of its dispatch
/// tables (the knob's key and its measurement), under `tune`'s values; then `late`, under the tables.
pub struct SectionTuner {
    pub name: &'static str,
    pub tune: Tune,
    pub tables: &'static [(&'static str, Table)],
    pub late: Option<Tune>,
}

const fn plain(name: &'static str, tune: Tune) -> SectionTuner {
    SectionTuner {
        name,
        tune,
        tables: &[],
        late: None,
    }
}

/// Declarative descriptor for a `--net` CLI subcommand (`<cmd> --net ...`).
pub struct NetTuner {
    pub cmd: &'static str,
    pub section: &'static str,
    pub allow_set: bool,
    pub missing_net_hint: Option<&'static str>,
    pub help: &'static str,
    pub report: NetReport,
    pub collect: NetCollect,
}

const fn net_cmd(
    cmd: &'static str,
    section: &'static str,
    help: &'static str,
    report: NetReport,
    collect: NetCollect,
) -> NetTuner {
    NetTuner {
        cmd,
        section,
        allow_set: false,
        missing_net_hint: None,
        help,
        report,
        collect,
    }
}

/// Every `--net` subcommand, in dependency order. Single source of truth for CLI parsing,
/// dispatch, and `--help` output.
pub const NETS: &[NetTuner] = &[
    net_cmd(
        "mul",
        "mul_pick",
        "dynamic product/square pick network (mul_pick.net, 5-way: School/Kara/Toom3/FFT/NTT)",
        mul_net::report,
        mul_net::collect,
    ),
    net_cmd(
        "mul-static",
        "mul_static_pick",
        "static (`no_std`) product/square pick network (mul_static_pick.net, 5-way)",
        mul_net::report_static,
        mul_net::collect_static,
    ),
    net_cmd(
        "mid",
        "mid_pick",
        "dynamic middle-product pick network (mid_pick.net, 3-way: School/FFT/NTT)",
        mid_net::report,
        mid_net::collect,
    ),
    net_cmd(
        "mid-static",
        "mid_static_pick",
        "static (`no_std`) middle-product pick network (mid_static_pick.net, 3-way)",
        mid_net::report_static,
        mid_net::collect_static,
    ),
    net_cmd(
        "bnm1",
        "bnm1_pick",
        "dynamic cyclic-square mod B^m - 1 pick network (bnm1_pick.net, 3-way)",
        bnm1_net::report,
        bnm1_net::collect,
    ),
    NetTuner {
        missing_net_hint: Some(
            "batch: only `batch --net ...` (the section is tuned by `tune batch`, its network by `tune batch_pick`)",
        ),
        ..net_cmd(
            "batch",
            "batch_pick",
            "dynamic batch pick network (batch_pick.net, 4-way: Terms/FFT/NTT/Apart)",
            batch_net::report,
            batch_net::collect,
        )
    },
    net_cmd(
        "batch-static",
        "batch_static_pick",
        "static (`no_std`) batch pick network (batch_static_pick.net, 3-way)",
        batch_net::report_static,
        batch_net::collect_static,
    ),
    net_cmd(
        "bz-top",
        "bz_top_pick",
        "dynamic BZ top-block pick network (bz_top_pick.net, 2-way: Knuth/Padded)",
        bz_top_net::report,
        bz_top_net::collect,
    ),
    net_cmd(
        "division",
        "div_pick",
        "dynamic division pick network (div_pick.net, 3-way: Knuth/BZ/NR)",
        div_net::report,
        div_net::collect,
    ),
    NetTuner {
        missing_net_hint: Some("rect: only `rect --net ...` (its network is tuned by `tune rect_len`)"),
        ..net_cmd(
            "rect",
            "rect_len",
            "rect block length network (rect_len.net, 20-rung ladder)",
            rect_len::report,
            rect_len::collect,
        )
    },
    NetTuner {
        allow_set: true,
        missing_net_hint: Some(
            "series: only `series --net ...` (the series has no equations since 2026-12-01; the section is tuned by `tune series`)",
        ),
        ..net_cmd(
            "series",
            "series",
            "series pick network (series.pick_net, 3-way: Horner/Rect/BinSplit)",
            series_net::report,
            series_net::collect,
        )
    },
    net_cmd(
        "ln",
        "ln_pick",
        "dynamic ln_dyn pick network (ln_pick.net, 2-way: Series/AGM)",
        ln_net::report,
        ln_net::collect,
    ),
];

/// Looks up a `--net` subcommand descriptor by CLI name.
pub fn net_tuner(cmd: &str) -> Option<&'static NetTuner> {
    NETS.iter().find(|n| n.cmd == cmd)
}

/// Looks up a registered section tuner by schema section name.
pub fn section_tuner(name: &str) -> Option<&'static SectionTuner> {
    SECTIONS.iter().find(|s| s.name == name)
}

/// Every section's tuner, in dependency order.
pub fn sections() -> &'static [SectionTuner] {
    SECTIONS
}

pub const SECTIONS: &[SectionTuner] = &[
    // `base` holds schoolbook basecase crossovers on every architecture (plus ADX/FMA on x86-64).
    plain("base", base::tune),
    // The FFT and NTT crates' tunings, which every transform call under the sections below reads.
    plain("fft", fft::tune),
    plain("ntt", ntt::tune),
    // mul: kara_sqr & toom3_sqr_leaf, then mul.kara & mul.sqr_small tables, then Toom-3 product
    // leaf, high-product row cutoffs, and middle-product pre-NN floors.
    SectionTuner {
        name: "mul",
        tune: mul::tune,
        tables: &[
            ("kara", mul::kara_table),
            ("sqr_small", mul::sqr_small_table),
        ],
        late: Some(mul::tune_late),
    },
    // Multiplication-stack pick networks (dynamic and static) and post-NN floors.
    plain("mul_pick", mul_net::tune),
    plain("mul_static_pick", mul_net::tune_static),
    plain("mul_floors", mul::tune_floors),
    plain("mid_pick", mid_net::tune),
    plain("mid_static_pick", mid_net::tune_static),
    plain("bnm1_pick", bnm1_net::tune),
    // 4-way dyn / 3-way static batch pick networks, then batch pre-NN floors swept against them.
    plain("batch_pick", batch_net::tune),
    plain("batch_static_pick", batch_net::tune_static),
    plain("batch", batch::tune),
    // div's sweeps, BZ's top-block network, division's pick network, and small-division tables.
    plain("div", div::tune),
    plain("bz_top_pick", bz_top_net::tune),
    plain("div_pick", div_net::tune),
    SectionTuner {
        name: "div_small",
        tune: |_| Vec::new(),
        tables: &[
            ("dyn_small", |l| div::small_table(l, false)),
            ("dyn_rem_small", |l| div::small_table(l, true)),
        ],
        late: None,
    },
    plain("sqrt", sqrt::tune),
    plain("bin_split", bin_split::tune),
    // Rect's block length network, timed under the batch's floors, engines and network; before the
    // series, whose table and network time rect at its lengths.
    plain("rect_len", rect_len::tune),
    // The series' table, then its network (its last step), each under rect_len's lengths.
    SectionTuner {
        name: "series",
        tune: |_| Vec::new(),
        tables: &[("small", series::small_table)],
        late: Some(series_net::tune),
    },
    plain("theta", trans::tune_theta),
    plain("agm", agm::tune),
    plain("exp", trans::tune_exp),
    plain("ln", trans::tune_ln),
    plain("ln_pick", ln_net::tune),
];
