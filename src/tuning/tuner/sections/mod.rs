//! Each section's tuner, in dependency order: what it measures (fits and sweeps), its dispatch
//! tables, and what it fits again once those are in force.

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
pub mod mid_net;
pub mod mul;
pub mod mul_net;
pub mod ntt;
pub mod rect_len;
pub mod series;
pub mod series_net;
pub mod sqrt;
pub mod trans;

use super::measure::Level;
use super::out::Tuned;

pub type Tune = fn(Level) -> Vec<Tuned>;
/// A dispatch table's measurement: its change points and its evidence.
pub type Table = fn(Level) -> (Vec<u32>, String);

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

// `base` holds schoolbook basecase crossovers on every architecture (plus ADX/FMA on x86-64).
const BASE: &[SectionTuner] = &[plain("base", base::tune)];

/// Every section's tuner, in dependency order.
pub fn sections() -> Vec<&'static SectionTuner> {
    BASE.iter().chain(SECTIONS).collect()
}

pub const SECTIONS: &[SectionTuner] = &[
    // The FFT and NTT crates' tunings, which every transform call under the sections below reads.
    plain("fft", fft::tune),
    plain("ntt", ntt::tune),
    // mul: kara_sqr, mul.kara table, then Toom-3 leaves, high products, and pre-NN floors.
    SectionTuner {
        name: "mul",
        tune: mul::tune,
        tables: &[("kara", mul::kara_table)],
        late: Some(mul::tune_late),
    },
    // Multiplication-stack pick networks (dynamic and static).
    plain("mul_pick", mul_net::tune),
    plain("mul_static_pick", mul_net::tune_static),
    plain("mid_pick", mid_net::tune),
    plain("mid_static_pick", mid_net::tune_static),
    plain("bnm1_pick", bnm1_net::tune),
    // Batch pre-NN floors and 4-way dyn / 3-way static batch pick networks.
    plain("batch", batch::tune),
    plain("batch_pick", batch_net::tune),
    plain("batch_static_pick", batch_net::tune_static),
    // div's sweeps and tables, then BZ's top-block network and division's pick network.
    SectionTuner {
        name: "div",
        tune: div::tune,
        tables: &[
            ("dyn_small", |l| div::small_table(l, false)),
            ("dyn_rem_small", |l| div::small_table(l, true)),
        ],
        late: None,
    },
    plain("bz_top_pick", bz_top_net::tune),
    plain("div_pick", div_net::tune),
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
];
