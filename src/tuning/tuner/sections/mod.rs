//! Each section's tuner, in dependency order: what it measures (fits and sweeps), its dispatch
//! tables, and what it fits again once those are in force.

pub mod agm;
#[cfg(target_arch = "x86_64")]
pub mod base;
pub mod batch;
pub mod batch_net;
pub mod bin_split;
pub mod div;
pub mod div_net;
pub mod mul;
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
    SectionTuner { name, tune, tables: &[], late: None }
}

// `base` holds only the x86-64 ADX crossovers, so it is tuned only there.
#[cfg(target_arch = "x86_64")]
const BASE: &[SectionTuner] = &[plain("base", base::tune)];
#[cfg(not(target_arch = "x86_64"))]
const BASE: &[SectionTuner] = &[];

/// Every section's tuner, in dependency order.
pub fn sections() -> Vec<&'static SectionTuner> {
    BASE.iter().chain(SECTIONS).collect()
}

pub const SECTIONS: &[SectionTuner] = &[
    // The NTT crate's tuning, which every NTT call under the sections below is made with.
    plain("ntt", ntt::tune),
    // mul's second phase fits recursive Karatsuba's and the FFT's equations, under its table.
    SectionTuner { name: "mul", tune: mul::tune, tables: &[("kara", mul::kara_table)], late: Some(mul::tune_late) },
    // The batch dispatcher's equations read mul's.
    plain("batch", batch::tune),
    // The batch's pick network, timed under batch's floors and engines.
    plain("batch_pick", batch_net::tune),
    // div's tables are timed under its sweeps and BZ's equations.
    SectionTuner { name: "div", tune: div::tune, tables: &[("dyn_small", |l| div::small_table(l, false)), ("dyn_rem_small", |l| div::small_table(l, true))], late: None },
    // Division's pick network, timed under div's tables, sweeps and BZ's equations.
    plain("div_pick", div_net::tune),
    plain("sqrt", sqrt::tune),
    plain("bin_split", bin_split::tune),
    // Rect's block length network, timed under the batch's floors, engines and network; before the
    // series, whose table and network time rect at its lengths.
    plain("rect_len", rect_len::tune),
    // The series' table, then its network (its last step), each under rect_len's lengths.
    SectionTuner { name: "series", tune: |_| Vec::new(), tables: &[("small", series::small_table)], late: Some(series_net::tune) },
    plain("theta", trans::tune_theta),
    plain("agm", agm::tune),
    plain("exp", trans::tune_exp),
    plain("ln", trans::tune_ln),
];
