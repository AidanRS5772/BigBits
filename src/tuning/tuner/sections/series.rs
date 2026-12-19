//! Section `series`: the dynamic nodes' dispatch among Horner, rect and binary splitting. A
//! short series reads the measured table (`small_table`, `series.small`); past it the pick is a
//! network's (`series_net.rs`, the section's last step), and rect's block length another's
//! (section `rect_len`, `rect_len.rs`), tuned before this one. The series' equations went on
//! 2026-12-01 (`docs/nn_dispatch.md`, "Rect's block length"). Everything is timed on the
//! synthetic family (`tuner/synth.rs`: no caller's series).

use crate::tuning::tuner::measure::{dump, verbose, Level, Probe};
use crate::tuning::tuner::synth::{x_static, Big, Den, Geo, Synth};
use crate::tuning::tuner::tables::{self, Plan, Row, Spec};
use crate::utils::series::{
    series_eval_at, small_frame_span, Bbp, Engel, Hyper, Series, SeriesAlg, SeriesNode, Shape,
    SMALL_KINDS, SMALL_PICKS, SMALL_ROWS,
};
use std::hint::black_box;
use std::rc::Rc;

pub const ALGS: [SeriesAlg; 3] = [SeriesAlg::Horner, SeriesAlg::Rect, SeriesAlg::BinSplit];

/// The frame a context's series is summed in at `w` limbs, as the typed entry's caller gets it:
/// (zero limbs, output limbs below them, range of terms). None when no limb is left.
pub(crate) fn framed<C: Series>(ctx: &C, w: usize) -> Option<(usize, usize, (u64, u64))> {
    let zeros = ctx.zeros();
    let len = w.checked_sub(zeros).filter(|&l| l > 0)?;
    Some((zeros, len, ctx.range(64 * (len + zeros) as u64)))
}

// A point between lo and hi in log scale, from a scatter's y in [1, 2).
pub(crate) fn along(lo: f64, hi: f64, y: f64) -> u64 {
    (lo * (hi / lo).powf(y.log2())).round() as u64
}

// A probe of the decision for a range: its shape, the network's inputs and its pick (and rect's
// block length by its own network where it picks rect), the networks read beforehand. What a
// decision costs does not follow its weights, so the table is measured before a tune trains them.
pub(crate) fn decide_probe<C: Series + 'static>(
    node: Rc<<C::Dyn as crate::utils::series::Node>::Ctx>,
    (a, b): (u64, u64),
    (len, zeros): (usize, usize),
) -> Probe<'static> {
    let ok = <C::Dyn as SeriesNode>::eligible(&node, a, b, len, zeros);
    let (net, len_net, threads) = (
        crate::tuning::k::series::pick_net(),
        crate::tuning::k::rect_len::net(),
        rayon::current_num_threads(),
    );
    Probe::new("decide", move || {
        let shape = <C::Dyn as SeriesNode>::shape(black_box(&node), a, b, len, zeros);
        black_box(shape.decide_at(ok, net, len_net, threads));
    })
}

// The small-series table's rows: every kind, an octave of frames at a time. A kind closes once a
// frame's first index hands the call on (to the network: `Spec::equations`).
struct SmallSpec {
    terms: Vec<u32>,
    bucket: usize,
    open: Vec<usize>,
    rows: Vec<Row>,
}

// A kind's members, the series its cells are timed on: a width of x (ten), q's bits
// (`MEMBER_Q`) and an r past 1 or not, numbered (width * 4 + q) * 2 + r.
pub(crate) const MEMBERS: usize = MEMBER_KIND.len() * MEMBER_Q.len() * 2;
const MEMBER_Q: [u64; 4] = [8, 16, 32, 62];
// The table's kind of each width.
const MEMBER_KIND: [usize; 10] = [0, 1, 2, 3, 3, 4, 5, 5, 6, 7];

pub(crate) fn member_kind(member: usize) -> usize {
    MEMBER_KIND[member / 2 / MEMBER_Q.len()]
}

// A member's series at `len` limbs and `n` terms, as probes (each algorithm that can sum it,
// forced, then the decision); None where the member has no series.
pub(crate) fn member_cell(
    member: usize,
    len: usize,
    n: u64,
    probes: &mut Vec<Probe<'static>>,
) -> Option<Plan> {
    // Each Hyper width's x in bits.
    const X_BITS: [u64; 8] = [0, 12, 60, 2 * 64 - 8, 7 * 64, 14 * 64, 28 * 64, 48 * 64];
    let (rc, qc, width) = (
        member % 2,
        member / 2 % MEMBER_Q.len(),
        member / 2 / MEMBER_Q.len(),
    );
    if width >= MEMBER_KIND.len() || (width < 2 && rc == 1) {
        return None;
    }
    let class = MEMBER_KIND[width];
    // The shift's inputs, by the member's own rule: the frame's bits over the terms after the first.
    let (bits, after) = (64 * len as u64, n.max(2) - 1);
    fn cell<C: Series + 'static>(
        ctx: C,
        class: usize,
        len: usize,
        n: u64,
        probes: &mut Vec<Probe<'static>>,
    ) -> Option<Plan> {
        let (zeros, a) = (ctx.zeros(), ctx.start());
        let node = Rc::new(ctx.dyn_ctx());
        // Not filed under the member's kind: it would be timed for the wrong row.
        if <C::Dyn as SeriesNode>::small_class(&node, a, a + n) != Some(class) {
            return None;
        }
        let ok = <C::Dyn as SeriesNode>::eligible(&node, a, a + n, len, zeros);
        let mut picks = Vec::new();
        for (i, alg) in ALGS.into_iter().enumerate() {
            if !ok.allows(alg) || (alg == SeriesAlg::Rect && !<C::Dyn as SeriesNode>::RECT) {
                continue;
            }
            debug_assert_eq!(SMALL_PICKS[i], Some(alg));
            picks.push(i as u32);
            let (node, mut out) = (node.clone(), vec![0u64; len]);
            probes.push(Probe::new("cell", move || {
                black_box(series_eval_at::<C::Dyn>(
                    &node,
                    a,
                    a + n,
                    zeros,
                    &mut out,
                    alg,
                ));
            }));
        }
        // For the dump: the series' numbers and its two ratios.
        let shape = <C::Dyn as SeriesNode>::shape(&node, a, a + n, len, zeros);
        let note: Vec<f64> = shape
            .dials()
            .into_iter()
            .chain([shape.rho(), shape.beta()])
            .collect();
        probes.push(decide_probe::<C>(node, (a, a + n), (len, zeros)));
        Some(Plan {
            harness: false,
            picks,
            decide: true,
            least: 1.0,
            note,
        })
    }
    // The cell of the context `$ctx` makes of the member `$S` with q of the member's bits.
    macro_rules! by_q {
        ($member:ident, |$S:ident| $ctx:expr) => {
            match qc {
                0 => by_q!(@ $member<8>, $S, $ctx),
                1 => by_q!(@ $member<16>, $S, $ctx),
                2 => by_q!(@ $member<32>, $S, $ctx),
                _ => by_q!(@ $member<62>, $S, $ctx),
            }
        };
        (@ $ty:ty, $S:ident, $ctx:expr) => {{
            type $S = $ty;
            cell($ctx, class, len, n, probes)
        }};
    }
    match (width, rc) {
        (0, _) => by_q!(Big, |S| Bbp::<S>::new(S::decay(bits, after))),
        (1, _) => by_q!(Den, |S| Engel::<S>::new(S::decay(bits, after))),
        (width, rc) => {
            let xb = X_BITS[width - 2];
            let x: &'static [u64] = if xb == 0 {
                &[1]
            } else {
                x_static(xb, 31 * xb + len as u64)
            };
            if rc == 1 {
                by_q!(Geo, |S| Hyper::<S>::new(x, xb + S::decay(bits, after))
                    .ok()?)
            } else {
                by_q!(Den, |S| Hyper::<S>::new(x, xb + S::decay(bits, after))
                    .ok()?)
            }
        }
    }
}

impl Spec for SmallSpec {
    fn equations(&self) -> Option<u32> {
        Some((SMALL_PICKS.len() - 1) as u32)
    }

    fn group(&mut self) -> Option<Vec<(u32, Vec<u32>)>> {
        if self.bucket >= SMALL_ROWS || self.open.is_empty() {
            return None;
        }
        Some(
            self.open
                .iter()
                .map(|&kind| ((kind * SMALL_ROWS + self.bucket) as u32, self.terms.clone()))
                .collect(),
        )
    }

    fn probes(&self, key: u32, size: u32, _: usize, probes: &mut Vec<Probe<'static>>) -> Vec<Plan> {
        let (kind, bucket) = (key as usize / SMALL_ROWS, key as usize % SMALL_ROWS);
        // The octave's smallest frame: its shortest series.
        let frame = small_frame_span(bucket).0;
        // A grid step is timed at its last term count (binary splitting steps up where its Q passes
        // a limb); the rule is read at its first, that fraction of the terms timed.
        let i = self
            .terms
            .iter()
            .position(|&t| t == size)
            .expect("a size of the grid");
        let count = self.terms.get(i + 1).map_or(size, |&next| next - 1) as u64;
        let least = size as f64 / count as f64;
        (0..MEMBERS)
            .filter(|&m| member_kind(m) == kind)
            .filter_map(|m| member_cell(m, frame, count, probes))
            .map(|p| Plan { least, ..p })
            .collect()
    }

    fn settled(&mut self, rows: Vec<Row>) {
        let equations = self.equations();
        self.open.retain(|&kind| {
            !rows
                .iter()
                .any(|r| r.key as usize / SMALL_ROWS == kind && r.all_equations(equations))
        });
        self.rows.extend(rows);
        self.bucket += 1;
    }
}

/// The `series.small` table and its evidence: for every kind and octave of frames, over the terms
/// by thirds of an octave, the kind's members each summed by every algorithm that can, with the
/// decision beside them (`tables::measure`).
pub fn small_table(level: Level) -> (Vec<u32>, String) {
    let mut spec = SmallSpec {
        terms: tables::octave_steps(1, 1 << 15, 3.0),
        bucket: 0,
        open: (0..SMALL_KINDS).collect(),
        rows: Vec::new(),
    };
    let eps = level.eps().max(0.03);
    // Timed at the level below: tens of thousands of probes.
    let tally = tables::measure(level.lighter(), &mut spec, eps);
    spec.rows.sort_by_key(|r| r.key);
    if verbose() {
        // Every series at every index: a layout can be scored on these without timing again.
        let mut tsv = vec![format!(
            "kind\tbucket\tstep\tleast\t{}\trho\tbeta\thorner\trect\tbin_split\tdecide",
            Shape::DIALS.join("\t")
        )];
        for r in &spec.rows {
            for c in &r.cells {
                for m in &c.of {
                    let of =
                        |pick: u32| m.ns.iter().find(|x| x.0 == pick).map_or(f64::NAN, |x| x.1);
                    let note: Vec<String> = m.note.iter().map(|v| format!("{v}")).collect();
                    tsv.push(format!(
                        "{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}",
                        r.key as usize / SMALL_ROWS,
                        r.key as usize % SMALL_ROWS,
                        c.size,
                        c.least,
                        note.join("\t"),
                        of(0),
                        of(1),
                        of(2),
                        m.decide.unwrap_or(f64::NAN)
                    ));
                }
            }
        }
        dump("series_cells.tsv", &(tsv.join("\n") + "\n"));
    }
    let same = |a: u32, b: u32| a as usize / SMALL_ROWS == b as usize / SMALL_ROWS;
    let t = tables::assemble(&spec.rows, same);
    let equations = spec.equations();
    let others = tables::sizes_above(&spec.rows, equations, eps, same);
    // The table's cells by pick.
    let mut cells = [0usize; 3];
    for r in &spec.rows {
        for c in &r.cells {
            let pick = tables::pick_at(&r.points, c.size).unwrap_or(u32::MAX) as usize;
            if pick < 3 {
                cells[pick] += 1;
            }
        }
    }
    let all = cells.iter().sum::<usize>().max(1) as f64;
    let ev = format!(
        "measured (table): {} change points over {} kinds, each cell on its kind's members ({others}); {}; inside it Horner has {:.0}% of the cells, rect {:.0}%, binary splitting {:.0}%",
        t.len() / 3,
        SMALL_KINDS,
        tally.text(),
        100.0 * cells[0] as f64 / all,
        100.0 * cells[1] as f64 / all,
        100.0 * cells[2] as f64 / all
    );
    (t, ev)
}
