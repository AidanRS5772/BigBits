//! The end-to-end check's workloads: public entries only, over shapes around the knobs. One list,
//! included by the tuner (`tuner/check.rs`) and by `benches/tuning_bias.rs`, so it names the crate
//! as `big_bits` (which the crate declares itself as in tune builds). Names and operands are
//! stable, as outputs are compared by hash across builds: add new items at the end.

use super::synth::{x_static, Big, Den, Fact, Geo, Odd, Synth};
use big_bits::utils::series::{
    series_eval_dyn, BBPSeries, Bbp, Engel, EngelSeries, Hyper, HyperSeries, Series,
};
use big_bits::utils::{consts::*, div::*, mul::*, sqrt::*, trans::*};
use std::hint::black_box;

// exp's scale for a full-precision X in [0, 1): x's top limb is worth 2^(64m), so m = -1 puts
// all of x below the point. (m = -(x.len()) gives exactly 1 in a microsecond: no workload.)
pub const EXP_FRACTION: i64 = -1;

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn vec(&mut self, n: usize) -> Vec<u64> {
        let mut v: Vec<u64> = (0..n).map(|_| self.next()).collect();
        if let Some(t) = v.last_mut() {
            *t |= 1 << 63;
        }
        v
    }
}

pub struct Item {
    pub section: &'static str,
    pub name: String,
    // Runs the operation once; with `hash`, returns a hash of every output.
    pub run: Box<dyn FnMut(bool) -> u64>,
}

fn item(section: &'static str, name: String, run: impl FnMut(bool) -> u64 + 'static) -> Item {
    Item {
        section,
        name,
        run: Box::new(run),
    }
}

// FNV-1a over the parts' limbs, as bytes.
fn h(parts: &[&[u64]]) -> u64 {
    let mut x = 0xcbf2_9ce4_8422_2325u64;
    for b in parts
        .iter()
        .flat_map(|p| p.iter())
        .flat_map(|w| w.to_le_bytes())
    {
        x = (x ^ b as u64).wrapping_mul(0x100_0000_01b3);
    }
    x
}

type BinU64 = fn(&[u64], &[u64], &mut [u64]) -> u64;
type UnU64 = fn(&[u64], &mut [u64]) -> u64;
type MidFn = fn(&[u64], &[u64], &mut [u64]) -> (u64, u64);
type UnVoid = fn(&[u64], &mut [u64]);

struct List<'a> {
    sec: &'static str,
    v: &'a mut Vec<Item>,
}

impl<'a> List<'a> {
    fn new(sec: &'static str, v: &'a mut Vec<Item>) -> Self {
        Self { sec, v }
    }

    fn bin(&mut self, name: String, a: Vec<u64>, b: Vec<u64>, out_len: usize, w: usize, f: BinU64) {
        let mut out = vec![0; out_len];
        self.v.push(item(self.sec, name, move |hs| {
            let t = f(&a, &b, &mut out[..w]);
            if hs {
                h(&[&out, &[t]])
            } else {
                black_box(t)
            }
        }));
    }

    fn un(&mut self, name: String, a: Vec<u64>, out_len: usize, w: usize, f: UnU64) {
        let mut out = vec![0; out_len];
        self.v.push(item(self.sec, name, move |hs| {
            let t = f(&a, &mut out[..w]);
            if hs {
                h(&[&out, &[t]])
            } else {
                black_box(t)
            }
        }));
    }

    fn mid(&mut self, name: String, long: Vec<u64>, short: Vec<u64>, n: usize, f: MidFn) {
        let mut out = vec![0; n];
        self.v.push(item(self.sec, name, move |hs| {
            let (x, y) = f(&long, &short, &mut out);
            if hs {
                h(&[&out, &[x, y]])
            } else {
                black_box(x ^ y)
            }
        }));
    }

    fn un_void(&mut self, name: String, a: Vec<u64>, out_len: usize, f: UnVoid) {
        let mut out = vec![0; out_len];
        self.v.push(item(self.sec, name, move |hs| {
            f(&a, &mut out);
            if hs {
                h(&[&out])
            } else {
                black_box(out[0])
            }
        }));
    }

    fn muls(&mut self, r: &mut Rng, label: &str, shapes: &[(usize, usize)], f: BinU64) {
        for &(l, s) in shapes {
            let (a, b) = (r.vec(l), r.vec(s));
            self.bin(format!("{label} {l}x{s}"), a, b, l + s, l + s - 1, f);
        }
    }

    fn sqrs(&mut self, r: &mut Rng, label: &str, sizes: &[usize], f: UnU64) {
        for &n in sizes {
            let a = r.vec(n);
            self.un(format!("{label} {n}"), a, 2 * n, 2 * n - 1, f);
        }
    }

    fn batch<const I: usize, const O: usize>(
        &mut self,
        name: String,
        ins: [Vec<u64>; I],
        forms: [Form<I>; O],
        out_lens: [usize; O],
        hash_signs: bool,
        mut f: impl FnMut([&[u64]; I], &[Form<I>; O], [&mut [u64]; O]) -> [bool; O] + 'static,
    ) {
        let mut bufs: [Vec<u64>; O] = std::array::from_fn(|k| vec![0; out_lens[k]]);
        self.v.push(item(self.sec, name, move |hs| {
            let mut each = bufs.iter_mut();
            let signs = f(
                std::array::from_fn(|i| &ins[i][..]),
                &forms,
                std::array::from_fn(|_| &mut each.next().expect("a buffer an output")[..]),
            );
            if !hs {
                return black_box(signs[0] as u64);
            }
            let signs = signs.map(|s| s as u64);
            let mut parts: Vec<&[u64]> = bufs.iter().map(|b| &b[..]).collect();
            if hash_signs {
                parts.push(&signs[..]);
            }
            h(&parts)
        }));
    }
}

fn triple_forms() -> [Form<2>; 3] {
    [
        Form::<2>::zero().with::<0, 0>(Coef::ONE),
        Form::zero().with::<0, 1>(Coef::ONE),
        Form::zero().with::<1, 1>(Coef::ONE),
    ]
}

fn mul_items(r: &mut Rng, v: &mut Vec<Item>) {
    let mut b = List::new("mul", v);
    b.muls(
        r,
        "mul_dyn",
        &[
            (30, 30),
            (60, 40),
            (64, 64),
            (100, 100),
            (200, 60),
            (400, 400),
            (1000, 1000),
            (3000, 3000),
        ],
        mul_dyn,
    );
    b.muls(
        r,
        "mul_static<2048>",
        &[(64, 64), (400, 400), (1000, 1000)],
        mul_static::<2048>,
    );
    b.sqrs(r, "sqr_dyn", &[60, 80, 300, 400, 2000, 6000], sqr_dyn);
    b.sqrs(
        r,
        "sqr_static<8192>",
        &[60, 80, 3000, 4000],
        sqr_static::<8192>,
    );
    for o in [20, 30, 300, 330, 600] {
        let (x, y) = (r.vec(o), r.vec(o));
        b.bin(
            format!("hi_mul_dyn {o}"),
            x.clone(),
            y.clone(),
            o,
            o,
            hi_mul_dyn,
        );
        b.bin(
            format!("hi_mul_static<1024> {o}"),
            x,
            y,
            o,
            o,
            hi_mul_static::<1024>,
        );
        let z = r.vec(o);
        b.un(format!("hi_sqr_dyn {o}"), z, o, o, hi_sqr_dyn);
    }
    for n in [100, 130, 700] {
        let (l, s) = (r.vec(2 * n - 1), r.vec(n));
        b.mid(format!("mid_mul_dyn {n}"), l, s, n, mid_mul_dyn);
        let (l2, s2) = (r.vec(2 * n - 1), r.vec(n));
        b.mid(
            format!("mid_mul_static<2048> {n}"),
            l2,
            s2,
            n,
            mid_mul_static::<2048>,
        );
    }
    for m in [300, 400, 1536] {
        let a = r.vec(m);
        b.un_void(format!("sqr_mod_bnm1_dyn {m}"), a, m, sqr_mod_bnm1_dyn);
    }
}

// `(div, div_rem)` pair of `nl` limbs by `dl`.
fn div_pair_with(
    sec: &'static str,
    r: &mut Rng,
    v: &mut Vec<Item>,
    (nl, dl): (usize, usize),
    names: (&str, &str),
    div_fn: BinU64,
    rem_fn: fn(&mut [u64], &[u64], &mut [u64]) -> u64,
) {
    let (n, d) = (r.vec(nl), r.vec(dl));
    let (n2, d2) = (n.clone(), d.clone());
    List::new(sec, v).bin(
        format!("{} {nl}/{dl}", names.0),
        n,
        d,
        nl - dl,
        nl - dl,
        div_fn,
    );
    let (mut q2, mut nw) = (vec![0; nl - dl], n2.clone());
    v.push(item(sec, format!("{} {nl}/{dl}", names.1), move |hs| {
        nw.copy_from_slice(&n2);
        let t = rem_fn(&mut nw, &d2, &mut q2);
        if hs {
            h(&[&q2, &nw, &[t]])
        } else {
            black_box(t)
        }
    }));
}

fn div_pair(sec: &'static str, r: &mut Rng, v: &mut Vec<Item>, shape: (usize, usize)) {
    div_pair_with(
        sec,
        r,
        v,
        shape,
        ("div_dyn", "div_rem_dyn"),
        div_dyn,
        div_rem_dyn,
    );
}

fn div_items(r: &mut Rng, v: &mut Vec<Item>) {
    for shape in [
        (120, 60),
        (200, 100),
        (400, 150),
        (1000, 60),
        (2000, 1000),
        (6000, 3000),
    ] {
        div_pair("div", r, v, shape);
    }
    for shape in [(200, 100), (2000, 1000)] {
        div_pair_with(
            "div",
            r,
            v,
            shape,
            ("div_static<2048>", "div_rem_static<2048>"),
            div_static::<2048>,
            div_rem_static::<2048>,
        );
    }
    let mut b = List::new("div", v);
    for rl in [30, 40, 500] {
        let d = r.vec(rl + 1);
        b.un_void(format!("rcp_dyn {rl}"), d.clone(), rl, rcp_dyn);
        b.un_void(format!("rcp_static<1024> {rl}"), d, rl, rcp_static::<1024>);
    }
}

fn sqrt_items(r: &mut Rng, v: &mut Vec<Item>) {
    type F = fn(&mut [u64], &mut [u64]);
    let modes: [(&str, bool, F, F); 3] = [
        ("sqrt", true, sqrt_dyn, sqrt_static::<4096>),
        ("sqrt_only", false, sqrt_only_dyn, sqrt_only_static::<4096>),
        (
            "sqrt_approx",
            false,
            sqrt_approx_dyn,
            sqrt_approx_static::<4096>,
        ),
    ];
    for xl in [16, 22, 32, 200, 700, 2000, 4000] {
        for (name, has_rem, dynf, statf) in modes {
            for (suffix, f) in [("dyn", dynf), ("static<4096>", statf)] {
                let x0 = r.vec(xl);
                let (mut x, mut s) = (x0.clone(), vec![0; xl.div_ceil(2)]);
                v.push(item("sqrt", format!("{name}_{suffix} {xl}"), move |hs| {
                    x.copy_from_slice(&x0);
                    f(&mut x, &mut s);
                    if hs {
                        if has_rem {
                            h(&[&x, &s])
                        } else {
                            h(&[&s])
                        }
                    } else {
                        black_box(s[0])
                    }
                }));
            }
        }
    }
}

fn exp_ln_items(r: &mut Rng, v: &mut Vec<Item>, sizes: &[usize]) {
    let push_exp = |v: &mut Vec<Item>,
                    name: String,
                    x: Vec<u64>,
                    o: usize,
                    f: fn(&[u64], i64, &mut [u64]) -> u64| {
        let mut out = vec![0; o];
        v.push(item("trans", name, move |hs| {
            let k = f(&x, EXP_FRACTION, &mut out);
            if hs {
                h(&[&out, &[k]])
            } else {
                black_box(k)
            }
        }));
    };
    let push_ln = |v: &mut Vec<Item>,
                   name: String,
                   x: Vec<u64>,
                   o: usize,
                   f: fn(&[u64], i64, &mut [u64]) -> (i64, bool)| {
        let mut out = vec![0; o];
        v.push(item("trans", name, move |hs| {
            let (k, neg) = f(&x, 0, &mut out);
            if hs {
                h(&[&out, &[k as u64, neg as u64]])
            } else {
                black_box(k) as u64
            }
        }));
    };
    for &o in sizes {
        // X in [0, 1) at full precision.
        push_exp(v, format!("exp_dyn {o}"), r.vec(o), o, |x, m, o| {
            exp_dyn(x, m, o).unwrap()
        });
        push_ln(v, format!("ln_dyn {o}"), r.vec(o), o, |x, m, o| {
            ln_dyn(x, m, o).unwrap()
        });
        if o + 4 <= 1100 {
            push_exp(
                v,
                format!("exp_static<1100> {o}"),
                r.vec(o),
                o,
                |x, m, o| exp_static::<1100>(x, m, o).unwrap(),
            );
            push_ln(v, format!("ln_static<1100> {o}"), r.vec(o), o, |x, m, o| {
                ln_static::<1100>(x, m, o).unwrap()
            });
        }
    }
}

fn consts_items(v: &mut Vec<Item>) {
    // Past the 1024-limb tables the static constants are summed from scratch on every call.
    let fns: [(&str, fn(&mut [u64])); 2] = [
        ("ln2_static<1100>", |o| {
            ln2_static::<1100>(o).unwrap();
        }),
        ("pi_static<1100>", |o| {
            pi_static::<1100>(o).unwrap();
        }),
    ];
    for o in [1030, 1060] {
        for (label, f) in fns {
            let mut out = vec![0; o];
            v.push(item("consts", format!("{label} {o}"), move |hs| {
                f(&mut out);
                if hs {
                    h(&[&out])
                } else {
                    black_box(out[0])
                }
            }));
        }
    }
}

fn trans_items(r: &mut Rng, v: &mut Vec<Item>) {
    let agm_modes: [(&str, &[usize], fn(&[u64], &[u64], &mut [u64])); 2] = [
        ("agm_dyn", &[64, 300, 1100], agm_dyn),
        ("agm_static<1024>", &[64, 300], |a, b, o| {
            agm_static::<1024>(a, b, o).unwrap();
        }),
    ];
    for (label, sizes, f) in agm_modes {
        for &o in sizes {
            let (a, b, mut out) = (r.vec(o), r.vec(o), vec![0; o]);
            v.push(item("trans", format!("{label} {o}"), move |hs| {
                f(&a, &b, &mut out);
                if hs {
                    h(&[&out])
                } else {
                    black_box(out[0])
                }
            }));
        }
    }
    for g in [100, 300, 1200] {
        let (x, mut th2, mut th3) = (r.vec(1), vec![0; g], vec![0; g + 1]);
        v.push(item("trans", format!("theta_dyn<5> {g}"), move |hs| {
            let z = theta_dyn::<5>(&x, 64 + 40, &mut th2, &mut th3);
            if hs {
                h(&[&th2, &th3, &[z as u64]])
            } else {
                black_box(z) as u64
            }
        }));
    }
    exp_ln_items(r, v, &[4, 16, 64, 300, 1040]);
}

// Divisions over a spread of quotient and divisor widths, for a dispatcher's own cost and its
// choices where the algorithms cross.
const DIV_GRID: [(usize, usize); 20] = [
    (4, 4),
    (8, 8),
    (8, 32),
    (12, 64),
    (24, 16),
    (24, 64),
    (32, 128),
    (48, 48),
    (64, 24),
    (64, 200),
    (96, 96),
    (130, 8),
    (150, 150),
    (200, 60),
    (300, 130),
    (300, 300),
    (600, 180),
    (600, 600),
    (30, 1000),
    (1200, 400),
];

fn series_item<C: Series + 'static>(v: &mut Vec<Item>, name: String, ctx: C, w: usize) {
    let mut out = vec![0; w - ctx.zeros().min(w - 1)];
    v.push(item("series", name, move |hs| {
        let (neg, zeros) = series_eval_dyn(&ctx, &mut out);
        if hs {
            h(&[&out, &[neg as u64, zeros as u64]])
        } else {
            black_box(out[0])
        }
    }));
}

fn series_items(v: &mut Vec<Item>) {
    fn hyper<S: HyperSeries + Synth + 'static>(v: &mut Vec<Item>, shapes: &[(usize, u64, u64)]) {
        for &(w, t, xb) in shapes {
            let s = S::decay(64 * w as u64, t);
            let x: &'static [u64] = if xb == 0 {
                &[1]
            } else {
                x_static(xb, 131 * xb + w as u64)
            };
            series_item(
                v,
                format!("series hyper {} w{w} t{t} x{xb}", S::name()),
                Hyper::<S>::new(x, xb + s).expect("x 2^-shift <= 1/2"),
                w,
            );
        }
    }
    fn engel<S: EngelSeries + Synth + 'static>(v: &mut Vec<Item>, shapes: &[(usize, u64)]) {
        for &(w, t) in shapes {
            series_item(
                v,
                format!("series engel {} w{w} t{t}", S::name()),
                Engel::<S>::new(S::decay(64 * w as u64, t)),
                w,
            );
        }
    }
    fn bbp<S: BBPSeries + Synth + 'static>(v: &mut Vec<Item>, shapes: &[(usize, u64)]) {
        for &(w, t) in shapes {
            series_item(
                v,
                format!("series bbp {} w{w} t{t}", S::name()),
                Bbp::<S>::new(S::decay(64 * w as u64, t)),
                w,
            );
        }
    }
    hyper::<Geo<8>>(
        v,
        &[
            (16, 16, 128),
            (64, 256, 64),
            (64, 64, 4096),
            (120, 500, 200),
            (256, 64, 1024),
            (500, 2000, 100),
            (1000, 256, 128),
            (1000, 64, 16384),
            (1000, 400, 4000),
        ],
    );
    hyper::<Geo<56>>(v, &[(64, 64, 256), (256, 256, 4096), (700, 100, 300)]);
    hyper::<Fact>(
        v,
        &[
            (30, 200, 1920),
            (120, 600, 7680),
            (500, 2000, 512),
            (300, 2000, 0),
        ],
    );
    hyper::<Den<32>>(v, &[(120, 100, 2000), (500, 300, 0)]);
    engel::<Fact>(v, &[(8, 30), (120, 600), (700, 3000)]);
    engel::<Den<32>>(v, &[(300, 200)]);
    bbp::<Odd>(v, &[(8, 20), (120, 900), (700, 5000)]);
    bbp::<Big<40>>(v, &[(300, 600)]);
}

pub fn items() -> Vec<Item> {
    let mut r = Rng(0x9e37_79b9_7f4a_7c15);
    let mut v = Vec::new();
    mul_items(&mut r, &mut v);
    div_items(&mut r, &mut v);
    sqrt_items(&mut r, &mut v);
    // (Names, operands and order are those of when these were section "series".)
    exp_ln_items(&mut r, &mut v, &[2, 8, 30, 120, 500]);
    consts_items(&mut v);
    trans_items(&mut r, &mut v);
    for (ql, dl) in DIV_GRID {
        div_pair("divgrid", &mut r, &mut v, (ql + dl, dl));
    }
    series_items(&mut v);
    // Last, on their own stream: the items above keep their operands.
    batch_items(&mut v);
    // And after them, on another: the NTT's entries.
    ntt_items(&mut v);
    // And after them, on another: the FFT's entries (plus Toom-3).
    fft_items(&mut v);
    v
}

// Two-sided 95% Student t quantiles for 1..=30 degrees of freedom.
pub const T95: [f64; 30] = [
    12.706, 4.303, 3.182, 2.776, 2.571, 2.447, 2.365, 2.306, 2.262, 2.228, 2.201, 2.179, 2.160,
    2.145, 2.131, 2.120, 2.110, 2.101, 2.093, 2.086, 2.080, 2.074, 2.069, 2.064, 2.060, 2.056,
    2.052, 2.048, 2.045, 2.042,
];

// Batches through both dispatchers: a^2, a b, b^2; a complex product; and two products with
// nothing shared, which go one by one. Then the dynamic one's windows.
fn batch_items(v: &mut Vec<Item>) {
    let mut r = Rng(0x6a09_e667_f3bc_c908);
    let mut b = List::new("batch", v);
    let triple = triple_forms();
    for l in [24, 100, 400, 2000, 12000] {
        b.batch(
            format!("batch_mul_dyn triple {l}"),
            [r.vec(l), r.vec(l)],
            triple,
            [2 * l; 3],
            true,
            batch_mul_dyn,
        );
    }
    let complex = [
        Form::<4>::zero()
            .with::<0, 2>(Coef::ONE)
            .with::<1, 3>(Coef::NEG_ONE),
        Form::zero().with::<0, 3>(Coef::ONE).with::<1, 2>(Coef::ONE),
    ];
    let apart = [
        Form::<4>::zero().with::<0, 1>(Coef::ONE),
        Form::zero().with::<2, 3>(Coef::ONE),
    ];
    for (name, forms, l) in [
        ("complex", complex, 60),
        ("complex", complex, 1500),
        ("apart", apart, 300),
    ] {
        let ins = std::array::from_fn(|_| r.vec(l));
        b.batch(
            format!("batch_mul_dyn {name} {l}"),
            ins,
            forms,
            [2 * l + 1; 2],
            true,
            batch_mul_dyn,
        );
    }
    for l in [40, 600] {
        b.batch(
            format!("batch_mul_static<4200> triple {l}"),
            [r.vec(l), r.vec(l)],
            triple,
            [2 * l; 3],
            true,
            |ins, f, outs| batch_mul_static::<4200, 2, 3>(ins, f, outs).unwrap(),
        );
    }
    for (l, o) in [
        (60, 60),
        (400, 400),
        (400, 200),
        (2000, 2000),
        (2000, 500),
        (12000, 6000),
    ] {
        b.batch(
            format!("batch window triple {l} top {o}"),
            [r.vec(l), r.vec(l)],
            triple,
            [o; 3],
            true,
            batch_mul_dyn,
        );
    }
    for (l, lens) in [(150, [150, 150]), (1500, [1500, 1500]), (1500, [3001, 750])] {
        let ins = std::array::from_fn(|_| r.vec(l));
        b.batch(
            format!("batch window complex {l} top {lens:?}"),
            ins,
            complex,
            lens,
            true,
            batch_mul_dyn,
        );
    }
    let pair = [
        Form::<4>::zero().with::<0, 1>(Coef::ONE),
        Form::zero().with::<0, 2>(Coef::ONE),
        Form::zero(),
    ];
    let chain = [
        Form::<4>::zero().with::<0, 3>(Coef::ONE),
        Form::zero().with::<1, 2>(Coef::ONE),
        Form::zero().with::<1, 3>(Coef::ONE),
    ];
    for (name, forms, l) in [
        ("pair", pair, 110),
        ("pair", pair, 500),
        ("pair", pair, 2500),
        ("chain", chain, 120),
        ("chain", chain, 1200),
    ] {
        let ins = [r.vec(l), r.vec(3 * l / 4), r.vec(l), r.vec(3 * l / 4)];
        b.batch(
            format!("batch_mul_dyn {name} {l}"),
            ins,
            forms,
            [2 * l; 3],
            true,
            batch_mul_dyn,
        );
    }
    // The library's own batches, each as its kernel hands it over (`tuner/sections/batch.rs`).
    let (one, c) = (Coef::ONE, |sh: u64, neg: bool| Coef { sh, neg });
    for l in [160, 1000, 6000] {
        let (s, m) = (3 * l / 4, 7 * l / 8);
        let merge4 = [
            Form::<4>::zero()
                .with::<0, 3>(c(64 * (l - s) as u64 + 21, false))
                .with::<1, 2>(one),
            Form::zero().with::<1, 3>(one),
        ];
        own_batch(
            b.v,
            &mut r,
            format!("batch_mul_dyn merge of four {l}"),
            [l, s, l, s],
            merge4,
            None,
        );
        let merge6 = [
            Form::<6>::zero()
                .with::<0, 4>(c(64 * (l - s) as u64 + 37, true))
                .with::<2, 3>(one),
            Form::zero().with::<1, 4>(one),
            Form::zero().with::<2, 5>(one),
        ];
        own_batch(
            b.v,
            &mut r,
            format!("batch_mul_dyn merge of six {l}"),
            [l, s, m, l, s, m],
            merge6,
            None,
        );
    }
    for l in [160, 1200, 6000] {
        let (s, m, x) = (l / 2, 3 * l / 4, l / 8);
        let pair = [
            Form::<3>::zero().with::<0, 1>(one),
            Form::zero().with::<0, 2>(one),
        ];
        own_batch(
            b.v,
            &mut r,
            format!("batch window chain pair {l}"),
            [l, s, 4 * s / 5],
            pair,
            Some([l + 1; 2]),
        );
        let agm = [
            Form::<2>::zero().with::<0, 1>(one),
            Form::zero().with::<0, 0>(one).with::<1, 1>(one),
        ];
        own_batch(
            b.v,
            &mut r,
            format!("batch window agm step {l}"),
            [l, l + 1],
            agm,
            Some([l + 2, l + 3]),
        );
        let round = [
            Form::<5>::zero().with::<0, 1>(one),
            Form::zero().with::<0, 2>(one),
            Form::zero().with::<0, 3>(one),
            Form::zero().with::<0, 4>(one),
        ];
        own_batch(
            b.v,
            &mut r,
            format!("batch window rect round {l}"),
            [l, x, 2 * x, 3 * x, 4 * x],
            round,
            Some([l + 1; 4]),
        );
        let group = [
            Form::<6>::zero().with::<0, 0>(one),
            Form::zero().with::<0, 1>(one),
            Form::zero().with::<0, 2>(one),
        ];
        own_batch(
            b.v,
            &mut r,
            format!("batch window theta group {l}"),
            [l, m, s, 0, 0, 0],
            group,
            Some([l, m, s]),
        );
    }
}

// A batch through batch_mul_dyn, its buffers of `outs` limbs (None: every output in full).
fn own_batch<const I: usize, const O: usize>(
    v: &mut Vec<Item>,
    r: &mut Rng,
    name: String,
    lens: [usize; I],
    forms: [Form<I>; O],
    outs: Option<[usize; O]>,
) {
    let ins = lens.map(|l| r.vec(l));
    let full = batch_out_lens(&std::array::from_fn(|i| &ins[i][..]), &forms);
    let out_lens = std::array::from_fn(|k| outs.map_or(full[k], |o| o[k].min(full[k])).max(1));
    List::new("batch", v).batch(name, ins, forms, out_lens, true, batch_mul_dyn);
}

// The NTT entries every caller reaches, at sizes either side of the crate's pool floors.
fn ntt_items(v: &mut Vec<Item>) {
    let mut r = Rng(0x2545_f491_4f6c_dd1d);
    let mut b = List::new("ntt", v);
    let triple = triple_forms();
    for n in [300, 1500, 4000] {
        let (x, y) = (r.vec(n), r.vec(n));
        b.bin(
            format!("ntt_entry_dyn {n}x{n}"),
            x.clone(),
            y.clone(),
            2 * n,
            2 * n - 1,
            ntt_entry_dyn,
        );
        b.bin(
            format!("ntt_entry_static<8192> {n}x{n}"),
            x,
            y,
            2 * n,
            2 * n - 1,
            ntt_entry_static::<8192>,
        );
        let z = r.vec(n);
        b.un(
            format!("ntt_sqr_entry_dyn {n}"),
            z,
            2 * n,
            2 * n - 1,
            ntt_sqr_entry_dyn,
        );
    }
    for n in [700, 3000] {
        let (l, s) = (r.vec(2 * n - 1), r.vec(n));
        b.mid(format!("ntt_mid_mul_dyn {n}"), l, s, n, ntt_mid_mul_dyn);
        b.batch(
            format!("ntt_batch_mul_dyn triple {n}"),
            [r.vec(n), r.vec(n)],
            triple,
            [2 * n; 3],
            false,
            ntt_batch_mul_dyn,
        );
    }
    #[cfg(feature = "gpu")]
    {
        b.muls(
            &mut r,
            "ntt_entry_dyn",
            &[
                (16384, 16384),
                (32768, 32768),
                (65536, 65536),
                (131_072, 131_072),
            ],
            ntt_entry_dyn,
        );
        b.sqrs(
            &mut r,
            "ntt_sqr_entry_dyn",
            &[65536, 131_072],
            ntt_sqr_entry_dyn,
        );
        let n = 65536usize;
        let (l, s) = (r.vec(2 * n - 1), r.vec(n));
        b.mid(format!("ntt_mid_mul_dyn {n}"), l, s, n, ntt_mid_mul_dyn);
    }
}

// The FFT entries every caller reaches, at sizes across serial and parallel thresholds: products,
// squares, middle products, cyclic squares, batches, and Toom-3.
fn fft_items(v: &mut Vec<Item>) {
    let mut r = Rng(0x736f_6d65_7073_6575);
    let mut b = List::new("fft", v);
    let triple = triple_forms();
    for n in [300usize, 1500, 4000, 8000] {
        let (x, y) = (r.vec(n), r.vec(n));
        b.bin(
            format!("fft_entry_dyn {n}x{n}"),
            x,
            y,
            2 * n,
            2 * n - 1,
            fft_entry_dyn,
        );
        let z = r.vec(n);
        b.un(
            format!("fft_sqr_entry_dyn {n}"),
            z,
            2 * n,
            2 * n - 1,
            fft_sqr_entry_dyn,
        );
    }
    for n in [700usize, 3000] {
        let (l, s) = (r.vec(2 * n - 1), r.vec(n));
        b.mid(format!("fft_mid_mul_dyn {n}"), l, s, n, fft_mid_mul_dyn);
        let m = bnm1_size(n);
        let a = r.vec(m);
        b.un_void(
            format!("fft_sqr_mod_bnm1_dyn {m}"),
            a,
            m,
            fft_sqr_mod_bnm1_dyn,
        );
        b.batch(
            format!("fft_batch_mul triple {n}"),
            [r.vec(n), r.vec(n)],
            triple,
            [2 * n; 3],
            false,
            fft_batch_mul,
        );
    }
    let mut m = List::new("mul", v);
    for n in [120usize, 400] {
        let (x, y) = (r.vec(n), r.vec(n));
        m.bin(
            format!("toom_3_entry_dyn {n}x{n}"),
            x,
            y,
            2 * n,
            2 * n - 1,
            toom_3_entry_dyn,
        );
        let z = r.vec(n);
        m.un(
            format!("toom_3_sqr_entry_dyn {n}"),
            z,
            2 * n,
            2 * n - 1,
            toom_3_sqr_entry_dyn,
        );
    }
}
