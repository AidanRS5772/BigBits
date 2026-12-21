//! Toom-3's timing and profiling harness: its entries (and Karatsuba's at the same shapes, for
//! reference) over each variant at the top level and a run of balanced sizes, its square's
//! entries (`toomsqr/*`, `staticsqr/*`) against the Karatsuba square's (`karasqr/*`), its scratch
//! sizing alone, and the limb kernels its interpolation calls (`kern/*`, on x of l limbs).
//!
//!   toom3_profile time [FILTER]          min, median and max ns a call over rounds, per case
//!   toom3_profile check                  every case against schoolbook, and an output digest
//!   toom3_profile loop CASE SECONDS      one case over and over, for a sampling profiler
//!   toom3_profile list                   the cases
use big_bits::utils::mul::{
    add_rsh1, addsub_divexact_by3, find_toom_3_scratch, find_toom_3_sqr_scratch,
    karatsuba_entry_dyn, karatsuba_sqr_entry_dyn, mul_buf, rsub_rsh1, sub_rsh1, sub_twice,
    toom_3_entry_dyn, toom_3_entry_static, toom_3_sqr_entry_dyn, toom_3_sqr_entry_static,
};
use big_bits::utils::utils::{dec_buf, inc_buf};
use std::{env, hint::black_box, time::Instant};

#[derive(Clone, Copy)]
enum Alg {
    Toom,
    Kara,
    Static,
    Sizing,
    // Squares of a (l = s): b is a.
    ToomSqr,
    KaraSqr,
    StaticSqr,
    SqrSizing,
    SparseToom,
    SparseKara,
    SparseToomSqr,
    SparseKaraSqr,
    Kern(Kern),
}

// The kernels alone. Their loops don't branch on the limbs, so x may drift from call to call, but
// inc_buf and dec_buf stop at the first limb that does not wrap: IncDec1 runs one limb each (x
// from 0) and IncDecAll every limb (x from all ones, to zero and back), 256 of each a call.
#[derive(Clone, Copy, PartialEq)]
enum Kern {
    AddRsh1,
    SubRsh1,
    RsubRsh1,
    AddBy3,
    SubBy3,
    IncDec1,
    IncDecAll,
    SubTwice,
}

struct Case {
    name: String,
    alg: Alg,
    l: usize,
    s: usize,
}

fn cases() -> Vec<Case> {
    let mut v = Vec::new();
    let mut add = |prefix: &str, alg: Alg, l: usize, s: usize| {
        v.push(Case {
            name: format!("{prefix}/{l}x{s}"),
            alg,
            l,
            s,
        })
    };
    let balanced = [200, 300, 600, 1200, 2400, 4800, 9600];
    // Toom-(3,2) and Toom-(3,1) at the top level (s in (k, 2k] and s <= k, k = ceil(l / 3)).
    let ragged = [
        (300, 200),
        (900, 600),
        (2400, 1600),
        (800, 250),
        (3000, 400),
    ];
    for &n in &balanced {
        add("toom", Alg::Toom, n, n);
    }
    for &(l, s) in &ragged {
        add("toom", Alg::Toom, l, s);
    }
    for &n in &balanced {
        add("kara", Alg::Kara, n, n);
    }
    for &(l, s) in &ragged {
        add("kara", Alg::Kara, l, s);
    }
    for (l, s) in [(600, 600), (2400, 2400), (900, 600)] {
        add("static", Alg::Static, l, s);
    }
    for (l, s) in [
        (200, 200),
        (600, 600),
        (2400, 2400),
        (9600, 9600),
        (800, 250),
    ] {
        add("sizing", Alg::Sizing, l, s);
    }
    for &n in &balanced {
        add("toomsqr", Alg::ToomSqr, n, n);
    }
    for &n in &balanced {
        add("karasqr", Alg::KaraSqr, n, n);
    }
    for n in [600, 2400] {
        add("staticsqr", Alg::StaticSqr, n, n);
    }
    for n in [200, 600, 2400, 9600] {
        add("sizingsqr", Alg::SqrSizing, n, n);
    }
    for &n in &[600, 2400] {
        add("sparse_toom", Alg::SparseToom, n, n);
        add("sparse_toomsqr", Alg::SparseToomSqr, n, n);
    }
    for &n in &[256, 600] {
        add("sparse_kara", Alg::SparseKara, n, n);
        add("sparse_karasqr", Alg::SparseKaraSqr, n, n);
    }
    for (name, kern) in [
        ("add_rsh1", Kern::AddRsh1),
        ("sub_rsh1", Kern::SubRsh1),
        ("rsub_rsh1", Kern::RsubRsh1),
        ("add_by3", Kern::AddBy3),
        ("sub_by3", Kern::SubBy3),
        ("sub_twice", Kern::SubTwice),
    ] {
        // 2k + 1 for k = 200, 400, 800, 1600, 3200, and short ones.
        for n in [9, 33, 401, 801, 1601, 3201, 6401] {
            add(&format!("kern/{name}"), Alg::Kern(kern), n, n);
        }
    }
    for n in [1, 4, 64] {
        add("kern/incdec1", Alg::Kern(Kern::IncDec1), n, n);
        add("kern/incdecall", Alg::Kern(Kern::IncDecAll), n, n);
    }
    v
}

// splitmix64: fixed operands for every build.
fn operand(n: usize, seed: u64) -> Vec<u64> {
    let mut x = seed;
    let mut v: Vec<u64> = (0..n)
        .map(|_| {
            x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = x;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^ (z >> 31)
        })
        .collect();
    v[n - 1] |= 1;
    v
}

// The static entry at the smallest N each case fits.
fn run_static(a: &[u64], b: &[u64], out: &mut [u64]) -> u64 {
    match a.len() + b.len() - 1 {
        n if n <= 1200 => toom_3_entry_static::<1200>(a, b, out),
        n if n <= 1500 => toom_3_entry_static::<1500>(a, b, out),
        _ => toom_3_entry_static::<4800>(a, b, out),
    }
}

// The static square entry at the smallest N each case fits.
fn run_static_sqr(a: &[u64], out: &mut [u64]) -> u64 {
    match 2 * a.len() - 1 {
        n if n <= 1200 => toom_3_sqr_entry_static::<1200>(a, out),
        _ => toom_3_sqr_entry_static::<4800>(a, out),
    }
}

// One call of the case; the product's limbs go to out.
#[inline(never)]
fn call(c: &Case, a: &[u64], b: &[u64], out: &mut [u64]) -> u64 {
    match c.alg {
        Alg::Toom | Alg::SparseToom => toom_3_entry_dyn(black_box(a), black_box(b), black_box(out)),
        Alg::Kara | Alg::SparseKara => {
            karatsuba_entry_dyn(black_box(a), black_box(b), black_box(out))
        }
        Alg::Static => run_static(black_box(a), black_box(b), black_box(out)),
        Alg::Sizing => find_toom_3_scratch(black_box(c.l), black_box(c.s)) as u64,
        Alg::ToomSqr | Alg::SparseToomSqr => toom_3_sqr_entry_dyn(black_box(a), black_box(out)),
        Alg::KaraSqr | Alg::SparseKaraSqr => karatsuba_sqr_entry_dyn(black_box(a), black_box(out)),
        Alg::StaticSqr => run_static_sqr(black_box(a), black_box(out)),
        Alg::SqrSizing => find_toom_3_sqr_scratch(black_box(c.l)) as u64,
        Alg::Kern(k) => {
            let (x, y) = (black_box(&mut out[..c.l]), black_box(b));
            match k {
                Kern::AddRsh1 => add_rsh1(x, y),
                Kern::SubRsh1 => sub_rsh1(x, y),
                Kern::RsubRsh1 => rsub_rsh1(x, y),
                Kern::AddBy3 => addsub_divexact_by3(x, y, true),
                Kern::SubBy3 => addsub_divexact_by3(x, y, false),
                Kern::SubTwice => return sub_twice(x, y),
                Kern::IncDec1 | Kern::IncDecAll => {
                    let mut c = 0;
                    for _ in 0..256 {
                        c +=
                            inc_buf(black_box(&mut *x)) as u64 + dec_buf(black_box(&mut *x)) as u64;
                    }
                    return c;
                }
            }
            0
        }
    }
}

fn inputs(c: &Case) -> (Vec<u64>, Vec<u64>, Vec<u64>) {
    let mut a = operand(c.l, c.l as u64 * 7919);
    let mut b = match c.alg {
        Alg::ToomSqr | Alg::KaraSqr | Alg::StaticSqr | Alg::SparseToomSqr | Alg::SparseKaraSqr => {
            a.clone()
        }
        _ => operand(c.s, c.s as u64 * 104_729 + 1),
    };
    match c.alg {
        Alg::SparseToom | Alg::SparseKara | Alg::SparseToomSqr | Alg::SparseKaraSqr => {
            // Zero the middle third and low half-tail so Karatsuba/Toom-3 trimming triggers.
            let n = a.len();
            a[n / 6..n / 2].fill(0);
            a[n * 2 / 3..n - 2].fill(0);
            b[n / 6..n / 2].fill(0);
            b[n * 2 / 3..n - 2].fill(0);
        }
        _ => {}
    }
    let fill = match c.alg {
        Alg::Kern(Kern::IncDecAll) => u64::MAX,
        _ => 0,
    };
    (a, b, vec![fill; c.l + c.s - 1])
}

// Rounds of a batch sized to about 20 ms; ns a call: min, median, max.
fn time(c: &Case) -> (f64, f64, f64) {
    let (a, b, mut out) = inputs(c);
    let mut batch = 1u64;
    loop {
        let t = Instant::now();
        for _ in 0..batch {
            black_box(call(c, &a, &b, &mut out));
        }
        if t.elapsed().as_secs_f64() > 0.02 {
            break;
        }
        batch *= 2;
    }
    let mut ns: Vec<f64> = (0..15)
        .map(|_| {
            let t = Instant::now();
            for _ in 0..batch {
                black_box(call(c, &a, &b, &mut out));
            }
            t.elapsed().as_secs_f64() * 1e9 / batch as f64
        })
        .collect();
    ns.sort_by(|x, y| x.partial_cmp(y).unwrap());
    (ns[0], ns[ns.len() / 2], ns[ns.len() - 1])
}

fn main() {
    let args: Vec<String> = env::args().skip(1).filter(|a| a != "--bench").collect();
    let all = cases();
    match args.first().map(String::as_str) {
        Some("time") => {
            let filter = args.get(1).map(String::as_str).unwrap_or("");
            println!("case\tmin_ns\tmedian_ns\tmax_ns");
            for c in all.iter().filter(|c| c.name.contains(filter)) {
                let (lo, med, hi) = time(c);
                println!("{}\t{lo:.0}\t{med:.0}\t{hi:.0}", c.name);
            }
        }
        Some("check") => {
            let mut digest = 0xcbf2_9ce4_8422_2325u64;
            for c in all
                .iter()
                .filter(|c| !matches!(c.alg, Alg::Sizing | Alg::SqrSizing | Alg::Kern(_)))
            {
                let (a, b, mut out) = inputs(c);
                let top = call(c, &a, &b, &mut out);
                let mut want = vec![0; c.l + c.s - 1];
                let want_top = mul_buf(&a, &b, &mut want);
                assert!(
                    out == want && top == want_top,
                    "{} differs from schoolbook",
                    c.name
                );
                for &x in out.iter().chain([&top]) {
                    digest = (digest ^ x).wrapping_mul(0x100_0000_01b3);
                }
            }
            println!("every case matches schoolbook; digest {digest:#018x}");
        }
        Some("loop") => {
            let name = &args[1];
            let secs: f64 = args[2].parse().unwrap();
            let c = all.iter().find(|c| &c.name == name).expect("no such case");
            let (a, b, mut out) = inputs(c);
            let t = Instant::now();
            let mut calls = 0u64;
            while t.elapsed().as_secs_f64() < secs {
                for _ in 0..16 {
                    black_box(call(c, &a, &b, &mut out));
                }
                calls += 16;
            }
            println!("{name}: {calls} calls in {secs} s");
        }
        Some("list") => all.iter().for_each(|c| println!("{}", c.name)),
        _ => eprintln!("usage: toom3_profile time [FILTER] | check | loop CASE SECONDS | list"),
    }
}
