use crate::utils::trans::theta_plan::{ThetaPlan, ThetaPlans, MAX_VALUES, THETA_MAX_TERMS};

// Every value's exponent is its operands' sum, operands come earlier, and the terms are exactly
// q^(n²) for n = 1..=2T + 1, each once.
fn check_valid(p: &ThetaPlan, t: usize, what: &str) {
    let k = 2 * t + 1;
    assert!(p.values >= 1 && p.values <= MAX_VALUES, "{what}");
    assert_eq!((p.exp[0], p.op[0].term), (1, 1), "{what}: value 0 is q");
    let mut seen = vec![false; k + 1];
    seen[1] = true;
    for v in 1..p.values {
        let o = p.op[v];
        let (a, b) = (o.a as usize, o.b as usize);
        assert!(a < v && b < v, "{what}: value {v} reads a later value");
        assert_eq!(p.exp[v], p.exp[a] + p.exp[b], "{what}: value {v}");
        let e = p.exp[v] as usize;
        let n = (1..=k).find(|&n| n * n == e).unwrap_or(0);
        assert_eq!(o.term as usize, n, "{what}: value {v}'s term");
        if n != 0 {
            assert!(!seen[n], "{what}: term {n} twice");
            seen[n] = true;
        }
    }
    assert!(seen.iter().skip(1).all(|&s| s), "{what}: a term is missing");
}

// A value's level is one past the later of its operands' (q's is 0), so no op reads a value of
// its own level; by_level is every value once, q first, in level order, a level's ops by their
// operands. The transforms a plan takes a level a batch, each value read once a level, against
// the ops' own (2 a square, 3 a product).
fn check_levels(p: &ThetaPlan, what: &str) -> (usize, usize) {
    assert_eq!((p.level[0], p.by_level[0]), (0, 0), "{what}: q");
    for v in 1..p.values {
        let (a, b) = (p.op[v].a as usize, p.op[v].b as usize);
        assert_eq!(
            p.level[v],
            1 + p.level[a].max(p.level[b]),
            "{what}: value {v}'s level"
        );
    }
    let order = &p.by_level[..p.values];
    let mut seen = vec![false; p.values];
    for &v in order {
        assert!(
            !std::mem::replace(&mut seen[v as usize], true),
            "{what}: value {v} twice"
        );
    }
    let key = |&v: &u8| (p.level[v as usize], p.op[v as usize].a, p.op[v as usize].b);
    assert!(
        order[1..].windows(2).all(|w| key(&w[0]) < key(&w[1])),
        "{what}: by_level's order"
    );
    let (mut own, mut batched) = (0, 0);
    let levels = p.level[..p.values].iter().copied().max().unwrap();
    for level in 1..=levels {
        let ops: Vec<usize> = (1..p.values).filter(|&v| p.level[v] == level).collect();
        let mut read: Vec<u8> = ops.iter().flat_map(|&v| [p.op[v].a, p.op[v].b]).collect();
        read.sort();
        read.dedup();
        own += ops
            .iter()
            .map(|&v| if p.op[v].a == p.op[v].b { 2 } else { 3 })
            .sum::<usize>();
        batched += read.len() + ops.len();
    }
    assert!(
        batched <= own,
        "{what}: {batched} transforms by levels, {own} op by op"
    );
    (own, batched)
}

#[test]
fn test_theta_plan_levels() {
    macro_rules! all {
        ($($t:literal)*) => { $(
            for (plan, name) in [(&ThetaPlans::<$t>::SERIAL, "serial"), (&ThetaPlans::<$t>::PARALLEL, "parallel")] {
                check_levels(plan, &format!("T={} {name}", $t));
            }
        )* };
    }
    all!(0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16);
    // T = 3's serial plan: 2, 4, 8 each alone, then 9 and 16 on 8, then 25, 18 and 13 on 9.
    let s = ThetaPlans::<3>::SERIAL;
    assert_eq!(s.level[1..s.values], [1, 2, 3, 4, 4, 5, 5, 6, 5, 7]);
    assert_eq!(check_levels(&s, "T=3 serial"), (24, 21));
}

// Running the ops in order, no slot is written while its value still has a reader, and slots is
// the most values alive at once (an operand is alive while the op reading it last runs).
fn check_slots(p: &ThetaPlan, what: &str) {
    let mut last = vec![0; p.values];
    for v in 1..p.values {
        last[p.op[v].a as usize] = v;
        last[p.op[v].b as usize] = v;
    }
    let mut owner = vec![None; p.slots];
    let mut peak = 0;
    for v in 0..p.values {
        let s = p.slot[v] as usize;
        assert!(s < p.slots, "{what}");
        if let Some(u) = owner[s] {
            assert!(
                last[u] < v,
                "{what}: value {v} overwrites value {u}, read at {}",
                last[u]
            );
        }
        owner[s] = Some(v);
        peak = peak.max(1 + (0..v).filter(|&u| last[u] >= v).count());
    }
    assert_eq!(peak, p.slots, "{what}");
}

// Width-weighted work (squares 2, products 3, each times the window of the first term it feeds)
// and the dependency path's finish time with the same unit costs.
fn costs(p: &ThetaPlan, t: usize) -> (u64, u64) {
    let c = 4 * (t as u64 + 1).pow(2);
    let weight = |n: u64| c - (n * n - (n & 1));
    // The first term each value feeds is the smallest one reachable from it.
    let mut first = vec![u64::MAX; p.values];
    for v in (0..p.values).rev() {
        if p.op[v].term != 0 {
            first[v] = first[v].min(p.op[v].term as u64);
        }
        if v > 0 {
            for i in [p.op[v].a, p.op[v].b] {
                first[i as usize] = first[i as usize].min(first[v]);
            }
        }
    }
    let (mut work, mut fin) = (0, vec![0; p.values]);
    for v in 1..p.values {
        let o = p.op[v];
        let d = if o.a == o.b { 2 } else { 3 };
        work += d * weight(first[v]);
        fin[v] = fin[o.a as usize].max(fin[o.b as usize]) + d;
    }
    (work, fin.into_iter().max().unwrap_or(0))
}

// The current recurrence's work: q², then B_n = B_(n-1) q² and A_n = A_(n-1) B_n per n.
fn recurrence_work(t: usize) -> u64 {
    let c = 4 * (t as u64 + 1).pow(2);
    let weight = |n: u64| c - (n * n - (n & 1));
    if t == 0 {
        return 0;
    }
    2 * weight(2) + (2..=2 * t as u64 + 1).map(|n| 6 * weight(n)).sum::<u64>()
}

fn check<const T: usize>() {
    let (s, p) = (ThetaPlans::<T>::SERIAL, ThetaPlans::<T>::PARALLEL);
    for (plan, name) in [(&s, "serial"), (&p, "parallel")] {
        let what = format!("T={T} {name}");
        check_valid(plan, T, &what);
        check_slots(plan, &what);
    }
    let ((sw, ss), (pw, ps)) = (costs(&s, T), costs(&p, T));
    assert!(
        sw <= recurrence_work(T),
        "T={T}: serial work {sw} past the recurrence's"
    );
    assert!(sw <= pw, "T={T}: serial work {sw} past parallel's {pw}");
    assert!(ps <= ss, "T={T}: parallel span {ps} past serial's {ss}");
    assert!(p.width >= 1 && p.width <= p.values, "T={T}");
}

macro_rules! check_all {
    ($($t:literal)*) => { $(check::<$t>();)* };
}

#[test]
fn test_theta_plans_valid() {
    check_all!(0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16);
    assert_eq!(THETA_MAX_TERMS, 16);
}

fn exps(p: &ThetaPlan) -> Vec<u16> {
    p.exp[1..p.values].to_vec()
}

// From the scratch reference (integer costs, first minimum kept).
#[test]
fn test_theta_plans_t3() {
    let (s, p) = (ThetaPlans::<3>::SERIAL, ThetaPlans::<3>::PARALLEL);
    assert_eq!(exps(&s), [2, 4, 8, 9, 16, 25, 18, 36, 13, 49]);
    assert_eq!(exps(&p), [2, 4, 8, 9, 16, 17, 32, 25, 36, 49]);
    // 18 = 9 + 9 and 36 = 18 + 18 are squares, 13 = 4 + 9 a product.
    assert_eq!(
        s.op[7],
        crate::utils::trans::theta_plan::ThetaOp {
            a: 4,
            b: 4,
            term: 0
        }
    );
    assert_eq!(s.op[8].a, s.op[8].b);
    assert_ne!(s.op[9].a, s.op[9].b);
    assert_eq!((s.slots, p.slots), (4, 6));
    assert_eq!(costs(&s, 3).0 * 1000 / recurrence_work(3), 587);
}

// Verify T = 0, T = 1, and T = 4 parallel plans exercise all `SlotPool` / `Flow` invariants:
// T = 0 is `v == 0` alone; T = 1 includes squares (`o.a == o.b`); T = 4 has `width >= 2`,
// multi-consumer sibling reads, and slot reuse (`values > slots`).
#[test]
fn test_theta_plans_slot_pool_coverage() {
    let p0 = ThetaPlans::<0>::PARALLEL;
    assert_eq!((p0.values, p0.slots, p0.width), (1, 1, 1));

    let p1 = ThetaPlans::<1>::PARALLEL;
    assert!(
        (1..p1.values).any(|v| p1.op[v].a == p1.op[v].b),
        "T=1 has squares"
    );

    let p4 = ThetaPlans::<4>::PARALLEL;
    assert!(p4.width >= 2, "T=4 parallel plan must have width >= 2");
    assert!(p4.values > p4.slots, "T=4 parallel plan must reuse slots");
    let mut readers = [0usize; MAX_VALUES];
    for v in 1..p4.values {
        let o = p4.op[v];
        readers[o.a as usize] += 1;
        if o.b != o.a {
            readers[o.b as usize] += 1;
        }
    }
    assert!(
        readers.iter().any(|&r| r >= 2),
        "T=4 parallel plan must have multi-consumer values"
    );
}
