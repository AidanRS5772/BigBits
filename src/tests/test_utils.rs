use super::{rand_vec, structured_vec, to_u128};
use crate::utils::mul::{
    add_into, add_rsh1, addsub_divexact_by3, rsub_rsh1, split_buf, split_buf_mut, sub_into,
    sub_rsh1, sub_twice,
};
use crate::utils::utils::*;
use crate::utils::DynScratch;
use std::cmp::Ordering::*;

// ─── trim_lz ────────────────────────────────────────────────────────────────

#[test]
fn test_trim_lz_empty() {
    let mut v: Vec<u64> = vec![];
    trim_lz(&mut v);
    assert!(v.is_empty());
}

#[test]
fn test_trim_lz_single_zero() {
    let mut v = vec![0u64];
    trim_lz(&mut v);
    assert!(v.is_empty());
}

#[test]
fn test_trim_lz_all_zeros() {
    let mut v = vec![0u64, 0, 0];
    trim_lz(&mut v);
    assert!(v.is_empty());
}

#[test]
fn test_trim_lz_no_change() {
    let mut v = vec![1u64, 2, 3];
    trim_lz(&mut v);
    assert_eq!(v, vec![1, 2, 3]);
}

#[test]
fn test_trim_lz_trailing_zeros() {
    let mut v = vec![1u64, 2, 0];
    trim_lz(&mut v);
    assert_eq!(v, vec![1, 2]);
}

#[test]
fn test_trim_lz_interior_zero_stays() {
    let mut v = vec![0u64, 1, 0];
    trim_lz(&mut v);
    assert_eq!(v, vec![0, 1]);
}

#[test]
fn test_trim_lz_single_nonzero() {
    let mut v = vec![42u64];
    trim_lz(&mut v);
    assert_eq!(v, vec![42]);
}

// ─── buf_len ────────────────────────────────────────────────────────────────

#[test]
fn test_buf_len_empty() {
    assert_eq!(buf_len(&[]), 0);
}

#[test]
fn test_buf_len_single_zero() {
    assert_eq!(buf_len(&[0]), 0);
}

#[test]
fn test_buf_len_all_zeros() {
    assert_eq!(buf_len(&[0, 0, 0]), 0);
}

#[test]
fn test_buf_len_single_nonzero() {
    assert_eq!(buf_len(&[1]), 1);
}

#[test]
fn test_buf_len_trailing_zero() {
    assert_eq!(buf_len(&[1, 0]), 1);
}

#[test]
fn test_buf_len_leading_nonzero() {
    assert_eq!(buf_len(&[0, 1]), 2);
}

#[test]
fn test_buf_len_multi() {
    assert_eq!(buf_len(&[0, 0, 1]), 3);
}

// ─── scmp ───────────────────────────────────────────────────────────────────

#[test]
fn test_scmp_positive_orders() {
    assert_eq!(scmp(false, Less), Less);
    assert_eq!(scmp(false, Equal), Equal);
    assert_eq!(scmp(false, Greater), Greater);
}

#[test]
fn test_scmp_negative_reverses() {
    assert_eq!(scmp(true, Less), Greater);
    assert_eq!(scmp(true, Equal), Equal);
    assert_eq!(scmp(true, Greater), Less);
}

// ─── push_prim2 ─────────────────────────────────────────────────────────────

#[test]
fn test_push_prim2_zero() {
    let mut v: Vec<u64> = vec![];
    push_prim2(&mut v, 0);
    assert!(v.is_empty());
}

#[test]
fn test_push_prim2_one_limb() {
    let mut v: Vec<u64> = vec![];
    push_prim2(&mut v, 1);
    assert_eq!(v, vec![1]);
}

#[test]
fn test_push_prim2_max_u64() {
    let mut v: Vec<u64> = vec![];
    push_prim2(&mut v, u64::MAX as u128);
    assert_eq!(v, vec![u64::MAX]);
}

#[test]
fn test_push_prim2_two_limbs() {
    let mut v: Vec<u64> = vec![];
    push_prim2(&mut v, u64::MAX as u128 + 1); // = 2^64
    assert_eq!(v, vec![0, 1]);
}

#[test]
fn test_push_prim2_max_u128() {
    let mut v: Vec<u64> = vec![];
    push_prim2(&mut v, u128::MAX);
    assert_eq!(v, vec![u64::MAX, u64::MAX]);
}

// ─── combine_u64 ────────────────────────────────────────────────────────────

#[test]
fn test_combine_u64_zeros() {
    assert_eq!(combine_u64(0, 0), 0u128);
}

#[test]
fn test_combine_u64_low_only() {
    assert_eq!(combine_u64(u64::MAX, 0), u64::MAX as u128);
}

#[test]
fn test_combine_u64_high_only() {
    assert_eq!(combine_u64(0, 1), 1u128 << 64);
}

#[test]
fn test_combine_u64_both_max() {
    assert_eq!(combine_u64(u64::MAX, u64::MAX), u128::MAX);
}

#[test]
fn test_combine_u64_roundtrip() {
    for val in [0u128, 1, u64::MAX as u128, 1u128 << 64, u128::MAX] {
        let lo = val as u64;
        let hi = (val >> 64) as u64;
        assert_eq!(combine_u64(lo, hi), val, "roundtrip failed for {val}");
    }
}

// ─── mul_u64 ────────────────────────────────────────────────────────────────

#[test]
fn test_mul_u64_edges_and_random() {
    let edges = [
        0u64,
        1,
        2,
        (1u64 << 32) - 1,
        1u64 << 32,
        1u64 << 63,
        u64::MAX - 1,
        u64::MAX,
    ];
    for &a in &edges {
        for &b in &edges {
            let (hi, lo) = mul_u64(a, b);
            assert_eq!(
                combine_u64(lo, hi),
                a as u128 * b as u128,
                "a={a:#x} b={b:#x}"
            );
        }
    }
    let mut seed = 0x1234_5678_9abc_def0u64;
    let mut next = || {
        seed = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        seed
    };
    for _ in 0..256 {
        let (a, b) = (next(), next());
        let (hi, lo) = mul_u64(a, b);
        assert_eq!(
            combine_u64(lo, hi),
            a as u128 * b as u128,
            "a={a:#x} b={b:#x}"
        );
    }
}

// ─── bit_len / bits ─────────────────────────────────────────────────────────

#[test]
fn test_bit_len_and_bits() {
    assert_eq!(bit_len(0), 0);
    assert_eq!(bit_len(1), 1);
    assert_eq!(bit_len(2), 2);
    assert_eq!(bit_len(3), 2);
    assert_eq!(bit_len(1u64 << 63), 64);
    assert_eq!(bit_len(u64::MAX), 64);

    assert_eq!(bits(&[]), 0);
    assert_eq!(bits(&[1]), 1);
    assert_eq!(bits(&[u64::MAX]), 64);
    assert_eq!(bits(&[0, 1]), 65);
    assert_eq!(bits(&[0, 1u64 << 63]), 128);
    assert_eq!(bits(&[123, 456, 7]), 131);
}

// ─── split_buf, split_buf_mut ───────────────────────────────────────────────

#[test]
fn test_split_buf_by_sizes() {
    // Empty pieces, an empty rest, all of buf in the pieces.
    let cases: [[usize; 2]; 6] = [[3, 3], [0, 0], [0, 10], [10, 0], [4, 0], [5, 5]];
    let buf: Vec<u64> = (0..10).collect();
    for sizes in cases {
        let ([p0, p1], rest) = split_buf(&buf, sizes);
        let (a, b) = (sizes[0], sizes[0] + sizes[1]);
        assert_eq!(
            (p0, p1, rest),
            (&buf[..a], &buf[a..b], &buf[b..]),
            "sizes {sizes:?}"
        );

        let mut copy = buf.clone();
        let ([m0, m1], mrest) = split_buf_mut(&mut copy, sizes);
        assert_eq!((&*m0, &*m1, &*mrest), (p0, p1, rest), "sizes {sizes:?}");
        // The pieces are writable and land where split_buf reads them.
        m1.fill(u64::MAX);
        assert!(copy[a..b].iter().all(|&x| x == u64::MAX), "sizes {sizes:?}");
    }
}

#[test]
#[should_panic]
fn test_split_buf_mut_past_end_panics() {
    let mut buf = [0u64; 4];
    split_buf_mut(&mut buf, [2, 3]);
}

// ─── add_buf, sub_buf at every length ───────────────────────────────────────

// Against a limb loop at every length to 40: each head of the asm's 4-limb blocks (both
// architectures) under up to nine blocks, lhs as long as rhs or up to two limbs longer (carry_asm
// past rhs's end, over limbs that carry or borrow on), with carries and borrows that run the whole
// length.
#[test]
fn test_add_buf_sub_buf_every_length() {
    use rand::{rngs::StdRng, SeedableRng};
    let mut rng = StdRng::seed_from_u64(0xadd5_0b);
    let reference = |x: &[u64], y: &[u64], add: bool| {
        let mut c = false;
        let v: Vec<u64> = (0..x.len())
            .map(|i| {
                let yi = y.get(i).copied().unwrap_or(0);
                let (s, o1) = if add {
                    x[i].overflowing_add(yi)
                } else {
                    x[i].overflowing_sub(yi)
                };
                let (s, o2) = if add {
                    s.overflowing_add(c as u64)
                } else {
                    s.overflowing_sub(c as u64)
                };
                c = o1 | o2;
                s
            })
            .collect();
        (v, c)
    };
    for m in 1..=40 {
        let mut one = vec![0; m];
        one[0] = 1;
        let r = rand_vec(m, m as u64 * 41 + 3);
        let mut neg_r = r.clone();
        twos_comp(&mut neg_r);
        let mut pairs = vec![
            (vec![u64::MAX; m], one.clone()),
            (vec![0; m], one),
            (r.clone(), neg_r),
            (r.clone(), r),
            (vec![u64::MAX; m], vec![u64::MAX; m]),
        ];
        for seed in 0..6u64 {
            pairs.push((structured_vec(m, &mut rng), structured_vec(m, &mut rng)));
            pairs.push((
                rand_vec(m, seed * 7 + m as u64),
                rand_vec(m, seed * 11 + m as u64 + 1),
            ));
        }
        for (x, y) in pairs {
            for extra in 0..=2 {
                for add in [true, false] {
                    let mut lhs = x.clone();
                    lhs.resize(m + extra, if add { u64::MAX } else { 0 });
                    let want = reference(&lhs, &y, add);
                    let c = if add {
                        add_buf(&mut lhs, &y)
                    } else {
                        sub_buf(&mut lhs, &y)
                    };
                    assert_eq!(
                        (lhs, c),
                        want,
                        "m {m} extra {extra} add {add} x {x:x?} y {y:x?}"
                    );
                }
            }
        }
    }
}

// ─── add_into, sub_into ─────────────────────────────────────────────────────

// Against a copy then add_buf / sub_buf: y as long as x and shorter, carries and borrows that run
// past y's end and out of x (all ones, zeros), and random limbs.
#[test]
fn test_add_into_sub_into() {
    let kinds = |n: usize, seed: u64| [vec![u64::MAX; n], vec![0; n], rand_vec(n, seed)];
    for n in 1..12 {
        for m in 0..=n {
            for (i, x) in kinds(n, n as u64 * 13).into_iter().enumerate() {
                for (j, y) in kinds(m, m as u64 * 17 + 5).into_iter().enumerate() {
                    for add in [true, false] {
                        let mut want = x.clone();
                        let wc = if add {
                            add_buf(&mut want, &y)
                        } else {
                            sub_buf(&mut want, &y)
                        };
                        let mut d = vec![0xdead_beef; n];
                        let c = if add {
                            add_into(&mut d, &x, &y)
                        } else {
                            sub_into(&mut d, &x, &y)
                        };
                        assert_eq!((d, c), (want, wc), "n {n} m {m} kinds {i} {j} add {add}");
                    }
                }
            }
        }
    }
}

// ─── addsub_divexact_by3 ────────────────────────────────────────────────────

// 3 q, less or plus a y added or taken first, divided back to q, for q random, all ones, zero,
// and limbs at B / 3 and 2B / 3.
#[test]
fn test_addsub_divexact_by3() {
    let third = u64::MAX / 3;
    let mut cases: Vec<Vec<u64>> = vec![
        vec![0; 4],
        vec![u64::MAX; 7],
        vec![1],
        vec![third, third + 1, 2 * third, 2 * third + 1],
    ];
    cases.extend((1..40).map(|n| rand_vec(n, n as u64 * 31)));
    let mut rng = rand::SeedableRng::seed_from_u64(0xb3_d1u64);
    cases.extend((1..40).map(|n| structured_vec(n, &mut rng)));
    for q in cases {
        let n = q.len();
        let mut t = q.clone();
        t.push(0);
        add_buf(&mut t, &q);
        add_buf(&mut t, &q);
        // (3q + y - y) / 3 with y under B^n, (3q - y + y) / 3 with y = 3q / 2, and y = 0.
        let mut y = rand_vec(n + 1, n as u64 * 7 + 1);
        y[n] = 0;
        let mut half = t.clone();
        shr_buf(&mut half, 1);
        for (y, add) in [(y, false), (half, true), (vec![0; n + 1], false)] {
            let mut x = t.clone();
            if add {
                sub_buf(&mut x, &y);
            } else {
                add_buf(&mut x, &y);
            }
            addsub_divexact_by3(&mut x, &y, add);
            assert_eq!(x[..n], q[..], "(3q ∓ y ± y) / 3 for q = {q:x?}, add {add}");
            assert_eq!(x[n], 0);
        }
    }
}

// ─── add_rsh1 / sub_rsh1 / rsub_rsh1 ────────────────────────────────────────

#[test]
fn test_addsub_rsh1() {
    use rand::{rngs::StdRng, SeedableRng};
    let mut e = Vec::<u64>::new();
    add_rsh1(&mut e, &[]);
    sub_rsh1(&mut e, &[]);
    rsub_rsh1(&mut e, &[]);

    let mut rng = StdRng::seed_from_u64(0x7003_a5b1);
    // Every length to 40: each remainder of the kernels' 8- (x86) and 4-limb (aarch64) blocks, with
    // up to four blocks.
    for n in 1..=40 {
        let mut cases: Vec<(Vec<u64>, Vec<u64>)> = vec![
            (vec![0; n], vec![0; n]),
            (vec![u64::MAX; n], vec![u64::MAX; n]),
            (vec![u64::MAX; n], vec![0; n]),
            (vec![0; n], vec![u64::MAX; n]),
            (vec![u64::MAX; n], vec![1; n]),
            (vec![1; n], vec![u64::MAX; n]),
        ];
        for seed in 0..8u64 {
            let a = rand_vec(n, seed * 97 + n as u64);
            let b = rand_vec(n, seed * 131 + n as u64 + 1);
            cases.push((a, b));
            let sa = structured_vec(n, &mut rng);
            let sb = structured_vec(n, &mut rng);
            cases.push((sa, sb));
        }
        for (a, b) in cases {
            // add_rsh1: (a + b) >> 1 including carry out of limb n - 1.
            let mut want = a.clone();
            let c = add_buf(&mut want, &b);
            shr_buf(&mut want, 1);
            if c {
                want[n - 1] |= 1u64 << 63;
            }
            let mut got = a.clone();
            add_rsh1(&mut got, &b);
            assert_eq!(got, want, "add_rsh1 n={n}");

            // Order (hi, lo) so hi >= lo for sub_rsh1 and rsub_rsh1.
            let (hi, lo) = if cmp_buf(&a, &b) != Less {
                (&a, &b)
            } else {
                (&b, &a)
            };
            let mut want_sub = hi.clone();
            assert!(!sub_buf(&mut want_sub, lo));
            shr_buf(&mut want_sub, 1);

            let mut got_sub = hi.clone();
            sub_rsh1(&mut got_sub, lo);
            assert_eq!(got_sub, want_sub, "sub_rsh1 n={n}");

            let mut got_rsub = lo.clone();
            rsub_rsh1(&mut got_rsub, hi);
            assert_eq!(got_rsub, want_sub, "rsub_rsh1 n={n}");
        }
    }
}

// ─── sub_twice ──────────────────────────────────────────────────────────────

// x - 2y against a limb-by-limb reference and against sub_mul(x, y, 2), the row it stands in for,
// at every length of y to 40 (each head of AArch64's 4-limb blocks under up to ten, and of
// x86-64's 8-limb blocks under up to five),
// x as long as y and longer (the borrow through x's tail), with y's top bit set and x under 2y (the
// owed limb 2), and guard limbs on both sides of x left alone.
#[test]
fn test_sub_twice() {
    use rand::{rngs::StdRng, SeedableRng};
    // x - 2y over x.len() limbs, returning what the limb above x owes.
    fn reference(x: &mut [u64], y: &[u64]) -> u64 {
        let m = y.len();
        let mut d: Vec<u64> = (0..m)
            .map(|i| y[i] << 1 | if i > 0 { y[i - 1] >> 63 } else { 0 })
            .collect();
        d.push(if m > 0 { y[m - 1] >> 63 } else { 0 });
        let mut borrow = 0u64;
        for (i, o) in x.iter_mut().enumerate() {
            let (t, b1) = o.overflowing_sub(d.get(i).copied().unwrap_or(0));
            let (t, b2) = t.overflowing_sub(borrow);
            *o = t;
            borrow = (b1 | b2) as u64;
        }
        borrow + d.iter().skip(x.len()).sum::<u64>()
    }
    const GUARD: u64 = 0x5eed_9a4d_5eed_9a4d;
    let mut e = Vec::<u64>::new();
    assert_eq!(sub_twice(&mut e, &[]), 0);
    let mut one = vec![7u64];
    assert_eq!(sub_twice(&mut one, &[]), 0);
    assert_eq!(one, [7]);

    let mut rng = StdRng::seed_from_u64(0x5ab7_7a1c);
    let mut owed_two = 0;
    for m in 1..=40 {
        let mut cases: Vec<(Vec<u64>, Vec<u64>)> = vec![
            (vec![0; m], vec![0; m]),
            (vec![0; m], vec![u64::MAX; m]),
            (vec![u64::MAX; m], vec![u64::MAX; m]),
            (vec![u64::MAX; m], vec![1 << 63; m]),
            (vec![0; m], vec![1 << 63; m]),
            (vec![1; m], vec![u64::MAX >> 1; m]),
        ];
        for seed in 0..6u64 {
            cases.push((
                rand_vec(m, seed * 101 + m as u64),
                rand_vec(m, seed * 103 + m as u64 + 1),
            ));
            cases.push((structured_vec(m, &mut rng), structured_vec(m, &mut rng)));
        }
        for (x0, y) in cases {
            for tail in [0usize, 1, 3] {
                for fill in [0u64, u64::MAX] {
                    let mut x = x0.clone();
                    x.resize(m + tail, fill);
                    let mut want = x.clone();
                    let want_owed = reference(&mut want, &y);
                    owed_two += (want_owed == 2) as usize;

                    let mut buf = vec![GUARD; m + tail + 2];
                    buf[1..=m + tail].copy_from_slice(&x);
                    let owed = sub_twice(&mut buf[1..=m + tail], &y);
                    let label = format!("m={m} tail={tail} fill={fill:#x} y={y:x?}");
                    assert_eq!(
                        (&buf[1..=m + tail], owed),
                        (&want[..], want_owed),
                        "{label}"
                    );
                    assert_eq!(
                        (buf[0], buf[m + tail + 1]),
                        (GUARD, GUARD),
                        "guards {label}"
                    );

                    let mut row = x.clone();
                    let row_owed = sub_mul(&mut row, &y, 2);
                    assert_eq!((&row, row_owed), (&want, want_owed), "sub_mul {label}");
                }
            }
        }
    }
    assert!(owed_two > 0, "no case owed 2");
}

// ─── eq_buf ─────────────────────────────────────────────────────────────────

#[test]
fn test_eq_buf_both_empty() {
    assert!(eq_buf(&[], &[]));
}

#[test]
fn test_eq_buf_zero_vs_empty() {
    assert!(eq_buf(&[0], &[]));
    assert!(eq_buf(&[], &[0]));
}

#[test]
fn test_eq_buf_multi_zeros_vs_empty() {
    assert!(eq_buf(&[0, 0], &[]));
}

#[test]
fn test_eq_buf_same_single() {
    assert!(eq_buf(&[1], &[1]));
}

#[test]
fn test_eq_buf_leading_zero_equal() {
    // [1, 0] represents the same value as [1]
    assert!(eq_buf(&[1, 0], &[1]));
    assert!(eq_buf(&[1], &[1, 0]));
}

#[test]
fn test_eq_buf_trailing_zero_in_longer_equal() {
    assert!(eq_buf(&[0, 1, 0], &[0, 1]));
}

#[test]
fn test_eq_buf_different_values() {
    assert!(!eq_buf(&[1], &[2]));
}

#[test]
fn test_eq_buf_different_limbs() {
    // [1, 0] != [0, 1]: different actual values
    assert!(!eq_buf(&[1, 0], &[0, 1]));
}

#[test]
fn test_eq_buf_nonzero_extra_limb() {
    // [0, 1] != [1]: second limb is nonzero
    assert!(!eq_buf(&[0, 1], &[1]));
}

// ─── cmp_buf ────────────────────────────────────────────────────────────────

#[test]
fn test_cmp_buf_both_empty() {
    assert_eq!(cmp_buf(&[], &[]), Equal);
}

#[test]
fn test_cmp_buf_zero_vs_empty() {
    assert_eq!(cmp_buf(&[0], &[]), Equal);
    assert_eq!(cmp_buf(&[], &[0]), Equal);
}

#[test]
fn test_cmp_buf_nonzero_vs_empty() {
    assert_eq!(cmp_buf(&[1], &[]), Greater);
    assert_eq!(cmp_buf(&[], &[1]), Less);
}

#[test]
fn test_cmp_buf_trailing_zero_equal() {
    assert_eq!(cmp_buf(&[1, 0], &[1]), Equal);
    assert_eq!(cmp_buf(&[1], &[1, 0]), Equal);
}

#[test]
fn test_cmp_buf_greater() {
    assert_eq!(cmp_buf(&[2], &[1]), Greater);
}

#[test]
fn test_cmp_buf_less() {
    assert_eq!(cmp_buf(&[1], &[2]), Less);
}

#[test]
fn test_cmp_buf_high_limb_dominates() {
    // [0, 1] = 2^64 > u64::MAX = [u64::MAX]
    assert_eq!(cmp_buf(&[0, 1], &[u64::MAX]), Greater);
}

#[test]
fn test_cmp_buf_equal_multi() {
    assert_eq!(cmp_buf(&[1, 1], &[1, 1]), Equal);
}

#[test]
fn test_cmp_buf_multi_differs_in_low_limb() {
    assert_eq!(cmp_buf(&[2, 1], &[1, 1]), Greater);
}

#[test]
fn test_eq_cmp_buf_unequal_trimmed_and_untrimmed_tails() {
    // Nonzero placed at every index of the longer tail, with matching and differing prefixes.
    for short_len in 0..=4 {
        let base = rand_vec(short_len, 0xec_10 + short_len as u64);
        for extra in 1..=5 {
            // All-zero tail: equal regardless of length.
            let mut padded = base.clone();
            padded.resize(short_len + extra, 0);
            assert!(eq_buf(&padded, &base));
            assert!(eq_buf(&base, &padded));
            assert_eq!(cmp_buf(&padded, &base), Equal);
            assert_eq!(cmp_buf(&base, &padded), Equal);

            // Nonzero at any position pos in short_len..short_len+extra (both trimmed top and buried).
            for pos in short_len..short_len + extra {
                let mut larger = padded.clone();
                larger[pos] = 1;
                assert!(!eq_buf(&larger, &base), "short={short_len} pos={pos}");
                assert!(!eq_buf(&base, &larger), "short={short_len} pos={pos}");
                assert_eq!(cmp_buf(&larger, &base), Greater);
                assert_eq!(cmp_buf(&base, &larger), Less);

                // Even when low limbs of larger are smaller than base, nonzero tail dominates.
                if short_len > 0 {
                    let mut low_smaller = vec![0u64; short_len + extra];
                    low_smaller[pos] = 1;
                    let max_short = vec![u64::MAX; short_len];
                    assert!(!eq_buf(&low_smaller, &max_short));
                    assert!(!eq_buf(&max_short, &low_smaller));
                    assert_eq!(cmp_buf(&low_smaller, &max_short), Greater);
                    assert_eq!(cmp_buf(&max_short, &low_smaller), Less);
                }
            }

            // All-zero tail with a differing low limb.
            if short_len > 0 {
                let mut diff_padded = padded.clone();
                diff_padded[0] ^= 1;
                let want = diff_padded[0].cmp(&base[0]);
                assert!(!eq_buf(&diff_padded, &base));
                assert!(!eq_buf(&base, &diff_padded));
                assert_eq!(cmp_buf(&diff_padded, &base), want);
                assert_eq!(cmp_buf(&base, &diff_padded), want.reverse());
            }
        }
    }
}

// ─── acc ────────────────────────────────────────────────────────────────────

// Addition (comp = 0)
#[test]
fn test_add_buf_basic() {
    let mut lhs = vec![5u64];
    assert!(!add_buf(&mut lhs, &[3]));
    assert_eq!(lhs, vec![8]);
}

#[test]
fn test_add_buf_carry_out() {
    let mut lhs = vec![u64::MAX];
    assert!(add_buf(&mut lhs, &[1]));
    assert_eq!(lhs, vec![0]);
}

#[test]
fn test_add_buf_carry_propagates() {
    let mut lhs = vec![u64::MAX, u64::MAX];
    assert!(add_buf(&mut lhs, &[1]));
    assert_eq!(lhs, vec![0, 0]);
}

#[test]
fn test_add_buf_carry_into_next_limb() {
    // [u64::MAX, 0] + [1] → [0, 1], no final carry
    let mut lhs = vec![u64::MAX, 0];
    assert!(!add_buf(&mut lhs, &[1]));
    assert_eq!(lhs, vec![0, 1]);
}

#[test]
fn test_add_buf_zeros() {
    let mut lhs = vec![0u64, 0];
    assert!(!add_buf(&mut lhs, &[0]));
    assert_eq!(lhs, vec![0, 0]);
}

#[test]
fn test_acc_add_empty_rhs() {
    let mut lhs = vec![u64::MAX];
    assert!(!add_buf(&mut lhs, &[]));
    assert_eq!(lhs, vec![u64::MAX]);
    assert!(!add_buf(&mut [], &[]));
    assert!(!sub_buf(&mut lhs, &[]));
    assert_eq!(lhs, vec![u64::MAX]);
    assert!(!sub_buf(&mut [], &[]));
}

#[test]
#[should_panic(expected = "lhs must be longer than rhs")]
fn test_add_buf_rejects_short_lhs() {
    add_buf(&mut [0], &[1, 2]);
}

#[test]
#[should_panic(expected = "lhs must be longer than rhs")]
fn test_add_buf_rejects_empty_lhs_len1_rhs() {
    add_buf(&mut [], &[0]);
}

#[test]
#[should_panic(expected = "lhs must be longer than rhs")]
fn test_sub_buf_rejects_empty_lhs_len1_rhs() {
    sub_buf(&mut [], &[0]);
}

#[test]
fn test_add_sub_buf_rhs_len1_fast_path() {
    for lhs_len in 1..=6 {
        for rhs0 in [0u64, 1, 2, 1u64 << 63, u64::MAX - 1, u64::MAX] {
            for init in [
                vec![0u64; lhs_len],
                vec![u64::MAX; lhs_len],
                rand_vec(lhs_len, lhs_len as u64 * 17 ^ rhs0),
            ] {
                let mut got = init.clone();
                let gc = add_buf(&mut got, &[rhs0]);
                let mut want = init.clone();
                let wc = add_prim(&mut want, rhs0);
                assert_eq!(
                    (got, gc),
                    (want, wc),
                    "add lhs_len={lhs_len} rhs0={rhs0:#x}"
                );

                let mut got = init.clone();
                let gb = sub_buf(&mut got, &[rhs0]);
                let mut want = init;
                let wb = sub_prim(&mut want, rhs0);
                assert_eq!(
                    (got, gb),
                    (want, wb),
                    "sub lhs_len={lhs_len} rhs0={rhs0:#x}"
                );
            }
        }
    }
}

// Subtraction (comp = 1): lhs ≥ rhs
#[test]
fn test_sub_buf_basic() {
    let mut lhs = vec![5u64];
    assert!(!sub_buf(&mut lhs, &[3]));
    assert_eq!(lhs, vec![2]);
}

#[test]
fn test_sub_buf_equal() {
    let mut lhs = vec![u64::MAX];
    assert!(!sub_buf(&mut lhs, &[u64::MAX]));
    assert_eq!(lhs, vec![0]);
}

#[test]
fn test_sub_buf_borrow_propagation() {
    // [0, 1] - [1] = [u64::MAX, 0], no underflow
    let mut lhs = vec![0u64, 1];
    assert!(!sub_buf(&mut lhs, &[1]));
    assert_eq!(lhs, vec![u64::MAX, 0]);
}

// Subtraction (comp = 1): lhs < rhs — returns true (caller should twos_comp)
#[test]
fn test_sub_buf_underflow() {
    let mut lhs = vec![3u64];
    assert!(sub_buf(&mut lhs, &[5]));
    // result is in two's-complement form; twos_comp([u64::MAX - 1]) = [2]
    twos_comp(&mut lhs);
    assert_eq!(lhs, vec![2]);
}

#[test]
#[should_panic(expected = "lhs must be longer than rhs")]
fn test_sub_buf_rejects_short_lhs() {
    sub_buf(&mut [0], &[1, 2]);
}

// ─── inc / dec ──────────────────────────────────────────────────────────────

#[test]
fn test_inc_buf_from_zero() {
    let mut v = vec![0u64];
    assert!(!inc_buf(&mut v));
    assert_eq!(v, vec![1]);
}

#[test]
fn test_inc_buf_overflow_single_limb() {
    let mut v = vec![u64::MAX];
    assert!(inc_buf(&mut v));
    assert_eq!(v, vec![0]);
}

#[test]
fn test_inc_buf_carry_into_second_limb() {
    let mut v = vec![u64::MAX, 0];
    assert!(!inc_buf(&mut v));
    assert_eq!(v, vec![0, 1]);
}

#[test]
fn test_inc_buf_overflow_all_max() {
    let mut v = vec![u64::MAX, u64::MAX];
    assert!(inc_buf(&mut v));
    assert_eq!(v, vec![0, 0]);
}

#[test]
fn test_inc_buf_no_carry_needed() {
    let mut v = vec![0u64, 1];
    assert!(!inc_buf(&mut v));
    assert_eq!(v, vec![1, 1]);
}

#[test]
fn test_dec_buf_from_one() {
    let mut v = vec![1u64];
    assert!(!dec_buf(&mut v));
    assert_eq!(v, vec![0]);
}

#[test]
fn test_dec_buf_underflow_zero() {
    let mut v = vec![0u64];
    assert!(dec_buf(&mut v));
    assert_eq!(v, vec![u64::MAX]);
}

#[test]
fn test_dec_buf_borrow_propagation() {
    // [0, 1] - 1 = [u64::MAX, 0]
    let mut v = vec![0u64, 1];
    assert!(!dec_buf(&mut v));
    assert_eq!(v, vec![u64::MAX, 0]);
}

#[test]
fn test_dec_buf_no_borrow() {
    let mut v = vec![u64::MAX];
    assert!(!dec_buf(&mut v));
    assert_eq!(v, vec![u64::MAX - 1]);
}

// Every place the carry or borrow can stop, to 9 limbs: k limbs that wrap (all ones for inc_buf,
// zeros for dec_buf), then one that does not, then the rest; and k = len, where it carries out.
#[test]
fn test_inc_buf_dec_buf_stop_sweep() {
    for len in 1..=9 {
        for k in 0..=len {
            for (inc, wrap) in [(true, u64::MAX), (false, 0)] {
                let mut v = rand_vec(len, (len * 10 + k) as u64);
                v[..k].fill(wrap);
                if k < len && v[k] == wrap {
                    v[k] ^= 1;
                }
                let mut want = v.clone();
                for l in want.iter_mut().take(k) {
                    *l = !wrap;
                }
                if k < len {
                    want[k] = if inc { v[k] + 1 } else { v[k] - 1 };
                }
                let c = if inc {
                    inc_buf(&mut v)
                } else {
                    dec_buf(&mut v)
                };
                assert_eq!((v, c), (want, k == len), "len {len} k {k} inc {inc}");
            }
        }
    }
}

#[test]
fn test_inc_buf_dec_buf_roundtrip() {
    for seed in [0u64, 1, 42, 999] {
        let orig = rand_vec(4, seed);
        let mut v = orig.clone();
        inc_buf(&mut v);
        dec_buf(&mut v);
        assert_eq!(v, orig, "roundtrip failed for seed {seed}");
    }
}

#[test]
fn test_inc_dec_buf_empty() {
    assert!(inc_buf(&mut []));
    assert!(dec_buf(&mut []));
}

#[test]
fn test_add_sub_prim_edges_and_propagation() {
    assert!(!add_prim(&mut [], 0));
    assert!(add_prim(&mut [], 1));
    assert!(!sub_prim(&mut [], 0));
    assert!(sub_prim(&mut [], 1));

    let mut v = [5u64, 9];
    assert!(!add_prim(&mut v, 0));
    assert_eq!(v, [5, 9]);
    assert!(!sub_prim(&mut v, 0));
    assert_eq!(v, [5, 9]);

    let mut v = [u64::MAX - 3, u64::MAX, 5];
    assert!(!add_prim(&mut v, 10));
    assert_eq!(v, [6, 0, 6]);

    let mut v = [3, 0, 5];
    assert!(!sub_prim(&mut v, 10));
    assert_eq!(v, [u64::MAX - 6, u64::MAX, 4]);

    let mut v = [u64::MAX, u64::MAX];
    assert!(add_prim(&mut v, u64::MAX));
    assert_eq!(v, [u64::MAX - 1, 0]);

    let mut v = [0, 0];
    assert!(sub_prim(&mut v, u64::MAX));
    assert_eq!(v, [1, u64::MAX]);
}

#[test]
fn test_add_prim_carry_stays_within_slice() {
    let mut storage = [u64::MAX, 7];
    assert!(add_prim(&mut storage[..1], 1));
    assert_eq!(storage, [0, 7]);

    let mut storage = [u64::MAX, u64::MAX, 7];
    assert!(add_prim(&mut storage[..2], 1));
    assert_eq!(storage, [0, 0, 7]);
}

#[test]
fn test_sub_prim_borrow_stays_within_slice() {
    let mut storage = [0, 7];
    assert!(sub_prim(&mut storage[..1], 1));
    assert_eq!(storage, [u64::MAX, 7]);

    let mut storage = [0, 0, 7];
    assert!(sub_prim(&mut storage[..2], 1));
    assert_eq!(storage, [u64::MAX, u64::MAX, 7]);
}

#[test]
#[should_panic(expected = "scratch split size overflow")]
fn test_scratch_splits_reject_size_overflow() {
    let mut scratch = DynScratch::acquire();
    let _ = scratch.get_splits_uninit([usize::MAX, 1]);
}

// ─── add_mul / sub_mul ──────────────────────────────────────────────────────

fn add_mul_limb_ref(x: &mut [u64], s: &[u64], d: u64) -> u64 {
    let mut carry = 0u64;
    for (x0, &s0) in x.iter_mut().zip(s) {
        let acc = s0 as u128 * d as u128 + *x0 as u128 + carry as u128;
        *x0 = acc as u64;
        carry = (acc >> 64) as u64;
    }
    carry
}

fn sub_mul_limb_ref(x: &mut [u64], s: &[u64], d: u64) -> u64 {
    let mut borrow = 0u64;
    for (x0, &s0) in x.iter_mut().zip(s) {
        let p = s0 as u128 * d as u128 + borrow as u128;
        let (r, b) = x0.overflowing_sub(p as u64);
        *x0 = r;
        borrow = (p >> 64) as u64 + b as u64;
    }
    borrow
}

fn add_mul_ref(x: &mut [u64], s: &[u64], d: u64) -> u64 {
    let mut carry = add_mul_limb_ref(&mut x[..s.len()], s, d);
    if x.len() == s.len() {
        return carry;
    }
    for x0 in &mut x[s.len()..] {
        let (r, c) = x0.overflowing_add(carry);
        *x0 = r;
        carry = c as u64;
    }
    carry
}

fn sub_mul_ref(x: &mut [u64], s: &[u64], d: u64) -> u64 {
    let mut borrow = sub_mul_limb_ref(&mut x[..s.len()], s, d);
    if x.len() == s.len() {
        return borrow;
    }
    for x0 in &mut x[s.len()..] {
        let (r, b) = x0.overflowing_sub(borrow);
        *x0 = r;
        borrow = b as u64;
    }
    borrow
}

const MUL_SWEEP_FACTORS: [u64; 5] = [1, 2, u64::MAX, u64::MAX - 1, 0x9E37_79B9_7F4A_7C15];

#[test]
fn test_mul_limb_empty_returns_zero() {
    assert_eq!(add_mul_limb(&mut [], &[], u64::MAX), 0);
    assert_eq!(sub_mul_limb(&mut [], &[], u64::MAX), 0);
}

#[test]
#[should_panic(expected = "x and s must have equal length")]
fn test_add_mul_limb_rejects_length_mismatch() {
    add_mul_limb(&mut [0, 0], &[1], 1);
}

#[test]
#[should_panic(expected = "x and s must have equal length")]
fn test_sub_mul_limb_rejects_length_mismatch() {
    sub_mul_limb(&mut [0], &[1, 2], 1);
}

#[test]
fn test_mul_limb_max_operands() {
    // (B^2 - 1) + (B^2 - 1)(B - 1) = B^3 - B = [0, MAX] + (B - 1)·B^2, so the carry limb is MAX.
    let mut x = [u64::MAX; 2];
    assert_eq!(add_mul_limb(&mut x, &[u64::MAX; 2], u64::MAX), u64::MAX);
    assert_eq!(x, [0, u64::MAX]);

    // 0 - (B^2 - 1)(B - 1) = [MAX, 0] - (B - 1)·B^2, so the borrow limb is MAX.
    let mut x = [0u64; 2];
    assert_eq!(sub_mul_limb(&mut x, &[u64::MAX; 2], u64::MAX), u64::MAX);
    assert_eq!(x, [u64::MAX, 0]);
}

#[test]
fn test_mul_limb_stays_within_slice() {
    let mut storage = [u64::MAX, u64::MAX, 7];
    add_mul_limb(&mut storage[..2], &[u64::MAX, u64::MAX], u64::MAX);
    assert_eq!(storage[2], 7);

    let mut storage = [0u64, 0, 7];
    sub_mul_limb(&mut storage[..2], &[u64::MAX, u64::MAX], u64::MAX);
    assert_eq!(storage[2], 7);
}

#[test]
fn test_mul_limb_random_sweep() {
    let mut seed = 100;
    for len in 1..=40 {
        for &d in &MUL_SWEEP_FACTORS {
            seed += 1;
            let s = rand_vec(len, seed);
            let x0 = rand_vec(len, seed + 10_000);

            let mut x = x0.clone();
            let mut expected = x0.clone();
            let expected_carry = add_mul_limb_ref(&mut expected, &s, d);
            assert_eq!(
                add_mul_limb(&mut x, &s, d),
                expected_carry,
                "add len={len} d={d:#x}"
            );
            assert_eq!(x, expected, "add len={len} d={d:#x}");

            let mut x = x0.clone();
            let mut expected = x0;
            let expected_borrow = sub_mul_limb_ref(&mut expected, &s, d);
            assert_eq!(
                sub_mul_limb(&mut x, &s, d),
                expected_borrow,
                "sub len={len} d={d:#x}"
            );
            assert_eq!(x, expected, "sub len={len} d={d:#x}");
        }
    }
}

#[test]
fn test_add_mul_zero_multiplier() {
    let s = rand_vec(5, 1);
    let x0 = rand_vec(7, 2);
    let mut x = x0.clone();
    assert_eq!(add_mul(&mut x, &s, 0), 0);
    assert_eq!(x, x0);
}

#[test]
fn test_add_mul_empty_s() {
    let mut x = vec![1u64, 2];
    assert_eq!(add_mul(&mut x, &[], u64::MAX), 0);
    assert_eq!(x, vec![1, 2]);
    assert_eq!(add_mul(&mut [], &[], u64::MAX), 0);
}

#[test]
#[should_panic(expected = "x must be at least as long as s")]
fn test_add_mul_rejects_shorter_x() {
    let mut x = vec![0u64; 1];
    add_mul(&mut x, &[1, 2], 3);
}

#[test]
#[should_panic(expected = "x must be at least as long as s")]
fn test_add_mul_d0_rejects_shorter_x() {
    let mut x = vec![0u64; 1];
    add_mul(&mut x, &[1, 2], 0);
}

#[test]
#[should_panic(expected = "x must be at least as long as s")]
fn test_add_mul_d1_rejects_shorter_x() {
    let mut x = vec![0u64; 1];
    add_mul(&mut x, &[1, 2], 1);
}

#[test]
#[should_panic(expected = "x must be at least as long as s")]
fn test_sub_mul_d0_rejects_shorter_x() {
    let mut x = vec![0u64; 1];
    sub_mul(&mut x, &[1, 2], 0);
}

#[test]
#[should_panic(expected = "x must be at least as long as s")]
fn test_sub_mul_d1_rejects_shorter_x() {
    let mut x = vec![0u64; 1];
    sub_mul(&mut x, &[1, 2], 1);
}

#[test]
fn test_add_mul_equal_length_returns_carry_limb() {
    let mut x = [u64::MAX; 2];
    assert_eq!(add_mul(&mut x, &[u64::MAX; 2], u64::MAX), u64::MAX);
    assert_eq!(x, [0, u64::MAX]);
}

#[test]
fn test_add_mul_max_carry_single_extra_limb() {
    let s = [u64::MAX; 4];
    let mut x = vec![u64::MAX; 5];
    let mut expected = x.clone();
    let expected_carry = add_mul_ref(&mut expected, &s, u64::MAX);
    assert_eq!(expected_carry, 1);
    assert_eq!(add_mul(&mut x, &s, u64::MAX), expected_carry);
    assert_eq!(x, expected);
}

#[test]
fn test_add_mul_carry_ripples_through_tail() {
    let mut x = vec![u64::MAX; 6];
    assert_eq!(add_mul(&mut x, &[1], 1), 1);
    assert_eq!(x, vec![0; 6]);

    let mut x = vec![u64::MAX, u64::MAX, 5, 7];
    assert_eq!(add_mul(&mut x, &[1], 1), 0);
    assert_eq!(x, vec![0, 0, 6, 7]);
}

#[test]
fn test_add_mul_stays_within_slice() {
    let mut storage = [u64::MAX, u64::MAX, u64::MAX, 7];
    assert_eq!(
        add_mul(&mut storage[..3], &[u64::MAX, u64::MAX], u64::MAX),
        1
    );
    assert_eq!(storage[3], 7);
}

#[test]
fn test_sub_mul_zero_multiplier() {
    let s = rand_vec(5, 3);
    let x0 = rand_vec(7, 4);
    let mut x = x0.clone();
    assert_eq!(sub_mul(&mut x, &s, 0), 0);
    assert_eq!(x, x0);
}

#[test]
fn test_sub_mul_empty_s() {
    let mut x = vec![1u64, 2];
    assert_eq!(sub_mul(&mut x, &[], u64::MAX), 0);
    assert_eq!(x, vec![1, 2]);
    assert_eq!(sub_mul(&mut [], &[], u64::MAX), 0);
}

#[test]
#[should_panic(expected = "x must be at least as long as s")]
fn test_sub_mul_rejects_shorter_x() {
    let mut x = vec![0u64; 1];
    sub_mul(&mut x, &[1, 2], 3);
}

#[test]
fn test_sub_mul_equal_length_returns_borrow_limb() {
    let mut x = [0u64; 2];
    assert_eq!(sub_mul(&mut x, &[u64::MAX; 2], u64::MAX), u64::MAX);
    assert_eq!(x, [u64::MAX, 0]);
}

#[test]
fn test_sub_mul_exact_no_borrow() {
    let mut x = vec![21u64, 35, 0];
    assert_eq!(sub_mul(&mut x, &[3, 5], 7), 0);
    assert_eq!(x, vec![0, 0, 0]);
}

#[test]
fn test_sub_mul_borrow_single_extra_limb() {
    let mut x = vec![0u64, 0, 0];
    assert_eq!(sub_mul(&mut x, &[1, 1], 1), 1);
    assert_eq!(x, vec![u64::MAX, u64::MAX - 1, u64::MAX]);
}

#[test]
fn test_sub_mul_borrow_ripples_through_tail() {
    let mut x = vec![0u64; 6];
    assert_eq!(sub_mul(&mut x, &[1], 1), 1);
    assert_eq!(x, vec![u64::MAX; 6]);

    let mut x = vec![0u64, 0, 5, 7];
    assert_eq!(sub_mul(&mut x, &[1], 1), 0);
    assert_eq!(x, vec![u64::MAX, u64::MAX, 4, 7]);
}

#[test]
fn test_sub_mul_stays_within_slice() {
    let mut storage = [0u64, 0, 0, 7];
    assert_eq!(
        sub_mul(&mut storage[..3], &[u64::MAX, u64::MAX], u64::MAX),
        1
    );
    assert_eq!(storage[3], 7);
}

#[test]
fn test_add_sub_mul_random_sweep() {
    let mut seed = 200_000;
    for s_len in 1..=40 {
        for tail in 0..=4 {
            for &d in &MUL_SWEEP_FACTORS {
                seed += 1;
                let s = rand_vec(s_len, seed);
                let x0 = rand_vec(s_len + tail, seed + 10_000);

                let mut x = x0.clone();
                let mut expected = x0.clone();
                let expected_carry = add_mul_ref(&mut expected, &s, d);
                let carry = add_mul(&mut x, &s, d);
                assert_eq!(x, expected, "add s_len={s_len} tail={tail} d={d:#x}");
                assert_eq!(
                    carry, expected_carry,
                    "add s_len={s_len} tail={tail} d={d:#x}"
                );

                let mut x = x0.clone();
                let mut expected = x0;
                let expected_borrow = sub_mul_ref(&mut expected, &s, d);
                let borrow = sub_mul(&mut x, &s, d);
                assert_eq!(x, expected, "sub s_len={s_len} tail={tail} d={d:#x}");
                assert_eq!(
                    borrow, expected_borrow,
                    "sub s_len={s_len} tail={tail} d={d:#x}"
                );
            }
        }
    }
}

// ─── twos_comp ──────────────────────────────────────────────────────────────

#[test]
fn test_twos_comp_one() {
    let mut v = vec![1u64];
    twos_comp(&mut v);
    assert_eq!(v, vec![u64::MAX]);
}

#[test]
fn test_twos_comp_max() {
    let mut v = vec![u64::MAX];
    twos_comp(&mut v);
    assert_eq!(v, vec![1]);
}

#[test]
fn test_twos_comp_two_limbs() {
    // [0, 1] → [0, u64::MAX]: -(2^64) mod 2^128 = 2^128 - 2^64 = [0, u64::MAX]
    let mut v = vec![0u64, 1];
    twos_comp(&mut v);
    assert_eq!(v, vec![0, u64::MAX]);
}

#[test]
fn test_twos_comp_multi_limb() {
    // [1, 1]: value = 1 + 2^64.  negated = [u64::MAX, u64::MAX - 1]
    let mut v = vec![1u64, 1];
    twos_comp(&mut v);
    assert_eq!(v, vec![u64::MAX, u64::MAX - 1]);
}

#[test]
fn test_twos_comp_double_negation() {
    // twos_comp is its own inverse for nonzero values.
    for seed in [1u64, 7, 13, 100] {
        let orig = rand_vec(4, seed);
        // Ensure at least one nonzero limb.
        if orig.iter().all(|&x| x == 0) {
            continue;
        }
        let mut v = orig.clone();
        twos_comp(&mut v);
        twos_comp(&mut v);
        assert_eq!(v, orig, "double twos_comp failed for seed {seed}");
    }
}

// ─── shl_buf ────────────────────────────────────────────────────────────────

#[test]
fn test_shl_buf_zero_shift() {
    let mut v = vec![1u64];
    let c = shl_buf(&mut v, 0);
    assert_eq!(v, vec![1]);
    assert_eq!(c, 0);
}

#[test]
#[should_panic(expected = "shift left must be less than 64")]
fn test_shl_buf_rejects_whole_limb_shift() {
    shl_buf(&mut [1], 64);
}

#[test]
fn test_shl_buf_by_one() {
    let mut v = vec![1u64];
    let c = shl_buf(&mut v, 1);
    assert_eq!(v, vec![2]);
    assert_eq!(c, 0);
}

#[test]
fn test_shl_buf_by_63() {
    let mut v = vec![1u64];
    let c = shl_buf(&mut v, 63);
    assert_eq!(v, vec![1u64 << 63]);
    assert_eq!(c, 0);
}

#[test]
fn test_shl_buf_overflow_one_limb() {
    let mut v = vec![u64::MAX];
    let c = shl_buf(&mut v, 1);
    assert_eq!(v, vec![u64::MAX - 1]); // = 0xFFFFFFFFFFFFFFFE
    assert_eq!(c, 1);
}

#[test]
fn test_shl_buf_overflow_63() {
    let mut v = vec![u64::MAX];
    let c = shl_buf(&mut v, 63);
    assert_eq!(v, vec![1u64 << 63]);
    assert_eq!(c, u64::MAX >> 1);
}

#[test]
fn test_shl_buf_two_limbs_no_carry() {
    let mut v = vec![1u64, 0];
    let c = shl_buf(&mut v, 1);
    assert_eq!(v, vec![2, 0]);
    assert_eq!(c, 0);
}

#[test]
fn test_shl_buf_carry_between_limbs() {
    // [u64::MAX, 1] << 1 = [u64::MAX-1, 3], no overflow
    let mut v = vec![u64::MAX, 1];
    let c = shl_buf(&mut v, 1);
    assert_eq!(v, vec![u64::MAX - 1, 3]);
    assert_eq!(c, 0);
}

#[test]
fn test_shl_buf_cross_limb_32bit_shift() {
    // [1, 0] in little-endian = value 1; shifted left 32 = value 2^32 = [1<<32, 0]
    let mut v = vec![1u64, 0];
    let c = shl_buf(&mut v, 32);
    assert_eq!(v, vec![1u64 << 32, 0]);
    assert_eq!(c, 0);
}

// ─── shr_buf ────────────────────────────────────────────────────────────────

#[test]
fn test_shr_buf_zero_shift() {
    let mut v = vec![2u64];
    let c = shr_buf(&mut v, 0);
    assert_eq!(v, vec![2]);
    assert_eq!(c, 0);
}

#[test]
#[should_panic(expected = "shift right must be less than 64")]
fn test_shr_buf_rejects_whole_limb_shift() {
    shr_buf(&mut [1], 64);
}

#[test]
fn test_shr_buf_by_one_even() {
    let mut v = vec![2u64];
    let c = shr_buf(&mut v, 1);
    assert_eq!(v, vec![1]);
    assert_eq!(c, 0);
}

#[test]
fn test_shr_buf_by_one_odd_produces_carry() {
    // 1 >> 1 = 0 with carry = 1<<63 (the bit that fell off the bottom)
    let mut v = vec![1u64];
    let c = shr_buf(&mut v, 1);
    assert_eq!(v, vec![0]);
    assert_eq!(c, 1u64 << 63);
}

#[test]
fn test_shr_buf_max_by_one() {
    let mut v = vec![u64::MAX];
    let c = shr_buf(&mut v, 1);
    assert_eq!(v, vec![u64::MAX >> 1]);
    assert_eq!(c, 1u64 << 63);
}

#[test]
fn test_shr_buf_two_limbs_carry_propagates() {
    // [0, 1] >> 1 = [1<<63, 0], no carry out
    let mut v = vec![0u64, 1];
    let c = shr_buf(&mut v, 1);
    assert_eq!(v, vec![1u64 << 63, 0]);
    assert_eq!(c, 0);
}

#[test]
fn test_shr_buf_two_max_limbs() {
    // [u64::MAX, u64::MAX] >> 1 = [u64::MAX, u64::MAX >> 1], carry = 1<<63
    let mut v = vec![u64::MAX, u64::MAX];
    let c = shr_buf(&mut v, 1);
    assert_eq!(v, vec![u64::MAX, u64::MAX >> 1]);
    assert_eq!(c, 1u64 << 63);
}

// Roundtrip: shl then shr (when no overflow from shl) restores original.
#[test]
fn test_shl_shr_roundtrip() {
    // Use values that won't overflow on shl.
    for &(val, sh) in &[(1u64, 1u8), (1, 32), (3, 4), (0xFF, 8)] {
        let mut v = vec![val];
        let overflow = shl_buf(&mut v, sh);
        if overflow == 0 {
            shr_buf(&mut v, sh);
            assert_eq!(v, vec![val], "roundtrip failed: val={val}, sh={sh}");
        }
    }
}

// For random multi-limb buffers: shl then shr (no overflow) roundtrips.
#[test]
fn test_shl_shr_roundtrip_multi_limb() {
    for seed in [10u64, 20, 30] {
        // Use a value with top limb having upper bits clear so shl by 1 won't overflow.
        let mut v: Vec<u64> = rand_vec(4, seed)
            .into_iter()
            .enumerate()
            .map(|(i, x)| if i == 3 { x >> 1 } else { x })
            .collect();
        let orig = v.clone();
        let c = shl_buf(&mut v, 1);
        assert_eq!(c, 0, "unexpected overflow for seed {seed}");
        shr_buf(&mut v, 1);
        assert_eq!(v, orig, "roundtrip failed for seed {seed}");
    }
}

// ─── shifted / shifted_zeroed ───────────────────────────────────────────────

#[test]
fn test_shifted_empty_and_zero_inputs() {
    let mut out = [0xdead_beef_u64; 1];
    shifted(&[], 128, &mut out);
    assert_eq!(out, [0]);

    let mut out = [0xfeed_face_u64; 1];
    shifted(&[0, 0], 192, &mut out);
    assert_eq!(out, [0]);

    shifted(&[], 128, &mut []);
    shifted(&[0, 0], -128, &mut []);
    // Shifting a nonzero limb completely below bit 0 into an empty slice gives 0.
    shifted(&[1], -64, &mut []);
}

#[test]
#[should_panic(expected = "does not fit")]
fn test_shifted_negative_empty_out_panics() {
    shifted(&[1], -1, &mut []);
}

#[test]
#[should_panic(expected = "does not fit")]
fn test_shifted_negative_overflow_hi_bits_panics() {
    shifted(&[0, 2], -1, &mut [0; 1]);
}

#[test]
#[should_panic(expected = "does not fit")]
fn test_shifted_negative_overflow_extra_limbs_panics() {
    shifted(&[0, 0, 1], -1, &mut [0; 1]);
}

#[test]
fn test_shifted_positive_and_negative_normal() {
    // Positive shifts: 0, sub-limb, exact limb, limb + sub-limb.
    let mut out = [99u64; 3];
    shifted(&[0x1234_5678_9abc_def0], 0, &mut out);
    assert_eq!(out, [0x1234_5678_9abc_def0, 0, 0]);

    shifted(&[0x8000_0000_0000_0001], 1, &mut out);
    assert_eq!(out, [2, 1, 0]);

    shifted(&[0xdead_beef], 64, &mut out);
    assert_eq!(out, [0, 0xdead_beef, 0]);

    shifted(&[0x8000_0000_0000_0001], 65, &mut out);
    assert_eq!(out, [0, 2, 1]);

    // Negative shifts: exact fit from hi limb, sub-limb, whole limb, shift to zero.
    let mut out1 = [99u64; 1];
    shifted(&[0, 1], -1, &mut out1);
    assert_eq!(out1, [1 << 63]);

    shifted(&[0x8000_0000_0000_0000, 3], -2, &mut out1);
    assert_eq!(out1, [0xe000_0000_0000_0000]);

    shifted(&[0x1234, 0x5678], -64, &mut out1);
    assert_eq!(out1, [0x5678]);

    shifted(&[1], -1, &mut out1);
    assert_eq!(out1, [0]);

    shifted(&[0, 1], -65, &mut out1);
    assert_eq!(out1, [0]);

    shifted(&[1, 2], -128, &mut out1);
    assert_eq!(out1, [0]);
}

#[test]
#[should_panic(expected = "does not fit")]
fn test_shifted_positive_sub_limb_overflow_panics() {
    shifted(&[1u64 << 63], 1, &mut [0; 1]);
}

#[test]
fn test_shifted_extreme_shifts() {
    let mut out = [0xaaaa_u64; 1];
    shifted(&[1], i64::MIN, &mut out);
    assert_eq!(out, [0]);

    let mut out = [0xbbbb_u64; 1];
    shifted(&[], i64::MAX, &mut out);
    assert_eq!(out, [0]);
    shifted(&[0], i64::MAX, &mut out);
    assert_eq!(out, [0]);
}

#[test]
#[should_panic(expected = "does not fit")]
fn test_shifted_i64_max_nonzero_panics() {
    shifted(&[1], i64::MAX, &mut [0; 1]);
}

#[test]
#[should_panic(expected = "does not fit")]
fn test_shifted_zero_shift_empty_out_panics() {
    shifted(&[1], 0, &mut []);
}

#[test]
#[should_panic(expected = "does not fit")]
fn test_shifted_negative_whole_limb_overflow_panics() {
    shifted(&[1, 2, 3], -64, &mut [0; 1]);
}

#[test]
#[should_panic(expected = "does not fit")]
fn test_shifted_positive_multilimb_sub_limb_overflow_panics() {
    shifted(&[u64::MAX, 1u64 << 63], 1, &mut [0; 2]);
}

#[test]
#[should_panic(expected = "does not fit")]
fn test_shifted_positive_word_offset_overflow_panics() {
    shifted(&[1], 128, &mut [0; 2]);
}

#[test]
#[should_panic(expected = "does not fit")]
fn test_shifted_negative_multilimb_hi_overflow_panics() {
    shifted(&[0, 0, 1u64 << 17], -17, &mut [0; 2]);
}

#[test]
fn test_shifted_fused_matches_reference_all_boundaries() {
    const GUARD: u64 = 0x5AA5_5AA5_A55A_A55A;
    const DIRTY: u64 = 0xDEAD_BEEF_CAFE_BABE;

    // Independent 3-pass reference oracle (zero + copy + in-place shl_buf/shr_buf).
    fn oracle_shifted(x: &[u64], sh: i64, out: &mut [u64]) {
        out.fill(0);
        let x = &x[..buf_len(x)];
        if x.is_empty() {
            return;
        }
        let abs = sh.unsigned_abs();
        let v = (abs % 64) as u8;
        if sh >= 0 {
            let w = (abs / 64) as usize;
            let end = w + x.len();
            assert!(end <= out.len());
            out[w..end].copy_from_slice(x);
            assert_eq!(shl_buf(&mut out[w..], v), 0);
        } else {
            let Ok(w) = usize::try_from(abs / 64) else {
                return;
            };
            if w < x.len() {
                let x = &x[w..];
                let n = x.len().min(out.len());
                assert!(x.len() <= n + 1);
                if let Some(&hi) = x.get(n) {
                    assert!(n > 0 && v > 0 && hi >> v == 0);
                    out[..n].copy_from_slice(&x[..n]);
                    shr_buf(&mut out[..n], v);
                    out[n - 1] |= hi << (64 - v);
                } else {
                    out[..n].copy_from_slice(&x[..n]);
                    shr_buf(&mut out[..n], v);
                }
            }
        }
    }

    let mut seed = 0x541F_7ED0_1234_5678u64;
    let mut next = || {
        seed = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        seed
    };

    let lens: &[usize] = if cfg!(miri) {
        &[0, 1, 2, 3, 5, 9]
    } else {
        &[0, 1, 2, 3, 4, 7, 8, 9, 16, 33, 64]
    };
    let shifts: &[i64] = if cfg!(miri) {
        &[0, 1, 17, 63, 64, 65, 128, -1, -17, -63, -64, -65, -128]
    } else {
        &[
            0,
            1,
            2,
            17,
            32,
            63,
            64,
            65,
            81,
            127,
            128,
            129,
            192,
            -1,
            -2,
            -17,
            -32,
            -63,
            -64,
            -65,
            -81,
            -127,
            -128,
            -129,
            -192,
            -10_000,
            i64::MIN,
        ]
    };

    for &len in lens {
        let mut patterns: Vec<Vec<u64>> = vec![
            vec![0u64; len],
            vec![u64::MAX; len],
            (0..len)
                .map(|i| if i % 2 == 0 { u64::MAX } else { 0 })
                .collect(),
            (0..len).map(|_| next()).collect(),
        ];
        // Leading-zero padded input (tests trimming before shifting).
        if len > 0 {
            let mut padded = (0..len).map(|_| next()).collect::<Vec<_>>();
            padded.extend_from_slice(&[0, 0]);
            patterns.push(padded);
            // Tight top-bit boundary cases: MSB clear vs MSB set.
            let mut msb_low = vec![u64::MAX; len];
            msb_low[len - 1] = (1u64 << 47) - 1;
            patterns.push(msb_low);
            let mut msb_one = vec![0u64; len];
            msb_one[len - 1] = 1;
            patterns.push(msb_one);
        }

        for x in &patterns {
            let trimmed_len = buf_len(x);
            let top_bits = if trimmed_len == 0 {
                0usize
            } else {
                (trimmed_len - 1) * 64 + (64 - x[trimmed_len - 1].leading_zeros() as usize)
            };

            for &sh in shifts {
                let min_out = if top_bits == 0 {
                    0usize
                } else if sh >= 0 {
                    (top_bits + sh as usize).div_ceil(64)
                } else {
                    let abs = sh.unsigned_abs();
                    if abs / 64 >= trimmed_len as u64 {
                        0usize
                    } else {
                        top_bits.saturating_sub(abs as usize).div_ceil(64).max(1)
                    }
                };

                // Test exact minimal fit AND wider buffers (+1, +3) with surrounding guard limbs.
                for extra in [0usize, 1, 3] {
                    let out_len = min_out + extra;
                    let mut got = vec![DIRTY; out_len + 2];
                    got[0] = GUARD;
                    got[1 + out_len] = GUARD;
                    let mut want = vec![DIRTY; out_len];

                    shifted(x, sh, &mut got[1..1 + out_len]);
                    oracle_shifted(x, sh, &mut want);

                    assert_eq!(
                        &got[1..1 + out_len],
                        want.as_slice(),
                        "shifted mismatch len={len} trimmed={trimmed_len} sh={sh} out_len={out_len}"
                    );
                    assert_eq!(got[0], GUARD, "leading guard clobbered");
                    assert_eq!(got[1 + out_len], GUARD, "trailing guard clobbered");
                }
            }
        }
    }
}

// ─── to_u128 helper (self-test) ─────────────────────────────────────────────

#[test]
fn test_to_u128_values() {
    assert_eq!(to_u128(&[]), 0);
    assert_eq!(to_u128(&[1]), 1);
    assert_eq!(to_u128(&[u64::MAX]), u64::MAX as u128);
    assert_eq!(to_u128(&[0, 1]), 1u128 << 64);
    assert_eq!(to_u128(&[u64::MAX, u64::MAX]), u128::MAX);
}

// ─── residues mod B^m − 1 ───────────────────────────────────────────────────

// x mod (B^m − 1) through the division code, independently of fold_mod_bnm1: the remainder of x
// by the all-ones m-limb divisor.
fn mod_bnm1_ref(x: &[u64], m: usize) -> Vec<u64> {
    let d = vec![u64::MAX; m];
    let mut n = x[..buf_len(x)].to_vec();
    let mut q = vec![0; n.len().saturating_sub(m) + 1];
    crate::utils::div::div_rem_dyn(&mut n, &d, &mut q);
    let mut out = vec![0; m];
    let r = buf_len(&n);
    assert!(r <= m, "remainder wider than the divisor");
    out[..r].copy_from_slice(&n[..r]);
    out
}

fn fold_of(x: &[u64], m: usize) -> Vec<u64> {
    let mut out = vec![0xdead_beef; m];
    fold_mod_bnm1(x, &mut out);
    out
}

#[test]
fn test_fold_mod_bnm1_matches_division() {
    use rand::{rngs::StdRng, SeedableRng};
    let mut rng = StdRng::seed_from_u64(0xb_0001);
    for m in [1usize, 2, 3, 5, 8, 17] {
        for len in 0..=4 * m + 1 {
            let mut cases = vec![
                rand_vec(len, 0xb_1000 + (m * 100 + len) as u64),
                vec![u64::MAX; len],
            ];
            if len > 0 {
                cases.push(super::structured_vec(len, &mut rng));
            }
            for x in cases {
                assert_eq!(fold_of(&x, m), mod_bnm1_ref(&x, m), "m={m} x={x:#x?}");
            }
        }
    }
}

#[test]
fn test_fold_mod_bnm1_edges() {
    for m in [1usize, 2, 3, 5, 8] {
        let zero = vec![0; m];
        let mut one = zero.clone();
        one[0] = 1;
        // B^m − 1 itself, and two chunks summing to it without a carry, are zero.
        assert_eq!(fold_of(&vec![u64::MAX; m], m), zero);
        let low = rand_vec(m, 0xb_2000 + m as u64);
        let mut x = low.clone();
        x.extend(low.iter().map(|&limb| !limb));
        assert_eq!(fold_of(&x, m), zero, "chunks summing to B^m - 1, m={m}");
        // Two full all-ones chunks: 2*(B^m - 1) carries out, inc_buf produces B^m - 1 -> 0.
        assert_eq!(fold_of(&vec![u64::MAX; 2 * m], m), zero, "2m MAX, m={m}");
        // Three full all-ones chunks and 2m + 1 / 3m + 2 lengths.
        assert_eq!(fold_of(&vec![u64::MAX; 3 * m], m), zero, "3m MAX, m={m}");
        // (B^m − 1) + B^m carries out of the top, which wraps to 1.
        let mut x = vec![u64::MAX; m];
        x.push(1);
        assert_eq!(fold_of(&x, m), one, "wrapping carry, m={m}");
        // Partial second chunk (m < len < 2m) carrying through all-MAX upper tail into wrap-around.
        if m >= 2 {
            for k in 1..m {
                // x[..k] = MAX, x[k..m] = MAX, c1 = [1, 0, ...] -> (B^m - 1) + B^m ≡ 1.
                let mut x = vec![u64::MAX; m];
                x.resize(m + k, 0);
                x[m] = 1;
                assert_eq!(fold_of(&x, m), one, "partial wrap-1 m={m} k={k}");
                // x[..k] = [MAX - 1, MAX, ...], x[k..m] = MAX, c1 = [1, 0, ...] -> sum == B^m - 1 -> 0.
                let mut x = vec![u64::MAX; m];
                x[0] = u64::MAX - 1;
                x.resize(m + k, 0);
                x[m] = 1;
                assert_eq!(fold_of(&x, m), zero, "partial exact B^m-1 m={m} k={k}");
                // x[..m+k] all MAX: (B^m - 1) + (B^k - 1)*B^m ≡ B^k - 1.
                let mut want = vec![0; m];
                want[..k].fill(u64::MAX);
                assert_eq!(
                    fold_of(&vec![u64::MAX; m + k], m),
                    want,
                    "partial all-MAX m={m} k={k}"
                );
            }
        }
        // Multi-chunk > 2m: B^(2m) + B^m + 1 ≡ 3 (for m >= 1).
        let mut x = vec![0; 2 * m + 1];
        x[0] = 1;
        x[m] = 1;
        x[2 * m] = 1;
        let mut three = zero.clone();
        three[0] = 3;
        assert_eq!(fold_of(&x, m), three, "2m+1 ones, m={m}");
        // Shorter than m: unchanged, zero-padded.
        assert_eq!(fold_of(&[5], m)[0], 5);
        assert_eq!(fold_of(&[], m), zero);
    }
    // m = 1 against u128.
    for seed in 0..20 {
        let x = rand_vec(2, 0xb_3000 + seed);
        let expected = (to_u128(&x) % u64::MAX as u128) as u64;
        assert_eq!(fold_of(&x, 1), vec![expected]);
    }
}

#[test]
fn test_sub_mod_bnm1() {
    for m in [1usize, 2, 3, 8] {
        for seed in 0..50 {
            let a = fold_of(&rand_vec(m + 1, 0xb_4000 + seed), m);
            let b = fold_of(&rand_vec(m + 1, 0xb_5000 + seed), m);
            let mut d = a.clone();
            sub_mod_bnm1(&mut d, &b);
            assert!(
                d.iter().any(|&limb| limb != u64::MAX),
                "non-canonical difference"
            );
            let mut sum = d.clone();
            sum.push(0);
            add_buf(&mut sum, &b);
            assert_eq!(fold_of(&sum, m), a, "m={m} seed={seed}");
        }
        let a = rand_vec(m, 0xb_6000 + m as u64);
        let mut d = a.clone();
        sub_mod_bnm1(&mut d, &a);
        assert_eq!(d, vec![0; m], "a - a");
        // 0 − (B^m − 2) = 1.
        let mut b = vec![u64::MAX; m];
        b[0] -= 1;
        let mut d = vec![0; m];
        sub_mod_bnm1(&mut d, &b);
        let mut one = vec![0; m];
        one[0] = 1;
        assert_eq!(d, one, "0 - (B^m - 2)");
    }
}

// The run-time network against its definition computed by hand: b2 + W2 relu(b1 + W1 x), the
// weights flat (a row an input, biases, a row a hidden unit, biases); and its pick, which is
// always an algorithm that may run, whatever the weights.
#[test]
fn test_net_logits_and_pick() {
    use crate::utils::net::{len, logits, pick};
    const I: usize = 5;
    const H: usize = 8;
    const O: usize = 4;
    assert_eq!(len(I, H, O), 5 * 8 + 8 + 8 * 4 + 4);
    let mut seed = 0x9e37_79b9u32;
    let mut next = || {
        seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        (seed >> 8) as f32 / (1u32 << 23) as f32 - 1.0
    };
    for _ in 0..50 {
        let w: Vec<f32> = (0..len(I, H, O)).map(|_| next()).collect();
        let x: [f32; I] = std::array::from_fn(|_| 8.0 * next());
        let (w1, rest) = w.split_at(I * H);
        let (b1, rest) = rest.split_at(H);
        let (w2, b2) = rest.split_at(H * O);
        let hid: Vec<f32> = (0..H)
            .map(|h| (b1[h] + (0..I).map(|i| w1[i * H + h] * x[i]).sum::<f32>()).max(0.0))
            .collect();
        let by_hand: Vec<f32> = (0..O)
            .map(|k| b2[k] + (0..H).map(|h| w2[h * O + k] * hid[h]).sum::<f32>())
            .collect();
        let z = logits::<I, H, O>(&w, &x);
        for k in 0..O {
            assert!(
                (z[k] - by_hand[k]).abs() <= 1e-4 * (1.0 + by_hand[k].abs()),
                "{} against {}",
                z[k],
                by_hand[k]
            );
        }
        // The greatest of the allowed, for every mask of three algorithms but the empty one.
        for mask in 1..8usize {
            let can = [mask & 1 != 0, mask & 2 != 0, mask & 4 != 0];
            let got = pick::<I, H, O, 3>(&w, &x, can);
            assert!(can[got]);
            assert!((0..3).filter(|&k| can[k]).all(|k| z[k] <= z[got]));
        }
    }
    // A bias alone picks its algorithm wherever it may run, and never where it may not.
    for k in 0..3 {
        let mut w = vec![0.0f32; len(I, H, O)];
        w[I * H + H + H * O + k] = 1.0;
        let x = [3.0; I];
        assert_eq!(pick::<I, H, O, 3>(&w, &x, [true; 3]), k);
        let mut can = [true; 3];
        can[k] = false;
        assert_ne!(pick::<I, H, O, 3>(&w, &x, can), k);
    }
    // Weights whose logits overflow and compare with nothing still pick one that may run.
    for fill in [f32::MAX, f32::MIN, 0.0] {
        let w: Vec<f32> = (0..len(I, H, O))
            .map(|i| if i % 2 == 0 { fill } else { -fill })
            .collect();
        for mask in 1..8usize {
            let can = [mask & 1 != 0, mask & 2 != 0, mask & 4 != 0];
            assert!(can[pick::<I, H, O, 3>(&w, &[1e30; I], can)]);
        }
    }
}

#[test]
fn test_plog2_and_octave() {
    use crate::utils::net::{octave, plog2};
    assert_eq!(
        [0, 1, 2, 3, 4, 6].map(plog2),
        [0.0, 0.0, 1.0, 1.5, 2.0, 2.5]
    );
    assert_eq!([0, 1, 3, 6, 7].map(octave), [0.0, 0.0, 0.5, 0.5, 0.75]);
    // Never falling, in [0, 1) within an octave, and within 0.0861 of log2 (at 1 / ln 2 - 1).
    let mut last = -1.0f32;
    for x in (1..5000u64).chain([1 << 40, (1 << 40) + 12345, u64::MAX >> 1, u64::MAX]) {
        let p = plog2(x);
        assert!(
            p >= last && (p - (x as f64).log2() as f32).abs() <= 0.0862,
            "{x}"
        );
        assert!((0.0..1.0).contains(&octave(x)), "{x}");
        last = p;
    }
}

// Pure CPUID + XCR0 feature decoder checks (run on every architecture).
#[test]
fn test_decode_x86_features_gates() {
    use crate::utils::{
        decode_x86_features, X86_FEAT_ADX_BMI2, X86_FEAT_AVX2, X86_FEAT_AVX512F,
        X86_FEAT_AVX512IFMA, X86_FEAT_AVX512VL, X86_FEAT_AVX_IFMA, X86_FEAT_F16C, X86_FEAT_FMA,
    };

    let all_l1 = (1 << 12) | (1 << 26) | (1 << 27) | (1 << 28) | (1 << 29);
    let all_l7_0 = (1 << 5) | (1 << 8) | (1 << 16) | (1 << 19) | (1 << 21) | (1 << 31);
    let all_l7_1 = 1 << 23;
    let all_bits = X86_FEAT_ADX_BMI2
        | X86_FEAT_AVX2
        | X86_FEAT_FMA
        | X86_FEAT_F16C
        | X86_FEAT_AVX512F
        | X86_FEAT_AVX512VL
        | X86_FEAT_AVX512IFMA
        | X86_FEAT_AVX_IFMA;

    // Everything enabled with full ZMM XCR0.
    assert_eq!(
        decode_x86_features(7, all_l1, 0xe6, all_l7_0, all_l7_1),
        all_bits
    );

    // max_leaf < 7: leaf 7 features (BMI2+ADX, AVX2, AVX-512, AVX-IFMA) must be zero,
    // while leaf 1 YMM features (FMA, F16C) remain set when XCR0 enables YMM.
    assert_eq!(
        decode_x86_features(6, all_l1, 0xe6, all_l7_0, all_l7_1),
        X86_FEAT_FMA | X86_FEAT_F16C
    );

    // BMI2 alone or ADX alone must not report X86_FEAT_ADX_BMI2.
    assert_eq!(decode_x86_features(7, 0, 0, 1 << 8, 0), 0);
    assert_eq!(decode_x86_features(7, 0, 0, 1 << 19, 0), 0);
    assert_eq!(
        decode_x86_features(7, 0, 0, (1 << 8) | (1 << 19), 0),
        X86_FEAT_ADX_BMI2
    );

    // Missing OSXSAVE or XSAVE or YMM XCR0 bits must suppress all AVX/FMA/AVX-512/AVX-IFMA
    // features while preserving GPR-only BMI2+ADX.
    assert_eq!(
        decode_x86_features(7, all_l1 & !(1 << 27), 0xe6, all_l7_0, all_l7_1),
        X86_FEAT_ADX_BMI2
    );
    assert_eq!(
        decode_x86_features(7, all_l1 & !(1 << 26), 0xe6, all_l7_0, all_l7_1),
        X86_FEAT_ADX_BMI2
    );
    assert_eq!(
        decode_x86_features(7, all_l1 & !(1 << 28), 0xe6, all_l7_0, all_l7_1),
        X86_FEAT_ADX_BMI2
    );
    assert_eq!(
        decode_x86_features(7, all_l1, 0x2, all_l7_0, all_l7_1),
        X86_FEAT_ADX_BMI2
    );

    // YMM XCR0 (0x6) without ZMM bits (0xe0) enables AVX2/FMA/F16C/AVX_IFMA, not AVX-512.
    assert_eq!(
        decode_x86_features(7, all_l1, 0x6, all_l7_0, all_l7_1),
        X86_FEAT_ADX_BMI2 | X86_FEAT_AVX2 | X86_FEAT_FMA | X86_FEAT_F16C | X86_FEAT_AVX_IFMA
    );

    // Partial ZMM XCR0 (missing opmask or Hi16_ZMM) must suppress AVX-512.
    assert_eq!(
        decode_x86_features(7, all_l1, 0x66, all_l7_0, all_l7_1)
            & (X86_FEAT_AVX512F | X86_FEAT_AVX512VL | X86_FEAT_AVX512IFMA),
        0
    );

    // AVX512VL / AVX512IFMA require AVX512F.
    assert_eq!(
        decode_x86_features(7, all_l1, 0xe6, all_l7_0 & !(1 << 16), 0)
            & (X86_FEAT_AVX512F | X86_FEAT_AVX512VL | X86_FEAT_AVX512IFMA),
        0
    );
}

// The x86-64 feature check asks the CPU in core alone (static code has no std to ask): every
// detected extension matches std's `is_x86_feature_detected!`, both direct and cached.
#[cfg(all(not(miri), target_arch = "x86_64"))]
#[test]
fn test_adx_is_found_as_std_finds_it() {
    use crate::utils::{
        adx_available, avx2_available, avx2_fma_available, cpu_features, x86_features_on_cpu,
        X86_FEAT_ADX_BMI2, X86_FEAT_AVX2, X86_FEAT_AVX512F, X86_FEAT_AVX512IFMA, X86_FEAT_AVX512VL,
        X86_FEAT_F16C, X86_FEAT_FMA,
    };

    let raw = x86_features_on_cpu();
    let cached1 = cpu_features();
    let cached2 = cpu_features();
    assert_eq!(raw, cached1);
    assert_eq!(cached1, cached2);

    let std_adx = is_x86_feature_detected!("bmi2") && is_x86_feature_detected!("adx");
    assert_eq!(adx_available(), std_adx);
    assert_eq!((cached1 & X86_FEAT_ADX_BMI2) != 0, std_adx);

    let std_avx2 = is_x86_feature_detected!("avx2");
    let std_fma = is_x86_feature_detected!("fma");
    assert_eq!((cached1 & X86_FEAT_AVX2) != 0, std_avx2);
    assert_eq!(avx2_available(), std_avx2);
    assert_eq!((cached1 & X86_FEAT_FMA) != 0, std_fma);
    assert_eq!(avx2_fma_available(), std_avx2 && std_fma);
    assert_eq!(
        (cached1 & X86_FEAT_F16C) != 0,
        is_x86_feature_detected!("f16c")
    );
    assert_eq!(
        (cached1 & X86_FEAT_AVX512F) != 0,
        is_x86_feature_detected!("avx512f")
    );
    assert_eq!(
        (cached1 & X86_FEAT_AVX512VL) != 0,
        is_x86_feature_detected!("avx512vl")
    );
    assert_eq!(
        (cached1 & X86_FEAT_AVX512IFMA) != 0,
        is_x86_feature_detected!("avx512ifma")
    );
}

// Exhaustive structured & boundary check of every `Rows` linear kernel (add_c, set_c, set2, sub,
// add4) on Base (and Adx on x86-64 when available) against an independent u128 reference, with
// leading/trailing guard limbs, oversized `out` slices (`out.len() > l.len()`), max-saturation
// `add4` inputs, and exact-cancellation / 1-below `sub` borrow-ripple cases across 8-limb blocks.
#[test]
fn test_rows_linear_kernels_against_u128_oracle() {
    use crate::utils::{Base, Rows};

    const GUARD: u64 = 0xA55A_A55A_5AA5_5AA5;
    const DIRTY: u64 = 0xDEAD_BEEF_CAFE_BABE;

    fn oracle_add_c(s: u64, l: &[u64], out: &mut [u64], mut c: u64) -> u64 {
        for (o, &x) in out.iter_mut().zip(l) {
            let t = *o as u128 + s as u128 * x as u128 + c as u128;
            *o = t as u64;
            c = (t >> 64) as u64;
        }
        c
    }

    fn oracle_set_c(s: u64, l: &[u64], out: &mut [u64], mut c: u64) -> u64 {
        for (o, &x) in out.iter_mut().zip(l) {
            let t = s as u128 * x as u128 + c as u128;
            *o = t as u64;
            c = (t >> 64) as u64;
        }
        c
    }

    fn oracle_sub(s: u64, l: &[u64], out: &mut [u64]) -> u64 {
        let mut b = 0u64;
        for (o, &x) in out.iter_mut().zip(l) {
            let t = s as u128 * x as u128 + b as u128;
            let (r, br) = o.overflowing_sub(t as u64);
            *o = r;
            b = (t >> 64) as u64 + br as u64;
        }
        b
    }

    fn oracle_set2(p0: u64, p1: u64, l: &[u64], out: &mut [u64]) -> u128 {
        let mut c = 0u128;
        for (o, &x) in out.iter_mut().zip(l) {
            let lo = (x as u128) * (p0 as u128) + (c & (u64::MAX as u128));
            *o = lo as u64;
            c = (x as u128) * (p1 as u128) + (c >> 64) + (lo >> 64);
        }
        c
    }

    fn oracle_add4(a: &[u64], b: [u64; 4], out: &mut [u64], mut w: [u64; 4]) -> [u64; 4] {
        for (o, &aj) in out.iter_mut().zip(a) {
            let aj = aj as u128;
            let t0 = w[0] as u128 + *o as u128 + aj * b[0] as u128;
            *o = t0 as u64;
            let t1 = w[1] as u128 + (t0 >> 64) + aj * b[1] as u128;
            w[0] = t1 as u64;
            let t2 = w[2] as u128 + (t1 >> 64) + aj * b[2] as u128;
            w[1] = t2 as u64;
            let t3 = w[3] as u128 + (t2 >> 64) + aj * b[3] as u128;
            w[2] = t3 as u64;
            w[3] = (t3 >> 64) as u64;
        }
        w
    }

    fn oracle_diag(x: &[u64], out: &mut [u64], bit: u64) -> u64 {
        let mut carry = bit as u128;
        for (i, o) in out.iter_mut().enumerate() {
            let mut sum = ((*o as u128) << 1) + carry;
            if i % 2 == 0 {
                let v = x[i / 2] as u128;
                let sq = v * v;
                sum += sq as u64 as u128;
                *o = sum as u64;
                carry = (sum >> 64) + (sq >> 64);
            } else {
                *o = sum as u64;
                carry = sum >> 64;
            }
        }
        assert!(carry <= u64::MAX as u128, "diag oracle overflow");
        carry as u64
    }

    // Wrap `init` in [GUARD, init..., GUARD, GUARD, GUARD] and pass `&mut buf[1..len + 3]`
    // so kernels see `out.len() == len + 2 > l.len()` and must leave every guard untouched.
    fn with_guards(init: &[u64]) -> Vec<u64> {
        let mut buf = vec![GUARD; init.len() + 4];
        buf[1..1 + init.len()].copy_from_slice(init);
        buf
    }

    fn check_guards(buf: &[u64], len: usize, msg: &str) {
        assert_eq!(buf[0], GUARD, "{msg}: leading guard clobbered");
        assert!(
            buf[1 + len..].iter().all(|&x| x == GUARD),
            "{msg}: trailing guard clobbered: {:x?}",
            &buf[1 + len..]
        );
    }

    fn run_backend<K: Rows>(label: &str) {
        let carries = [0u64, 1, u64::MAX - 1, u64::MAX, 1u64 << 63];
        let lens: Vec<usize> = (0..=65).chain([96, 128, 129]).collect();
        let mut seed = 0x1234_5678_9abc_def0u64;
        let mut next = || {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            seed
        };

        for &len in &lens {
            let mut cases: Vec<(Vec<u64>, Vec<u64>, u64, u64)> = Vec::new();
            for &pat in &[0u64, u64::MAX, 1u64 << 63, 0xAAAA_AAAA_AAAA_AAAA] {
                cases.push((vec![pat; len], vec![!pat; len], u64::MAX, u64::MAX));
                cases.push((vec![pat; len], vec![pat; len], pat, !pat));
            }
            // Alternating and 8-limb block-boundary transition patterns.
            let alt0: Vec<u64> = (0..len)
                .map(|i| if i % 2 == 0 { u64::MAX } else { 0 })
                .collect();
            let alt1: Vec<u64> = (0..len)
                .map(|i| if i % 2 == 0 { 0 } else { u64::MAX })
                .collect();
            let blk0: Vec<u64> = (0..len)
                .map(|i| if (i / 8) % 2 == 0 { u64::MAX } else { 0 })
                .collect();
            let blk1: Vec<u64> = (0..len)
                .map(|i| if (i / 8) % 2 == 0 { 0 } else { u64::MAX })
                .collect();
            cases.push((alt0.clone(), alt1.clone(), u64::MAX, u64::MAX));
            cases.push((blk0, blk1, u64::MAX, u64::MAX));
            for _ in 0..3 {
                let l: Vec<u64> = (0..len).map(|_| next()).collect();
                let o: Vec<u64> = (0..len).map(|_| next()).collect();
                cases.push((l, o, next(), next()));
            }

            for (l, init_o, s, p1) in cases {
                for &c in &carries {
                    let mut got = with_guards(&init_o);
                    let mut want = init_o.clone();
                    let gc = unsafe { K::add_c(s, &l, &mut got[1..len + 3], c) };
                    let wc = oracle_add_c(s, &l, &mut want, c);
                    let msg = format!("{label} add_c len={len} s={s:#x} c={c:#x}");
                    assert_eq!((&got[1..1 + len], gc), (want.as_slice(), wc), "{msg}");
                    check_guards(&got, len, &msg);

                    let mut got = with_guards(&vec![DIRTY; len]);
                    let mut want = vec![DIRTY; len];
                    let gc = unsafe { K::set_c(s, &l, &mut got[1..len + 3], c) };
                    let wc = oracle_set_c(s, &l, &mut want, c);
                    let msg = format!("{label} set_c len={len} s={s:#x} c={c:#x}");
                    assert_eq!((&got[1..1 + len], gc), (want.as_slice(), wc), "{msg}");
                    check_guards(&got, len, &msg);
                }

                let mut got = with_guards(&init_o);
                let mut want = init_o.clone();
                let gb = unsafe { K::sub(s, &l, &mut got[1..len + 3]) };
                let wb = oracle_sub(s, &l, &mut want);
                let msg = format!("{label} sub len={len} s={s:#x}");
                assert_eq!((&got[1..1 + len], gb), (want.as_slice(), wb), "{msg}");
                check_guards(&got, len, &msg);

                let mut got = with_guards(&vec![DIRTY; len]);
                let mut want = vec![DIRTY; len];
                let gt = unsafe { K::set2(s, p1, &l, &mut got[1..len + 3]) };
                let wt = oracle_set2(s, p1, &l, &mut want);
                let msg = format!("{label} set2 len={len} p0={s:#x} p1={p1:#x}");
                assert_eq!((&got[1..1 + len], gt), (want.as_slice(), wt), "{msg}");
                check_guards(&got, len, &msg);

                let b4 = [s, p1, s ^ 0x5555_5555_5555_5555, p1 ^ u64::MAX];
                let mix = |x: u64| x.wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ (x >> 32);
                let init_w = [mix(s), mix(p1), s, p1];
                let mut got = with_guards(&init_o);
                let mut want = init_o.clone();
                let gw = unsafe { K::add4(&l, b4, &mut got[1..len + 3], init_w) };
                let ww = oracle_add4(&l, b4, &mut want, init_w);
                let msg = format!("{label} add4 len={len}");
                assert_eq!((&got[1..1 + len], gw), (want.as_slice(), ww), "{msg}");
                check_guards(&got, len, &msg);

                let mut got_s4 = with_guards(&init_o);
                let mut want_s4 = vec![0u64; len];
                let gsw = unsafe { K::set4(&l, b4, &mut got_s4[1..len + 3], init_w) };
                let wsw = oracle_add4(&l, b4, &mut want_s4, init_w);
                let msg = format!("{label} set4 len={len}");
                assert_eq!(
                    (&got_s4[1..1 + len], gsw),
                    (want_s4.as_slice(), wsw),
                    "{msg}"
                );
                check_guards(&got_s4, len, &msg);
            }

            // Explicit worst-case saturation for `add4` and `set4` (both carry chains saturated
            // across all 4 rotated steps, loop iterations, and the len % 4 tail).
            let sat_l = vec![u64::MAX; len];
            let sat_o = vec![u64::MAX; len];
            for (b4, init_w) in [
                ([u64::MAX; 4], [u64::MAX; 4]),
                ([u64::MAX; 4], [0; 4]),
                ([u64::MAX, 0, u64::MAX, 0], [u64::MAX; 4]),
                ([0, 0, 0, u64::MAX], [1, u64::MAX, u64::MAX, u64::MAX]),
            ] {
                let mut got = with_guards(&sat_o);
                let mut want = sat_o.clone();
                let gw = unsafe { K::add4(&sat_l, b4, &mut got[1..len + 3], init_w) };
                let ww = oracle_add4(&sat_l, b4, &mut want, init_w);
                let msg = format!("{label} add4 saturated len={len} b4={b4:x?} w={init_w:x?}");
                assert_eq!((&got[1..1 + len], gw), (want.as_slice(), ww), "{msg}");
                check_guards(&got, len, &msg);

                let mut got_s4 = with_guards(&sat_o);
                let mut want_s4 = vec![0u64; len];
                let gsw = unsafe { K::set4(&sat_l, b4, &mut got_s4[1..len + 3], init_w) };
                let wsw = oracle_add4(&sat_l, b4, &mut want_s4, init_w);
                let msg = format!("{label} set4 saturated len={len} b4={b4:x?} w={init_w:x?}");
                assert_eq!(
                    (&got_s4[1..1 + len], gsw),
                    (want_s4.as_slice(), wsw),
                    "{msg}"
                );
                check_guards(&got_s4, len, &msg);
            }

            // Explicit `sub` flag-boundary cases: exact cancellation (CF = 1 at every block edge),
            // 1 below (borrow ripples across 8-limb block boundaries and rem tail into cmovc), and
            // 1 above (CF = 1 after low-limb carry).
            if len > 0 {
                let sub_l: Vec<u64> = (0..len).map(|_| next()).collect();
                for (l_vec, s) in [
                    (vec![u64::MAX; len], u64::MAX),
                    (alt0, u64::MAX),
                    (sub_l, 0x9e37_79b9_7f4a_7c15),
                ] {
                    let mut prod = vec![0u64; len];
                    let _ = oracle_set_c(s, &l_vec, &mut prod, 0);
                    let mut minus_one = prod.clone();
                    let _ = dec_buf(&mut minus_one);
                    let mut plus_one = prod.clone();
                    let _ = inc_buf(&mut plus_one);
                    for (tag, init_o) in [
                        ("exact", prod),
                        ("minus1", minus_one),
                        ("plus1", plus_one),
                        ("zero", vec![0u64; len]),
                    ] {
                        let mut got = with_guards(&init_o);
                        let mut want = init_o.clone();
                        let gb = unsafe { K::sub(s, &l_vec, &mut got[1..len + 3]) };
                        let wb = oracle_sub(s, &l_vec, &mut want);
                        let msg = format!("{label} sub boundary {tag} len={len} s={s:#x}");
                        assert_eq!((&got[1..1 + len], gb), (want.as_slice(), wb), "{msg}");
                        check_guards(&got, len, &msg);
                    }
                }
            }
        }

        // Verify `K::diag` against `oracle_diag` with leading/trailing guards under its
        // precondition `2 * out + bit + Σ x[k]^2 B^(2k) < B^(2n)`.
        for n in (1..=33).chain([48, 64, 65]) {
            let out_len = 2 * n - 1;
            let x_cases = [
                vec![0u64; n],
                vec![u64::MAX; n],
                vec![1u64 << 63; n],
                (0..n).map(|_| next()).collect::<Vec<_>>(),
            ];
            let mut o_max_valid = vec![u64::MAX; out_len];
            // Keeps `top_bit + hi(last^2) + carry <= u64::MAX` even when `last == u64::MAX`.
            o_max_valid[out_len - 1] = (1u64 << 63) - 1;
            let o_cases = [
                vec![0u64; out_len],
                o_max_valid,
                (0..out_len).map(|_| next()).collect::<Vec<_>>(),
            ];
            for x in &x_cases {
                let top_hi = ((x[n - 1] as u128 * x[n - 1] as u128) >> 64) as u64;
                for init_o in &o_cases {
                    let mut valid_o = init_o.clone();
                    if top_hi == u64::MAX - 1 {
                        valid_o[out_len - 1] &= (1u64 << 63) - 1;
                    }
                    for bit in [0u64, 1u64] {
                        let mut got = vec![GUARD; out_len + 2];
                        got[1..1 + out_len].copy_from_slice(&valid_o);
                        let mut want = valid_o.clone();
                        let gt = unsafe { K::diag(x, &mut got[1..1 + out_len], bit) };
                        let wt = oracle_diag(x, &mut want, bit);
                        assert_eq!(
                            (&got[1..1 + out_len], gt),
                            (want.as_slice(), wt),
                            "{label} diag n={n} bit={bit}"
                        );
                        assert_eq!(got[0], GUARD, "{label} diag leading guard n={n}");
                        assert_eq!(got[1 + out_len], GUARD, "{label} diag trailing guard n={n}");
                    }
                }
            }
        }
    }

    struct PortableBase;
    impl Rows for PortableBase {
        unsafe fn sub(s: u64, l: &[u64], out: &mut [u64]) -> u64 {
            base_sub_portable(s, l, out)
        }
    }

    run_backend::<Base>("Base");
    run_backend::<PortableBase>("PortableBase");

    #[cfg(all(not(miri), target_arch = "x86_64"))]
    if crate::utils::adx_available() {
        #[target_feature(enable = "bmi2,adx")]
        unsafe fn run_adx() {
            run_backend::<crate::utils::Adx>("Adx");
        }
        unsafe { run_adx() };
    }
}

// Direct in-place (`set_c_in_place` / `set2_in_place`) verification for every `Rows` backend
// across all lengths `0..=65, 96, 128, 129`, independent of `base.prim_adx`, with guard limbs
// on both sides.
#[test]
fn test_rows_inplace_aliasing_all_lengths() {
    use crate::utils::{Base, Rows};
    const GUARD: u64 = 0x5AA5_5AA5_A55A_A55A;

    fn oracle_set_c(s: u64, buf: &mut [u64], mut c: u64) -> u64 {
        for x in buf {
            let t = *x as u128 * s as u128 + c as u128;
            *x = t as u64;
            c = (t >> 64) as u64;
        }
        c
    }

    fn oracle_set2(p0: u64, p1: u64, buf: &mut [u64]) -> u128 {
        let mut c = 0u128;
        for x in buf {
            let lo = (*x as u128) * (p0 as u128) + (c & (u64::MAX as u128));
            let hi = (*x as u128) * (p1 as u128) + (c >> 64) + (lo >> 64);
            *x = lo as u64;
            c = hi;
        }
        c
    }

    fn run_inplace<K: Rows>(label: &str) {
        let mut seed = 0xfeed_face_dead_beefu64;
        let mut next = || {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            seed
        };
        for len in (0..=65).chain([96, 128, 129]) {
            let inputs = [
                vec![0u64; len],
                vec![u64::MAX; len],
                (0..len)
                    .map(|i| if i % 2 == 0 { u64::MAX } else { 0 })
                    .collect(),
                (0..len).map(|_| next()).collect(),
            ];
            for data in &inputs {
                for &(s, c) in &[
                    (0u64, 0u64),
                    (0, u64::MAX),
                    (1, u64::MAX),
                    (u64::MAX, 0),
                    (u64::MAX, 1),
                    (u64::MAX, u64::MAX),
                    (next(), next()),
                ] {
                    let mut buf = vec![GUARD; len + 2];
                    buf[1..1 + len].copy_from_slice(data);
                    let mut want = data.clone();
                    let gc = unsafe { K::set_c_in_place(s, &mut buf[1..1 + len], c) };
                    let wc = oracle_set_c(s, &mut want, c);
                    assert_eq!(
                        (&buf[1..1 + len], gc),
                        (want.as_slice(), wc),
                        "{label} set_c_in_place len={len} s={s:#x} c={c:#x}"
                    );
                    assert_eq!(buf[0], GUARD, "{label} leading guard len={len}");
                    assert_eq!(buf[1 + len], GUARD, "{label} trailing guard len={len}");
                }
                for &(p0, p1) in &[
                    (0u64, 0u64),
                    (0, u64::MAX),
                    (u64::MAX, 0),
                    (1, u64::MAX),
                    (u64::MAX, 1),
                    (u64::MAX, u64::MAX),
                    (next(), next()),
                ] {
                    let mut buf = vec![GUARD; len + 2];
                    buf[1..1 + len].copy_from_slice(data);
                    let mut want = data.clone();
                    let gt = unsafe { K::set2_in_place(p0, p1, &mut buf[1..1 + len]) };
                    let wt = oracle_set2(p0, p1, &mut want);
                    assert_eq!(
                        (&buf[1..1 + len], gt),
                        (want.as_slice(), wt),
                        "{label} set2_in_place len={len} p0={p0:#x} p1={p1:#x}"
                    );
                    assert_eq!(buf[0], GUARD, "{label} leading guard len={len}");
                    assert_eq!(buf[1 + len], GUARD, "{label} trailing guard len={len}");
                }
            }
        }
    }

    struct PortableBase;
    impl Rows for PortableBase {
        unsafe fn sub(s: u64, l: &[u64], out: &mut [u64]) -> u64 {
            base_sub_portable(s, l, out)
        }
    }

    run_inplace::<Base>("Base");
    run_inplace::<PortableBase>("PortableBase");

    #[cfg(all(not(miri), target_arch = "x86_64"))]
    if crate::utils::adx_available() {
        #[target_feature(enable = "bmi2,adx")]
        unsafe fn run_adx() {
            run_inplace::<crate::utils::Adx>("Adx");
        }
        unsafe { run_adx() };
    }
}

#[test]
fn test_mul_set_exact_and_wider_buffers() {
    const GUARD: u64 = 0x5AA5_5AA5_A55A_A55A;
    let mut seed = 0x0123_4567_89ab_cdefu64;
    let mut next = || {
        seed = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        seed
    };

    for len in (0..=65).chain([96, 128, 129]) {
        let srcs = [
            vec![0u64; len],
            vec![u64::MAX; len],
            (0..len)
                .map(|i| if i % 2 == 0 { u64::MAX } else { 0 })
                .collect(),
            vec![1u64 << 63; len],
            (0..len).map(|_| next()).collect(),
        ];
        for src in &srcs {
            for s in [0u64, 1, 2, 1u64 << 63, u64::MAX, next()] {
                // Oracle: src * s as (len limbs, carry limb).
                let mut want = vec![0u64; len];
                let mut c = 0u64;
                for i in 0..len {
                    let t = src[i] as u128 * s as u128 + c as u128;
                    want[i] = t as u64;
                    c = (t >> 64) as u64;
                }

                // Exact-size dst with surrounding guard limbs: returns carry limb.
                let mut dst = vec![0xdead_beef_u64; len + 2];
                dst[0] = GUARD;
                dst[1 + len] = GUARD;
                let got_c = mul_set(&mut dst[1..1 + len], src, s);
                assert_eq!(
                    (&dst[1..1 + len], got_c),
                    (want.as_slice(), c),
                    "exact len={len} s={s:#x}"
                );
                assert_eq!(dst[0], GUARD, "exact leading guard len={len}");
                assert_eq!(dst[1 + len], GUARD, "exact trailing guard len={len}");

                // Wider dst (+1 and +3) with guards: stores carry limb, zeroes tail, returns 0.
                for extra in [1usize, 3] {
                    let wide_len = len + extra;
                    let mut wide = vec![0xdead_beef_u64; wide_len + 2];
                    wide[0] = GUARD;
                    wide[1 + wide_len] = GUARD;
                    let got_wide_c = mul_set(&mut wide[1..1 + wide_len], src, s);
                    assert_eq!(got_wide_c, 0, "wide extra={extra} len={len} s={s:#x}");
                    let mut want_wide = want.clone();
                    want_wide.push(c);
                    want_wide.resize(wide_len, 0);
                    assert_eq!(
                        &wide[1..1 + wide_len],
                        want_wide.as_slice(),
                        "wide extra={extra} len={len} s={s:#x}"
                    );
                    assert_eq!(wide[0], GUARD, "wide leading guard len={len} extra={extra}");
                    assert_eq!(
                        wide[1 + wide_len],
                        GUARD,
                        "wide trailing guard len={len} extra={extra}"
                    );
                }
            }
        }
    }
}

#[test]
#[should_panic(expected = "dst must be at least as long as src")]
fn test_mul_set_short_dst_panics() {
    let mut dst = [0u64; 2];
    mul_set(&mut dst, &[1, 2, 3], 5);
}

// ─── Portable fallback bit-exact parity against live asm ────────────────────

#[test]
fn test_add_sub_carry_asm_portable_parity() {
    use rand::{rngs::StdRng, SeedableRng};
    const GUARD: u64 = 0xC0FF_EE42_5AA5_A55A;
    let mut rng = StdRng::seed_from_u64(0x9077_ab1e);

    // Independent u128 reference oracles so this test verifies correctness even under Miri or
    // non-x86/non-ARM targets where `add_asm`/`sub_asm`/`carry_asm` delegate to `*_portable`.
    fn oracle_add(lhs: &[u64], rhs: &[u64]) -> (Vec<u64>, bool) {
        let mut out = Vec::with_capacity(lhs.len());
        let mut carry = 0u128;
        for (&a, &b) in lhs.iter().zip(rhs) {
            let s = a as u128 + b as u128 + carry;
            out.push(s as u64);
            carry = s >> 64;
        }
        (out, carry != 0)
    }

    fn oracle_sub(lhs: &[u64], rhs: &[u64]) -> (Vec<u64>, bool) {
        let mut out = Vec::with_capacity(lhs.len());
        let mut borrow = 0u128;
        for (&a, &b) in lhs.iter().zip(rhs) {
            let need = b as u128 + borrow;
            if (a as u128) >= need {
                out.push((a as u128 - need) as u64);
                borrow = 0;
            } else {
                out.push(((1u128 << 64) + a as u128 - need) as u64);
                borrow = 1;
            }
        }
        (out, borrow != 0)
    }

    fn oracle_carry(init: &[u64], add: bool) -> (Vec<u64>, bool) {
        let mut one = vec![0u64; init.len()];
        one[0] = 1;
        if add {
            oracle_add(init, &one)
        } else {
            oracle_sub(init, &one)
        }
    }

    for len in (0..=65).chain([96, 128]) {
        let mut one = vec![0u64; len];
        if len > 0 {
            one[0] = 1;
        }
        let alt0: Vec<u64> = (0..len)
            .map(|i| if i % 2 == 0 { u64::MAX } else { 0 })
            .collect();
        let alt1: Vec<u64> = (0..len)
            .map(|i| if i % 2 == 0 { 0 } else { u64::MAX })
            .collect();
        let mut pairs = vec![
            (vec![0u64; len], vec![0u64; len]),
            (vec![u64::MAX; len], vec![u64::MAX; len]),
            (vec![u64::MAX; len], one.clone()),
            (vec![0u64; len], one.clone()),
            (alt0, alt1),
        ];
        if len > 0 {
            pairs.push((structured_vec(len, &mut rng), structured_vec(len, &mut rng)));
            pairs.push((
                rand_vec(len, len as u64 * 19 + 3),
                rand_vec(len, len as u64 * 23 + 7),
            ));
        }

        for (lhs, rhs) in &pairs {
            // Out-of-place add_asm and sub_asm
            for is_add in [true, false] {
                let (want, want_c) = if is_add {
                    oracle_add(lhs, rhs)
                } else {
                    oracle_sub(lhs, rhs)
                };
                let mut hw_buf = vec![GUARD; len + 2];
                let mut port_buf = vec![GUARD; len + 2];
                let (hw_c, port_c) = unsafe {
                    if is_add {
                        (
                            add_asm(
                                hw_buf[1..1 + len].as_mut_ptr(),
                                lhs.as_ptr(),
                                rhs.as_ptr(),
                                len,
                            ),
                            add_asm_portable(
                                port_buf[1..1 + len].as_mut_ptr(),
                                lhs.as_ptr(),
                                rhs.as_ptr(),
                                len,
                            ),
                        )
                    } else {
                        (
                            sub_asm(
                                hw_buf[1..1 + len].as_mut_ptr(),
                                lhs.as_ptr(),
                                rhs.as_ptr(),
                                len,
                            ),
                            sub_asm_portable(
                                port_buf[1..1 + len].as_mut_ptr(),
                                lhs.as_ptr(),
                                rhs.as_ptr(),
                                len,
                            ),
                        )
                    }
                };
                assert_eq!(
                    (&port_buf[1..1 + len], port_c),
                    (want.as_slice(), want_c),
                    "oracle out-of-place is_add={is_add} len={len}"
                );
                assert_eq!(
                    (port_buf, port_c),
                    (hw_buf, hw_c),
                    "out-of-place is_add={is_add} len={len}"
                );

                // In-place aliasing: dst == lhs
                let mut hw_in = vec![GUARD; len + 2];
                let mut port_in = vec![GUARD; len + 2];
                hw_in[1..1 + len].copy_from_slice(lhs);
                port_in[1..1 + len].copy_from_slice(lhs);
                let (hw_c, port_c) = unsafe {
                    let hp = hw_in[1..1 + len].as_mut_ptr();
                    let pp = port_in[1..1 + len].as_mut_ptr();
                    if is_add {
                        (
                            add_asm(hp, hp, rhs.as_ptr(), len),
                            add_asm_portable(pp, pp, rhs.as_ptr(), len),
                        )
                    } else {
                        (
                            sub_asm(hp, hp, rhs.as_ptr(), len),
                            sub_asm_portable(pp, pp, rhs.as_ptr(), len),
                        )
                    }
                };
                assert_eq!(
                    (&port_in[1..1 + len], port_c),
                    (want.as_slice(), want_c),
                    "oracle dst==lhs is_add={is_add} len={len}"
                );
                assert_eq!(
                    (port_in, port_c),
                    (hw_in, hw_c),
                    "dst==lhs is_add={is_add} len={len}"
                );

                // In-place aliasing: dst == rhs
                let mut hw_in = vec![GUARD; len + 2];
                let mut port_in = vec![GUARD; len + 2];
                hw_in[1..1 + len].copy_from_slice(rhs);
                port_in[1..1 + len].copy_from_slice(rhs);
                let (hw_c, port_c) = unsafe {
                    let hp = hw_in[1..1 + len].as_mut_ptr();
                    let pp = port_in[1..1 + len].as_mut_ptr();
                    if is_add {
                        (
                            add_asm(hp, lhs.as_ptr(), hp, len),
                            add_asm_portable(pp, lhs.as_ptr(), pp, len),
                        )
                    } else {
                        (
                            sub_asm(hp, lhs.as_ptr(), hp, len),
                            sub_asm_portable(pp, lhs.as_ptr(), pp, len),
                        )
                    }
                };
                assert_eq!(
                    (&port_in[1..1 + len], port_c),
                    (want.as_slice(), want_c),
                    "oracle dst==rhs is_add={is_add} len={len}"
                );
                assert_eq!(
                    (port_in, port_c),
                    (hw_in, hw_c),
                    "dst==rhs is_add={is_add} len={len}"
                );

                // Full self-aliasing: dst == lhs == rhs (x + x and x - x).
                let (want_self, want_self_c) = if is_add {
                    oracle_add(lhs, lhs)
                } else {
                    oracle_sub(lhs, lhs)
                };
                let mut hw_self = vec![GUARD; len + 2];
                let mut port_self = vec![GUARD; len + 2];
                hw_self[1..1 + len].copy_from_slice(lhs);
                port_self[1..1 + len].copy_from_slice(lhs);
                let (hw_c, port_c) = unsafe {
                    let hp = hw_self[1..1 + len].as_mut_ptr();
                    let pp = port_self[1..1 + len].as_mut_ptr();
                    if is_add {
                        (add_asm(hp, hp, hp, len), add_asm_portable(pp, pp, pp, len))
                    } else {
                        (sub_asm(hp, hp, hp, len), sub_asm_portable(pp, pp, pp, len))
                    }
                };
                assert_eq!(
                    (&port_self[1..1 + len], port_c),
                    (want_self.as_slice(), want_self_c),
                    "oracle dst==lhs==rhs is_add={is_add} len={len}"
                );
                assert_eq!(
                    (port_self, port_c),
                    (hw_self, hw_c),
                    "dst==lhs==rhs is_add={is_add} len={len}"
                );
            }
        }

        // carry_asm::<true> and carry_asm::<false> (len >= 1)
        if len >= 1 {
            let mut carry_cases = vec![
                vec![0u64; len],
                vec![u64::MAX; len],
                vec![u64::MAX - 1; len],
                vec![1u64; len],
                structured_vec(len, &mut rng),
                rand_vec(len, len as u64 * 37 + 11),
            ];
            let mut partial_inc = vec![u64::MAX; len];
            partial_inc[len / 2] = 42;
            carry_cases.push(partial_inc);
            let mut partial_dec = vec![0u64; len];
            partial_dec[len / 2] = 1;
            carry_cases.push(partial_dec);

            for init in &carry_cases {
                let (want_inc, want_c) = oracle_carry(init, true);
                let mut hw_inc = vec![GUARD; len + 2];
                let mut port_inc = vec![GUARD; len + 2];
                hw_inc[1..1 + len].copy_from_slice(init);
                port_inc[1..1 + len].copy_from_slice(init);
                let (hc, pc) = unsafe {
                    (
                        carry_asm::<true>(hw_inc[1..1 + len].as_mut_ptr(), len),
                        carry_asm_portable::<true>(port_inc[1..1 + len].as_mut_ptr(), len),
                    )
                };
                assert_eq!(
                    (&port_inc[1..1 + len], pc),
                    (want_inc.as_slice(), want_c),
                    "oracle carry_asm<true> len={len}"
                );
                assert_eq!((port_inc, pc), (hw_inc, hc), "carry_asm<true> len={len}");

                let (want_dec, want_b) = oracle_carry(init, false);
                let mut hw_dec = vec![GUARD; len + 2];
                let mut port_dec = vec![GUARD; len + 2];
                hw_dec[1..1 + len].copy_from_slice(init);
                port_dec[1..1 + len].copy_from_slice(init);
                let (hb, pb) = unsafe {
                    (
                        carry_asm::<false>(hw_dec[1..1 + len].as_mut_ptr(), len),
                        carry_asm_portable::<false>(port_dec[1..1 + len].as_mut_ptr(), len),
                    )
                };
                assert_eq!(
                    (&port_dec[1..1 + len], pb),
                    (want_dec.as_slice(), want_b),
                    "oracle carry_asm<false> len={len}"
                );
                assert_eq!((port_dec, pb), (hw_dec, hb), "carry_asm<false> len={len}");
            }
        }
    }
}

#[test]
fn test_div_3_2_limb_portable_parity() {
    use crate::utils::div::{div_3_2_limb, div_3_2_limb_portable, reciprocal_3_2};
    use rand::{rngs::StdRng, Rng, SeedableRng};

    let mut hit_lt_q0 = 0usize;
    let mut hit_ge_q0 = 0usize;
    let mut hit_r1_lt_d1 = 0usize;
    let mut hit_r1_eq_d1_lt = 0usize;
    let mut hit_r1_eq_d1_eq = 0usize;
    let mut hit_r1_eq_d1_gt = 0usize;
    let mut hit_r1_gt_d1 = 0usize;
    let mut hit_q_max = 0usize;
    let mut hit_q_zero = 0usize;

    let mut check = |u2: u64, u1: u64, u0: u64, d1: u64, d0: u64| {
        assert!(d1 >> 63 == 1);
        assert!((u2, u1) < (d1, d0));
        let v = reciprocal_3_2(d1, d0);

        // Track every internal Algorithm 5 branch, including all r1 vs d1 sub-cases.
        let qq0 = (v as u128 * u2 as u128).wrapping_add(((u2 as u128) << 64) | u1 as u128);
        let q_init = (qq0 >> 64) as u64;
        let q0 = qq0 as u64;
        let d = ((d1 as u128) << 64) | d0 as u128;
        let u10 = ((u1 as u128) << 64) | u0 as u128;
        let mut rem = u10.wrapping_sub(((q_init as u128) + 1).wrapping_mul(d));
        if ((rem >> 64) as u64) < q0 {
            hit_lt_q0 += 1;
        } else {
            hit_ge_q0 += 1;
            rem = rem.wrapping_add(d);
        }
        let (pre_r1, pre_r0) = ((rem >> 64) as u64, rem as u64);
        match pre_r1.cmp(&d1) {
            core::cmp::Ordering::Less => hit_r1_lt_d1 += 1,
            core::cmp::Ordering::Greater => hit_r1_gt_d1 += 1,
            core::cmp::Ordering::Equal => match pre_r0.cmp(&d0) {
                core::cmp::Ordering::Less => hit_r1_eq_d1_lt += 1,
                core::cmp::Ordering::Equal => hit_r1_eq_d1_eq += 1,
                core::cmp::Ordering::Greater => hit_r1_eq_d1_gt += 1,
            },
        }

        let hw = div_3_2_limb(u2, u1, u0, d1, d0, v);
        let port = div_3_2_limb_portable(u2, u1, u0, d1, d0, v);
        assert_eq!(
            port, hw,
            "div_3_2_limb parity u=({u2:#x},{u1:#x},{u0:#x}) d=({d1:#x},{d0:#x}) v={v:#x}"
        );

        let (q, r1, r0) = port;
        if q == u64::MAX {
            hit_q_max += 1;
        }
        if q == 0 {
            hit_q_zero += 1;
        }
        // Independent exact 192-bit check: q * (d1 B + d0) + (r1 B + r0) == (u2 B^2 + u1 B + u0) and r < d.
        assert!((r1, r0) < (d1, d0), "remainder >= d");
        let p0 = q as u128 * d0 as u128 + r0 as u128;
        let p1 = q as u128 * d1 as u128 + r1 as u128 + (p0 >> 64);
        assert_eq!(p0 as u64, u0, "low limb mismatch");
        assert_eq!(p1 as u64, u1, "mid limb mismatch");
        assert_eq!((p1 >> 64) as u64, u2, "high limb mismatch");
    };

    // Exact algebraic witnesses for every r1 vs d1 outcome before the rare correction step,
    // using d = (2^63) * B + (2^62 + 1), v = B - 2, and U = (B - 3) * d + delta:
    //   delta = -1 -> rem = d - 1  (pre_r1 == d1 && pre_r0 < d0, no adjust)
    //   delta =  0 -> rem = d      (pre_r1 == d1 && pre_r0 == d0, adjust!)
    //   delta = +5 -> rem = d + 5  (pre_r1 == d1 && pre_r0 > d0, adjust!)
    //   U = (2^63 - 2, MAX, MAX)   (pre_r1 > d1, adjust!)
    let (wd1, wd0) = (1u64 << 63, (1u64 << 62) + 1);
    let (wu2, wu1, wu0) = ((1u64 << 63) - 2, 3u64 << 62, (1u64 << 62) - 3);
    check(wu2, wu1, wu0 - 1, wd1, wd0);
    check(wu2, wu1, wu0, wd1, wd0);
    check(wu2, wu1, wu0 + 5, wd1, wd0);
    check((1u64 << 63) - 2, u64::MAX, u64::MAX, wd1, wd0);

    // Deterministic edge divisors and targeted branch witnesses.
    let edge_divisors: [(u64, u64); 10] = [
        (1 << 63, 0),
        (1 << 63, 1),
        (1 << 63, (1 << 62) + 1),
        (1 << 63, u64::MAX),
        ((1 << 63) | 1, 0),
        ((1 << 63) | 1, u64::MAX),
        (u64::MAX - 1, u64::MAX),
        (u64::MAX, 0),
        (u64::MAX, 1),
        (u64::MAX, u64::MAX),
    ];

    for (d1, d0) in edge_divisors {
        for u0 in [0u64, 1, u64::MAX - 1, u64::MAX] {
            check(0, 0, u0, d1, d0);
            check(0, u64::MAX, u0, d1, d0);
            check(d1 - 1, 0, u0, d1, d0);
            check(d1 - 1, u64::MAX, u0, d1, d0);
            if d1 >= 2 {
                check(d1 - 2, u64::MAX, u0, d1, d0);
            }
            if d0 > 0 {
                check(d1, 0, u0, d1, d0);
                check(d1, d0 - 1, u0, d1, d0);
            }
        }
    }

    // Randomized valid inputs across the full normalized domain.
    let mut rng = StdRng::seed_from_u64(0xd173_2000);
    for _ in 0..50_000 {
        let d1 = rng.r#gen::<u64>() | (1u64 << 63);
        let d0 = rng.r#gen::<u64>();
        let d = ((d1 as u128) << 64) | d0 as u128;
        let u_hi = rng.gen_range(0..d);
        let u2 = (u_hi >> 64) as u64;
        let u1 = u_hi as u64;
        let u0 = rng.r#gen::<u64>();
        check(u2, u1, u0, d1, d0);
    }

    assert!(hit_lt_q0 > 0, "did not exercise hi(rem) < q0 branch");
    assert!(hit_ge_q0 > 0, "did not exercise hi(rem) >= q0 branch");
    assert!(hit_r1_lt_d1 > 0, "did not exercise r1 < d1 branch");
    assert!(
        hit_r1_eq_d1_lt > 0,
        "did not exercise r1 == d1 && r0 < d0 branch"
    );
    assert!(
        hit_r1_eq_d1_eq > 0,
        "did not exercise r1 == d1 && r0 == d0 branch"
    );
    assert!(
        hit_r1_eq_d1_gt > 0,
        "did not exercise r1 == d1 && r0 > d0 branch"
    );
    assert!(hit_r1_gt_d1 > 0, "did not exercise r1 > d1 branch");
    assert!(hit_q_max > 0, "did not exercise q == u64::MAX");
    assert!(hit_q_zero > 0, "did not exercise q == 0");
}

#[test]
fn test_div_prim_asm_portable_parity() {
    use crate::utils::div::{div_prim, div_prim_asm, div_prim_asm_portable, reciprocal_2_1};
    use crate::utils::mul::mul_add_prim;
    use rand::{rngs::StdRng, Rng, SeedableRng};

    const GUARD: u64 = 0x5151_5151_A5A5_A5A5;
    let mut rng = StdRng::seed_from_u64(0xd171_a5a1);
    let mut hit_rem_gt_q0 = 0usize;
    let mut hit_rem_ge_d = 0usize;
    let mut hit_q_wrap = 0usize;
    let mut hit_q_max = 0usize;
    let mut hit_q_zero = 0usize;

    let mut check = |init: &[u64], d: u64, s: u32, r_init: u64| {
        assert!(!init.is_empty() && d >> 63 == 1 && s < 64 && r_init < d);
        let v = reciprocal_2_1(d);

        // Observe branch hits across every step of the buffer.
        {
            let ns = 63 - s;
            let mut r = r_init;
            let mut cur = init[init.len() - 1];
            for i in (0..init.len()).rev() {
                let nxt = if i > 0 { init[i - 1] } else { 0 };
                let u0 = (cur << s) | ((nxt >> 1) >> ns);
                let qq0 = (v as u128 * r as u128).wrapping_add(((r as u128) << 64) | u0 as u128);
                let q_raw = (qq0 >> 64) as u64;
                let mut q1 = q_raw.wrapping_add(1);
                if q_raw == u64::MAX {
                    hit_q_wrap += 1;
                }
                let q0 = qq0 as u64;
                let mut rem = u0.wrapping_sub(q1.wrapping_mul(d));
                if rem > q0 {
                    hit_rem_gt_q0 += 1;
                    q1 = q1.wrapping_sub(1);
                    rem = rem.wrapping_add(d);
                }
                if rem >= d {
                    hit_rem_ge_d += 1;
                    q1 = q1.wrapping_add(1);
                    rem = rem.wrapping_sub(d);
                }
                if q1 == u64::MAX {
                    hit_q_max += 1;
                }
                if q1 == 0 {
                    hit_q_zero += 1;
                }
                r = rem;
                cur = nxt;
            }
        }

        let len = init.len();
        let mut hw = vec![GUARD; len + 2];
        let mut port = vec![GUARD; len + 2];
        hw[1..1 + len].copy_from_slice(init);
        port[1..1 + len].copy_from_slice(init);

        let hw_r = unsafe { div_prim_asm(&mut hw[1..1 + len], d, v, s, r_init) };
        let port_r = div_prim_asm_portable(&mut port[1..1 + len], d, v, s, r_init);
        assert_eq!(
            (&port, port_r),
            (&hw, hw_r),
            "div_prim_asm parity len={len} d={d:#x} s={s} r={r_init:#x}"
        );
        assert!(port_r < d, "remainder >= d");

        // Independent check: q * d + port_r == (r_init * B^len + (init << s))
        // i.e., compute (init << s) with top limb r_init and compare with q * d + port_r.
        let mut shifted = init.to_vec();
        let _ = shl_buf(&mut shifted, s as u8);
        let mut recon = port[1..1 + len].to_vec();
        let top = mul_add_prim(&mut recon, d, port_r);
        assert_eq!(recon, shifted, "reconstructed low limbs mismatch");
        assert_eq!(top, r_init, "reconstructed top limb mismatch");
    };

    // Targeted edge case: q1 wraps u64::MAX -> 0 -> u64::MAX (d = MAX, v = 1, r = MAX - 1, u0 = MAX).
    check(&[u64::MAX], u64::MAX, 0, u64::MAX - 1);
    // Targeted edge case: d = B/2 + k with 4k^2 just below d makes q1 underestimate by 1 so rem >= d fires.
    let d_rare = (1u64 << 63) + 1_518_500_249;
    check(&[u64::MAX], d_rare, 0, d_rare - 2);
    // Also exercise rem > q0 path directly.
    check(&[4], (1 << 63) + 1, 0, 1);

    // Full shift sweep s = 0..=63 (including both s == 0 and s == 63!).
    for s in 0..=63u32 {
        let d_cases = [
            1u64 << 63,
            (1u64 << 63) | 1,
            u64::MAX,
            rng.r#gen::<u64>() | (1u64 << 63),
        ];
        for &d in &d_cases {
            for len in [1usize, 2, 3, 4, 8, 17] {
                let bufs = [
                    vec![0u64; len],
                    vec![u64::MAX; len],
                    rand_vec(len, s as u64 * 131 + len as u64),
                ];
                for buf in &bufs {
                    check(buf, d, s, 0);
                    check(buf, d, s, d - 1);
                    let r_shift = (buf[len - 1] >> 1) >> (63 - s);
                    if r_shift < d {
                        check(buf, d, s, r_shift);
                    }
                }
            }
        }
    }

    // Randomized lengths including larger buffers.
    for &len in &[1usize, 2, 5, 16, 32, 65] {
        for i in 0..40u64 {
            let s = rng.gen_range(0..64u32);
            let d = rng.r#gen::<u64>() | (1u64 << 63);
            let r = rng.gen_range(0..d);
            let buf = rand_vec(len, i * 997 + len as u64);
            check(&buf, d, s, r);
        }
    }

    // End-to-end `div_prim` caller coverage for buf.len() = 0..=4 across every leading-zero count.
    for s in 0..=63u32 {
        let prim = 1u64 << (63 - s);
        for len in 0..=4usize {
            let orig = if len == 0 {
                vec![]
            } else {
                rand_vec(len, s as u64 * 73 + len as u64 + 1)
            };
            let mut q = orig.clone();
            let rem = div_prim(&mut q, prim);
            assert!(rem < prim);
            if len > 0 {
                let mut recon = q.clone();
                let top = mul_add_prim(&mut recon, prim, rem);
                assert_eq!(top, 0);
                assert_eq!(recon, orig);
            }
        }
    }

    assert!(hit_q_wrap > 0, "did not exercise q1 u64::MAX -> 0 wrap");
    assert!(hit_rem_gt_q0 > 0, "did not exercise rem > q0 branch");
    assert!(hit_rem_ge_d > 0, "did not exercise rare rem >= d branch");
    assert!(hit_q_max > 0, "did not exercise q == u64::MAX");
    assert!(hit_q_zero > 0, "did not exercise q == 0");
}

#[test]
fn test_div_prim2_asm_portable_parity() {
    use crate::utils::div::{div_prim2, div_prim2_asm, div_prim2_asm_portable, reciprocal_3_2};
    use crate::utils::mul::mul_prim2;
    use rand::{rngs::StdRng, Rng, SeedableRng};

    const GUARD: u64 = 0xCAFE_BABE_1234_5678;
    let mut rng = StdRng::seed_from_u64(0xd172_a5a2);

    let mut hit_lt_q0 = 0usize;
    let mut hit_ge_q0 = 0usize;
    let mut hit_r1_lt_d1 = 0usize;
    let mut hit_r1_eq_d1_lt = 0usize;
    let mut hit_r1_eq_d1_eq = 0usize;
    let mut hit_r1_eq_d1_gt = 0usize;
    let mut hit_r1_gt_d1 = 0usize;
    let mut hit_q_max = 0usize;
    let mut hit_q_zero = 0usize;

    let mut check = |init: &[u64], d1: u64, d0: u64, s: u32, r1: u64, r0: u64| {
        assert!(!init.is_empty() && d1 >> 63 == 1 && s < 64 && (r1, r0) < (d1, d0));
        let v = reciprocal_3_2(d1, d0);
        let len = init.len();

        // Observe every Algorithm 5 branch across every step of the buffer.
        {
            let ns = 63 - s;
            let d = ((d1 as u128) << 64) | d0 as u128;
            let (mut cr1, mut cr0) = (r1, r0);
            let mut cur = init[len - 1];
            for i in (0..len).rev() {
                let nxt = if i > 0 { init[i - 1] } else { 0 };
                let u0 = (cur << s) | ((nxt >> 1) >> ns);
                let qq0 =
                    (v as u128 * cr1 as u128).wrapping_add(((cr1 as u128) << 64) | cr0 as u128);
                let mut q = (qq0 >> 64) as u64;
                let q0 = qq0 as u64;
                let u10 = ((cr0 as u128) << 64) | u0 as u128;
                let mut rem = u10.wrapping_sub(((q as u128) + 1).wrapping_mul(d));
                if ((rem >> 64) as u64) < q0 {
                    hit_lt_q0 += 1;
                    q = q.wrapping_add(1);
                } else {
                    hit_ge_q0 += 1;
                    rem = rem.wrapping_add(d);
                }
                let (pre_r1, pre_r0) = ((rem >> 64) as u64, rem as u64);
                match pre_r1.cmp(&d1) {
                    core::cmp::Ordering::Less => hit_r1_lt_d1 += 1,
                    core::cmp::Ordering::Greater => hit_r1_gt_d1 += 1,
                    core::cmp::Ordering::Equal => match pre_r0.cmp(&d0) {
                        core::cmp::Ordering::Less => hit_r1_eq_d1_lt += 1,
                        core::cmp::Ordering::Equal => hit_r1_eq_d1_eq += 1,
                        core::cmp::Ordering::Greater => hit_r1_eq_d1_gt += 1,
                    },
                }
                if rem >= d {
                    rem -= d;
                    q = q.wrapping_add(1);
                }
                if q == u64::MAX {
                    hit_q_max += 1;
                }
                if q == 0 {
                    hit_q_zero += 1;
                }
                cr1 = (rem >> 64) as u64;
                cr0 = rem as u64;
                cur = nxt;
            }
        }

        let mut hw = vec![GUARD; len + 2];
        let mut port = vec![GUARD; len + 2];
        hw[1..1 + len].copy_from_slice(init);
        port[1..1 + len].copy_from_slice(init);

        let hw_r = unsafe { div_prim2_asm(&mut hw[1..1 + len], d1, d0, v, s, r1, r0) };
        let port_r = div_prim2_asm_portable(&mut port[1..1 + len], d1, d0, v, s, r1, r0);
        assert_eq!(
            (&port, port_r),
            (&hw, hw_r),
            "div_prim2_asm parity len={len} d=({d1:#x},{d0:#x}) s={s} r=({r1:#x},{r0:#x})"
        );
        let d = ((d1 as u128) << 64) | d0 as u128;
        assert!(port_r < d, "remainder >= d");

        // Independent exact check: q * d + port_r == (r1 B^(len+1) + r0 B^len + (init << s)).
        let mut shifted = init.to_vec();
        let _ = shl_buf(&mut shifted, s as u8);
        let mut recon = port[1..1 + len].to_vec();
        let top = mul_prim2(&mut recon, d);
        let rem_limbs = [port_r as u64, (port_r >> 64) as u64];
        let mut full = recon;
        full.push(top as u64);
        full.push((top >> 64) as u64);
        assert!(!add_buf(&mut full, &rem_limbs), "unexpected overflow");
        assert_eq!(&full[..len], shifted.as_slice(), "low limbs mismatch");
        assert_eq!(full[len], r0, "r0 mismatch");
        assert_eq!(full[len + 1], r1, "r1 mismatch");
    };

    // Targeted witnesses exercising every r1 vs d1 sub-branch inside div_prim2_asm:
    //   r1 == d1 && r0 < d0 (no adjust), r1 == d1 && r0 == d0 (adjust),
    //   r1 == d1 && r0 > d0 (adjust), and r1 > d1 (adjust).
    let (wd1, wd0) = (1u64 << 63, (1u64 << 62) + 1);
    let (wr1, wr0, wu0) = ((1u64 << 63) - 2, 3u64 << 62, (1u64 << 62) - 3);
    check(&[wu0 - 1], wd1, wd0, 0, wr1, wr0);
    check(&[wu0], wd1, wd0, 0, wr1, wr0);
    check(&[wu0 + 5], wd1, wd0, 0, wr1, wr0);
    check(&[u64::MAX], wd1, wd0, 0, (1 << 63) - 2, u64::MAX);
    // Max-quotient boundary cases.
    check(
        &[u64::MAX, u64::MAX],
        1 << 63,
        0,
        0,
        (1 << 63) - 1,
        u64::MAX,
    );
    check(
        &[u64::MAX, u64::MAX],
        u64::MAX,
        u64::MAX,
        0,
        u64::MAX,
        u64::MAX - 1,
    );

    // Full shift sweep s = 0..=63 (including s == 0 and s == 63).
    for s in 0..=63u32 {
        let d_cases = [
            (1u64 << 63, 0u64),
            (1u64 << 63, (1u64 << 62) + 1),
            (u64::MAX, u64::MAX),
            (rng.r#gen::<u64>() | (1u64 << 63), rng.r#gen::<u64>()),
        ];
        for &(d1, d0) in &d_cases {
            for len in [1usize, 2, 3, 4, 9] {
                let bufs = [
                    vec![0u64; len],
                    vec![u64::MAX; len],
                    rand_vec(len, s as u64 * 257 + len as u64),
                ];
                for buf in &bufs {
                    check(buf, d1, d0, s, 0, 0);
                    let (rmax1, rmax0) = if d0 > 0 {
                        (d1, d0 - 1)
                    } else {
                        (d1 - 1, u64::MAX)
                    };
                    check(buf, d1, d0, s, rmax1, rmax0);
                }
            }
        }
    }

    // Randomized buffers including longer slices.
    for &len in &[1usize, 2, 5, 16, 32, 65] {
        for i in 0..40u64 {
            let s = rng.gen_range(0..64u32);
            let d1 = rng.r#gen::<u64>() | (1u64 << 63);
            let d0 = rng.r#gen::<u64>();
            let d = ((d1 as u128) << 64) | d0 as u128;
            let r = rng.gen_range(0..d);
            let buf = rand_vec(len, i * 1009 + len as u64);
            check(&buf, d1, d0, s, (r >> 64) as u64, r as u64);
        }
    }

    // End-to-end `div_prim2` caller coverage for buf.len() = 0..=4 across every shift s = 0..=63.
    for s in 0..=63u32 {
        let prim = (1u128 << (127 - s)) | (rng.r#gen::<u64>() as u128);
        assert!(prim > u64::MAX as u128 && prim.leading_zeros() == s);
        for len in 0..=4usize {
            let orig = if len == 0 {
                vec![]
            } else {
                rand_vec(len, s as u64 * 193 + len as u64 + 1)
            };
            let mut q = orig.clone();
            let rem = div_prim2(&mut q, prim);
            assert!(rem < prim);
            if len >= 2 {
                assert_eq!(q[len - 1], 0, "div_prim2 must zero top limb");
                let mut recon = q[..len - 1].to_vec();
                let top = mul_prim2(&mut recon, prim);
                recon.push(top as u64);
                recon.push((top >> 64) as u64);
                assert!(!add_buf(&mut recon, &[rem as u64, (rem >> 64) as u64]));
                assert_eq!(&recon[..len], orig.as_slice());
                assert_eq!(recon[len], 0);
            } else if len == 1 {
                assert_eq!(q[0], 0);
                assert_eq!(rem, orig[0] as u128);
            }
        }
    }

    assert!(hit_lt_q0 > 0, "did not exercise hi(rem) < q0 branch");
    assert!(hit_ge_q0 > 0, "did not exercise hi(rem) >= q0 branch");
    assert!(hit_r1_lt_d1 > 0, "did not exercise r1 < d1 branch");
    assert!(
        hit_r1_eq_d1_lt > 0,
        "did not exercise r1 == d1 && r0 < d0 branch"
    );
    assert!(
        hit_r1_eq_d1_eq > 0,
        "did not exercise r1 == d1 && r0 == d0 branch"
    );
    assert!(
        hit_r1_eq_d1_gt > 0,
        "did not exercise r1 == d1 && r0 > d0 branch"
    );
    assert!(hit_r1_gt_d1 > 0, "did not exercise r1 > d1 branch");
    assert!(hit_q_max > 0, "did not exercise q == u64::MAX");
    assert!(hit_q_zero > 0, "did not exercise q == 0");
}

#[test]
fn test_double_add_sqr_diag_edges() {
    use crate::utils::utils::double_add_sqr_diag;

    fn oracle_diag(x: &[u64], out: &mut [u64], mut bit: u64) -> u64 {
        let (&last, rest) = x.split_last().unwrap();
        let mut carry = 0u64;
        for (o, &v) in out.chunks_exact_mut(2).zip(rest) {
            let t = ((o[1] as u128) << 64) | (o[0] as u128);
            let doubled = (t << 1) | (bit as u128);
            bit = o[1] >> 63;
            let (s1, c1) = doubled.overflowing_add(v as u128 * v as u128);
            let (s2, c2) = s1.overflowing_add(carry as u128);
            o[0] = s2 as u64;
            o[1] = (s2 >> 64) as u64;
            carry = (c1 | c2) as u64;
        }
        let sq = last as u128 * last as u128;
        let o = out.last_mut().unwrap();
        let top_bit = *o >> 63;
        let lo = (((*o << 1) | bit) as u128) + (sq as u64 as u128) + (carry as u128);
        *o = lo as u64;
        top_bit + (sq >> 64) as u64 + (lo >> 64) as u64
    }

    for n in 1..=9usize {
        let out_len = 2 * n - 1;
        let mut o_max_valid = vec![u64::MAX; out_len];
        o_max_valid[out_len - 1] = (1u64 << 63) - 1;
        let xs = [
            vec![0u64; n],
            vec![u64::MAX; n],
            vec![(1u64 << 63) - 1; n],
            rand_vec(n, 0xd1a9_0000 + n as u64),
        ];
        let os = [
            vec![0u64; out_len],
            o_max_valid,
            rand_vec(out_len, 0xd1a9_1000 + n as u64),
        ];
        for x in &xs {
            let top_hi = ((x[n - 1] as u128 * x[n - 1] as u128) >> 64) as u64;
            for init_o in &os {
                let mut valid_o = init_o.clone();
                if top_hi == u64::MAX - 1 {
                    valid_o[out_len - 1] &= (1u64 << 63) - 1;
                }
                for bit in [0u64, 1u64] {
                    let mut got = valid_o.clone();
                    let mut want = valid_o.clone();
                    let gt = double_add_sqr_diag(x, &mut got, bit);
                    let wt = oracle_diag(x, &mut want, bit);
                    assert_eq!((got, gt), (want, wt), "n={n} bit={bit}");
                }
            }
        }
    }
}

// ─── add_shl1_buf & avg_buf ─────────────────────────────────────────────────

#[test]
#[should_panic(expected = "u must be at least as long as c")]
fn test_add_shl1_buf_rejects_short_u() {
    add_shl1_buf(&mut [1], &[2, 3]);
}

#[test]
#[should_panic(expected = "a, b, and out must have the same length")]
fn test_avg_buf_rejects_mismatched_ab() {
    avg_buf(&[1], &[2, 3], &mut [0]);
}

#[test]
#[should_panic(expected = "a, b, and out must have the same length")]
fn test_avg_buf_rejects_mismatched_out() {
    avg_buf(&[1, 2], &[3, 4], &mut [0]);
}

#[test]
fn test_add_shl1_buf_and_portable_parity() {
    use rand::{rngs::StdRng, SeedableRng};
    const GUARD: u64 = 0x51A1_A55A_C0FF_EE11;
    let mut rng = StdRng::seed_from_u64(0xadd_5b11);

    fn reference(u: &mut [u64], c: &[u64]) -> u64 {
        let c1 = shl_buf(u, 1);
        let c2 = add_buf(u, c) as u64;
        c1 + c2
    }

    // Empty inputs.
    assert_eq!(add_shl1_buf(&mut [], &[]), 0);

    let mut hit_carry = [0usize; 3];
    let mut hit_tail_carry = [0usize; 3];

    for len in 1..=64usize {
        let mut one = vec![0u64; len];
        one[0] = 1;
        let alt0: Vec<u64> = (0..len)
            .map(|i| if i % 2 == 0 { u64::MAX } else { 0 })
            .collect();
        let alt1: Vec<u64> = (0..len)
            .map(|i| if i % 2 == 0 { 0 } else { u64::MAX })
            .collect();
        let pairs = [
            (vec![0u64; len], vec![0u64; len]),
            (vec![u64::MAX; len], vec![u64::MAX; len]),
            (vec![u64::MAX; len], one.clone()),
            (vec![1u64 << 63; len], vec![u64::MAX; len]),
            (alt0, alt1),
            (structured_vec(len, &mut rng), structured_vec(len, &mut rng)),
            (
                rand_vec(len, len as u64 * 29 + 1),
                rand_vec(len, len as u64 * 31 + 5),
            ),
        ];

        for (u0, c0) in &pairs {
            // Equal-length add_shl1_buf vs shl_buf + add_buf, plus portable & self-alias parity.
            let mut want = u0.clone();
            let want_c = reference(&mut want, c0);
            assert!(want_c <= 2);
            hit_carry[want_c as usize] += 1;

            let mut got = vec![GUARD; len + 2];
            got[1..1 + len].copy_from_slice(u0);
            let got_c = add_shl1_buf(&mut got[1..1 + len], c0);
            assert_eq!(
                (&got[1..1 + len], got_c),
                (want.as_slice(), want_c),
                "add_shl1_buf eq len={len}"
            );
            assert_eq!((got[0], got[1 + len]), (GUARD, GUARD), "guards len={len}");

            let mut port = vec![GUARD; len + 2];
            port[1..1 + len].copy_from_slice(u0);
            let port_c =
                unsafe { add_shl1_asm_portable(port[1..1 + len].as_mut_ptr(), c0.as_ptr(), len) };
            assert_eq!(
                (port, port_c),
                (got, got_c),
                "add_shl1_asm portable parity len={len}"
            );

            // In-place self-aliasing u == c (`2*u + u = 3*u`).
            let mut hw_self = vec![GUARD; len + 2];
            let mut port_self = vec![GUARD; len + 2];
            hw_self[1..1 + len].copy_from_slice(u0);
            port_self[1..1 + len].copy_from_slice(u0);
            let (hc, pc) = unsafe {
                let hp = hw_self[1..1 + len].as_mut_ptr();
                let pp = port_self[1..1 + len].as_mut_ptr();
                (
                    add_shl1_asm(hp, hp, len),
                    add_shl1_asm_portable(pp, pp, len),
                )
            };
            let mut want_self = u0.clone();
            let wc = reference(&mut want_self, u0);
            assert_eq!(
                (&hw_self[1..1 + len], hc),
                (want_self.as_slice(), wc),
                "self-alias oracle len={len}"
            );
            assert_eq!(
                (port_self, pc),
                (hw_self, hc),
                "self-alias parity len={len}"
            );
        }

        // Unequal lengths: c shorter than u, exercising upper-tail shift + carry in 0..=2.
        if len <= 16 || len % 8 == 0 || len == 64 {
            let mut c_lens = vec![0usize, 1, len / 2, len - 1];
            c_lens.sort_unstable();
            c_lens.dedup();
            for clen in c_lens {
                for fill in [0u64, u64::MAX, 1u64 << 63, (1u64 << 63) - 1] {
                    let mut u0 = vec![u64::MAX; len];
                    u0[clen..].fill(fill);
                    let c0 = vec![u64::MAX; clen];
                    let mut want = u0.clone();
                    let want_c = reference(&mut want, &c0);
                    assert!(want_c <= 2);
                    hit_tail_carry[want_c as usize] += 1;

                    let mut got = vec![GUARD; len + 2];
                    got[1..1 + len].copy_from_slice(&u0);
                    let got_c = add_shl1_buf(&mut got[1..1 + len], &c0);
                    assert_eq!(
                        (&got[1..1 + len], got_c),
                        (want.as_slice(), want_c),
                        "unequal len={len} clen={clen} fill={fill:#x}"
                    );
                    assert_eq!((got[0], got[1 + len]), (GUARD, GUARD));
                }
                // Targeted carry==2 boundary: u[clen] = (1<<63)-1 (MSB=0, yet 2*u[clen]+2 overflows)
                // followed by u64::MAX limbs in u[clen+1..].
                if clen >= 1 && clen + 2 <= len {
                    let mut u0 = vec![u64::MAX; len];
                    u0[clen] = (1u64 << 63) - 1;
                    let c0 = vec![u64::MAX; clen];
                    let mut want = u0.clone();
                    let want_c = reference(&mut want, &c0);
                    let mut got = u0.clone();
                    let got_c = add_shl1_buf(&mut got, &c0);
                    assert_eq!(
                        (got, got_c),
                        (want, want_c),
                        "carry2-msb0 boundary len={len} clen={clen}"
                    );
                }
                let u0 = rand_vec(len, len as u64 * 43 + clen as u64);
                let c0 = rand_vec(clen, len as u64 * 47 + clen as u64 + 1);
                let mut want = u0.clone();
                let want_c = reference(&mut want, &c0);
                let mut got = u0.clone();
                let got_c = add_shl1_buf(&mut got, &c0);
                assert_eq!(
                    (got, got_c),
                    (want, want_c),
                    "unequal rand len={len} clen={clen}"
                );
            }
        }
    }

    for k in 0..3 {
        assert!(hit_carry[k] > 0, "equal-len did not hit carry={k}");
        assert!(hit_tail_carry[k] > 0, "unequal-len did not hit carry={k}");
    }
}

#[test]
fn test_avg_buf_and_portable_parity() {
    use rand::{rngs::StdRng, SeedableRng};
    const GUARD: u64 = 0xA760_5AA5_BEEF_CAFE;
    let mut rng = StdRng::seed_from_u64(0xa76_b0f0);

    fn reference(a: &[u64], b: &[u64]) -> Vec<u64> {
        let mut out = a.to_vec();
        if out.is_empty() {
            return out;
        }
        let carry = add_buf(&mut out, b);
        shr_buf(&mut out, 1);
        if carry {
            *out.last_mut().unwrap() |= 1u64 << 63;
        }
        out
    }

    // Empty inputs.
    avg_buf(&[], &[], &mut []);

    for len in 1..=64usize {
        let mut one = vec![0u64; len];
        one[0] = 1;
        let alt0: Vec<u64> = (0..len)
            .map(|i| if i % 2 == 0 { u64::MAX } else { 0 })
            .collect();
        let alt1: Vec<u64> = (0..len)
            .map(|i| if i % 2 == 0 { 0 } else { u64::MAX })
            .collect();
        let pairs = [
            (vec![0u64; len], vec![0u64; len]),
            (vec![u64::MAX; len], vec![u64::MAX; len]),
            (vec![u64::MAX; len], one.clone()),
            (one.clone(), vec![u64::MAX; len]),
            (vec![1u64 << 63; len], vec![1u64 << 63; len]),
            (alt0, alt1),
            (structured_vec(len, &mut rng), structured_vec(len, &mut rng)),
            (
                rand_vec(len, len as u64 * 53 + 3),
                rand_vec(len, len as u64 * 59 + 7),
            ),
        ];

        for (a, b) in &pairs {
            let want = reference(a, b);

            // Out-of-place avg_buf with guards + portable parity.
            let mut got = vec![GUARD; len + 2];
            avg_buf(a, b, &mut got[1..1 + len]);
            assert_eq!(&got[1..1 + len], want.as_slice(), "avg_buf len={len}");
            assert_eq!((got[0], got[1 + len]), (GUARD, GUARD), "guards len={len}");

            let mut port = vec![GUARD; len + 2];
            unsafe {
                avg_asm_portable(port[1..1 + len].as_mut_ptr(), a.as_ptr(), b.as_ptr(), len);
            }
            assert_eq!(port, got, "avg_asm portable parity len={len}");

            // Aliasing: out == a, out == b, and out == a == b (avg(a, a) == a).
            let mut hw_a = vec![GUARD; len + 2];
            let mut port_a = vec![GUARD; len + 2];
            hw_a[1..1 + len].copy_from_slice(a);
            port_a[1..1 + len].copy_from_slice(a);
            unsafe {
                let hp = hw_a[1..1 + len].as_mut_ptr();
                let pp = port_a[1..1 + len].as_mut_ptr();
                avg_asm(hp, hp, b.as_ptr(), len);
                avg_asm_portable(pp, pp, b.as_ptr(), len);
            }
            assert_eq!(&hw_a[1..1 + len], want.as_slice(), "out==a len={len}");
            assert_eq!(port_a, hw_a, "out==a portable parity len={len}");

            let mut hw_b = vec![GUARD; len + 2];
            let mut port_b = vec![GUARD; len + 2];
            hw_b[1..1 + len].copy_from_slice(b);
            port_b[1..1 + len].copy_from_slice(b);
            unsafe {
                let hp = hw_b[1..1 + len].as_mut_ptr();
                let pp = port_b[1..1 + len].as_mut_ptr();
                avg_asm(hp, a.as_ptr(), hp, len);
                avg_asm_portable(pp, a.as_ptr(), pp, len);
            }
            assert_eq!(&hw_b[1..1 + len], want.as_slice(), "out==b len={len}");
            assert_eq!(port_b, hw_b, "out==b portable parity len={len}");

            let mut hw_aa = vec![GUARD; len + 2];
            let mut port_aa = vec![GUARD; len + 2];
            hw_aa[1..1 + len].copy_from_slice(a);
            port_aa[1..1 + len].copy_from_slice(a);
            unsafe {
                let hp = hw_aa[1..1 + len].as_mut_ptr();
                let pp = port_aa[1..1 + len].as_mut_ptr();
                avg_asm(hp, hp, hp, len);
                avg_asm_portable(pp, pp, pp, len);
            }
            assert_eq!(&hw_aa[1..1 + len], a.as_slice(), "out==a==b len={len}");
            assert_eq!(port_aa, hw_aa, "out==a==b portable parity len={len}");

            // Safe API a == b: avg_buf(a, a, out) == a.
            let mut self_out = vec![0u64; len];
            avg_buf(a, a, &mut self_out);
            assert_eq!(self_out, *a, "avg_buf(a, a) len={len}");
        }
    }
}
