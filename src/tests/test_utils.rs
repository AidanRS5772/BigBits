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

// ─── split_buf, split_buf_mut, safe_split_buf ───────────────────────────────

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

        assert_eq!(
            safe_split_buf(&buf, sizes),
            ([Some(p0), Some(p1)], rest),
            "sizes {sizes:?}"
        );
    }
}

#[test]
fn test_safe_split_buf_runs_out() {
    let buf: Vec<u64> = (0..10).collect();
    // The second piece does not fit: the rest is all after the first.
    assert_eq!(
        safe_split_buf(&buf, [4, 7]),
        ([Some(&buf[..4]), None], &buf[4..])
    );
    // A piece after one that did not fit is None even where it would fit.
    assert_eq!(safe_split_buf(&buf, [11, 1]), ([None, None], &buf[..]));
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

// ─── signed_shl / signed_shr ────────────────────────────────────────────────

#[test]
fn test_signed_shl_zero_shift() {
    assert_eq!(signed_shl(42, 0), 42);
}

#[test]
fn test_signed_shl_positive() {
    assert_eq!(signed_shl(1, 3), 8);
}

#[test]
fn test_signed_shl_negative_becomes_shr() {
    assert_eq!(signed_shl(8, -3), 1);
}

#[test]
fn test_signed_shr_zero_shift() {
    assert_eq!(signed_shr(42, 0), 42);
}

#[test]
fn test_signed_shr_positive() {
    assert_eq!(signed_shr(8, 3), 1);
}

#[test]
fn test_signed_shr_negative_becomes_shl() {
    assert_eq!(signed_shr(1, -3), 8);
}

#[test]
fn test_signed_shl_shr_inverse() {
    // signed_shl and signed_shr are inverses for equal magnitude shifts.
    let val = 0x0F0F0F0Fu64;
    for sh in 1..=16i32 {
        assert_eq!(signed_shr(signed_shl(val, sh), sh), val, "sh={sh}");
    }
}

#[test]
fn test_signed_shifts_outside_limb_are_zero() {
    assert_eq!(signed_shl(1, 64), 0);
    assert_eq!(signed_shl(u64::MAX, -64), 0);
    assert_eq!(signed_shr(u64::MAX, 64), 0);
    assert_eq!(signed_shr(1, -64), 0);
    assert_eq!(signed_shl(1, i32::MIN), 0);
    assert_eq!(signed_shr(1, i32::MIN), 0);
}

// ─── lsb ────────────────────────────────────────────────────────────────────

#[test]
fn test_lsb_zero_shift() {
    assert_eq!(lsb(u64::MAX, 0), 0);
}

#[test]
fn test_lsb_negative_shift() {
    assert_eq!(lsb(u64::MAX, -1), 0);
}

#[test]
fn test_lsb_one_bit() {
    assert_eq!(lsb(0xFF, 1), 1);
}

#[test]
fn test_lsb_four_bits() {
    assert_eq!(lsb(0xFF, 4), 0xF);
}

#[test]
fn test_lsb_thirty_two_bits() {
    assert_eq!(lsb(0xDEAD_BEEF_CAFE_BABEu64, 32), 0xCAFE_BABE);
}

#[test]
fn test_lsb_sixty_three_bits() {
    assert_eq!(lsb(u64::MAX, 63), 0x7FFF_FFFF_FFFF_FFFF);
}

#[test]
fn test_lsb_whole_limb_or_more() {
    let value = 0xDEAD_BEEF_CAFE_BABEu64;
    assert_eq!(lsb(value, 64), value);
    assert_eq!(lsb(value, i32::MAX), value);
}

#[test]
fn test_lsb_zero_value() {
    assert_eq!(lsb(0, 32), 0);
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
}

#[test]
#[should_panic(expected = "lhs must be longer then rhs")]
fn test_add_buf_rejects_short_lhs() {
    add_buf(&mut [0], &[1, 2]);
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
#[should_panic(expected = "lhs must be longer then rhs")]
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
    let _ = scratch.get_splits([usize::MAX, 1]);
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
#[should_panic(expected = "shift left must be less then 64")]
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
#[should_panic(expected = "shift right must be less then 64")]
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

#[test]
fn test_shl_top_copy_alignment_and_discarded_limb_carry() {
    let mut short = [u64::MAX; 3];
    shl_top_copy(&[0x8000_0000_0000_0001], &mut short, 1);
    assert_eq!(short, [0, 0, 2]);

    let mut equal = [0; 2];
    shl_top_copy(&[u64::MAX, 1], &mut equal, 1);
    assert_eq!(equal, [u64::MAX - 1, 3]);

    let mut long = [0; 2];
    shl_top_copy(&[99, 1 << 63, 5, 6], &mut long, 1);
    assert_eq!(long, [11, 12]);

    shl_top_copy(&[99, 2, 3, 4], &mut long, 63);
    assert_eq!(long, [(1 << 63) | 1, 1]);

    shl_top_copy(&[99, 1 << 63, 5, 6], &mut long, 0);
    assert_eq!(long, [5, 6]);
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
    for m in [1usize, 3, 8] {
        let zero = vec![0; m];
        // B^m − 1 itself, and two chunks summing to it without a carry, are zero.
        assert_eq!(fold_of(&vec![u64::MAX; m], m), zero);
        let low = rand_vec(m, 0xb_2000 + m as u64);
        let mut x = low.clone();
        x.extend(low.iter().map(|&limb| !limb));
        assert_eq!(fold_of(&x, m), zero, "chunks summing to B^m - 1, m={m}");
        // (B^m − 1) + B^m carries out of the top, which wraps to 1.
        let mut x = vec![u64::MAX; m];
        x.push(1);
        let mut one = zero.clone();
        one[0] = 1;
        assert_eq!(fold_of(&x, m), one, "wrapping carry, m={m}");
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
#[cfg(target_arch = "x86_64")]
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
        let lens: Vec<usize> = (0..=33)
            .chain([47, 48, 49, 63, 64, 65, 96, 128, 129])
            .collect();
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
    }

    run_backend::<Base>("Base");

    #[cfg(target_arch = "x86_64")]
    if crate::utils::adx_available() {
        #[target_feature(enable = "bmi2,adx")]
        unsafe fn run_adx() {
            run_backend::<crate::utils::Adx>("Adx");
        }
        unsafe { run_adx() };
    }
}

// Direct in-place (`l == out`) aliasing verification for every architecture's set_c and set2 asm
// kernels across all lengths `0..=65, 96, 128, 129`, independent of `base.prim_adx`, with guard
// limbs on both sides.
#[test]
fn test_rows_inplace_aliasing_all_lengths() {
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

    fn check_set_inplace(label: &str, f: unsafe fn(u64, *const u64, *mut u64, usize, u64) -> u64) {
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
                    let ptr = buf[1..1 + len].as_mut_ptr();
                    let gc = unsafe { f(s, ptr, ptr, len, c) };
                    let wc = oracle_set_c(s, &mut want, c);
                    assert_eq!(
                        (&buf[1..1 + len], gc),
                        (want.as_slice(), wc),
                        "{label} len={len} s={s:#x} c={c:#x}"
                    );
                    assert_eq!(buf[0], GUARD, "{label} leading guard len={len}");
                    assert_eq!(buf[1 + len], GUARD, "{label} trailing guard len={len}");
                }
            }
        }
    }

    fn check_set2_inplace(
        label: &str,
        f: unsafe fn(*const u64, *mut u64, usize, u64, u64) -> u128,
    ) {
        let mut seed = 0xcafe_babe_0123_4567u64;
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
                    let ptr = buf[1..1 + len].as_mut_ptr();
                    let gt = unsafe { f(ptr, ptr, len, p0, p1) };
                    let wt = oracle_set2(p0, p1, &mut want);
                    assert_eq!(
                        (&buf[1..1 + len], gt),
                        (want.as_slice(), wt),
                        "{label} len={len} p0={p0:#x} p1={p1:#x}"
                    );
                    assert_eq!(buf[0], GUARD, "{label} leading guard len={len}");
                    assert_eq!(buf[1 + len], GUARD, "{label} trailing guard len={len}");
                }
            }
        }
    }

    #[cfg(target_arch = "x86_64")]
    {
        unsafe fn call_x86_base_set(s: u64, l: *const u64, o: *mut u64, len: usize, c: u64) -> u64 {
            x86_base_set_row(s, l, o, len, c)
        }
        check_set_inplace("x86_base_set_row", call_x86_base_set);

        if crate::utils::adx_available() {
            #[target_feature(enable = "bmi2,adx")]
            unsafe fn call_adx_set(s: u64, l: *const u64, o: *mut u64, len: usize, c: u64) -> u64 {
                adx_set_row(s, l, o, len, c)
            }
            unsafe fn wrap_adx_set(s: u64, l: *const u64, o: *mut u64, len: usize, c: u64) -> u64 {
                call_adx_set(s, l, o, len, c)
            }
            unsafe fn wrap_adx_set2(
                l: *const u64,
                o: *mut u64,
                len: usize,
                p0: u64,
                p1: u64,
            ) -> u128 {
                adx_set2_row(l, o, len, p0, p1)
            }
            check_set_inplace("adx_set_row", wrap_adx_set);
            check_set2_inplace("adx_set2_row", wrap_adx_set2);
        }
    }

    #[cfg(target_arch = "aarch64")]
    {
        unsafe fn call_aarch64_set(s: u64, l: *const u64, o: *mut u64, len: usize, c: u64) -> u64 {
            aarch64_set_row(s, l, o, len, c)
        }
        unsafe fn call_aarch64_set2(
            l: *const u64,
            o: *mut u64,
            len: usize,
            p0: u64,
            p1: u64,
        ) -> u128 {
            aarch64_set2_row(l, o, len, p0, p1)
        }
        check_set_inplace("aarch64_set_row", call_aarch64_set);
        check_set2_inplace("aarch64_set2_row", call_aarch64_set2);
    }

    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    let _ = (check_set_inplace, check_set2_inplace);
}
