// The number types' own code (their arithmetic is the utils layer's, tested there).

use crate::bit_nums::bitint_static::BitIntStatic;
use crate::bit_nums::traits::{lsb, signed_shl, signed_shr};
use crate::bit_nums::ubitint_static::UBitIntStatic;
use crate::utils::div::div_prim;
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};

// A buffer's decimal digits, a digit a division.
fn decimal(limbs: &[u64]) -> String {
    let mut buf = limbs.to_vec();
    let mut digits = Vec::new();
    while buf.iter().any(|&limb| limb != 0) {
        digits.push(b'0' + div_prim(&mut buf, 10) as u8);
    }
    if digits.is_empty() {
        digits.push(b'0');
    }
    digits.reverse();
    String::from_utf8(digits).unwrap()
}

// A static number's digits come from chunks kept in two rows of N on the stack: every chunk
// count a width has (the all-ones number has the most), a chunk of zeros in the middle, and
// random limbs, against digits taken one at a time.
fn display_at<const N: usize>(rng: &mut StdRng) {
    let mut cases = vec![[0; N], [u64::MAX; N]];
    for used in 1..=N {
        let mut top = [0; N];
        top[used - 1] = 1;
        cases.push(top);
        let mut ones = [0; N];
        ones[..used].fill(u64::MAX);
        cases.push(ones);
        let mut random = [0; N];
        random[..used].fill_with(|| rng.r#gen());
        cases.push(random);
    }
    for data in cases {
        let want = decimal(&data);
        assert_eq!(UBitIntStatic::<N>::make(data).to_string(), want, "N = {N}");
        assert_eq!(
            BitIntStatic::<N>::make(data, false).to_string(),
            want,
            "N = {N}"
        );
        let negative = if want == "0" {
            want
        } else {
            format!("-{want}")
        };
        assert_eq!(
            BitIntStatic::<N>::make(data, true).to_string(),
            negative,
            "N = {N}"
        );
    }
}

#[test]
fn test_static_display_is_the_decimal_digits() {
    let mut rng = StdRng::seed_from_u64(77);
    display_at::<1>(&mut rng);
    display_at::<2>(&mut rng);
    display_at::<3>(&mut rng);
    // From 72 limbs a number has more chunks than limbs by two.
    display_at::<71>(&mut rng);
    display_at::<72>(&mut rng);
    display_at::<150>(&mut rng);
    // A chunk of nineteen zeros is written in full.
    let ten19 = UBitIntStatic::<2>::make([10_000_000_000_000_000_000, 0]);
    assert_eq!(ten19.to_string(), "10000000000000000000");
    let ten38 = UBitIntStatic::<2>::make([0x098a224000000000, 0x4b3b4ca85a86c47a]);
    assert_eq!(ten38.to_string(), format!("1{}", "0".repeat(38)));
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
