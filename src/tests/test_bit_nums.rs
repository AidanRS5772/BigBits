// The number types' own code (their arithmetic is the utils layer's, tested there).

use crate::bit_nums::bitint_static::BitIntStatic;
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
        assert_eq!(BitIntStatic::<N>::make(data, false).to_string(), want, "N = {N}");
        let negative = if want == "0" { want } else { format!("-{want}") };
        assert_eq!(BitIntStatic::<N>::make(data, true).to_string(), negative, "N = {N}");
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
