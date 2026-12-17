//! A dispatch network at run time (docs/nn_dispatch.md): how a size is shown to one (no libm: a
//! dispatcher computes these from `leading_zeros` and a shift), and its pick. One hidden layer
//! of ReLU units and a logit an algorithm, `f32`; the tuner trains the weights (`tuning/tuner`).

/// A size's place in its power of two, in [0, 1): the mantissa less one, to 23 bits. A
/// transform's time steps at fixed places of every octave. 0 for 0.
#[inline(always)]
pub fn octave(x: u64) -> f32 {
    let x = x.max(1);
    ((x << x.leading_zeros() << 1) >> 41) as f32 * (1.0 / (1u64 << 23) as f32)
}

/// Piecewise-linear log2: the exponent plus `octave`, at most 0.086 from log2. 0 for 0.
#[inline(always)]
pub fn plog2(x: u64) -> f32 {
    (63 - x.max(1).leading_zeros()) as f32 + octave(x)
}

/// The weights of a network of `i` inputs, `h` ReLU units and `o` logits, flat: the first layer
/// a row an input (`h` each), its `h` biases, the second layer a row a hidden unit (`o` each),
/// its `o` biases. (`tuning::schema_types::net_len`, which a knob's value is checked against.)
pub const fn len(i: usize, h: usize, o: usize) -> usize {
    i * h + h + h * o + o
}

// A dense layer, b + sum of x[i] w[i], of O outputs (a multiple of four): four outputs at a
// time, each four summed over four accumulators, so the sums stay in registers and form no long
// chain. NEON by hand: the compiler leaves the portable loop below scalar.
#[cfg(target_arch = "aarch64")]
#[inline(always)]
fn layer<const I: usize, const O: usize>(w: &[[f32; O]; I], b: &[f32; O], x: &[f32; I]) -> [f32; O] {
    use core::arch::aarch64::{vaddq_f32, vdupq_n_f32, vfmaq_n_f32, vld1q_f32, vst1q_f32};
    const { assert!(O % 4 == 0) };
    let mut out = [0f32; O];
    let mut c = 0;
    while c < O {
        // SAFETY: c + 4 <= O, the length of every row of w, of b and of out.
        unsafe {
            let mut a = [vld1q_f32(b.as_ptr().add(c)), vdupq_n_f32(0.0), vdupq_n_f32(0.0), vdupq_n_f32(0.0)];
            let mut i = 0;
            while i + 4 <= I {
                a[0] = vfmaq_n_f32(a[0], vld1q_f32(w[i].as_ptr().add(c)), x[i]);
                a[1] = vfmaq_n_f32(a[1], vld1q_f32(w[i + 1].as_ptr().add(c)), x[i + 1]);
                a[2] = vfmaq_n_f32(a[2], vld1q_f32(w[i + 2].as_ptr().add(c)), x[i + 2]);
                a[3] = vfmaq_n_f32(a[3], vld1q_f32(w[i + 3].as_ptr().add(c)), x[i + 3]);
                i += 4;
            }
            let mut k = 0;
            while i < I {
                a[k] = vfmaq_n_f32(a[k], vld1q_f32(w[i].as_ptr().add(c)), x[i]);
                i += 1;
                k += 1;
            }
            vst1q_f32(out.as_mut_ptr().add(c), vaddq_f32(vaddq_f32(a[0], a[1]), vaddq_f32(a[2], a[3])));
        }
        c += 4;
    }
    out
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
fn layer<const I: usize, const O: usize>(w: &[[f32; O]; I], b: &[f32; O], x: &[f32; I]) -> [f32; O] {
    use core::arch::x86_64::{_mm_add_ps, _mm_loadu_ps, _mm_mul_ps, _mm_set1_ps, _mm_setzero_ps, _mm_storeu_ps};
    const { assert!(O % 4 == 0) };
    let mut out = [0f32; O];
    let mut c = 0;
    while c < O {
        // SAFETY: BigBits x86-64 mandates SSE2 (src/utils/mod.rs), and c + 4 <= O.
        unsafe {
            let mut a = [_mm_loadu_ps(b.as_ptr().add(c)), _mm_setzero_ps(), _mm_setzero_ps(), _mm_setzero_ps()];
            let mut i = 0;
            while i + 4 <= I {
                a[0] = _mm_add_ps(a[0], _mm_mul_ps(_mm_loadu_ps(w[i].as_ptr().add(c)), _mm_set1_ps(x[i])));
                a[1] = _mm_add_ps(a[1], _mm_mul_ps(_mm_loadu_ps(w[i + 1].as_ptr().add(c)), _mm_set1_ps(x[i + 1])));
                a[2] = _mm_add_ps(a[2], _mm_mul_ps(_mm_loadu_ps(w[i + 2].as_ptr().add(c)), _mm_set1_ps(x[i + 2])));
                a[3] = _mm_add_ps(a[3], _mm_mul_ps(_mm_loadu_ps(w[i + 3].as_ptr().add(c)), _mm_set1_ps(x[i + 3])));
                i += 4;
            }
            let mut k = 0;
            while i < I {
                a[k] = _mm_add_ps(a[k], _mm_mul_ps(_mm_loadu_ps(w[i].as_ptr().add(c)), _mm_set1_ps(x[i])));
                i += 1;
                k += 1;
            }
            _mm_storeu_ps(out.as_mut_ptr().add(c), _mm_add_ps(_mm_add_ps(a[0], a[1]), _mm_add_ps(a[2], a[3])));
        }
        c += 4;
    }
    out
}

#[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
#[inline(always)]
fn layer<const I: usize, const O: usize>(w: &[[f32; O]; I], b: &[f32; O], x: &[f32; I]) -> [f32; O] {
    let mut out = *b;
    for i in 0..I {
        for o in 0..O {
            out[o] += w[i][o] * x[i];
        }
    }
    out
}

/// A network's logits for the inputs `x`. `w` is `len(I, H, O)` weights (it panics on another
/// length: a knob's value is checked when it is set).
#[inline]
pub fn logits<const I: usize, const H: usize, const O: usize>(w: &[f32], x: &[f32; I]) -> [f32; O] {
    assert_eq!(w.len(), len(I, H, O), "a network of {I}-{H}-{O}");
    // SAFETY: w holds, in a row, I * H floats, H, H * O and O (asserted), and an array of arrays
    // of f32 is laid out as its floats are.
    let (w1, b1, w2, b2) = unsafe {
        let p = w.as_ptr();
        (
            &*(p as *const [[f32; H]; I]),
            &*(p.add(I * H) as *const [f32; H]),
            &*(p.add(I * H + H) as *const [[f32; O]; H]),
            &*(p.add(I * H + H + H * O) as *const [f32; O]),
        )
    };
    let mut hidden = layer(w1, b1, x);
    for v in &mut hidden {
        *v = v.max(0.0);
    }
    layer(w2, b2, &hidden)
}

/// A network's pick: of the algorithms `can` allows (the first `K` logits are theirs), the one
/// of the greatest logit. Whatever the weights are it is one `can` allows, the first of them
/// where no logit compares: the mask is outside the network, so a wrong network is slow and
/// never wrong. One at least must be allowed.
#[inline]
pub fn pick<const I: usize, const H: usize, const O: usize, const K: usize>(w: &[f32], x: &[f32; I], can: [bool; K]) -> usize {
    const { assert!(K <= O) };
    let z = logits::<I, H, O>(w, x);
    let mut best = usize::MAX;
    for k in 0..K {
        if can[k] && (best == usize::MAX || z[k] > z[best]) {
            best = k;
        }
    }
    debug_assert!(best != usize::MAX, "no algorithm is allowed");
    best.min(K - 1)
}
