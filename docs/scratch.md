# Scratch memory

Both scratch systems are in `src/utils/mod.rs`. Neither hands out zeroed memory, so every kernel
that takes scratch writes a limb before it reads it.

## `DynScratch` (the dynamic path)

A thread-local pool of `Vec<u64>`. `DynScratch::acquire()` pops one (or starts an empty one) and
its `Drop` pushes it back. `get(n)` grows the vector with zeros when it is too short and otherwise
returns it as its last user left it. `get_splits([a, b, …])` cuts consecutive buffers from one
vector; `get_split_vec(sizes)` does the same for a count known at run time. Named `ScratchGuard`
until 2026-11-17.

## `StaticScratch<N, K, E, C>` (the static path)

C·K·N + E limbs of uninitialised storage in the frame that declares the guard. K and C default to
1 and E to 0.

```rust
let mut scratch = StaticScratch::<N, 2, 3>::new();        // 2N + 3 limbs, untouched
let [work, err] = unsafe { scratch.get_splits([len, len + 1]) };
```

- **The guard is the storage.** A slice it hands out borrows it, so it lives no longer than the
  guard, and the guard has no `Drop`: the frame frees the limbs. Declare it in the function whose
  frame should hold them. A function that would otherwise be inlined into a caller holding its own
  guards keeps `#[inline(never)]` (`static_convolution`, `hi_mul_shifted`, the series leaves,
  `ntt_batch_static` and its primes' shares).
- **`get(n)`, `get_splits([…])`, `rows()`** mirror `DynScratch`, so a static function reads like
  its dynamic twin. `rows()` is K buffers of N limbs. Each call hands out unspecified contents;
  nothing survives from one call to the next.
- **They are `unsafe`.** The caller's obligation is that each limb is written before it is read.
  A request past `LEN` panics in every build (it would be out of bounds).
- **K, E and C are literals, constants or bare const parameters.** Stable Rust has no
  `{ 2 * N }`. `[[u64; N]; K]` is contiguous, and `repr(C)` puts the E-limb tail straight after
  it, which is where the multiples and the few limbs past N come from. There is no N / 2: take a
  prefix, which costs nothing, since unused limbs are never touched.
- **A count that is a product of two parameters is C copies of the K rows**
  (`[[[u64; N]; K]; C]`, as contiguous as one array): `<N, I, 0, 2>` is 2·I·N limbs in a function
  generic over I, where `{ 2 * I }` can't be written. `get` and `get_splits` hand out limbs
  across the copies; `rows()` is the first K rows.
- **Cost.** A call pays for the limbs it writes, not for N. What remains is the frame's stack
  probe, one store a page. `new()` returns an associated constant: an array-repeat of
  `MaybeUninit::uninit()` is written element by element in unoptimized builds, five times slower
  than the zeroing it replaces.
- **Not for values.** An array a function returns, a series node's parts and a number's limbs stay
  `[u64; N]`: their zero limbs above the value are part of it.

### Zero-reliant code

A static function that replaced `[0; N]` gets no zeros. Size its buffers as the dynamic twin does
and fill where the twin fills. The fills that the zeroed arrays used to supply:

| Function | Buffer | Why it must start at zero |
|---|---|---|
| `powi_static_entry` | `tmp` | lengths are read from the top nonzero limb |
| `nr_quo_est_static` | `x` | the reciprocal is refined in place from its top |
| `nr_rcp_attempt_static` | `work` | as above |
| `hi_mul_guarded_static` | `low`, when a split half is empty | the cross terms add into it |
| `exp_static_entry` | `a` above the top series | the chunks combine into the whole frame |
| `ln_static_entry` | `acc` | the chunks add into it |
| `theta_static_at` | the two sums | terms add into them |
| `ln2_static_sum` | `buf` | the shares add into it |

### The debug fill

Under `debug_assertions` every request is filled with a pattern (`static_scratch_poison` swaps it;
the default is neither 0 nor all ones), so code that counted on zeros fails the debug suite the same
way on every run instead of passing whenever the stack happened to hold zeros.
`test_static_scratch.rs` runs every static entry under four patterns and requires identical output,
which also catches a read that an approximate result's error bound would hide. Removing any fill in
the table above fails it.

It cannot see a read that never changes an output. Stable Rust has no Miri, and Miri can't run the
inline asm, so reading each converted body is the control for those.

### Guard sizes

| Site | Guard | Why it holds |
|---|---|---|
| `karatsuba_entry_static` | `<N, 2>` | `find_karatsuba_scratch` asks under 2N for a product that fits N (about 1.8N near l = 3s); `karatsuba_mul` takes schoolbook where scratch runs short |
| `karatsuba_sqr_entry_static` | `<N, 1, 192>` | N plus about three limbs a level; schoolbook past it |
| static NTT, residues and each convolution | `<N, 4, 8>` | a transform size is at most 15/13 of its target for every prime (worst 13 → 15, checked to 2^33), so three sizes, or twiddles + operand + transform scratch, stay under 3.5N + 8 |
| `bz_div_core_static` | `<N, 1>`, `<N, 2>` or `<N, 4>` | by shape, each in its own frame (`bz_div_core_on`): dlen limbs of 2/1 scratch; with the padded top block 4·dlen, which fits 2N to a divisor of N / 2 limbs and 4N past it |
| `nr_quo_est_static` | `<N, 6, 64>` | the dynamic twin's eleven buffers: at most 12h + 38 limbs with 2h + 1 ≤ N |
| `nr_rcp_attempt_static` | `<N, 4, 16>` | work N + 2, the divisor window N + 3, two bands capped at N, the seed |
| `rect_static_m` | `<N, RECT_MAX_M>` and `<N, 3>` | the powers, and Horner's three buffers |
| `theta_static_at` | `<N, THETA_STATIC_SLOTS>` and `<N, 3>` | the plan's slots, and the two sums with a temporary |
| `ntt_batch_static` (I inputs, O outputs) | `<N, I>`, `<N, O, 0, 4>` and `<N, 2>` | the shifted operands' copies; the three primes' residues an output, three sizes of at most 15/13 of N each; and the working sum (an output and four limbs) |
| `ntt_batch_static_prime` | `<N, I, 0, 2>` and `<N, 3>` | a spectrum an input at a size of up to 15/13 of N; and the table with the transforms' scratch, at most 4/5 of a size (`ntt_batch_static_fits` checks all three, and `test_static_batch_guards_hold_every_span` that they hold every span within N) |
| `batch_terms_static` | `<N>` | a product that no output takes whole |

Everything else is one N-limb row for each array it replaced.

**Rows by a count that is a parameter.** The static batch's buffers number its inputs and its
outputs, so its guards take those as K (`StaticScratch<N, I>`, `rows()`), which a bare const
parameter can be. Its transforms pass N, as a product's do, and I spectra at 15/13 of N are
more than I rows: they are two copies of I rows (C = 2). The batch wrapped such a transform
inside N until the guard had C (`mul.md`, "The NTT engines").

**A route's guards stay out of its dispatcher's frame.** `batch_mul_static` goes term by term
under its cutoff, and with the NTT batch inlined into it every such call probed that route's
(I + 4·O + 2)·N limbs: a², a b, b² of 40 limbs at N = 4200 took 0.89 of that time once
`ntt_batch_static` had a frame of its own.

**Pick K by shape where the largest shape is rare.** A guard's frame is its full K·N + E limbs
whatever the request, so a function that needs 4N for one shape and N for the rest holds 4N on
every call. `bz_div_core_static` dispatches to a `#[inline(never)]` body generic over K instead,
so a division with no padded top block holds N limbs there and only a long divisor's holds 4N.

### Stack depth

The smallest stack that runs each entry on one worker, in buffers of N limbs, at N = 16600.
Measured 2026-11-17 by a probe that runs the entry on a one-thread rayon pool of a given stack
size and searches for the size where it stops overflowing; "before" is the tree with zeroed
`[u64; N]` arrays. The products and squares read the same multiples at N = 4200; the entries built
on them read lower there, where their inner products are below the NTT (BZ 5.9 N from 7.8 N, NR
17.1 N from 21.0 N, the root 4.9 N from 5.9 N).

| Entry (operands) | Before | After |
|---|---|---|
| `karatsuba_entry_static` (N/2 × N/2) | 3.0 N | 2.0 N |
| `karatsuba_sqr_entry_static` (N/2) | 2.0 N | 1.0 N |
| `ntt_entry_static` (N/2 × N/2), `ntt_mid_mul_static` (short N/2) | 12.0 N | 8.0 N |
| `ntt_sqr_entry_static` (N/2) | 14.1 N | 8.0 N |
| `hi_mul_static` (N × N into N: the split path) | 14.1 N | 12.1 N |
| `div_prepared_static`, BZ (N / N/2) | 16.0 N | 14.1 N |
| `div_rem_prepared_static`, BZ | 14.1 N | 12.0 N |
| `div_prepared_static` and `div_rem_prepared_static`, NR | 23.1 N | 21.1 N |
| `rcp_static` (N into N) | 19.0 N | 16.0 N |
| `sqrt_static` (N to N/2) | 21.0 N | 17.0 N |

No entry needs more than it did. `exp_static` and `ln_static` are unchanged (19 N and 74 N at
N = 4200): their depth is the series' nodes, which are values. At N = 16600 both overflow a thread
the library spawns itself, before and after (`CLAUDE.md`, "Known issues").

### What the guard did not lift

A static entry still assumes operands and outputs of at most N limbs, because the entries it calls
do: `foo::<N>` can't call `bar::<{ N + 3 }>`. So these stay as they were:

- `CapacityError` minimums (`exp`, `ln`, the constants: N ≥ out.len() + 3 or 4).
- `hi_mul_guarded_static`'s and `hi_sqr_guarded_static`'s split sub-products for a window whose core
  product passes N.
- `nr_rcp_attempt_static`'s cap of its error bands at N: they are `hi_mul_static`'s operands.
- `ratio_to_fraction_static`'s reciprocal in place of a 2·len-limb numerator.
- A middle product whose short operand passes about N / 2: its transforms need 2s + 1 coefficients a
  prime, so `ntt_mid_mul_static` takes schoolbook there. Division never asks for one.
