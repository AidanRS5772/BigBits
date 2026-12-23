# Schoolbook multiplication and linear passes

**Two reviews, both 2026-12-16 against BigBits `167224d`.** This is an investigation plan. No
production kernel, tune or dispatcher has changed. The first review wrote it from probes and from
the optimized code of both targets. The second wrote and timed whole kernels for each candidate on
the same M1, checked the x86 ones for exactness under Rosetta, and went through every claim. Its
measurements are in §1.4, its kernels in §§2 to 7 and Appendix B, and its verdict on each claim in
§11. **Nothing here has been timed on an x86 machine.**

## 1. What to try first

**On the M1, build products from strips of output columns on NEON, in 28-bit digits** (§6.1). One
strip kernel serves four products. Against the faster of the schoolbook kernel and the dynamic entry
it takes:

| Product | Sizes, limbs | Share of today's time |
|---|---:|---:|
| Full | 24 to 96 | 0.71 to 0.87 |
| Square | 21 to 96 | 0.74 to 0.94 |
| High half | 24 to 96 | 0.58 to 0.81 |
| Middle | 24 to 96 | 0.45 to 0.63 |

Up to 16 limbs a scalar pass of four rows takes 0.69 to 0.83. On x86 the kernel with the most room
is the same strip on FMA, in 48-bit digits: its bound on the i7-8750H is 0.75 cycles a limb product,
where the current ADX row's is 1.63. In order:

| # | Work | Why here | Evidence |
|---:|---|---|---|
| 1 | NEON strips for full, high and middle products, then squares (§§2.3, 2.4, 6.1) | The largest gains found. Karatsuba's and Toom-3's leaves are 27 to 53 limbs, where a full product takes 0.74 to 0.85. | Timed, and checked against an independent oracle. |
| 2 | Four-row pass for products to 16 limbs, squares with the multiplier doubled to about 28 (§§2.2, 3.3) | Best at the sizes the strips lose. | Timed and checked. |
| 3 | x86 rows with eight limbs a block and `dec`/`jnz` (§4.2) | Every caller of a row gains, division among them. The bound falls from 1.63 to 1.38. | A bound, and the i7's record of the same change in `sub_twice`. |
| 4 | Middle products by rows (§2.3) | 0.62 to 0.73 of today's from 20 limbs on the M1, with no new assembly. The x86 path until a vector kernel lands. | Timed on the M1 by both reviews. |
| 5 | 48-bit FMA strips on x86, with 28-bit AVX2 strips beside them (§§7.2, 7.3) | Bounds of 0.75 and 0.94 on the i7-8750H. | Exact on 28,272 products each under Rosetta. Speed unknown. |
| 6 | AArch64 `sub` by four, `set` with a live carry, `mul_prim2` in asm, no copy for multipliers of one and two limbs (§§2.2, 3.2, 3.3) | Small and safe. They serve the linear callers no vector kernel reaches. | The first review's timings. |
| 7 | IFMA strips (§7.1), and `ummla` strips for Arm servers (§6.4) | The lowest bounds: 0.19 to 0.38 for IFMA, and 0.50 for `ummla` on cores where the M1's strips should lose to the scalar rows. | Checked in models only. No machine here has either. |

Four things to leave, each measured or bounded below: two-row passes (§§3.3, 4.3), 29-bit NEON
digits (§6.2), 25-bit FMA digits (§7.4) and an 8-limb `add` on the M1 (§3.2).

### 1.1 What the timings mean

A **limb** is one base-`B` digit, `B = 2^64`. The least significant limb comes first.
Write `l ≥ s` for the lengths.
Use ns/call first. For a row divide by its length, for a rectangular product by `l*s`.
A square executes `n(n−1)/2` off-diagonal products and `n` diagonal ones. Report both ns/call
and the denominator when comparing it with a multiply. A middle band executes `n²` products
plus `n−1` for the correction. A high window needs its actual retained pairs and guards counted.

The earlier cycle figures are reported estimates using a dependent-add clock calibration near
3.20 GHz, `rustc 1.95.0 -O`, and best-of-seven timings for the baseline copies. The earlier
author reports structured and random checks against a `u128` oracle. The prototype sources
and raw runs were unavailable in this checkout. A cycle estimate from that clock is sensitive
to scheduling and frequency changes. The new results use wall time, with no frequency assumption.
The earlier per-CPU forecasts, GMP targets and crossover guesses are hypotheses. Neither a port
model nor a loop of independent instructions establishes end-to-end throughput.

The second round (§1.4) quotes cycles. Each round times a chain of dependent adds beside the
kernels and divides by it. A clock change then moves both, so ratios within a table are sound. The
absolute figures carry the calibration's error.

### 1.2 First round of M1 measurements

Apple M1, macOS arm64, Rust 1.95.0, LLVM 22.1.2, release library, fat LTO driver.
All numbers below are **ns/call**, median of 11 timed rounds after a warm-up. The table shows
one complete rerun, rounded. Each column uses the same input size. Compare within a pair.

| n | BigBits `mul_buf` | GMP 6.3 `mul_basecase` | Fixed Rust | `mid_mul_buf` columns | Rows (§2.3) | Columns / rows |
|---:|---:|---:|---:|---:|---:|---:|
| 2 | 5.47 | 4.16 | 2.11 | 7.26 | 9.58 | 0.76 |
| 3 | 9.38 | 7.82 | 3.82 | 12.20 | 15.22 | 0.80 |
| 4 | 11.49 | 11.60 | 7.10 | 15.72 | 15.94 | 0.99 |
| 6 | 26.24 | 20.62 | 16.93 | 30.02 | 28.93 | 1.04 |
| 8 | 39.71 | 36.42 | 49.40 | 46.58 | 49.82 | 0.93 |
| 12 | 81.48 | 74.72 | — | 91.32 | 88.07 | 1.04 |
| 15 | 106.20 | 98.03 | — | 141.73 | 119.41 | 1.19 |
| 16 | 133.72 | 116.44 | — | 154.19 | 136.47 | 1.13 |
| 17 | 140.82 | 128.01 | — | 174.46 | 141.20 | 1.24 |
| 24 | 233.46 | 235.86 | — | 332.65 | 234.77 | 1.42 |
| 31 | 367.73 | 404.87 | — | 559.93 | 397.77 | 1.41 |
| 32 | 395.40 | 426.03 | — | 573.82 | 399.68 | 1.44 |
| 33 | 401.05 | 455.97 | — | 629.36 | 430.28 | 1.46 |
| 40 | 612.37 | 700.13 | — | 881.37 | 603.63 | 1.46 |
| 48 | 876.06 | 1050.69 | — | 1265.89 | 855.85 | 1.48 |
| 53 | 995.49 | 1302.04 | — | 1567.92 | 1058.72 | 1.48 |
| 64 | 1527.58 | 1973.02 | — | 2240.01 | 1512.47 | 1.48 |
| 96 | 3394.20 | 4700.08 | — | 4985.22 | 3384.79 | 1.47 |
| 112 | 4610.58 | 6478.77 | — | 6769.39 | 4612.16 | 1.47 |
| 128 | 5997.26 | 8559.08 | — | 8838.46 | 6049.86 | 1.46 |

- The first three measurements force an `n × n` multiply with a full `2n` destination.
  The last two time a `(2n−1) × n` middle product into `n` limbs, including both returned words.
  The fixed-size function knows `n` at compile time. It excludes a runtime size switch. Its
  4×4 improvement is about 1.62×. Its 8×8 result loses. Retest with the common `2n−1` buffer
  and the actual dispatcher before deciding which sizes merit code space.
- The GMP control is a direct call through the installed Homebrew dylib to the internal
  `__gmpn_mul_basecase` symbol. Its disassembly calls `__gmpn_mul_1` once and
  `__gmpn_addmul_1` in a loop. This comparison says nothing about other GMP builds or the
  public algorithm selector. See [GMP's basecase description](https://gmplib.org/manual/Basecase-Multiplication.html).
- The row advantage at 32, 48 and 64 persisted across runs. Close results such as 12 limbs
  merit a dense sweep. An earlier run had large timing excursions at 33 and 40, including
  834 ns for `mul_buf` at 33. §1.4 finds the likely cause, a pair of limbs across a page.
  These are warm-buffer experiments on an unpinned machine.
  Do not infer precise cutoffs, cold-cache behavior or other Apple cores from these data.
- Reproduction recipe for a benchmark in `benches/` follows. Preallocate buffers, use
  xorshift64 (seed 1, left 13, right 7, left 17), reuse operands, pass slices and results
  through `black_box`, and reverse the case order each round. Use `floor(2_000_000/n²)`
  calls per sample and `Instant`. For the fixed function use `#[inline(never)]`, zero
  `out[..N]`, and unroll by constant loop bounds. For each j start carry at zero, compute
  `t = u128(a[i])*b[j] + out[i+j] + carry` with widened operands, store its low word,
  carry `t >> 64` and assign the final carry to `out[j+N]`. Only initialized limbs are read.
  The largest t is `(B−1)² + 2(B−1) = B²−1`.
- Checked lengths 1 through 160 with zeros, all ones, high bits, alternating zeros and all
  ones, and two random pairs per length. The full product matched GMP, the five fixed sizes
  matched the full product, and the row band matched current columns including overflow.
  The band test shares `middle_correction` with its reference. §10 calls for an independent
  check before merging.

### 1.3 Which sizes reach this code

The build reported that `presets/aarch64.toml` has `[mul]` version 20 while
`src/tuning/schema.rs` expects 21. That section falls through to defaults here.
There was no local override. Asking `is_school(k*n,n)` from n = 3 upwards first returned
false at **54** for k = 1 and **64** for k = 2 and 4. The square cutoff is 71.
The high column limits are 24 and 90 output limbs for multiply and square. The dynamic
and static middle floors are 64, above which a network can still choose schoolbook.
Re-read these on the build under test. Do not copy the old M1 table into a kernel.
`dyn_dispatch(n, n)` on this build gives schoolbook to 53 limbs, Karatsuba from 54 to 179 and
Toom-3 from 180.

A fast forced 112×112 kernel has to beat **the selected algorithm** at 112 to matter there.
Compare also widths 40–54, rectangles near 63, recursive leaves, and high and middle callers.
A better leaf may move the boundary, so rerun the table builder and the scratch sizing checks
together. The x86 build here was cross-compiled. No native x86 throughput was measured.

### 1.4 Second round: whole kernels on the M1

Same M1 and library build, mains power, load about 3. **Cycles a call**, the median of 21 rounds. A
round runs every kernel of a table on the same operands, in alternating order. A second run agreed
to 4% except for `mul_buf` at 5 limbs (11%), the NEON middle product at 8 (6%) and GMP at 6 (5%).
Each buffer starts 1 KiB into a page of its own. *Today* is the faster of the forced schoolbook
kernel and the dynamic entry. Bold marks the best new kernel where it beats today's.

**Full products, n × n.** "8-wide rows" is §3.2's `add` at eight limbs a block. The two-row and
four-row passes are §3.3's. GMP is the Homebrew 6.3.0 of §1.2.

| n | `mul_buf` | GMP | `mul_dyn` | 8-wide rows | Two rows | Four-row pass | NEON strips | Best new / today |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 4 | 40 | 38 | 48 | 41 | 36 | **34** | 122 | 0.83 |
| 5 | 61 | 51 | 68 | 57 | 54 | **46** | 125 | 0.76 |
| 6 | 86 | 70 | 94 | 81 | 75 | **68** | 132 | 0.79 |
| 8 | 126 | 112 | 142 | 104 | 112 | **86** | 179 | 0.69 |
| 10 | 187 | 155 | 200 | 168 | 153 | **147** | 198 | 0.79 |
| 12 | 258 | 237 | 270 | 193 | 203 | **177** | 261 | 0.69 |
| 14 | 320 | 287 | 336 | 270 | **265** | 267 | 279 | 0.83 |
| 16 | 421 | 372 | 437 | 339 | 332 | **316** | 383 | 0.75 |
| 20 | 569 | 528 | 589 | **478** | 502 | 498 | 501 | 0.84 |
| 24 | 726 | 738 | 752 | 708 | 707 | 706 | **630** | 0.87 |
| 28 | 978 | 1,018 | 1,003 | 920 | 995 | 999 | **790** | 0.81 |
| 32 | 1,264 | 1,365 | 1,289 | 1,196 | 1,288 | 1,314 | **1,071** | 0.85 |
| 40 | 1,924 | 2,221 | 1,921 | 1,819 | 1,950 | 2,089 | **1,468** | 0.76 |
| 48 | 2,743 | 3,297 | 2,750 | 2,588 | 2,772 | 2,995 | **2,039** | 0.74 |
| 49 | 2,673 | 3,465 | 2,690 | 2,634 | 2,896 | 3,136 | **2,021** | 0.76 |
| 56 | 3,713 | 4,659 | 3,605 | 3,482 | 3,776 | 4,164 | **2,577** | 0.71 |
| 64 | 4,814 | 6,244 | 4,392 | 4,463 | 4,867 | 5,372 | **3,340** | 0.76 |
| 80 | 7,434 | 10,137 | 6,528 | 7,024 | 7,580 | 8,456 | **4,998** | 0.77 |
| 96 | 10,801 | 15,089 | 9,099 | 9,984 | 10,976 | 12,257 | **7,068** | 0.78 |

**Squares.** The doubled multiplier is §2.2's.

| n | `sqr_buf` | GMP | `sqr_dyn` | Doubled multiplier | NEON strips | Best new / today |
|---:|---:|---:|---:|---:|---:|---:|
| 4 | 37 | 34 | 46 | **29** | 123 | 0.79 |
| 6 | 58 | 54 | 62 | 59 | 138 | 1.01 |
| 8 | 94 | 85 | 103 | **73** | 178 | 0.78 |
| 10 | 122 | 116 | 129 | **117** | 196 | 0.95 |
| 12 | 169 | 152 | 175 | **139** | 238 | 0.83 |
| 16 | 289 | 252 | 296 | **232** | 326 | 0.80 |
| 20 | 390 | 383 | 399 | **350** | 412 | 0.90 |
| 24 | 531 | 534 | 542 | **461** | 499 | 0.87 |
| 28 | 678 | 674 | 690 | 609 | **599** | 0.88 |
| 32 | 812 | 821 | 823 | **755** | 763 | 0.93 |
| 40 | 1,146 | 1,203 | 1,158 | 1,114 | **1,016** | 0.89 |
| 48 | 1,579 | 1,702 | 1,591 | 1,525 | **1,338** | 0.85 |
| 56 | 2,088 | 2,310 | 2,099 | 2,027 | **1,647** | 0.79 |
| 64 | 2,688 | 3,074 | 2,686 | 2,579 | **2,113** | 0.79 |
| 80 | 4,073 | 4,834 | 4,096 | 3,997 | **3,008** | 0.74 |
| 96 | 5,848 | 7,086 | 5,519 | 5,661 | **4,120** | 0.75 |

**Middle products, (2n − 1) × n.**

| n | `mid_mul_buf` | `mid_mul_dyn` | Rows (§2.3) | NEON strips | Rows / columns | NEON / columns |
|---:|---:|---:|---:|---:|---:|---:|
| 8 | 150 | 151 | 163 | 230 | 1.09 | 1.54 |
| 12 | 296 | 294 | **284** | 367 | 0.96 | 1.24 |
| 16 | 508 | 507 | **434** | 449 | 0.85 | 0.88 |
| 20 | 806 | 800 | **582** | 640 | 0.72 | 0.79 |
| 24 | 1,153 | 1,162 | 754 | **727** | 0.65 | 0.63 |
| 32 | 1,984 | 2,013 | 1,248 | **1,098** | 0.63 | 0.55 |
| 40 | 3,024 | 3,043 | 1,953 | **1,714** | 0.65 | 0.57 |
| 48 | 4,268 | 4,328 | 2,637 | **2,278** | 0.62 | 0.53 |
| 64 | 7,397 | 7,565 | 4,690 | **3,566** | 0.63 | 0.48 |
| 80 | 11,382 | 11,543 | 7,326 | **5,163** | 0.64 | 0.45 |
| 96 | 16,329 | 16,470 | 10,668 | **7,500** | 0.65 | 0.46 |

**High products, the top n limbs of n × n.** A separate run of 15 rounds on heap buffers.

| n | `hi_mul_buf` | `hi_mul_dyn` | NEON strips | NEON / `hi_mul_dyn` |
|---:|---:|---:|---:|---:|
| 8 | 129 | 133 | 226 | 1.70 |
| 12 | 217 | 226 | 275 | 1.22 |
| 16 | 332 | 338 | 362 | 1.07 |
| 20 | 475 | 479 | **459** | 0.96 |
| 24 | 641 | 646 | **521** | 0.81 |
| 32 | 1,013 | 1,014 | **744** | 0.73 |
| 40 | 1,466 | 1,465 | **967** | 0.66 |
| 48 | 1,986 | 1,984 | **1,312** | 0.66 |
| 64 | 3,247 | 3,233 | **2,002** | 0.62 |
| 80 | 4,770 | 4,774 | **2,872** | 0.60 |
| 96 | 6,724 | 6,732 | **3,925** | 0.58 |

- **High and middle products gain most.** Both dynamic entries run schoolbook through every size
  here, so there is no Karatsuba to compete with, and the strips never touch what is cut off.
- **One Karatsuba level over NEON leaves** would cost about 3,810 cycles at 64 limbs, 5,160 at 80
  and 6,990 at 96 (estimated: three half products at the strips' times, plus the overhead measured
  in `mul_dyn` today). The strips alone take 3,340, 4,998 and 7,068. The balanced cutoff would
  move from 54 limbs to between 80 and 96, and every size that recurses gains from its leaves.
- **Two rows are never clearly best.** They lead at 14 and 18 limbs, by 1 to 2%.
- **Against GMP**, `mul_buf` is behind at every size to 20 limbs (1.02 to 1.36 times its time, worst
  at 7) and ahead from 21.

**Sizes drawn at random.** A fixed size lets the branch predictor learn a kernel's tail. Here 4,096
calls draw a size and two operands each. Cycles a call, in drawn order / sorted by size:

| Sizes, limbs | `mul_buf` | 8-wide rows | Four-row pass | NEON strips |
|---|---:|---:|---:|---:|
| 4 to 8 | 88 / 83 | 94 / 82 | 77 / 62 | 173 / 136 |
| 8 to 16 | 267 / 262 | 237 / 217 | 222 / 204 | 302 / 266 |
| 16 to 24 | 554 / 559 | 529 / 514 | 539 / 519 | 535 / 502 |
| 24 to 48 | 1,616 / 1,609 | 1,611 / 1,588 | 1,798 / 1,777 | 1,327 / 1,283 |
| 48 to 96 | 6,149 / 6,121 | 5,954 / 5,925 | 7,093 / 7,075 | 4,293 / 4,224 |

- The four-row pass keeps its lead to 16 limbs, and the strips theirs from about 20.
- The 8-wide row keeps 11% from 8 to 16 limbs, 4% from 16 to 24, nothing from 24 to 48 and 3% past
  that. Misprediction is not the cause: the sorted calls show the same. Its gain is at lengths
  divisible by four.
- Branches cost the rows up to 30 cycles a call and the strips 35 to 70. A whole-product routine
  that picks its tail once, as GMP's do, can save the rows no more than that.
- For squares (an earlier run, drawn order) the doubled multiplier took 0.95 of `sqr_buf` from 8 to
  16 limbs, 0.89 from 16 to 24 and 0.96 from 24 to 48. The strips took 1.06, 0.89 and 0.76 from 16
  to 24, 24 to 48 and 48 to 96.

**Unbalanced products.** Under an operand of 48 to 96 limbs the strips draw level with `mul_buf` at
8 to 10 limbs on the short side (1.08 at 96 × 8, 1.03 at 48 × 10). They take 0.93 at 12, 0.79 to
0.81 at 24 and 0.70 at 96 × 48.

**Efficiency cores.** At background priority, 0.97 GHz, the strips take 0.86 of `mul_buf` at 16
limbs, 0.65 at 32 and 0.51 at 64. Squares take 0.71 at 48 and 0.55 at 96. Scalar products cost 3.3
to 3.6 cycles a limb product there. Rayon's sections run on these cores too.

**A pair of limbs across a page costs about 31 cycles.** An `ldp` or `ldr q` that straddles a 16 KiB
page takes 30.9 cycles, an `stp` or `str q` 32.9. Two single loads cost nothing extra there, and a
pair across a 64 or 128-byte line costs nothing. Every row of `mul_buf` meets the same boundary
again:

| Size | No boundary inside | A boundary in `out` or the row's operand, mean | Worst placement |
|---|---:|---:|---:|
| 20 × 20 | 571 | 901 to 945 | 1,487 |
| 48 × 48 | 2,747 | 3,247 to 3,440 | 4,820 |
| 64 × 64 | 4,815 | 5,324 to 5,934 | 7,884 |

Over random placements 2.5 to 7% of the calls took over 1.15 times their usual time. The average
cost is about 2% (derived). This is the likely cause of the 834 ns in §1.2, and it is noise in any
benchmark that doesn't control placement, the tuner's sweeps included. The strips write each limb
once, so they hardly see it. In a row, single-limb loads or one limb peeled to align `out` to 16
bytes would avoid it (not tried).

**Checks.** The oracle shares no code with the crate: 32-bit digits summed in `u128`. Operands are
zeros, all ones, sparse, high bits, alternating runs and random limbs. It was held against 59,040
scalar products, 73,500 NEON products and squares, 9,936 scalar squares, 10,476 middle products and
40,740 high products. Full products and squares match it exactly. Middle and high products are
never above the true value and at most one unit of `out[0]` below it.

## 2. Arithmetic and where the work goes

### 2.1 Code map

| Component | Location | Current Design & Bottleneck |
|---|---|---|
| `Rows` trait | `src/utils/mod.rs:40-49` | One-limb `add`, `set` and `sub`, plus the square diagonal pass `diag`. |
| Feature detect | `src/utils/mod.rs:70-118` | `adx_available()` needs only BMI2 and ADX. There is no vector state check. |
| `rows_dispatch!` | `src/utils/mod.rs:125-156` | Binary dispatch (`Adx` vs `Base`) on x86-64. Single `Base` on AArch64. |
| `mul_buf_rows` | `src/utils/mul.rs:606-633` | 1× `K::set` + `(b.len() - 1)`× `K::add`. The first row writes `out`. Subsequent rows read and update it. |
| `sqr_buf_rows` | `src/utils/mul.rs:2911-2942` | For n ≥ 2, one `K::set` and n−2 calls to `K::add` with shrinking tails. `K::diag` finishes every nonempty square. |
| `hi_mul_buf` / `hi_sqr_buf` | `src/utils/mul.rs:3812-3875`, `4032-4110` | Columns (`mul_col`) through `mul.hi_*_row`, else 1-limb `Rows` loop. |
| `mid_mul_buf` | `src/utils/mul.rs:4260-4269` | Column-only via `mul_col`, including on ADX CPUs. |
| `knuth_loop_rows` / `knuth_rcp_rows` | `src/utils/div.rs:1173-1280`, `1590` | Both run `K::add` on complemented windows and benefit from faster `addmul_1`. |
| `add_mul_limb` / `sub_mul_limb` | `src/utils/utils.rs:1278-1313` | `rows_dispatch!` gated on `s.len() >= k::base::limb_adx()` (default 10 on x86-64). |
| `mul_add_prim` / `mul_prim2` | `src/utils/mul.rs:36-399` | `mul_add_prim` gates `adx_set_row` at `k::base::prim_adx()` (default 20). `mul_prim2` has x86 ADX asm, a Rust loop over `mul_asm` on AArch64 (`CLAUDE.md` open item). |

### 2.2 Full products, thin products and squares

For nonempty inputs, `mul_buf_rows` asserts the output has at least `l+s−1` limbs, orders
the operands and assigns the first row. Each next row consumes the preceding top word at its
far end. Counting limb accesses in the row bodies gives `l*s` reads of a, `l*(s−1)` reads
of out and `l*s` writes of out, plus short-side reads, top stores and any tail fill. These
are L1 accesses in the best case. They do not imply that many transfers from memory.
A fused k-row pass can replace k trips through the long operand with one, but has to keep
the overlapping carries in registers. For small sizes loop setup, branches and spills can
matter more than bandwidth. One row's first load can straddle the pair the row before it stored.
The second review timed that hand-over on the M1: 1.3 cycles, no stall, so it is not worth
designing around. A pair across a page is (§1.4).

- **Remove copies for short multipliers.** `mul_dyn` and `mul_static` copy the long operand
  into out for `s=1,2`. For two they also append a zero limb and run the in-place primitive
  on `l+1` words. `karatsuba_mul` copies l words and splits a 128-bit return instead.
  Compare a direct out-of-place `set` and `set2` from the input, sharing the in-place
  arithmetic with separate pointers. Preserve the zero multiplier and `p1=0` cases, and
  measure the dispatch cost. The earlier i7-8750H result in [mul.md](mul.md) already
  favored rows from l = 15 and 7 respectively. This is separate from optimizing the
  in-place public primitives. Include both operand orders.
- **Small sizes.** Two kernels split them. A function that knows its size at compile time (§1.2's
  fixed Rust) takes 0.39 to 0.65 of `mul_buf` at 2, 3, 4 and 6 limbs and loses at 8. The four-row
  pass (§3.3) is one routine for every size and takes 0.69 to 0.83 from 4 to 16. Use fixed sizes to
  4, perhaps 6, if the size switch leaves their gain, and the pass above. A multiple of four rows
  needs no remainder rows. Specialize equal lengths first, then common `n × (n−1)` leaves only if
  profiles justify code size. Compare a small dedicated entry before the large register-save frame.
  For very long thin products compare streaming the long side once to processing cache-sized panels
  with s words of overlap. Carry the overlap forward and never reread uninitialized output.
- **Square: double the multiplier, not the sum.** Let `t[i]` be the top bit of `x[i]` and
  `v[i] = (2 x[i] + t[i−1]) mod B`, with `t[−1] = 0`. Then

  ```text
  x² = Σ B^(2i) (x[i]² + t[i−1] x[i])  +  Σ B^i v[i] · (the limbs of x above i, in place)
  ```

  Row i forms `x[i]² + t[i−1] x[i] + out[2i]`, at most `B² − 1`, stores its low word, and passes the
  high word as the carry into an `add` of `v[i]` over the limbs above. No `diag` pass remains. GMP's
  M1 square (`mpn/arm64/applem1/sqr_basecase.asm`) has the idea. Rows of four work the same way: a 4
  × 4 corner of four squares and six products is at most `B⁸ − B⁴`, and its upper four limbs start a
  four-row pass over the rest (Appendix B.2). Timed with rows of four over the last 16 limbs and
  single rows above them, it takes 0.78 to 0.95 of `sqr_buf` from 8 to 28 limbs, level at 6 and 7,
  and 0.79 at 4. Single rows need an `add` with a carry in, which `K::add` has not. For fixed tiny
  sizes compare a symmetric unrolled square too. Doubling a 128-bit product there may need **129**
  bits.

### 2.3 An exact row formulation of the schoolbook middle band

Let `C[k] = Σ a[i] b[j]` over `i+j=k`, without carries. This particular kernel returns the
low n words in out and the next two in a tuple for the integer

```text
floor(C[n−2] / B) + Σ(t=0..n−1) C[n−1+t] B^t
```

Take the correction as zero for n = 1. Row j has **exactly n** terms. This gives a
small experiment with no converted radix, temporary product or new assembly.

```text
(lo, hi) = middle_correction(long, short)
out.fill(0)
out[0] = lo
if n > 1 then out[1] = hi
upper = 0_u128
for j in 0..n
    start = n−1−j
    upper += add_mul_limb(out, long[start..start+n], short[j]) as u128
return (low64(upper), high64(upper))
```

The word at position t receives exactly `long[n−1−j+t]*short[j]`. Each carry leaves at
`B^n`, so all carries add at the **same** weight. Their sum fits because `n*(B−1) < B²`
for a valid slice. This argument does not work for a normal shifted multi-row call.
On x86 hoist feature selection outside the loop. Try initializing by `K::set`, adding the
correction once with carry into upper, and continuing with `K::add`. For two rows, a
shared input limb contributes at two adjacent positions. Peel the unmatched endpoints,
and handle both the low and high boundary explicitly. Benchmark against the simple loop.
Both reviews timed it on the M1: level at 12 limbs, 0.85 at 16 and 0.62 to 0.72 from 20 (§1.4).

**The window trap.** Even a perfectly rounded full product has the wrong pair set. E.g. n = 2,
`long = [0,0,1]` and `short = [0,1]` give a zero band and zero returned words. The full
product is `B³` and the shifted full product contributes 1 in the first overflow word.
At the low edge, n = 3 and `long = [B−1,1,0,0,0]`, `short = [B−1,0,0]` give correction
zero, while the carry from column zero makes the full product reach `B²`. So no kernel that crops a
full product returns these exact limbs.

**The contract doesn't ask for them.** A middle product promises a bound and is compared by value
([mul.md](mul.md), "Middle products"), and `fft_mid_mul_dyn` and `ntt_mid_mul_dyn` crop already.
Strips (§6.1) do it in two steps:

1. Sum all digit columns from one guard limb under the band, limb `n − 2`, to two limbs above it.
   What is left out is under 2^36 units of the guard, so `out` is at most one unit low. This holds
   every carry from below the band. `mid_mul_buf` drops all columns under `n − 2` and was up to 52
   units under the same value in the tests.
2. The full product has pairs at `i + j ≥ 2n − 1` that the band hasn't. Subtract limb column `2n −
   1` (both words) and `2n` (its low word) from the two returned limbs, as `fft_mid_tail` does.

To start a strip on a limb, put 0 to 6 zero limbs under `long`, so that the guard falls on a
multiple of 7 limbs. Timed, this takes 0.79 of `mid_mul_buf` at 20 limbs, 0.55 at 32 and 0.48 at 64
(§1.4, Appendix B.1). Keep the rows as the bit-identical control and for machines without a vector
kernel.

### 2.4 High windows

Use `d = (l+s−1).saturating_sub(out.len())`. For `d=0` use the full path. Otherwise
`hi_mul_buf` starts with zero, runs columns `d−2` when present and `d−1`, then keeps pairs
with `i+j ≥ d`. It returns the top even for an empty window. Preserve both guard carry
words and the `out.len()=1` case of `add_guard_carry`. For `hi_sqr_buf` keep `i<j`, the
square parity and the incoming doubling bit when d is odd. Compare a few column reductions
at the boundary plus row rectangles against the two whole-window implementations.
Distinguish these guards from the guarded top-slice algorithm in [mul.md](mul.md).
High and middle public dispatchers allow bounded error. Reproducing the exact existing
schoolbook value is the simplest way to validate a kernel substitution.

**By strips.** A high window is a middle one without the upper correction. Start at the guard limb
`d − 1`, put on a multiple of 7 limbs as in §2.3, and run the strips to the top. Only the digit
columns under the guard are dropped, so `out` is at most one unit low, the bound the rows and
columns have. It takes 0.81 of `hi_mul_dyn` at 24 limbs, 0.73 at 32, 0.66 at 48 and 0.58 at 96
(§1.4). A high square by strips was not tried.

## 3. AArch64 scalar assembly

### 3.1 What the compiler emits

The release Darwin `mul_buf` saves x19–x28 and the frame/link pair in a 96-byte frame
**once per product**. It computes the quotient and remainder by four outside the additional
row loop. Inside it checks the top index, stores the previous top, moves the arguments,
executes the inline row body and runs a one-word remainder loop. An outer Rust loop still
costs instructions. An inner row does not pay a new function call each time. Compare
pre-slicing the validated span and iterating over top slots, a two-row body and a combined
outer assembly loop. Keep the release length check. Verify bounds and the generated cold
panic edges before considering any unsafe indexing.

### 3.2 New isolated-row results

ns/input limb on the same M1. Baselines copied from `impl Rows for Base`, all six functions
out of line in a separate `rustc -O` driver. Same timing protocol as §1 with
`floor(2_000_000/n)` calls. Repeated add/sub update the same destination. Checked each
candidate and baseline against per-limb widened arithmetic at every length 1–256 over
ten cases per length including random, high bits, all ones into zero, and alternating data.

| n | set 4 | set live C | add 4 | add 8 | sub 1 | sub 4 |
|---:|---:|---:|---:|---:|---:|---:|
| 4 | .425 | .440 | .785 | 1.464 | 1.557 | .790 |
| 8 | .381 | .401 | .606 | .456 | 1.143 | .589 |
| 12 | .333 | .331 | .527 | .560 | .929 | .519 |
| 16 | .357 | .336 | .474 | .382 | .867 | .445 |
| 24 | .343 | .321 | .363 | .357 | .785 | .383 |
| 31 | .344 | .326 | .383 | .434 | .825 | .407 |
| 32 | .342 | .322 | .360 | .348 | .838 | .381 |
| 48 | .366 | .323 | .355 | .338 | .886 | .395 |
| 64 | .345 | .315 | .355 | .346 | .932 | .366 |
| 128 | .346 | .319 | .364 | .342 | 1.019 | .368 |
| 256 | .374 | .319 | .383 | .347 | 1.025 | .380 |
| 512 | .385 | .327 | .399 | .349 | 1.027 | .403 |

**In whole products the 8-wide `add` matters less than this table suggests.** It takes 0.75 to 0.93
of `mul_buf` from 8 to 20 limbs. From 24 it takes 0.92 to 0.98 where four divides the length and
0.98 to 1.01 elsewhere, and over sizes drawn from 24 to 48 it gains nothing (§1.4). `mul_buf` itself
has a period of four: n ≡ 1 mod 4 is its cheapest length, and 49 × 49 takes fewer cycles than 48 ×
48 (cause not found). GMP's M1 loop is four wide and states 1.25 cycles a limb. So take `sub` and
`set` from this table, and `add` only if a caller with long rows shows it.

**Set and in-place multiply-add.** Keep the high half h and the flag C separate across
every block. Start h at the incoming word (zero for set), clear C once with
`adds xzr,xzr,xzr`. Compute `umulh next,a,s` before overwriting a with `mul a,a,s`.
Use `adcs a,a,h` even at the first limb of a block, rename next to h and finish the entire
row with one `adc top,h,xzr`. Use non-flag-setting `sub`, `cbnz`, `cbz`, pointer increments
and pair loads/stores through the tail. The measured 4-wide version used a `mov` for the
rename. Try rotating register names to eliminate it. Only `set` with incoming zero was
timed. With a nonzero seed the initial flag still starts clear. A product high word is at
most `B−2`, so adding the last bit fits. An empty in-place multiply-add returns its seed.
This removes the explicit extra carry operation every four limbs without eight live products.

**Add.** The first chain adds low products to out independently, saving the outgoing bit.
The second chain adds the incoming word and shifted highs, ending in `adc` with the saved
bit. At one cycle per dependent add the explicit recurrence has five steps per four limbs
or nine per eight. Those are models for a long dependent row. Independent iterations of
a benchmark or neighboring rows can overlap. In the 8-wide probe, load one input/output
pair at a time with `ldp`, reuse the two input registers, consume low halves immediately,
keep the eight highs and partial outputs, then store pairs as the second chain completes.
A seven-word scalar remainder explains why 31 merits a 4-word cleanup. Compare post-index
loads with explicit pointer advances. Check the calling convention and saves in the actual
caller. Keep x18 reserved on Apple platforms.

**Subtract.** The two chains below use C as no-borrow. The timed version interleaved the
loads and first chain as in add. The grouped version from the earlier plan shows the math.

```asm
ldp   {a0}, {a1}, [{l}]
ldp   {a2}, {a3}, [{l}, #16]
ldp   {w0}, {w1}, [{o}]
ldp   {w2}, {w3}, [{o}, #16]
umulh {h0}, {a0}, {s}
mul   {a0}, {a0}, {s}
umulh {h1}, {a1}, {s}
mul   {a1}, {a1}, {s}
umulh {h2}, {a2}, {s}
mul   {a2}, {a2}, {s}
umulh {h3}, {a3}, {s}
mul   {a3}, {a3}, {s}
subs  {w0}, {w0}, {a0}      // Independent of the incoming borrow
sbcs  {w1}, {w1}, {a1}
sbcs  {w2}, {w2}, {a2}
sbcs  {w3}, {w3}, {a3}
cinc  {h3}, {h3}, cc        // High product plus first borrow
subs  {w0}, {w0}, {b}       // Second chain starts with incoming borrow
sbcs  {w1}, {w1}, {h0}
sbcs  {w2}, {w2}, {h1}
sbcs  {w3}, {w3}, {h2}
cinc  {b},  {h3}, cc        // Total borrow fits one word
stp   {w0}, {w1}, [{o}]
stp   {w2}, {w3}, [{o}, #16]
```

For a four-word input A, the outgoing borrow is at most
`ceil(((B−1)(B⁴−1) + B−1)/B⁴) = B−1`. The two increments therefore cannot overflow.
Retain a correct 0–3 limb tail. A faster sub helps subtraction callers. Both
`knuth_loop_rows` and `knuth_rcp_rows` complement their windows and call
`knuth_step::<K,true>`, which uses `K::add`. Benchmark those loops separately.

### 3.3 Two-row arithmetic and the remaining kernels

Define a fused operation precisely. For `V = Σ v[r] B^r` of k words, input A of l words
and initialized l-word destination D, write `low_l(D + A*V)` and return the k words
above it. A set variant takes D = 0 without reading it. A default using successive
one-row calls must insert the previous top at the next row's far end before continuing.
One implementation uses `l+k−1` writable words, materializes k−1 high words and returns
the last. Keep the two calling conventions distinct. In the outer loop the next block
starts k words later. It must see all high words of the preceding block, including the
last one. Use only a single-row remainder when one multiplier word remains.

For each `a[j]`, start with rolling `W=0` at j = 0. Compute
`T = W + D[j] + a[j]*V`, emit `T mod B`, and set `W = floor(T/B)`.
Since `T ≤ (B^k−1)+(B−1)+(B−1)(B^k−1) = B^(k+1)−1`, W always fits k words.
For k = 2 the following AArch64 schedule takes **six** carry-related instructions
per input after forming both products. The earlier five-instruction count missed the
last propagation. Below, o starts as D[j], and `hi0:lo0` and `hi1:lo1` are products
with `v0` and `v1`. Read a source before overwriting it on an in-place path.

```asm
adds o,  o,   lo0
adcs t,  hi0, lo1
adc  h,  hi1, xzr
adds o,  o,   c0
adcs c0, t,   c1
adc  c1, h,   xzr
```

Interleave the next pair's `mul` and `umulh` with the current flags. The first three
instructions do not need W. For `mul_prim2` or `set2`, omit the destination read,
start with `lo0` and combine `hi0+lo1` with its carry. Compare this with doing four
inputs together and adding the two incoming carry limbs once per block. Test nonzero
upper return words, an empty slice and in-place aliasing through the public API.
A low-half `madd` drops overflow. Use it only where the high bit is independently
accounted for or the result is intentionally modulo B.

**Four rows.** The same recurrence at k = 4 keeps four limbs of W in registers. One step takes an
input limb `a`, its products `h0:l0` to `h3:l3` with `v0` to `v3`, and `d = D[j]`:

```asm
adds w0, w0, l0
adcs w1, w1, l1
adcs w2, w2, l2
adcs w3, w3, l3
adc  h3, h3, xzr        // h3 <= B - 2
adds w0, w0, d
adcs w1, w1, h0
adcs w2, w2, h1
adcs w3, w3, h2
str  w0, [out]          // w0 leaves, and its register is the next step's top
adc  w0, h3, xzr
```

W moves down by renaming, so a block is four steps and no `mov`. Take the `s mod 4` odd rows first,
as single rows, then whole passes. A pass is 576 bytes.

It is the best scalar product to 16 limbs and the worst from 24 (§1.4), because it costs 1.33 cycles
a limb product on long operands, two rows 1.17 and one row 1.15. The multiplies are not the limit:
their order changes nothing. The step's ten flag operations take 5.4 cycles, where their
dependencies need 3 and three ports 3.3. That fits a core that binds an operation to its port when
it is dispatched and not when it is ready, so two carry chains crossing in the same registers wait
on each other. Expect the same of any fused pass on this core, and judge one only by timing it.

For `mul_col`, try two independent 192-bit sums or a tree. Form pairs with
`adds/adcs/cset`, merge the two 129-bit sums including both carry words, and fold
once per four products. Load b in descending pairs with `ldp` from the lower address
and swap the register roles. Compare the cost of extra registers on short guard columns.
Keep the current `extr`/shift and `adcs` square diagonal as the control. The doubled multiplier
(§2.2) removes that pass from small squares. Above them it is linear, and the strips take over.

## 4. x86-64 scalar assembly

### 4.1 What the compiler emits

In the Darwin release build the generic `mul_buf` saves the frame pointer and five more
registers and reserves 24 bytes **before** reading the cached ADX byte. Its ADX copy
has its own saved registers and 72 bytes of local space. The row loop reloads pointers
and the group count from the frame and has bounds branches outside the assembly.
The four-limb inner block itself keeps its temporaries in registers. First compare splitting
the generic baseline into an out-of-line function so the feature check can tail-call either
backend. Try a small common path ahead of both frames. Inspect spills, code size, and
generated calls on each ABI, especially with forced frame pointers and Windows saves.

The ADX add block executes four each of `mulx`, `adcx`, memory `adox` and store, three
`lea`, one `jrcxz` and a `jmp` for a nonempty trip. Only the jump back is normally
taken. The four operand loads, four destination loads and four stores cost bandwidth,
but a core capable of two loads and one store per cycle need only saturate them at
**one** cycle per product. Do not charge full saturation at two cycles per product.
Instruction count, executed micro-ops, retirement slots and serial latency differ.
Recheck the exact forms on each CPU, including memory operands, branch alignment,
instruction bytes and the loop cache. Treat macro-fusion as optional.

**What these rows should reach.** GMP 6.3.0 states its loops' speeds in their headers, in cycles a
limb product:

| Loop | Haswell | Broadwell | Skylake | Alder Lake P | Zen 1 | Zen 3 |
|---|---:|---:|---:|---:|---:|---:|
| `addmul_1`, ADX | — | 1.67 to 1.74 | 1.63 to 1.71 | 1.29 | — | 1.5 |
| `addmul_1`, `mulx` and `adc` | 2.32 | 2.04 | 1.95 | — | 2 | — |
| `addmul_2`, `mulx` and `adc` | 2.15 | 2.33 | 2.22 | — | — | — |
| `mul_1` | 1.70 | 1.51 | 1.52 | — | 2 | — |

Its Alder Lake loop is ours: four limbs, two `lea`, `jrcxz` and `jmp`. The limit on Skylake is the
four slots a cycle and not a port. Our block is 26 slots, since `mulx` from memory takes two and
`jrcxz` two, so 1.63 a product is its floor. This repository has the confirmation, from the
i7-8750H: `sub_twice` is also 26 slots for four limbs and ran at 1.60 to 1.73. Eight limbs a block
brought it to 1.38 to 1.49 ([tuning_implementation.md](tuning_implementation.md), "`sub_twice` on
the i7"). On the same machine `sub_mul`, the ADX sub row, ran at 2.3.

| ADX row on Skylake | Slots | Floor, cycles a product |
|---|---:|---:|
| `add`, 4 a block (today) | 26 | 1.63 |
| `add`, 8 a block, carry folded, `dec`/`jnz` (§4.2) | 44 | 1.38 |
| `add`, 16 a block | 84 | 1.31 |
| `set`, 4 a block (today) | 22 | 1.38 |
| `set`, 8 a block, `dec`/`jnz` | 35 | 1.09 |

GMP's measured loops sit 3 to 35% over such floors. `mulx` issues once a cycle up to Zen 4 and
Golden Cove, so no scalar kernel goes under 1.0 there.

### 4.2 Four distinct flag contracts

Use Intel operand order below. Start with 4× and change the branch alone, then try 8×.
For positive 64-bit group counts within slice limits, `dec rcx` preserves CF and clears
OF because it cannot decrement the most negative signed value. Test for zero **before**
seeding flags. `test`, `cmp`, `add` and `xor` cannot be inserted across live flags.
Keep the current flag-neutral tails as a control. For a preselected entry choose the
remainder before seeding both flags or fold both into ordinary words before branching.
Remember the short displacement of `jrcxz` when growing a body.

| Routine | State crossing a group | Candidate and reason |
|---|---|---|
| `adx_set_row` including `mul_add_prim_adx` | CF only | `dec rcx` / `jnz loop` directly. Compare a shorter `adc` chain where OF is unused, also on BMI2-only machines. |
| `adx_add_row` | CF for product highs, OF for destination addition | After the last low word, `adox h,zero` into the **fresh** product high word. This clears OF because `h≤B−2`. CF survives. Use `lea` for pointers and `dec` / `jnz`. Keep the folded h as the next high or final high. |
| `adx_sub_row` | Currently CF for products and OF for no-borrow | Swap chain roles throughout. Seed CF=1, OF=0 with `xor zero,zero` then `stc`. Use `adox lo,prev_hi`, `not lo`, `adcx lo,[out]`. Fold product OF into fresh h, preserving no-borrow CF, then `dec` / `jnz`. Finish with `lea tmp,[h+1]` and `cmovc tmp,h` after the final OF fold. |
| `adx_sqr_diag` | CF for adding squares, OF for the bit shifted out on doubling | Keep the current flag-neutral branch as control. To try `dec`, save the last **original** output word before `adox o,o`. After `dec`, `adox saved,saved` restores its top bit to OF without touching CF. Execute on the continuation **and exit** paths, e.g. once between `dec` and `jnz` since ADOX leaves ZF intact. This may lose fusion. |

For sub, `out + !p + CF` implements subtraction with incoming borrow `1−CF`.
At exit the result is `h + 1 − CF`. Preserve the swapped roles in every tail and handle
zero groups. For diag the incoming `bit` seeds CF and OF starts clear. There is no
spare high word into which OF can be folded in the middle of the loop. Test `n=1`,
`bit=1` and both values of the top bit at every block boundary. The last output limb
is unpaired. See the [Intel instruction manual](https://cdrdv2-public.intel.com/874240/325462-090-sdm-vol-1-2abcd-3abcd-4.pdf)
for flag effects. These transformations are candidates for native tests.

The second review ran the add, sub and diag rewrites on a model with separate CF and OF: 60,000
cases at each of five word sizes (2, 3, 4, 8 and 64 bits), zero groups and every block boundary
included. All were right. Two of the open questions are settled by
[uops.info](https://uops.info/table.html). Indexed addressing costs a slot more on Intel for `mulx`
from memory (3 against 2) and for `adox` (2 against 1), so use pointers with displacements. `jrcxz`
is two µops, and a fused `dec`/`jnz` is one. On Skylake and its descendants, the i7-8750H among
them, also keep the closing branch off a 32-byte boundary (the JCC erratum).

### 4.3 Fusing rows

Apply the §3.3 invariant. Load `rdx=a[j]` once and multiply by
register-resident v words. Here is the k = 4 body in symbolic Intel syntax. zero is
a dedicated zero register. Both flags start clear. The next step renames the tuple
to `(w1,w2,w3,w0)` in low-first order.

```asm
mov  rdx, [a]
adox w0, [out]
mulx hi, lo, v0
adcx w0, lo
mov  [out], w0
adox w1, hi
mulx hi, lo, v1
adcx w1, lo
adox w2, hi
mulx hi, lo, v2
adcx w2, lo
adox w3, hi
mulx w0, lo, v3
adcx w3, lo
adox w0, zero
adcx w0, zero
```

The OF chain starts at D[j] and adds shifted highs. CF adds lows. The last high
accepts both bits by the bound on T. Both flags finish clear. Keep them clear
through pointer and positive-counter updates or explicitly reseed them. There are
**five ADCX and five ADOX** including both folds, four multiplies, two loads (one
folded) and one store, before loop control. The earlier throughput estimate omitted
one ADCX. On a machine that sustains two such flag instructions per cycle, these ten
alone require at least five cycles for four products. Check the actual recurrence,
especially the dependency of each `adcx` on the prior `adox` writing the same word.

**Where it can win.** On Skylake four rows have a floor of 1.30 cycles a product, from the slots and
from ports 0 and 6 alike, against 1.38 for single rows of eight. Two rows have 1.55: six flag
operations for two products fill the two ports. So two rows are no first step here either. Try
k = 4 at small sizes only, where it saves row starts and reloads. On Golden Cove its floor is 1.28
against a single row's 1.13.

The sketch uses 15 GPRs including two pointers, a counter and zero. That exhausts
every register except RSP even before Rust and ABI reservations.
Reuse the final high destination, unroll by the rotation period, and compare k = 3,
a memory multiplier and an outer assembly block. Inspect saves and spills in the full
function. Include a write-only first pass and 1–3 word remainders. A k = 4 rolling
state does not fit a middle band unchanged.

### 4.4 Columns and fallback machines

- A low-half carry in a column belongs to the middle word. Carry from the middle
  belongs to the high word. Adding consecutive lows with `adcx` and highs with `adox`
  would give carry the wrong weight. Compare `mulx` plus ordinary `add/adc/adc`,
  a pair-reduction tree, and even/odd 192-bit accumulators. For the last, start one
  with the incoming sum and one with zero. Alternate `adcx e0,lo0` / `adox o0,lo1`,
  then `adcx e1,hi0` / `adox o1,hi1`, then `adcx e2,zero` / `adox o2,zero`.
  The high words count at most a slice length plus incoming carry, so each chain
  clears its flag. Merge once with three-word addition and handle the unmatched term.
  At unit flag latency this is **three serial steps per pair per chain**, already
  1.5 cycles/product for a sustained pair loop. A tree needs a measured merge budget.
  Compare against row bands before investing in long columns.
- On BMI2 without ADX test `mulx` and a single `adc` chain for set, then two
  passes over a register block for add/sub. On generic x86-64 test two and four
  `mul` products staged before summation. `mul` overwrites RDX:RAX and flags.
  Save product halves or materialize the carry before the next multiply. The earlier
  plain-loop pairs (since replaced by `Rows`) were the baseline control. For `diag` compare an explicit
  `add/adc` double followed by square addition against the current Rust, preserving
  both outgoing bits. Inspect compiler output before replacing `plain_set_row`.
- Without ADX the published mark is GMP's on Haswell: two rows with `mulx`, `add` and `adc` at 2.15
  cycles a product, and 1.70 for the first row. The FMA strip's floor there is 0.75, as on Skylake
  (§7), so such machines have the most to gain from it.
- Hoist ISA selection to the whole column loop or band. Rosetta can exercise some
  fallbacks. It cannot decide native Intel or AMD scheduling.

The first review exhaustively evaluated the §4.3 word recurrence with separate CF and OF,
including all V, W, input words and destination words for `(B,k) = (4,2), (4,4), (8,2)`.
The emitted word and next W matched T, and the last high fit in every case.
This is an arithmetic check. Register allocation, real flags and tails still need tests.

## 5. SIMD cost and carry accounting

For radix `R = 2^r` the unsigned lengths are `p = ceil(64l/r)` and `q = ceil(64s/r)`.
Time the following separately and together.

```text
total = selection + unpack + clear + padded products + drains + carry + repack + output handling
useful work fraction = p*q / actual digit products issued
```

Count partial vectors, zero padding and extra recoding digits. For rows with vector width
w and row group k a simple padded implementation executes
`w*ceil(p/w) * k*ceil(q/k)` digit products. Diagonal strips have different waste at
both ends. With l = s = 48 and r = 29, p = q = 106. Padding both to 112 costs about
12% extra. A 30-bit version needs 103 digits, so compare **rounded** work and drains
before paying for a denser radix. If the scalar and vector quadratic coefficients
are a and b and conversion costs `c(l+s)+d`, a first screen is
`(a−b) l s > c(l+s)+d`. For squares count the triangle. A single linear row rarely
amortizes conversion. A fixed short side may never amortize it however long l gets.

Measured on the M1 at 48 × 48 with §6.1's kernel: the strips take 1,878 cycles, unpacking both
operands 132 and packing 158, each timed alone. Conversion is 13% of the product there.

| Method | Work per original 64×64 pair, before rounding | Ideal arithmetic cost under stated issue rate |
|---|---:|---:|
| NEON 28 / 29 / 30 | 5.22 / 4.87 / 4.55 widening MACs | 0.653 / 0.609 / 0.569 cycles at 8 lane MACs/cycle |
| `ummla` on bytes (§6.4) | 64 byte products, 32 an instruction | 0.500 cycles at 4 instructions/cycle |
| AVX2 29 | 4.87 multiplies and as many additions | 1.218 or 0.609 cycles for multiplies alone at 1 or 2 YMM multiplies/cycle |
| Balanced FMA 24 / 25 | 7.11 / 6.55 FMAs | 0.889 / 0.819 cycles at 8 lane FMAs/cycle, half at 16 |
| IFMA 52 | 1.515 digit pairs, two half-products each | 0.757 / 0.379 / 0.189 cycles at 4 / 8 / 16 lane instructions/cycle |
| Split FMA 48 / 51 (§7.3) | 1.78 / 1.57 digit pairs, three FP and two integer vector operations per vector of pairs | 0.667 / 0.591 cycles for FP alone at 8 lane operations/cycle |
| Split FMA 52 (§7.4) | 1.515 digit pairs, four FP and two integer vector operations per vector of pairs | 0.757 cycles for FP alone at 8 lane operations/cycle |

These are conditional lower bounds. A ZMM register holds **eight** 64-bit lanes. Sixteen
lane instructions per cycle would require two such instructions issued every cycle.
For any candidate also bound by loads, stores, dependency latency, shuffles and front-end
bandwidth. Use `ceil(latency × instructions per cycle)` independent destination chains
as a starting estimate. Unrolling into the same destination does not break a dependency.

**On x86 the slots and the loads decide, not the multiplier.** A 16-column AVX2 step (§7.2) is two
loads, a broadcast, four `vpmuludq` and four `vpaddq`. That is eleven slots for 16 digit products,
2.9 cycles with the loop's share on a four-wide core, where its multiplies need two. With a load for
each multiply it would be four loads a step, nearly half of them across a cache line. So lay the
digits out to use every load twice (§§7.1, 7.2). §7 lists the floors by core.

### 5.1 Widening integer products

A fresh unsigned 64-bit lane has room for `floor((2^64−1)/(R−1)²)` full products.
At 28, 29, 30 and 31 bits this is 256, 64, 16 and 4 respectively. At 32 bits it
is one. With an existing value E replace the numerator by `2^64−1−E`. Charge doubled
off-diagonals twice and count any diagonal term. A raw left shift of a near-full lane
can lose bit 64. Keep normalization separate from the multiply bound.

Keep a widened reference finish for the tests: for each coefficient, add its partial sums and
incoming carry in `u128`, emit `value & (R−1)` and pass `value >> r`. Flush the last
carry and pack exactly the logical product length. Test runs of digits equal to `R−1`.

### 5.2 Pack by classes of columns

Column c of a strip has weight `2^(rc)` and at most 64 bits. So columns `ceil(64/r)` apart cannot
overlap. Each such class, its columns side by side, is one long number made with shifts and ORs
alone, and the strip is the sum of its classes: one `adds`/`adcs` (or `adc`) chain for each class
after the first. No digit is normalized and no carry runs from digit to digit.

| Digit bits | Classes | Columns that fill whole limbs | Where a digit starts |
|---:|---:|---|---|
| 28 | 3 | 16 = 7 limbs | bit 0 or 4 of a byte: a byte shuffle, a shift and a mask |
| 29 | 3 | 64 = 29 limbs | any bit |
| 48 | 2 | 4 = 3 limbs | a byte: a shuffle |
| 51 | 2 | 64 = 51 limbs | any bit |
| 52 | 2 | 16 = 13 limbs | bit 0 or 4 of a byte |

The bits past the strip's limbs go into column 0 of the next strip. At 28 bits a column of 256
products is at most `2^64 − 2^37 + 2^8` and that carry at most `2^36 + 2^8`, so the sum fits. Signed
columns (§7.3) first get a bias that cancels between neighbours: `Q·2^r − Q` on every column changes
the total only by a Q that travels in the carry.

This replaces a digit-by-digit finish, whose carry runs through an add and a shift for every digit.
On the M1 it is 1.6 cycles a limb. Write the class numbers out: from a loop over the columns LLVM
made code 98 cycles a strip slower.

## 6. AArch64 NEON and scalable vectors

### 6.1 28-bit digits in output strips (timed)

A strip is 16 consecutive digit columns, k to k + 15, in eight registers. Every digit `b[j]` adds
`a[k−j .. k−j+16] × b[j]` to it: four unaligned loads, then `umlal` and `umlal2` by lane (see the
[Arm Neon intrinsics
reference](https://arm-software.github.io/acle/legacyreleases/advsimd/advsimd-2021Q2.pdf)). Zero
digits on both sides of `a` replace every range check. After the last j the 16 sums are final. They
are packed (§5.2) into 7 limbs, and the registers start the next strip. Appendix B.1 is the whole
kernel, and §1.4 its times.

Why it wins at sizes where the earlier NEON kernel lost (Appendix A):

- **`out` is written once.** Rows, scalar or vector, load and store every column once a row.
- **One sum a column, no drains.** 256 products of 28-bit digits fit 64 bits, so one stream of sums
  serves s ≤ 112 limbs. The listing stops at 98, the size of its buffers.
- **Enough independent sums.** Even and odd j are summed apart: 16 chains, where four `umlal` a
  cycle at a latency of three need 12.
- **Cheap conversion.** Four digits are 14 bytes: `tbl`, `ushl`, `and`. The pack is two carry
  chains.

Four digits of `b` cost 53 instructions for 64 digit products, or 4.3 a limb product where the
scalar rows take about 5.6. At 48 limbs the strips take 1,878 cycles against a floor of 1,568 (112²
digit products at eight a cycle). At both ends of the column range three groups of j reach past `a`,
and the vectors that would hold only zeros are left out (`lo` and `hi` in the listing).

**Squares.** Double one copy of the digits before the loop. They have 29 bits then, but each doubled
product stands for two, so the column bound is the product's. Run the strip over `j < k/2` with the
doubled digits. Then add the products of digits k/2 to k/2 + 15 among themselves, undoubled, from a
copy with zeros below them.

**Long operands.** A strip reads digits k − q + 1 to k + 15 of `a` and no others, so a buffer of q
digits and one panel serves any l. For s from 113 to 224 pack the even and the odd sums apart, or
cut `b`.

### 6.2 29 and 30-bit digits: later, if at all

29 bits need 7% fewer digit products than 28 (4.87 against 5.22 a limb product). In return a lane
holds 64 products and not 256, digits start at any bit, so the unpack needs 8-byte lanes and
variable shifts, and columns fill whole limbs only every 64 (§5.2). Conversion and packing together
are 13% of a 48-limb product at 28 bits, so denser digits can return about 6% at most. Try them
inside the finished 28-bit kernel.

The layout proposed for them keeps two sums. For each digit `b[2j]` update `E[i+2j]` with
`a[i]*b[2j]`. For `b[2j+1]` update `O[i+2j]` with `a[i]*b[2j+1]`. Both streams step by a full
vector. The true sum at k is `E[k]+O[k−1]` with missing terms zero. Splitting b on unpack or using
deinterleaving loads keeps odd shifts out of the multiply loop.

**The headroom is per stream.** There are at most `ceil(q/2)` products per physical
lane for this layout. At 29 bits, `q≤128` covers **s≤58** original words, enough for
all balanced schoolbook sizes in §1.3. At 30 bits, `q≤32` covers only **s≤15**.
At 28 bits, `q≤512` covers **s≤224**. These are arithmetic limits for fresh lanes,
independent of dispatch policy. The two 29-bit streams together can exceed 64 bits.
Merge in `u128` or split first. For a square, prove the bound anew after doubling.

### 6.3 Scheduling: settled and open

Settled on this M1:

- `umlal` issues four a cycle at a latency of three, so it needs 12 chains. Eight chains give 2.7.
- An unaligned `ldr q` costs nothing inside a page. Across one it costs 31 cycles (§1.4).
- Zeroing the sums is eight instructions a strip, so `umull` for first contributions gains nothing.
- Unpacking costs 1.4 cycles a limb of operand.

Open:

1. One strip kernel out of line for all four products and the batch, against a copy in each. The
   product is 2.4 KB of code.
2. The strip in assembly. The compiler's schedule is 20% over the floor.
3. The low halves of v8 to v15 belong to the caller. Price their saves at 20 limbs against a strip
   on 24 registers.
4. Strips of 32 columns with one sum a column. That is 16 chains without the even and odd split and
   half as many packs, with more waste at the ends.
5. Several products in one strip. A sum of T products of equal shape can share the columns and one
   pack while `q·T ≤ 256`, with `umlsl` for negative terms, and an operand used twice is unpacked
   once. That is the batch of [mul.md](mul.md) under its transform floor. Also test one product per
   lane with transposed operands. Include transposition and compare with the current batch
   dispatcher.

### 6.4 Other Arm cores

**The 28-bit strips are for Apple's cores and for those with a slow `umulh`, not for the newer
Neoverse ones.** Floors in cycles a limb product, from the multiplies alone, by [LLVM 21's
scheduling
models](https://github.com/llvm/llvm-project/blob/llvmorg-21.1.0/llvm/lib/Target/AArch64/AArch64SchedNeoverseV2.td)
(the M1's as measured):

| Core | `mul` and `umulh` | `umlal`, 28-bit digits | `ummla`, bytes |
|---|---:|---:|---:|
| Apple M1 | 1.0 | 0.65 | not there |
| Neoverse N1 | 6.0 | 2.61 | not there |
| Neoverse N2 | 1.0 | 2.61 | 1.0 |
| Neoverse V1, V2 | 1.0 | 1.31 | 0.50 |

On N2, V1 and V2 those strips start behind the scalar rows. But `presets/aarch64.toml`, the M1's
tune, serves every AArch64 target, so a strip threshold must not reach it (§9.4).

**`ummla` on bytes is the candidate for those cores.** With FEAT_I8MM (Neoverse N2, V1 and V2,
Apple's M2 and later) one instruction multiplies a 2 × 8 by an 8 × 2 matrix of bytes: 32 products
into four 32-bit sums. Take

```text
n[v]  =  a[8v+1 .. 8v+9],   a[8v+3 .. 8v+11]
m[u]  =  b[8u .. 8u+8],     b[8u+1 .. 8u+9]       each half reversed
m'[u] =  b[8u+4 .. 8u+12],  b[8u+5 .. 8u+13]      each half reversed
```

Then n[v] with m[u] gives the byte columns 8(u+v) + 8 to 8(u+v) + 11, and n[v] with m'[u] the next
four. A strip is 48 columns, or 6 limbs, in twelve registers. A step takes one limb of `b`, with u
from −1: six n and both m, twelve `ummla` and four `ldp`.

- A limb product is two instructions, against 2.6 `umlal`.
- A sum holds 66,051 byte products, so nothing is drained up to 8,256 limbs.
- Each n and m is one load and one `tbl`. No digit is split or masked.
- Four columns make one number under 2^57 (`umull`, `umlal2`, `addp`). The even fours are whole
  limbs and the odd ones sit 32 bits higher, so the pack is one carry chain.

A model of the instruction gave the oracle's result on 16,572 products. The M1 hasn't the extension,
so nothing was timed, and the models don't cover Apple's rate for it.

The strips gain more on the M1's efficiency cores than on its fast ones (§1.4).
[s2n-bignum](https://github.com/jargh/s2n-bignum) keeps separate Arm routines for slow and fast 64-bit
multipliers, for the reason in the table. At the same lane issue rate integer digits
need less work than doubles: §7.3's split costs 1.11 cycles a limb product in two-lane registers on
the M1, against 0.65. Keep FP64 as a control on cores with different integer/FP
ratios. Measure independent and dependent `mul`, `umulh`, `adcs`, `umlal`, `ummla` and
`fmla` and the full loops separately on efficiency and performance cores, A72,
A76/N1 and N2/V2. The earlier 1.8× N1 prediction and 8–12 limb crossover need
native data. Do not group all Apple or Neoverse implementations under one schedule.

For SVE2, `umlalb` and `umlalt` select bottom/top subelements within each widened element, so they
take §7.2's layout: one load serves the even and the odd columns. On N2 and V2 they have the pipes
of the NEON forms, so the floors above hold for them. Handle variable vector lengths and predicated
loads, zeroing inactive source lanes for unpredicated arithmetic. [Neoverse
V1](https://developer.arm.com/community/arm-community-blogs/b/architectures-and-processors-blog/posts/neoverse-v1-platform-a-new-performance-tier-for-arm)
is an SVE target. Keep the SVE2 experiment for capable targets such as [Neoverse
V2](https://developer.arm.com/community/arm-community-blogs/b/servers-and-cloud-computing-blog/posts/arm-neoverse-v2-platform-best-in-class-cloud-and-ai-ml-performance).
For SVE2 and `ummla` alike use compile-time gating first when a portable core-only runtime probe is
unavailable. Newer Apple cores offer SME2, whose `umopa` forms outer products. Nothing here was
tried on it.

## 7. x86 vector candidates

Floors first, in cycles a limb product, from slots, ports and loads as
[uops.info](https://uops.info/table.html) counts them. A load across a cache line counts twice.
Conversion, packing and the strip's ends come on top, and GMP's loops run 3 to 35% over such floors
(§4.1). The table ranks candidates. It does not predict times.

| Kernel | Haswell, Broadwell | Skylake to Coffee Lake | Zen 3, Zen 4, YMM | Golden Cove, YMM | Two 512-bit multiply ports |
|---|---:|---:|---:|---:|---:|
| ADX `add` row, 4 limbs a block (today) | 1.63 | 1.63 | — | 1.25 | — |
| ADX `add` row, 8 limbs a block (§4.2) | 1.38 | 1.38 | — | 1.13 | — |
| AVX2 or AVX-512F strip, 28-bit integers (§7.2) | 1.31 | 0.94 | 0.65 | 0.87 | 0.65 |
| **FMA strip, 48-bit digits (§7.3)** | **0.75** | **0.75** | **0.56** | **0.74** | 0.56 |
| FMA strip, 51-bit digits (§7.3) | 0.66 | 0.66 | 0.49 | 0.66 | 0.49 |
| IFMA strip, 52-bit digits (§7.1) | — | — | 0.38 (Zen 4) | — | **0.19** |

Haswell has no ADX, so the two row figures are Broadwell's. On every x86 core with FMA and without
IFMA the FMA strip has the lowest floor, and the i7-8750H is such a core. The AVX2 strip has §6.1's
digits, columns and pack, which makes it the x86 partner of the NEON kernel under the rule that no
kernel belongs to one architecture. It is also the choice where floating point is unwelcome.

### 7.1 IFMA, with both AVX-512 and AVX encodings

Set `R=2^52`. For a digit product `P`, `vpmadd52luq` adds `P mod R` to L[k]
and `vpmadd52huq` adds `floor(P/R)` to H[k], where `k=i+j`. The actual coefficient
is `L[k]+H[k−1]`. Both instructions accumulate in 64 bits and ignore input bits above
bit 51. The high result is a shift by 52. See the
[low-half instruction](https://www.felixcloutier.com/x86/vpmadd52luq) and
[Rust IFMA intrinsics](https://doc.rust-lang.org/src/core/stdarch/crates/core_arch/src/x86/avx512ifma.rs.html).

**Correct the accumulation limit.** A separate fresh L or H lane can hold 4096
contributions. A merged sum plus carry needs a different bound. If at most t pairs
land in any digit column, L ≤ `t(R−1)`, H ≤ `t(R−2)` and incoming carry ≤ `2t`
by induction from zero. The total is at most `t(2R−1)`, which fits a `u64` for
**t ≤ 2048** (1664 original short limbs). For up to 4096 pairs keep separate sums
and widen **before** merging, or drain. Count weighted square terms, partial sums,
incoming offsets and any reuse. Most leaves are far below those limits.

**Strip kernel: one load for both halves.** The high half of `a[i]*b[j]` belongs to column `i+j+1`,
so a load of `a[x .. x+w]` serves `vpmadd52luq` with `b[k−x]` and `vpmadd52huq` with `b[k−1−x]`, and
both results are for columns k to k + w − 1. The halves then add with no shift, no lane crosses from
one group of columns to the next, and each load does two multiplies. That matters: a 64-byte load at
8-byte steps crosses a line seven times in eight, and with a load for each half the loads are the
limit on a core with two multiplies a cycle (a floor of 0.36 against 0.19). Zero digits on both
sides of `a` and one under `b` replace the range checks. A strip of 16 columns is 13 limbs and packs
in two classes (§5.2). A scalar model of the two instructions gave the oracle's result on 28,272
products.

- At a latency of four and two multiplies a cycle a strip needs eight independent sums. In ZMM with
  16 columns that is the two halves apart, each for even and for odd j, added at the end. A core
  with one multiply a cycle needs four.
- A broadcast from memory inside both multiplies is two memory operands. Compare a hoisted one. VEX
  YMM has 16 registers, EVEX 32.
- The digits need no mask, as the instructions ignore bits 52 and up. For the same reason a
  **square** cannot double its digits. Double the sums of the part with `j < k/2` (then t ≤ 1024),
  and add the products of digits from k/2 on undoubled, as in §6.1.
- Unpack 13 words to 16 digits. Compare scalar extraction, two-word shifts and
  permutes, and optional `vpermb` plus variable shifts. VBMI is separately gated.
- Compare a pack in vectors. Through general registers it costs about a cycle a limb of output, half
  the strips' own time at 20 limbs (estimated). Build the two class numbers (§5.2) with variable
  shifts and permutes, and add them eight limbs at a time with a carry in the masks: `g` marks the
  lanes that overflowed, `p` those that are all ones, `c = (2g | cin) + p`, and every lane set in
  `c ^ p` gets one more. Bit 8 of `c` is the carry out. Right in 400,000 cases of a model.
- Compare VEX YMM, EVEX YMM and EVEX ZMM where available, including time in scalar
  code immediately after a vector burst, sustained throughput and mixed threads.
  CPUID support does not predict frequency, power limits or throughput.

### 7.2 AVX2 integer and AVX-512 without IFMA

**Put 28-bit digits in dwords and use every load twice.** `vpmuludq` multiplies the even dwords. So
a load of `a[x .. x+8]` times `b[k−x]` gives even columns of the strip, and the same load times
`b[k+1−x]` gives odd ones. A step over 16 columns is two loads, one broadcast (the odd columns'
digit is the next step's even one), four `vpmuludq` and four `vpaddq`. Unpack with `vpshufb`,
`vpsrlvd` and `vpand`, and pack the same 16 columns into 7 limbs as §6.1 does. Exact on 28,272
products under Rosetta (Appendix B.3).

- `vpaddq` has a latency of one, so the strip's four sums suffice. More sums buy nothing.
- On Skylake the slots are the limit, on Haswell and Broadwell the one multiply a cycle. See
  [uops.info's register-form measurements](https://uops.info/html-instr/VPMULUDQ_YMM_YMM_YMM.html):
  1.00 cycles on Broadwell and 0.50 on Skylake, Ice Lake, Alder Lake P and Zen 3.
- One zero-extended digit per qword needs a load for every multiply and loses half of each.
- Test ZMM `vpmuludq` on AVX-512F without IFMA, including narrower variants when VL
  is available. A low-only 64-bit multiply loses half the product and cannot replace a widening one.
- For an alternative without global radix conversion, split a 64-bit limb into two
  32-bit halves, form four partial products and reconstruct with explicit carry bits.
  This is mainly a control for short strips and batches. Each full-width partial can nearly fill a
  qword, so no lazy sum of two such products is safe.

### 7.3 FMA, a split product in five operations

Take digits of r ≤ 51 bits held as doubles, and the constants `C = 2^(52+r)`, `D = 3·2^51` and
`K = C + D`, all exact:

```text
h = fma(a, b, C)          # a*b to a multiple of 2^r, on top of C
l = fma(a, b, K − h)      # the rest, exactly, on top of D
H += bits(h)              # integer additions of the raw bit patterns
L += bits(l)
```

`h` lies in `[C, 2C)`, where doubles are `2^r` apart. So `bits(h) − bits(C)` counts units of `2^r`,
and belongs to column i + j + 1. `K − h` is a multiple of `2^r` no larger than `2^(2r)`, so it is
exact. What is left of the product is under `2^r` in size, so `l` lies in `[2^52, 2^53)`, where
doubles are one apart, and `bits(l) − bits(D)` is that rest with its sign. The biases come off once
a strip, as the step count times `bits(C)` and `bits(D)` modulo 2^64. The method is Emmart, Zheng
and Weems' ([ARITH 2018](https://zhengfangyu.github.io/assets/papers/ARITH2018-DPF.pdf)). One bit
less than their 52 makes K a double and leaves room for the rest's sign.

**Start with r = 48.** It needs 13% more digit products than 51 (1.78 a limb product against 1.57)
and makes both conversions trivial. A digit is six whole bytes, so one `vpshufb` unpacks four of
them, and an OR with the bits of `2^52` and a subtraction make them doubles. Eight columns are
exactly 6 limbs and pack in two classes with one carry chain. 51 bits have 29's trouble: whole limbs
only every 64 digits.

**Checked.** The split is exact on 300,144 pairs at each of 48, 50 and 51 bits with real fused
operations. On formats of 5 to 10 bits it is exact for every pair of digits under **all four
rounding modes**. The whole product, at 48 and at 51 bits, equals the oracle on 28,272 operand pairs
with real AVX2 and FMA encodings under Rosetta. Appendix B.4 is the 48-bit one.

**Headroom.** At 48 bits a low is at most `2^47` in size and a high at most `2^48`. With the
listing's bias a column takes up to 16,383 digit products, far past any leaf.

**Squares** can double one copy of the digits, as in §6.1. A 49-bit digit times a 48-bit one is far
below C.

**Floating environment.** BigBits computes in doubles already: its FFT assumes the default MXCSR, in
the static family too. This kernel asks for less. It is right in every rounding mode, so it needs no
guard, and it forms no denormal, infinity or NaN. It can set the sticky inexact flag, and an
unmasked inexact exception would trap. Rust assumes [default control
flags](https://doc.rust-lang.org/core/arch/x86_64/fn._mm_setcsr.html) in any case.

**AVX-512F without IFMA** (Skylake-X, Cascade Lake) can have 52 bits. A ZMM instruction carries its
own rounding mode (`{rz-sae}`), so MXCSR stays as it is. Rounded toward zero, with `C = 2^104` and
`D = 2^52`, the same five operations are exact, as in the paper: for every pair in formats of 5 to
11 bits and for 200,144 pairs of 52-bit digits. Nothing is negative, so the pack needs no bias, and
16 columns are 13 limbs. The floor on two ports is 0.47, against 0.49 at 51 bits and 0.56 at 48.

**A step of eight columns** is two loads, a broadcast, four FMAs, two subtractions and four
`vpaddq`. With four-cycle FMAs the sums are no bottleneck: only the integer additions carry from
step to step.

### 7.4 The FMA forms this replaces

**Balanced 25-bit integers (the first review's B1).** Recode the digits to magnitude at most `R/2`,
sum with `vfmadd231pd` while every prefix stays within `2^53`, then drain to integers.

| r | Largest absolute product | Terms per zero sum at ≤ 2^53 | Terms at ≤ 2^51 |
|---:|---:|---:|---:|
| 25 | 2^48 | 32 | 8 |
| 24 | 2^46 | 128 | 32 |

The bounds are right, but the form is dominated. It needs 6.55 digit products a limb product and a
load for every four of them, which is a floor of 1.33 cycles on Skylake from the loads alone. A
drain every 32 terms and the recoding come on top. A drain needs packed 64-bit conversion
(AVX-512DQ) or, for `|x|≤2^51`, `bits(3·2^51 + x) − bits(3·2^51)`.
[VCVTTPD2DQ](https://doc.rust-lang.org/core/arch/x86_64/fn._mm256_cvttpd_epi32.html) returns 32 bits
and cannot do it.

**Split 52-bit products in six operations (its B2).** The original plan's bias `C=3·2^103` is wrong:
at `a=b=R−1` the biased product crosses `2R²`, where the spacing doubles, and the result is **2^102
too low**. Both reviews reproduced it. The first review's form is right under round-to-nearest, with
`C=2^104`, `D=3·2^51` and digits in `[0,R)`:

```text
h = fma(a, b, C)
u = h − C
e = fma(a, b, −u)
z = e + D
high = bits(h) − bits(C)
low  = bits(z) − bits(D)       # signed bit-pattern difference
product = high*R + low
```

It was exact on 300,144 pairs here as on a million there. It costs one operation more than §7.3 for
1.515 digit products against 1.57 (a floor of 0.76 on Skylake against 0.66), and in the small
formats it fails under the three other rounding modes. Keep it only as a control.

## 8. Longer-term experiments

- **Strips as Karatsuba's leaves, then one radix through it.** The first step is free: `mul_buf`'s
  leaves become strips, and the cutoff moves (§1.4). After that, sharing digits between a node and
  its children can save at most the leaves' conversion, 13% at 48 limbs.
  Split at a digit boundary or explicitly account for cross-digit
  shifts. Normalize sums before IFMA, which ignores bit 52, and before using a bound
  derived for smaller digits. Use signed headroom for cross-term subtraction,
  recompute scratch and compare one and two levels. Spare accumulator bits do not
  automatically permit unnormalized multiplier inputs.
- **Concurrent integer and vector work.** On the M1 the room is small. A strip decodes 4.3
  instructions a limb product, the scalar rows about 5.6, and the core eight a cycle, so a perfect
  mix gains at most 16% over strips alone (derived). On Skylake it gains nothing, since the ADX rows
  and the FMA strips each fill the four slots a cycle. Partition b at an original limb boundary h.
  Compute `a*b_low + B^h*(a*b_high)`. Interleave independent scalar and vector steps within one
  scheduled loop, try several splits around the measured isolated rate ratio, keep outputs disjoint
  and include the shifted addition and final carry. Compare with vector-only and scalar-only. Two
  large sequential functions provide little sustained overlap. Re-measure on Zen and Intel
  independently.
- **Reuse.** Where a divisor or multiplier is invariant, time reusing its converted
  digits or broadcasts. In Knuth each quotient depends on the latest window and
  subtraction correction. Accounting for that conversion and serial dependency is
  necessary even with a cached divisor. Keep this behind the scalar row work.
- **Memory and size.** Sweep hot and rotating buffers and relevant alignments.
  Measure L1 misses before adding prefetch. The next row typically rereads out,
  which makes streaming stores a poor default. Only consider cache blocking when
  the actual leaf or rectangular workload exceeds cache. Avoid per-row dispatch,
  thread startup and data-dependent zero checks in dense loops unless sparsity
  measurements justify a separate path.

Considered and set aside, with the reason:

- *One multiply for each pair of digits* (Karatsuba inside the strip): it trades a multiply for
  three additions, and NEON adds no faster than it multiplies.
- *Full 32-bit digits with `uadalp`:* a product fills its lane, so every product needs its own
  widening add. That is two instructions where 28-bit digits need one.
- *`madd` for the low halves in scalar rows:* it drops the carry out.
- *16-bit multiply-adds, `vpdpwssd` (VNNI) or `vpmaddwd`:* two products a 32-bit lane, added in the
  same instruction. But 13-bit digits need 24 products a limb product and fill a lane in 32 steps,
  and the floor on Golden Cove is 0.76, where FMA at 48 bits has 0.74. Only on Cascade Lake, with
  two 512-bit ports and no IFMA, could it be lower than FMA (0.38 to 0.56).
- *Apple's AMX unit:* undocumented and reachable only through Accelerate.
- *APX's sixteen more registers* on coming Intel cores: they would free §4.3's four rows from their
  spills. Nothing to test on yet.

## 9. Integration and tuning

### 9.1 Keep the shared path small

Keep shared row operations in `src/utils/utils.rs` and `Rows` in `src/utils/mod.rs`.
Product-only helpers belong beside their callers in `mul.rs`. Preserve the one-way
dependency and the repository's paired AArch64/x86 assembly rule. Close the existing
`mul_prim2` gap first. Keep `set/add/sub/diag` available for independent clients.
Add a shared multi-row method with a documented initialized span and portable default
only if callers benefit. An operation-level dispatcher can select a tiny specialization,
a row backend or a vector engine once. There is no need to make every vector width
a `Rows` implementation or duplicate division across every ISA.

Static code stays on `core`, one thread, with no `DynScratch`, allocation, rayon or
`cfg(feature = "std")` inside it. Dynamic-only items remain individually gated.
Keep existing fallback platforms, x86 SSE2 requirement and feature boundaries.
Production thresholds belong in `src/tuning/schema.rs` and generated accessors.
Arithmetic bounds and capacity checks must remain true under **every** knob value.

### 9.2 Safe feature selection

The existing `adx_available` needs only BMI2 and ADX. Preserve its cheap path for
linear callers. For vectors consider a cached `AtomicU32` feature mask with a separate
initialized bit, compile-time fast paths, and a cold detector usable without `std`.
Cache features only when valid on every core on which the thread can run.
Skip runtime CPUID under SGX. Check maximum basic leaf before reading 1 or 7, and
`CPUID(7,0).EAX ≥ 1` before subleaf 1. Check XSAVE, OSXSAVE and AVX (leaf 1 ECX
bits 26–28) before `XGETBV(0)`. Require `(XCR0 & 0x6)==0x6` for YMM and
`(XCR0 & 0xe6)==0xe6` for AVX-512 including EVEX YMM. Fall back conservatively
where platform handling differs. Cross-check [Rust's detector](https://doc.rust-lang.org/src/std_detect/detect/os/x86.rs.html)
and the [Rust target-feature implications](https://doc.rust-lang.org/reference/attributes/codegen.html).
Test the full feature closure actually enabled by the compiler, including prior SIMD
levels and, for Rust `avx512f`, AVX2, FMA and F16C.

| Path | Hardware bits in addition to prerequisites |
|---|---|
| Scalar BMI2 / ADX | Leaf 7.0 EBX 8 / 19. The current ADX backend needs both. |
| AVX2 integer / FMA | Leaf 7.0 EBX 5 / leaf 1 ECX 12 for FMA. F16C is ECX 29. |
| VEX YMM `avxifma` | AVX2 and leaf 7.1 EAX 23. No ZMM state required. |
| EVEX ZMM IFMA | Leaf 7.0 EBX 16 (F) and 21 (IFMA). |
| EVEX YMM IFMA | Same plus leaf 7.0 EBX 31 (VL). |
| Optional conversion helpers | DQ is leaf 7.0 EBX 17, BW is EBX 30, VBMI is ECX 1. Check whichever the chosen helper and its implied features require. |

A `#![no_std]` object probe compiled for `x86_64-apple-darwin` with Rust 1.95.0
produced `c4 e2 f5 b4 01` for `_mm256_madd52lo_avx_epu64`, `62 f2 f5 28 b4 01`
for `_mm256_madd52lo_epu64` and `62 f2 f5 48 b4 01` for `_mm512_madd52lo_epu64`.
This confirms distinct VEX and EVEX encodings. Inspect the whole function, especially
tails and packing, for accidental higher requirements and `vzeroupper` at transitions.
Compare detected capabilities to `std::is_x86_feature_detected!` under tests, extending
`test_adx_is_found_as_std_finds_it`. Unit-test missing bits and OS state with synthetic
register values without executing unsupported instructions. On AArch64 select NEON
when guaranteed by the target or a valid capability check. Keep scalar fallback for
targets without that guarantee. Do not introduce libc into static code for SVE detection.

### 9.3 Size scratch before selecting SIMD

The schoolbook entries take slices without a scratch parameter. For p and q reduced
digits, the following counts exclude alignment, padding, final carry slots, temporaries
and the caller's buffers.

**Strips need no column sums in memory**, since those stay in registers. What remains is the digits
and their zero margins. For operands to 98 limbs:

| Strips | Digits | Stack, full product |
|---|---|---:|
| NEON or AVX2, 28 bits | dwords | 2,240 bytes |
| FMA, 48 bits | doubles | 2,416 bytes |

The middle product's listing takes 5,640 bytes, as it copies `long` under its zero limbs and unpacks
twice the length. Reading the first digits from a short padded copy would save 1.6 KB of that. A
long operand needs a panel and not all its digits (§6.1). The layouts below keep every column in
memory.

| Layout | Inputs | Additional full sums | Total at l=s=256 |
|---|---:|---:|---:|
| IFMA 52, qword digits, separate L/H | `8(p+q)` | `16(p+q)` | 15,168 bytes |
| NEON 29, dword digits, separate E/O | `4(p+q)` | `16(p+q)` | 22,600 bytes |

The former 5 KB estimate covered only IFMA inputs. Stream completed strips through a
bounded carry/pack buffer, or cap the entire shape and fall back. Chunking only the
long side still leaves storage proportional to s. For long thin shapes bound both
tile dimensions and the live overlap. Check digit lengths with overflow-safe arithmetic
before computing offsets, including padding. Keep large arrays in an out-of-line
helper entered only after the gate. Inspect the largest stack frame and cumulative
static depth in debug and optimized builds, including `exp_static` and `ln_static`.
With `MaybeUninit` initialize every lane read before forming a reference to initialized
data. A masked arithmetic operation cannot legalize an earlier invalid load.
See [scratch.md](scratch.md) and [parallel.md](parallel.md).

### 9.4 Sweep order

1. Measure tiny sizes, the short-side 1 and 2 paths, `base.prim_adx` and `base.limb_adx` (existing,
   defaults 20 and 10 on x86). For new base knobs bump the current version 4 when the schema
   actually changes. Candidate knobs include `base.mid_row_min`, `base.four_row_max`,
   `base.simd_mul_min_s`, `base.simd_sqr_min`, `base.simd_mid_min`, `base.simd_hi_min` and
   `base.ifma_zmm_min_s`. On the M1 start their sweeps at 16 limbs for the four-row pass, 20 to 24
   for a balanced NEON product and 12 under an operand twice as long, 28 for a square (the doubled
   scalar one under it) and 20 for middle and high products. Include a disabled choice, and make it
   the schema's default: `presets/aarch64.toml` serves every AArch64 target, and on newer Neoverse
   cores the strips should lose (§6.4). One way is to keep the M1's tune in
   `presets/aarch64-macos.toml`, which `build.rs` then reads in its place. Add shape classes only if
   a single threshold leaves material losses on held-out sizes.
2. Rebuild `mul.kara`, `karatsuba_sqr`, `hi_mul_row`, `hi_sqr_row`, partial-product
   sweeps and the dynamic/static middle floors. Validate the same table in recursive
   dispatch and scratch calculations. Measure neighboring Toom and transform choices. A strip leaf
   moves all of them: the balanced Karatsuba cutoff to an estimated 80 to 96 limbs (§1.4), and the
   middle floor and the high products' partial cutoffs up.
3. Follow schema dependencies through `mul_pick`, `mul_static_pick`, `mid_pick`,
   `mid_static_pick`, `bnm1_pick`, batch, `div` and `div_pick` and affected callers.
   Check [tuning_system.md](tuning_system.md) and [nn_dispatch.md](nn_dispatch.md).
   Record target, enabled features, resolved preset versions and dropped sections.
   Do not write a preset based on forced kernel timing alone.

## 10. Implementation and verification plan

| Phase | Deliverable | Decision |
|---|---|---|
| 0 | Reproducible `benches/schoolbook_profile.rs` modeled on `toom3_profile.rs`, with placed buffers and drawn sizes | Repeat §1.4's tables, and the checks against an independent oracle. |
| 1 | NEON strips: full products, then high and middle windows, then squares. The AVX2 strip as their x86 partner, gated off until it is timed. | Keep each where it beats the selected algorithm in its public caller. |
| 2 | Four-row pass to 16 limbs and the doubled-multiplier square, with fixed sizes under them. §4.3's four rows as the x86 partner. | Compare over drawn sizes, not at multiples of four. |
| 3 | x86 rows at eight limbs a block with `dec`/`jnz`. ARM `sub` by four and `set` with a live carry, `mul_prim2`, copy-free thin products, middle rows. | Keep improvements that survive the corresponding public caller and short tails. |
| 4 | On the i7: 48-bit FMA strips against AVX2 strips and the new rows | Include conversions, feature lookup and scratch. Require an end-to-end win in a reachable range. |
| 5 | IFMA, `ummla`, SVE2, batches in one strip, shared digits under Karatsuba, hybrid work | Proceed only with the hardware, or if the corresponding bottleneck was observed. |
| 6 | The sweeps and networks of §9.4 | The user's word, as for every retune. |

### Benchmark matrix

- **Draw sizes and operands at random as well as fixing them.** A kernel that wins at 24, 32 and 48
  can win nothing between (§1.4).
- **Place every buffer.** Fix its offset in a page, and time one case with a page boundary inside
  `out` and one with it inside the operand. A bad placement costs up to 2.6 times at 20 × 20 and
  looks like noise.
- Time the efficiency cores apart (background priority on macOS). Time unpack, strips and pack
  apart.
- Compare with `mul_dyn`, `sqr_dyn`, `hi_mul_dyn` and `mid_mul_dyn`, not with the forced kernels
  alone.
- Time `set`, in-place `mul_add_prim`, add, sub, diag, `mul_prim2` and `mul_col`.
  For lengths 1–40 cover every remainder, then 48, 64, 96, 128, 256, 512 and
  neighbors. Include zero groups, every tail and both fixed and mixed lengths.
- Force full, square, middle and high (0, 1, 2, 50%, 90%, full and wider output
  where legal). Sweep balanced shapes through 128, near-equal sizes, and
  `(64,4/8/16)`, `(256,8/32)`, `(1024,16)` and short sides 1, 2 and 3.
  Measure `div_buf_body` with normalized divisors of 8, 16, 32 and 64 and equally
  long quotients. Include Karatsuba, Toom, division and static callers.
- Provide `check`, `time [FILTER]` and `loop CASE SECONDS` modes for correctness,
  sampling and profiling. Keep forced cutoffs, probes and wrappers in `benches/`.
  Use paired alternating runs, cold and warm data, offsets of 0–7 limbs, page ends,
  and first-call versus cached detection. Report median, spread, bytes of code,
  frame size, compiler and exact CPU. Pin a core where supported, separate core
  types and monitor sustained frequency. Use hardware cycles when available.
  On x86 compare baseline, BMI2-only, ADX, AVX2 with and without FMA, AVX-512F,
  IFMA with and without VL, and VEX IFMA on supporting silicon. Include Intel and
  AMD systems. On Arm repeat on Apple and server cores when available.
- Use `tuning_bias --compare` and `--hash` for end-to-end checks. Compare exact
  operation digests, and evaluate approximate operations by the documented bounds.
  Profile branch misses, load/store stalls, spills, instruction throughput and cache
  effects where counters are accessible. Reject a change whose only gain is within
  run-to-run variation or a size routed to another backend.

### Correctness gates

- Use a standalone widened row oracle with explicit carries. Several helpers in
  `src/tests/test_mul.rs` use `mul_buf` or `mid_mul_buf` themselves. Avoid circular
  tests. For windows independently sum selected 128-bit products into a multiword
  accumulator and include only the documented guard columns. Test squares both
  against this independent multiplication and the existing triangular path.
- Check empties (full schoolbook returns zero and leaves out unchanged), leading zeros,
  all zero, all maximum, MSB only, alternating, single nonzero digits at each boundary,
  carry/borrow ripples, `structured_vec` and deterministic random pairs. Verify
  `l+s−1` plus return, full, wider garbage-filled outputs with zero tail and
  undersized rejection. Guard both ends with canaries. Exercise in-place primitives
  using legal mutable slices or the documented raw-pointer contract. Never create
  overlapping Rust `&[u64]` and `&mut [u64]` for a `Rows` method.
- Cover all radix periods and the lengths just before, at and beyond each accumulator,
  recoding, padding, drain and scratch cap. Include 29-bit parity at 58/59, 30-bit
  at 15/16, IFMA at 2048/2049 and 4096/4097 digit contributions via synthetic columns,
  FMA half ties and cancellation. Force the safe fallback above caps. Test swapped
  flags and the square's odd-window bit. Deliberately drop a carry, shift a high half
  and skip a tail in temporary test variants to check fault detection.
- For strips test 112 and 113 limbs (a full 28-bit column), both sides of every buffer's size,
  output lengths of every residue mod 7 (28 bits) and mod 6 (48), and window starts of every residue
  too. Middle and high products are checked by value: never above the true one, and at most one unit
  of `out[0]` below.
- Keep static stack fill and no-pool tests, exact dynamic/static parity and random
  knob tests. Verify the assembly under register pressure with and without frame
  pointers. Reinspect paths after LTO. The first review generated assembly with the first
  two commands below. The remaining commands are for implementation changes.

```sh
cargo rustc --locked --release --lib -- --emit=asm,link
cargo rustc --locked --release --lib --target x86_64-apple-darwin -- --emit=asm,link
cargo fmt --check
cargo test --lib
cargo test --lib --features tune
scripts/no_std.sh
scripts/no_std.sh --release
cargo test --test static_no_pool
cargo test --target x86_64-apple-darwin --lib
ROSETTA_ADVERTISE_AVX=1 cargo test --target x86_64-apple-darwin --lib
```

Update `CLAUDE.md`, [mul.md](mul.md), [tests.md](tests.md) and
[tuning_implementation.md](tuning_implementation.md) as changes land.

## 11. The second review, claim by claim

The first review's arithmetic holds: every bound and flag argument that was checked again came out
as stated. The disagreements are about **order** (what to build first) and about **what a SIMD
kernel may return**. Output strips were its idea too: for IFMA it made them the kernel, for NEON it
listed them last among five comparisons. A claim's section number is the first review's, which
differs from this version's only within §§6 and 7.

**Disagree**

| Claim of the first review | Finding |
|---|---|
| Start multi-row work with two rows (§§1, 4.3, 10) | On the M1 two rows lead only at 14 and 18 limbs, by 1 to 2%. Four rows win to 16 limbs and single rows above. On Skylake two rows have a floor of 1.55 cycles a product, against 1.38 for single rows of eight and 1.30 for four rows. |
| A SIMD kernel may not crop to a window, so only interior rectangles can use one (§2.3) | Right for the exact limbs of `mid_mul_buf`, and both counterexamples are correct. But the contract is a bound, and the FFT and NTT middle products crop already. Cropped strips take 0.45 to 0.63 from 24 limbs and lie closer to the true value. |
| 29-bit NEON with two sums is the first SIMD experiment (§§1, 6.1) | 28 bits with one sum, in output strips (its last NEON comparison, and the one that wins). Denser digits can return 6% at most and cost a 64-digit period. |
| FMA as 25-bit integers first, split products only after checking FP constraints (§§7.3, 10) | The other way round. Loads bound the 25-bit form at 1.33 cycles. The split form with 48 or 51-bit digits is bounded at 0.75 or 0.66 and is right in every rounding mode, which removes the reason to wait. |
| Keep `diag` for doubling and squares (§2.2) | Not for small squares. Doubling the multiplier removes the pass and takes 0.78 to 0.95 of the time from 8 to 28 limbs. |

**Improve**

| Claim | Improvement |
|---|---|
| Separate IFMA sums for low and high halves, with the highs shifted by one lane at the end (§7.1) | Load `a` once for both halves with neighbouring digits of `b`. The halves then belong to the same columns. The floor with two multiply ports falls from 0.36 to 0.19. |
| AVX2 with one digit per qword and several independent sums (§7.2) | Digits in dwords, every load used for the even and the odd columns. Four sums are enough, since `vpaddq` takes one cycle. |
| Normalize serially first, a vector carry prefix later (§§5.1, 7.1) | No digit needs normalizing. Columns `ceil(64/r)` apart cannot overlap, so the pack is one or two carry chains over whole limbs (§5.2). A vector carry is worth comparing on IFMA alone (§7.1). |
| SVE2's `umlalb` and `umlalt` for newer Arm servers (§6.3) | They have the pipes of NEON's `umlal`, so on Neoverse N2 and V2 they start behind the scalar rows. `ummla` on bytes has a floor of 0.50 on V1 and V2, where the scalar multiplies need 1.0. |
| Product scratch of 15 to 23 KB at 256 limbs (§9.3) | The arithmetic is right for sums in memory. Strips keep them in registers: 2.2 to 2.4 KB of digits at 98 limbs. |
| Small products: fixed-size Rust against straight-line assembly (§2.2) | Fixed sizes still win to 4 limbs, perhaps 6. From 5 to 16 one four-row routine serves all sizes. |
| Compare eight-limb blocks on x86 (§4.2) | Yes, and the gain is predictable: the slots bound a row, and the i7's own `sub_twice` runs, which the first review didn't cite, show the bound is reached (§4.1). |

**Settled since**

| Open question | Answer |
|---|---|
| Does a row stall on the one before it (§2.2)? | No. 1.3 cycles. |
| What caused the 834 ns at 33 limbs (§1.2)? | Most likely a pair of limbs across a page, 31 to 33 cycles each time (§1.4). |
| Where do NEON and scalar cross (its appendix: unverified, 32 to 40 limbs)? | 20 to 24 limbs balanced, about 12 on the short side under a long operand, 28 for squares. "The scalar loop won at 48 and 64" was true of that kernel and not of NEON: strips take 0.74 and 0.69 of `mul_buf` there. |
| Is indexed addressing a cost on Intel (§§4.1, 4.2)? | Yes, one slot more for `mulx` from memory and for `adox`. |
| How much can a scalar and vector hybrid gain (§8)? | At most 16% on the M1. It stays late. |

**Agree**

- Four-limb `sub`, and `set` with a live carry. Knuth's loops add, so `sub` is not on their path.
- The eight-limb `add` helps only partly. It is weaker than the isolated rows suggest: nothing from
  24 to 48 limbs over drawn sizes.
- Middle products by rows. The second review's times agree with the first's.
- GMP parity doesn't need `addmul_4`. GMP's own M1 loop is a single row.
- The four ADX loops need four different rewrites. All of them held on a model with separate CF and
  OF.
- The recurrences of §§3.3 and 4.3, exhaustively for (B, k) = (4, 2), (8, 2) and (4, 3).
- Every headroom in §5.1, and the IFMA limits of 2048 and 4096.
- The old high bias is wrong, by exactly 2^102 at `a = b = R − 1`.
- AVX2 integer multiplication deserves its place.
- Twelve chains are needed on the M1. Eight to sixteen accumulators were the right range to compare.
- Detection by CPUID and XCR0 (§9.2), including leaf 7.1 EAX bit 23 for VEX IFMA.
- Compare with the selected algorithm and not with the forced kernel. §1.4 does.

**What neither review knows:** any time on x86 or on an Arm core other than the M1's two, any time
inside a public caller, and how the networks and tables move once a leaf is faster.

## Appendix A. Earlier M1 observations

These are the earlier author's measurements and extrapolations, kept for comparison
with new controls. Units are estimated cycles per input limb except where marked.

| `len` | `Base::set` (`c/l`) | `Base::add` (`c/l`) | `Base::sub` (`c/l`) | `mul_prim2_base` (`c/prod`) | `mul_col` (`c/l`) | `Base::diag` (`c/x-limb`) |
|---:|---:|---:|---:|---:|---:|---:|
| 8 | 1.183 | 1.861 | 3.542 | 1.581 | 1.889 | 2.685 |
| 16 | 1.094 | 1.350 | 2.479 | 1.657 | 1.589 | 2.227 |
| 32 | 1.087 | 1.312 | 2.594 | 1.806 | 1.546 | 2.168 |
| 64 | 1.105 | 1.310 | 2.875 | 1.891 | 1.594 | 2.180 |
| 128 | 1.161 | 1.233 | 3.128 | 1.969 | 1.618 | 2.203 |
| 256 | 1.126 | 1.196 | 3.165 | 1.976 | 1.640 | 2.213 |
| 512 | 1.212 | 1.256 | 3.189 | 1.973 | 1.679 | 2.189 |

Full `N × N` schoolbook `mul_buf` on Apple M1 (`total_cycles / N²`):

| `N` | 4 | 8 | 12 | 16 | 24 | 32 | 48 | 64 | 96 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Current `mul_buf` (`c/l²`) | **2.383** | **1.918** | **1.694** | **1.521** | **1.221** | **1.163** | **1.123** | **1.114** | **1.121** |

| Earlier scalar variant | Reported result |
|---|---|
| 4-wide sub | 1.225–1.309 cycles/limb |
| 8-wide add | 1.151 at 64 and 1.100–1.112 at 128–512. The earlier 8–16 cases took 1.70–2.08. |
| 4-wide `mul_prim2_aarch` | 1.141–1.313 cycles/product |
| Tree `mul_col` | 1.271 cycles/product at 256 |
| Register 4×4 | 18.31 cycles versus 38.1 for the original loop |
| Four chained rows over four inputs | 1.180–1.188 cycles/product, consistent with a 19-step recurrence per 16 products. Faster at 4–16, slower at 32–96. |
| Decoupled two-row block | 1.21 cycles/product despite a shorter incoming carry chain. Counted 24 flag operations per eight products. |

| Earlier throughput probe | Estimated cycles/instruction with 8 / 16 accumulators |
|---|---:|
| Indexed `umlal` and `umlal2` | 0.378 / 0.250 |
| Indexed `fmla.2d` | 0.502 / 0.250 |
| Scalar `mul` + `umulh` | 0.997 per pair |
| Mixed 16 UMLAL and four scalar pairs | 3.992 per iteration |

The earlier `neon_addmul8_stride2_asm` timing measured MACs. The two right columns
scale that rate by `(64/r)²` using the earlier reported rounding. They exclude
drains, padding and conversion. No complete 30-bit product was timed there.

| Input digits | Estimated cycles/MAC | Projected cycles/pair at 28 bits | At 30 bits |
|---:|---:|---:|---:|
| 32 | 0.153 | 0.801 | 0.698 |
| 64 | 0.142 | 0.741 | 0.646 |
| 128 | 0.136 | 0.712 | 0.620 |
| 256 | 0.134 | 0.698 | 0.608 |

Full 28-bit NEON including zeroing and scalar `pack_28_eo` reported 1.329, 1.228,
1.017 and 0.941 cycles/pair at 48, 64, 96 and 112 respectively. At the two shared
sizes inside or near the current boundary, 48 and 64, the earlier scalar loop won.
At 96 the direct comparison favored NEON. The earlier estimate of about 1,400
cycles of overhead at 48 motivated timing each stage. The second review's strips take 0.885 and
0.815 cycles a pair at 48 and 64, with 290 cycles of conversion at 48 (§§1.4, 5).

The original x86 projections of 1.18–1.28 cycles/pair for four-row Broadwell/Skylake,
0.90–1.10 for AVX2 FMA, 0.45–0.60 for AVX-512 FMA and 0.28–0.60 for IFMA
are retained solely as questions for the native comparison. The quoted 6–12 limb
IFMA and 16–24 limb FMA crossovers came from estimates. No performance gate or
preset should depend on them.

## Appendix B. Kernels of the second review

Probes, not production code. Their buffers hold 98 limbs, and the full products write all l + s
limbs where `mul_buf` returns the top one. Each listing was extracted from this file and run again
against the oracle of §1.4, with its uninitialized buffers also filled with a pattern. §3.3 has the
four-row pass.

### B.1 NEON: full and middle products

`product` runs within 2% of the kernel §1.4 timed. `middle` is the plainer of two versions: it
zeroes its whole copy of `long` and takes the two upper columns through checked slices, and it is
10% slower than the timed one at 24 limbs and 5% at 48.

A high product starts like `middle`, at `(z + d − 1) / 7 * 16` with the `z` that puts limb `d − 1`
on a multiple of 7, takes its j range, `lo` and `hi` from `product`, and has no upper columns to
take off.

```rust
use core::arch::{aarch64::*, asm};
use core::mem::MaybeUninit;

const PAD: usize = 24; // zero digits on both sides of a
const DIG: usize = 98 * 64 / 28 + 8;

// 14 bytes to 4 digits: a 28-bit digit starts at bit 0 or 4 of a byte, so it fits 4 bytes.
#[inline(always)]
unsafe fn four(p: *const u8) -> uint32x4_t {
    let idx = vld1q_u8([0u8, 1, 2, 3, 3, 4, 5, 6, 7, 8, 9, 10, 10, 11, 12, 13].as_ptr());
    let v = vreinterpretq_u32_u8(vqtbl1q_u8(vld1q_u8(p), idx));
    let v = vshlq_u32(v, vld1q_s32([0, -4, 0, -4].as_ptr()));
    vandq_u32(v, vdupq_n_u32((1 << 28) - 1))
}

// x's digits to d[0..], zeros around them. Returns their count, rounded up to a multiple of 4.
#[inline(always)]
unsafe fn unpack(x: &[u64], d: *mut u32) -> usize {
    let (p, bytes) = (x.as_ptr() as *const u8, 8 * x.len());
    let steps = (8 * bytes).div_ceil(28).div_ceil(4);
    let whole = if bytes < 16 { 0 } else { (bytes - 16) / 14 + 1 }; // loads that stay inside x
    for i in 0..whole {
        vst1q_u32(d.add(4 * i), four(p.add(14 * i)));
    }
    let mut t = [0u8; 48];
    p.add(14 * whole).copy_to_nonoverlapping(t.as_mut_ptr(), bytes - 14 * whole);
    for i in whole..steps {
        vst1q_u32(d.add(4 * i), four(t.as_ptr().add(14 * (i - whole))));
    }
    for i in 0..PAD / 4 {
        vst1q_u32(d.sub(PAD).add(4 * i), vdupq_n_u32(0));
        vst1q_u32(d.add(4 * (steps + i)), vdupq_n_u32(0));
    }
    4 * steps
}

// Columns k..k + 16: a[c - j] b[j] over j in j0..j1 (k, j0, j1 multiples of 4). Even and odd j add
// apart, 16 chains. lo, hi: the first, last three groups of j run past a's top, below a[0], and
// the vectors that would hold only zeros there are left out.
#[inline(always)]
unsafe fn strip(a: *const u32, b: *const u32, k: usize, j0: usize, j1: usize,
                lo: bool, hi: bool) -> [uint64x2_t; 8] {
    let (mut e, mut o) = ([vdupq_n_u64(0); 8], [vdupq_n_u64(0); 8]);
    macro_rules! mac {
        ($s:ident, $v:literal, $l:literal, $a:ident, $b:ident) => {
            let x = vld1q_u32($a.offset(4 * $v - $l));
            $s[2 * $v] = vmlal_laneq_u32::<$l>($s[2 * $v], vget_low_u32(x), $b);
            $s[2 * $v + 1] = vmlal_high_laneq_u32::<$l>($s[2 * $v + 1], x, $b);
        };
    }
    macro_rules! group { // four digits of b against the vectors $v of the strip
        ($j:expr, $($v:literal)*) => {{
            let (x, y) = (a.offset(k as isize - $j as isize), vld1q_u32(b.add($j)));
            $(mac!(e, $v, 0, x, y); mac!(o, $v, 1, x, y); mac!(e, $v, 2, x, y); mac!(o, $v, 3, x, y);)*
        }};
    }
    let (mut j, end) = (j0, if hi { j1 - 12 } else { j1 });
    if lo {
        group!(j, 0);
        group!(j + 4, 0 1);
        group!(j + 8, 0 1 2);
        j += 12;
    }
    while j < end {
        group!(j, 0 1 2 3);
        j += 4;
    }
    if hi {
        group!(end, 1 2 3);
        group!(end + 4, 2 3);
        group!(end + 8, 3);
    }
    core::array::from_fn(|i| vaddq_u64(e[i], o[i]))
}

// The 16 columns and the carry in to out[0..7] and the carry out: three shifted numbers, two adcs
// chains (§5.2).
#[inline(always)]
unsafe fn pack(c: &[uint64x2_t; 8], carry: u64, out: *mut u64) -> u64 {
    macro_rules! at {
        ($($i:literal)*) => { [$(vgetq_lane_u64::<{ $i % 2 }>(c[$i / 2])),*] };
    }
    let [c0, c1, c2, c3, c4, c5, c6, c7] = at!(0 1 2 3 4 5 6 7);
    let [c8, c9, ca, cb, cc, cd, ce, cf] = at!(8 9 10 11 12 13 14 15);
    let mut r = [c0 + carry, c3 << 20, c3 >> 44 | c6 << 40, c6 >> 24 | c9 << 60,
                 c9 >> 4, cc << 16, cc >> 48 | cf << 36, cf >> 28];
    let y = [c1 << 28, c1 >> 36 | c4 << 48, c4 >> 16, c7 << 4,
             c7 >> 60 | ca << 24, ca >> 40 | cd << 44, cd >> 20, 0];
    let z = [c2 << 56, c2 >> 8, c5 << 12, c5 >> 52 | c8 << 32,
             c8 >> 32 | cb << 52, cb >> 12, ce << 8, ce >> 56];
    for y in [y, z] {
        asm!("adds {0}, {0}, {8}", "adcs {1}, {1}, {9}", "adcs {2}, {2}, {10}", "adcs {3}, {3}, {11}",
             "adcs {4}, {4}, {12}", "adcs {5}, {5}, {13}", "adcs {6}, {6}, {14}", "adc {7}, {7}, {15}",
             inout(reg) r[0], inout(reg) r[1], inout(reg) r[2], inout(reg) r[3],
             inout(reg) r[4], inout(reg) r[5], inout(reg) r[6], inout(reg) r[7],
             in(reg) y[0], in(reg) y[1], in(reg) y[2], in(reg) y[3],
             in(reg) y[4], in(reg) y[5], in(reg) y[6], in(reg) y[7], options(nomem, nostack));
    }
    (out as *mut [u64; 7]).write(*r.first_chunk().unwrap());
    r[7]
}

// out[..a.len() + b.len()] = a b, for 1 to 98 limbs each.
#[inline(never)]
pub fn product(a: &[u64], b: &[u64], out: &mut [u64]) {
    let n = a.len() + b.len();
    assert!((1..=98).contains(&a.len()) && (1..=98).contains(&b.len()) && out.len() >= n);
    unsafe {
        let mut da = MaybeUninit::<[u32; DIG + 2 * PAD]>::uninit();
        let mut db = MaybeUninit::<[u32; DIG + 2 * PAD]>::uninit();
        let da = (da.as_mut_ptr() as *mut u32).add(PAD);
        let db = (db.as_mut_ptr() as *mut u32).add(PAD);
        let (p, q) = (unpack(a, da), unpack(b, db));
        let mut carry = 0;
        for (i, at) in (0..n).step_by(7).enumerate() {
            let k = 16 * i;
            let j0 = k.saturating_sub(p);
            let j1 = (k + 16).min(q).max(j0);
            let lo = k >= p && j0 + 12 <= j1;
            let hi = k + 16 <= q && j1 - j0 >= if lo { 24 } else { 12 };
            let c = strip(da, db, k, j0, j1, lo, hi);
            if at + 7 <= n {
                carry = pack(&c, carry, out.as_mut_ptr().add(at));
            } else {
                let mut t = [0; 7];
                pack(&c, carry, t.as_mut_ptr());
                out[at..n].copy_from_slice(&t[..n - at]);
            }
        }
    }
}

// out[..n] and the two limbs above it: mid_mul_buf's band long[2n - 1] short[n] with the carries from
// below it, at most 1 unit of out[0] low. 2 <= n <= 98.
#[inline(never)]
pub fn middle(long: &[u64], short: &[u64], out: &mut [u64]) -> (u64, u64) {
    let n = short.len();
    assert!((2..=98).contains(&n) && long.len() == 2 * n - 1 && out.len() == n);
    // z zero limbs under long put limb n - 2, the guard, at a multiple of 7 limbs = 16 digits.
    let z = (7 - (n - 2) % 7) % 7;
    let (mut x, mut t) = ([0u64; 2 * 98 + 6], [0u64; 98 + 9]);
    x[z..z + 2 * n - 1].copy_from_slice(long);
    unsafe {
        let mut da = MaybeUninit::<[u32; 2 * DIG + 2 * PAD]>::uninit();
        let mut db = MaybeUninit::<[u32; DIG + 2 * PAD]>::uninit();
        let da = (da.as_mut_ptr() as *mut u32).add(PAD);
        let db = (db.as_mut_ptr() as *mut u32).add(PAD);
        let (p, q) = (unpack(&x[..z + 2 * n - 1], da), unpack(short, db));
        let (mut k, mut carry) = ((z + n - 2) / 7 * 16, 0);
        for at in (0..n + 3).step_by(7) {
            let c = strip(da, db, k, k.saturating_sub(p), q, false, false);
            carry = pack(&c, carry, t.as_mut_ptr().add(at));
            k += 16;
        }
    }
    out.copy_from_slice(&t[1..n + 1]);
    // Limb columns 2n - 1 and 2n are above the band: take them off, as fft_mid_tail does.
    let column = |c: usize| {
        let product = |j: usize| long[c - j] as u128 * short[j] as u128;
        (c + 2 - 2 * n..n).fold(0u128, |s, j| s.wrapping_add(product(j)))
    };
    let top = (t[n + 1] as u128 | (t[n + 2] as u128) << 64)
        .wrapping_sub(column(2 * n - 1))
        .wrapping_sub(column(2 * n) << 64);
    (top as u64, (top >> 64) as u64)
}
```

### B.2 Squares with the multiplier doubled

```rust
// out[..2n] = x^2 by single rows. add(out, x, s, c) is out += s x + c, returning the top limb.
pub fn square(x: &[u64], out: &mut [u64]) {
    let n = x.len();
    out[..2 * n].fill(0);
    let mut below = 0; // the top bit of x[i - 1]
    for i in 0..n {
        let d = x[i] as u128 * x[i] as u128 + (below * x[i]) as u128 + out[2 * i] as u128;
        out[2 * i] = d as u64;
        let v = x[i] << 1 | below;
        out[n + i] = add(&mut out[2 * i + 1..n + i], &x[i + 1..], v, (d >> 64) as u64);
        below = x[i] >> 63;
    }
}

// The corner of rows i to i + 3: the 8 limbs of x^2 + (top bit of below) x + o, for x their four
// limbs, v those doubled, below the limb under x and o = out[2i..2i + 4]. The low four limbs go to
// out[2i..], and the high four are the W that starts §3.3's pass by v over the limbs above.
pub fn corner(x: &[u64; 4], v: &[u64; 4], below: u64, o: &[u64; 4]) -> [u64; 8] {
    let mac = |o: u64, a: u64, b: u64, c: u64| {
        let t = o as u128 + a as u128 * b as u128 + c as u128;
        (t as u64, (t >> 64) as u64)
    };
    let t = |b: u64, x: u64| (b >> 63) * x;
    let (r0, c) = mac(o[0], x[0], x[0], t(below, x[0]));
    let (r1, c) = mac(o[1], v[0], x[1], c);
    let (r2, c) = mac(o[2], v[0], x[2], c);
    let (r3, r4) = mac(o[3], v[0], x[3], c);
    let (r2, c) = mac(r2, x[1], x[1], t(x[0], x[1]));
    let (r3, c) = mac(r3, v[1], x[2], c);
    let (r4, r5) = mac(r4, v[1], x[3], c);
    let (r4, c) = mac(r4, x[2], x[2], t(x[1], x[2]));
    let (r5, r6) = mac(r5, v[2], x[3], c);
    let (r6, r7) = mac(r6, x[3], x[3], t(x[2], x[3]));
    [r0, r1, r2, r3, r4, r5, r6, r7]
}
```

### B.3 AVX2: the strip's loop

Digits, zero margins, the order of strips and the pack are B.1's.

```rust
// Columns k..k + 16: s[0] and s[1] the even ones under and from 8, s[2] and s[3] the odd ones. A step
// for each j from j0 = max(k + 1 - p, -1) to min(k + 16, q) - 1. b starts at digit j0 and a at digit
// k - j0, with zero digits at b[-1], at b[q] and around a.
#[target_feature(enable = "avx2")]
unsafe fn strip(mut a: *const u32, mut b: *const u32, steps: usize) -> [__m256i; 4] {
    let mut s = [_mm256_setzero_si256(); 4];
    let mut d = _mm256_set1_epi32(*b as i32);
    for _ in 0..steps {
        let e = _mm256_set1_epi32(*b.add(1) as i32);
        let (x, y) = (_mm256_loadu_si256(a as _), _mm256_loadu_si256(a.add(8) as _));
        s[0] = _mm256_add_epi64(s[0], _mm256_mul_epu32(x, d));
        s[1] = _mm256_add_epi64(s[1], _mm256_mul_epu32(y, d));
        s[2] = _mm256_add_epi64(s[2], _mm256_mul_epu32(x, e));
        s[3] = _mm256_add_epi64(s[3], _mm256_mul_epu32(y, e));
        (a, b, d) = (a.sub(1), b.add(1), e);
    }
    s
}
```

### B.4 AVX2 and FMA: a full product on 48-bit digits

```rust
use core::arch::x86_64::*;
use core::mem::MaybeUninit;

const PAD: usize = 8; // zero digits on both sides of a
const DIG: usize = 98 * 4 / 3 + 5;
const ONE: f64 = (1u64 << 52) as f64; // its bits | d is 2^52 + d
const C: f64 = (1u128 << 100) as f64; // spacing 2^48
const D: f64 = (3u64 << 51) as f64; // spacing 1
const Q: u64 = 1 << 13;

// x's 48-bit digits as doubles, zeros around them. Returns their count, a multiple of 4.
#[target_feature(enable = "avx2,fma")]
unsafe fn unpack(x: &[u64], d: *mut f64) -> usize {
    let idx = _mm_setr_epi8(0, 1, 2, 3, 4, 5, -1, -1, 6, 7, 8, 9, 10, 11, -1, -1);
    let idx = _mm256_broadcastsi128_si256(idx);
    let one = _mm256_set1_pd(ONE);
    let four = |p: *const u8, o: *mut f64| {
        let (v, w) = (_mm_loadu_si128(p as _), _mm_loadu_si128(p.add(12) as _));
        let v = _mm256_inserti128_si256::<1>(_mm256_castsi128_si256(v), w);
        let v = _mm256_castsi256_pd(_mm256_shuffle_epi8(v, idx));
        _mm256_storeu_pd(o, _mm256_sub_pd(_mm256_or_pd(v, one), one));
    };
    let (p, bytes) = (x.as_ptr() as *const u8, 8 * x.len());
    let steps = bytes.div_ceil(24);
    let whole = if bytes < 28 { 0 } else { (bytes - 28) / 24 + 1 }; // loads that stay inside x
    for i in 0..whole {
        four(p.add(24 * i), d.add(4 * i));
    }
    let mut t = [0u8; 80];
    p.add(24 * whole).copy_to_nonoverlapping(t.as_mut_ptr(), bytes - 24 * whole);
    for i in whole..steps {
        four(t.as_ptr().add(24 * (i - whole)), d.add(4 * i));
    }
    for i in 0..PAD {
        *d.sub(PAD).add(i) = 0.0;
        *d.add(4 * steps + i) = 0.0;
    }
    4 * steps
}

// Columns k..k + 8 of the lows and k + 1..k + 9 of the highs over `steps` digits of b, each with
// 2^61 - Q on it (Q 2^48 of one column is Q of the next: the carry alone keeps a Q).
#[target_feature(enable = "avx2,fma")]
unsafe fn strip(mut a: *const f64, mut b: *const f64, steps: usize) -> [[u64; 8]; 2] {
    let n = steps as u64;
    let l = ((Q << 48) - Q).wrapping_sub(n.wrapping_mul(D.to_bits()));
    let h = n.wrapping_mul(C.to_bits()).wrapping_neg();
    let (l, h) = (_mm256_set1_epi64x(l as i64), _mm256_set1_epi64x(h as i64));
    let (mut l0, mut l1, mut h0, mut h1) = (l, l, h, h);
    let (c, k) = (_mm256_set1_pd(C), _mm256_set1_pd(C + D));
    for _ in 0..steps {
        let (x, y, d) = (_mm256_loadu_pd(a), _mm256_loadu_pd(a.add(4)), _mm256_broadcast_sd(&*b));
        let (u, v) = (_mm256_fmadd_pd(x, d, c), _mm256_fmadd_pd(y, d, c));
        h0 = _mm256_add_epi64(h0, _mm256_castpd_si256(u));
        h1 = _mm256_add_epi64(h1, _mm256_castpd_si256(v));
        l0 = _mm256_add_epi64(l0, _mm256_castpd_si256(_mm256_fmadd_pd(x, d, _mm256_sub_pd(k, u))));
        l1 = _mm256_add_epi64(l1, _mm256_castpd_si256(_mm256_fmadd_pd(y, d, _mm256_sub_pd(k, v))));
        (a, b) = (a.sub(1), b.add(1));
    }
    core::mem::transmute([l0, l1, h0, h1])
}

// out[..a.len() + b.len()] = a b, for 1 to 98 limbs each.
#[target_feature(enable = "avx2,fma")]
pub unsafe fn product(a: &[u64], b: &[u64], out: &mut [u64]) {
    let n = a.len() + b.len();
    assert!((1..=98).contains(&a.len()) && (1..=98).contains(&b.len()) && out.len() >= n);
    let mut da = MaybeUninit::<[f64; DIG + 2 * PAD]>::uninit();
    let mut db = MaybeUninit::<[f64; DIG + 2 * PAD]>::uninit();
    let da = (da.as_mut_ptr() as *mut f64).add(PAD);
    let db = (db.as_mut_ptr() as *mut f64).add(PAD);
    let (p, q) = (unpack(a, da), unpack(b, db));
    let (mut carry, mut high) = (Q, 0); // high: column k's share of the strip below
    for at in (0..n).step_by(6) {
        let k = at / 6 * 8;
        let j0 = (k + 1).saturating_sub(p);
        let j1 = (k + 8).min(q).max(j0);
        let [l, h] = strip(da.offset(k as isize - j0 as isize), db.add(j0), j1 - j0);
        let mut c = l;
        for i in 0..8 {
            c[i] = c[i].wrapping_add(if i > 0 { h[i - 1] } else { high });
        }
        high = h[7];
        // Columns two apart are 96 bits apart: two shifted numbers, one chain.
        let x = [c[0] + carry, c[2] << 32, c[2] >> 32, c[4], c[6] << 32, c[6] >> 32];
        let y =
            [c[1] << 48, c[1] >> 16, c[3] << 16, c[3] >> 48 | c[5] << 48, c[5] >> 16, c[7] << 16];
        let (mut r, mut f) = ([0; 6], 0);
        for i in 0..6 {
            f = _addcarry_u64(f, x[i], y[i], &mut r[i]);
        }
        carry = (c[7] >> 48) + f as u64;
        let m = (n - at).min(6);
        out[at..at + m].copy_from_slice(&r[..m]);
    }
}
```

---

## Implementation Status & Measured M1 Results (2026-12-17)

Milestones 0–5 of this plan have been implemented against `167224d` (committed `presets/aarch64.toml`
left untouched; verified locally via `cargo tune tune base --level normal` into gitignored
`presets/local.toml`):

### Landed Components
- **Harness & Oracle (`benches/schoolbook_profile.rs`):** 319 cases covering linear passes (`lin/*`),
  balanced/unbalanced/thin schoolbook & dynamic entries, 4,096-call drawn-size loops (`drawn/*`,
  `drawn_sorted/*`), Knuth division (`div/knuth/*`), and 16 KiB page-cross cases (`pagecross/*`),
  checked against an independent 32-bit oracle with dependent-`add` clock calibration.
- **`#![no_std]` CPU Detection & `base` v5 (`src/utils/mod.rs`, `src/tuning/schema.rs`,
  `src/tuning/tuner/sections/base.rs`):** Pure `decode_x86_features` + `CPUID`/`XGETBV(0)` probe
  cached in `AtomicU32` (`adx_available`, `avx2_available`, `avx2_fma_available`), non-inlined
  `rows_dispatch!` outer wrappers on x86-64, and section `base` v5 (`mid_row_min`, `four_row_max`,
  `sqr_doubled_max`, `simd_{mul,sqr,mid,hi}_min` defaulting to `BASE_NEVER = 1 << 30`, and
  x86-64 `x86_fma_strips`).
- **Scalar Linear Rows, Thin Products & Row Middle (`src/utils/utils.rs`, `src/utils/mul.rs`):**
  4-limb AArch64 `Base::{add_c, set_c, set2, sub, add4}` (closing the earlier x86/AArch64 `set2`
  parity gap), 4-limb AArch64 tree-reduced `mul_col`, 8-limb x86-64 `Adx::{add_c, set_c, sub}` and
  4-limb `Adx::{set2, add4}`, 4-limb staged x86-64 non-ADX `Base::{add_c, set_c, sub}`, copy-free
  `s = 1, 2` thin products (`mul_set1_buf`, `mul_set2_buf`), and bit-identical row-based
  `mid_mul_buf_by_rows`.
- **Tiny Fixed Paths, Four-Row Products & Doubled Squares (`src/utils/mul.rs`):** Unrolled
  `mul_fixed_eq::<2/3/4>` and `sqr_fixed_2`/`sqr_fixed_3`, four-row `mul_buf_four_rows`, and
  `sqr_doubled_rows` (`4 <= n <= base.sqr_doubled_max`).
- **`#![no_std]` Output-Strip SIMD Engines (`mul::strips` in `src/utils/mul.rs`):** `#[inline(never)]`
  stack-panel engines for `mul_buf`, `sqr_buf`, `mid_mul_buf`, and `hi_mul_buf` (with harmonic-mean
  gates for `mul_buf` and `hi_mul_buf`): AArch64 NEON 28-bit (`STRIP28_MAX_S = 112`), x86-64 AVX2
  28-bit (`STRIP28_MAX_S = 112`), and x86-64 AVX2+FMA 48-bit 5-op split (`STRIP48_MAX_S = 96`,
  exact across all four IEEE 754 rounding modes).

### Deferred (Requires Native Hardware for Verification & Timing)
- AVX-512 IFMA (`vpmadd52{luq,huq}`), VEX `avxifma`, ARM `ummla` (`FEAT_I8MM`), and SVE2
  (`umlalb`/`umlalt`). Feature-bit decoding hooks for AVX-512 IFMA and AVX-IFMA are already wired
  in `decode_x86_features`.

### Measured Apple M1 Results (`presets/local.toml`, vs `167224d` Baseline)
`cargo tune tune base --level normal` reproducibly selected:
`mid_row_min = 4`, `four_row_max = 20`, `sqr_doubled_max = 56`, `simd_mul_min = 19`,
`simd_sqr_min = 41`, `simd_mid_min = 23`, `simd_hi_min = 15`.

| Category | `schoolbook_profile` geomean (`cur / base`) | Highlight |
|---|---:|---|
| `lin/sub` | **0.581×** | `lin/sub/256`: **0.373×** (2.68× faster) |
| `lin/prim2` | **0.710×** | `lin/prim2/128`: **0.528×** (1.89× faster) |
| `lin/col` | **0.915×** | `lin/col/512`: **0.757×** (1.32× faster) |
| `mul_buf` (2..112) | **0.781×** | `mul_buf/112`: **0.638×** (1.57× faster; `mul_buf/3`: 0.66×) |
| `sqr_buf` (2..112) | **0.869×** | `sqr_buf/112`: **0.705×** (`sqr_buf/2`: 0.79×, `sqr_buf/3`: 0.63×) |
| `mid_buf` / `mid_dyn` | **0.676× / 0.673×** | `mid_buf/112`: **0.452×** (2.21× faster) |
| `hi_buf` / `hi_dyn` | **0.773× / 0.772×** | `hi_buf/80`: **0.585×** (1.71× faster) |
| `thin/mul_dyn` | **0.665×** | `thin/mul_dyn/256x2`: **0.516×** (1.94× faster) |
| `unbal/mul_buf` | **0.847×** | `unbal/mul_buf/256x64`: **0.669×** (1.49× faster) |
| `drawn` / `drawn_sorted` | **0.826× / 0.809×** | `drawn_sorted/mul_65_96`: **0.689×** (1.45× faster) |
| `pagecross/mul_buf` | **0.481×** | `pagecross/mul_buf/32`: **0.429×** (2.33× faster) |
| `div/knuth` | **0.979×** | all 4 sizes faster |

End-to-end `tuning_bias --compare` (`--procs 4`) against untouched `167224d`:
- **`mul` (49 items):** geometric mean **0.9016×** (`mul_dyn 200x60`: 0.681×, `mul_dyn 60x40`: 0.745×,
  `mul_dyn 100x100`: 0.790×, `sqr_dyn 60`: 0.846×, `hi_mul_dyn 30`: 0.704×, `mid_mul_dyn 100`:
  **0.456×**, `toom_3_sqr_entry_dyn 120`: 0.876×).
- **`div` (22 items):** geometric mean **0.9338×**, 0 hash mismatches (`div_dyn 200/100`: **0.640×**,
  `rcp_dyn 40`: 0.879×).
- **`series` (26 items):** geometric mean **0.9387×**, 0 hash mismatches (`series hyper geo8 w64 t64 x4096`: **0.709×**).
- **Hashes across all 300 `tuning_bias` workloads:** 298/300 bit-identical; only approximate
  `mid_mul_dyn 100` and `mid_mul_static<2048> 100` shifted within the `<= 1` unit exact band
  (now via `mid_neon_strips`).

### Verification Matrix
- `cargo test --lib` (debug): 689 passed, 0 failed.
- `cargo test --lib --features tune` (debug, including `random_knobs` over all `base` v5 knobs): 705 passed, 0 failed.
- `scripts/no_std.sh` & `scripts/no_std.sh --release`: zero warnings, `bigbits-fft` + `bigbits-ntt`
  only, pinned `EXACT` digest and approximate digests identical between `no_std` and `std` builds
  (verified both with defaults and with tuned `presets/local.toml`).
- `cargo test --test static_no_pool`: passed.
- Rosetta `x86_64-apple-darwin` (default and `ROSETTA_ADVERTISE_AVX=1`): 393 passed (`test_utils`,
  `test_mul`, `test_div`, including AVX2 28-bit + FMA 48-bit under all 4 IEEE 754 rounding modes).
- `RUSTFLAGS="-C force-frame-pointers=yes" cargo rustc --target x86_64-apple-darwin --release --features tune --lib -- --emit=asm`:
  clean LLVM compilation and register allocation of all ADX, `Base`, AVX2 28-bit, and FMA 48-bit
  kernels; all 5 ADX asm kernels additionally model-checked across 4/8/64-bit words.
- Native x86-64 ADX+AVX2+FMA tuning & benchmarking handoff commands are documented in
  `docs/tuning_implementation.md` ("The x86 handoff").

### Native x86-64 Pass (Coffee Lake i7-8750H, BMI2 + ADX + AVX2 + FMA)
The 2026-12-22 tune on this machine (`presets/x86_64.toml`) turned on the FMA strips (products from
29 limbs, squares from 81, middle products from 23, high products from 13), the four-row pass (to
96) and the doubled squares (always). `OPT-MUL-09`'s changes to `mul_col` were undone the same day
(`docs/tuning_implementation.md`, "The x86 preset").

Executed natively on Linux x86-64 (Intel Core i7-8750H, 6C/12T; AVX-512 / IFMA / AVX-IFMA not
present on host and remain deferred):

- **Fixes landed before benchmarking:**
  - Removed `-C target-cpu=native --no-default-features -D warnings` dead-code build errors in
    `src/utils/mod.rs`.
  - Fixed a 3-ulp `hi_mul_buf` SIMD strip truncation bug (and 2-ulp direct `hi_*_strips` skip bug)
    by keeping `w + HI_MUL_GUARD_LIMBS` (`w + 2`) limbs and setting `skip = d.saturating_sub(bl + 1)`
    in `define_strip_entries!` (every `hi_*_strips` engine now holds `<= 1` ulp).
- **Optimizations landed (one-at-a-time A/B verified):**
  - **O1 (`adx_set2_row`):** Replaced XMM-spilling 2-pass kernel with a 12-GPR zero-spill 4×
    unrolled rolling 2-row `mulx`/`adcx`/`adox` + `dec rcx; jnz` kernel (`lin/prim2`: 1.15–1.27×
    faster; `thin/mul_dyn/256x2`: 1.22×).
  - **O2 (`fma48` + `STRIP48_MAX_S = 114`):** 32-byte aligned panel buffers (`AlignedBuf`),
    explicit unaligned tail copy removing `vzeroupper; call memcpy`, YMM-vectorized `fma48::pack`
    (halving XMM→GPR transfers 16→8), 2× unrolled `fma48::strip_acc` with direct pointer increments,
    `STRIP48_MAX_S = 114` (covering `112 + 2` guard limbs), and stopping `try_simd_strip!` from
    falling through to `avx2_28` when `x86_fma_strips = true`.
  - **O3 (`Rows::set4` + `sqr_doubled_rows`):** Write-only `Adx::set4` (shared `adx_row4_impl!`
    omitting `adox {w}, [{o}]`) used in `mul_buf_four_rows` (`rem == 0`) and `sqr_doubled_rows`
    (`i == 0`), lifting `sqr_doubled_rows`'s 4-row tail cap from `16` to `four_row_max.max(16)`,
    and extending `base.rs`'s `four_row_max` sweep to `96` and strip sweeps to `112`.
  - **O4 (`hi_sqr_*_strips`):** Added half-triangle `hi_sqr_fma48_strips`, `hi_sqr_avx2_strips`,
    and `hi_sqr_neon_strips` wired into `hi_sqr_buf` above `min + min * 7 / 8` (`hisqr_buf/32..112`:
    1.10–1.41× faster, down to `0.475 cyc/n²`).
  - **O5 (`mul_col_adx`):** Added 8-limb dual-chain `mulx`/`adcx`/`adox` `mul_col_adx` (`len >= 24`,
    `#[cold]` out-of-line) with leaf short-window loops for `hi_mul_buf_cols`, `hi_sqr_buf_cols`,
    and `mid_mul_buf_cols` (`lin/col/24..512`: 1.05–1.20× faster, `1.83 cyc/l` at 512).
  - **O6 (`Adx::diag`):** 8× unroll with `dec rcx; adox {b}, {b}; jnz` restoring `OF` without
    in-loop `jrcxz` (~0.85 cyc/limb saved on the diagonal pass).
  - **O7 (`mul_buf`/`sqr_buf` frame splits & thin `bl <= 2`):** Split `mul_fixed_3_buf` / ADX
    `mul_fixed_4_buf`, routed `mul_buf` `bl == 1, 2` to `mul_set1_buf`/`mul_set2_buf` (1.20–1.26×
    on `thin/mul_buf/*x2`), and split `mul_buf_four`/`mul_buf_single` and `sqr_buf_doubled_scalar`/
    `sqr_buf_diag_scalar` into separate `rows_dispatch!` frames.
  - **Evaluated and skipped:** `fma51` (base $2^{51}$ breaks directed-rounding exactness under 5-op
    FMA split, and base $2^{50}$ only saves 7.8% FMAs while losing byte-aligned `vpshufb` unpack
    and 1-strip 6-limb pack) and BMI2-without-ADX `Rows` backend (narrow legacy Haswell-only scope
    already covered by `fma48`, +33% `rows_dispatch!` code duplication).

`cargo tune tune base --level normal` selected:
`prim_adx = 8`, `limb_adx = 10`, `mid_row_min = 5`, `four_row_max = 96`,
`sqr_doubled_max = 1048576` (always-on), `x86_fma_strips = true`, `simd_mul_min = 33`,
`simd_sqr_min = 1073741824` (always-on doubled scalar now matches `sqr_fma48_strips` to ~80),
`simd_mid_min = 25`, `simd_hi_min = 13` (`check base: after / before 0.9444 [0.9344, 0.9544]`
over 273 workloads).

Interleaved `schoolbook_profile` results (all 319 cases):
- **Apples-to-apples codegen (`baseline_tuned` → `final_ab_tuned`, identical tuning):** **1.050×**
  overall (`cur / base = 0.953×`); `lin/prim2` 1.154×, `thin/mul_buf` 1.135×, `sqr_buf` 1.093×,
  `lin/col` 1.087×, `hi_buf` 1.080× (up to 1.30× at 112), `mid_buf` up to 1.26×, `hisqr_buf` up to 1.33×.
- **Total end-to-end (`baseline_default` → `final_base_tuned`):** **1.139×** overall
  (`cur / base = 0.878×`); `unbal/mul_buf` 1.327×, `sqr_buf` 1.263× (up to 1.45×; `0.895 cyc/n²` at
  96), `drawn_sorted` 1.257×, `hi_buf` 1.231× (up to 1.70×; `0.637 cyc/n²` at 112), `mul_buf`
  1.206× (up to 1.40×), `pagecross/sqr_buf` 1.180×, `lin/prim2` 1.166×, `mid_buf` 1.122× (up to
  1.51×; `1.187 cyc/n²` at 96), `hisqr_buf/32..112` 1.10–1.41× (`0.475 cyc/n²` at 112).
- **Verification:** `cargo test --lib` (696 passed, skipping pre-existing unrelated x86
  `test_fft_and_ntt_calm_floors`), `cargo test --lib --features tune -- test_tuning` (50 passed,
  including `random_knobs` with `"base"`), `threads`/`one_thread`/`static_no_pool`, `scripts/no_std.sh`
  (debug + release, identical digest `0xde911ec1e2ff14bf`), `-C target-cpu=native --no-default-features -D warnings`
  (debug + release), `-C force-frame-pointers=yes --release --no-default-features`, and 319/319
  `schoolbook_profile -- check` cases across default and tuned builds.

