# Parallel sections

The dynamic entries' parallel sections run on rayon's global pool. **Static entries have none**
(the user's word, 2026-12-03): a static entry runs on the thread it is called on, forks nothing
and never asks the pool its width, so it never starts it. Static code is what a build without
`std` has, and is the same code in a build with it ("Without std", below). The interface is in
`utils/mod.rs`, in builds with `std`.

## The interface

| | |
|---|---|
| `set_threads(n)` | public: starts the pool with `n` threads and makes the calling thread one of them |
| `pool_width()` | crate: returns the active pool width (cached from `set_threads` when configured, else `rayon::current_num_threads()`) without starting rayon prematurely when gated by calm checks |
| `join(a, b)` | every two-way split: rayon's join, but in turn on a pool of one thread, with both branches marked |
| `join_at(threads, a, b)` | `join` at an explicit thread count, for tests |
| `section(f)` | runs `f` marked as a branch of a parallel section, on whichever thread takes it |
| `in_section()` | doc-hidden: whether a section started here would be nested in another |
| `join2(par, a, b)` | `join` behind a gate |

`THREAD_FLAGS: Cell<u8>` (`OPT-MOD-04`) merges `FLAG_MEMBER` and `FLAG_SECTION` into a single
thread-local byte: `in_section()` checks both bits in one read, and nested `section()` calls
short-circuit without writing TLS or constructing a drop guard.

Two rules keep these true:

- **A two-way split is `utils::join`, never `rayon::join`.** The two exceptions are inside
  `bigbits-ntt` and `bigbits-fft` (their own repositories), which name nothing of BigBits' and
  place their own work under the `Tuning` BigBits passes (`utils::ntt_tuning` / `utils::fft_tuning`,
  using `pool_width()`, with calm-threshold guards `NttKnobs::calm` / `FftKnobs::calm_points` so
  small calls pass single-threaded `NTT_ONE` / `FFT_ONE` without touching rayon). Dynamic NN
  dispatchers (`mul_pick`, `mid_pick`, `bnm1_pick`, `batch_pick`, `div_pick`, `bz_top_pick`,
  `series.pick_net`, `rect_len`, `ln_pick`) likewise gate `pool_width()` behind aligned pool-width
  proxies (`*_net_pool`, `SERIES_NET_POOL_FROM = 128`, sharing the engines' exact argument helpers
  under `BUG-MUL-03`, `BUG-DIV-01/02`, `BUG-TUNING-04`) so small dynamic calls never start rayon's
  pool (`tests/pi_serial_no_pool.rs`, `tests/theta_serial_no_pool.rs`). Static entries always pass
  `ntt_tuning_static()` / `fft_tuning_static()`, which disable all parallelism.
- **A multi-call NTT spectrum sequence enters the pool once via `bigbits_ntt::SpectrumPlan::scope`.**
  A product is one call of `bigbits-ntt`, which places itself. A dynamic middle product
  (`ntt_mid_mul_dyn_impl`, `plan.scope(3, ...)`) or batch (`ntt_batch_dyn`, `plan.scope(ops, ...)`)
  uses the crate's `SpectrumPlan::scope` (introduced in `bigbits-ntt` `e9df366`, replacing the old
  `utils::on_pool`, `mul::ntt_placed`, and `mul::ntt_spectra_pooled`) so the sequence enters rayon
  at most once when its combined work reaches the tuning's pool floor. Inside a batch's scope,
  `mul::each_task` runs the forward transforms and output tasks side by side. A static middle
  product or batch runs the same sequence on the calling thread (`ntt_mid_static`,
  `ntt_batch_static`, no scope).
- **Any other construct wraps each task in `section` and checks the thread count itself.** There
  are four: `for_each_slot`'s `par_iter` (exp's and ln's chunks, behind `chunks_par`, which
  reads the thread count), `theta_flow_dyn`'s `rayon::scope` (behind the plan's worker count),
  `pi_build`'s `in_place_scope` (which spawns only on two or more threads) and `mul::each_task`'s
  `in_place_scope` (a batch engine's stage, behind `FftKnobs` / `fft.par_pair_from` on the FFT or
  `NttKnobs` / `pool_from` on the NTT: the caller and a helper for each task past the first take
  tasks from one queue, each as a branch; on one thread they run in turn).

A gate that needs to know whether it is nested asks `in_section()`, never
`rayon::current_thread_index()`.

## Choosing threads

Without `set_threads` the pool is rayon's global one as rayon starts it: every CPU, or
`RAYON_NUM_THREADS`. The calling thread is outside it, so rayon hands a section started there to
a pool thread and blocks the caller until it is done: about 13 µs on the M1 before any work.

`set_threads(n)` builds that pool with `use_current_thread`, so the caller is its thread 0. A
section then starts in place: the caller runs one branch and pool threads take the others.

- **1 is the single-threaded mode.** No thread is spawned and nothing leaves the caller.
  `RAYON_NUM_THREADS=1` without the call is single-threaded too, on the caller, with rayon's one
  idle worker beside it.
- **Once a process.** rayon's global pool starts once: at `set_threads`, at the library's first
  parallel section, or at the program's own first use of rayon. A later call returns
  `ThreadsError` with the count in force and changes nothing, as does a call from a thread that
  is already in a rayon pool.
- **Only the calling thread becomes a member.** Other threads calling the library work as they
  did, from outside. If the member exits, the pool goes on serving them (checked: 200 parallel
  products from another thread afterwards).
- **A program that uses rayon itself shares the pool**, so the call configures it for both.
- **The tuner doesn't call it.** Its main thread measures as a caller outside the pool, which is
  what every pool value was tuned as. `tuning_bias` calls it only with `--set-threads`.

## Nested, and why a member's top level isn't

Two places treat a section's first split differently from a nested one:
`SplitCutoffs::splits` (the first also needs `bin_split.dyn_par_work`) and, until binary
splitting's equation went (2026-11-23), the series' equation (the first paid a pool's wake,
`bin_split.dyn_wake_ns`, removed 2026-11-30). (Until 2026-11-19 a third: a merge joined its two
products only when nested. A merge is the batch engine's now, behind that engine's gates:
`series.md`.) They used to ask `rayon::current_thread_index().is_some()`, which for a
caller outside the pool is true exactly inside a section, as that is the only time its code runs
on a pool thread.

A member is on a pool thread at its top level too. Under that test it would have taken the
nested rules everywhere: trees split by the limb gate alone, no wake in the equation, so
other picks. And the nested rules were tuned where the other threads are busy: with
them idle every offered branch is taken by a thief, at about 3.5 µs each ("Measured").

So `in_section()` is the mark `section` sets, or any pool thread that isn't the member. A
member's top level reads as an outside caller's: the same gates, the same picks, the same bits
(all 227 `tuning_bias` items). What differs is only what a section costs to start.

That leaves the gates' values pricing a 14 µs wake a member doesn't pay. They are conservative
for it, never wrong. Retuning them for a member is open (`tuning_implementation.md`, "What is
left").

## One thread

`join` runs its branches in turn, where it is, on a pool of one thread. rayon's own join started
outside a one-thread pool hands the call to the lone worker and waits, which is what the NTT's
and the constants' joins did: their gates read sizes, not the thread count. The NTT crate keeps
the rule (a call over its floor stays where it is on a pool of one thread, and its `join` runs
in turn), and BigBits passes it one thread's tuning there, which has no floor
(`utils::ntt_tuning`). π's build went
further and ran its series on that worker beside the root on the caller. The series' trees,
exp's and ln's chunks and theta's dataflow already read the thread count.

The batch engines' stages (merged 2026-11-19) were an `in_place_scope` that read no thread count:
under `RAYON_NUM_THREADS=1` the caller worked beside the lone worker, two threads in a mode that
is to have one (CPU time 1.2 times the wall time over the batch's `tuning_bias` items). They run
in turn now (0.99), which takes a batch past its pool gate 1.3 to 1.6 times as long as it took
on those two threads. Historically the batch's old equations priced a pooled batch on one
thread until 2026-11-19; today all multi-input dynamic dispatchers (`mul_pick`, `mid_pick`,
`bnm1_pick`, `batch_pick`, `div_pick`, `bz_top_pick`, `series.pick_net`, `rect_len`, `ln_pick`)
take pool-gated `log2_threads` and train on both one thread and the global pool, only calling
`pool_width()` when their aligned `*_net_pool` proxy holds so calm calls never start rayon.

## Without std

`cargo build --no-default-features` builds the crate `#![no_std]`: the static family alone
(every `*_static` entry including static `bigbits-fft`, static `bigbits-ntt`, static NN dispatchers
in `utils::net`, `StaticScratch`, `UBitIntStatic`, `BitIntStatic`), on `core`, one thread and the
caller's stack, with no dependencies other than `bigbits-fft` and `bigbits-ntt` built the same way.
The `std` feature (a default; `gpu`, `tune`, `_bench_internals` and `_fft_cutoffs` imply it) adds
the dynamic family: the heap, the pool (rayon), the growable constants, `UBitInt` and `BitInt`,
the tuning's schema and file format. `fft-verify-{40,80,120,160,200}` work in both `std` and
`no_std`.

**The rule** (the user's, 2026-12-03; a slower static entry is the accepted price):

- **No static algorithm touches rayon or a thread.** Until that date static entries forked on
  scoped threads (exp's and ln's chunks, theta's dataflow, the constants' shares) and their NTT
  went to the pool.
- **Static code is on `core` alone, and is the same code in both builds**: it holds no
  `cfg(feature = "std")`, so a build with `std` gives the same limbs as one without, and what
  the suite proves of one holds for the other. A static function names nothing from `std`,
  rayon or `DynScratch`.
- **A dynamic-only item carries `#[cfg(feature = "std")]` where it stands** (every `*_dyn`,
  `DynScratch`, the pool helpers above, the FFT, the dynamic series nodes, the networks'
  readers). An algorithm the two families share is written once and takes what differs as a
  parameter the dynamic side fills:

  | Shared code | The parameter | Static | Dynamic |
  |---|---|---|---|
  | the series' tree (`series::Node`) | `Node::fork` | the default: the two halves in turn | `pool_fork` (`join2` behind `SplitCutoffs::splits`) |
  | the series' entry (`SeriesNode::decide`) | the node's own `decide` | `Shape::decide_model`, the cost model | `Shape::decide_net`, the table and the networks |
  | prepared division (`div::DivBackend`) | `DivBackend` trait | `StaticBackend<N>` (`StaticScratch`, classic NR) | `DynBackend` (`DynScratch`, `RcpCarry`, shared-spectrum NR) |
  | Zimmermann's root (`sqrt::SqrtBackend`) | `SqrtBackend` trait | `StaticBackend<N>` (default `with_stage`: classic) | `DynBackend` (`with_stage`: pooled scratch + `sqr_mod_bnm1_dyn`) |
  | `exp_reduced` | `par: fn(&[u64], u64, usize) -> bool` | never | `chunks_par` |
  | `Series` | `type Dyn`, `dyn_ctx` | absent | the dynamic context |

What a static entry does where it forked:

- **exp**: the top series, then each chunk in turn (`exp_static_entry`); its reduction takes the
  squares wherever they are fewer terms, since no chunk runs beside another.
- **ln**: the serial chain. `ln_static` takes the theta-AGM logarithm by the one-thread rule
  (`ln_agm_serial`), which it never did on a machine with several cores.
- **theta**: the least-work plan (`SERIAL`) under `Auto`. A forced shortest-path plan
  (`ThetaMode::Parallel`) still runs, in order, to the same bits.
- **ln 2 and π past their tables**: the three Machin-like Hyper shares (`ln2_static_sum`), and
  the series and the root (`pi_static_sum`), in turn, writing directly into caller out-slices.
- **The FFT and NTT**: `fft_tuning_static()` (`FFT_ONE`) and `ntt_tuning_static()` (one thread's
  preset under `load_top_from`), with no pool floors and zero rayon calls. A static `*_at` entry
  handed any tuning strips its pool/device floors (`fft_off_pool`, `ntt_off_pool`).
- **Static NN dispatchers**: `utils::net` (`plog2`, `octave`, fused-ReLU SIMD `logits` with NEON /
  x86-64 AVX2+FMA / SSE2 / portable paths, `pick`) is pure `core`, so `mul_static`, `sqr_static`,
  `mid_mul_static`, and `batch_mul_static` evaluate their pick networks (`mul_static_pick.net`,
  `mid_static_pick.net`, `batch_static_pick.net`) identically in `std` and `no_std`.
- **Portable & `#[cfg(not(miri))]` fallbacks (`BUG-UTILS-01`)**: every inline-assembly and
  arch-intrinsic kernel in `utils.rs`, `mul.rs`, `div.rs`, and `mod.rs` (`add_asm`, `sub_asm`,
  `carry_asm`, `Rows`, `div_prim_asm`, `div_prim2_asm`, `div_3_2_limb`, Toom-3 limb kernels,
  `net::logits`, `fmath::sqrt`, CPU feature detection) is gated with `#[cfg(not(miri))]` and backed
  by a pure-Rust fallback. Non-x86/non-AArch64 targets (`wasm32-wasip1 --no-default-features`)
  compile cleanly on `core`, and nightly Miri executes the pure-Rust fallbacks under both Stacked
  and Tree Borrows to check `MaybeUninit<u64>` scratch and aliasing contracts directly.

What stands in for `std`:

- **`utils::utils::fmath`** (in `utils/utils.rs`): `ln`, `log2`, `powf`, `sqrt`, `ceil`, `floor`, `round` on `core`
  (stable `core` has none of them), with a stated error: `sqrt` (hardware `fsqrt` on AArch64 /
  `sqrtsd` on x86-64 with a bit-exact portable fallback, `OPT-UTILS-06`) and the rounding give `std`'s
  bits; `log2`, `ln` and `powf` (with `powf(±0.0, NaN) -> NaN`, `BUG-UTILS-02`) are quick, good to
  16 bits and with no table (`log2` is never over the true value but by rounding). Every static
  cost model reads them, in both builds, and so do the three float bounds both families read (exp's
  tail, from a table made at compile time under 1,024 terms; ln's root count and `neg_ln_half_to_one`
  via `fmath::sqrt`; the AGM's gate), none of which an error on that side can make wrong.
  `scripts/fmath_fit.py` makes the polynomials.
- **`utils::adx_available`**: true at compile time in a build with `bmi2` and `adx`, else CPUID
  leaf 7, once, kept in an atomic (`std`'s macro is not in `core`).
  `test_adx_is_found_as_std_finds_it` holds it to `is_x86_feature_detected!`.
- **SSE2 on x86-64**: two schoolbook kernels park values in `xmm` registers. Every ordinary
  x86-64 target has it; one that turns it off (a kernel's soft-float target) meets a
  `compile_error!` naming the flag (`-C target-feature=+sse2`).
- **`Display`** for the static number types on stack rows (two rows of N limbs for the decimal
  chunks).
- **The tuning**: the generated accessors and `resolved::` constants, `table` and `hash`. The
  schema, the file format and the resolver need the heap and are fenced on their `mod` lines:
  build.rs includes those files by path and is compiled with the package's features, so none of
  them may hold a `cfg(feature)`.

**The stack is the caller's.** A static entry's whole depth is on the stack it is called on:
there is no helper thread with a stack of its own, as the forks had. `scratch.md`, "Stack depth",
has what each entry takes; exp and ln take about 120 N limbs.

**What holds it** (`scripts/no_std.sh`, one command):

1. The build without `std`, warnings denied. A name from `std` does not resolve there, and an
   item only dynamic code reads shows as dead: that is how a missing fence is found.
2. `cargo tree --no-default-features -e normal` lists `big_bits`, `bigbits-fft`, and `bigbits-ntt`
   alone.
3. `tests/no_std.rs` against that build and against the build with `std`: every public static
   entry through its public name, the exact ones to a pinned digest and an oracle written in
   the test, the approximate ones to bounds, with their digest printed and required equal
   between the two builds (`tests.md`).

`tests/static_no_pool.rs` holds the other half in a build that has rayon: after the large
static entries run, the NTT's under a tuning with every floor at 0, the global pool can still
be built; `tests/pi_serial_no_pool.rs` and `tests/theta_serial_no_pool.rs` hold the same invariant
for serial/small dynamic `pi_dyn` and `theta_dyn`. Portable `no_std` compilation is checked on
`wasm32-wasip1 --no-default-features` (bare-metal `*-unknown-none` targets remain unchecked on this
host).

**What it cost**, the tree before against the tree now (x86-64, the i7, 6 cores and 12
threads; `tuning_bias --compare`, the outputs' hashes unchanged in all 282 items). A thread
cost a short call more than it saved, and a long one loses what its threads gave:
`ln_static<1100>` 0.20 to 0.68 to 64 limbs and 0.31 at 120 (the AGM, which one thread's rule
takes), then 1.15 at 300, 1.54 at 500 and 3.17 at 1040; `exp_static<1100>` 0.22 at 120, 0.72 at
300, 1.05 at 500, 2.31 at 1040; `ln2_static<1100>` past its table 3.1 to 3.2;
`pi_static<1100>` 0.86; `agm_static<1024>` 0.93; `ntt_entry_static<8192>` at 4000 by 4000
limbs 1.32. The own float functions as first written (series to 2e-15) cost `mul_static` 3% at 64
limbs, through its model's `powf`, and a short exp 5 to 10% in both families, through the
`log2` its term count asked at every step of its search. They are quick ones to 16 bits now,
`powf` at `std`'s speed, and exp's bound is a table made at compile time, so a short exp is
faster than it was with `std`'s (`trans.md`, "exp"). The whole
table, the dynamic items and the static knobs left stale are in `tuning_implementation.md`,
"Static code without std".

## Measured, 2026-11-17 (M1, 8 threads)

The tree before (`004f49c`) against this one. The machine was in interactive use, so ratios are
paired over alternated runs. "Outside" is a caller that never calls `set_threads`, "member" one
that called `set_threads(0)`.

- **Outputs.** All 227 `tuning_bias` items hash as before: outside, as a member, under
  `RAYON_NUM_THREADS=1` and after `set_threads(1)`.
- **Outside, every CPU: unchanged.** `tuning_bias --compare`, before against now: 1.000 over 227
  items (0.9996 over 6 pairs, 1.0011 over 8). The one item past 3% is `mul_dyn` 100×100 (0.88
  and 0.91), which has no parallel code on its path and has moved 10 to 15% between builds of
  unchanged code before; between one executable and itself as a member it reads 1.00. The
  smallest series move 2 to 3% either way between the two executables in every comparison (BBP
  w8 t20 1.02, Engel w8 t30 0.97) and not at all between one executable and itself.
- **A member against outside**, the same executable both ways (`--b-set-threads 0`, 10 pairs):
  0.998 over 227 items, the slowest 1.01. The sections that start near their gates gain
  the hand-off: `exp_dyn` 0.90 at 500 limbs and 0.96 at 300, `mid_mul_static<2048>` at 700 0.95,
  `sqr_static<8192>` at 4000 0.97, the BBP series w700 t5000 0.97, `theta_dyn<5>` at 1200 0.98.
  Large entries, 6 rounds: `exp_dyn` 0.99, 1.00, 1.01 at 2000, 8000 and 30 000 limbs, `ln_dyn`
  0.98 at 2000 and 1.03 [1.01, 1.04] at 8000, a cold π at 20 000 1.00.
- **What a section costs to start.** The tuner's wake probe widened: an Engel tree of t 512-limb
  terms started at a caller's top level, every split forced parallel, against the same tree
  serial. Microseconds a call, median of four runs:

  | terms | serial | split, outside | split, member | | serial, after a pause | split, outside | split, member |
  |---|---|---|---|---|---|---|---|
  | 2 | 0.3 | 12.9 | 0.5 | | 5.4 | 43.5 | 11.1 |
  | 4 | 1.4 | 17.1 | 4.8 | | 12.8 | 71.0 | 22.1 |
  | 8 | 4.5 | 28.2 | 12.9 | | 33.9 | 153 | 120 |
  | 16 | 15.6 | 39.3 | 26.8 | | 95.1 | 203 | 176 |
  | 64 | 117 | 148 | 133 | | 738 | 597 | 564 |
  | 256 | 1180 | 848 | 846 | | 3528 | 2740 | 2636 |

  The hand-off is the 12.4 µs between the first row's two splits. What a member still pays is
  about 3.5 µs for each branch a thief takes, which is what the limb gates are for. "After a
  pause" is 2 ms of sleep before every call: the M1 runs a thread's first milliseconds after a
  sleep several times slow, serial code included (3 times at a millisecond of work here, more
  for less).
- **One thread.** Under `RAYON_NUM_THREADS=1`, before against now (`tuning_bias`, twice: 6 and 8
  pairs): 0.999 over 227 items, with the static entries whose NTT joins used to cross to the
  worker faster: `ln2_static<1100>` 0.94, `ln_static<1100>` at 1040 limbs 0.94,
  `mid_mul_static<2048>` at 700 0.96, `sqr_static<8192>` at 3000 and 4000 0.98 and 0.99.
  `ntt_entry_dyn` itself, 8 rounds: 0.943 at 300 limbs, 0.987 at 1000, 0.996 at 4000, 1.000 for
  a 70 000-limb `mul_dyn`. `set_threads(1)` reads the same as the environment variable to three
  figures.

## Tried and dropped: chili

chili 0.2.1 is a heartbeat scheduler (a port of Spice): a join queues one branch on its own
thread, and a queued branch reaches the pool only where a later join's first branch starts, one
branch a thread each 100 µs. The whole tree was ported to it on 2026-11-17 (a thread-local scope
behind one `join`; the suite passed and all 227 outputs matched) and dropped the same day:

- **Its gain was rayon's hand-off, which `set_threads` removes.** The 2-term tree's split cost
  0.4 µs on chili against rayon's 12.8 from outside and 0.5 as a member.
- **It spreads wide work slowly, and that can't be tuned away.** Three long branches side by
  side got 1.5× where rayon got 2.8×; `exp_dyn` and `ln_dyn` read 1.04 to 1.12 of rayon from
  2000 to 30 000 limbs; large NTT products matched rayon only with an extra promotion point in
  every join (1.13 to 1.18 without). The heartbeat was flat from 10 to 200 µs and no value
  brought the flat shapes near rayon.
- **A scope kept for a thread's life keeps chili's heartbeat thread awake**: 7.4% of a core for
  as long as the process lives. That thread, not the scheduler, was behind chili's large gains
  after a pause: it keeps the cores at speed, so the same serial work after 2 ms of sleep took
  740 to 930 µs with nothing awake and 398 to 409 with a chili scope alive. A measurement with
  pauses in it reads differently in two builds when one of them has a thread that never sleeps.
- No stack size, start handler, thread index or thread-count variable, which the tuner and the
  one-thread mode use; and a `b` branch that unwinds isn't waited for.

A dual system (chili for small sections, rayon for large) was weighed and not built: two pools
can't see each other's load, the joins nest across both, and where chili would be chosen it
reads the same as staying serial (16.4 µs against 15.7 at 16 terms).
