# Parallel sections

The dynamic entries' parallel sections run on rayon's global pool. Static entries' parallelism is
scoped threads (`static_jobs`, `theta_flow_static`), except the static NTT, whose joins are the
dynamic NTT's. The interface is in `utils/mod.rs`.

## The interface

| | |
|---|---|
| `set_threads(n)` | public: starts the pool with `n` threads and makes the calling thread one of them |
| `join(a, b)` | every two-way split: rayon's join, but in turn on a pool of one thread, with both branches marked |
| `join_at(threads, a, b)` | `join` at an explicit thread count, for tests |
| `section(f)` | runs `f` marked as a branch of a parallel section, on whichever thread takes it |
| `in_section()` | doc-hidden: whether a section started here would be nested in another |
| `series::join2(par, a, b)` | `join` behind a gate |

Two rules keep these true:

- **A two-way split is `utils::join`, never `rayon::join`.** The one exception is inside
  `bigbits-ntt` (its own repository), which names nothing of BigBits' and has a `join` of its
  own: rayon's, in turn on a pool of one thread, with no mark. Its branches are a convolution's
  two forward transforms and a radix-3 or radix-5 step's sub-transforms, and nothing under them
  asks `in_section()` (its two readers are in `series.rs`). Code there that came to call back
  into BigBits would need the mark.
- **Any other construct wraps each task in `section` and checks the thread count itself.** There
  are four: `for_each_slot`'s `par_iter` (exp's and ln's chunks, behind `chunks_par`, which
  reads the thread count), `theta_flow_dyn`'s `rayon::scope` (behind the plan's worker count),
  `pi_build`'s `in_place_scope` (which spawns only on two or more threads) and `mul::each_task`'s
  `in_place_scope` (a batch engine's stage, behind `batch.fft_par` or `mul.ntt_par`: the caller
  and a helper for each task past the first take tasks from one queue, each as a branch; on one
  thread they run in turn). The batch's three primes are `join`s (`mul::join3`).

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
and the constants' joins did: their gates read sizes, not the thread count. The NTT crate's own
`join` keeps the rule. π's build went
further and ran its series on that worker beside the root on the caller. The series' trees,
exp's and ln's chunks and theta's dataflow already read the thread count.

The batch engines' stages (merged 2026-11-19) were an `in_place_scope` that read no thread count:
under `RAYON_NUM_THREADS=1` the caller worked beside the lone worker, two threads in a mode that
is to have one (CPU time 1.2 times the wall time over the batch's `tuning_bias` items). They run
in turn now (0.99), which takes a batch past its pool gate 1.3 to 1.6 times as long as it took
on those two threads. The dispatcher's pick priced such a batch by its pooled equation on one
thread until 2026-11-19. It now prices each engine as it will run: past a gate by the pooled
equation only on a pool with a second thread, which it asks only when a shape is past a gate,
as the engines do before they run side by side (`batch_decide`; a batch
under the gates never starts the pool). It came with the batch's third way, whose short
transforms the pooled equation priced far under their time in turn (`mul.md`, "Products
apart"). The products' own equations still read no thread count.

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
