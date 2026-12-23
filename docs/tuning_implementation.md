# Tuning system: record and status

How `tuning_system.md`'s design was built into the crate (started 2026-11-08), what is left, and
the record of what was tried, so it isn't tried again. The design and its rules are in
`tuning_system.md`. This file was a running log of about 3700 lines until 2026-11-13; that log is in
git history at `fee4f90`.

## Status

| Stage | Contents | Status |
|---|---|---|
| 0 | Phase 0: dependencies, the empty `main`, `bz_2_1_cost`'s hidden constants | landed 2026-11-08 |
| 1 | Phase 1 infrastructure: schema types, the shared resolver, `build.rs` codegen, the `tune` feature, tests, the bias harness | landed 2026-11-08 |
| 2–7 | Phase 1 migrations: sqrt; series and bin_split; base and mul; div; consts; theta, agm, exp, ln | landed 2026-11-08/09, outputs identical to `faa9971`, bias within noise |
| P2 | Phase 2: the tuner, measured tables, 12 NN dispatchers, `cargo-bigbits`, the presets | done on the M1 (full thorough `cpu,exact` retune 2026-12-21) and on the i7 (2026-12-22: "The x86 preset", below) |

The M1's preset, `presets/aarch64.toml` (named `aarch64-macos.toml` until 2026-11-13), is now the
2026-12-21 full thorough `cpu,exact` tune on the M1 following the Waves 1–4 audit implementation
(2h 06m 07s + 3m 51s cool `ln_pick` rerun; 0/26 sections dropped, 0 rejected/noisy fits, 0 edges,
0.085% unsettled sweep samples, 0 `status` warnings; `cargo tune check`: **`0.8613 [0.8581,
0.8644]`** vs defaults; all 12 `src/tuning/*_net.in` defaults synced; Grand End-to-End
`tuning_bias --compare` `2f859fa` vs `893a8af`: **`0.9187` (−8.13%) pooled / `0.9197` (−8.03%)
1-thread** over 300 workloads). The earlier 2026-12-19 and 2026-11-13 presets are recorded in
history below. **Don't retune the M1 unprompted.**

## What is left

None of it blocking. The user went through every item on 2026-12-01 (their words under "The
user's decisions, in their words"); an item they did not take up is marked *unaddressed*. Items
resolved by Waves 1–4 (`2026-12-21`) are marked below.

1. ~~**x86**~~ — **Done 2026-12-22** on the i7: the preset, the native timings and what they undid
   are in "The x86 preset (2026-12-22)" below and
   [docs/x86_native_handoff.md](x86_native_handoff.md). Left from it: item 21.
2. **A lower bound from binary splitting's own equation** (its finalize and its root's products)
   would spare the decision the tree's walk where it can't win: 0.3% of the time on unseen series
   past 100 µs. A shortcut computed from the equations, so proposed and not built. *Unaddressed.*
3. ~~**Rect's block length**~~: a network's since 2026-12-01 (`rect_len.net`, the user's word:
   "I think the performance of the block length NN is ok"), 1.46% lost on the unseen against
   the equations' 5.7%, kept short of rule 3's 1%; the series' equations went with it (below,
   "Rect's block length on a network"). Its own thorough runs and the series' tune under its
   lengths ran on 2026-12-02 (below, "The owed runs"): 1.57% on the unseen, no better than the
   default; the series 0.955 end to end. All of it is in the preset (the user, 2026-12-02).
   ~~`BatchEq`~~, read by the batch tuner's baseline alone after that, went the same day on the
   user's word ("remove the equation"), with `hi_mul_buf`'s (below, "The batch's equations
   purged").
4. **Binary splitting's `div1` and `div2` prices** rest on a few series a half at the quick and
   normal levels (historical; fitted equations are purged).
5. ~~**exp's chunk width**~~ — **Resolved 2026-12-21 (`OPT-TRANS-05`, `exp` v5):** split serial
   `exp.dyn_chunk_min_bits` (`64` on M1) vs parallel `exp.dyn_chunk_par_min_bits` (`16` on M1,
   gated behind `chunks_par` / `exp.dyn_chunk_par_work = 2048`), swept independently in
   `sections/trans.rs`.
6. **A chunking FFT for mul** (`mul.md`): the user's, who is working on it (2026-12-01).
7. **mul's fits on unbalanced products.** Schoolbook's equation reads 20% high at a short side of
   3–9 limbs under a long side of 25–99, and 60% under 25. (Division's NR reading `HiEq` for its
   schoolbook high products is moot: NR's equation went on 2026-12-01, when division's pick
   became a network.) *Unaddressed.*
8. **Near ties that flip between retunes:** `div_rem_dyn` 1030/1000 (6% apart on the clock).
9. **Static entries** share `div.bz` and `mul.kara` with the dynamic ones and lose where they cross
   later (`div_rem_static<2048>` 200/100: 10%). Approximate by decision. Their memory handling
   changed on 2026-11-17 (`scratch.md`: uninitialised stack scratch, no zero-filled `[u64; N]`, and
   direct Karatsuba and NTT where static-only variants ran), and **no static value has been
   remeasured since**: every `static_*` cutoff, the static chunk gates of exp and ln (their
   parallel gates went on 2026-12-03 with every static thread: item 20), and the static series
   model, whose fill counts still charge Horner one to three N-limb fills,
   rect 19 and finalize two that no longer happen. Whether to retune the static values, and whether
   to drop those fill counts, is the user's call: still their rework (2026-12-01).
10. **Knuth's inner loop and buffer placement** (`div.md`): up to 2.45× slower at an unlucky
    alignment. A property of the library, not looked into.
11. **The "samples" line at the thorough level** sits on its own 5% warning. A threshold for the
    user to move, if it matters. *Unaddressed.*
12. **Linux core pinning** is compile-checked only.
13. **A warm-up before the tuner's first measurement.** The first launch of a freshly copied tuner
    binary reads its first fit 25–39% high on this Mac. It would change what a tune does: proposed.
    *Unaddressed.*
14. **Not covered by the series' tune:** coefficients past 64 bits, frames past 1024 limbs, trees
    that split across the pool (one fitted gain a thread).
15. **Deferred by the user:** `runtime-tuning` (Phase 4). (`cargo-bigbits`, Phase 3, landed
    2026-12-15.)
    Cosmetic and left: clippy's style notes in `src/tuning`, the preset's repeated evidence comments.
16. **The batch dispatcher's section** (`mul.md`, "The dispatchers"; built 2026-11-16, the
    user's design; **since 2026-12-01 its sweeps alone**, `batch` version 10: the equations below
    went when nothing read them but the network's tuner). Section `batch` (version 8, after `mul`) held its kernel prices (`sqr_dyn`'s
    three tiers, the NTT product and square, and since version 8 `hi_sqr_buf`'s two kernels),
    the paths' equations (term by term, the FFT batch
    on one thread and past its pool gate, the NTT batch), the FFT batch's pool gate, the
    dispatcher's floor and the static side's one cutoff, with a tuner
    (`tuner/sections/batch.rs`), gate items and a random-knob check. **Its values are the
    schema's defaults**, to four figures: the dynamic dispatcher's one-thread side from the
    thorough tune of 2026-11-18 (below, "Windows"), and the pool's side and the static cutoff
    from the second thorough run of 2026-11-17 on version 6's forms. Every target ran on
    them, the M1 too, while the preset had no `batch` section. (Tuned again on 2026-11-20, pool and
    static sides with it and on its callers' batches: "The retune", below. That tune is the
    preset's `batch` section since the same day, its first; the schema's defaults are as they
    were, and x86 runs on them.)

    *Its first caller: binary splitting's dynamic merges (2026-11-17, the user's say:
    "integrate the engine into the binary splitting algorithms"; replaced on 2026-11-19 by
    the fused merge, below).* `batch_products` planned a
    merge's plain products on shared transforms where the dispatcher priced that lower, before
    the merge set up an output; the sums and shifts stayed in the merge. All 237 `tuning_bias` hashes are unchanged and the
    suites pass. Timed against the commit before it, the machine in use: `ln2_dyn` 0.75-0.88
    of its time from 1,500 to 100,000 limbs, `pi_dyn` 0.82-0.91 from 6,000 and 0.96-1.04
    under; the gate's 26 series 1.005 on the geometric mean, four of them 2% slower (a first
    version, which set its outputs up before asking, was 3-6% slower on those: the buffers
    of a declined merge were allocated, zeroed and dropped). `batch` is upstream of
    `bin_split`, `series`, `consts`, `exp` and `ln` since. On the user's say ("Go ahead"), the
    series' equation for binary splitting then priced a merge's products as the merge makes
    them (`SeriesEnv::shared` over `batch_products_ns`: the batch dispatcher's pick and price
    from the parts' lengths, each operand taken as full to its top limb; `series` version 9),
    and the four sections were tuned again into the preset (thorough, 2026-11-17: no fit
    rejected or noisy, no sweep unstable, every swept value the same, binary splitting's fit
    4.1% held out against 3.6%; no `tuning_bias` output changed and their times read 1.001,
    1.001 and 0.997 against the commit before). Left: the series' decision is dearer, 3.6% of a call on average against 2.4%,
    since a merge past the batch's floor is priced through the batch's pick; and a declined
    merge pays that decision too. A lower bound from the batch's own equation would spare
    both (a guard computed from an equation: proposed, not built).

    *Merges with P fused (2026-11-19; the user's say, asked with an estimate of where it
    would lose: "Fuse always").* A dynamic merge past the dispatcher's floor is one call of
    `batch_mul_dyn`, P's two products fused in one output beside Q and Hyper's R
    (`series.md`, "A dynamic merge is one batch"); under the floor (`batch_floored`, asked
    with lengths alone) it keeps its own products and sum. The plan's API went
    (`batch_products`, `BatchProducts`, `batch_products_ns`, `batch_run`'s picks);
    `batch_forms_ns` prices a batch from lengths for the series' equation
    (`SeriesEnv::fused`). All 251 `tuning_bias` hashes are master's outside the pool, as a
    member and on one thread; the suites pass under the preset, the schema's defaults (with
    and without AVX2) and `tune`. Timed against master, the machine in use: gains of 6-17% on
    dense BBP and balanced Hyper trees and on ln 2 and π around 6,000 limbs; losses of 4-33%
    on `exp_dyn` and pooled `ln_dyn` from 8,000 limbs, a BBP tree with a 64-bit shift, and
    the constants from 25,000 (`ln2_dyn` 1.32 at 25,000 on one thread); the gate's series
    1.006. The series' decision is 3.6% of a call, as before. The losses have three causes,
    each timed on root merges (`series.md`): on a pool a transform's size sets the time, so
    the products apart on shared transforms beat the fused batch by 11-62%, and the
    dispatcher has no such route; a fused P passes the FFT's bound at half a product's
    length; and the pick, read on forms no fit takes, is wrong on one thread (the fused FFT
    where term by term is 1.4-1.9 times as fast; the NTT batch at three times term by term).
    **Waited for the retune, and done in it (2026-11-20, below):** `bin_split.dyn_merge_par` had no reader (a merge's side-by-side pair went with
    the plan: the engine's term by term runs in turn) and stayed in the schema, the tuner's
    sweep and the preset; `series` stayed version 9 though its merge prices changed
    (`Shape::merge_parts`), its fitted prices the old counts'. A bump drops a preset
    section to the schema's defaults, and each phase was timed on the values in force.
    **Found, not changed:** the equation's estimate of a node's P (`Shape::part`) counts a
    term's shift for every term, where P has one fewer, so a few-term node at a wide shift
    reads up to a shift's limbs long and can fall on the wrong side of the floor
    (`test_bin_split_parts_count_the_tree` allows for it). The figures above are the fused
    batch's alone: the next entry answers the pool's loss and the FFT's reach.

    *The products apart, and the pick priced as the pool will run it (2026-11-19 and the
    night after; the user's say on the figures above: "add an unfused route to the dispatcher
    but dont attempt to tune it").* `BatchPick::Apart` (`mul.md`, "Products apart"): a
    component in full with a sum in it can run each of its distinct products on an inverse
    transform of its own, from the spectra they share, and then term by term's sums. It has
    no knob and no fit: its price is the FFT batch's own equation at that shape and term by
    term's two pass prices, and it is taken where that is under the fused way's and term by
    term's. FFT only, outputs in full only, dynamic only. **One change with it that was not
    asked for, and was open** (the last entry of this item, below): the pick prices each
    engine as the pool it is on will run it, asking the pool for a second thread once a
    decision and only by a shape past a gate. Without that the third way's short transforms
    were priced side by side on one thread, and a bit-burst-shaped tree went from 1.00 of
    master's time to 1.26 at 8,000 limbs and from 1.12 to 1.39 at 30,000. With both, against
    master: one thread reads 0.88 to 1.01 on every tree and entry timed but π at 1,500 limbs
    (1.07); eight threads 0.78 to 1.04 on ln 2, π and the trees but one (1.14, a
    bit-burst-shaped tree at 8,000, in the noise of ±10%), with `exp_dyn` 1.08 and 1.15 and
    pooled `ln_dyn` 1.05 and 1.12 at 8,000 and 30,000 limbs (not broken down: `series.md`).
    The gate: series 1.006, exp, ln, theta and the AGM 1.004, the batch's own items 1.000,
    no hash of 251 changed in any thread mode; three series are 3.5 to 5% slower, which is
    the series' own decision (4.7 µs where it took 1.9 on one of them) and merges just past
    the floor. **Still not tuned, by the user's word:** nothing here was fitted or swept, and
    the retune's first step (section `batch`, with these forms among its fits' shapes and
    `POOL` and `STATIC` on) is where the pick's remaining misses are to be measured.

    *ln's chain on one batch (2026-11-19, phase 2 of the same plan).* A chain step's two
    products by one chunk, a·n and a·d, are one batch of two windows past the dispatcher's
    floor (`pair_shr_dyn`, `trans.md`), on one transform of a. A step of 10,000-limb
    residuals takes 0.87 of two high products' time on one thread and 0.46 on eight; of
    30,000-limb ones 0.90 and 0.42. Just past the floor the pair goes term by term and a
    step pays the dispatcher's entry (6% of a step of 300-limb residuals). The chain is a
    small part of ln's core, so the core reads 0.99 to 1.00 of its time on one thread from
    100 to 30,000 limbs and 0.93 to 1.01 on eight (±8%), and pooled `ln_dyn` 0.93 at 30,000.
    The static chain is as it was. No `tuning_bias` hash changed.

    *(**Resolved 2026-12-21, Wave 4A**: `OPT-TRANS-11` (`ln` v9) added swept
    `ln.dyn_agm_first_batch` (`224` on M1) + `hi_sqr` in `agm_first_by`, eliminating the 92–220
    limb AGM first-step regression; `OPT-TRANS-14` (`theta` v4) added swept
    `theta.dyn_levels_limbs` (`480` on M1) gating `Theta::levels` and routed 1-thread
    `ThetaMode::Auto` directly to `SERIAL`.)*

    *The AGM's first step on one batch (2026-11-20, phase 3).* In the theta–AGM logarithm
    b1 = θ2θ3 and a1 = (θ2² + θ3²)/2 are one batch of two inputs and two windows past the
    dispatcher's floor (`agm_first_dyn`, `trans.md`), four transforms for six. The step:
    0.93 of its time at 300 limbs, 0.75 from 600 to 3,000, 0.70 from 10,000 on one thread;
    0.52 at 3,000 and 0.39 from 10,000 on eight. The logarithm: 0.986 to 0.994 from 300 to
    3,000 limbs, 1.00 from 10,000. **A band loses:** from the floor (92 limbs) to about 220
    the dispatcher mostly goes term by term, a product and two squares where the step's own
    way is two products, so the step takes 1.04 to 1.32 of its time (0.93 at 190 and 0.78
    from 250, on a transform) and the logarithm 1.004 to 1.014 (100 to 200 limbs). The floor answers "does a transform ever win here among the batch's own
    ways", and this caller's own way is cheaper than the batch's term by term, which the
    floor does not know. **Proposed, not built:** a cutoff of the step's own in section `ln`
    (one number, so a sweep), at the retune, since a new knob bumps `ln` and drops the
    preset's section until it is tuned. (The user, on the band: "Just leave it".)

    *Theta a level a batch (2026-11-20, phase 4).* `ThetaPlan` has each value's level and the
    values in level order; where the dynamic entry would run its plan in order and the frame
    is past the dispatcher's floor, `Theta::levels` runs it by levels, the ops of a level that
    read a value in common as one batch of windows (`trans.md`, "theta"). The plans as they
    are share about 18% of their transforms that way (T = 5: 39 to 32). Three things it took
    to make the level path worth its entry: only ops that share go to the batch (an eight-input
    batch for every level cost 1 to 1.5 µs a call and lost 5 to 28% of theta from 130 to 450
    limbs); a group gets a batch no wider than itself; and the floor is asked a group, with the
    group's widest window. With them, at T = 5 on one thread, theta takes 1.02 to 1.07 of its
    op-by-op time from 150 to 420 limbs (a group past the floor is priced there and still goes
    term by term), 0.97 at 500, 0.94 at 600 and 0.92 to 0.94 from 2,000 to 32,000; the
    logarithm 1.006 to 1.022 from 150 to 300 limbs and 0.990 to 0.996 from 600. **Theta's
    bits now depend on the pool** on such frames: a level's products are the batch's windows,
    a unit off a high product's at most, where an op-by-op run gives the same bits threaded or
    not. Every mode is within a unit of the oracle. The static entry and the threaded dataflow
    are as they were. **Left:** the band from the floor to about 450 limbs is the batch
    dispatcher's own decision on forms its floors were not swept on, which the retune's first
    step takes (a theta level is among the forms it adds); a planner costed in transforms.
    `tune_theta` read T = 5 and 6 as literals and now reads the counts in force.

    *Theta's term count, looked at again (2026-11-20; `ln_agm.md` has the tables).* One
    thread: 5 still, 3 to 6 within 1 to 2%. Eight threads: 10 to 12 where theta is threaded,
    2.6 to 5% of the logarithm over 5, and the series takes 0.38 to 0.49 of the AGM's time
    there, so `ln_dyn` never asks for it: no knob for the pool was proposed. (The user, the
    same day: "You should rerun the T sweep last since it relies on well tuned underlying
    algoirthms. The T shold be thread dependenent." So the retune adds a pool count beside
    `ln.dyn_agm_terms`, read by the thread count, and sweeps both after every other knob is
    in force: the plan's phase 6, step 3.) Two things found
    beside it, for the user: past theta's plan gate one thread runs the `PARALLEL` plan in
    order, which costs nothing at 5 (the plans are one) and 4 to 20% of theta from 6 to 12, so
    the in-order path could take `SERIAL` now that its bits are the batch's anyway, and the
    count is then flat from 5 to 10; and on one thread at 128 and 256 limbs the series takes
    0.89 of the AGM's time on a generic X, under `ln.dyn_agm_limbs` = 32.

    *Rect's powers: zero limbs skipped, and rounds on the batch (2026-11-20, phase 5).* Timed
    alone first, as the plan had it: a chain that skips each power's zero low limbs read 0.48
    to 1.00 of the chain's time and never lost; rounds of four won from an x near the frame's
    length (0.68 to 0.75 from 1,000 limbs) and on a pool from 3,000 limbs (0.21 to 0.55), and
    lost up to 1.6× for a short x on a frame to 1,000 limbs. Shown that, the user: "skip zeros
    and fully use the batch multiplier", and again while it was being built, "impliment the
    zero limb optimization and the batch multiplier compleatly". Built so (`series.md`,
    "Rect's powers"): `rect_step` for both kernels; `rect_powers_dyn` in rounds of up to four,
    x'^j by x'^1..x'^n as one `batch_mul_dyn` with a window an output, wherever the batch's
    floor (`batch_floored` by x'^j's limbs) does not send it term by term; `batch_forms_ns`
    takes the outputs' lengths, and `Shape::rect_powers_parts` prices the steps and the rounds
    as the kernel makes them. End to end against the tree before, with a build of the chain
    alone beside it (`RECT_ROUND` = 1): the zero limbs are 0.85 to 1.00 everywhere; the rounds
    take a series to 0.71 to 0.90 where x is the frame's length and on a pool from 1,000
    limbs, and to 1.03 to 1.16 as dispatched (1.35 at a forced block length) where x is short
    on a frame up to 1,000 limbs, in both thread modes. The gate's 26 series: 0.986 from
    outside the pool and 0.990 on one thread, seven 3 to 15% faster, `geo56 w256 t256 x4096`
    1.10 and `fact w500 t2000 x512` 1.05 slower; exp and ln 0.998. All 251 hashes unchanged in
    the three thread modes. The series' decision reads 4.0% of a call (3.7%), past 5% at 21
    indices (16): a round's price is the batch's pick at each of rect's three candidates.
    What is open is item 18. `series` stays version 9 until the retune.

    *The retune (2026-11-20, phase 6; the user's word: "move on to phase 6", in the order they
    had set, `batch` and then what runs on it).* The tuner first. `sections/batch.rs`'s shapes
    are batches of any counts of inputs and outputs (`Case`, `Batch<I, O>`), so each caller's
    batch is in at its kernel's own forms, counts and windows (`CALLERS`: a BBP and a Hyper
    merge with P fused, ln's chain pair, the AGM's first step, a round of rect's powers, a
    group of a theta level): in every fit where its caller hands it over, in the pool gate's
    sweep, in the floors' (the AGM's step with the dense sets, the rest with the sparse) and
    in the gate (18 items; 269 in all). `POOL` and `STATIC` went: a tune measures both sides.
    Theta's plan gate times `theta_dyn` itself at the gate's two ends. `bin_split.dyn_merge_par`
    was purged (`bin_split` version 4), `series` is version 10, `batch` is upstream of `theta`,
    and `ln` (version 6) has the pool's term count, `ln.dyn_agm_par_terms`. Two faults were
    found on the way: a floor's sweep read later with its batches shared among more form sets
    (it now takes as many a set), and `tune` set its live values from the output file alone
    ("Lessons": the second `batch` run was void by it).

    The tunes, each thorough, a section a run with a rest of four minutes before it, into the
    machine's file (`presets/local.toml`; the preset is not written). Held-out rms a fit:

    - *`batch`* (the first and third runs agree): the squares 4.0, 1.9 and 3.6%, `hi_sqr_buf`'s
      two 2.7 and 1.8%; term by term 2.2% (the callers' shapes 1.9%); the FFT batch on one
      thread 3.5% (2.4%) and past its gate 5.6%, NOISY as before (the family 4.9%, the callers
      7.0%: item 19, k); the NTT square 3.6%, product 4.1%, batch 4.8% (the merges 3.5%).
      `batch.fft_par` 8192 (6912), the floors 91 and 181 (91 and 129), `batch.static_ntt`
      3074 (the same; 44 of its sweep's 210 samples unsettled). Its gate reads 0.991 against
      the schema's defaults.
    - *`bin_split`*: Engel's leaf 48 limbs (64), the static BBP leaf 128 (192), the wake
      14.1 µs (14.8); `dyn_hyper_leaf_terms` 64 (the M1's was 32) and `dyn_par_work` 1,048,576
      (524,288) kept from the schema's defaults, which costs a tree of wide terms 1.2 to 2.5
      times (item 19, m).
    - *`series`* (25 minutes): Horner 3.2%, binary splitting 4.4%, rect 6.3%, NOISY (item 19,
      l); `series.small` 221 change points over 8 kinds; the guard's two knobs the same; the
      decision 3.4% of a call, past 5% at 14 indices.
    - *`theta`*, *`exp`*: every value the same. *`ln`*: the chunk gate 768 (1280), the cut 32
      and the pool's bound 129 the same, and both term counts 5 (the pool's swept at 64, 96 and
      128 limbs, where `ln_dyn` takes the AGM on a pool).

    Against master (the preset's values, `batch` on the schema's defaults): `tuning_bias
    --compare` on one list of 269 items, and scratch programs past its sizes in fresh
    processes in turn, six rounds; time over master's.

    | | One thread | From outside the pool |
    |---|---|---|
    | The gate's `batch` items (42) | 0.994 | 0.995 |
    | its series (26) | 0.978 | 0.985 |
    | its constants (4) | 0.999 | 0.998 |
    | exp, ln, theta, the AGM (48) | 0.996 | 1.002 |
    | `ln2_dyn`, 1,500 to 100,000 limbs | 0.97, 0.92, 0.98, 0.96 | 1.01, 0.94, 1.00, 0.97 |
    | `pi_dyn`, the same | 1.10, 1.03, 0.99, 1.00 | 1.01, 0.89, 0.92, 1.00 |
    | `exp_dyn`, 2,000, 8,000, 30,000 | 0.93, 0.89, 0.88 | 0.99, 1.00, 0.99 |
    | `ln_dyn`, 100 to 30,000 | 1.03, 1.02, 1.02, 0.99, 0.99, 0.99, 0.99 | 1.02, 1.03, 1.01, 1.02, 1.02, 0.99, 1.00 |
    | `ln_agm_dyn_at::<5>`, 100 to 10,000 | 1.02, 1.01, 1.01, 0.99, 0.99, 0.99 | the same |
    | A dense BBP tree, 2,000, 8,000, 30,000 | 0.92, 0.89, 0.88 | 1.05, 0.92, 0.92 |
    | A BBP tree at a 6-bit shift | 0.96, 0.90, 0.91 | 0.92, 0.92, 0.90 |
    | at a 64-bit shift | 1.01, 0.95, 0.95 | 1.03, 0.92, 0.96 |
    | An Engel tree | 1.00, 1.00, 0.99 | 0.93, 0.99, 1.03 |
    | A balanced Hyper tree | 0.95, 0.93, 0.92 | 0.92, 0.76, 0.76 |
    | A Hyper tree with a 4-limb x | 1.02, 0.99, 0.91 | 1.02, 1.14 (±19%), 0.85 |
    | with a 32-limb x, 8,000 and 30,000 | 1.46, 1.23 | 2.46, 1.33 |
    | Rect as dispatched, a short x on a frame to 1,000 | 0.92 to 1.16 | 0.91 to 1.16 |

    No output changed: every hash of the list is master's in both modes, the windows' and the
    approximate entries' too. What is slower is in item 19, each with its cause as far as it
    is known: the tree with a 32-limb x is two of `bin_split`'s values (m), not the batch;
    rect with a short x is its rounds (g); π at 1,500 limbs on one thread is still not
    explained (b). The loss the fused merges brought on a pool (`exp_dyn` and `ln_dyn` from
    8,000 limbs, 1.05 to 1.15) is gone. The suites pass under these values, under the
    schema's defaults on the x86 target (with and without AVX2) and under `tune`.
    **The preset, on the user's word the same day** ("Do 1 and with 2 write the presets and
    commit and merge to master"). `bin_split`, `series` and `ln` are of new versions, so
    without the tune in the preset its sections of those names would fall through to the
    schema's defaults (`series` with no table: its entry reads the equations at 252 of the
    indices `cargo tune dispatch` tries, 13.9% of a call). The six sections were written into
    `presets/aarch64.toml` by hand from the machine's file, a section's block for a section's
    block (no command of the tuner moves a file's sections into the preset, and
    `--write-preset` measures them again), `batch` as the preset's first section of that
    name. With them, `bin_split.dyn_hyper_leaf_terms` and `bin_split.dyn_par_work` were put
    back by hand to the M1's values of 2026-11-17, 32 and 524,288, each with what happened as
    its evidence (item 19, m). `series` was tuned under the other two and records their hash,
    so every build warns once that `[series]` was tuned on other upstream values and keeps
    them: the sections after `bin_split` are not tuned again, as the user plans to replace
    the fits ("The user's decisions"). The debug and `tune` suites and the thread tests pass
    on the preset alone, and every `tuning_bias` hash is as it was. Merged to master the
    same day. The static batch's transforms run whole (the bullet under "The merge", below)
    came onto master after it, on the user's word ("bring batch static whole onto the master
    branch"): `batch.static_ntt` (3074) was swept hours before, on the static batch that
    still wrapped, and was not swept again.

    *The floor (version 7, 2026-11-17; the user's say: "a simple if statment of the size where
    it is always faster to send the multiplies to individual algorithms", in place of a
    table).* `batch.terms_to`: a component whose longest input in use has at most that many
    limbs, and no more terms than transforms, goes term by term with no shape and no price
    (`batch_terms_at`; `mul.md`, "The dispatchers", has the crossings by density that the
    second condition is for). Swept by `floor_sweep_whole`, a rule of its own: the largest size
    up to which the unpriced side never loses by more than the tie band, on the least of two
    measurements. **90 limbs**, in each of five thorough runs; the first loss is at 92 (six
    products in two outputs, 8%). (91 since 2026-11-18, in each of four runs of a sweep that
    takes batches with windows as well: "Windows", below.) `cutoff_sweep_whole`, tried first, read 110 twice: the cut
    that loses least takes that 8% to save the decision around it. One measurement alone read
    26 to 70 in three of the five, one slow sample each, which is why the rule takes the
    least. The dispatcher's own cost under the floor went from 0.26-0.33 µs to 0.12-0.15, and
    `tuning_bias --compare` reads `triple 24` at 0.87 and `complex 60` at 0.93 of their times
    before it (0.969 on the geometric mean; the new binary against itself 1.001). Checked: the
    debug suite (626), the `tune` suite (640) and the debug suite under the schema's defaults
    on the x86 target (626) pass, and all 237 `tuning_bias` hashes are unchanged.
    The fits' values were not taken again. Of version 7's five runs only the first was on a
    quiet machine (mains, its fit probes' passes 2.4% apart): every fit inside the line but the
    NTT product's at 5.1%, the price past the gate 4.9%, the one-thread FFT prices and the
    light kernels within 1% of the installed values, the pooled ones within 2-13%. The other
    four were made with the load average at 4 to 13 from other work: the passes 3.4% to 35%
    apart, the gate read 20480 once and unstable once, and their pooled and NTT fits are not
    readings of anything. The floor read 90 through all of it.

    *The FFT batch's two prices changed (versions 5 and 6, 2026-11-17; the user's say, to the
    forms proposed for the two fits over the line).* The tuner now sweeps the gate first; fits
    the one-thread equation on the shapes under it, from transforms of more than 128 points,
    at a price for each odd part of the transform's size and a price a point for the inputs'
    transforms and for the outputs'; and fits the price past the gate as the lesser of the
    one-thread price plus a wait and the side-by-side equation (`fit_lesser`). Version 6's two
    thorough runs, each alone after a rest, the second installed (held out): `sqr_buf` 4.2% and
    4.2%, the Karatsuba square 2.0% and 1.9%, the FFT square 3.8% and 3.7%, term by term 3.6%
    and 3.5%, the NTT square 3.7% and 3.5%, the NTT product 4.1% and 4.0%, the NTT batch 4.4%
    and 4.0%, **the FFT batch on one thread 3.1% and 3.3%, and past its gate 5.3% and 4.9%**
    (at the line: "Marked problems"). `batch.fft_par` read 6912 and `batch.static_ntt` 3074
    again. Version 5 was the five prices and the lesser without the two prices a point or the
    floor: 6.2% and 5.4%, where a replay had read 4.5% and 4.6-4.7% ("Marked problems" has
    why). The machine was in use through all four runs, and on battery (94-97%, low-power mode
    off) for version 6's; the light kernels read 2-4% faster there than on mains the night
    before, so nothing was throttled.
    Checked on the installed values: the debug suite and the `tune` suite pass, as does the
    debug suite under the schema's defaults on the x86 target; all 237 `tuning_bias` hashes are
    unchanged; `--compare` on `batch` against the tree of the retune below reads 1.007 on the
    geometric mean with the new binary against itself at 1.006 (a first run read 1.032, with
    `triple 100` at 1.085: noise, on a machine in use); and a², ab, b² timed on both paths at
    ten lengths from 60 to 400 limbs takes the faster one at all ten, where the prices before
    took the slower at one (260 limbs, by 4%). Not timed again: the picks from 18,000 to 60,000
    limbs, which read no FFT equation.

    *The retune with the engines on the pool (version 4, 2026-11-16; the user's say: "a full
    retune of the batch engine with the changes").* Six thorough runs, each alone after a
    five-minute rest, into scratch files; the last two on the stage driver now in use. Held
    out, those two: `sqr_buf` 4.0% and 4.4%, the Karatsuba square 2.0% and 1.9%, the FFT square
    3.8% and 3.8%, the NTT square 3.8% and 3.4%, the NTT product 4.0% and 3.4%, term by term
    3.4% and 3.4%, the NTT batch 3.6% and 3.6%, the FFT batch on one thread 4.9% and 5.0%, the
    FFT batch side by side 5.3% and 5.3%: the last two are marked ("Marked problems").
    `batch.fft_par` read 6912 and `batch.static_ntt` 3074 in all six. In the four runs before
    them the NTT product read over the line twice (5.1% and 5.3%, its passes 3-5% apart) and
    the NTT batch once (5.6%). The tuner's gate read the tuned values 0.997 and 0.999 of the
    ones before them. What moved against the fit they replace: `fft_call` 452 → 307 ns and
    `fft_term` 169 → 109 (the forms read once into `BatchLive`), the NTT product's prices down
    9-14% and the square's 11-19%, `ntt_coef` 12.95 → 0.79 (the shorter CRT), and the NTT
    batch's transforms now at two prices, in turn and beside (`ntt_transform_*`,
    `ntt_side_*`).
    Checked after it (2026-11-16): the debug suite and the `tune` suite pass, all 237
    `tuning_bias` hashes are the tree's before the retune, and `--compare` on `batch` against
    that tree reads 0.972 on the geometric mean (0.90 at `triple 2000` and `complex 1500`, 0.94
    at `triple 12000`, the rest within 1%).

    *The first fit (versions 2 and 3), with the engines on one thread.* Every fit was inside
    5% held out at the thorough level, the standard (`tuning_system.md`, "Acceptance").
    Two thorough runs on the final forms, each alone (held out): `sqr_buf`
    3.9% and 4.0%, the Karatsuba square 2.1% and 2.0%, the FFT square 3.7% and 3.6%, the NTT
    square 3.3% and 3.0%, the NTT product 3.5% and 4.0%, term by term 3.2% and 3.5%, the FFT
    batch 4.5% and 4.6%, the NTT batch 4.2% and 4.1%. `batch.static_ntt` read 3074 at N = 8192
    in every run, and the gate 0.72-0.73 against the guesses the schema held until then. The
    tuned file against the new defaults reads 1.00 (`cargo tune check --file`).
    How the forms got there (2026-11-16, every run into a scratch file):
    - *First revision*, on the user's say: per-radix stage prices for the NTT, a constant a call
      in place of the FFT batch's price a point a term, a term a row for `sqr_buf`, and the NTT
      batch fitted only where the FFT isn't sound, which is where its equation is read (53.5%
      held out became 4.8%).
    - *Second revision*: a price of its own for an NTT stage in a power-of-two size
      (`ntt_*_pow2`). `ntt_2` runs such a size whole on one thread, where an odd factor hands
      its parts to the pool; three such shapes missed by 20% while the other 124 fitted at 4.4%.
      A scatter lands on few of them, so each NTT design pins some. And a constant a term for
      the FFT batch (`fft_term`): 5.7% became 4.5%. A constant a transform instead read 4.7%,
      and 6.0% against 5.1% on a form set left out of the fit.
    - *The order*: the light fits run ahead of the NTT fits. Term by term read 7.8-8.2% behind
      them and 3.2-3.5% ahead.
    - *The held-out half*: `design` held out by rounds of the six form sets, and six steps of
      the scatter move the size half its range, so the halves sat at different sizes (medians
      296 and 916 limbs at normal) and the FFT batch read 9.4% held out against 4.5% fitted
      there. It now holds out alternate sizes within a set (the same timings replayed: 4.0% and
      5.4%).
    Tried and left: a price for the FFT's work by its size's odd part (4.2%; split again at
    1024 points, ten prices, 3.8%). Under about 1,000 points the residual follows the exact size
    (-9% to +6%), which `fft_transform_work` does not model; the FFT batch meets term by term at
    a few hundred limbs, where the fit is within 2-5%.
    The machine: a run started seconds after two others read every kernel 8-10% slow and
    rejected term by term. The Air has no fan, so heat is the likely cause; it wasn't tested.
    Run a level alone, after a rest.
    Left with it: a `batch` section in the preset, on the user's say (the defaults are this
    machine's fit until then); `sqr_school_shift`, which solved negative in every run and is 0;
    the dispatcher's own cost where it is still over `tables::SHARE`'s 5%: under about 48
    limbs, 0.12-0.15 µs of the entry's fixed work with no decision in it since the floor, and at
    96 limbs, just past the floor, 4.0-5.8% (`mul.md`, "The dispatchers"; it was 0.26-0.33 µs
    and over 5% under 64-96 limbs before the floor, and about 1 µs and 130-160 limbs until the
    forms were read once into `BatchLive`, 2026-11-16); `cargo tune dispatch` does not check
    this dispatcher; its picks between the FFT
    batch's limit and 65,533 limbs, where before the retune it went term by term at 6 of 36
    points from 18,000 to 60,000 limbs with the NTT batch 13-68% faster (a² + b² + c² + d² at
    24,000, 32,000, 40,000 and 60,000; the bit-shifted set at 50,000 and 60,000) and after it
    at one, a² + b² + c² + d² at 32,000, where the NTT batch is 9% faster on the median of 60
    calls (the other five are 1.3-1.7 times as fast as they were): the heat, below; the
    static sweep's "samples unsettled" warning, about a
    fifth of its samples at every level, with the cutoff the same each time; the NTT engines
    read `mul.ntt_par_conv` as it is, a knob swept through the NTT products and not through a
    batch (rule 7 would add batch shapes to its sweep; since 2026-12-03 the knob is gone and
    the NTT's pool floor is section `ntt`'s, swept through batches as well as products).
    The engines on the pool (built 2026-11-16 on the user's say, after scratch prototypes; the
    outputs are the serial engines' bit for bit, and every case of `test_batch.rs` runs both
    ways):
    - *The FFT batch's transforms*, behind `batch.fft_par` (a swept gate, on the points handed
      to the pool since version 4; on the points of one transform in version 3, where a
      normal-level sweep over seven batches put it at 2048, wrong for batches of few tasks, up
      to 57% slower than one thread): an input's forward transform a task, and then an
      output's sum, inverse and write. Against the engine on one thread, on the M1 (six form
      sets, the least of several samples): 1.0-1.6 times its speed at 512 limbs, 1.2-1.7 at
      1,024, 1.4-2.1 at 2,048, 1.6-2.6 at 4,096, 1.8-3.0 at 8,192 and 1.9-2.9 at 16,384. The
      plans and twiddles leave `FFT_CACHE` as handles before the tasks start (`prep_shared`): a
      thread waiting in the pool can run another FFT, which the NTT's tables already allowed
      for.
    - *The NTT batch's forwards and outputs within a prime*, past `mul.ntt_par` points (the gate
      of a product's two forward transforms), *and each output's CRT and write*, past it in
      limbs of span: 1.3-1.8 times the engine's speed with those stages on one thread at 3,000
      limbs and 1.2-1.6 from 8,000 to 131,072. Before, a prime's share was one thread's (3 of
      the 8 cores busy) and the CRT and the write ran one output after another. `mul.ntt_par`
      is swept through the NTT products and not through a batch, as `mul.ntt_par_conv` is.
      (To 2026-12-03. On the NTT crate's plans the stages are still `each_task`'s, behind the
      tuning's `pool_from` on one transform's points, and nothing has been timed against one
      thread again.)
    - *The stage driver* (`each_task`). Three were timed, alternated over twelve paired rounds
      on five form sets at 600 to 12,000 limbs. (a) `rayon::scope` with every task spawned
      (version 3): the caller sleeps until a pool thread wakes, 38% slower than (c) at two
      inputs of 600 limbs. (b) `in_place_scope`, the last task on the caller and the others
      spawned: the caller then waits for them. (c) In use: the caller and a helper for each
      task past the first take tasks from one queue until none is left. (c) is 1.4% faster
      than (b) on the mean (4-8% for four inputs at 600 to 2,000 limbs, level elsewhere) and
      7% faster than (a), and the gate's sweep, which lost 0.2-0.4% on the mean and 6-12% at
      worst on (b), loses nothing on (c). Not understood, and left: four-input batches at
      3,000 to 6,000 limbs are 3-8% slower on (b) and (c) alike than on (a).

    **Left with them:**
    - *The heat of a section's own tune.* On this fanless machine a thorough tune of `batch`
      started cool is about 17% slower by its last fit than at its first, with no thermal
      warning (`pmset -g therm`). The NTT batch's fit is the last: the tuner read its 138
      shapes a median 1.17 times what a scratch harness reads on a rested machine (1.15 to
      1.18 over six timings of the set), and 1.00 times what the same harness reads after
      150 s of the NTT batch on every core (0.98 and 0.97 as it went on heating). Ruled out
      first, each within 4%: the tune build against a normal one, fat LTO against none, the
      tuner's pool (its workers' QoS class), a shape timed alone against one call a shape in a
      changing order, and all the shapes' operands held at once. After 100 s of load the NTT
      batch and term by term were each 6% slower. So each equation is right for the machine
      as it was when its fit ran, and the paths fitted late are priced high against the ones
      fitted early: the NTT kernels by 7-12% from 40,000 limbs (within 5% at 24,000 and
      32,000), the NTT batch by 12-27%, where term by term's price is within 4% of a rested
      harness. The dispatcher leans to term by term by that much wherever a single product is
      on the FFT and the batch on the NTT, which is the one pick left wrong above.
      Starting hot is no steadier. A thorough run begun after five minutes of the NTT batch
      on every core (into a scratch file, not installed) read `sqr_buf` and the Karatsuba
      square as the rested run did (their leading constants within 2%, their passes 8-9%
      apart as the machine cooled under those light fits), the FFT square, the FFT batch and
      the NTT kernels 8-17% over it, the NTT batch about 10% over the rested run's reading,
      itself a hot one, term by term's passes 54-78% over and REJECTED at 7.1%, and the FFT
      batch 5.5% on one thread and 6.3% side by side: the machine's speed follows the load of
      the fit that is running, and the pick doesn't move. Was open, the user's call
      (rule 12 is the user's, and the tuner's thermometer was taken out on purpose): leave
      it, at one pick in 36 and 9%; or have the tuner rest before its pooled fits, so that
      every fit of a section is read on a rested machine. **The rest, 2026-12-01** (the
      user's answer "Reset.", read as the rest): the section reads its reference probe as it
      starts (`batch::reference`, which the pick network's council reads too: term by term
      on a complex form of 512 limbs, on one thread), and before each fit and sweep after the
      light square fits rests in steps of 5 s while the probe reads over 5% above that
      (`measure::rest`, the council's own wait), at most 300 s at thorough and 60 s
      otherwise, printing each rest. A section tuned after another heavy one starts warm and
      rests less. Not yet run in a thorough tune. (Since 2026-12-01 the section has no fits: it
      rests before each sweep after the first.)
    - *The FFT batch's price past its gate*, at the line (5.3% and 4.9%) on a machine in use,
      which the user has taken as it is ("Marked problems").
    - *The NTT batch under `mul.ntt_par`*: rule 7 would add batch shapes to that knob's sweep.
      (Answered 2026-12-03 by the knob's going: section `ntt`'s loads are products, squares,
      middle products and batches.)
    - *The carried limb is transformed* (2026-11-18, the user's say; `mul.md`, "The limb a
      pre-shift carries into"). The section's equations were fitted while such a limb was left
      out of the transform where it changed the size, and put back in passes as the output was
      written. Of the family's six form sets one pre-shifts (shifts with bits). Its batches at
      lengths that just fill a transform now take the next size, which the equations price
      from the shape as before. The fits have not been run again.
    - *Windows* (2026-11-18, the user's design; `mul.md`, "Windows"). `batch_mul_dyn` takes an
      output shorter than `batch_out_lens` as a high product, cuts each input once to what the
      windows need, and picks between the cut inputs' batch and term by term through
      `hi_mul_dyn` and `hi_sqr_dyn`. `batch` is version 8 with six prices for `hi_sqr_buf`'s
      kernels and their fits (`fit_hi_square`).
      *The one-thread fits take windows* (the same day, on the user's go-ahead for a tune
      limited to that side). Term by term's fit takes as many batches again with windows of a
      tenth to 95% of each output, those whose cut batch is past the floor, where a pick reads
      the price. The FFT batch's fit under its gate takes half as many again, and the floor's
      sweep half as many again by the cut batch's longest input. Windows run on the engines
      alone, as batches in full do: term by term from the windows' floors
      (`batch_mul_terms_from_dyn`), the FFT batch on the cut inputs. What the dispatcher does
      around an engine for a window is the same whichever it picks, so it is in neither price
      (timed through the dispatcher, term by term's small windows read 5-24% under their
      times). A guarded product's guard limbs are counted with the passes that have bits,
      which are `add_mul` passes as theirs are (`terms_parts_of`), so `terms_add_mul` is
      fitted to both. The gate has nine windowed items (`batch window ...`, not exact ones).
      *Tuned* (2026-11-18, the user's say: "just tune the dynamic section single threaded").
      Two thorough runs of that side, the M1 in use at a load of 2 to 3; the first's values
      are the schema's defaults since. Every fit is accepted in both, held out: `hi_sqr_buf`
      by rows 2.9% and by columns 1.9% (2.0% in the second), their first measurement; term by
      term 4.0% over 358 shapes (in full 5.1% over 192: 10.1% over the 37 with inputs under
      60 limbs, 2.8% over the rest; windows 2.6% over 166); the FFT batch on one thread 3.5%
      over 267 (in full 3.2%, windows' cut batches 4.0% over 61); the squares 4.0%, 2.0% and
      3.7%. The two runs' values agree within 3.2%. The floor reads 91 limbs over 174 sizes, on each measurement of each run
      (90 before, in full only). The gate reads 0.9976 [0.9939, 1.0014] and 0.9990 [0.9969,
      1.0011] over 97 workloads. Against the values before: term by term's passes 1.102 and
      0.68 a limb for 0.8249 and 0.913, the pass with bits now fitted with the guard limbs'
      passes; the FFT batch's transforms about a fifth dearer a unit and its points a quarter
      to a third cheaper (the two are close to collinear: condition 5e1), which is 1 to 3%
      more at the sizes fitted and about 5% more at 2,000-limb inputs, past them. The file, the fits'
      dumps and both logs are in `target/tuning/batch_dynamic_2026-11-18/`.
      *The pick on windows*, timed outside the tuner on one thread, under the values in
      force: 240 batches of three form sets (a square and a product, a complex product, ten
      products in two outputs), inputs of 100 to 5,000 limbs with the second pair as long or
      half, every output a window of 15% to 95%, each way forced through the dispatcher. The
      pick takes the slower way at 3 of them and loses 0.01% of the time on average, 1.8% at
      worst.
      *Against the tree before the batch work* (`tuning_bias`, normal builds, `d37862e`): all
      237 hashes the same; the batch's ten items 1.005 on the geometric mean, with
      `triple 24` 1.052 [1.047, 1.058] and `complex 60` 1.013 [1.008, 1.017], the entry's own
      work now that it reads its outputs' lengths; the series' 26 items 0.998, the constants'
      0.999.
      *A review of the branch for reuse, simplification and wasted work* (2026-11-18), applied
      where it changed no result, no knob and no fitted form. The call's live terms are built
      once and give its outputs' lengths, so a call in full walks its forms twice and not
      three times; a component that is the whole batch is not copied; a product is priced at
      one evaluation of its equations (`dyn_large_priced`); `batch_products` and
      `batch_products_ns` are one walk (`batch_products_plan`), and a plan refuses operands
      other than the ones it was made for (the plan and its three names went on 2026-11-19,
      with the merges' fused P). Against the build before it: `triple 24` 0.973 and
      0.980, `complex 60` 0.990 and 0.988, the 19 batch items 0.994 and 0.999, products 0.997
      and 1.001, series 0.999, all 246 hashes the same. Against `d37862e`: `triple 24` 1.034
      [1.026, 1.042] and `complex 60` 0.998. (Two schoolbook `hi_sqr_dyn` items read 1-2%
      slower and `mul_dyn 100x100` 7-11% faster on kernels no line of it touched: the
      binary's layout.) That review proposed four changes it left for the user, who took three
      ("implement the first 3 but not the 4th", 2026-11-18). The fourth is not built: a field
      on a gate item for its exactness, in place of the prefix of its name (`check::exact`),
      which the windowed items are named around.
      *One batch for a call with windows* (the first). Term by term runs the cut inputs'
      batch, each output from its floor in that batch (`BatchWindows::floor`), where it had
      multiplied the call's own inputs from the call's floors. The second description of a
      call (`BatchTerms`), the flag for which way an output was made and the origin chosen
      after the run are gone, and term by term's price is `terms_parts_of` on the cut batch.
      A window made term by term is the cut inputs' form from its floor up, within the same
      unit.
      *A product made in its output* (the second; `batch_direct`, `mul.md`, "Term by term").
      The first output with no term yet that has a product at a whole-limb shift, from the
      limb it is made from, takes the product as its own limbs; a first product under a
      minus sign leaves its output holding the sum negated to the end. The equation counts no
      pass for that use.
      *Term by term's form, revised once.* The first thorough run on the form as it was
      REJECTED it: 5.7% over 356 shapes, 5.5% held out over 176. In full 7.4% over 192
      (19.0% over the 25 with inputs under 40 limbs, 13% low on the mean; 5.8% over the 21
      from 40 to 90; 2.1 to 2.8% from 91), and 2.6% over the 164 windows' cut batches. Every
      large miss is a batch whose products are all made in their outputs (a², a b, b² and the
      one product: 64 batches with no pass left), which the equation priced at its products'
      own prices and nothing else; until then the two prices a limb had carried the kernel's
      fixed work. Refitted outside the tuner on that run's timings (`refit_offline.py`,
      beside the dumps): a constant a call 2.7% held out (worst shape 9.8%), a constant a
      product 2.9%, both 2.4% (worst 6.4%). The user took both ("Product + call"):
      `terms_product` and `terms_call`, `batch` version 9.
      *A second floor* (the third; `batch.sparse_to`, `mul.md`, "The second floor"). For a
      component with at most half as many terms as transforms, swept as the first floor is
      on three such form sets to 1,200 limbs, the other floor at 0 in each sweep. The gate has
      five such items (`batch_mul_dyn pair ...`, `chain ...`).
      *Tuned* (the same day; two thorough runs of the one-thread side on the revised form,
      the M1 in use at a load of 2 to 4, on mains; the first's values are the schema's
      defaults). Every fit is accepted in both, held out: term by term 2.3% and 2.4% over 176
      of 356 (worst shape 6.4% and 6.1%), at 0.27 and 0.64 ns a limb of a pass, 19 ns a
      product and 44 ns a call (1.10 and 0.68 a limb before, with every use a pass); the FFT
      batch on one thread 3.4% over 132 of 267 in both; the squares 4.3%, 1.7% and 3.7%
      (4.6%, 2.0%, 3.7%); `hi_sqr_buf` by rows 2.7% (2.9%) and by columns 1.8%. The runs'
      values agree within 3% but for three small constants (`terms_add` 0.273 and 0.317,
      `hi_sqr_rows_shift` by 9%, `fft_call` by 10%). The floors read 91 and 129 limbs in
      both (the second 129 and 121 on the two measurements of one run), and the gate 1.0004
      [0.9981, 1.0028] and 1.0001 [0.9975, 1.0026] over 102 workloads. The file, the fits'
      dumps and the three logs are in `target/tuning/batch_direct_2026-11-18/`.
      *Against the build before these three* (`tuning_bias`, normal builds): all 246 hashes
      the same, and all 237 of `d37862e`'s. The 19 batch items 0.970: `triple 24` 0.934
      [0.928, 0.939], `triple 100` 0.958, `complex 60` 0.979, `window triple 60 top 60`
      0.952, `batch_mul_static<4200> triple 40` 0.72 [0.69, 0.75] (0.74 before the tune;
      the static path makes its products in its outputs too), `triple 400` 1.006 [1.002,
      1.009]. Against `d37862e`: the ten batch items 0.946, `triple 24` 0.962 [0.957, 0.968]
      where it was 1.034. The second floor alone, against the same build with it at 91:
      `pair 110` 0.976 [0.971, 0.980], `chain 120` 0.980 [0.942, 1.020]. The series' 26
      items 0.999, the constants' four 1.004, exp's, ln's and theta's 48 0.999, mul's 45
      1.006 and 0.999 (two readings; `sqr_static<8192> 60` 1.25 and 1.00, on code no line of
      this touched). One series item is slower, `hyper geo8 w256 t64 x1024` at 1.022 [1.016,
      1.028]: 1.002 with the new code on the values before, 1.015 [1.011, 1.020] from the
      values, 1.001 from the second floor alone. *The pick on windows*, timed again as
      above on the 240 batches: the slower way at 5, each within 3.3%, and 0.04% of the time
      lost on the mean (3 of 240, 0.01% and 1.8% before).
      **Left for the user, found by the second floor's sweep and that A/B:**
      (i) *No fit takes a batch as sparse as the library's one caller's.* The fits' six form
      sets all have more than half as many terms as transforms; a merge's groups have half
      or fewer. Past the second floor the pick, scored on the sweep's own 152 batches, loses
      0.9% on the mean and takes a transform where term by term is 10 to 23% faster at four,
      the same four in both runs: the chain of three (a d, b c, b d) at 408 × 338, 416 × 290
      and 451 × 284 limbs, and at 582 × 358 under a window of 38%. Proposed: the three sparse
      sets among the fits' form sets (rule 3, the shapes an equation is read for), then the
      section again. (Done another way on 2026-11-20: the fits take the callers' own
      batches, five of whose six sets are that sparse. The chain of three with unequal
      operands is still the pick's worst past the floor, 20% at one batch: "The retune".)
      (ii) *`hi_alg` reads the window alone.* `hi_mul_dyn` takes `hi_mul_buf` for any window
      up to `mul.dyn_partial_mul` limbs (244), also where the window is nearly the whole of
      a product past Karatsuba's cutoff: a b + c d at 130 limbs under a window of 92% is 17%
      slower term by term than on a transform, and that one batch cuts the second floor at
      129 where batches in full first lose at 224. The decision is `mul`'s; a rule there for
      a window that is most of its product would be a design and a sweep of its own.
      (iii) *The one slower series item* is the new prices' pick: term by term's price of
      plain products is now their own and two constants, where it carried a pass a product,
      so a merge near the line goes to its own products where the shared transform was the
      faster. The FFT batch's price past its gate waits for the pool's side's tune (below), and
      the series' sections for their retune.
      *A split by outputs, not built* (the user's say, 2026-11-18: "just keep it as is"). A
      component goes whole to its transforms or whole term by term. With one output in full
      and another a narrow window, sending the window term by term and the rest to the
      transforms would take 0.79 to 0.93 of the better of today's two ways at a window of 5%
      (inputs from 250 limbs), 0.88 to 1.05 at 15%, and lose from 30% up (`mul.md`,
      "Windows"). No caller has such a batch yet.
      **Left:** the FFT batch's price past its gate reads the one-thread equation as one of
      its two sides (`batch_fft_pool_ns`) and was fitted against the one before this tune, so
      that side sits about 5% higher at 2,000-limb inputs until the pool's side is fitted
      again; the gates above saw no loss from it. `HiEq`, mul's, is read
      here at windows that aren't the long operand's length, where its fit has one shape; the
      count it is read with, `hi_products`, is exact for any shape, and the windowed fit above
      is its check. The preset's `bin_split`, `series`, `exp` and `ln` warn of other upstream
      values at every build (`tuning_system.md`): their retune follows the batch's.
    - *The pool's side waits* (2026-11-18, the user's say). The batch is to be put on the
      parallel engine that is on master before it goes into the rest of the crate, so its pool
      gates (`batch.fft_par`, and `mul.ntt_par` as the NTT batch reads it) and its pooled
      equations (`fft_pool_*`, `fft_pool_wait`, `ntt_side_*`) are not to be tuned, or their
      fits' designs reworked, on this branch. `sections/batch.rs` has a switch for it, `POOL`,
      which is off: a tune of the section then skips the gate's sweep, the FFT batch's price
      past it, the NTT's kernels and the NTT batch (the fits that run on the pool), and their
      knobs keep the values in force. Turn it on when the batch is on master's engine. A
      second switch, `STATIC`, also off, leaves out the static cutoff's sweep: the static code
      is to change with the threading (the user's say, the same day), which also holds the
      plan's static windows. The
      one-thread fit's probes shut the gate (`with_knob` leaves a knob where it put it), and
      the first limited tune did not put it back: its gate dropped the section at 3.1%, every
      pooled batch on the "after" side having run on one thread. `time_fit` now restores the
      values in force after each pass, as the sweeps' timers already did.
    - *On `utils::join`, `section` and `StaticScratch`* (2026-11-19, merged into master; the
      user's say: "use both these new systems in the batched_mul engine"). The batch's three
      primes are `utils::join`s (`join3`), and a stage's tasks are branches of a section, run
      in turn on a pool of one thread (`each_task`; `parallel.md`). The static batch's buffers
      are `StaticScratch` rows where they were zeroed arrays: the operands' copies, the
      residues, the working sum, a prime's spectra, table and scratch, and term by term's
      product. Its one reliance on zeros, an output's residues past the wrap when none of its
      terms pass it, was a fill in `ntt_batch_unwrap`. At the merge the batch kept its
      transforms inside N and its wrap, where master's static products run a transform past N
      whole: rows by a count that is a parameter held I spectra only inside N (the next
      bullet takes the wrap out).
      master's rebuilt static NTT (`static_convolution`, `SliceNTTTwidles`) replaces the
      branch's macro over the chunked convolution; the branch's `join3`, `ntt_sizes`,
      `ntt_size_search` and `CRT::scaled` stay.
      Outputs: all 251 `tuning_bias` hashes as on the branch before the merge, outside the
      pool, as a member (`--set-threads 0`) and on one thread (`--set-threads 1`). Times
      against the branch (the M1 in use): the batch's 24 items 0.993, with
      `batch_mul_static<4200> triple 40` 0.84 (its product buffer is no longer cleared) and
      `triple 600` 1.005; mul 0.995, the series 0.996, the constants 0.999; master's static
      entries as it measured them (exp and ln static 0.61 to 0.93, division 0.95, roots
      0.97). A member against outside, the same build: the batch's items 0.993 (`window
      complex 1500` 0.93 and 0.96, `triple 2000` 0.98). One thread, against the branch under
      `RAYON_NUM_THREADS=1`: 1.00 under the pool gates and 1.30 to 1.57 past them, where the
      branch's stages had run on the caller and rayon's lone worker together (CPU 1.2 times
      the wall time; 0.99 now): the one-thread mode is one thread.
      **Left for the user then, and done on their word on 2026-11-20 ("The retune",
      above; the two switches are gone):** `POOL` and `STATIC` were off. The pool's side was
      tuned from outside the pool on the branch's stages, and `batch.static_ntt` while the
      static batch cleared 3·O + 2·I + 5 rows of N limbs a call, so both were to be measured
      again (`batch.static_ntt` read 3074 again). And on one thread the pick priced a batch past its gate by the pooled
      equation, where the one-thread one is its time: reading the thread count into
      `BatchKnobs` would have settled it, at the cost that `BatchKnobs::read` starts the pool.
      (Settled another way on 2026-11-19, with the products apart: the pick asks the pool
      for a second thread itself, once a decision and only by a shape past a gate, so a
      batch under the gates never starts it. Below, "The products apart".)
    - *The static batch's transforms run whole* (2026-11-19, the user's say, on the rule that
      no const expression can be a const argument: "implement that"). `StaticScratch` takes a
      fourth parameter, C copies of its K rows, so 2·I rows is `<N, I, 0, 2>`: the product is
      done by the layout. Each prime runs at its own size for the span, past N or not, as
      the dynamic engine does; `ntt_batch_unwrap`, the wrapped size, the route `NttWrapped`,
      the unwrap's fit test and the fill it needed are gone (about 130 lines), and the size
      search is master's again (`ntt_log_prime_search`: the largest size under a target is no
      longer asked for). Timed on a², a b, b² through the engine alone, two runs each way
      (`mul.md`, "The NTT engines"): 0.57 to 0.84 of the wrapped time at N = 127 and 0.70 at
      N = 407; 1.14 to 1.24 at N = 4200 from a span of 4097, where the wrap had run at 4096
      and repaired a few limbs; unchanged where a size inside N covers the span. One thread's
      stack is 3·I + 4·O + 5 rows of N limbs where it was 2·I + 3·O + 6.
      Against the merge (`tuning_bias`, the M1 at a load of 3 to 7): all 251 hashes the same
      outside the pool, as a member and on one thread; the batch's 24 items 0.992, with
      `batch_mul_static<4200> triple 40` 0.89 [0.81, 0.98] and `triple 600` 0.97. Two things
      that A/B found on the way: the static dispatcher had come to look up the three primes'
      sizes before its cutoff (`triple 40` 1.46 until the cutoff went first), and the NTT
      batch's guards sat in the dispatcher's frame, probed by every term-by-term call, until
      `ntt_batch_static` was kept out of line.
17. **The pool gates for a member caller.** `set_threads` (2026-11-17, `parallel.md`) makes the
    caller a pool thread, which starts a section in 0.5 µs where a caller outside pays 12.9. Every
    pool value was tuned from outside, and a member is held to the same gates on purpose
    (`utils::in_section`), so `bin_split.dyn_par_work`, the chunk gates of exp and ln and the
    series equation's wake (`bin_split.dyn_wake_ns`, 14 µs; removed 2026-11-30) are
    conservative for it. Whether to tune values for a member: **yes** (the user, 2026-12-01).
    How a build holds both and how the tuner measures as one are to be proposed when it is
    built; not built. The tuner doesn't call `set_threads`.

18. ~~**Rect's rounds against rect's own chain**~~ — **Resolved 2026-12-21 (`OPT-SERIES-07p2`):**
    `rect_powers_dyn` now gates short-`x` frames (`p <= RECT_SHORT_X_MAX_FRAME` = 1003 and
    `p - z0 < p / 3`) back to `rect_powers_chain`/`rect_step`, winning 12.1%–78.4% (up to 4.63×)
    across 23/23 short-`x` shapes with zero regressions on wide-`x` or large-frame controls.
    *(Historical 2026-11-20 notes below retained for reference.)* A
    round is taken wherever the batch's floor allows (the user's say: "fully use the batch
    multiplier"), and the floor is the batch's: a transform against the batch's own term by
    term. Rect's chain is cheaper than either where x is short (a step multiplies by x', a
    round by x'^1..x'^4), so a series with a short x on a frame of 150 to 1,000 limbs is 3 to
    16% slower than before and 8 to 24% slower than the chain alone would be (kept open: the
    user, 2026-12-01); the round wins
    where x is a third of the frame or more, and on a pool from 1,000 limbs. Proposed, not
    built: take a round only where the batch's price of it (`batch_forms_ns`, as the equation
    then read; both went on 2026-12-01) is under its steps' (`HiEq`, `MulEq`), read once a round; the best of the
    two measured is 0.85 to 1.00 of the tree before at every shape timed. It is a decision
    read from equations in a kernel, which is why it is put to the user and not added (rule
    2). The other ways: a swept cutoff on x's share of the frame, which a pool would want a
    second value of; or leaving it to the retune, whose `series.small` table and block
    lengths then choose around the rounds but cannot turn one off. (The block length is a
    network's since 2026-12-01, trained on rect's times with the rounds as they are: it chooses
    around them as the table does.)

19. **Regressions of the batch in its callers, each with a fix proposed** *(Update 2026-12-21:
    Wave 4A + `ln_pick.net` resolved rows `e` (`ln.dyn_agm_first_batch`), `f`
    (`theta.dyn_levels_limbs`), `g` (`OPT-SERIES-07p2` short-`x` rect gate), `h` (`OPT-TRANS-14`
    1-thread `Auto -> SERIAL`), and `i` (`ln_pick.net` + `OPT-TRANS-09`). Historical 2026-11-20
    table retained below.)* Kept at the
    user's word, 2026-11-20: "record any regressions you encounter and a proposed solution so
    we can look at implementing them after the tuning run"; and on the retune, "We'll work out
    tuning problems after we have thoroughly tuned everything to see if this approach was
    beneficial"). Times are new over the tree before the change that brought the loss, under
    the values in force then (the preset's, `batch` on the schema's defaults). Nothing here is
    built. The last column is filled from the A/B against master once the retune is in force.
    Two entries are a fit's quality and not a loss of time (k, l): on those the user, the same
    day, "Noisy runs are acceptable for now I'm considering doing a substantial overhaul of the
    tuner so there's no need chasing stable fits right now." They are kept as found and not
    looked into further.

    | # | Where | How much | Cause, as far as it is known | Proposed | After the retune |
    |---|---|---|---|---|---|
    | a | `exp_dyn`, and `ln_dyn` by the series, from 8,000 limbs on a pool (merges fused, phase 1) | 1.05 to 1.15 | Not established. A guess: the chunks already fill the pool, and a merge inside one is priced as if the pool had threads to spare (the pick reads the pooled equations whenever the pool has more than one thread) | Time a chunk's root merges inside `exp_dyn` on each route first. If the guess holds, the pick reads the one-thread equations inside a section (`utils::in_section()`, the rule every other gate has) | Gone. On a pool `exp_dyn` reads 1.00 and 0.99 at 8,000 and 30,000 limbs and `ln_dyn` 0.99 and 1.00; on one thread `exp_dyn` 0.93, 0.89 and 0.88 from 2,000 to 30,000. Which of the batch's new values did it was not separated |
    | b | `pi_dyn` at 1,500 limbs on one thread (phase 1) | 1.07 | The pick's equations read on a fused merge's forms, which no fit took | The `batch` retune on the callers' form sets (this phase). Timed again after it | Not gone: 1.10 [1.08, 1.12] at 1,500 limbs and 1.03 at 6,000 on one thread (1.00 from 25,000; on a pool 1.01, 0.89, 0.92, 1.00). Still to find: time the root merges on each route |
    | c | Three of the gate's 26 series, frames to 1,000 limbs (phase 1) | 1.035 to 1.05 | The series' decision prices a merge through the batch's pick at each tree level (4.7 µs where it took 1.9 on `den32 w120 t100 x2000`); and a merge just past the floor is slower fused (`geo56 w700 t100 x300`, 140.1 µs for 137.0) | The `series` retune's table gives an index whose decision is dear a pick of its own; the floors are swept on merges now. Beyond that, a lower bound from the batch's own equation that spares the pick where it cannot change the answer (a guard from an equation: the user's call) | The gate's series read 0.985 from outside the pool and 0.978 on one thread, and none of those three is 3% slower. Four others are, in both modes, each a rect with a short x (g): `geo56 w256 t256 x4096` 1.11, `geo8 w1000 t256 x128` 1.07, `fact w500 t2000 x512` 1.07, `fact w120 t600 x7680` 1.05 |
    | d | The series' decision: 4.0% of a call, past 5% at 21 of 78 indices (2.4% and none before the batch) | 1.6 points | A merge and a round of rect's powers are each priced by a decision of the batch's | Price the rounds at the frame once a call, not once a candidate block length; price a tree level's merge once a distinct size. Then the table | 3.4% of a call, past 5% at 14 of 79 indices, with the retuned table |
    | e | The AGM's first step, 92 to about 220 limbs (phase 3) | step 1.04 to 1.32; `ln_agm` 1.004 to 1.014 at 100 to 200 limbs | The batch's term by term is a product and two squares; the step's own way is two products. The batch's floor does not know the caller's way is cheaper | A swept cutoff of the step's own, in `ln` (one number: θ3's limbs from which the step is a batch) | As it was: `ln_agm` 1.017, 1.014 and 1.006 at 100, 200 and 300 limbs with (f), and 0.986 to 0.990 from 1,000 |
    | f | Theta a level a batch, frames of 150 to 420 limbs at T = 5 on one thread (phase 4) | theta 1.02 to 1.07; `ln_agm` 1.006 to 1.022 at 150 to 300 limbs | A group's batch pays the dispatcher's entry and its windows' copies where its products are still Karatsuba's | A swept floor of theta's own (frame limbs from which the in-order path goes by levels), in `theta`; the batch's floors are swept on a theta group now, which may move it without one | With (e) above. A theta group is under the second floor to 181 limbs now and runs as its own products there; the gate's `theta_dyn<5>` reads 1.00 at 100 limbs, 1.03 at 300 and 0.91 at 1,200 on one thread |
    | g | Rect's rounds, an x under a third of the frame on frames of 150 to 1,000 limbs (phase 5; item 18) | series 1.03 to 1.16 as dispatched, where the chain alone reads 0.89 to 0.98 | A round multiplies by x'^1..x'^4 where a step multiplies by x' | A round only where its price (`batch_forms_ns`) is under its steps' (`HiEq`, `MulEq`); or a swept cutoff on x's share of the frame, one for a pool | As it was for a short x: 1.16 at 300 limbs with an x of 75, 1.10 at 600 with 150, 1.05 to 1.09 at 300 with 18, 1.04 at 1,000 with 62 (both modes). And new with the retune: an x of the frame's length reads 1.07 at 1,000 limbs and 1.05 at 3,000, where it read 0.98 and 0.99 before it; the series' new prices or the batch's new pick, not looked into |
    | h | Past theta's plan gate on one thread, T from 6 (found in phase 4; no loss at T = 5) | theta 1.04 to 1.20 | The in-order path runs the `PARALLEL` plan, which does more work than `SERIAL` | The in-order path takes `SERIAL`: its bits are the batch's now, so nothing ties it to the threaded run's plan. Matters once a count past 5 is in force | The counts are 5 on one thread and on a pool: nothing to gain yet |
    | i | `ln_dyn` at 128 and 256 limbs on one thread (found in phase 4; older than the batch) | the series is 0.89 of the AGM's time, and the AGM is taken | `ln.dyn_agm_limbs` = 32 is one cut, and the AGM loses again in a band above it | `ln`'s retune reads the cut again. If the band stays, a second bound (the AGM from a size, the series between) is the shape `ln.dyn_agm_par_until` has | As it was: the cut reads 32 again (the AGM never loses at the sweep's lowest size), losing 2.8% over its sweep and 13.6% at worst. `ln_dyn` at 100 to 300 limbs reads 1.02 to 1.03 of master on one thread |
    | k | The FFT batch's price past its pool gate, on the callers' batches (the `batch` retune, 2026-11-20: the fit reads 5.6% held out, marked NOISY as it was at 5.3% before) | the family's shapes 4.9%, the callers' 7.0%: a round of rect's powers 8.1% over its price on average (rms 10.3%), a Hyper merge 3.6% over (6.7%), the AGM's step 4.6% over (6.2%), a BBP merge 7.4% rms | Not established. The misses are on the batches with five and six inputs, where a stage hands the pool more transforms than the four performance cores; the family's have four at most. The equation counts the tasks handed over, not how many run at once | Time a stage of four, five and six transforms side by side against one. If the step is there, a term for the tasks past the performance cores (an equation's terms: the user's call). The pick leans to this route by that much on those batches until then | Kept as found |
    | l | Rect's equation (the `series` retune, 2026-11-20) | 6.3% held out over 42 shapes, worst 25.6%, written marked NOISY; 2.7% in the preset, before the powers were rounds | Not broken down yet. The powers' part was a count of high products, fitted with rect's other counts; it is now the batch dispatcher's own price of each round, in ns, and a round's price past the pool gate is the FFT batch's, which reads 8% under on rounds (k) | The report's dump by shape (`cargo tune series`, verbose) with rounds and without, first. Then, by what it shows: a price of rect's own on the rounds' ns (one more constant in the equation: the user's call), or (g), which takes most rounds out of the shapes the equation is read for | Gone with the equation (2026-12-01): rect's block length is a network's |
    | m | A binary-splitting tree of wide terms built on its own: a Hyper series with a 32-limb x at shift 2 bits(x), exp's chunk shape (found in the A/B after the retune) | 1.46 at 8,000 limbs and 1.23 at 30,000 on one thread; 2.46 and 1.33 from outside the pool. `exp_dyn` and `ln_dyn` themselves are not slower | Confirmed, each by a build that differs in one value. `bin_split`'s version went to 4 with the purge of `dyn_merge_par`, so its tune began from the schema's defaults and not the M1's values. `dyn_hyper_leaf_terms` was then kept at the default 64 inside the tie band (32, the M1's, was 0.4% better on the sweep's narrow-term trees): the one-thread loss. `dyn_par_work` was kept at the default 1,048,576 after an unstable sweep (the M1's was 524,288), which stops the root's split at 8,000 limbs: the rest of the pool's. With both put back the tree reads 1.00 and 0.98 on one thread and 0.96 and 1.10 (±20%) on the pool | Three, the user's to choose among. (1) Put the two values back in the machine's file. (2) A tune of a bumped section starts from the preset's values for the knobs that survive the bump, so a tie keeps the machine's own value: a change to how a bump is resolved (`build.rs`, the tuner). (3) A wide-term tree among the workloads of both sweeps (rule 7), so the choice is measured and not a tie. After (1) or (2) the sections after `bin_split` want their tune again | (1), on the user's word (2026-11-20), by hand in the preset: the tree reads 1.00 and 0.98 of master on one thread and 0.96 and 1.10 (±20%) from outside the pool. The sections after `bin_split` were not tuned again, and `series` says so at every build |
    | n | The gate's `batch_mul_dyn pair 2500` (a b and a c, operands of 2,500 and 1,875 limbs) on one thread, after the retune | 1.09 [1.07, 1.11]; 1.00 from outside the pool | Not looked into. The code for it is master's but for the pick, so it is the pick under the equations as refitted | Time the three routes for the pair at that size on one thread before anything else | |
    | j | The first fit of a freshly built tuner (seen 2026-11-20, quick level) | `batch.sqr_school_scale` read with passes 24.5% apart, and term by term's small shapes with squares then 18 to 48% off | The first seconds of a new binary's first launch are disturbed (item 13), and the squares' prices are the first thing the section fits | Item 13's warm-up before the first measurement. Until then: launch a new tuner once before the tune that is kept | Launched once before each tune kept here |

20. **Static code after `no_std`** (2026-12-03; "Static code without std", below). Nothing of
    it is being built or tuned until the user says:
    - *Every static value measured with threads running is stale*, on top of item 9 and of the
      first NTT's: `mul`'s static NTT cutoffs and `mul.ntt_mid` (tagged for the pool until
      then, now one thread's, values kept), `batch.static_ntt`, division's static knobs
      (`div.bz_2_1_*` and `bz_top_padded_cost_scale` scale a top block now classed by
      `mul::static_dispatch_at`; `div`'s version was not moved for it, which wants the
      user's word), exp's and ln's static chunk widths and `ln.static_agm_limbs`. For the
      retune at the end.
    - ~~*The own `log2` in exp's term count*~~: settled the same day ("Static code without
      std", below, "The logarithm in exp's term count" and "The quick float functions"): the
      functions are quick ones to 16 bits with no table, `log2` quicker than `std`'s and
      `powf` its speed, and exp's bound is a table made at compile time, so a short exp is
      faster than it was with `std`'s.
    - *`theta_dyn`'s plan gate on x86* (below): at its default (`theta.dyn_par_limbs` 256, a
      guess no x86 tune has replaced) the threaded plan loses to the in-order run on the
      i7's twelve threads, at 300 limbs by half again and more, in the tree before as now.
      Section `theta`'s sweep is what moves it: the x86 tune's (item 1).
    - *The static number types' operators* (`CLAUDE.md`, "Known issues"): one-line fixes each
      (trim the operands with `buf_len` before `mul_static` and `sqr_static`, turn the two
      carry assertions round, swap `add_sub`'s branches, trim before `SmallBuf::try_from`,
      and `from_str`'s size test by the value). The test they should pass is written and
      ignored (`tests/no_std.rs`). Left for the user's word: `bit_nums` was not this work's.
    - *A target with no operating system* was never built (none is installed):
      `cargo build --lib --no-default-features --target x86_64-unknown-none` needs
      `-C target-feature=+sse2` there, by the kernels' `compile_error!`.
    - *Static stack*: `scratch.md`'s table is this machine's, release, fat LTO. Not measured
      on AArch64.
21. **Long-by-short products never ask for the FFT** (found 2026-12-23 on the i7; *unaddressed*, the
    user's). `mul.kara` is measured between schoolbook and Karatsuba alone, and where it says
    schoolbook `mul_fast_dispatch` never reads the network, so the FFT is never weighed. With the
    strips, schoolbook beats Karatsuba up to a short side of 114 limbs at any length on the i7 and
    92 on the M1 (`presets/aarch64.toml`; not timed there). On the i7, one thread, long sides of 128
    to 4000 by short sides of 40 to 112: 78 of 120 shapes lose over 5% to the FFT, 1.33 on average
    and 2.1 at 4000x112. `2f859fa` under its defaults asked its model there and is faster (400x100:
    1.44). `mul_static` reads the same table. *Proposed:* rule 2 as it stands, that a table answers
    only where the decision would cost over 5% of the call: past a swept size (l + s, or l s) the
    network is asked, schoolbook among its ways, and is timed there. It changes the dispatcher and
    `mul`, `mul_pick` and `mul_static_pick` have to be tuned again on each machine; Karatsuba's own
    recursion goes on reading the table.

## The x86 handoff

> **Done on the i7-8750H, 2026-12-22** ("The x86 preset", below). What follows is as it was written
> on the M1 before that, kept for a next x86 machine. The runbook and each optimization's verdict:
> **[docs/x86_native_handoff.md](x86_native_handoff.md)**.

Checked on this machine under Rosetta (`x86_64-apple-darwin`, which resolves the schema's defaults
as an x86 machine with no preset does): the tune build compiles with no warnings (including under
`RUSTFLAGS="-C force-frame-pointers=yes" cargo rustc --target x86_64-apple-darwin --release
--features tune --lib -- --emit=asm`, proving real LLVM register allocation of all ADX 8-limb,
4-limb `set2`/`add4`, 4-limb `Base`, BMI2 `mulx` 1/2-limb division, AVX2 28-bit, AVX2+FMA 48-bit,
and 8-wide AVX2+FMA MLP `net::logits` kernels); the unit suite passes both with default Rosetta
(`Base` 4-limb asm) and with `ROSETTA_ADVERTISE_AVX=1` (exercising `avx2_28`, `fma48`, BMI2 `mulx`
division, and AVX2+FMA MLP kernels under all 4 IEEE 754 FP rounding modes). All ADX inline
assembly kernels (`adx_add_row`, `adx_sub_row` with 9-GPR 4-limb tail, `adx_set_row`,
`adx_set2_row`, `adx_add4_row`) were also instruction-level model-checked across 4-bit, 8-bit, and
64-bit word sizes since Rosetta does not advertise ADX (`adx = false`).

`tuner/sections/base.rs` (section `base` v5, first in `sections::sections()`, runs on all
architectures) now sweeps:
- x86-64 ADX linear cutoffs (`base.prim_adx`, `base.limb_adx`, only when `adx_available()`),
- scalar basecase crossovers (`base.mid_row_min`, `base.four_row_max`, `base.sqr_doubled_max`),
- x86-64 FMA vs integer strip selection (`base.x86_fma_strips`, when `avx2_fma_available()`), and
- output-strip SIMD thresholds (`base.simd_mul_min`, `base.simd_sqr_min`, `base.simd_mid_min`,
  `base.simd_hi_min`, mapping any ineffective strip to `BASE_NEVER = 1 << 30`).

Before it is tuned, an x86 machine prints two expected things: a tune of some sections alone ends
with "dispatch: series_eval_dyn ... PAST the rule's 5%", and `cargo tune dispatch` exits non-zero,
because the default `series.small` names nothing until the series section is tuned.

On a real x86-64 ADX+AVX2+FMA CPU (e.g., i7-8750H), on mains power at full charge with nothing
else running:

```bash
cargo test --lib && cargo test --lib --features tune        # debug; both must pass first (tests real ADX + AVX2/FMA)
scripts/no_std.sh                                           # verify no_std static family on x86-64
cargo bench --bench schoolbook_profile -- check             # verify all 319 cases against 32-bit oracle
# 1. Measure baseline schoolbook timings before tuning [base]:
cargo bench --bench schoolbook_profile -- time > /tmp/x86_schoolbook_before.tsv
# 2. Tune section `base` v5 into presets/local.toml first and inspect all 10 knobs:
cargo tune tune base --level thorough
cargo bench --bench schoolbook_profile -- check             # re-check all 319 cases with strips + ADX active
cargo bench --bench schoolbook_profile -- time > /tmp/x86_schoolbook_after.tsv
# 3. Full machine tune into presets/local.toml (and optionally --write-preset):
cargo tune tune --level normal
cargo tune status                                           # which layer supplies each section
cargo tune tune --level thorough --write-preset             # writes presets/x86_64-<os>.toml
rm presets/local.toml                                       # so builds use the preset
cargo tune check --file presets/x86_64-<os>.toml            # the preset against the defaults
cargo test --lib && cargo test --lib --features tune        # again, under the preset
```

Rename it `presets/x86_64.toml` to cover every x86-64 OS. `series.horner_pass2` needs nothing by
hand: the series tune measures it.

Since 2026-12-03 the first section a tune runs after `base` is `ntt`, the NTT crate's tuning
(`tuning_system.md`, "The NTT's tuning"). Untuned, x86 runs the crate's own rows, which were
measured on this same i7 by the crate's tuner; a tune here records the pool's width and may
move `pool_from` and the cuts on BigBits' own calls. Two quick tunes of it ran on the i7 on
2026-12-03 with the machine in use, and nothing of them was kept ("The NTT crate's second
API", below).

What to look at, in order:

1. **Each tune's summary lines.** "samples" (past 5%: the machine was busy, measure again); "gate"
   (sections dropped, with the reason); "networks" (any Rule-4 rejected network); "edges" (a sweep
   that chose a value at an end of its grid: the crossover may lie outside it on this CPU).
2. `base` v5 knobs: verify `prim_adx`, `limb_adx`, `mid_row_min`, `four_row_max`,
   `sqr_doubled_max`, `x86_fma_strips`, and `simd_{mul,sqr,mid,hi}_min` evidence lines (expect
   `x86_fma_strips = true` on Haswell–Golden Cove / Zen 3–4, and `BASE_NEVER` on any strip that
   does not win on the host core).
3. `cargo tune check`'s per-section ratios: each at or below 1, no item slower without a reason.
   Follow [docs/x86_native_handoff.md](x86_native_handoff.md) for the queued x86-64 microbenchmarks.

## History in brief

### Phase 0 and Phase 1 (2026-11-08/09)

Phase 0 moved `criterion` and `rand` to dev-dependencies, deleted an empty `src/main.rs`, and
surfaced `bz_2_1_cost`'s two fitted scales.

**Stage 1** built the seam: the shared files (`schema_types.rs`, `schema.rs`, `resolve.rs`,
`file.rs`, `hash.rs`) compiled by `build.rs` and the crate alike; the generated accessors with
their two backings; the random-knob test in its own process; and `benches/tuning_bias.rs`, which
times public entries only so it also builds against the `faa9971` baseline.

Stages 2–7 migrated every section with values unchanged: 99 knobs in 11 sections, `mod.rs` left
with only the fixed constants. Each stage was checked by output hashes against `faa9971`
(identical, 161 items) and by normal-against-tune bias (0.9986–1.0034×). Every old harness a
migration broke was deleted, not ported: they still run in a worktree at `faa9971`. The random-knob
test found four real bugs on the way (`tuning_system.md`, "Validation").

### The pilot, and the first method abandoned (2026-11-09/10)

The plan's first method was "measure only what can't be computed": base units and leaf kernels'
cost models measured, every composite's cost and every decision derived from them. The pilot built
that for schoolbook, one Karatsuba level and `mul.kara`. What it found:

- Residuals with structure mean a missing term, not too few samples (`div_prim`'s per-call
  reciprocal; a per-row term in schoolbook).
- The tuner must ask for performance cores: on efficiency cores fits read 2.5× slow.
- A table on a hot path needs a row index (`Table2`): a linear scan of 88 change points cost 3–21%.
- `find_karatsuba_scratch` assumes a monotone boundary, so `karatsuba_mul` fell back to schoolbook
  where scratch was short and any valid table was correct. (Since 2026-12-05 the sizing covers the
  need on the default table and the M1's: "Karatsuba's scratch sizing". The fallback went on
  2026-12-07: "Karatsuba's scratch-short fallback removed"; since 2026-12-08 the sizing bounds
  every table's need: "Karatsuba's scratch sized for every table".)
- A model must not decide differences below its own error: a fit-error margin fixed the leaf
  boundary, where the two sides tie over a wide range, and then made the steep Karatsuba-to-FFT
  crossing worse.
- Measure from the main thread on the global pool: on a private pool's worker the parallel NTT read
  9% faster and put a cutoff at 2000 for 2700.

Score when the user stopped it: of 25 decisions, 1 derived, 7 derivations failed their end-to-end
checks, 17 swept directly. **The method was replaced** (decision 8): sweeps for one input, fitted
runtime equations for several, nothing derived purely from other algorithms' models. `base`'s cost
units, `model.rs`, `dispatch.rs` (the old one), `threads.rs` and every fit no decision read were
purged.

### Completing Phase 2 (2026-11-10/11)

- **Products.** `mul_dyn` past its table compares recursive Karatsuba's and the FFT's fitted
  equations per call. Because the FFT's equation follows its size steps, it loses 0.0–0.2% of
  measured time against the old ratios' 0.2–0.7%, and 0–7% at worst against 8–19%. On the M1 the
  i7's ratios had sent mid-size products to the FFT too early (312 × 104: 0.69×).
- **Divisions.** `div_dyn`/`div_rem_dyn` compare Knuth's, NR's and BZ's equations. The hand-fitted
  cutoff rule had lost 0.8% and 3.4% of measured time (worst 37% and 59%); the equations 0.03% and
  0.15%. The 40-shape division grid is 4% faster, up to 0.65×, nothing slower. NR is priced product
  by product, tier by tier: one multiple of M(h, h) read 4.2–4.7%, since NR runs no Karatsuba.
- **Every one-input decision a sweep**, with a tie band, a per-probe budget, and stability in place
  of spread for whole-algorithm sweeps. ln's AGM was found ahead from 32 limbs on one thread (the
  hand value was 1024), which needed the serial/parallel pair to keep the series on a pool.
- **The power throttle.** On a 15 W supply at 3–7% battery the M1 throttled 1.5–1.9× under load
  and every division fit failed together, Knuth's unchanged one included. About an hour went to
  separating that from a new BZ form. It is why every timing command ends with a "samples" line.
- **Any checkout can tune itself**: `presets/local.toml` as a third layer; the end-to-end gate after
  every section; rejected fits written, marked. "Make this the final tune pass" (the user): Phase 2
  closed on the M1.

### The series' dispatch rebuilt (2026-11-10 to 11-13)

- **On fitted equations (11-10).** Seven prices shared by three algorithms over counted work lost
  3.8–4.3% of measured time (worst 65%). One equation an algorithm over its own parts, with products
  priced by mul's equations and finalize by division's: 0.13% and 0.35%. What the rebuild found was
  wrong counts, not wrong prices (a uniform tree depth; products with a one-limb side priced by
  schoolbook's equation; `div_prim2` priced as `div_prim`; parallel trees at a full speedup; forced
  timings carrying the entry's own work). The largest single cause was in the code, not the model:
  a tree of a few wide terms started off the pool woke the pool for nothing, hence
  `bin_split.dyn_par_work`.
- **A dispatcher's own cost is part of the result, and a tune build hides it** (every knob is an
  atomic there). First wired, the equations made small `exp_dyn` calls 15–23% slower; they had to
  stop predicting what can't change the pick. Compare a normal build against the tree before.
- **One way to fit (11-11):** scattered shapes, held-out halves, rounds, one SVD solve; a negative
  term dropped. The form analysis then found 15 constants no timing needed, and they were removed
  from equations, schema and tuner (schoolbook's term a row; Karatsuba's terms a limb and shifts;
  the FFT's term a point and shift; NR's term in d and shift; BZ's term in q; two of the series').
- **The exp workloads timed nothing (11-11):** `trans.md`.
- **General evaluators (11-11).** The user: the series evaluators are for general series, not
  exp's and ln's helpers, and "the series fitting should stand on its own with no knowladge of what
  uses it". Hence the frame of rho and beta (`series.md`) and the synthetic family. Measured on 244
  synthetic shapes: rect fastest in 118, Horner in 74, binary splitting in 52. On exp's and ln's
  chunks rect had looked marginal (fastest in 9 of 192): they sit at the map's triple point.
- **A table for short series (11-11):** reading the equations was 22% of a series under 1 µs. The
  entry's mean loss went from 9.4% to about 2%.
- **Rect's counts and `HiEq` (11-12):** the record below.
- **Tables measured, under one rule (11-12):** the next section.
- **Horner's and binary splitting's forms (11-13).** Horner's floor on the kernel's own counts was
  above the line, so its form was wrong: a price a kernel call, every call alike, became a price a
  group and the calls of a term's own step (5.8% → 3.3% held out on the kernel's counts), with two
  counts corrected. Binary splitting's counts were sound and its form lacked three prices (its
  one-limb passes: 7.5% → 5.1% alone; finalize by a two-limb Q; an x-leaf's term). First reported as
  passing on a thorough tune only; at the normal level Horner read 5.0–5.1%, because its two-limb
  price sat on six series in the fitted half. Tied to the one-limb price by the kernels' measured
  ratio: 3.5%, 4.0%, 3.5% at the three levels.
- **The beta guard removed (11-13).** It kept binary splitting from being predicted past 8 frames
  of tree, and once the equation fitted it was barring it where the equation was right (67% and 75%
  slow on two unseen series). Without it the worst of the 138 series it settled goes from 75% slow
  to 7%, and the decision walks the tree on them (47 ns → 200–570).
- **End to end**, each step against the tree before it, outputs identical: the rebuild 0.977
  (series) and 0.984 (exp/ln); rect's counts 0.988 and 0.998; the measured tables 1.005 and 1.004;
  the new forms 1.003 and 0.999. The later passes bought soundness (fits under the line, tables that
  are timings, one rule) and not speed: the picks were already within a tenth of a percent.

### Tables measured, under one rule (2026-11-12)

The user: "The table should be reworked and derived from actual measurments at each index size
instead of the table being derived from the fits. This should be the case across the board", and
"if dispatch is more then 5% of runtime at that size then use a table. This should be enforced
system wide." What it replaced: tables derived from fits (`tuner/derive.rs`, `cargo tune derive`),
the Karatsuba level's and chunking's fits, division's Knuth guards, the series' short-series prices
and the fit a regime, `Kind::Derived`, the `pinned` key, the ten `*_err` knobs.

- What prompted it: the derived series table put binary splitting where rect was 30× faster (two
  terms at a wide x), because two equations a factor of three off made the cell a near tie.
- `mul.kara` measured reads Karatsuba from 44 limbs for squares and 49 at l = 4s; derived it read
  46 and 66. Measured through `karatsuba_entry_dyn`, the indices being timed must be Karatsuba's in
  the live table, or both probes run schoolbook and tie ("Karatsuba from 211").
- **The series' table layout is the user's.** The first measured table had 72 classes (kind × q's
  bits × an r flag): 1873 change points. The user: "that complex of a table is causing an explosion
  in entries", then, of a layout of about 200: "That is roughly the size I want cahces to be at and
  the mean is still less then 2% and the weighted less then 3%." As built, 8 kinds: on 459 unseen
  short series its picks lose 1.5% on the mean and 2.3% of the time (the 72 classes: 0.8% and 1.7%).
- **My numbers for that choice were wrong** (1.9% and 2.7% quoted; 2.9% and 4.1% built, with a
  hundred longer series made worse, one 426% slow). The simulation scored only the series the table
  is for and fitted cells to data the builder doesn't pick from. Two changes brought it to what was
  asked: reading the equations became one of a cell's picks, and an x past 32 limbs a kind of its
  own.
- Sizes hardly follow the share (the 72 classes: 2636 change points at 1%, 1873 at 5%, 1310 at
  20%). What the share moves is which series the equations are read for.
- **What it costs:** division's hand-over (`div.md`), accepted: "just accept it then it is within
  the noise threshold roughly anyway. (For the sake of consistency)". End to end against the tree
  before: series 1.005, exp/ln 1.004, mul 1.001, div 1.002, the division grid 1.011.
- **A fit takes the shapes its equation is read for** ("it is just good practice to not fit over
  samples that the fits arnt used for"): the two-phase tune. It moved no fit by more than half a
  point.
- **A tuner bug the comparison found:** mul's second phase swept before its own refitted equations
  were live, so a tune starting from schema defaults kept `mul.dyn_partial_mul` at 312 where 242 is
  right (13% on a 300-limb high product). The gate couldn't see it; the A/B with the tree before
  did, item by item.

### The tuner's code (2026-11-13)

A simplification pass (`SectionTuner` registry, `fit::fit_named`; one behaviour change: the gate
skips a section whose values didn't change) and a clean-up pass (8752 → 7934 lines, comments 1506 →
955, results bit for bit the same). Both were checked by replay: the series report on kept timings
byte for byte the same, `list`/`status` identical, bench hashes, both suites. The preset then became
`presets/aarch64.toml` for every aarch64 target ("for now").

### Static scratch (2026-11-17)

Not a tune: no knob, schema or preset changed. The static entries' zeroed `[u64; N]` arrays became
`StaticScratch` guards (`scratch.md`), the static-only Karatsuba variants and the chunked NTT
emulation were deleted for the dynamic kernels on stack scratch, and static BZ pads its top block at
any divisor length. Recorded here for what it does to the static values, which were all measured
against the old code:

- **Outputs:** every `tuning_bias` item hashes the same as the tree before, 227 of 227, the 69 static
  ones included (the approximate ones too), in a release build where the scratch is really
  uninitialised.
- **Times** (`tuning_bias --compare`, the tree before against this one, 8 process pairs on mains
  power): the 158 dynamic items, whose code didn't change, read 0.999 (0.954 to 1.020, the spread a
  relink gives); the 69 static items 0.910. Seventeen are 10% or more faster, the small shapes under
  a large N most: `ln_static<1100>` at 2 limbs 0.60, `sqrt_approx_static<4096>` at 32 0.61,
  `rcp_static<1024>` at 40 0.61, `div_static<2048>` 200/100 0.70. No static item is 2% slower; the
  worst, `sqrt_only_static<4096>` at 32, reads 1.004 on a path this didn't touch.
  `sqr_static<8192>` at 4000 read 1.04 in one run of 6 pairs and 0.99 in the next of 12: its three
  convolutions run on the pool, and it is the noisiest item there.
- **Stack:** no entry needs more than it did (`scratch.md`, "Stack depth").
- **What it leaves open** is item 9 of "What is left": the static cutoffs sat where zeroing N limbs
  a buffer was part of every static call, and the static series model still prices fills that are
  gone.

### The caller in the pool, and chili tried (2026-11-17)

Not a tune: no knob value, equation, table or dispatch rule changed. Three changes to the pool's
interface (`parallel.md`), after the user asked whether chili's heartbeat scheduling could
amortise rayon's wake:

- **`utils::set_threads`**, the user's choice between one thread and several, which also makes
  the caller a member of rayon's pool. The 14 µs wake the series' equation prices is the
  hand-off of a section started outside the pool: 12.9 µs for a 2-term tree's split from outside
  and 0.5 as a member, against 0.3 serial.
- **`utils::join`**, which runs in turn on one thread: the NTT's and the constants' joins read
  no thread count and crossed to rayon's lone worker (6% of a 300-limb NTT product).
- **`utils::in_section`** where gates asked `rayon::current_thread_index().is_some()`, so that a
  member's top level takes the gates an outside caller's does. Without it a member would have
  taken the nested rules everywhere and changed the series' picks untuned.

Outputs: 227 of 227 `tuning_bias` hashes as before, in every mode. Times (`tuning_bias
--compare`, the machine in interactive use): outside 1.000 of the tree before; a member 0.998 of
outside with nothing more than 1% slower and `exp_dyn` at 500 limbs 0.90; one thread 0.999 of
before with the static NTT entries 0.94 to 0.96.

chili itself was ported whole and dropped the same day (`parallel.md`, "Tried and dropped"): its
gain was the hand-off, and it spreads wide work one branch a thread a heartbeat, which cost
`exp_dyn` and `ln_dyn` 4 to 12% from 2000 limbs.

What it leaves open is item 17 of "What is left".

### The NTT's transform core in a crate of its own (2026-11-20)

Not a tune: no knob value, equation, table or dispatch rule changed. The first step of the
user's plan to rework the NTT and publish it: the primes and their field, the tables, the
transforms, one prime's convolution, the CRT and the size search left `mul.rs` for the
`bigbits-ntt` crate (`mul.md`, "The NTT"), in four commits. The first made them a module that
names nothing of the rest (`a8336d6`); the second lifted that module out unchanged as a
workspace member (`9713045`); the third moved it to a repository of its own (`f95f965`; the
crate's first commit is `cd347b8`), taken by path; the fourth pinned it to the commit published
at github.com/AidanRS5772/bigbits-ntt (`fe508c3`), so a commit here names the crate it was built
with. A submodule was passed over: git's own manual advises against several worktrees of a
superproject.

- **The three pool gates** (`mul.ntt_par`, `mul.ntt_par_radix3`, `mul.ntt_par_radix5`) reach
  the transforms as a `Gates` value, which `mul::ntt_gates` builds from the knobs. The knobs,
  their sweeps and the scratch they size are as they were.
- **`join`** is the crate's own copy, on the user's rule that a shared helper the core needs is
  recreated in it: rayon's, in turn on one thread, without the section mark.

What was checked, and what was not. The first commit: the debug suite (674 tests), and every
output hash as on the tree before, for `tuning_bias`'s 269 items and for 24 calls of the NTT
entries themselves (products to 200,000 limbs, squares, middle products, the static entries, the
NTT batch), on the pool and on one thread. Its times on the pool were 1.002 of the tree
before over those 24 (geometric mean, each within 4%), read while another session's jobs held
the four performance cores; on one thread the same runs drifted by 50% from first to last and
say nothing. The last commit (the crate pinned, `7a3c8be`): the debug suite (668 tests, six
having gone to the crate), the `tune` feature's (682), the two thread tests, the crate's own six
on AArch64 and on x86-64 under Rosetta, and the same hashes again, all 293, in both modes. Not
run: this tree's whole suite under the schema's defaults (Rosetta), and any timing across the
crate's boundary, the machine not being free. If a time has moved, look first at inlining across
that boundary in a profile without fat LTO, and at the gates, which a transform read as
constants and now takes as arguments.

### Neural networks for the equations, explored (2026-11-20)

Not a tune and not built: the user's plan to put small classifiers in place of the fitted
equations, measured on `mul_dyn`, the two division entries and the series entry
(`nn_dispatch.md`; `scripts/nn_tuner`, `examples/nn_collect.rs`, `examples/nn_infer.rs`). A
network of one hidden layer and 100 to 600 weights picks as well as the equations or better
(time lost 0.02% against the live 0.08% for products, 0.47% against 1.53% for series, whose
equations alone lose 0.46%) at 5 to 35 ns a decision against 47 to 350. With its decision
counted the series entry would go from 3.33% over the fastest algorithm to about 1.4%. Two
inputs need 200 to 400 shapes (10 to 20 s); the series' thirteen need 1,600 chosen workloads or
3,800 at random where the equations need 960. A network knows nothing past the sizes it was
trained on. The collection also showed three losses of the tree as it stands (`mul.kara` past
l = 8 s, `series.small`'s picks, `div_rem_dyn`'s NR at small quotients): recorded in
`nn_dispatch.md`, "Benefits found", and left as they are.

### The series' pick network, the tuner side (2026-11-22)

The build of the networks began, series first, on a plan in three phases with a stop after each
(`nn_dispatch.md`, "The build", has the decisions, the measurements behind them and what
stands). Before the plan, on the saved timings: a network past its timed range degrades by
distance and nothing simpler does better there; networks from different seeds agree in range
and part past it, which marks where the timings settle nothing; and one network can be trained
to their vote. So a tune trains a council of eight, times next where it splits, and ships a
copy of its vote.

Phase 1 is the tuner side only, `cargo tune series --net`: `tuner/net.rs` (the trainer, held to
the Python by `examples/nn_check.rs`: 0.02% and 0.51% against 0.02% and 0.50%),
`tuner/sections/series_net.rs` (candidates of the family to 4,096 limbs with coefficients of
every size and members of alternating sign, the timer, the loop, the report),
`Shape::inputs` (26 inputs) and `utils/net.rs`. No knob is written and the entry runs on its
equations. Functional checks, not tunes (on battery but for one): on unseen series the vote's
picks lost 0.06 to 0.27% at the quick level and 0.25% at normal, a copy's 0.18 to 0.37% and
0.32%, where the live dispatch's lost 1.92 to 2.31%.

What it found against its plan: the second stopping rule (until untimed candidates split no
more often than held-out ones) compares one population with itself and was dropped, and the
loop ends since 2026-11-23 once the council splits on under 2%, 1% or 0.5% of the untimed
candidates in range, by level (the user's; `series_net::range`); timing a shape costs a tenth
of the estimate, so the level budgets, now caps, timed nearly every candidate; `p_bits` never
varied in the family (every p was 1) until `series_net::Num`, as `signed` did not until
`series_net::Alt`; a copy is worth one member in range, not the vote; and the heat check slept
on its own cold reading until the reference was run for 30 ms before it is read.

At the Phase 1 stop (2026-11-23) the user took the stop above and five proposals
(`nn_dispatch.md`, "Decided"): a network is accepted at 1% of the time lost by the copy on
unseen shapes, at thorough; a miss is a rejected fit's; a group of inputs is pruned only when a
council without it is no worse than councils with every input differ; the family gets members
with a p; then a thorough run, the pruning, and Phase 2. The cutoffs are the user's (2%, 1%,
0.5%). The first thorough run (the same day, on battery, another session compiling beside it)
was REJECTED at 1.64% on one bad reading worth 1.16 points, which found that the timer charged
an algorithm one reading where it read hopeless (now two, the lesser kept); it is to be run
again on a steady machine (`nn_dispatch.md`, "The first thorough run").

### The series' entry on its network, and the purge (2026-11-23)

The user, on the machine being unusable during tunes ("very frustrating and it slows
development"), took a change of plan: timings collected once and replayed, Phases 2 and 3 on
provisional weights, pruning after, one unattended batch at the end ("lets go ahead with plan
and finish up what still needs to be done with the series NN dispatcher").

Built that day (`nn_dispatch.md`, "Phase 2, as built" and "Phase 3"):

- `series --net --collect FILE` and `--timings FILE`: the network's shapes timed once into a
  file, resumable, and a tune replayed from it with nothing timed.
- A knob type for a network's weights (`Ty::Net`, `Kind::Net`), `series.pick_net`, and the
  run-time kernel (`utils::net::logits`, `pick`).
- The dynamic series entry picks by the network past its table (`Shape::decide_at`); rect's
  block length is still `rect_len`'s. `series` went to version 11.
- `series::tune_late` trains the network after its refit and writes it with its verdict.
- The purge: binary splitting's equation (`bin_split_parts`, `leaf_parts`, `merge_parts`, its
  twelve prices and its parallel gain), the rect guard (its two knobs, `SeriesGuards`,
  `Guarded`, its sweep), the comparison of predictions (`decide_with`), `SeriesEnv`'s division
  and pool gates, and the tuner's fits and report of them. `cargo tune series` is cut to the
  two equations that stay. Two tests of the tree's equation went with it.

What it found against its plan:

- **The fits' rows changed without anyone choosing it.** Horner and rect were timed where each
  was predicted within 50 times the best of three; with no prediction for binary splitting it
  is the better of the two, so they are now timed (and fitted) on some series binary
  splitting wins by far. The equations are read for rect's block length alone, so I left it;
  whether their rows should be only the series rect is picked for is the user's.
- **`SeriesTiming::best` is the faster of Horner and rect**, since binary splitting is not
  timed by the fits: the first fit's `Rows::Share` and `cargo tune series`' "decision against
  the call" read against that.
- `Parts` keeps its `division` and `alloc` columns, unused, so the fitted columns keep their
  places and their knobs' names.
- `bin_split.dyn_wake_ns` is orphaned and left, for the user's word (removed 2026-11-30, the
  preset's `[bin_split]` carried to version 5 by hand).
- `series_workloads.tsv` is gone (it held the three forced times and the equations' pick), so
  `scripts/nn_tuner`'s series sets cannot be collected from this tree again; the network's own
  dump is `series_net_timed.tsv`, and `--collect`'s file.
- Rules 1 to 4 of `CLAUDE.md` are untouched: their wording for networks is the user's.

Checked: 676 tests in a normal build and under Rosetta (the portable kernel), 691 with the tune
feature before the purge and 689 after it (two tests of the tree's equation removed); a quick
tune of the section end to end before and after the purge.

### The clean thorough run, and the weights it gave (2026-11-30)

`collect` on a steady machine (the fit probes' passes 1.2% rms apart, against 6.5% in the
rejected run), then `analyze` replayed from its file: ACCEPTED, the copy 0.42% on the unseen
and 0.36% of their time. The inputs' confirmation failed narrowly (the three groups that were
no worse alone read 0.32 / 0.65% out together, against 0.29-0.31 / 0.53-0.61% for full
councils), and the user kept every input. Its copy is now `series.pick_net`'s default
(`nn_dispatch.md`, "The first clean thorough run"). The same evening the section's final
thorough tune was ACCEPTED (0.37% on the unseen) into `target/tuning/series_final.toml`, and
the A/B against `dc08965` read the series 0.986 on the pool and 0.989 on one thread, exp and ln
1.001, no output changed (`nn_dispatch.md`, "The final tune"). The preset is not written.

### The council shared, the batch on a network, the clean-up (2026-11-30)

The user: "Settle both and then do batch mul", then "just go ahead and find the best way to
impliment the tuner for the batch engine and go ahead and clean up and conclude any other work
that is needed from the previous". Done that night (`nn_dispatch.md`, "The council" and "The
batch"):

- The series' `[series]` written into the preset; the series' work committed on `nn_tuner`
  (`74a5884`), the batch A/B's tree before.
- `tuner/council.rs`: the series' council loop, generic over a `Stack`; the series a thin stack,
  its replay of the clean collection the same to the bit.
- `batch_pick.net` (its own section, so `[batch]` keeps its M1 values): `batch_decide` is
  `batch_ways` and a network's pick; `BatchEq` prices each way still (`batch_way_ns`) for
  `batch_forms_ns` and the tuner's baseline. Its default was the equations' copy (`--teach`,
  92.7% of their picks held out), as nothing could be timed (on battery); on 2026-12-01 the
  clean thorough collection's copy on the 21 summary inputs (the user's pruning), accepted at
  0.40% on the unseen.
- `scripts/net_batch.sh STACK STEP` in place of `scripts/series_net_batch.sh`; the series A/B's
  worktree removed; `bin_split.dyn_wake_ns` removed, the preset's `[bin_split]` carried to
  version 5 by hand and `[series]`'s upstream hash moved to match (the knob was read by
  nothing, so neither tune changes).
- Rules 1 to 4 for networks: a wording drawn from the user's decisions, proposed, not applied.

### What was waiting, answered; the merge (2026-12-01)

Shown a report of everything waiting on them, the user answered each item (their words under
"The user's decisions, in their words"; the network side in `nn_dispatch.md`, "The user's word
of 2026-12-01"). Done before the merge, on `nn_tuner`:

- Rules 1 to 4 for networks into `CLAUDE.md`, as proposed.
- The council's stop at 3%, 2% and 1% (`council::stop`).
- `CHAIN_SHORT` among `batch::CALLERS` and the sparse floor's sets (rule 7), for the section's
  next tune; the pick network's candidates are drawn as before.
- The batch section rests before each fit after its light ones ("What is left", 16; its sweeps
  alone since its equations went, 2026-12-01).

Then `master` (`69ef23d`, the NTT core moved to the `bigbits-ntt` crate) merged into `nn_tuner`,
and `master` fast-forwarded to the merge. One conflict, this file's (both sides added dated
records); `mul.rs`, `test_batch.rs` and the other docs merged on their own, the batch network's
code untouched by the crate's move. Checked on the merge: the debug suite (670), the `tune`
feature's (685, 1 ignored), the two thread tests, **the whole suite under the schema's defaults
on Rosetta (670)**, which the crate's move had not run, every example and the bias bench
building. No timing: the A/Bs of both pieces stand on their own bases.

### Division on a network (2026-12-01)

On the user's go ("Let's go ahead and integrate NN into the divsion stack", then "ok go ahead and
execute" on the plan), on branch `nn_div` off `master` `c147896`, in three commits:

1. The tuner side: section `div_pick` (`div_pick.net`, 12 inputs), `DivStack`
   (`tuner/sections/div_net.rs`), `cargo tune division --net`, the council's thread input made
   optional (division's times don't follow the pool), and the default taught from the equations
   (97.6% of their picks on held-out candidates; replaced in no build yet: the thorough tune of
   2026-12-02 is in `target/tuning/div_final.toml`, below, "The owed runs").
2. The entries pick by the network past their tables; the tables and the dispatch check time its
   decision.
3. The purge: NR's equations (12 knobs), `bz_plan`, `dyn_div_best`, `dyn_div_alg_at`, the second
   fit after the tables, `--teach` with them. Knuth's and BZ's fits stay for BZ's top block, on
   every shape. `div` is version 10; the preset's `[div]` was moved to 10 by hand (values kept)
   and the six sections downstream had their recorded `div:` hash moved with it.

Quick functional checks (not tunes): the copy 0.14% on unseen shapes against the equations'
0.25%; the tables grow under the network's decision (divisors to 558 and 664 limbs, from 38 and
108), as its cost doesn't fall at short quotients the way the equations' did, so the `final`
step measures them again before the A/B. Checked: the debug suite (671), the `tune` feature's
(686, 1 ignored). The thorough timing ran on 2026-12-02 (below, "The owed runs"). Record:
`nn_dispatch.md`, "Division".

### Rect's block length on a classifier (2026-12-01): a test

On the user's word ("test out using an NN for the block length in rect. The standard classifier
at different sizes"), on `nn_div`, nothing in the library changed: `cargo tune series
--rect-lengths FILE` (`tuner/sections/rect_len.rs`) times rect at each rung of a ladder of block
lengths √2 apart near its best, over every shape of the series' family rect can sum in the
thorough range (5,641, on the pool and on one thread, 14 minutes each), and
`scripts/nn_tuner/rect.py` trains classifiers on it. On the unseen, the standard network (32
hidden) loses 1.6 to 1.7% (1.2 to 1.3% by time), the equations' length 5.6 to 5.8% (5.4 to 7.2%),
the ladder's floor 0.5%; past 16 hidden units width hardly matters, and more timed shapes don't
close the gap to rule 3's 1% (it flattens from 4,000). The equations' decision costs a median
1.9% of rect's call where rect runs, past 5% on 29%; a network about 55 ns. Record and what
building it would take: `nn_dispatch.md`, "Rect's block length: the test".

### Rect's block length on a network; the series' equations purged (2026-12-01)

On the user's word ("I think the performance of the block length NN is ok. Use the standard 32
single hidden layer, and integrate it with the other NN tuner by allowing larger output
classifications then 3 as you said"), on `nn_div`:

- **The council takes a stack's own number of ways** (`Stack::WAYS`, a slice; a run and a
  collection's line by its length) and **counts no split between neighbouring ways where a stack
  says so** (`Stack::NEAR`, `net::split_by`). The three stacks of three ways are as they were:
  the series' clean collection replayed through the tuner before and after reads the same line
  for line.
- **`rect_len.net`** (section `rect_len`): 26-32-20, the series' inputs, a logit a rung of a ladder
  √2 apart (`RECT_LADDER`), read wherever a dynamic rect runs without a length. Its stack times
  a shape at the rungs near its best, from the live network's rung outward. The default is a
  thorough tune replayed on the test's timings (`rect.py council` converts them): 1.46% on the
  unseen, 0.92% of their time, against the equations' 5.70% and 6.19% to the nearest rung.
  REJECTED by rule 3 on the mean, kept on the user's word.
- **Purged** (rule 6, nothing reads them): Horner's and rect's equations with their 14 knobs and
  the series section's fits, `cargo tune series` without `--net`, `batch_forms_ns` and the
  batch's priced pick. `series` is version 12; the preset's `[series]` moved to 12 by hand
  (its table, network and static prices kept). `BatchEq` stays for the batch tuner's baseline,
  for the user's word.

Record: `nn_dispatch.md`, "Rect's block length". The stack's own runs and the series' tune
under the network's lengths: below, "The owed runs".

### The batch's equations purged (2026-12-01)

Asked whether `BatchEq` should go once the batch tuner's baseline was all that read it, the
user: "remove the equation". Gone (rule 6): the batch's 52 fitted constants (term by term past
its products, the FFT batch on one thread and past its pool gate, the NTT batch, and the
kernels' prices: `sqr_dyn`'s tiers, the NTT product and square, `hi_sqr_buf`), the section's
fits, the priced helpers (`BatchKnobs::mul_ns`, `sqr_ns`, `hi_mul_ns`, `terms_ns`,
`batch_way_ns`, `batch_fft_parts` and the rest), the network tuner's `--teach` and its
equations' live line (the live network's picks now); and `hi_mul_buf`'s own equation (`HiEq`,
`mul.hi_rows_*`, `mul.hi_cols_*`), which only the series' and the batch's prices read. What
the network reads is counts and stays exactly: term by term's passes and products
(`BatchKnobs::terms_counts_of`, the old count with the prices taken out), the ways and their
shapes. `batch` is version 10 (its sweeps alone: the FFT batch's pool gate, the two floors, the
static cutoff), `mul` 19; the preset's two sections moved by hand with their values kept, and
every recorded `mul:` and `batch:` hash moved with them, as division's was. The marked FFT
batch price went with it: no fit is marked NOISY now.

### The owed runs: rect's block length and division timed (2026-12-01/02, night)

On the user's word ("remove the equation and compleate the list of things still to do"), after
the purge: `scripts/net_batch.sh` for rect and then division, `collect`, `analyze`, `final`,
unattended from 23:18 to 01:39 (a driver in the scratchpad, two to five idle minutes between
the timing steps), on mains with nothing else running, checked before each step. Rect's `final`
tunes the series after `rect_len`, into the same file (`9f45683`). Nothing was written into the
preset, and nothing was pruned.

- **Rect's block length: REJECTED again, at parity with its default.** The copy 1.57% on the
  unseen and 0.97% of their time (the default 1.51% and 0.89%; in the analysis's replay 1.98%
  against 2.07%). It loses 1.34% on its own training rows: the 32-unit network, not the timing,
  holds it over 1%. The loss is spread over every frame, heaviest from 2,049 limbs (2.84% there
  on the unseen).
- **The series under the network's lengths: ACCEPTED**, 0.48% on the unseen, 0.62% by time,
  where the preset's network now loses 1.44% (0.17% by time). End to end, against `316339c`:
  the series 0.955 on the pool and 0.961 on one thread, `trans` 0.997 (`exp_dyn` 16 1.019).
- **Division: ACCEPTED**, 0.21% on the unseen and 0.15% by time (the default, the equations'
  copy, 0.26% and 0.16%), the tables re-measured against it to divisors of 558 and 664 limbs.
  `div_dyn` still reads past 5% at 12 indices the table hands on (9.4%). End to end, against
  `c147896`: `div` 0.992 on the pool and 0.996 on one thread, `sqrt` 1.001, `trans` 0.997.
  Its timings are noisier than the series' (the probes' passes 2.7 to 4.3% apart against 0.7%).
- **The inputs** (both analyses): beyond the remainder flag for division and the kind flags for
  rect (zero already), no input or group is worth more than the spread between seeds, while
  several left out together cost much more. Nothing to prune by measurement.

The files: `target/tuning/rect_final.toml` (`[rect_len]`, `[series]`), `div_final.toml`
(`[div]`'s two tables, `[div_pick]`), the logs beside them. Record: `nn_dispatch.md`, "Division"
and "Rect's block length".

The user, shown the results: "set those as the preset, but don't retune all of the other neural
network tunings. That's okay. We'll save that all for the end, and merge NN div into master."
All four sections went into `presets/aarch64.toml` as the files hold them (`[rect_len]` with
its REJECTED note, `[series]` whole, `[div]`'s two tables beside its other values,
`[div_pick]`), every input kept. The new tables move `div`'s hash, so `[sqrt]`, `[agm]`,
`[bin_split]` and `[series]` warn now as `[exp]` and `[ln]` did: left for the end, with no
hash moved by hand (their values were tuned on the division before). The schema's defaults
are unchanged. `nn_div` was then merged into master.

### The NTT crate's second API (2026-12-03)

Not a tune of the M1: no value of its preset was measured again. The user's NTT crate reached a
stable API (`dd3df93`: plans, a `Tuning` every plan takes, tables a static caller lends), and
BigBits moved onto it from the first crate (`fe508c3`), whose names it had imported one by one.
Asked for in two parts: use the crate's most natural API everywhere, and have the tuning system
set the crate's tuning, with multiplication's dispatch left on its equations. What it left
open is listed by itself in `ntt_integration.md`, to come back to.

**The user's decisions** (asked, 2026-12-03): an untuned NTT runs on the crate's own preset; the
section holds only the fields a tune here can time; the M1 preset's `[mul]` is moved by hand,
with no retune; static entries go to the pool as before.

**What changed.**

- `mul.rs`'s NTT is plans (`mul.md`, "The NTT"): `Product` for products and squares,
  `SpectrumPlan` for middle products and both batch engines. The three primes' convolutions,
  `join3`, the pool gates' `Gates`, the CRT's use, `ntt_accumulate` and the static
  convolution's guards went; `each_task`, the middle product's band sum and correction and the
  batch's working sum stayed. `mul.rs` is 70 lines shorter (608 out, 538 in).
- `verify.rs` is on three 63-bit primes of its own (the first NTT's, as literals under a test):
  the crate exports no prime, and the verifier now shares none with what it checks.
- The batch's bound is 2^176 where it was 2^186 (`NTT_COEF_ROOM` 2^48 from 2^58): the crate's
  primes hold 2^177 either side on either tier. A batch with a scale between the two goes term
  by term.
- Section `ntt` (version 1, upstream of `mul`), `utils::NttKnobs`, `utils::ntt_tuning`,
  `utils::on_pool`, the tuner's `sections/ntt.rs` and `sweep::roof_sweep_whole`; `mul` is
  version 20 without its four `ntt_par*` knobs and their sweep (`tuning_system.md`, "The NTT's
  tuning").
- `presets/aarch64.toml`, by hand: `[mul]` at version 20 without the four lines, `ntt:` added
  to its upstream at the defaults' hash, and each of the 11 recorded `mul:` hashes moved
  (`0ff00bf71f585a64` to `d98ca354f4ff217e`). Values kept; no `[ntt]`, so the M1 runs the
  crate's M1 rows. A build for AArch64 warns of the six stale sections it warned of before and
  of nothing new (a cross-check from x86; nothing was built or timed on the M1).

**The pool's floor, and a first sweep that was wrong.** The section's first form swept
`ntt.pool_from` as the other pool gates are swept: a least-loss cut over calls timed back to
back (`cutoff_sweep_whole`). A quick tune on the 12-thread i7 put it at 30,721 points (the
crate's row for 12 threads has 98,304), and the gate, run again at the normal level on those
values, read the 1,500-limb entries slower: `ntt_entry_dyn 1500x1500` 1.34 [1.18, 1.53] and
`ntt_entry_static<8192> 1500x1500` 1.26, both at 46,080 points of work. The crate's own tuner
says why (`examples/tune.rs` there): back to back the pool's threads are awake, a caller with
work of its own between calls finds them asleep, and near the floor a call moves from a gain
to a loss between the two; so it settles a floor on the worse of the two readings, above every
size at which anything loses. The sweep was rebuilt that way (`roof_sweep_whole`: both
readings, the second with a 200 µs spin before each call, taken off again; the least value
from which pooling never loses in either). The same quick tune then read, pooled over not, by
work: 2.0 to 8.6 under 12,000 points apart; a square of 1,536 limbs with a batch of 3,072
(30,720) 0.77 to 0.87; a middle product of 3,072 (38,400) 0.71 to 0.85; a product of 1,536
(46,080) 1.02 to 1.46; everything past it 0.33 to 0.86. The floor went to 46,081, the same on
each of the two measurements alone, and the gate listed no pooled NTT entry slower. Kinds
differ (a batch's transforms are tasks of their own and gain a size earlier than one
product), and one floor sits past the last of them to lose: the gain left under it read 3.6%
back to back and 2.2% apart, as a mean over the sizes under it.

A second thing the first form had wrong: loads of equal work were dropped but for one (a
static entry has its dynamic twin's work, a batch a square's of half its length), so no static
entry was timed. They are one size now, timed together.

**The gate reads the item after a newly pooled one slow.** In all three gates of the day
`hi_mul_dyn 20`, which reaches no NTT, read 1.28 to 2.10 times slower under the tuned values,
and `ntt_mid_mul_dyn 700`, which went to no pool on either side, 1.10 to 1.41. Each is
timed straight after an item the lower floor had just sent to the pool
(`sqr_static<8192> 4000`, `ntt_sqr_entry_dyn 4000`): the next item's batch starts with the
pool's threads still winding down. Not looked into further, and not a property of those
entries; a gate whose "after" side pools more than its "before" will show it.

No quick tune was kept (`presets/local.toml` deleted; the machine was in use, the fit
probes' passes 6.4 and 9.9% apart in the first two). x86 has no `[ntt]` and runs the crate's rows.

**What was checked** (on the i7, x86-64, which has no preset: the schema's defaults). The debug
suite (665 tests) and the `tune` feature's (679, the random-knob vectors with the section's
own check among them; the floor rule's test and the tuning tests again after the sweep was
rebuilt), `tests/threads.rs` and `tests/one_thread.rs`. Every output hash of `tuning_bias`'s
269 items as on `8a5180b`, the approximate items' too, with 13 new items for the NTT entries.
The static entries' least stacks at N = 8192 (`scratch.md`, "Stack depth": a product 18.7 N
limbs from 12.2 N, a middle product 20.1 N from 8.2 N). `cargo tune list`, `status`, a quick
tune of the section three times and `check` on its file; the third, on the tree as it was
left, put the floor at 46,081 again (on each measurement alone), and its gate read 1.020
[0.868, 1.200] over 282, the section kept, no NTT entry among the ten it listed slower
(divisions and small series at 1.08 to 1.14, each interval down to within 3% of 1: the
machine). Its file went to a scratch path and was not kept. **Not checked:** anything on the M1 or
under Rosetta (the AArch64 line above is a cross-compiled `cargo check`), the 60-bit primes
past a forced `wide` (no test can time a product that takes them by itself), and no tune past
the quick level.

**Against the tree before** (`tuning_bias --compare`, `8a5180b` against this tree, six paired
processes, on the pool, the i7 in use): 0.992 over the 269 items, every hash the same. Two
items moved as only the NTT under them could move them, both static, each just past its
cutoff into it: `sqr_static<8192> 4000` 0.218 [0.192, 0.247] and `mid_mul_static<2048> 700`
0.178 [0.169, 0.187], about five times as fast. No other item moved that way, so nothing
else of the gate reaches the NTT at today's values. Those values (`mul.static_ntt_sqr` 3,884
limbs, `mul.ntt_mid` 672, `mul_dyn`'s price of the NTT) were measured on an NTT about a
fifth as fast, so they very likely send to it far later than this one earns (not swept:
that is the first thing a retune of `mul` would move).

Five small items that reach no NTT read slower in that run (`hi_sqr_dyn 20` 1.22, `hi_sqr_dyn
30` and `series hyper geo8 w16 t16 x128` 1.15, `exp_dyn 16` and `30` 1.06). Both trees built
again with `-x86-branches-within-32B-boundaries` read all five within 3% of 1 (0.989 over the
269): code layout, as on this machine before. One reading held on both pairs of builds and is
**not explained**: `div_dyn` and `div_rem_dyn 1000/60` 1.10 to 1.15 (ten paired processes,
intervals within 2%), and `120/60` 1.06 to 1.08. No source on a division's path changed
(`div.rs` has no diff, and `mul.rs`'s outside the NTT, the batch and the FFT's fold check is
comments), so what is left is how the compiler laid the unchanged code out or inlined it; not
looked into.

**The middle product on a cyclic convolution** (the user's question, 2026-12-03; measured, not
built). The spectrum plan it runs on is one already in effect: each prime wraps at its own
size of at least 2 s + 1, and nothing forms the 3 s coefficients of the whole product. The
crate's `Convolution` on `Shape::Cyclic { n }`, n = `cyclic_len32(2 s + 1)`, is the same band
in one call (the same limbs at 22 lengths from 64 to 65,536, a probe outside the tree). On one
thread it was 5 to 12% slower at most lengths (it brings all n coefficients back through the
CRT where `invert_band` brings s + 2) and 25 to 35% at s = 100, 200 and 400 (`cyclic_len32`
is the least shared length, 15·2^k there, where the plan's primes take their cheapest, 2^k);
it holds 3 words more a limb of s (27 to 31 against 24 to 29), and the crate has no line from
N to n for a static guard. On the pool it is ahead where it matters to a static entry: the
crate counts a convolution's three transforms against `pool_from` together, as a product's,
and each call on a spectrum alone, so at the 12-thread row's floor a convolution is pooled
from s of about 3,300 and the spectra from about 9,800, and between them it was 2.5 to 3.7
times as fast (s = 3,500 to 8,192). Past that: 10 to 30% ahead to 30,000, 5 to 9% behind at
65,536 and 131,072, the only lengths a dynamic middle product takes the NTT at
(`FFT_MID_16BIT_CUTOFF`). The spectra counted the same way (a floor a third as high, the two
forwards side by side) took most of that back: 1.9 to 3 times as fast as now at 3,500 to
8,192, the convolution still 20 to 27% ahead of it to 12,000 and 5 to 15% behind from 16,384.
Three ways on: that change here, the convolution, or a band on the crate's `Convolution`
(one call that brings back s + 2 coefficients), which would be both. The user's to choose.

**Found on the way, left as it is.** The NTT middle product adds column n − 2's carry twice
(once in the two coefficients read below the band, once in `middle_correction`), so it sits up
to n − 1 units of limb 1 above `mid_mul_buf`'s, n − 2 of them on all ones (n = 64: limb 1
reads `0x3d` with a carry where schoolbook has `…fe`). It is inside the n + 2 units the suite
allows and the bound Newton's callers take, and it was the same on the first NTT (a probe on
the tree before, same bits). The new structured-operand test compares by value for it.

**What is stale until the retune at the end** (the user's: the retunes are saved for the end):
every value measured through the first NTT. `mul`'s static NTT cutoffs and the FFT/NTT
boundary's prices, `mul.ntt_mid`, `batch.static_ntt`, division's static NTT knobs, the
tables and networks timed over shapes that reach the NTT, and the batch pick network's
thread-count input, which is read from `utils::ntt_calm` where it was read from
`mul.ntt_par`.

**Where the new NTT crosses, against where the dispatchers switch** (the user's question,
2026-12-03; the i7, balanced operands, the forced entries, the least of seven timings, after
static code went to one thread; the first NTT's from the tree at `8a5180b`; a scratch probe,
not kept).

*Static, the NTT's time over Karatsuba's:* 0.88 at 400 limbs, 0.65 at 600, 0.42 at 1,000,
0.29 at 2,000, 0.27 at 2,500, 0.20 at 4,000. The first NTT, with the threads it had: 4.6 at
400, 2.8 at 1,000, 1.5 at 2,000, 1.01 at 2,500, 0.89 at 3,500, 0.74 at 4,000; on one thread
1.6 still at 4,000. `mul_static` hands a balanced product to the NTT from 2,495 limbs
(`mul.ntt_karatsuba` 5.7, the first NTT's tune, the schema's value too): from under 400
limbs to there it runs Karatsuba at up to 3.7 times the NTT's time.

*Dynamic, the NTT's time over the FFT's:* on the pool of 12, 1.15 at 500 limbs, 1.09 at
2,000, 0.32 at 4,000, 0.30 at 8,000, 0.24 at 16,000, 0.18 at 32,000, 0.21 at 65,000 (the
FFT product is on one thread, the crate's call on the pool past its floor); on one thread
1.08 at 500, 1.07 at 2,000, 1.00 at 4,000, 1.02 at 8,000, 0.96 at 16,000, 0.70 to 0.85 at
32,000 (the FFT's reading moved), 0.78 at 65,000. The first NTT took 2 to 7 times the FFT's
time on the pool and 6 to 10 on one thread, at every size. `dyn_large_priced` prices
Karatsuba against the FFT and takes the NTT only past the FFT's soundness limit (131,066
output limbs): there is no NTT price, so its crossover (between 2,000 and 4,000 limbs on
this pool, near 16,000 on one thread) is not read.

The NTT against itself: at 65,000 limbs 1.86 ms from 19.9 on the pool and 6.9 from 58 on
one thread; static at 2,500 limbs 0.23 ms on one thread from 0.79 with its threads and 1.35
without. Nothing was changed for any of it: the static knob is the retune's, and the
dynamic side waits for the multiplication stack's change and its network (the user, the
same day). A GPU moves neither crossover: by the crate's own measurements (an M1 through
Metal, its `docs/design/gpu.md`) a device call's fixed cost is about 240 µs, more than a
whole product at either, and the device passes one thread from about 24,576 limbs an operand
and eight from about 393,216. BigBits builds the crate without `wgpu`, and static code could
never take it (it needs `std`).

### Static code without std (2026-12-03)

Not a tune: no value was measured. The user's request, the same day as the NTT move: "I
actually want to change how all of the stack code works so that it is compatable with a no_std
user as that is its reason for existing. So that means we need none of the stack algoriothms
touch rayon at all. This will force all of them to be single threaded and it will also require
monomorpising around the current parrallel structure so that it compiles without touching
rayon. This will lead to slow down and that is ok but it is a new standard we have to enforce.
Furthermore, I want to make a no_std test suite to ensure any chnages we make going forward
don't affect that invariant." And on speed: "if runtime performance has to be sacraficed to be
fully core only compliant then that is how it has to be. It should be mitigated where possible
though." The user made the NTT crate `no_std` for it (`ce3e1e2`, which BigBits now pins).

**Chosen with the plan and approved as written:** one static code path in both builds (no
`cfg(feature = "std")` inside static code, so a build without `std` gives the same limbs); the
suite an ordinary test program run against both builds, no bare-metal target; each
dynamic-only item fenced where it stands; x86-64 static kernels require SSE2; static BZ's top
block classed by the static multiply dispatcher; the M1's preset moved by hand, values kept.
The standard itself is in `parallel.md`, "Without std".

**What was done, in the plan's steps.**
1. *The glue on the crate's new output contract.* `ntt_product` hands its output straight on;
   `NttScratch<N>` lost its spare row (16 N + 512 limbs on x86-64, 16 N + 256 on AArch64). A
   static sizing call no longer makes a cache-backed plan: the guard is split by the crate's
   `SLOPE`/`EXTRA` lines and a spectrum's words are half its table's
   (`test_ntt_spectrum_words_are_the_plans`).
2. *Static entries on one thread.* `utils::ntt_tuning_static` (one thread's preset, no pool
   floor; `ntt_off_pool` strips a tuning a test passes); a static middle product and batch
   run where they are called; `exp_static_entry` and `ln_static_entry` sum their chunks in
   turn (`exp_reduced` takes its "in parallel?" as a function, a static caller's says never);
   `ln_static` takes the AGM by `ln_agm_serial` alone; `theta_static_at` runs the `SERIAL`
   plan under every mode; `ln2_static` and `pi_static` sum their series in turn. Gone:
   `static_jobs`, `theta_flow_static`, `static_split_stack`, `MAX_PAR_CHUNKS`, `Threads::Cpus`,
   and six knobs (`consts.static_ln2_par`, `consts.static_pi_par`, `theta.static_par_limbs`,
   `exp.static_chunk_par_work`, `ln.static_chunk_par_work`, `ln.static_agm_par_until`), with
   the tuner's static theta sweep and the static loads of section `ntt`'s pool sweeps.
   Versions: `consts` 1 to 2, `theta` 2 to 3, `exp` 3 to 4, `ln` 6 to 7; the preset's `[theta]`
   lost `static_par_limbs` (258) and the recorded `consts:` and `theta:` hashes were moved.
3. *Monomorphised.* `Node::fork` (in turn by default; the dynamic nodes' is `pool_fork`),
   `SeriesNode::decide` (`Shape::decide_model` by default, `decide_net` for a dynamic node),
   `sqrt::Wrap` (`NoWrap`, `DynWrap`) for the wrapped remainder, `ln_takes_agm` split from
   `ln_agm_serial`, the batch's borrowed-or-owned operand an enum of its own (`Part`).
4. *Core only.* `std::` to `core::` throughout shared code; `utils/fmath.rs` (own `ln`,
   `log2`, `exp2`, `powf`, `sqrt` and rounding; `test_fmath.rs` holds each to `std`'s); the
   static models and the three shared float bounds read it; `karatsuba_cost` and
   `chunking_karatsuba_cost` take whose `powf` as a type (`fmath::Pow`: `MulEq` keeps
   `std`'s, which its constants were fitted with); `bz_2_1_cost` classes by
   `static_dispatch_at`; `adx_available` asks CPUID itself (held to
   `is_x86_feature_detected!` by a test); the SSE2 `compile_error!`; the static number
   types' `Display` on stack rows (`test_bit_nums.rs`).
5. *The feature and the fence.* `default = ["std"]`, `std = ["bigbits-ntt/std", "dep:rayon",
   "dep:rustfft"]`, `#![cfg_attr(not(feature = "std"), no_std)]`; about 470 fences. No
   `cfg(feature)` in a file `build.rs` includes: `canonical` and `row_index` moved into
   `resolve.rs`.
6. *The suite.* `tests/no_std.rs`, `scripts/no_std.sh` (`cargo no-std`),
   `tests/static_no_pool.rs` (`tests.md`).

**No output moved.** `tuning_bias --hash`, 282 items, the tree before against the tree now:
every hash the same, the approximate static entries included (at the gate's shapes a static
entry's bits did not depend on its threads, nor on whose float functions priced it).
`tests/no_std.rs` prints one digest for the approximate entries in the two builds, in debug,
release and under `-C target-cpu=native`; under the M1's values laid over this machine's
build the exact digest holds and every tier is still seen.

**What it cost and gave, on the i7** (12 threads; `tuning_bias --compare`, the tree before
against the tree now, JCC-padded builds, six pairs of processes; reported, not judged).
Geometric mean over the 282 items 0.974.

| Static item | New over old |
|---|---|
| `ln_static<1100>` at 2, 4, 8, 16, 30, 64, 120 limbs | 0.20, 0.25, 0.33, 0.41, 0.54, 0.68, 0.31 |
| `ln_static<1100>` at 300, 500, 1040 | 1.15, 1.54, 3.17 |
| `exp_static<1100>` to 64 limbs | 0.90 to 1.02 |
| `exp_static<1100>` at 120, 300, 500, 1040 | 0.22, 0.72, 1.05, 2.31 |
| `ln2_static<1100>` at 1030, 1060 | 3.10, 3.17 |
| `pi_static<1100>` at 1030, 1060 | 0.86, 0.86 |
| `agm_static<1024>` at 64, 300 | 0.93, 0.93 |
| `ntt_entry_static<8192>` 4000 by 4000 | 1.32 |
| `ntt_entry_static<8192>` 300, 1500 | 0.97, 0.99 |
| `batch_mul_static<4200>` triple 40, 600 | 0.93, 0.95 |
| `div_static`, `div_rem_static<2048>` 200/100, 2000/1000 | 1.01, 1.01, 1.00, 1.01 |
| `mul_static<2048>` 64, 400, 1000 | 1.03 [1.01, 1.04], 1.00, 1.00 |
| `hi_mul_static`, `mid_mul_static`, `rcp_static` | 0.96 to 1.02 |

A thread cost a short call more than it saved, so the small static shapes are faster, some
five times; the long ones lose what their threads gave, up to 3.2 times. `mul_static` at 64
limbs is the static model's own `powf`. Static division did not move with BZ's classifier.

Among the dynamic items (0.987 as a group), outside 5%: `div_dyn` and `div_rem_dyn` 0.85 to
0.93 from 8/4 to 160/128 limbs and 0.885 at 1000/60, the item that read 1.10 to 1.15 after
the NTT move with no source on its path changed, and has none now either (taken for the
build's layout both times; not profiled); `agm_dyn` 0.92 to 0.94; `theta_dyn<5>` 0.93 at
100 limbs and 1.10 [1.06, 1.15] at 300; `exp_dyn` 1.05 to 1.06 at 2, 4 and 8 limbs. That
last was looked into: it is the own `log2` in the series' tail bound ("What is left", 20).
Summing `fmath`'s `ln` and `exp2` series in pairs (same terms, every hash the same) took
`exp_dyn` to 0.955, 0.970 and 0.983 of that at 2, 8 and 30 limbs.

Two more runs of the `trans` items alone, the tree before against the tree with the pairs,
say how far one run can be trusted on a small item: `exp_dyn` at 2, 8 and 30 limbs read 0.89
on the pool and 0.94, 0.92, 0.91 on one thread (`RAYON_NUM_THREADS=1`), where the first run
and the pairs' own A/B put them near 1.01. Runs of two builds differ by more than the few
per cent in question; only a swap of one function between otherwise equal builds, as above,
reads that fine. `theta_dyn<5>` in those runs: 0.92, 0.91, 0.93 at 100, 300 and 1200 limbs
on one thread; on the pool 0.93, then 1.28 [1.19, 1.37] and 1.16 [1.03, 1.31] past its plan
gate (256 limbs by default here), where its ops are tasks of one rayon scope. That path's
source is as it was (`theta_flow_dyn`, `theta_plan`, the gate), and the raw times say what
the item measures: at 300 limbs 254 to 257 µs on one thread and 429 to 477 on the pool in
the tree now, 280 to 282 and 372 to 409 in the tree before; at 1200 limbs 1.07 ms and 1.31
now, 1.18 and 1.06 to 1.11 before. The threaded plan loses to the in-order run at 300
limbs in both trees and gains nothing at 1200: past this untuned gate the time is the
pool's hand-off, which moved between the builds, and not theta's arithmetic, which got
faster. It is the gate's default that is wrong for this machine ("What is left", 20).
`exp_dyn` 500, whose chunks fork, read 1.03 to 1.10 over the runs on the pool (1.34 to
1.42 ms either tree) and 0.86 on one thread (1.70 ms from 2.07).

**The logarithm in exp's term count** (the user, on the report: "that is the only one that
is concerning"). A series finds its term count by a search on its tail bound (`min_end`:
doubling, then bisection, about 2 log2 n + 2 steps), and exp is a series a chunk. `Exp`'s
bound was a float logarithm a step (Stirling's bound on log2 m!). Counted: an exp of 2 limbs
makes 4 searches and 26 logarithms, one of 8 limbs 6 and 40, one of 30 limbs 8 and 70, one of
1,040 limbs 19 and 220; `exp_static` a few fewer. With `std`'s `log2` those were always
there, about 6 ns each, 4% of an exp of 2 limbs; `fmath`'s own, which static code must use
and the two families share so that both count the same terms, took about 21 ns, then 16 once
its series was summed in pairs (14% and 11% of that exp). Raw times of `exp_dyn` at 2 limbs,
the least of three runs: 3,922 ns with `fmath`'s `log2` as first written, 3,800 with its
pairs, 3,539 with `std`'s swapped in; at 8 limbs 7,394, 7,227, 6,862; at 30 limbs 23,117,
22,681, 22,251. Two cures were built, and both stand. The bound under 1,024 terms is a table
(`trans::EXP_LOG2_FACT`, entries of `u16`, 2 KB), `exp_log2_fact` evaluated at compile time,
so the counts are the function's to the bit and a frame under about 300 limbs runs no
logarithm, in either family: 3,387, 6,612 and 21,717 ns, better than `std`'s. And the
logarithm the bound is made with was made quick (next paragraph). The table was taken out
for an hour, with the function tables ("That way we don't have to use any table") and
put back on the user's word once its worth was measured ("ok yea I guess we can use a
compile time table. I just philosophically don't like tables, but if it works it works").
The rule it leaves (`series.md`): a tail bound is asked at every step of a search and must
be cheap. `ATanh`'s bound is integer arithmetic already; `agm_wins` and `ln_sqrt` read
`fmath` once a call, which no timing shows.

**The quick float functions** (the user, the same day, on how the own `log2` was written: "I
feel like you could just convert the f64 to bits and do exact bit manipulation to get log2
that shouldn't take 22ns", and then "It doesn't even need to be exact since we're just doing
a search for the correct term count. For our hand rolled version we can except an error on
the order of like 2^-16 or maybe even 2^-8. That way we don't have to use any table"). As
first written `fmath::log2` took the exponent off the bits and then summed
2 atanh((m − 1)/(m + 1)) to 2e-15: a division and a polynomial of ten terms, 9 ns a call
side by side and 24 where each call waits on the last (`std`'s 5 and 14.6). It is now the
exponent off the bits and, with f the mantissa's fraction, log2(1 + f) = f + f (1 − f) g(f)
with g a quartic: exact at both ends of a power of two's span whatever g is, so exact at a
power of two and with no step between spans. g is fitted at Chebyshev points and then
lowered until it is nowhere over the true g (`scripts/fmath_fit.py`: plain Python, a
400,000-point grid; it prints every degree's coefficients and error), so `log2` is under the true value by at most 1.6e-5 (2^-15.9) and
over it by rounding alone, and it never falls. Everything that is not a normal positive
float leaves by one test of the bits to a cold path. 3.6 ns a call and 13.7 chained:
quicker than `std`'s. `powf` is 2^(y log2 x), its second half (`exp2`, nothing else's) the
same form on 2^f with a quadratic, within 1e-5: 15.9 ns where `std`'s is 16.1. Between the
two came a version on tables (128 cells, the chord over a cell, built at compile time from
the first versions: 3.5 ns and 10.5), dropped for the user's "no table".

Who reads them: every static cost model and gate (`div_alg_dispatch`, `bz_2_1_cost`,
`fft_cost`, the Karatsuba forms under `Own`, `ln_sqrt`, `agm_wins`), each of which prices or
places a boundary, so any answer is a correct one; and exp's tail bound, which must stay a
lower bound and does, since the error is on the low side (it costs (m + 1/2) 1.6e-5 of a
bit at m terms; `test_exp_tail_bound_is_under_the_factorial` holds the bound under log2 m!
to 300,000 terms). Measured (the i7, JCC-padded builds): all 282 hashes as before, so no
static pick and no term count in the gate's items moved; against `std`'s `log2` in the
bound, paired, `exp_dyn` 1.004, 0.999, 0.992 at 2, 8 and 30 limbs and `exp_static` 0.995,
0.991, 0.993; raw, `exp_dyn` 3,550, 6,838 and 22,232 ns in a sitting where `std`'s read
3,530, 6,843, 22,237 and the bound's table 3,376, 6,614, 21,813; `mul_static` at 64 limbs
1.006 against the table version, inside its interval. So with no table at all an exp reads
as it did with `std`'s, and the bound's table is worth 5% of an exp of 2 limbs over that, 3%
at 8, 2% at 30 and nothing from 120, which is why it is back (above). As it stands, the
bound's table made by the quick `log2`: `exp_dyn` 3,389, 6,593 and 21,616 ns, `exp_static`
4,912, 11,958 and 32,183 (5,137, 12,250, 32,630 with `std`'s in the bound), all 282 hashes
as before.

Fewer bits were timed and not taken: with g a cubic (2^-13.1) a chained call is 12.1 ns,
with g linear (2^-9.6) 10.0, with no g at all (e + f, 2^-3.5, still a lower bound) 6.4,
against 15.6 for the quartic in the same harness (kernels alone, before the edges were
made one test). At 26 logarithms that is 1% of an exp of 2 limbs at most, for a price whose
error would show in a difference of two nearby powers (Karatsuba's cost form), so the 16
bits stay. Any of them would be sound: the lowering keeps each on the low side.

**The stack** is the caller's now, where a fork's branches each had a thread's: measured for
every static entry at four N (`scratch.md`, "Stack depth"). exp and ln take 80 N to 120 N
limbs in a release build and two to three times that in a debug build. The N = 16600 shapes
that overflowed a forked worker's stack (`CLAUDE.md`'s known issue until now) run on a stack
of 16 MB.

**Found on the way, not fixed:** the static number types' operators ("What is left", 20).

**Not checked:** the M1 and Rosetta (a cross-compiled `cargo check` for AArch64 Linux, with
`std` and without); a target with no operating system; a tune of anything.

### Karatsuba's unbalanced products by its own recursion (2026-12-04)

Not a tune: no value was measured. The user's rewrite of `karatsuba_core` by hand, toward a
dispatcher to come: one core that takes a level at a split of the long side, a Karatsuba level
where the short side passes the split and a cut of the long side alone where it does not, so
that the recursion chunks an unbalanced product and `chunking_karatsuba` goes. The split is
⌊l/2⌋ (it was ⌈l/2⌉), which the user chose so that the last add needs no fold of a limb that
does not fit.

What fitting it took (`docs/mul.md`, "Karatsuba"):

- **The sums start from the high parts**, the longer ones at ⌊l/2⌋ (`add_buf` asserts its
  left side is the longer: the low part first panicked at every odd length).
- **The cross buffer is the cross product's own length** (l − half + max(half, s − half) + 1),
  not 2·half + 1, and only that much is added.
- **s = half + 1 cannot take a Karatsuba level without the fold** (for an even l the middle
  term's top limb is the product's own; for an odd l the cross product is a limb too long), so
  `karatsuba_split` cuts the long side at s there. That keeps the one-add tail; the other way
  was to keep the fold for that shape.
- **The unbalanced cut holds its top limb in a wider output.** As first written it returned
  a1·b's top limb whatever the output's width, and the recursion hands wider outputs down.
- **The cut keeps only the overlap** (the cleanup the same day, `/simplify`): a0·b goes to
  `out[..cut + s]`, the s limbs a1·b overlaps are kept aside, and a1·b goes straight to
  `out[cut..]`. As first built a0·b took all of `out` (its leaf zero-filled everything above
  it, and a Karatsuba level under it scanned those zeros back in `buf_len(z2)`) and a1·b went
  whole to the cross buffer and was added: a review's model put that at about 1.5 l limb
  passes a cut level, 6% of 1001 × 64 and 13% of 16001 × 64 (estimates, not timed). Products
  are bit for bit the same.
- **Scratch**: a cut's cross buffer is its s kept limbs, so an unbalanced product asks about
  s·log2(l/s) + 2s, near chunking's 4s (as first built, before the cleanup, about
  l + s·log2(l/s) + 2s). At most about 1.3 N for a product that fits N at the default boundary
  (it was 1.8 N), under 1.5 N with Karatsuba from 4 limbs, so the static guard of 2N stands.
  `find_karatsuba_scratch` walks both products of a cut whose halves differ, where chunking's
  sizing was two calls (a pair form that walks O(depth) was proposed and left: at most about
  0.8% of a product, an estimate).

Checked first on a limb-exact model in Python (checked buffer lengths, unwritten scratch, every
shape from 3 limbs to 34 with Karatsuba from 4 limbs, exact and wider outputs, all-ones and
structured operands), as `fixed_bugs.md` asks of a change to this arithmetic; then the suite.

**Not done.** `mul.kara` and both Karatsuba fits (`mul.kara_rec_*`, `mul.chunk_rec_*`), the
static ratios (`mul.ntt_karatsuba`, `mul.ntt_chunking_karatsuba`) and every table and network
over shapes that reach Karatsuba were measured on the kernel that went. No version was moved
(no knob and no equation's form changed) and nothing was timed, old against new.

### Karatsuba's scratch sizing (2026-12-05)

After the user asked when `karatsuba_mul`'s scratch-short fallback fires. A probe (every path of
the recursion, each sum carried or not, at every Karatsuba shape to l = 3000) found the stand-in
sizing short for some operands at 6,454 of 4.3 million shapes on the default table and 871,671 of
4.36 million on the M1's: both tables are non-monotone at their boundary, so a level's cross
product a limb under the stand-in (the cross product with both sums carried) could be Karatsuba
where the stand-in was schoolbook and reserved nothing. Each time the product that fell back was
one at the boundary (54 × 54 at most on the default, 50 × 48 on the M1's), a near tie. The static
guard was never short within contract.

**An exact walk, built and dropped.** On the user's word it walked every distinct product a level
can make and remembered the Karatsuba shapes (a fixed array of 64, as static code needs): equal
to the need at every shape to l = 3000 on both tables, meeting a few dozen shapes (55 at
16000 × 16000). Its cost, on the i7 with the machine in light use (`taskset` to one core, medians
of nine batches, runs up to 10% apart): 15-18 ns at 56 × 56 to 96 × 96, 68-77 ns at 112 × 112 to
200 × 200, 44-50 ns at 107 × 55, 190-230 ns at 256 × 256 and 300 × 160, against 10-15, 24-32,
11-15, 50-67 and 30-39 ns for the stand-in sizing: 1.0-1.5% of `karatsuba_entry_dyn`'s call at
the smallest Karatsuba shapes where the stand-in's was at most 0.9%. Visiting each distinct
product once rather than all six took 15-25% off; reading the table once a walk, nothing
measurable. The user judged it too dear: a fallback that fires rarely is better than that much
time spent sizing, and the sizing may ask too much where it is inexact, never too little.

**What is kept: a schoolbook stand-in reserves its own cross buffer**, as if it took one level
whose products are schoolbook. No table read is added (the stand-in's split is arithmetic), and
it timed as the stand-in sizing did (10-12 ns at 56 × 56 and 107 × 55, 23 at 112 × 112, 29-50 at
300 × 160 and 256 × 256, 228 at 1024 × 1024). It covers the need at every Karatsuba shape to
l = 3000 on both tables, asking past it by 42 limbs on average and 55 at most on the default
(54% of the need at most, at 55 × 55) and 33 and 49 on the M1's; at most 1.333 and 1.336 times
the product's length, against 1.321 and 1.329 needed. It is not a bound for every table: one it
misjudges fell back to schoolbook as before, correct and a little slower there (and panics since
the fallback went: "Karatsuba's scratch-short fallback removed").

Also tried and left: a bound that ignores the table below the top (every shape from 4 limbs
Karatsuba), following only the largest product. It fell short at about 3,000 shapes per table
(the need without a table is not monotone either) and asked 80 to 100 limbs past the need on
average. Under any table a product needs at most 1.79 times its length (12 × 8; 1.50 from 128
limbs), so the static guard of 2N is never short within contract.

### Toom-3's limb kernels in asm; inc and dec one loop (2026-12-07)

On the user's word that `add_rsh1` (with `sub_rsh1`, `rsub_rsh1`) and `addsub_divexact_by3` read
better as asm, and that inc and dec could share a back end. All four were safe Rust in chunks
that LLVM matched to carry chains. **On AArch64 it does not**: `borrowing_sub` compiles to
`subs`, `cset`, `subs`, `csinc` a limb (no `sbcs` chain), so `sub_rsh1`, `rsub_rsh1` and the ÷3
of a difference ran a dependency two or three deep a limb (`carrying_add` got its `adcs`). On
x86-64 the loops were GMP's shape already: rsh1 4 limbs a block with its carry saved and
restored on the chain each block (`setb`, `movzx`, `bt`), and the ÷3 8 limbs a block at its
bound, the step's `sub` then `sbb`, 2 cycles a limb.

**What was built** (`utils.rs`): each kernel one asm template a mode, one per architecture.
x86-64's rsh1 runs 8 limbs a block (13 registers) with CF kept in a register (`sbb r, r`, then
`add r, r`) across the `shrd`s, its top limb by `rcr`; its ÷3 4 limbs a block, CF kept the same way
across `mul`, `sub` and `sbb` (8 a block would need 14 registers, for a few percent at most).
AArch64's run 4 limbs a block by `ldp`/`stp`; `extr` leaves C alone, so rsh1 keeps nothing, and
the ÷3 keeps C by `cset` and `cmp` around its `subs`/`sbc` steps. Inc and dec are one loop
(`carry_asm::<ADD>`): add 1 or all ones, stop at the first limb that does not wrap (to 0, or to
all ones), on a compare and not a flag, so one body serves both on both architectures.

**Timed on the i7** (pinned to a core, every function page-aligned, minimum of 5 to 7 rounds
taken in turn, the machine in light use): the rsh1 kernels at 401 to 1,601 limbs 0.75 to 0.89
of their time, at 3,201 and 6,401 0.94 to 1.08 (both read at L2's pace); the ÷3 0.93 to 1.03;
an inc and a dec of one limb 0.83, carried through 4 and 64 limbs 0.65 and 0.74. In Toom-3
(samply, about 20,000 samples a shape) the rsh1s' share fell from 1.18-1.82% to 0.97-1.57% of
`toom/600x600`, `2400x2400`, `900x600` and `3000x400`, and the ÷3's moved by 0.12 points at most
either way. End to end, within the noise: `toom/*` 0.973 to 1.009, `kara/*` 0.990 to 1.001. The
harness's digest did not move. **AArch64 was compiled (release, and without `std`) and its
disassembly read, but neither run nor timed**: there was no M1 and no emulator. It needs
`cargo test --lib` there before it is trusted. (Run and timed on the M1 the same day: the next
section.)

**Not built: an asm `inc_into`/`dec_into` for `addsub_into`'s tail.** The tail (the carry loop
past y's end and the copy after it, with libc's memcpy) measured 0.04-0.25% of every product
profiled (`toom/*` above, `kara/600x600`, `800x250`, `2400x1600`). The long tails (a Karatsuba
level's sum on an unbalanced shape, up to half the long side; Toom-(3,2)'s b0 + b1) are mostly
the copy, which memcpy does faster than any carry loop could; the short ones (0 to 2 limbs, in
the evaluations) cost a call. Left: `add_asm` and `sub_asm` are still two loops that differ by
`adc` and `sbb` alone, which one template could serve as the rsh1s' does. (One template on each
architecture since: the next section.)

### The AArch64 kernels run and timed on the M1; add and sub 4 limbs a block (2026-12-07)

On the user's word, the same day, that the kernels above work and are fast on AArch64. **Run:**
`cargo test --lib` on the M1 before any change, 685 passed: every AArch64 kernel of the section
above was right as built.

**Timed** in a scratch harness: verbatim copies of the kernels, each first held to a `u128`
reference at every length to 70 and past it, three-operand and in place on either operand;
cycles a limb by a chain of dependent `add`s (3.20 GHz), on mains power. The rsh1s ran 1.03 to
1.05 cycles a limb from 128 limbs and the ÷3 2.00 from 512, each at its chain's floor (the
`adcs` chain, 1 a limb; h's `subs` then `sbc`, 2). Inc and dec take about 6.5 cycles an op on
one limb (the same limb stored and loaded again) and 1.1 a limb carried through 64. Nothing to
gain there: their cost at short lengths (at 8 limbs, 1.7 cycles a limb for the rsh1s and 2.3 for
the ÷3) is under any call Toom-3 makes, which hands them 2k + 1 ≥ 135 limbs.

**Add and sub were not at theirs.** `add_asm_aarch` and `sub_asm_aarch` ran a limb a loop: 1.10
to 1.43 cycles a limb from 32 to 4,096 limbs, 2.7 to 2.9 at 8. They are now one template
(`aors_aarch`): a limb and then a pair by `tbz` on the length's low bits, then 4 limbs a block by
`ldp`/`stp`, any length (0 included). A call whose every pointer waits on the last call's carry,
in cycles a call:

| limbs | 16 | 64 | 128 | 1,024 | 4,096 |
|---|---|---|---|---|---|
| a limb a loop | 34 | 87 | 183 | 1,184 | 4,825 |
| 4 a block | 29 | 79 | 143 | 1,039 | 4,112 |

8 a block tied 4 at every length and holds 12 registers to 4's 8, so 4 was kept: the function is
inlined at every call. `#[inline]` stays: `#[inline(never)]`, as x86-64's has, read 0.2 to 0.5%
slower end to end. With only one operand's address waiting on the carry, the in-place timings
read erratic bumps (24 limbs: 43 cycles for 34), the next call's loads of x running ahead of the
last call's stores to it; every pointer tied, they went.

End to end (`toom3_profile time`: the tree before, the change inlined and out of line, alternated
over four rounds; minimum a case, paired ratios within about 1%): `toom/*` 0.924 to 0.962,
`kara/*` 0.923 to 0.958, `static/*` 0.926 to 0.952; the items of the kernels not changed (the
control) 0.97 to 1.01. The digest did not move (0x7fdd3dd1bb93c5bf). Every path through
`add_buf`, `sub_buf`, `add_into` and `sub_into` takes the new loop, dynamic and static; nothing
was retuned for it (Karatsuba's fits and `mul.kara` were stale already: "Karatsuba's unbalanced
products by its own recursion"). `test_add_buf_sub_buf_every_length` holds both architectures'
loops to a limb loop at every length to 40; a fault planted in the one-limb head failed it at
its first case.

**One template on each architecture** (the user's word the same day: macros on both or on
neither). x86-64's add and sub are `aors_x86`, as the rsh1s and the ÷3 are a template on each.
Its code for `add_asm_x86` and `sub_asm_x86` (`--emit asm` for x86_64-apple-darwin, before and
after) is the same instruction for instruction, so the i7's timings stand. `aors_aarch` then took
its siblings' convention: `$c0`, C's value for nothing owed, set by `cmp {c}, #1`, and the macro
returns `c != $c0`. That is a `mov` of the constant more at entry than the `adds xzr` / `subs
xzr` it replaced, and was not timed again. The contract both share (dst may be lhs or rhs) is on
`add_asm` and `sub_asm`.

**Measured, not built: two carry chains.** NZCV is renamed, so a chain whose C is kept (`cset`)
and restored (`cmp c, #1`) around 4-limb chunks of another runs beside it. The low and high
halves so interleaved, then the low half's carry carried into the high half: 916 cycles a call at
1,024 limbs for 1,039 (0.87 cycles a limb), 12% fewer from 48 limbs, more at 32. It needs that
fix-up, a split for every length and a floor. Its end-to-end worth was not measured: from the
4-limb block's (15 to 25% fewer cycles in the loops, 4 to 8% off a product), perhaps 2 to 3%.
For the user's word.

### Karatsuba's scratch-short fallback removed (2026-12-07)

`karatsuba_mul`'s checks that took schoolbook where its scratch was shorter than a level asks
went in `c73c96d` (with Toom-3's optimization) and were not recorded then; the docs were brought
in line on the user's word of 2026-12-07, which kept the removal. A level now cuts its cross
buffer from the scratch unchecked, so a short scratch panics (`mid > len`). Within contract
nothing reaches it on the default table or the M1's ("Karatsuba's scratch sizing"); a static
entry's operands past N can, and so can a table the sizing misjudges, which breaks invariant 1
for `mul.kara`: the profiling passes of 2026-12-05 and 06 saw `random_knobs` fail on it (not
rerun since). `test_karatsuba_static_unbalanced_scratch_fallback` failed on its two scratch-short
cases (127 × 64 at N = 64, 197 × 64 at N = 81); they were dropped, and its exact case kept as
`test_karatsuba_static_unbalanced_scratch_exact`. `karatsuba_sqr_entry_static` keeps its own
check at the entry (schoolbook where the guard is short). The tables were made safe by the
sizing on 2026-12-08: "Karatsuba's scratch sized for every table".

### Karatsuba's scratch sized for every table (2026-12-08)

On the user's word to fix the panic. `random_knobs` failed in section `div`, vector `random 2`
(seed 24301): `rcp_static::<1024>` → `hi_mul_static` → `mul_static` → `karatsuba_entry_static`,
three levels down, `mid > len`. The stand-in sizing read the vector's `mul.kara` and fell short,
and the vectors after it had never run.

**The fix keeps the fallback removed and makes the sizing a bound under every valid table.** A
table can only make a product schoolbook, which asks nothing, so the need with every product of
s ≥ 4 Karatsuba (`KARA_ALGS`'s least) is at least any table's, by induction on the recursion.
`karatsuba_level_scratch` now bounds that worst case and reads no table:

- A level on a long side of L keeps at most 2⌈L/2⌉ + 1 limbs (a Karatsuba level's cross buffer, or
  the s ≤ ⌊L/2⌋ + 1 a cut keeps) and leaves products of at most ⌈L/2⌉ + 1 limbs a side, so
  `kara_long_bound(L)` (that sum down to 3 limbs) is non-decreasing and bounds any product of a
  long side up to L.
- The levels that cut the long side alone (s ≤ ⌊l/2⌋ + 1) keep s limbs each; the long sides of a
  depth are within a limb of each other, so the walk follows both, and bounds a long side under
  2s − 2 (a Karatsuba level) by `kara_long_bound`.

Measured against the exact worst case (a memoised walk over every product a level can make, each
sum carried or not): never under it at every shape to l = 3000 nor at 20,000 shapes sampled to
2^20; past it by 1 limb on average and 16 at most to 3000, 19 at most sampled. On the default
table it asks 54 limbs past the stand-in on average (124 at most), as the worst case itself does
(55, 124). A product that fits N asks under 2N (1.89 times its length at most, at the smallest
shapes), so the static guard is never short within contract. Two loops of integer steps, no
table read where the stand-in read one at each step; not timed (the dispatch is to change).
A simpler envelope (one bound for every long side under 2s − 2) was also never short but asked
up to twice the need (1,500 limbs past it near l = 2s). `find_karatsuba_scratch` still reads the
table once, at the top, so a schoolbook product asks nothing.

`test_karatsuba_scratch_covers_every_table` holds it to the worst case at every shape to 700 limbs
and at 3,000 scattered to 2^22, within two limbs a level (plus four: 7 × 5 asks 21 for 14).
`random_knobs` passes every vector; the debug suite, the tune build's, `scripts/no_std.sh` (the
exact digest unchanged) and the process tests pass.

### Karatsuba's square in line with the product (2026-12-07)

On the user's word, after asking what of the product's rewrite ("Karatsuba's unbalanced products
by its own recursion") applies to the square. Not a tune; nothing was timed.

- **The split is ⌊n/2⌋**, `karatsuba_split(n, n)`'s, with its cross length (2⌈n/2⌉ + 1, as
  before). The high half is the longer at an odd n; the sub-squares are the same sizes as at
  ⌈n/2⌉, with z0 and z2 swapped, so the sizing's stand-in (⌈n/2⌉ + 1) and the cost stand. The
  cross term now fits `out[split..]` of an exactly sized output from n = 4: at the ceiling split
  an odd n needed 7 (5 had a cross term a limb too long), so the entries take a level from 4,
  where they took none at 3 or 5.
- **The sum is `sum_into`'s**, from the longer (high) half in one pass (`add_into`), where it
  was a copy and an `add_buf`.
- **The output is not zeroed first.** z0 and z2 tile it and each is written whole (`sqr_buf`
  fills a wider output past its top limb, and a level fills its own), so the 2n-limb fill a
  level was a dead write.

The tail is the product's: `sub_prim` for z2's top limb, one add, its carry returned. The
tuner's forced level (`mul.karatsuba_sqr`'s sweep) takes its split from `karatsuba_split`; at
the ceiling split the new core would panic at an odd n (its sum would start from the shorter
half). `mul.karatsuba_sqr`'s minimum stays 5, though a level needs only 4 limbs now (3 would be
valid; its doc still says 6), left for the tuner's turn. `test_karatsuba_sqr_split_shapes` holds
both entries to schoolbook on structured operands into exact and garbage-filled wider outputs;
`test_karatsuba_sqr_entry_dyn` takes 4 and 5.

### Toom-3's square: five squares, after four squares and a product; its cut a constant (2026-12-07)

On the user's word, on the branch `toom-3_sqr_CH`. Not a tune; nothing was timed.

**Built first: four squares and one product** (Chung and Hasan's asymmetric SQR3, to set against
an all-square form on another branch). S0 = a0², S1 = (t + a1)², S2 = |t − a1|², S3 = a1 (2 a2),
S4 = a2², t = a0 + a2; T = (S1 + S2)/2, c1 = S1 − T − S3, c2 = T − S0 − S4. About 13k + 5r limbs
of passing a level (18k at r = k), all adds, subtracts and fused shifts, against about 25k for the
all-square form with its ÷3 and the `add_mul` and `sub_mul` rows; 3k + r + 2 of scratch.

**Replaced the same day by five squares**, after the user asked which to expect to win, since
the stack under it is not tuned enough to time the two. The two differ by one call and the
passes: the product form wins where M(k) − S(k) = (1 − σ) M(k) is under what it saves, about 11 to
15 cycles a limb of k. Estimated, not measured, from the row kernel's 1 to 1.3 cycles a limb
product: σ = S/M about 0.64 at k = 67 (the square schoolbook, the product one Karatsuba level),
M − S about 1,600 cycles against 750 to 1,000 saved; at k = 200 about 9,000 against 2,200 to
3,000. The product's extra grows as k^1.58 and the saving as k, and the product recurses as a
product (`toom_33`'s two evaluations a level). The product form would break even only with σ
about 0.8 at the cut and nearer 1 above it. BigBits' ÷3 is already one fused pass
(`addsub_divexact_by3`), which takes most of what the asymmetric form saves; GMP's
`mpn_toom3_sqr` keeps five squares. Measurable without the stack tuned if wanted:
`karatsuba_sqr_entry_dyn` against `karatsuba_entry_dyn` at k = 67 to 700 for σ, and
`toom3_profile`'s `kern/*` for the passes.

**What is built** (`docs/mul.md`, "Toom-3", the square): `toom_33` with a = b. p2 = p1 + a1 +
3 a2 as `toom_33` makes it (`add_mul`), not ((p1 + a2) << 1) − a0, which takes a shift and a
subtraction; the interpolation is `toom_33`'s with vm1 ≥ 0. Scratch 4k + 2 a level (vm1 and v2;
p1 and p2 wait in the output).

**The cut is a constant** (the user's edit, begun on this branch and finished here: an argument
"ugly and not needed"). `toom_3_mul`, `toom_33` and `toom_32` read `TOOM_3_GUESS`; `is_toom_3_at`
is `is_toom_3`, `find_toom_3_scratch_at` is `find_toom_3_scratch`, and `toom_3_entry_dyn_at`
and `toom_3_entry_static_at` are gone. The square has its own, `TOOM_3_SQR_GUESS` (200). What
it cost the tests: Toom levels from 5 and 9 limbs can no longer be forced, so the sweep of every
shape to 72 limbs is now every shape from the cut to 24 past it and a band at three times it,
and the worst-operand shapes run at k from a third of the cut to the cut (45 shapes, from 108).
The breakages they were checked against (a step's sign, the (3,1) overlap, the spilled limb,
vinf's top limb) were checked at the forced cuts and not again at the GUESS.

Checked, for each form: the suite with the square's tests (`docs/tests.md`, "Toom-3's square"),
three faults planted in its tail each caught (for five squares: vinf's top limb not doubled into
c3, not taken from c2, and c2's borrow not taken from v1's top limb), `scripts/no_std.sh`, and
`toom3_profile check` on every case, the square's with them.

### The square's diagonal pass in asm (2026-12-07)

The profile-driven pass over the Toom-3 square (on the user's word; artifacts, untracked:
`.prof-opt/2026-12-07-toom3-sqr/`).

**What the profile showed.** The square's time is 85–90% under the cut, in `sqr_buf`. Of that,
6.8–8.5% of `toomsqr/*` was `double_add_sqr_diag`: more than any of the Toom level's own passes,
which take 10–16% in all.
- Each diagonal limb ran about 22 instructions.
- Its carry ran through `add`, `adc`, `setb`, `or` and `movzx` each limb, two u128
  `overflowing_add`s ORed, so the loop was chain-bound at about 5 cycles a limb.

**Tried first, in Rust:** `carrying_add` over `as_chunks::<4>`.
- **x86-64:** eight `adc` a block. Alone it ran 1.65–1.83× faster at 34–68 limbs.
- **AArch64: no `adcs` chain.** LLVM fused the low add into `madd` and rebuilt the carry with
  compares and a branch on it (`b.hs`, `tbz`) at every step. That is likely slower than the old
  loop, which is branchless there (`adds`, `adcs`, `cset`, `orr`).
- Every unrolled form tried did the same: the u128 `carrying_add`, the squares first, a limb a
  step. Only a one-limb loop compiled branchless, and it is 1.17–1.22× on x86-64.

**Built, on the user's choice of an asm kernel per architecture:** `Rows::diag`, a fourth row
method:
- **x86-64 ADX** (`adx_sqr_diag`): the doubling on OF (`adox o, o`) and the squares on CF
  (`adcx`), with CF set to the bit in by `neg`. Four limbs of x a block. The loop is counted with
  `lea` and `jrcxz`, its test at the bottom because `jrcxz` reaches only 127 bytes and the block
  is 210.
- **AArch64:** one `adcs` chain; `extr` and `orr` double, and `sub`/`cbnz` count; four a block.
- **x86-64 without ADX, and other targets:** the trait's default, the Rust loop as it was. Not
  timeable here: the i7 has ADX, and nothing forces the other rows.

**Measured on the i7** (every function page-aligned, pinned to core 2, minimum of 5 to 7
interleaved rounds; the desktop in use and one thermal zone at 81 °C, so round spreads of 2–25%):

| cases | time ratio, after / before |
|---|---|
| `toomsqr/*` | 0.954 to 0.975 (0.956 at 1200, where the first run read 0.995) |
| `karasqr/*` | 0.931 to 0.954 |
| `staticsqr/*` | 0.954 to 0.988 |
| `toom/*` products, which take no diagonal pass | 0.987 to 1.009 |

- **In place** (samply, about 32,000 samples): the pass fell from 6.80% to 3.84% of
  `toomsqr/600x600` and from 8.48% to 5.10% of `2400x2400`, 1.74–1.85× faster where it stands.
  The row loop's skid samples fell too, from 1.83% to 1.19%.
- **Unchanged:** the digest (0x05e586d1521efae4) and the approximate entries' no_std digest.
- **AArch64 was compiled and its asm read, but neither run nor timed** here. (Run and timed on
  the M1 the same day: the next section.)

### Toom-3's square on the M1: checked, the diagonal timed, `sub_twice`, the cuts (2026-12-07)

On the user's word ("make sure it functions and is optimized for aarch64"). On the M1, mains
power, charged; `mediaanalysisd` held about 73% of one core for the first half, so every timing
below alternates its variants A B, then B A, over 6 rounds (10 at 300 limbs) and reads the paired
ratio of each round's minimum, with function and block alignment of 64 (scratch worktrees,
removed).

**Checked.** `cargo test --lib`: 691 of 691, `test_rows_diag_carries_tails_and_guards` (the
AArch64 `diag` asm's first run) among them; `scripts/no_std.sh` passes (the approximate digest
0x6ee510850c699823 both ways); `toom3_profile check` every case, its digest **0x05e586d1521efae4,
the i7's**: the M1's asm gives the ADX build's limbs.

**The diagonal pass in asm, timed** (the Rust loop, the trait's default, against the asm):

| cases | time ratio, Rust loop / asm |
|---|---|
| `toomsqr/*` | 1.032 to 1.054 |
| `karasqr/*` | 1.040 to 1.045 |
| `sqr_buf` at 8 to 71 limbs | 1.038 to 1.088 (most at the shortest) |
| `toom/600x600`, which takes no diagonal pass | 1.000 |

**Where the square's time goes** (samply, 80,000 samples a shape): `sqr_buf` 82% of
`toomsqr/600x600` and 75% of `2400x2400` (with `karatsuba_sqr_core` 4.8% there); a Toom level's
own passes 18 to 20%: `toom_3_sqr_core`'s own 11.6 to 12.6% (its inlined add, sub and row loops),
the rsh1s 2.5 to 2.7%, the ÷3 2.3 to 2.4%, `toom_3_eval` 1.5 to 1.8%. More than the i7's 10 to
16%. Inside `toom_3_sqr_core`, by instruction: **`sub_mul(w2, vinf, 2)` 29%**, its four
`sub_buf`s 31%, its adds 24%, `add_mul(·, ·, 3)` 6%. The kernels at 401 to 6,401 limbs, in cycles
a limb at 3.2 GHz: the rsh1s 1.10, the ÷3 2.07, `add_mul` by 3 1.29, **`sub_mul` by 2 3.3**.
`Base::sub` is one limb a pass, its chain `adds`, `adc`, `cinc` (the product's carry and the
borrow share C), so three cycles a limb.

**Built: `sub_twice`** (GMP's `sublsh1_n`), x − 2y with `sub_mul(x, y, 2)`'s contract to the
limb, so each call site is a word's change (`toom_3_sqr_core` and `toom_33`). On AArch64 2y is
`extr`'s (y's limb and the top bit of the one below), which leaves C to one `sbcs` chain, 4 limbs
a block as `aors_aarch`: 1.1 cycles a limb. `test_sub_twice` holds it to a reference and to
`sub_mul`; three faults planted in its asm (y's top bit left out of the owed limb, the odd limb's
p left shifted, a block carrying the wrong limb's top bit) were each caught by it and by
`test_toom_3_sqr_sweep_near_cut`.

It was first AArch64 asm and `sub_mul`'s row on x86. **Then, on the user's word (no asm kernel
for one architecture alone), an x86-64 kernel** (`sub_twice_x86`): `shld` makes 2y top down within
a block of 4 but writes CF, so the borrow waits in a register (0 or all ones) while a block is
shifted and `add cb, cb` puts it back for the `sbb` chain, as in `rsh1_x86`; a limb at a time
first, as `by3_x86`; baseline x86-64 (no BMI2 or ADX). Under Rosetta it passes the kernel's and
Toom-3's tests, and three faults planted in it (the borrow left out of the owed limb, a block
shifted bottom up, the one-limb loop's p left stale) were each caught by both. **Not timed on the
i7**: there x86's c3 pass moved from the ADX sub row (`adx_sub_row`) to this kernel; its chain
allows about 1.5 cycles a limb (an `add`, four `sbb` and an `sbb` a block of 4).

**Then moved** (the user, the same day: a helper only `mul.rs` uses lives there, beside its first
user). From `utils.rs` to `mul.rs`, verbatim: `add_into`, `sub_into` and `addsub_into` before
Karatsuba's `sum_into`; and a new `//TOOM-3 LIMB KERNELS` block before Toom-3 with `split_buf`,
`split_buf_mut`, `addsub_divexact_by3`, the three rsh1s and `sub_twice`, with their kernels and
macros. `add_asm` and `sub_asm` became `pub(crate)` (`add_into`'s and `sub_into`'s kernels).
Left in `utils.rs`, though `mul.rs` is their only caller outside it: `sub_prim` (`utils.rs`'s
`sub_mul` calls it, and `series.rs` calls that) and `canon_mod_bnm1` (`fold_mod_bnm1` calls it,
and `sqrt.rs` calls that); moving either would make `utils.rs` import from `mul.rs`.
`safe_split_buf` has no caller but its test and stays.

**Then the rows the other way** (the user, the same day: `mul.rs` depends on `utils.rs`, never the
other way). The two depended on each other: `utils.rs`'s `add_mul`/`sub_mul` ran the row kernels
behind `Rows`, which were in `mul.rs`, and `mod.rs`'s `Rows::diag` default named
`mul::double_add_sqr_diag`. Moved verbatim from `mul.rs` to `utils.rs`, before `add_mul`: `impl
Rows for Adx` and its four asm rows (`adx_add_row`, `adx_sqr_diag`, `adx_sub_row`, `adx_set_row`),
the three `impl Rows for Base` (AArch64, x86-64, other targets), `plain_set_row` and
`double_add_sqr_diag`. `adx_set_row` became `pub(crate)` (`mul.rs`'s `mul_add_prim_adx` calls
it); `utils.rs` imports `Adx` under `cfg(target_arch = "x86_64")`, where alone it exists.
`mul_buf_rows`, `sqr_buf_rows` and the rest of schoolbook stay in `mul.rs`. Now neither
`utils.rs` nor `mod.rs` names anything of `mul.rs` (`mod.rs` declares it). The release profile
is one codegen unit with fat LTO, so where a kernel sits changes no inlining.

| cases | time ratio, with / without |
|---|---|
| `toomsqr/*` | 0.973 to 0.984; at 300 0.987 by minimum (that size reads 0.85 to 1.17 a round, `karasqr/300x300`, unchanged, as much) |
| `staticsqr/*` | 0.973 to 0.974 |
| `toom/*` balanced and `900x600`, `2400x1600`, `3000x400` | 0.979 to 0.993; at 300 0.988 by minimum |
| `toom/300x200`, `800x250` (Toom-(3,2) and the half-cut: no c3 pass) | 1.000, 1.001 |
| `karasqr/*` | 0.999 to 1.001 |

**The cuts, measured and not changed** (both GUESSes, shared with x86, for the multiplication
stack's change; the cut read at run time in a scratch build only). One Toom level over Karatsuba
against Karatsuba alone, in one process:

| n | 60 | 70 | 80 | 90 | 100 | 110 | 120 | 140 | 160 | 200 | 260 | 300 | 400 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| square | 1.057 | 1.014 | 1.036 | 0.989 | 0.981 | 0.938 | 0.913 | 0.869 | 0.967 | 0.953 | 0.862 | 0.908 | 0.957 |
| balanced product | 0.995 | | 0.902 | | 0.985 | | 0.973 | 0.971 | 0.890 | 0.946 | 0.928 | 0.885 | 0.919 |

The square's bumps at 150 to 210 are its parts falling to schoolbook (to 71 limbs,
`mul.karatsuba_sqr`) against Karatsuba's halves. Whole squares by cut, against 200:

| n | 90 | 100 | 120 | 150 |
|---|---|---|---|---|
| 300 | 0.981 | 0.982 | 1.004 | 1.004 |
| 600 | 1.000 | 0.999 | 0.999 | 1.001 |
| 1200 | 0.900 | 0.900 | 0.900 | 0.999 |
| 2400 | 1.005 | 0.998 | 1.002 | 0.999 |
| 4800 | 0.967 | 0.967 | 0.970 | 0.968 |

A cut moves a square only where some part of it lies between the two (1200's parts of 134 limbs,
4800's of 178). On the M1 a square's cut of about 100 loses nowhere and gains to 10%; the
product's crossover is lower still. Not timed on the i7.

**Not built, where the rest of the time is:** `sqr_buf`'s rows, three quarters of the square,
run at about 1.3 cycles a product (`sqr_buf` at 71 limbs: 3,330 cycles for 2,485 products), near
the `add` row's own 1.29. Its chain allows 1.25; the M1's two multiply ports allow 1.0 for a row
that takes two multipliers at once (GMP's `addmul_2`), shared with `mul_buf` and every caller of
the rows.

### `sub_twice` on the i7: checked, then 8 limbs a block with prefetch (2026-12-07)

On the user's word ("make sure it is correct and well optimized for x86"). The i7-8750H on mains
power, the desktop in use (load about 1.5); every timing pinned to one core, its variants
interleaved round by round, the minimum of 25 rounds, in a scratch harness built with the JCC flag
and every function page-aligned; cycles from a chain of dependent adds (3.93 to 4.03 GHz).

**Checked as committed** (the 4-limb kernel, `2fc5d8a`): `cargo test --lib` 693 of 693,
`scripts/no_std.sh` passes, `toom3_profile check` digest 0x05e586d1521efae4 (the M1's).

**Timed.** The 4-limb kernel ran at 1.60 to 1.73 cycles a limb from 134 limbs up, where
`sub_buf` takes 1.1 to 1.2 and `sub_mul(x, y, 2)` (the ADX sub row it replaced) 2.3. Its loop is
26 fused uops a block of 4, so Skylake's four a cycle hold it at 1.63. A limb's floor in this form
is 5 (load y, `shld`, load x, `sbb`, store; neither `shld` nor `sbb`'s destination takes memory),
plus a block's 5 (the reload of p, the borrow's save and restore, the pointer and the count):

| kernel | L1 (134 to 2,001 limbs) | L2 (2,401 to 6,401 limbs) |
|---|---|---|
| committed: 4 limbs a block | 1.60 to 1.73 | 1.61 to 1.66 |
| 8 limbs a block, `shld`, y at x + d | 1.38 to 1.49 | 1.57 to 1.92 by alignment |
| 2y by an `adc` chain (a second saved carry), 8 a block | 1.58 to 1.65 | 1.62 to 1.67 |
| 4 limbs a block with the 8-limb kernel's savings | 1.54 to 1.65 | 1.59 to 1.60 |
| **8 a block, `shld`, both streams prefetched 256 bytes ahead (kept)** | **1.44 to 1.53** | **1.44 to 1.50** |

The 8-limb kernel without prefetch loses from L2 when x and y are both well off a 64-byte line
(x 24 or 40 bytes in, y 24 to 56: 1.73 to 1.92, against 1.61 to 1.66 for the 4-limb kernel),
neither aligned nor 4K-aliased; prefetching both streams holds it at 1.44 to 1.50 everywhere. One
prefetch a block costs as much in L1 as two and fixes neither stream's alignment; the distance
(128, 256, 384 or 512 bytes) changes nothing; `prefetchw` on x gains nothing (and is a NOP or
worse before Broadwell). The two prefetches cost about 4% in L1 against the 8-limb kernel without
them, the price of never losing from L2. At (y − x) mod 4096 near 0, 4K aliasing slows both
kernels alike. The `adc` doubling loses here (its 16 `adc`/`sbb` a block on ports 0 and 6; Zen's
`shld` is several µops, where it might win: not measurable here). Under about 30 limbs the two
kernels are within 1 ns (the new one saves two more callee-saved registers); Toom-3's calls are
130 limbs and up at its cut.

**Kept and checked:** `test_sub_twice` (every head of the 8-limb blocks to five blocks) and
Toom-3's tests pass, debug and release; three faults planted (a block's p reloaded from the wrong
limb, the pair head's borrow dropped, the 4-limb head shifted bottom up) were each caught by
`test_sub_twice`; `cargo test --lib` 693 of 693; `scripts/no_std.sh` passes; the digest is
unchanged. `toom3_profile` A/B against `2fc5d8a`, both built with the same flags: `kern/sub_twice`
0.900 to 0.915 from 401 to 6,401 limbs. End to end every `toom/*` and `toomsqr/*` case reads 0.98
to 1.03 in a first pass and 0.993 to 1.011 in seven alternating rounds, inside this machine's
noise: `sub_twice_x86` is 0.7% of `toom/9600x9600` (samply, 12,000 samples, 0.69% before and
0.72% after), so the change moves a product by under 0.1%.

### The x86 preset (2026-12-22)

The branch taken to the i7-8750H (6 cores, 12 threads, Turbo Boost off, Linux): every suite, the 14
x86 optimizations timed one by one, two of them partly undone, and `presets/x86_64.toml` tuned.

**Undone, on native timings** (`5652c21`). `OPT-MUL-09` had two accumulators in `mul_col`, ADX from
8 limbs and a plain 4x4 product; `OPT-DIV-09/10` had a `mulx` 2-limb division kernel. Rosetta and
`--emit=asm` had found nothing against them. Back to the code before: high products to 24 limbs
0.80 to 0.87 of the time, high squares to 80 limbs 0.84 to 0.95, middle products of 8 to 12 limbs
0.69 to 0.73, 2-limb division 0.92 to 0.93; 300 workloads 0.989. The strip loop of the first and
the 1-limb kernel of the second stay.

**The first tune was thrown away.** It ran the night before with 58% of its sweep samples unsettled
(the rule is 5%). A desktop process, `cosmic-workspaces`, was stuck busy and held the compositor at
a whole core. Stopping it (the session restarts it, idle) was the cure; the CPU, its clock and its
temperature were never at fault. A trial tune of `base` read 2.7% before the real one was started.

**The tune:** thorough, `cpu,exact`, 158 minutes (its `tuned` lines say the 23rd: they are in UTC);
0 of 26 sections dropped, 154 of 22,140 sweep samples unsettled (0.7%), 2 of 45 sweeps disagreed
with themselves (`bin_split.dyn_hyper_leaf_terms` and `agm.dyn_tail_terms`, both kept at their
previous values), 2 at an edge (`base.four_row_max` 96 and `base.sqr_doubled_max`, always on).
`cargo tune check`: `0.8499 [0.8463, 0.8535]` vs the defaults. Networks:

| Network | Lost on the unseen: mean / by time | |
|---|---|---|
| `mul_pick`, `mul_static_pick`, `mid_pick`, `mid_static_pick` | 0.00 to 0.09% / 0.00 to 0.03% | accepted |
| `bnm1_pick` | 0.27% / 0.55% | accepted |
| `batch_pick` | 0.81% / 0.60% | accepted (1.01% in the noisy tune) |
| `batch_static_pick`, `bz_top_pick`, `div_pick` | 0.04 to 0.10% / 0.00 to 0.11% | accepted |
| `rect_len` | **1.78% / 1.45%** | rejected (1.5% / 1%); kept on the user's word |
| `series.pick_net` | 0.29% / 0.47% | accepted |
| `ln_pick` | 0.30% / 0.12% | accepted |

`rect_len`'s loss sits on short series: 4 to 31 terms carry 56% of it, 128 of the 1,628 unseen
rows 77%, the worst of them one length away from the best; the pool and one thread lose the same.
The M1's network loses 2.23% here, and the 300 workloads read 1.004 (one thread) and 1.000 (pool)
between the two.

**End to end**, 300 workloads against `2f859fa` in the project's own profile: **0.814 on one thread,
0.801 on the pool**. Without a preset the branch read 0.958 on both. The noisy tune's preset, on the
same code, read 0.811 and 0.802: on this machine the networks and the sweeps gave the same speed
from bad samples as from good ones, which nothing had promised.

**Found by it: a network asked past the sizes it was timed at.** The static networks are timed to
8192 limbs (products) and 4096 (middle products). Past the FFT's reach (15,810 limbs balanced) the
new `mul_static_pick.net` named Toom-3, not the NTT: 15.9 ms against 3.9 at 20,000 limbs. The static
middle product's named schoolbook in bands (4,096 to 5,086 limbs and three more): 24.0 ms against
0.54 at 5,000, and through it `div_static` 20000/10000 at 8.8 times the time. The M1's preset of
2026-12-21 has the second fault too, at 2,995 to 3,195, 4,096 to 5,357 and 8,210 to 8,640 limbs
(bands read at N = 200,000; N is one of its inputs); `2f859fa`'s has neither. `tests/no_std.rs`
caught the first; the tuner's own gate cannot, since nothing it times is that long. The user's
choice (2026-12-22) was a rule over a wider tune: from `mul::STATIC_TRANSFORMS_FROM` (2048 limbs,
short side) up the static networks choose among the transforms alone. No classical engine won a
timed static product past 362 limbs on the i7. Held by
`test_static_dispatch_takes_a_transform_at_large_sizes`, on networks made to prefer each one. The
dynamic product network was asked at the same sizes and named a transform at every one. What a
network should do past its timed sizes in general is open: `docs/nn_dispatch.md`, "Past the timed
sizes".

**Toom-3 at 64 to 400 limbs** (`23f894d`, `7bc459b`: slower there before the preset, left alone on
the user's word until it was in). Under the preset, 46 products and squares of 48 to 400 limbs
against the same tree with either commit undone: `mul_dyn` 1.004, `mul_static` 1.001 and 0.999,
`sqr_dyn` 1.001 and 1.000, the worst single one 1.05 (`mul_dyn` 150x150). Both stay.

**Still slower than `2f859fa` by over 5%**, one thread: `sqr_static` 3000 and 4000 (1.11, 1.12),
`ln_dyn` 2 (1.11), `hi_sqr_dyn` 20 (1.10), `sqr_mod_bnm1_dyn` 1536 (1.09), `batch_mul_static` triple
600 (1.08), `mul_static` 1000x1000 (1.08), `mid_mul_static` 700 (1.07), `div_dyn` 8/4 (1.06),
`batch_mul_dyn` merge of six 6000 (1.06). On the pool also `ln_dyn` 500 (1.14) and 300 (1.07),
`fft_entry_dyn` 4000x4000 (1.11), and three more by 1.06 to 1.07. Long-by-short products, which the
300 workloads hardly hold, are item 21 of "What is left".

## Lessons

Each is from something that went wrong.

- **Suspect the machine before the forms** when several unrelated fits fail at once. Check
  `pmset -g batt`, `pmset -g adapter` and `uptime`, and time one fixed workload for 40 s, before a
  tune whose values are kept.
- **Launch a freshly copied binary once before timing with it.** Its first seconds are slowed: a
  quick tune's first fit read 25–39% high, REJECTED. A freshly built one run in place does the
  same (2026-11-20: `batch.sqr_school_scale` with its passes 24.5% apart).
- **A tune of some sections must start from what a build resolves** (2026-11-20). `tune` set its
  live values from the output file alone, over the schema's defaults: with a machine's file that
  held only `[batch]`, a second `cargo tune tune batch` ran with `mul`, `div` and `series` at
  the schema's defaults, not the preset's. The signs: a first line that the file's section "was
  tuned on different upstream values", term by term's fit (priced through `mul`'s equations) at
  8.0% where the run before read 2.2%, and a dispatch report with the series' entry reading its
  equations at 252 indices for 78. Fixed (`layers_below`, which `check` already had). A tune of
  every section into a new file, and `--write-preset`, were never affected; an earlier tune of
  one section into a machine's file that already existed would have been, and which of the
  2026-11-17 and 11-18 `batch` tunes were made so is not on record. Read the first line and the
  dispatch lines of every tune.
- **One bench item can move 10–15% from binary layout alone** (`mul_dyn` 100 × 100 after a schema
  change, mul's source untouched). Check the tune's in-process gate, build the new code with the old
  values, and compare each executable with itself, before blaming a tune.
- **Replay before quoting.** A simulated loss for a table layout or a dispatch rule must come from a
  replay of the real builder and lookup, checked against the live system's picks on every workload,
  and scored on every call the candidate touches.
- **Test an explanation against the fit's own residuals before presenting it as the cause.** "It is
  the products' price", from one night's probe, did not survive the next day's residuals.
- **Counts before prices.** A count off by a constant factor is absorbed by its price; one whose
  error varies with the shape is the misfit, and no change of prices or shapes finds it.
- **Judge a new form at the thorough level**, the standard since 2026-11-16. A miss at a lower
  level may be the split: look at whether both halves of the design span the sizes.
- **Take the entry's common work off forced timings** (the term count's bisection, the eligibility
  pass: 100–200 ns of a 350 ns call), as division's numerator copy is taken off.
- **Run the suite under the schema's defaults** (a worktree without the presets: `tests.md`,
  "Running") before a handoff. The M1 preset hid a test
  that depended on the parallel gates.
- **Exact-match edits for multi-file changes.** Scripted edits that sliced by markers clobbered code
  twice; an unquoted heredoc ate backticks once.

## Marked problems

The rule: a fit above the 5% line is reported with a proposed form and waits for approval, once. A
model already revised once that still misses is accepted noisy, marked NOISY, and recorded here.

**None is marked since 2026-12-01.** The two that were went with their equations that day:
**the FFT batch's price past its pool gate**, which read at the line (5.3% and 4.9%; 5.6% in the
retune of 2026-11-20, with its callers' batches among its shapes), with the batch's equations,
and **rect's equation** (6.3% held out since that retune, 2.7% before its powers were rounds on
the batch) with rect's block length on a network. What was known of each is in "What is left",
19 (k and l); neither was being looked into,
on the user's word of that day ("Noisy runs are acceptable for now I'm considering doing a
substantial overhaul of the tuner"). The FFT batch's price on one thread was marked on
2026-11-17 and is inside the line since the same day; its record is kept below. The other records are kept so that what was tried isn't tried
again, and because the tuner still treats BZ's, NR's and the series' forms as revised: a future
miss reads NOISY and is written, not a stop (confirmed by the user, 2026-11-13).

### The FFT batch's price on one thread (not marked: 3.1% and 3.3%)

In use (`batch`, version 6): a_o·(U + O)·m·log2 m + pi·U·m + po·O·m + b·T_s·m + d·T + e, with a
price a_o for each odd part of the size (1, 3, 5, 7, 9) and a price a point outside the
transform for an input (pi) and for an output (po). Fitted with the gate shut on the shapes
under the gate, the ones the pick reads it for, from transforms of more than 128 points
(`FFT_FIT_FROM`, the user's say). **3.1% and 3.3% held out over 206 shapes, two thorough runs,
its passes 0.5-0.7% apart.**

| # | Form, and the shapes it is fitted and judged on | Held out |
|---|---|---|
| 1 | One price on `fft_transform_work` (the fixed odd-part ratios), a point a shifted term, a point a transform, a term, a call; every sound shape, to 14,000 limbs (versions 2 to 4) | 4.5-4.6% at first, 4.9-5.0% in six runs of the retune of 2026-11-16 |
| 2 | Form 1 judged where the pick reads it since the gate: the shapes under it | 6.0-6.1% (that design's 103); 7.0% on version 5's 263 |
| 3 | Five prices, one an odd part, on m·log2 m, with no price a point a transform; the shapes under the gate (version 5) | Replayed on form 1's timings (103 shapes, four runs): 4.5% each. In the tuner (263 shapes): 6.2% and 6.2% |
| 4 | Form 3 with a price a point for the inputs' transforms and one for the outputs'; from transforms of more than 128 points (version 6) | Replayed on form 3's timings: 3.2% (5.8% with the smaller transforms in). In the tuner (206 shapes): 3.1% and 3.3%. In use |

Why form 3's replay misread it: its 103 shapes held 20 transforms of up to 128 points, where the
design draws 57 of 263, and four runs of the same shapes measure the timings' noise, not the
draw. Under about 600 points the miss follows the exact size, alike in both runs: 96 points 14%
short (18 shapes), 448 8% short, 320 and 576 6% short, 64 10% long, 112 and 72 7-8% long, 224 7%
long. 224 and 448 share an odd part, so a price an odd part cannot follow it. From 65 to 128
points form 3 read 10.3% rms.

What the range up to 128 points decides: nothing. There the FFT batch takes 3.1 to 9.6 times
term by term's time (median 4.4, shapes paired from the two fits' designs), and at 129 to 256
points 1.6 to 4.8 times. Form 4's constants price a transform of up to 128 points 11-14% under
its time on the mean (28% at worst), which leaves the price at 2.7 to 8.8 times term by term's
time: the pick stays where it was.

What form 4's two prices are: an input is split into digits, and an output is summed over its
terms, unpacked, checked and written (1.42 and 2.23 ns a point). Under one price for both, the
set with three outputs to two inputs read 4-7% short at every size, and the top of the range
5% long; with two, every set's mean miss is within 1% and the top of the range's is +0.8%. By
size it reads 3.7-3.8% rms from 129 to 512 points and 2.2-2.7% above; what is left follows
the exact size as before (224 points 6% long, 448 5% short, 320 3-4% short).

At the crossover (a², ab, b² with equal inputs, both paths timed at ten lengths from 60 to 400
limbs, 2026-11-17): form 4's price is within 6% of the FFT batch's time at every one and the
pick is the faster path at all ten; form 1's constants were up to 13% short and took the FFT
batch at 260 limbs, where term by term is 4% faster.

Tried and left, none a gain: a price a transform, an input or an output; terms × points; the
inputs' limbs; on form 1, a price in transforms × √m and the work or the points priced apart
under 1,024 points; two prices by odd part (4.7-4.8% on every shape, 5.0-5.1% under the gate).
A table of prices by exact size under 600 points would follow the small transforms, and is not
proposed.

### The FFT batch's price past its gate

In use (`batch`, since version 5): the lesser of the one-thread price plus a wait w, and
a·(the work of the two stages' first transforms) + ci·(the points of the inputs' transforms
handed to the pool) + b·(terms × points) + h·(tasks handed over) + e, fitted to the engine as it
ships on the shapes its gate hands to the pool (273 at the thorough level), the two fitted in
turn (`fit_lesser`). **At the line: 5.3% (NOISY) and 4.9% held out in the two thorough runs of
version 6; 5.4% and 5.4% in version 5's two, on a noisier machine.**

| # | Form | Held out |
|---|---|---|
| 1 | The one-thread form, fitted to the gated engine | 23% (normal level); the transform price solved away |
| 2 | Proposed first, after `series.bin_split_par_gain`: each stage's one-thread price over 1 + g·(tasks − 1), one gain, a constant a pooled call | 10.8-12.1% (g 0.60-0.63); with the constant a task handed over, 9.4-10.3% |
| 3 | The longest path at the one-thread prices, plus a price a point and a price a task handed over | 8.3-9.6% |
| 4 | Its own constants: the stages' first transforms' work, the work and the points of those handed over, terms × points, tasks handed over, a call | 7.2% and 6.5% (two thorough tunes). The work handed over solved to nothing |
| 5 | Form 4 with the points handed over by inputs and by outputs apart, the work handed over gone | 5.6% and 5.7%; 5.3% and 5.3% on the stage driver now in use (version 4) |
| 6 | Form 4 with a price for tasks past three in a stage (this machine's fast cores) | 5.6-6.0%, on the least of four runs: a machine's core count written into a form |
| 7 | Form 4 with the tasks beside squared (crowding) | 6.3-6.8% on their work, 5.7-6.3% on their points |
| 8 | One equation for both ways it runs | 7.0-7.7%: the one-thread range read 5.7-6.0% inside it, against 4.7-4.9% alone |
| 9 | Form 5 with more terms, ten variants: the lead's work by odd part, a price a pooled stage, the stages' leads apart, the leads' points, the work handed over by stage | 5.1-5.3% |
| 10 | The lesser of the one-thread price plus a wait, and form 5 without its outputs' points (solved to nothing) | Replayed on form 5's timings: 4.6% and 4.7% (4.85-4.99% with no wait). In the tuner: 5.4% and 5.4% (version 5), where form 5's equation alone reads 6.4% and 6.6% on the same timings; 5.3% and 4.9% (version 6, a better one-thread price under it). In use |

Forms 2, 3, 6 and 8 were tried on a scratch harness that times the thorough design with the
tuner's own `time_fit` and pool (four runs, each shape with the gate shut and open); 4, 5, 7, 9
and 10 on the tuner's dumps as well. Every row to form 5's first reading was timed on a stage
driver that kept one task on the calling thread and waited for the others (item 16, "The stage
driver").

Why form 10: just past the gate the engine is not yet running side by side. The calling thread
finishes most tasks before a helper wakes, so the call takes its one-thread time and a wait, and
form 5 priced those batches 5% high and bent elsewhere to make up for it (by size, its mean miss
was +5% under 2,500 points a transform, −2% to 5,000, −3% to 16,000 and +2% past that).

What stands in the way now is the timing, and the user has taken that as it is ("if the only
thing holding the fit back is other work on the computer then that is fine", 2026-11-17). Every
run of form 10 was made with the machine in use (its window server at a third of a core, another
session at work in its own worktree; version 6's also on battery, at 94-97%, with the light
kernels reading 2-4% faster than on mains). Two passes of one pooled shape were 6.7% and 7.5%
apart in version 5's runs, and term by term's 2.7-3.7%, against 4.1-4.2% and 1.0-1.7% in the two
runs before them. On those quieter timings the part of form 5's miss that both passes share was
4.8-5.0% and form 10's 4.2-4.4%. The noise grows with the tasks handed over (form 5, by tasks:
2.7% rms with one, 4.4-5.2% with three or four, 6.1-7.8% with five). Left, if a reading well
inside the line is wanted: a run on a quiet machine, and past that more batches a pooled probe
than three, which rule 3 leaves to the user.

It decides nothing close: with equal inputs the gate opens from about 350 limbs (four inputs,
three outputs) to about 1,700 (two and one), past where the FFT batch meets term by term, and
there the batch is already 1.2 to 1.8 times term by term's speed.

### BZ's runtime equation

In use: `block`·(whole blocks' products and Knuth leaves) + `top`·(the top block: Knuth's equation,
or a padded block priced by its quotient's significant pieces).

| # | Form for a padded top block | Result |
|---|---|---|
| 1 | One more full block | 3.4% where BZ has a full-size block (q ≥ d); 13.4% once partly filled padded tops were fitted |
| 2 | Leaves in full, products times a fitted power (top/d)^g | 15.4%, g = 0.17: no one power exists (no discount under about 700 limbs, floors of 0.5–0.8 above) |
| 3 | Structural, for the code as it then was: only FFT-sized levels' products shrink | 1.7%. Never installed: the user had the cause removed instead |
| 4 | The code changed (`div_3_2` multiplies each quotient piece at its significant width), every level priced by significant pieces | 7.2–9.5% on a throttling machine; 2.2–2.4% on a steady one. In use |

The cause behind forms 2 and 3: only the FFT entry trimmed its operands' zeros, so only FFT-level
products shrank under a short quotient. The term in q fitted to zero and is out of the form. To read
it again: `BIGBITS_TUNE_VERBOSE=1 cargo tune division --level normal --refit`.

### The series' dispatch equations

| # | Model | Result |
|---|---|---|
| 1 | Seven shared prices over counted work, refitted to forced timings | 30.6% rms; picks no better. The counts are off, not the prices |
| 2 | Its products priced by mul's fitted equations | 31%; held-out picks' loss 8.4% → 7.4% |
| 3 | The cause removed in the code: an off-pool tree splits only with `dyn_par_work` of limbs × terms, and the model charges one wake | picks' loss 6.3% → 3.7% and 8.4% → 4.1%; refit 24.5% |
| 4 | An equation an algorithm over its own parts | 5.6%, 13.3%, 6.9%; picks' loss 0.13% and 0.35% |
| 5 | One set of prices shared by the three, on the new parts | 17%; loses 2–2.6%. Each algorithm's constants are fitted to its own timings |
| 6 | Fitted on the synthetic family, not exp's and ln's chunks | 8.2%, 8.3%, 9.7% held out |
| 7 | A fit a regime: long series for the equations, short ones for the derived table | long 5.8%, 8.2%, 3.9% |
| 8 | Rect's counts corrected, `hi_mul_buf` its own equation | long 4.7%, 2.8%, 3.6% |
| 9 | One fit on every series the 5% rule gives the equations (from a few µs) | 6.6%, 3.1%, 8.1%. At a 1% share the same timings read 3.8%, 3.4%, 5.7% |
| 10 | Leaving out the series the table decides | 6.2%, 3.1%, 7.5%: not why they were above the line |
| 11 | Horner's form and two counts; binary splitting's three missing prices | **3.3%, 2.8%, 3.6%**. In use |

Alternatives on exp's and ln's chunks (2026-11-11, held out; the form then in use read 6.3% Horner,
7.5% binary splitting, 13.4% rect). None applied; prices by family were withdrawn when the
evaluators became general.

| Alternative | Horner | Binary splitting | Rect |
|---|---|---|---|
| A fixed cost a call | 6.2% | 7.5% | (has one) |
| The per-term price by family | 5.2% | 7.6% | – |
| Term, call and allocation prices by family | 5.2% | 6.6% | 13.4% |
| Every price by family | 7.7% | 6.2% | 12.4% |
| Prices apart under and from 64 limbs | 6.0% | 7.8% | 12.9% |
| The linear passes' limbs × log2(frame) | 6.3% | 7.3% | 13.4% |
| Products priced apart under and from 32 limbs | 7.2% | 8.1% | 13.7% |
| Fitted only within 1.5× of the fastest | 9.1% | 6.9% | 12.8% |

Ruled out in the pass of 2026-11-13: a price of their own for the family's 16- to 32-bit
denominators (`div_prim`'s data dependence: 5.8% → 5.7%); a price for terms that land within a limb
of the last; a fixed cost for Horner, a price a product, a price a leaf or a merge for binary
splitting (each solved 0 or negative).

Tried for the table's index: the theory's two ratios and a size (rho, beta, and the frame, the terms
or their product) lost 10% at every grain from half an octave to eight. rho is 0 for the half of
short series with no x, and a short series follows its fixed costs, which follow the raw sizes.
In the derived table's layouts, both the 8-bit and 16-bit q buckets had to stay.

Tried for the guards: swept by mean relative loss over all sizes, a guard gets used to dodge the
dispatcher's cost on sub-microsecond calls and overrides correct equations on long ones (a 100 µs
series 35% slower). Their sweeps take series of 50 µs and more. A blunt "small series to Horner"
rule can't replace the table: binary splitting is fastest in 22 of 99 shapes under a microsecond.

#### Rect: everything tried to bring it under the line

Asked for by the user on 2026-11-12 ("record all the things already tried for bringing the
rectangular series inline"). The rms is held out unless it says otherwise. Add a row for anything
new tried.

| # | Tried | Result |
|---|---|---|
| 1 | The old model: seven shared prices over counted work | 59%. The counts were off |
| 2 | The rebuild: rect's own parts read off its kernel, every price its own | 6% fitted, 12% held out on 25 workloads: too few shapes for nine prices |
| 3 | Horner's prices for the kernels it shares, three constants of its own | 9.5% in the trial; 13.3% in the tune; 11.6% on scattered frames |
| 4 | Its known miscounts noted, not fixed (powers padded to the accumulator, block products clipped to the frame) | products 5–20% high at a wide x at 1024 limbs, 10–17% low at 16–64 |
| 5 | Other forms on the same timings: prices by family, by frame, by time; log2 terms; products priced apart; every price its own | 11.6–13.7% whichever way it is cut |
| 6 | Whether rect is worth predicting at all | On general series it is fastest in 118 of 244 shapes: 0.54 of Horner's time at rho 6–20, 0.25 past 100. It stays a full algorithm (the user) |
| 7 | Fitted on the synthetic family where it competes, 82 shapes for 22 | 8.3%. Its 11–13% was the bit-burst's chunks, and too few of them |
| 8 | A guard where rect is far ahead (rho ≥ 32, x ≥ 16 limbs) | Settles 34 of 237 long shapes without the equation; the fit is the same |
| 9 | Forms on the family: every price its own 10.9%; its own term price 8.4%; a multiple on its share in Horner's kernels 7.8% | Small either way; not applied |
| 10 | A fit by the series' length (what brought Horner to 4.6%) | Rect does not follow: 6.6% under 5 µs, 9.4–9.5% above |
| 11 | A fit a regime | long 8.2% over 123 shapes, short 6.2% over 41 |
| 12 | Horner's long prices for everything shared, one-limb divisions included | 25.5%: Horner's long series hardly make a one-limb division, so that price fits 0 |
| 13 | Rect's own price for one-limb divisions, `series.rect_ns_div1` (approved; in use) | back to 8.2% |
| 14 | Horner's groups counted whole for a q of one size | Horner's fix; rect stayed above the line |
| 15 | Is it the number of shapes? Cross-validated at equal counts | No: 8.7% on its 82 against 8.5% and 9.0% for the others' random 82 |
| 16 | Hypothesis: the high product's price (no fitted equation; a probe read measured over priced 1.17 with a 16% spread) | Proposed, then tested against rect's residuals, rows 17–21 |
| 17 | Does rect's error follow its products? | No: 9.5% in the third of shapes with the least products, 6.4% in the third with the most |
| 18 | Its own prices for the passes it borrows from Horner | No set reads under 6.8% even in sample: it is not a price |
| 19 | Where it is, by x's width | 10.7% at 2 limbs, 12.7% at 3–4, 9.8% at 5–8, 8.7% at 9–16, 5.0% at 17–32. Predicted too slow at a narrow x |
| 20 | A product multiple of its own by x's width | The narrow multiple fits 0.77–0.86; 6.7–7.1% from 7.4% |
| 21 | A price for the term adds at a narrow x | 0.30 ns a limb against 0.40–0.45; 6.8–6.9%. An x of 5–16 limbs stays at 7–9% |
| 22 | The user's hypothesis: mul lacks a chunking FFT | Not rect's cause (no tuned series makes such a product), but a real gain for mul |
| 23 | **Counters in the kernel**, the model's counts against the kernel's on 747 shapes | The counts are off by amounts that vary shape to shape: term adds 1.74× (spread 22%), divisions 1.15× (21%), products 1.06× (9%) |
| 24 | Prices fitted to the kernel's own counts: the floor of the form | 4.6% with five prices; 3.5–3.7% with `hi_mul_buf`'s products priced apart |
| 25 | A power's width from x's bits, ceil(j·bits/64), not j limbs of x | Row 19's "narrow x": add limbs 1.23× and 1.11× become 1.02× at every width |
| 26 | A term add's passes 1 + bits(weight)/64, not 2; over the lesser of power and frame term by term; a group divides at its own frame | adds 1.74 → 1.02; divisions 1.15 → 1.01. Row 21's 0.30 was a count, not a price |
| 27 | The guarded product's copy and the scan for zero limbs counted; the accumulator's length from where the bits land | block products' area 1.10 (15%) → 1.00 (0.3%) |
| 28 | Forms on the corrected counts: four prices; + a term-add price; + a multiple for `hi_mul_buf`'s products | 4.8–5.4%; 4.3–4.9%; 3.6–4.2% |
| 29 | The user: the tier's price into mul's section. `HiEq`, `hi_mul_buf`'s own equation | rows 2.7%, columns 3.8% held out, where schoolbook's equation on the area read 14.6% and 31% |
| 30 | As built: product, div1, add, term, fixed over the corrected counts | **2.8%** held out. Horner improved for free (5.8% → 4.7%) |

**How it ended.** Rows 1–22 moved prices and shapes; what was wrong was counts (23–27) and the
price of one kernel read off another's equation (29). Rows 19–21 had seen the symptom from outside
and could not tell a price from a count. The method to reach for first, with the step added on
2026-11-13: counters in the kernel in a scratch copy (wrappers of the same names over the
primitives the module imports, global atomics, composite calls priced at the dump by the model's own
environment), **then fit the times to the kernel's own counts under the form as it is.** That floor
says whether the counts are wrong or the form is. The user's rule for the price: a kernel's price
belongs to the kernel's own section ("Move the tier price in to the mul section").

## The user's decisions, in their words

- Method (2026-11-10): one-input decisions are sweeps, "that is the right way"; never derive a
  runtime purely from other algorithms; use a fitting library.
- Thresholds (2026-11-10/11): a fit at relative rms ≤ 5%, read on held-out shapes; the worst
  residual is not judged; spread bounds 6% / 4% / 2%; gate 3% / 2% / 1%.
- A revised model (2026-11-10): "if we have revised a fit model once already and a problem still
  remains then we should except the noisy fit and move on."
- Form analysis (2026-11-11): "This kind of analysis shouldn't be done for when someone uses the
  tuner, this is the kind of stuff we do to find the proper tuning approach for every algorithm."
- Static entries (2026-11-11): approximate values only; their memory handling is to change.
- Series (2026-11-11): general evaluators; "Definitely Keep 'rect'"; guards "as a tunable
  paramter"; no trimming of the accumulator ("the series code works at an exact level"); "for small
  series use a table as is done for other algorithms."
- The beta guard (2026-11-13): "if the beta gaurd is causing a slow down remove it and rely purely
  on the table and the fired equations."
- Failed fits of revised forms (2026-11-13): "leave failed fits as marked noisy."
- The tuner has no kernel thermometer and no steadiness preflight: built once, removed at the
  user's request (it made thorough tunes 45 minutes).
- The batch engines (2026-11-16): "primarily focus on the dynamic engine"; both engines on the
  pool, chosen from the options put to them; "let's do a full retune of the batch engine with
  the changes."
- The FFT batch's two fits (2026-11-17): "My main concern is batch fft fits not meeting the
  criteria"; to the two forms proposed, "build both"; then "Add those two prices and if the only
  thing holding the fit back is other work on the computer then that is fine", and, asked, the
  one-thread fit made and judged from transforms of more than 128 points.
- The batch engine's first callers (2026-11-17): "commit the code and time values as is right
  now. Then integrate the engine into the binary splitting algorithms. I'm not super worried
  about the tune being noisy for now."
- The batch dispatcher's small sizes (2026-11-17), shown that its decision is over 5% of a call
  under 64 to 96 limbs and that a table would leave the entry's fixed work: "it seems that
  adding a simple if statment of the size where it is always faster to send the multiplies to
  individual algorithms is the better approach."
- Windows (2026-11-18): "I want the batch multiplier to function ineherently as a high product
  ... I want each out buffers length to determine how many limbs of the high product should be
  in that output"; "The batcher would then decide for every individual product is this a full
  product or a hi product, and then whether to batch or to do the algebra individually". Asked:
  the window anchored by lengths alone; static windows in the same plan; `hi_sqr_buf` its own
  fitted equation; no more threading than the stages already have. And: "you don't need to tune
  the parallelism yet I'm gonna integrate this with a new parallel engine that I have on the
  main branch before it's integrated into the rest of the crate."
- The carried limb (2026-11-18): "I think the addition of the carried limb is adds to much
  complexity simply just bumb it into a new transform size so theres no after the fact fixing."
- The batch in its callers (2026-11-19/20). On the merges, shown where fusing P would lose:
  "Fuse always". On the fused merges' losses on a pool: "add an unfused route to the dispatcher
  but dont attempt to tune it." The retune's order: "start with retuning the batch engine and
  then retune anything that now will impliment it", with the batch's pool side and static cutoff
  in it ("Everything"). On a band where a caller's own products beat the batch's term by term
  (the AGM's first step): "Just leave it move on".
- Theta's term count (2026-11-20): "take another look at the optimal number of Theta terms to
  use in parallel mode and sequential", and on the look: "I would go with T a higher T if there
  is a tie." The sweep takes the highest count within the tie band (`param_sweep_highest`).
  Told that a pool's best count is never asked for and no knob was proposed: "You should
  rerun the T sweep last since it relies on well tuned underlying algoirthms. The T shold be
  thread dependenent."
- The retune of 2026-11-20: "Well work out tuning problems after we have thoroughly tuned
  everything to see if this approach was beneficial"; "record any regressions you encounter and
  a proposed solution so we can look at implementing them after the tuning run"; and, told of
  two fits over the line, "Noisy runs are acceptable for now I'm considering doing a
  substantial overhaul of the tuner so there's no need chasing stable fits right now." Shown
  the comparison with master and that its losses are wrong values, wrong picks and choices no
  dispatcher makes yet, not the cost of deciding: "I'm hesitant to do a full retune because I
  have a plan to replace the fittings approach we've been doing with general small neural
  networks that should be more accurate and resilient to internal algorithm changes. If
  regressions are mostly in the dispatcher making wrong decisions then we can leave it be for
  now." So item 19 stands as a record, and nothing in it is being built but the one that is
  no fit: asked whether to put `bin_split`'s two values back, and what to do with the branch,
  "Do 1 and with 2 write the presets and commit and merge to master."
- The networks' build (2026-11-22). On size: "one of the main advantages of moving to this
  tuner is hopefully having a network sophisticated enough that changing the internals of the
  code doesn't reuire changing the tuner and that it just requires running the tunner again
  ... So I would maybe value having a more general and robust network more then your analysis
  seems to suggest." On inputs: "I think starting with a large rudant input space and pruning
  is the right approach. This only needs to be doen by the developer so it is fine to not have
  a system. I think also if no particular parameter is clearly redundant keeping a large input
  space is fine." On the council: "Tie only the range to the thoughness level and have the
  number of councils be standard in the tuner, I think 8 is a good starting amount and we can
  decide if that needs to be changed." On rect's block length, having first chosen a network
  for it: "Actually keep the rectangular length equation. Im realizing this is a more
  intricate problem that needs more attention to it will be delt with later." And while it
  was built: "report any problems that arise from the implimentation that deviate from the
  plan". On when the timed set is enough (2026-11-23), offered a stop once the council splits
  on under 2% of the untimed candidates in range, the level's seconds a cap: "As for the 2%
  rule I think that is reasonable."
  Then, shown that rule's first run and five proposals (what accepts a network; what a miss
  does; how inputs are pruned; members of the family with a p other than 1; the thorough run):
  "I agree with all your proposals here but the 2% rule seems to be determining the runtime
  more then the thoughness so maybe tie the stop to the level of the tune." And, shown my 5%,
  2% and 1% for the three levels: "change the cutoffs to be 2%, 1%, and .5%. Do the thurough
  run".
- Batching the tunes (2026-11-23), after a thorough run was spoiled by another session's
  builds: "The fact that the computer cant be used while these tuning runs happen is very
  frustrating and it slows development. Is there a way we can get the code base in a spot
  where we can run these tunes all at once instead of intermittenly?" And to the answer
  (collect once and replay, build on provisional weights, one batch at the end): "Ok lets go
  ahead with plan and finish up what still needs to be done with the series NN dispatcher."
  On the cutoffs once more, asking whether 2%, 1%, 0.5% was "to strict since this was
  rejected maybe it should 3, 2, 1?": left at 2, 1, 0.5 pending a steady run (the rejection
  was the acceptance line's, on one bad reading, not the cutoffs').
- The inputs (2026-11-30), shown the clean thorough run's table, its narrow failure of the
  confirmation and my recommendation to prune nothing: "Ok lets keep all parameters and
  proceed."
- The next stack (2026-11-30), offered the batch (its exploration first) or division: "Settle
  both and then do batch mul" (the series' preset, and the batch's equations against rect's
  pricing); then "just go ahead and find the best way to impliment the tuner for the batch
  engine and go ahead and clean up and conclude any other work that is needed from the
  previous".
- What was waiting (2026-12-01), shown every item waiting on them: rules 1 to 4 for networks
  "1.1 - Yes" to "1.4 - Yes"; the branch "We can merge in master now. We were doing this on a
  branch to test the feasablity of using NN. We have proved they are feasable so we can continue
  the further integration of NN into the code on master. We would resolve the conflicts. I
  imagine most to be superficial though."; exp and ln "We can impliment the NN for exp and ln
  once we have all the other algorithms integrated with the NN method."; the stop "Move too
  3/2/1"; the next stack "Let's merge into master, and then integrate NN into division."; rect's
  block length "I'm still undecided I'm wondering if we can fit a NN to the block length, or if
  there are other proposals you have let me know."; the NTT batch's one-thread price "doesn't
  batching use NN now? Also were soon gonna integrate an all new NTT system so it's kinda a non
  issue right now."; ln's short chain in the batch's fits "We'll go with your
  recommendation."; x86 "We'll address x86 once the system in done on aarch64"; a network past
  its trained range "We'll accept for now and probably widen later. Continue to mark this
  unresolved."; the batch section's heat "Reset." (read as the rest); the batch's regressions
  in its callers "We'll work these out after still."; rect's rounds against its chain "Idk keep
  this open."; the static values "Still reworking static."; the pool gates for a member "Yes.";
  a chunking FFT "Still working on it."; `bitfloat.rs` and the rest "Leave them were getting to
  it."; "The rest just mark as unaddressed."
- The batch's network (2026-12-01), shown the clean thorough run (the summary inputs as good in
  range and best on a form set never timed; the equations better by mean, worse by time on one
  thread): the pruning "Summary only (Recommended)", and for forms no tune has timed "Accept as
  is". Shown the neutral A/B: "Fix, then re-A/B (Recommended)"; shown the re-A/B at parity (ln
  fixed, two near-tie losses): "Keep the network (Recommended)".
- Rect's powers (2026-11-20), shown the zero-skipping chain and the rounds timed alone, the
  rounds losing for a short x: "skip zeros and fully use the batch multiplier"; and while it
  was built, "impliment the zero limb optimization and the batch multiplier compleatly".
- **FFT/NTT crate integration, GPU feature, and full multiplication-stack NN dispatch (2026-12-15)**:
  - Upgraded `bigbits-ntt` to `e9df366` and integrated `bigbits-fft` (`043f171`), completely
    removing `rustfft` and adding `no_std` static FFT (`fft_entry_static`, `fft_sqr_entry_static`,
    `fft_mid_mul_static`, `fft_batch_mul_static`) alongside `ntt_sqr_mod_bnm1_dyn` (`Convolution`).
  - Added Cargo features `gpu = ["std", "bigbits-ntt/wgpu"]` (off by default, covering `Product`,
    `SpectrumPlan::gpu32`/`gpu64`, and `Convolution::gpu32`/`gpu64` with silent CPU fallback) and
    `fft-verify-{40,80,120,160,200}` (off by default = `Verification::Exact`; strongest-enabled-wins;
    works in `std` and `no_std`).
  - Added `[meta] features` stamping and mismatch warning in `build.rs` / `resolve.rs` / `out.rs`,
    and `META_KEYS` collision checking in `resolve::check_schema`.
  - Added section `fft` (`sections/fft.rs`, `utils::FftKnobs`, knob `fft.enabled`) and upgraded
    section `ntt` v2 (`sections/ntt.rs`, 15-knob `utils::NttKnobs` with CPU + GPU sweeps and
    `cargo tune-gpu`).
  - Purged `MulEq` and `DivEq` (`mul` v21, `batch` v11, `div` v11), wired Toom-3 into dispatch
    (`mul.toom3_leaf`, `mul.toom3_sqr_leaf`), unfenced `utils::net` to pure `core` with x86-64 SSE2
    4-wide `layer`, generalized `net.rs`/`council.rs` for `H = 24` and `H = 32`, and implemented
    all 8 new/upgraded NN dispatchers and council tuners (`mul_pick`, `mul_static_pick`, `mid_pick`,
    `mid_static_pick`, `bnm1_pick`, 4-way `batch_pick`, `batch_static_pick`, `bz_top_pick`).
  - `presets/aarch64.toml` was left untouched; full per-machine thorough tuning remains for
    subsequent passes.
- **Phase 3: `cargo-bigbits` user-facing driver (2026-12-15)**:
  - Added pure-`std` `[[bin]] cargo-bigbits` (`src/bin/cargo-bigbits.rs`) with zero extra
    dependencies and no `required-features`, discovering the project's `big_bits` dependency via
    `cargo metadata --format-version 1`, forwarding active `gpu` and `fft-verify-*` features
    (overridable with `--gpu`, `--no-gpu`, `--fft-verify`, `--features`), copying `[profile.release]`
    and `Cargo.lock` into `<target_dir>/bigbits-tune/`, refusing cross-target tuning unless
    `--allow-cross`, and providing idempotent `cargo bigbits init [--file FILE]` for
    `.cargo/config.toml`.
  - Updated `build.rs` to warn when `big_bits/tune` is enabled in a dependent crate outside
    `BIGBITS_TUNE_HARNESS=1`, to silently fall back when a default `bigbits-tuning.toml` has not
    been generated yet, and to skip rewriting unchanged `$OUT_DIR/tuning.rs`.
  - Updated `src/tuning/tuner/mod.rs` to locate bundled presets via `CARGO_MANIFEST_DIR/presets/`,
    refuse `--write-preset` outside BigBits' own checkout, display active build features in
    `status`, and adapt CLI hints under `BIGBITS_TUNE_HARNESS=1`.
  - Added `Cargo.toml` `exclude` list and `[package.metadata.docs.rs]`, updated `README.md`, and
    added unit + offline downstream end-to-end tests in `tests/cargo_bigbits.rs`.
- **Full-stack thorough tuner audit & one-shot fix pass (2026-12-18)**:
  - Executed a 24-item fix plan (22 audit problems + 2 bonus sweep fixes) across `src/utils/` and
    `src/tuning/` on M1 (`aarch64-macos`, `--features tune,gpu`, `presets/local.toml`, leaving
    `presets/aarch64.toml` untouched), achieving `check all: 0.8908 [0.8891, 0.8924]` over 307
    workloads (`mul 0.7643`, `consts 0.6437`, `trans 0.8657`, `series 0.8981`, `batch 0.9077`,
    `div 0.9079`, `sqrt 0.9279`, `divgrid 0.9388`).
  - **DAG & schema updates**: split `mul_floors` (`dyn_partial_*`, `static_partial_*`, `bnm1_floor`;
    `after: &["mul", "mul_pick", "mul_static_pick"]`, `mul` v22) and `div_small` (`dyn_small`,
    `dyn_rem_small`; `after: &["div", "bz_top_pick", "div_pick"]`, `div` v12); decoupled `theta`
    from `ln.dyn_agm_par_terms`; bumped `derive` on the 9 updated NN sections.
  - **Verified PASS (16/24)**: CLI `BIGBITS_TUNING` loading + stderr warnings (`#6`), `sweep::settle`
    `UNSTABLE` reporting (`#13e`), separate `networks:` rejection summary (`#13g`), 1-thread
    `gpu_can` alignment (`#4`), `div_small.dyn_small` `min_end = 8` fixing all 39 dispatch breaches
    to 0 (`#5`), `ntt.pool_from64` + `NttKnobs::calm()` + `work64` (`#2`), `ntt.device_*`
    off-by-one/NEVER/warmup/GPU gate coverage (`#3`), `exp.*_sqr_bits` pass-invariant `q=0`/`q=1`
    sweep fixing `exp_static<1100> 4` (`#13d`), `floor_sweep_whole` replacing `clamp_floor` (`#13f`),
    DAG cycle removal (`#12b`), multi-seed parallel KL distillation (`#9`), `div_pick` `THREADS`
    input (`#10b`), 14 pruned dead NN inputs (`#10c`), `RectStack::ACCEPT_MEAN = 0.015` (`#7`),
    static `div.bz_top_padded_cost_scale` sweep (`Bonus A`), and multi-size static `bin_split`
    sweeps (`Bonus B`).
  - **Remaining FAILs recorded under one-shot protocol (8/24)** (left for targeted follow-ups):
    - `#1` (`fft`): `FFT_PRESET_POOL_LEAST` and `par_chunk_from = 32769` fixed, 0 edges, but
      `roof_sweep_whole` pushed `par_fft_from = 40961` and `check fft` dropped it at `1.0112x`.
    - `#13a` (`base`/`ln` edges): `base` reached 0 edges, but `ln.dyn_agm_limbs` still hit its
      lowered floor `8` (`0.00%` loss, `check ln 0.9748x`, `edges: 1`).
    - `#13b` (`base.simd_mul_min`): composite 1:1/2:1/4:1 probe cleanly picked `21` (`check base 0.9596x`),
      yet `div_rem_dyn 1200/600` still slowed `1.244x` (stemming from another `base` knob).
    - `#13c` (`sqr_dyn` Toom-3 below `karatsuba_sqr`): opening `59..112` to `mul_pick.net` broke
      `dispatch`'s 5% rule on `sqr 59/64/72` (`11.3%/9.0%/9.3%`); needs a small-square table or
      higher floor.
    - `#12a` (`batch` floors): oracle sweep chose `terms_to = 54`, `sparse_to = 80`, 0 UNSTABLE /
      0 edges, but `check batch` evaluates lowered floors against untuned `batch_pick.net` and
      dropped `batch` at `1.0103x` (also `worst` floor loss 261.7%/657.5%).
    - `#8` (`batch_pick`): wall time dropped `~2700 s -> 1562 s` and unseen to `0.55%/0.52%`
      (`check batch_pick 0.9474x`), but still hit the 1,200 s cap at `1.0%` untimed split
      (`8193-16384` splits 36.3%).
    - `#10a` (`mul_pick` smooth inputs): held pool dropped `1.85% -> 0.50%`, unseen `0.35% -> 0.08%`,
      worst `71.8% -> 15.2%` (`check mul_pick 0.9791x`), missing strict `< 15%` worst and `< 3%`
      8,193–16,384 splits (`11.5%`, partly from `fft` drop).
    - `#11` (`Clock::settle`/macOS): wait cap cut `batch_pick` waits `1399 s -> 122 s` and 7/11 nets
      held `<= 5 s` wait / `<= 4.8%` drift, but 4/11 still saw 1.84x–2.45x E-core/thermal spikes
      and 61–122 s waits (main-thread `reference()` + sandboxed `caffeinate`).
- **Tuner stabilization follow-up (2026-12-18)**:
  - **Prior follow-up already resolved 5 of the 8 recorded audit FAILs**: `#13a` (`ln` v8 + `ln_pick`
    v1 NN), `#13c` (`mul.sqr_small` measured table, `mul` v23), `#12a` (`batch_pick`/`batch_static_pick`
    reordered before `batch`), `#8`/`#10a` (both converged under `< 1%` untimed splits), and `#13b`
    (verified `0.948x` faster vs. defaults / `0.975x` vs. `local.toml` under warm interleaved A/B;
    the prior `1.244x` reading was a cold-start / E-core spike).
  - **Whole-algorithm stability vs. tie band (`sweep.rs`)**: decoupled per-pass stability tolerance
    (`stability_eps = 2 * level.eps()`) from the selection tie band (`level.eps()`) so candidates
    legitimately chosen near the edge of the tie band (`keep_or_take`, `param_sweep_lowest`,
    `param_sweep_highest`) are not falsely tripped `UNSTABLE` by normal single-pass jitter.
  - **`bin_split` thermal & pass hygiene (`sections/bin_split.rs`)**: threaded `pass` into `caller`
    buffer padding, added bounded `rest()` cooldowns between dynamic sweeps, skipped round 2 when
    round 1 converges, and reset superseded round-1 stability counts when round 2 runs.
  - **`fft.par_pair_from` batch coverage (`sections/fft.rs`)**: added `Load::Batch` across its full
    range to Stage 3's `pair_groups` alongside `Load::Mul` (`fft_batch_dyn`/`fft_batch_apart` read
    `par_pair_from` directly at every size without a `par_fft_from` floor, so sweeping `Load::Mul`
    alone above `par_fft_from` left batch parallelism untuned below `par_fft_from`).
  - **Cold-start warmup & fast-core reference probes (`measure.rs`, `mod.rs`, `sections/batch.rs`,
    `sections/series_net.rs`)**: added `measure::warmup_cpu()` at the end of `setup_pool()` to
    ramp P-core clocks and wake pool workers before the first measurement, and moved
    `batch::reference()` / `series_net::reference()` onto `measure::on_one_thread` with a 60 ms
    warmup.
  - **Build tracking (`build.rs`)**: added `src/tuning/ln_pick_net.in` to `cargo:rerun-if-changed`.
- **`presets/aarch64.toml` thorough `cpu,exact` tune & bootstrap `.in` refresh (2026-12-19)**:
  - Tuned from a clean slate (`presets/local.toml` removed, `presets/aarch64.toml` truncated so
    `--write-preset` targeted `presets/aarch64.toml`) with `cargo tune tune --level thorough --write-preset`
    under default `cpu,exact` features (per user direction: default preset stays `cpu,exact`, users
    opt into `gpu`/`fft-verify-*` as needed). Wall time: 2h 03m 27s with `caffeinate`.
  - **Tune diagnostics**: **0 of 26 sections dropped** (`gate: 0 of 26`), **0 edges**, 103 of
    19,970 sweep samples unsettled (0.5%), 2.5% fit probe rms across 273,360 probes.
    - 4 of 40 whole-algorithm sweeps read `UNSTABLE` and harmlessly kept defaults/previous:
      `ntt.trip` (`NEVER` vs `16`), `bin_split.dyn_bbp_leaf_limbs` (`128` vs `96`),
      `bin_split.dyn_par` (`256` vs `128`), and `ln.dyn_chunk_par_work` (`512` vs `1280`).
      Both `fft` and `agm` had **0 UNSTABLE**.
    - **10 of 12 NNs ACCEPTED**: `mul_pick` (`0.76%` unseen / `0.11%` time, `check 0.9729`),
      `mul_static_pick` (`0.03% / 0.03%`, `check 0.9896`), `mid_pick` (`0.01% / 0.01%`),
      `mid_static_pick` (`0.00% / 0.00%`), `bnm1_pick` (`0.31% / 0.45%`), `batch_pick`
      (`0.64% / 0.62%`, `check 0.9690`, hit 1200 s cap at 1.2% untimed split),
      `batch_static_pick` (`0.11% / 0.08%`), `bz_top_pick` (`0.05% / 0.05%`), `div_pick`
      (`0.24% / 0.21%`), and `ln_pick` (`0.05% / 0.05%`).
    - **2 of 12 NNs REJECTED** (written marked, both strictly better than prior defaults end-to-end):
      `rect_len` (`1.69%` mean / `0.87%` time vs `1.5% / 1%`; council vote `1.46% / 0.76%`; old
      default `1.83% / 1.03%`; `check rect_len 0.9969 [0.9944, 0.9994]`) and `series.pick_net`
      (`0.38%` mean / `1.29%` time vs `1% / 1%` due to 3 heavy unseen rows after a 1.61× reference
      spike; old default `1.56% / 1.25%`; `check series 0.9817 [0.9806, 0.9829]`).
  - **Key tuned values**: `base` (`check 0.9699`, 0 slower; `simd_mul_min = BASE_NEVER`,
    `simd_sqr_min = 41`, `simd_mid_min = 23`, `simd_hi_min = 15`), `fft` (`check 0.9957`;
    `par_fft_grain = 8192`, `par_fft_from = 32768`, `par_pair_from = 3457`, `par_linear_from = 65536`,
    `par_chunk_from = 36865`), `mul` (`check 0.9897`; `kara` from 35 sq / 42 at 4s / all ≥ 49;
    `sqr_small = [1, 0, 43, 1, 45, 0, 109, 3]`; `toom3_leaf = 134`, `toom3_sqr_leaf = 62`,
    `karatsuba_sqr = 112`), `div` (`dyn_rcp_knuth_nr = 22`, `bz = 91`, `bz_top_padded_cost_scale = 1.0`),
    `bin_split` (`check 0.9558`), `exp` (`check 0.9601`).
  - **Bootstrap `.in` defaults refreshed**: copied all 12 networks directly from `target/tuning/*_pick_net.txt`
    into `src/tuning/*_net.in` (replacing the 8 hand-coded 2026-12-15 placeholders and refreshing
    `div_pick`, `rect_len`, `series_pick`, and `ln_pick`).
  - **Verification**:
    - `cargo build` and `cargo tune status --file presets/aarch64.toml`: 0 warnings; all 26 tunable
      sections loaded from `presets/aarch64.toml` (`features = "cpu,exact"`).
    - `cargo tune check --file presets/aarch64.toml`: **`0.8991 [0.8968, 0.9014]`** over 300
      workloads (measured against the refreshed `*_net.in` defaults; every category `< 1.00`:
      `consts 0.6877`, `series 0.8173`, `trans 0.8623`, `mul 0.8641`, `div 0.9051`, `sqrt 0.9148`,
      `divgrid 0.9429`, `batch 0.9442`, `ntt 0.9924`, `fft 0.9927`).
    - `tuning_bias --compare` (normal vs `--features tune`, 4 procs × 7 rounds): **`1.0049×`**
      geometric mean over 300 items, **0 hash mismatches**.
    - `cargo tune dispatch`: `sqr_dyn`, `div_rem_dyn`, and `series_eval_dyn` pass; 6 `mul_dyn`
      indices (`46..60`, max 9.6%) from 2-way `mul.kara` opening at `s = 35..49` under scalar
      `base.simd_mul_min = BASE_NEVER`, and 2 `div_dyn` indices (`q = 2, 4` at `d = 96`, 20.0%/12.8%)
      sitting in `div_small`'s `91 -> 99` octave step above `div.bz = 91`.
    - Test updates & full green run: updated stale placeholder-net assertions in
      `src/tests/test_mul.rs` (`test_mul_stack_pick_networks`), added `(160, 160)` and `(200, 200)`
      (updating `EXACT` digest to `0x9ebb_0ae3_346e_dd0f`) in `tests/no_std.rs` so `mul_static`'s
      real Toom-3 band is covered under both preset and schema defaults, and switched
      `tests/cargo_bigbits.rs`'s e2e test from upstream `fft` to leaf `exp` so overriding it over
      an active preset emits zero upstream warnings. Verified `cargo test --lib` (693/693),
      `cargo test --lib --features tune` (714/714 incl. `random_knobs`), `scripts/no_std.sh`
      (`no_std` + `std` exact & approx digests identical), `threads`/`one_thread`/`static_no_pool`,
      `cargo test --test cargo_bigbits` (6/6), and `cargo check --features gpu` (0 warnings).
- **Audit Implementation (Waves 1–4) & Thorough M1 Retune (2026-12-21)**:
  - **Waves 1–4A summary**:
    - *Wave 1 (soundness & UB)*: sound `MaybeUninit<u64>` `StaticScratch`/`DynScratch` (`BUG-MOD-04`,
      `BUG-MUL-05`, `BUG-SQRT-01`), portable `#[cfg(not(miri))]` fallbacks (`wasm32-wasip1
      --no-default-features` compiles cleanly; Miri Stacked & Tree Borrows verified), `SlotPool<'a>`
      shared-`get_ref` aliasing fix (`BUG-TRANS-01`), Rayon-safe single-flight `consts::cached`
      (`BUG-CONSTS-01..06`), `BUG-SERIES-01..05`, `BUG-DIV-03..04`, `BUG-TUNING-01..14`, and
      `pi_serial_no_pool`/`theta_serial_no_pool` process tests.
    - *Wave 2 (cleanup & codegen)*: deleted dead `tuner/fit.rs` (`5c28523`, −812 LOC in tuning),
      flattened `src/utils/consts/mod.rs`, consolidated `DivBackend`/`SqrtBackend` and macroized
      asm loops, gated `no_std` reflection/table helpers (`OPT-TUNING-09`, −32.3 KiB).
    - *Wave 3 (performance primitives & kernels)*: high-water `init_len` O(1) warm
      `DynScratch::get_init` (`OPT-MOD-03`), fused-ReLU register-resident NEON & x86-64 AVX2+FMA
      `net::logits` (`OPT-MOD-01`/`07`, −12.3% geomean), `THREAD_FLAGS: Cell<u8>` (`OPT-MOD-04`),
      L1-tiled flat NN trainer (`OPT-TUNING-06`, −34.2%), `OPT-MUL-01..09` (`lo_mul`, `mul_mod_bnm1`,
      `nr_{rcp,quo}_shared_dyn`, 4-row `mid_mul_buf`, streaming strips, 16 B `LiveTerm`,
      `find_toom_3_scratch_at`), `OPT-DIV-01..10`, `OPT-SQRT-01,03..06`, `OPT-SERIES-01..03,05..09`
      (`StaticPQ` `MaybeUninit`, `rect_round::<9,8>`/`<17,16>`, `rect_static_k`, `prev_z`),
      `OPT-CONSTS-02,04,06..08`, and `OPT-TRANS-01,03,04,07,08,10,12,13,16,17`.
    - *Wave 4A–4B (algorithmic & schema bumps)*: `consts` v3 (`OPT-CONSTS-01`: 3-Hyper Machin-like
      `ln 2`, 1.90×–2.15× faster), `theta` v4 (`OPT-TRANS-14`: swept `theta.dyn_levels_limbs` +
      1-thread `Auto -> SERIAL`), `exp` v5 (`OPT-TRANS-02`: `exp.small_taylor_max`; `OPT-TRANS-05`:
      split `exp.dyn_chunk_par_min_bits`), `ln` v9 (`OPT-TRANS-09`: `u' * exp(z)` reduction via
      pure-`core` 52-bit `neg_ln_half_to_one`; `OPT-TRANS-11`: `hi_sqr` in `agm_first_by` + swept
      `ln.dyn_agm_first_batch`), `OPT-SERIES-07p2` short-`x` `rect_round` gate (`p <= 1003 &&
      p - z0 < p / 3`), unified `Stack::threads_input` & aligned `*_net_pool` / `SERIES_NET_POOL_FROM = 128`
      proxies (`CLN-TUNING-03`, `BUG-TUNING-04`, `BUG-MUL-03`, `BUG-DIV-01/02`). `sqrt` stayed v2
      after reverting `OPT-SQRT-02` (`sqrt.dyn_only_wrapped_rem` regressed +1.9%..+6.3% once
      `OPT-DIV-01` reduced classic `nr_rem_finish` below wrapped `2.0s`).
  - **Wave 4C thorough M1 `cpu,exact` retune (`893a8af`)**:
    - Full `cargo tune tune --level thorough --write-preset` wall time: **2h 06m 07s**, plus a
      **3m 51s** cool `ln_pick` rerun.
    - **Diagnostics**: **0 of 26 sections dropped** (`gate: 0 of 26`), **0 rejected/noisy fits**,
      **0 edges**, **0.085% unsettled sweep samples**, **0 `status` warnings**.
    - **Key tuned values (`presets/aarch64.toml`)**: `base.simd_mul_min = 21` (all 4 NEON strip
      thresholds active: 21/41/23/15; `mul.kara` shifted to 69 sq / 90 at 4s / all ≥ 111;
      `sqr_small = [1, 0, 109, 3]`), `div.bz = 59`, `sqrt.dyn_wrapped_rem = 149`,
      `theta.dyn_levels_limbs = 480`, `theta.dyn_par_limbs = 647`, `agm.dyn_tail_terms = 16`,
      `exp.small_taylor_max = 8`, `exp.dyn_chunk_min_bits = 64`, `exp.dyn_chunk_par_min_bits = 16`,
      `exp.dyn_sqr_bits = 12`, `exp.dyn_chunk_par_work = 2048`, `ln.dyn_chunk_par_work = 2048`,
      `ln.dyn_agm_first_batch = 224`, `ln.dyn_agm_terms = 6`, `ln.dyn_agm_par_terms = 12`.
    - **Neural networks (9/12 ACCEPTED, 3 Rule-4 REJECTED & user-approved; all 12
      `src/tuning/*_net.in` defaults synced)**:
      - Accepted: `mul_pick` (`0.78% / 0.11%`), `mul_static_pick` (`0.04% / 0.04%`), `mid_pick`
        (`0.03% / 0.01%`), `mid_static_pick` (`0.00% / 0.00%`), `bnm1_pick` (`0.31% / 0.34%`),
        `batch_pick` (`0.68% / 0.55%`), `batch_static_pick` (`0.12% / 0.10%`), `bz_top_pick`
        (`0.03% / 0.00%`), `div_pick` (`0.44% / 0.44%`).
      - Rule-4 rejected (passed end-to-end gates and approved by the user): `rect_len.net`
        (`1.52%` unseen mean / `1.68%` time-weighted vs `1.5% / 1%`), `series.pick_net`
        (`0.36% / 1.53%` vs `1% / 1%`), and `ln_pick.net` (`0.54% / 1.20%` vs `1% / 1%`, reflecting
        close contention between `OPT-TRANS-09`-accelerated `ln_series` and `ln_agm` across
        `o = 17..4096`).
    - **`cargo tune check` vs defaults**: **`0.8613 [0.8581, 0.8644]`** over 300 workloads.
    - **Grand End-to-End `tuning_bias --compare` (`2f859fa` baseline vs `893a8af` final, 300
      workloads)**: **`0.9187` (−8.13%) pooled / `0.9197` (−8.03%) 1-thread** (`0` exact hash
      mismatches; 28 `sqrt_only`/`sqrt_approx` hashes shifted by `BUG-TUNING-12` excluding
      unspecified `x` and 5 approx `agm_*` within 1 ULP):

      | Section | Items | Pooled (`B/A`) | Pooled Δ | 1-Thread (`B/A`) | 1-Thread Δ |
      |---|---:|---:|---:|---:|---:|
      | `exp` | 20 | 0.6865 | −31.4% | 0.7050 | −29.5% |
      | `consts` | 4 | 0.6962 | −30.4% | 0.7005 | −30.0% |
      | `ln` | 20 | 0.7949 | −20.5% | 0.7747 | −22.5% |
      | `series` | 26 | 0.9134 | −8.7% | 0.9148 | −8.5% |
      | `agm` | 5 | 0.9159 | −8.4% | 0.9160 | −8.4% |
      | `sqrt` | 42 | 0.9358 | −6.4% | 0.9278 | −7.2% |
      | `div` | 62 | 0.9368 | −6.3% | 0.9408 | −5.9% |
      | `batch` | 46 | 0.9705 | −3.0% | 0.9760 | −2.4% |
      | `mul` | 49 | 0.9817 | −1.8% | 0.9816 | −1.8% |
      | `fft` | 12 | 0.9960 | −0.4% | 1.0023 | +0.2% |
      | `ntt` | 11 | 1.0048 | +0.5% | 1.0062 | +0.6% |
      | `theta` | 3 | 1.0150 | +1.5% | 1.0124 | +1.2% |
      | **All** | **300** | **0.9187** | **−8.13%** | **0.9197** | **−8.03%** |
