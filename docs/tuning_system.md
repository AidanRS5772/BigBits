# Tuning system

How BigBits' performance constants are declared, read, measured and stored. **Status:** Phases 0–2
are built and tuned on the M1 (`presets/aarch64.toml`); the x86 preset is still to be run on the
i7. Phases 3 and 4 (the user-facing driver, runtime loading) wait until the crate ships.
`tuning_implementation.md` is the record of how it got here and what is left.

Two parts are rules for anyone who adds or changes a knob: [Invariants](#invariants) and
[Adding or changing a knob](#adding-or-changing-a-knob).

## Summary

1. **A schema.** Every knob is declared once in `src/tuning/schema.rs`: its type and default, the
   range in which any value gives correct results, the range a sweep searches, and how its value is
   decided.
2. **Generated accessors with two backings.** Code reads a knob as `k::sqrt::leaf()`. In a normal
   build that is a `const fn` returning a constant; with the `tune` feature it reads a live atomic
   the tuner sets between measurements.
3. **One tuner inside the crate** (`cargo tune`, behind `tune`). It measures a *section* of knobs at
   a time, in dependency order, and writes a tuning file. Each section has a version, so a code
   change invalidates only the sections it touches.
4. **Layered values, resolved at build time.** `build.rs` starts from the schema's defaults, then
   the target's preset, then the machine's own file. A partial file is normal.
5. **Dispatch.** A decision over one number is a measured cutoff. A dispatcher over several inputs
   compares fitted runtime equations per call, and reads a small measured table where that
   comparison would cost more than 5% of the call.

## Goals and non-goals

Tune once per machine; tune one section and leave the rest; quick by default, thorough on request;
free in normal builds; works as a dependency (cross-compilation, docs.rs, CI with no file);
correctness never depends on a tuned value.

Not goals: tuning at first use or inside `build.rs` (an explicit step someone chooses to run);
tuning soundness limits or capacities; bit-identical results across machines for functions with
approximate contracts (different tunings pick different algorithms, which agree within the bound).

## Vocabulary

- **Knob.** A value that affects only speed: a cutoff, an equation's constant, a parallel gate, an
  algorithm parameter, a dispatcher's table. Written `section.name`.
- **Section.** Knobs tuned together that go stale together. The unit of the tuner, the file and
  versioning: `base` (x86 only), `fft`, `ntt`, `mul`, `mul_pick`, `mul_static_pick`, `mid_pick`,
  `mid_static_pick`, `bnm1_pick`, `batch`, `batch_pick`, `batch_static_pick`, `div`, `div_pick`,
  `bz_top_pick`, `sqrt`, `bin_split`, `rect_len`, `series`, `consts`, `theta`, `agm`, `exp`, `ln`.
- **Fixed constant.** A soundness limit, guard, capacity or policy: a plain `const`, never tuned.
- **Kind.** How a knob's value is decided: `Sweep` (a one-input decision timed directly), `Model`
  (a constant of a fitted runtime equation), `Table` (a dispatcher's measured table), `Interim` (an
  old `mod.rs` constant not yet measured by the tuner).
- **Dispatcher.** A place that chooses among algorithms. **Predicate:** a pure function from a
  call's shape and explicit knob values to an algorithm. **Forced entry:** a function that runs one
  algorithm regardless of dispatch.
- **Valid range.** Every value in it gives correct results (invariant 1), enforced by `build.rs` and
  the live setter. **Search range:** where a sweep looks, inside the valid range.
- **Preset.** A tuning file checked into `presets/`, chosen by target. **Resolved values:** what a
  build uses after layering.
- **Time lost.** At one shape, how much slower the chosen algorithm is than the fastest. Decisions
  are judged by it, not by where a crossover lands. **Tie band (ε):** a relative difference below
  which two candidates count as tied.
- **Section version.** Bumped when a section's knobs or their meaning change; a file's section with
  another version falls through whole. **`derive` number:** the layout of the section's table,
  and the inputs and widths of its network; a file's table or network with another number falls
  through alone.
- **Upstream hash.** A hash of the resolved values of the sections a section depends on, recorded
  when it is tuned; a mismatch later is a warning.

## Invariants

1. **Every value in a knob's valid range gives correct results.** A knob only chooses between
   correct paths or sets a parameter of a correct algorithm. A value that panics or returns a wrong
   result is a bug to fix or a reason to narrow the valid range, in the schema, with a comment. The
   random-knob test enforces this.
2. **Results stay within each function's documented error under every tuning.** Exact operations
   give the same bits under any knob values. Tests compare against oracles, never against output
   produced under another tuning.
3. **Soundness limits and capacities are never knobs.** See [Fixed constants](#fixed-constants).
4. **Normal builds pay nothing.** An accessor is a `const fn` returning a generated constant; a
   table's accessor returns a `&'static` slice.
5. **No knob changes while a call is running.** The tuner sets live values only between
   measurements, with rayon's workers idle. Some knobs are read more than once per call. Live values
   are atomics, so breaking this gives inconsistent dispatch, never undefined behaviour.
6. **Every knob that chooses between algorithms has a pure predicate** that takes the knob values as
   arguments; the public dispatcher calls it with the accessor values. So the choice for any shape
   and any knob values can be computed without running it, and it is always the choice that ships.
7. **Read knobs once per call where the read is hot, and pass them down** (`DivCutoffs`,
   `SplitCutoffs`, `SqrtKnobs`, `MulEq`). A read at each level of a recursion is fine; a read inside
   a limb loop is not.
8. **Tests read accessors, not literal values.** A test that straddles a boundary must still
   straddle it under any preset. A count-style test pins what it depends on (explicit cutoffs
   through `_at` entries, a parallel gain of 0), never the values a preset happens to hold.
9. **Measured numbers live in data.** The schema's `doc` says what a knob decides; each value and
   the tuner's evidence for it are in the tuning file.
10. **Bump the right version.** A section's `version` when a knob is added, removed or renamed, an
    equation's form or a work count's unit changes, or a valid range narrows. Its `derive` number
    when its table's layout changes, or its network's inputs or widths. Neither for a change
    that doesn't move timings. A version bump
    makes every file ignore that section until it is remeasured.
11. **The tuner sees nothing a normal build doesn't run.** It times the library's own forced
    entries and public dispatchers, never copies of source or a second implementation of a model.
12. **An equation changes with its algorithm.** A change to what an algorithm calls, at which sizes,
    or how many passes it makes updates its parts (`Parts`, `bz_block_parts`, …) in the same change. A
    stale count can't make a result wrong, only a pick slow.
13. **Every value in a tuning file is measured.** Nothing is derived from other values or written by
    hand; a table is timed at each index.

## Architecture inside the crate

### Files

```
build.rs, build/codegen.rs     resolve the layers, write $OUT_DIR/tuning.rs
presets/                       tuning files per target; local.toml is this machine's (gitignored)
src/tuning/
  mod.rs                       includes the generated code; get/set/apply/snapshot; cli()
  schema_types.rs, schema.rs   plain const data: the only place knobs are declared
  resolve.rs                   schema checks, layering, Follows, upstream hashes; a value's
                               canonical text and a table's row index (they need the heap)
  hash.rs, table.rs            FNV-1a; table lookup. On `core` alone: a build without `std` has
                               them, with the generated accessors
  file.rs                      the tuning-file subset parser and writer
  tuner/                       (tune builds only)
    mod.rs                     the command line and the tune loop
    measure.rs                 timing; levels; fast-core selection
    design.rs                  where a fit's shapes go
    fit.rs                     SVD fits on relative error; a form's analysis
    net.rs                     dispatch networks: the trainer, a council, its vote and copy
    sweep.rs                   one-input sweeps and the tie band
    tables.rs, dispatch.rs     the one builder every table is measured by; the rule's check
    check.rs, check_items.rs   the end-to-end gate and its workloads
    synth.rs                   the synthetic series family
    out.rs                     what a section's tune returns
    sections/                  one tuner per section
examples/tune.rs               fn main() { big_bits::tuning::cli() }
```

`build.rs` and the crate both bring in the shared files with `#[path]`, so there is one source of
truth and no build dependency; those files use only `core`/`std`. Equations and their parts live
next to their algorithms in `src/utils/` (invariant 12).

### The schema

Plain `const` data, so people and agents can read, grep and edit it without a macro. A section has
`name`, `version`, `derive`, `after` (its upstream sections) and `knobs`. A knob declares:

- `name`, `old` (the `mod.rs` constant it replaced, for grep), `doc`;
- `ty`: `Usize`, `U64`, `F64`, `Bool`, `Table { algs, measure, inputs }` (each algorithm with the
  smallest size at which it is eligible), or `Net { inputs, hidden, outputs }` (a dispatch
  network's `f32` weights, flat: the first layer a row an input, its biases, the second a row a
  hidden unit, its biases);
- `default`: a value, or `Follows { from, plus }`, which resolves after layering;
- `valid` and `search` ranges; a table is valid when its change points ascend and every pick is
  eligible; a network at its type's number of weights, each finite, and nothing else (its mask
  is applied outside it, so any such weights pick an algorithm that can run: invariant 1);
- `kind`, `threads` (`One`, `Pool`), `arch`. Every static knob is `One`: static code runs on
  the thread it is called on (`Cpus`, a static fork's own count, went with the forks on
  2026-12-03).

The defaults are the values a target with no preset runs on: mostly the i7's hand-tuned values of
2026-10, and the M1's fit for the equations (with `mul.fft_scale` set so Karatsuba meets the FFT
where the old x86 ratio put it). Section `batch`'s are all the M1's (thorough, 2026-11-16), its
swept `static_ntt` included; the M1 ran on them as well until its preset took a `batch` section
on 2026-11-20.
`batch.fft_par`, the FFT batch's pool gate, and the equations of the engines on the pool
(`fft_pool_*`, `ntt_side_*`; every equation of the section went on 2026-12-01) came later the same day (version 4), from the M1's thorough tune of
the section with them; the FFT batch's five prices by odd part (`fft_transform_o*`), its two
prices a point (`fft_point_in`, `fft_point_out`) and its price past the gate as the lesser of
two (`fft_pool_wait`) are versions 5 and 6, from the M1's thorough tune of 2026-11-17. Version 8
(2026-11-18) adds `hi_sqr_buf`'s two kernels' prices (`hi_sqr_rows_*`, `hi_sqr_cols_*`), which
term by term's windowed squares are priced at (`mul.md`, "Windows"). Version 9 (the same day)
adds term by term's constants a product and a call (`terms_product`, `terms_call`: its form's
one revision, after a product was made in its output and the fit read 5.5%) and a second floor
(`sparse_to`) for a component with at most half as many terms as transforms. The dynamic
dispatcher's one-thread side is the M1's second thorough tune of that day, with windowed shapes
in its fits, on a machine in use (a load of 2 to 4): the squares' prices, `hi_sqr_buf`'s six,
term by term's four, the FFT batch's ten under its gate and the two floors (`terms_to`, 91;
`sparse_to`, 129). Those are the schema's defaults. Since 2026-11-20 a tune of `batch`
measures every side (the two switches that left out the pool's fits and the static cutoff's
sweep are gone, on the user's word) and takes its callers' batches in its fits, its sweeps
and its gate. The M1's tune of that day is the preset's `batch` section, its first
(`tuning_implementation.md`, "The retune"); the schema's defaults stay the tunes above, and
x86 runs on them.

### Accessors and their two backings

`build/codegen.rs` generates, per knob: `resolved::<section>::<KNOB>` (a `pub const` in every
build, for const contexts in tests; `src/utils` never names it) and `k::<section>::<knob>()` (a
`const fn` returning that value in a normal build; a relaxed atomic load in a tune build, F64 as
bits). So no call site may use an accessor in a const context: associated consts became trait
methods (`Node::leaf_limbs()`), `const DivCutoffs` became constructors, and a const-generic knob
goes through `knob_generic!` (a const argument normally, a `match` over the valid values in a tune
build).

The live store (tune builds, doc-hidden): `get`, `set` (checks type and valid range), `apply` and
`spec` (`"path=value;…"`, to replay a random-knob vector), `snapshot`/`restore`, `reset`.

**Without the `std` feature** `src/tuning` is the generated accessors, the `resolved::`
constants, `table` and `hash`, which is all static code reads. `schema`, `schema_types`,
`resolve` and `file` (and with them `schema()`, `knob`, `get`, `spec`, `parse_spec`) need the
heap and are fenced on their `mod` lines in `mod.rs`. **No file build.rs includes may hold a
`cfg(feature)`**: a build script is compiled with the package's features, so a `cfg` inside one
of those files would cut the build script's copy too. That is why the fence is on the `mod`
lines and why `canonical` and `row_index` moved into `resolve.rs`.

### `build.rs`

1. Load and check the schema (defaults in range, `search` inside `valid`, `after` names sections,
   no `Follows` cycles, and no knob name colliding with `META_KEYS`). A failure is a build error.
2. Layer: the schema's defaults; `presets/<arch>-<os>.toml`, else `presets/<arch>.toml`; then the
   file `BIGBITS_TUNING` names (`presets/local.toml` in a checkout, through `.cargo/config.toml`).
   Only the sections and keys present override the layer below.
3. Warnings, with the part ignored: an unknown section or key; a section of another `version` (it
   falls through whole); a table or network of another `derive` number; a file whose `[meta] target`
   isn't the build's (skipped: a cross build would otherwise take the host's measurements); a
   set-but-missing path outside `presets/`. Warning, values kept: an upstream hash that no longer
   matches, or a `[meta] features` mismatch against the current build's `gpu`/`cpu` + FFT
   verification tier (`resolve::build_features`). **Error:** a value of the wrong type or outside
   its valid range, since valid ranges guard correctness.
4. Resolve `Follows`, write `$OUT_DIR/tuning.rs`.
5. Rerun only when `build.rs`, `build/`, the shared `src/tuning` files, `presets/` or
   `BIGBITS_TUNING` change.

The build script itself always has `std` (it runs on the host), in a build of the crate without
it too: the layering, the checks and the warnings are the same, and a `no_std` crate gets the
same resolved values as constants.

No `[build-dependencies]`: the file format is a small TOML subset parsed by hand.

### The tuning file format

`#` comments, `[section]` headers, `key = value` lines; values are integers, floats (`inf`
included), booleans, a double-quoted string, or a flat array of numbers. A one-input table is
`[size, alg, …]`; a two-input table `[s, l, alg, …]`, row by row.

```toml
[meta]
format = 1
crate = "0.1.0"
target = "aarch64-macos"
threads = 8

[mul]
version = 18
derive = 10
tuned = "2026-11-13"
level = "thorough"
upstream = "base:e15d4450209898e0"
school_scale = 0.3568   # fit: 239 shapes; relative rms 4.0%, worst 14.3%; held out 3.9% over 119; ...
karatsuba_sqr = 71      # sweep 40-140, 101 sizes: kept, measured time lost mean 0.02%, worst 1.5%, ...
```

Every value carries its evidence as a comment. The upstream hash is FNV-1a 64 over the canonical
text of each upstream section's resolved values.

### Presets

`presets/aarch64.toml` is the M1's thorough tune and serves every aarch64 target for now (unmeasured
on other aarch64 hardware). There is no x86 preset yet. `cargo tune tune` writes the machine's own
`presets/local.toml`, which the next build layers over the preset. A tune of some sections into a
file that exists starts from what a build resolves with that file on top (`layers_below`: the
preset under the machine's file), so a section the file lacks keeps the preset's values while
the others are measured; delete the file to return to the
preset. `--write-preset` writes the preset a build resolves, and should be run with no local file
in force, since the gate's "before" is whatever the build resolves.

## The tuner

### The command line

```
cargo tune tune [SECTION ...] [--level quick|normal|thorough] [--out FILE] [--write-preset]
                [--threads N] [--no-gate] [--analyze] [--tables] [--share X]
cargo tune-gpu tune [SECTION ...] [--level quick|normal|thorough] [...]   # built with `tune,gpu`
cargo tune check [--file FILE] [SECTION ...] [--level L]
cargo tune dispatch [--level L] [--share X]
cargo tune equations [--level L]
cargo tune division [--level L] [--out FILE]
cargo tune mul --net [--level L] [--analyze] [--timings FILE] [--collect FILE]
cargo tune mul-static --net [--level L] [--analyze] [--timings FILE] [--collect FILE]
cargo tune mid --net [--level L] [--analyze] [--timings FILE] [--collect FILE]
cargo tune mid-static --net [--level L] [--analyze] [--timings FILE] [--collect FILE]
cargo tune bnm1 --net [--level L] [--analyze] [--timings FILE] [--collect FILE]
cargo tune batch --net [--level L] [--analyze] [--timings FILE] [--collect FILE]
cargo tune batch-static --net [--level L] [--analyze] [--timings FILE] [--collect FILE]
cargo tune division --net [--level L] [--analyze] [--timings FILE] [--collect FILE]
cargo tune bz-top --net [--level L] [--analyze] [--timings FILE] [--collect FILE]
cargo tune series --net [--level L] [--analyze] [--timings FILE] [--collect FILE] [--set 'PATH=VALUE;...']
cargo tune rect --net [--level L] [--analyze] [--timings FILE] [--collect FILE]
cargo tune list [SECTION]
cargo tune status [--file FILE]
```

- **`tune`** measures the named sections (all, in order, when none are named): each section's
  sweeps and fits, then its tables, then mul's fits again on the shapes its table leaves and the
  series' network, then the end-to-end gate. `--tables` measures only the tables (after a layout change). `--analyze` prints
  each fit's form analysis: for whoever writes an equation, never for tuning a machine. `--share X`
  runs under another number than the rule's 5%.
- **`check`** is the gate alone: public calls timed under FILE's values and under the layers below.
- **`dispatch`** checks the table rule: for each dispatcher, on indices its table hands on (to
  its equations, or division's and the series' to their networks), what the decision costs against the call. Exits non-zero past 1.25× the share. Every
  tune ends with the same lines.
- **`equations`** reports the measured time lost by the equations' picks and by `mul_dyn`, on
  shapes no tune fits (`design::UNSEEN`); **`division`** the same for its network's picks and
  the division entries, and BZ's top block by its equations and by the static rule
  (`--refit`: Knuth's and BZ's fitted now, to the half not held out). The series has no
  equations since 2026-12-01 (rect's block length is a network's): `series` takes `--net`, and
  `--set` runs it under other knob values.
- **`series --net`** trains the series' pick network at the level's range and reports it against
  the live dispatch (`sections/series_net.rs`; `nn_dispatch.md`, "The build"): what a tune of
  the section does last, run alone, and it writes no knob. Its timed set grows until the council of networks picks
  differently on under 3%, 2% or 1% of the untimed candidates in range (quick, normal,
  thorough, the user's numbers since 2026-12-01: the range and this stop are what a level sets), the level's seconds of timing a
  cap. A network is accepted when the one written loses at most 1% of the time on unseen
  shapes, as a mean and weighted by time, at the thorough level (`net::ACCEPT`, the user's
  number). Its weights and every timed row go to `target/tuning/` (`series_pick_net.txt`,
  `series_net_timed.tsv`). `--analyze` adds what each group of inputs, and each input, is
  worth (developer analysis, most of such a run's time).
- **`rect --net`** is `series --net` for rect's block length network (`rect_len.net`,
  `sections/rect_len.rs`): the series' candidates that rect can sum, rect forced at each rung of
  a ladder of block lengths √2 apart near its best (from the live network's rung outward until
  two read past 1.3 times the fastest; a rung past that charged the last read, a lower bound),
  twenty ways where the other stacks have three; the council's members picking neighbouring
  rungs is not a split (`Stack::NEAR`). `--collect`, `--timings` and `--analyze` are the
  series' (`nn_dispatch.md`, "Rect's block length"). The test of 2026-12-01 had a collector of
  its own, `series --rect-lengths`, which this replaced (at `316339c`).
- **`series --net --collect FILE`** times every shape of the level's range into FILE, and
  **`series --net --timings FILE`** runs the report from it with nothing timed: its loop reads
  each shape's times and spends the seconds they took, so a replay is the tune it would have
  been. Collecting is the one step that wants the machine to itself (mains, nothing else
  running); stopped, it resumes where it was, and a shape whose two passes are over 10% apart
  is timed again. Everything after it (the stop, the verdict, the inputs' analysis, a pruned
  input list) can be read off the file on a busy machine. A file is one build's on one pool.
- **`batch --net`** is `series --net` for the batch's pick network (`batch_pick.net`,
  `sections/batch_net.rs`): the council on the batch section's form sets but the one product
  (its family, the family's windows, and its callers' batches as they hand them), longest inputs
  of 64 to 8,192, 16,384 or 32,768 limbs by level, charged against the live network's picks.
  `--collect`, `--timings` and `--analyze` are the series'. (`--teach`, which trained the network
  to the batch's equations with nothing timed, went with them on 2026-12-01.) Every network's loop is `tuner/council.rs`'s: a stack gives
  its candidates, its ways (`Stack::WAYS`, as many as it has), its timing and its reference
  (`council::Stack`).
- **`list`** every knob with its kind, range and live value. **`status`** the layers a build
  resolves and which supplies each section; with `--file`, one file against the schema.
- `BIGBITS_TUNE_VERBOSE=1` writes developers' TSVs under `target/tuning/` (`series_cells.tsv`
  with `--tables`, `bz_fit.tsv` with `division --refit`). (`series_workloads.tsv`, which
  `scripts/nn_tuner` read, went with binary splitting's equation, and `series_parts.tsv` with
  Horner's and rect's: the networks' own dumps are `*_net_timed.tsv`.)

The tuner runs in the release profile, as that is what ships, and asks for the fastest cores
(`measure::prefer_fast_cores`): on an efficiency core fits read 2.5× slow.

### How knobs are tuned

**What kind of measurement a decision gets.**

- *One input: a sweep.* A cutoff, a gate or a balance point is measured directly: both sides timed
  over sizes, the value with the least measured time lost. One knob is a floor from above,
  `ntt.pool_from`, the least value from which the pool never loses in either of two readings
  ("The NTT's tuning", below). Two knobs are floors and not
  crossings, `batch.terms_to` and `batch.sparse_to`, under which the batch dispatcher decides
  without looking: `floor_sweep_whole` gives each the largest size up to which that side never
  loses by more than the tie band, on the least of two measurements (the user's say,
  2026-11-17: "the size where it is always faster"). The first is 91 limbs on the M1 (90 before
  the sweep took batches with windows); the least-loss cut read 110 on the timings of
  2026-11-17, with one batch of 132 under it 8% slower. The second, for a batch with at most
  half as many terms as transforms, is swept on its own form sets to 1,200 limbs with the
  first at 0, and reads 181 since its sweep took the callers' sets and the fits behind it
  their shapes (2026-11-20; 129 on three sets before: `mul.md`, "The second floor"). A floor
  is the first loss among the batches sampled, so a sweep takes as many a form set whatever
  the number of sets.
- *Several inputs: fitted runtime equations.* Each algorithm gets an equation in its theoretical
  form, with constants fitted to that algorithm's own timings; dispatch compares them per call. An
  equation may include another's fitted time (a Karatsuba level includes schoolbook's). **Never
  derive a runtime purely from other algorithms' models**: of the first 25 decisions tried that
  way, one held.
- *Several inputs, the series' entry, the batch's pick and division's, and rect's block length:
  a network* (the series since 2026-11-23, the batch since 2026-11-30 as `batch_pick.net`, on 21
  inputs, division since 2026-12-01 as `div_pick.net`, on 12, and rect's length the same day as
  `rect_len.net`, on the series' 26 with a way for each of 20 lengths; products are to follow,
  `nn_dispatch.md`). All are tuned by `tuner/council.rs`. Its pick past the table is `series.pick_net`'s: the shape's inputs
  to 32 ReLU units to a logit an algorithm, the greatest among those that can sum the range. A
  tune trains a council of eight from fixed seeds on the synthetic family's measured times,
  grows the timed set where they pick differently until they split on under 3%, 2% or 1% of
  the untimed shapes in range (by level, with the range), and writes one network trained to
  copy their vote. **It is accepted when it loses at most 1% of the time on shapes no round
  chose, as a mean and weighted by time, at the thorough level**; a miss is written marked
  REJECTED, the gate decides whether the section stays, and the developer stops and asks.
  The series' equations went on 2026-12-01 with rect's length on its network.
- *A table where the decision is dear.* Where reading a dispatcher's equations costs more than
  `tables::SHARE` (5%) of the call, the dispatcher reads a table; past that, its equations. One
  constant for every dispatcher. **The table is measured, never derived:** at every index of its
  grid each algorithm that can take the shape is timed, forced, with the decision timed beside them
  at explicit knobs. A cell is the pick that costs least (within the tie band a pick stays; one cell
  between two of another pick is dropped), and a row ends at the first index where the decision is
  within the share. A row may stand for several kinds of call (the series' table): its cell is then
  the pick that costs them least together, and handing the call on (to the series' network) is
  one of the picks.
  `dispatch::TABLES` lists every dispatcher with its table (`mul_dyn` and `mul.kara`, `div_dyn` and
  `div.dyn_small`, `div_rem_dyn` and `div.dyn_rem_small`, the series' entry and `series.small`).
  `batch_mul_dyn` has none (the user's say, 2026-11-17): where its decision is dear its answer is
  always the same, so a swept floor, `batch.terms_to` (and `batch.sparse_to` for a sparser
  batch), sends a batch term by term unpriced under it (`mul.md`, "The dispatchers").
  `cargo tune dispatch` does not check it.
- *Only what a decision reads is measured.* A fit or benchmark no dispatcher's decision depends on
  is purged from the tuner, the schema and the docs. A procedure used in tuning one algorithm is
  fitted as part of that algorithm.
- *Static entries get approximate values only*: swept at one N or left at their defaults, no fitted
  equations. A static decision's best value depends on N as well as the size, and the static
  entries' memory handling is to be reworked.
- *Fixed constants* are never measured by a tune (below).

**How a fit is found: one way, everywhere.**

1. *Shapes* are scattered over the area where the algorithm competes (`tuner/design.rs`: the R2 and
   R3 low-discrepancy sequences in log scale), not along a few ratios, and every other one is held
   out. Effort goes into more shapes, not a tighter time at each: a fit pools its shapes.
2. *Timing* (`measure::time_fit`): three batches a probe and no spread bound, in rounds that each
   visit every probe once in shuffled order, the whole set twice with its buffers moved. The value
   is the least of the two passes; their difference is the noise ("passes differ"). Rounds are
   needed: back-to-back batches lost whole probes to one disturbance of a few milliseconds. The
   knobs' values in force come back after each pass: a probe may install one (`with_knob`),
   and it stays where a probe put it.
3. *Solve*: `nalgebra`'s SVD on relative error (`fit::solve`, through `fit::fit_named`). Every
   equation is linear in its constants. `fit_split` solves without the held-out shapes for the rms
   that is judged, then on all of them for the constants written. (One price was the lesser of
   two such equations, the FFT batch's past its pool gate, fitted each to the shapes it is the
   lesser for in turn, until the batch's equations went on 2026-12-01.)
4. *A term that solves negative isn't needed*: it is left out at 0 and the rest solved again
   (`solve_nonneg`). It rejects nothing.
5. *A fit takes the shapes its equation is read for.* A dispatcher's equations aren't read where
   its table names an algorithm, so a tune fits twice from one set of timings: once to measure the
   tables under, then on what the tables leave (a section's `late` phase). An equation that is also
   a price inside other equations (schoolbook's, Knuth's) keeps every shape. The
   FFT batch's equations took the two sides of its pool gate, which the section swept first (until
   2026-12-01); the one-thread one started at transforms of more than 128 points (the user's say, 2026-11-17): the
   pick reads it under that too, where the batch takes 3 to 10 times term by term's time and no
   smooth form follows its own. A call with windows is priced on other shapes than one in full
   (a product read as its high product, a transform of the cut inputs), so term by term's fit,
   the FFT batch's one-thread fit and the two floors' sweeps take batches with windows beside
   those in full, each fit on the engine alone as a pick would run it, on the cut inputs
   (`mul.md`, "Windows").
6. *Which terms a form needs is the developer's question, never a tune's.* `--analyze` prints every
   constant against its standard error and its share of the time, and how each form short of some
   terms holds out. A tune only ever fits the form the equation has.

**Acceptance.** A fit is accepted at a held-out relative rms ≤ 5% (`fit::ACCEPT_RMS`) **at the
thorough level**, and a form that meets it there is final (the user, 2026-11-16). Quick and normal
print against the same line and are not the standard: with a quarter or half of the shapes, one
form on one set of timings reads a point or more apart by which half is held out (the FFT batch:
4.5% and 4.6% at thorough, 4.0% and 5.4% at normal, 4.4% and 5.6% at quick). The worst
single residual is reported, never judged. **When a fit is rejected, stop and ask, once**: report
the fit, its equation and its rms, propose a new form or a few, and wait for approval. A model
already revised once that still misses is accepted noisy, marked NOISY (`Fit::evidence_revised`),
written, and recorded under "Marked problems" in `tuning_implementation.md`. A rejected fit is still
written, marked; the gate decides whether its section stays.

**When a count-based fit won't conform**, fit the times to the kernel's own counts first (counters
in a scratch copy). That floor says whether the counts are wrong (floor under the line, model above
it) or the form is (floor itself above the line). Then judge the new form at the thorough level.
A price that a handful of shapes exercise passes or fails by the held-out split at any level, and
so does a design whose halves sit at different sizes: check both before reading a miss as the
form's.

**Sweeps.**

- A sweep replaces a value only when another loses less mean time by more than the level's ε
  (`sweep::keep_or_take`); otherwise its evidence says "kept". Knobs that interact are swept twice.
- *Tune a helper through its callers.* bin_split's gates are swept through whole `exp_dyn` and
  `ln_dyn_at` calls: on isolated trees the split gate read 1024, which made both 3–5% slower.
- *A sweep's workloads must span every caller's shape.* Swept on exp's shape alone, the Hyper leaf
  read 192 limbs where ln's chunks want 48.
- *Whole-algorithm sweeps are judged by stability*: a fixed number of samples twice, and the choice
  stands only when both measurements support it within the tie band; otherwise the value is kept and
  the evidence says UNSTABLE.
- A gate whose loss is flat past the point where it does its job takes the lowest candidate within
  the tie band (`param_sweep_lowest`).
- Theta's term counts, one a thread mode, each take the highest candidate within the tie band
  (`param_sweep_highest`; the user's rules, 2026-11-20: "I would go with T a higher T if there is
  a tie", and "The T shold be thread dependenent"). They are ln's knobs and ln is the last
  section, so they are swept after everything they rest on; theta's plan gate, upstream, is
  swept at the pool's count in force and again if a tune moves it (`ln_agm.md`, "The term
  count again").
- Theta's plan gate times `theta_dyn` itself with the gate at each end: under it the serial
  plan in order, a level a batch past the batch dispatcher's floor, which is what a call
  runs.
- *A phase's fits go live before its sweeps.* A sweep through an entry that dispatches on equations
  must run under the equations just fitted, or a tune that starts from defaults keeps a wrong value.

**Parallel algorithms.** A tune runs at the thread count the code will be used at. A
thread-dependent value is a serial/parallel pair: a second plain knob read by the call site for its
thread count (`ln.dyn_agm_limbs` and `ln.dyn_agm_par_until`; `ln.dyn_agm_terms` and
`ln.dyn_agm_par_terms`). The parallel half is swept where the call site reads it: the pool's
term count at the sizes `ln_dyn` takes the AGM at on a pool, since the count best where theta
is threaded (10 to 12) costs 6 to 14% at those. On a pool a decision may not be
one-directional, so shape the parallel knob as a bound. Measure from the main thread on rayon's
global pool, not from a private pool's worker. The tuner's main thread is a caller outside the
pool: it doesn't call `set_threads` (`parallel.md`).

**The gate.** Each section ends with the end-to-end check: `tuner/check.rs` times the workloads of
that section and of every section built on it (`check_items.rs`, shared with
`benches/tuning_bias.rs`) under the values before and after, in paired rounds in one process. The
section is dropped when the mean is slower by more than the level's allowance with a 95% interval
that excludes 1, or when an exact output differs. A section whose values didn't change isn't timed.
A single workload more than 2% slower is listed and never drops anything: **read that list**, as a
regression concentrated in a few workloads passes on the mean. The gate's "before" is a tune of the
same design, so it can't see a loss against the previous design; only an A/B with the previous tree
can, read item by item.

**Machine conditions.** Every measurement runs warm, and no equation has a cache term. A tune needs
the machine at one steady speed. The "samples" line counts sweep probes that never settled under the
level's spread bound (it sits near its 5% warning at the thorough level even on a steady machine);
the "fit probes" line reports the fits' pass difference and warns above 5%. When several unrelated
fits fail at once, suspect the machine before the forms. There is no steadiness preflight and no
kernel thermometer, by decision.

### The NTT's tuning

The NTT is the `bigbits-ntt` crate, and its performance is not BigBits' knobs but a value of
the crate's, `bigbits_ntt::Tuning`, that every plan is made with (`mul.md`, "The NTT"). Section
`ntt` (since 2026-12-03, upstream of `mul`) is how the tuning system sets it. The crate has
measured presets, a row a pool width (`Tuning::preset(threads)`), and three decisions of the
user's shape the section (2026-12-03):

- **Untuned, the crate's preset runs.** `ntt.threads` is 0 by default, and then nothing else in
  the section is read: every call gets `Tuning::preset(width)` for the pool's width, as it is.
  That is what x86 and the M1 run on until a tune of the section.
- **The section holds only what a tune here can time.** Five of the crate's fields:

  | Knob | The crate's field | Valid | How it is tuned |
  |---|---|---|---|
  | `threads` | none: the pool's width the values were swept at | any (0: untuned) | recorded by the tuner |
  | `load_top_from` | `load_top_from` | ≥ 2 | `param_sweep` on one thread (the pool's floor out of reach), over every load |
  | `pool_from` | `pool_from` | any | `roof_sweep_whole` over the loads' works: each load with the floor just past its work against the floor at it, in two readings (below) |
  | `split_from` | `split_from` | any | `param_sweep` over the loads at or past the floor just kept |
  | `cut_light_least`, `cut_light_count` | `cut_light` (`Cut`) | ≥ 1 | the same |

  The valid ranges are the crate's own clamps, so every valid value reaches its field as it is
  (`test_ntt_knob_ranges_are_the_crates_clamps`). A knob is a number where the crate's field
  is an `Option`: the section always passes `Some`, and a floor nothing reaches is a large
  value. The other eleven stay the preset's, each for its reason: `pool_from64`, `wide`,
  `trip`, `turn64` and `leaf_roots64` act at the 60-bit primes or the tier boundary, past
  what a tune can time (millions of limbs); no plan reads `line`; the five `device_*` are the
  GPU's, which BigBits does not build. `test_ntt_knobs_cover_the_crates_fields` holds the two
  lists to `Tuning::NAMES`: a field the crate adds fails it until someone says which it is.
- **The crate's presets are a row a width, and a knob is one value**, so the section records
  the width it was tuned at. At run time (`utils::NttKnobs::at`): on a pool of that width the
  four pool fields are the section's; at another width the crate's row for that width stands
  (a file tuned on 8 threads says nothing of 12); `load_top_from`, which no width changes, is
  the section's on any; a pool of one thread is the crate's one-thread row, which has no
  floor. `Kind::Sweep`, `Threads::Pool` (but `load_top_from`, one thread's).
- **A static call is one thread's, always** (`utils::ntt_tuning_static`, `NttKnobs::at(1)`): the
  crate's one-thread row under the section's `load_top_from`. It never asks rayon its width,
  and a tuning handed to a static `*_at` entry has its pool floors and its device taken off
  (`utils::ntt_off_pool`). The section's pool sweeps time dynamic loads alone.

**Staying off the pool.** Asking rayon its width starts the pool, so `utils::ntt_tuning` does
not ask for a call no floor could take there: one of at most `NttKnobs::calm` coefficients,
whose work by the crate's lines is under the least floor of any preset row (a `const` scan of
`Tuning::preset(2..=1024)`) and under the section's own where it is tuned. That call gets one
thread's tuning. `test_ntt_calm_calls_reach_no_pool_floor` holds the bound to the crate's
plans. The batch dispatcher's NTT pool flag (`BatchKnobs::par`) is the same number.

**The tuner** (`sections/ntt.rs`) starts from the crate's row for the tune's pool, kept as the
section's values with that as their evidence, so what no sweep runs for (a pool of one thread,
a floor no load reached) stays the crate's. Its loads are the NTT entries every caller reaches
(rule 7), at lengths from 96 to 16,384 limbs: products, squares, middle products and batches
of a², a b, b², dynamic and static (N = 8192, where the static entry takes them). A load's
size is its work as the crate counts it against `pool_from` (three times a product's plan's
points, twice a square's, one transform's of a spectrum), read from the crate's public
lengths; loads of one work are one size of a sweep, timed together.

**The pool's floor is no least-loss cut.** A call near the floor gains from the pool while its
threads are awake and loses when they have gone to sleep, which they do within a few dozen
microseconds of the caller doing something else, and a caller is in either. The crate settles
its own floor on the worse of two readings for that reason (its `examples/tune.rs`), and so
does this section: each size is timed with its calls back to back and with 200 µs of the
caller's own work (a spin, taken off the reading again) before each, and the floor is the
least value from which the pooled side is never slower than the other by more than the tie
band in either, on the least of two measurements (`sweep::roof_sweep_whole`). The first form
of the sweep (2026-12-03, a least-loss cut on back-to-back calls) put the floor at 30,721
points on a 12-thread i7 where products of 1,500 limbs (46,080) then read 1.34 and 1.26 times
slower in the gate; the two readings put it at 46,081, past them
(`tuning_implementation.md`, "The NTT crate's second API"). How the pool cuts what reaches
it (`split_from`, `cut_light`) is swept back to back only, where the crate takes `cut_light`
on the worse of the two readings as well: not built here.

The section ends in the gate, whose
`ntt` item section is the entries alone (`ntt_entry_dyn`, `ntt_entry_static<8192>`,
`ntt_sqr_entry_dyn`, `ntt_mid_mul_dyn`, `ntt_batch_mul_dyn`), and every other item section is
downstream of it.

**What it replaced.** `mul.ntt_par_conv`, `mul.ntt_par`, `mul.ntt_par_radix3` and
`mul.ntt_par_radix5`, the first NTT's four pool gates, and their sweep in `sections/mul.rs`
(`mul` version 20). The M1 preset's `[mul]` was moved by hand, values kept, with every
recorded `mul:` hash; it has no `[ntt]` and so runs the crate's M1 rows
(`tuning_implementation.md`, "The NTT crate's second API").

### Levels

| | quick | normal | thorough |
|---|---:|---:|---:|
| Tie band ε (`Level::eps`) | 3% | 1% | 0.5% |
| Sweep sample spread, IQR/median (`Level::spread`) | 6% | 4% | 2% |
| Gate allowance (`Level::gate`) | 3% | 2% | 1% |
| Fit shapes (`Level::fit_shapes`) | 1× | 2× | 4× |

A full thorough tune of the M1 takes about 36 minutes.

### The tuner's code

- A section's tuner is a `sections::SectionTuner`: its first phase, its tables as (knob key,
  measurement), its second phase. The tune loop names no section, so a section that gains a table
  or a second phase is a line of `sections::SECTIONS`.
- Every fit is made by `fit::fit_named`; its worst shape is `Fit::worst`.
- `tables::measure(level, spec, eps)` builds any table from a `Spec`; `tables::pick_at` is a row's
  pick at a size.
- A harness's time comes off a probe's through `measure::less_harness`; a developer's TSV is written
  by `measure::dump`.
- A dispatch network is trained by `net::Mlp::train` on `net::Samples` (inputs, soft labels, what
  can run), always from a seed: the same samples give the same weights. `net::council` is eight
  from eight seeds, `net::split` where they pick differently, `net::copy` one network trained
  toward their vote, and `Mlp::weights` the layout the run-time network reads
  (`utils::net::pick`; the inputs' scaling folded into the first layer). A section's network is
  a `Kind::Net` knob, written by its second phase with its verdict as evidence
  (`series::tune_late`, `series_net::report`). An input that does not vary over the samples gets zero
  weights (`Mlp::flat`). `examples/nn_check.rs` holds the trainer to the exploration's Python.
- Division's probes are built by `numerator`, `placed_divisor` and `copy_probe`: keep each site's
  order of allocation, as division's timings follow where its buffers lie.
- The gate's item sections are `check::ITEM_SECTIONS`.
- **Comments in `src/tuning` are terse on purpose**: what a thing is and the one reason that would
  stop a wrong change. History, quotes and past runs' numbers belong in the docs.
- Left on purpose: the schema's unread fields (`Knob::threads`, `search`, `Kind::Model`'s `work`,
  step functions), the `KEPT` thread-locals between a section's two phases, `check::exact` by item
  name, a fit's REJECTED/NOISY counted from its evidence's text.

**Section `fft` (`sections/fft.rs`, `utils::FftKnobs`)** tunes `bigbits_fft::Tuning`'s five
multithreading knobs (`par_fft_grain`, `par_fft_from`, `par_pair_from`, `par_linear_from`,
`par_chunk_from`) through BigBits' dynamic FFT entries (`fft_entry_dyn`, `fft_sqr_entry_dyn`,
`fft_mid_mul_dyn`, `fft_sqr_mod_bnm1_dyn`, `fft_batch_mul`) with both back-to-back and pool-asleep
(`200 us`) roof sweeps, stamping `fft.enabled = true`. Untuned (`fft.enabled = false`), BigBits
uses `bigbits_fft::Tuning::preset(pool_width())` directly. Static entries always run `FFT_ONE`.

**Section `ntt` v2 (`sections/ntt.rs`, `utils::NttKnobs`)** tunes `bigbits_ntt::Tuning`'s CPU
knobs (`load_top_from`, `pool_from`, `pool_from64`, `split_from`, `cut_light_*`, `chunk_from`,
`wide`, `trip`) and, when built with `--features gpu` (`cargo tune-gpu`), sweeps the 5 GPU knobs
(`device_from`, `device_group`, `device_wide`, `device_native64`, `device_spec_from`) on
workloads that exercise `Product`, `SpectrumPlan::gpu32`/`gpu64`, and `Convolution::gpu32`/`gpu64`.

### Section dependencies and order

```
base, fft, ntt ─► mul ─► mul_pick, mul_static_pick, mid_pick, mid_static_pick, bnm1_pick
                   ├─► batch ─► batch_pick, batch_static_pick
                   ├─► div ─► div_pick, bz_top_pick ─► sqrt ───────────┐
                   │                                                    ▼
                   └─► bin_split ─► rect_len ─► series ─► consts ─► exp, ln
                                      sqrt, div, mul ─► agm ─► ln
                                      batch, mul ──────► theta ─► ln
```

The tuner runs all 23 registered sections in dependency order: `base` (x86 only), `fft`, `ntt`,
`mul`, `mul_pick`, `mul_static_pick`, `mid_pick`, `mid_static_pick`, `bnm1_pick`, `batch`,
`batch_pick`, `batch_static_pick`, `div`, `div_pick`, `bz_top_pick`, `sqrt`, `bin_split`,
`rect_len`, `series`, `theta`, `agm`, `exp`, `ln`. (`consts` has no tuner.) `fft` and `ntt` come
before `mul` so every multiplication-stack cutoff and pick network sees the tuned transform crates.
lengths. `consts` has no tuner (its gates stay at their defaults). A section's fits read the
equations of the sections above it (division's on mul's), so tune upstream first and retune
downstream after an upstream change; the upstream hash records which values a section saw.
`batch` is upstream of `bin_split`, `series`, `consts`, `exp` and `ln` since 2026-11-17, when
those merges began to ask it for shared transforms, and of `theta` since 2026-11-20, whose
in-order path runs a level a batch. Its own fits and sweeps take its callers' batches beside
its synthetic family (`sections/batch.rs`, `CALLERS`: a BBP and a Hyper merge with P fused,
ln's chain pair, the AGM's first step, a round of rect's powers, a group of a theta level,
each with its kernel's own forms, counts and windows, and in a fit only where its caller
hands it over), and the same batches are gate items.

### Validation

1. **Random-knob correctness** (`cargo test --lib --features tune`). `random_knobs` re-runs the
   test binary on `random_knobs_child` in its own process (invariant 5). The child tries the
   defaults, everything low, everything high, everything at its maximum, each knob alone at each
   extreme, and random vectors, and runs every section's `random_knob_check` against the suite's
   oracles. A failure prints the vector; `BIGBITS_KNOB_VECTOR='path=value;…'` replays it
   (`BIGBITS_KNOB_SEED`, `BIGBITS_KNOB_VECTORS`). This is invariant 1 as a test: run it after any
   change to a dispatcher. It has found real bugs (a cancelling parabola in `is_school_at`, a block
   length of 0, an overflowing gate, debug stacks too small) and set the minimums: every sqrt cutoff
   ≥ 3, `mul.karatsuba` ≥ 3, `mul.karatsuba_sqr` ≥ 5, `div.bz` ≥ 3.
2. **Bias and identity checks** (`benches/tuning_bias.rs`): public entries timed in a normal build
   and a tune build (a knob read somewhere hot shows as bias; hoist it, invariant 7), and output
   hashes against a baseline build. `<exe> --hash [--section S] | --compare A B [--procs 6]`.
   Sections: `mul div sqrt series consts trans divgrid`. To compare with an older tree, copy the
   bench and `check_items.rs` into a worktree of it.
3. **Defaults.** On this Mac every test resolves the M1 preset, which hides a test that depends on
   tuned values. `cargo test --target x86_64-apple-darwin --lib` (and with `--features tune`) runs
   under the schema's defaults through Rosetta; it also compiles the x86-only code. Timings there
   mean nothing.

## Fixed constants

Never knobs (invariant 3). A tuning file can't reach them.

| Constant | Why it is fixed |
|---|---|
| `FFT_VERIFICATION`, `FFT_MID_16BIT_CUTOFF` (10,642), `FFT_BNM1_16BIT_CUTOFF` (14,336) | Compile-time verification policy (`fft-verify-{40..200}`, default `Exact`) and `bigbits_fft::limb::SpectrumPlan` checked soundness limits; past them dispatch takes the NTT |
| `fft_batch_sound` (`bigbits_fft::limb::SpectrumPlan::is_sound`) | Soundness of a batch on shared FFT transforms |
| `NTT_COEF_ROOM`, `NTT_BATCH_MAX_SIZE` (`SpectrumPlan::MAX_SIGNED_BITS32`, `MAX_LEN64`) | Soundness of a batch on shared NTTs, directly from `bigbits-ntt`'s exported constants |
| `THETA_STATIC_SLOTS`, `RECT_MAX_M`, `GROUP_MAX`, `THETA_MAX_TERMS`, `MAX_VALUES` | Capacities: array lengths and compile-time asserts |
| `HI_MUL_GUARD_LIMBS`, `EXP_RED_GUARD_BITS` and the guard limbs throughout; `AGM_TAIL` | Accuracy |

Fixed per architecture, checked by validation runs:

- **`FFT_ODD_COST`** (beside `FFT_ODD_PARTS` in `mul.rs`): the FFT's per-point cost for each odd
  part, relative to a power of two. AArch64: the NEON medians (1.00, 1.00, 1.21, 1.18, 1.21 for
  o = 1, 3, 5, 7, 9). x86-64: unmeasured, 1.0; measure it with `benches/probes/fft_sizes.rs`
  (`sizes` mode) before the x86 preset. Changing it changes what `mul.fft_scale` means, so it bumps
  mul's version.
- **`FFT_ODD_PARTS`** feeds const-evaluated sizes and the fold primes: it changes only with a
  soundness review.
- The FFT limits and fold trigger were validated on NEON only; each target needs its own run.

## Adding or changing a knob

1. **Declare** it in `schema.rs` with `old`, a default, valid and search ranges, kind, threads,
   arch and a `doc` that says what it decides. Work out the valid range from the code; where unsure,
   keep it wide and let the random-knob test narrow it.
2. **Read it** through its accessor, once per call where hot (invariant 7), behind a pure predicate
   if it chooses an algorithm (invariant 6).
3. **Tune it** in `tuner/sections/<name>.rs`: a sweep for one input; for a dispatcher over several,
   an equation next to the algorithm, a fit, and, if the decision is dear at small sizes, a table
   registered in `sections::SECTIONS` and `dispatch::TABLES`.
4. **Bump** the section's version (invariant 10).
5. **Test**: `cargo test --lib`, `cargo test --lib --features tune`, and the Rosetta run under
   defaults. Add the knob's shapes to the section's `random_knob_check`.
6. **Retune** the section and everything downstream of it, on the user's word, and compare end to
   end with the tree before (`tuning_bias --compare`).
7. **Update every reference**: CLAUDE.md, these docs, comments.

## Phases

| Phase | Contents | Status |
|---|---|---|
| 0 | Dependency hygiene: criterion and rand to dev-dependencies, no empty `main`, hidden constants surfaced | landed 2026-11-08 |
| 1 | Schema, accessors, the `tune` feature, the random-knob test; every section migrated, values unchanged, bit-identical to `faa9971` | landed 2026-11-09 |
| 2 | The tuner, fitted-equation dispatch, measured tables, presets | done on the M1; x86 to run |
| 3 | `cargo-bigbits` driver, `init`/`status` for dependents, user documentation | landed 2026-12-15 |
| 4 | Optional runtime loading; sections for the number types | as needed |

### Phase 3: the user-facing system (`src/bin/cargo-bigbits.rs`)

```
cargo add big_bits                 # the target's preset (or the defaults) apply
cargo install big_bits             # once per machine: the `cargo-bigbits` binary
cargo bigbits tune                 # on the machine that will do the real run
cargo bigbits init                 # adds BIGBITS_TUNING to .cargo/config.toml
cargo build --release              # big_bits rebuilds with the tuned values
```

- **One package, two entry points.** The library, and `[[bin]] cargo-bigbits`
  (`src/bin/cargo-bigbits.rs`). Cargo never builds a dependency's binaries, so library users never
  compile the driver. The binary uses only `std` (a package's dependencies are shared by its
  library and binaries), has no `required-features`, and measures nothing.
- **The driver builds a harness against the project's own `big_bits`**: `cargo metadata
  --format-version 1` locates the project's `workspace_root`, `target_directory`, exact `big_bits`
  checkout (`manifest_path`), its resolved `gpu` and `fft-verify-*` features, and any local
  `[patch]` on `bigbits-fft`/`bigbits-ntt`. A harness crate under `<target dir>/bigbits-tune/`
  depends on that exact `big_bits` with `features = ["tune", ...]` (forwarding the project's `gpu`
  and `fft-verify-*` features unless overridden via `--gpu`, `--no-gpu`, `--fft-verify <tier>`, or
  `--features`), an empty `[workspace]`, the project's `[profile.release]` (including subsections
  and custom inherited base profiles) and `Cargo.lock`, and `fn main() { big_bits::tuning::cli() }`.
  It builds into `<target dir>/bigbits-tune/target` and runs from `<workspace_root>` so the
  project's `rustflags` and `.cargo/config.toml` apply. The only contract between driver and
  library is "`big_bits::tuning::cli()` exists and takes argv".
- **Cross-compilation and accidental `tune` guards.** Timing commands refuse to run when the
  effective target (`--target`, `CARGO_BUILD_TARGET`, or `.cargo/config.toml` `[build] target`)
  differs from `rustc -vV`'s host triple unless `--allow-cross` is passed. `build.rs` warns when
  `tune` is enabled on `big_bits` as a dependency without `BIGBITS_TUNE_HARNESS=1`
  (this checkout's `.cargo/config.toml`, excluded from packages, sets `BIGBITS_DEV_CHECKOUT=1`),
  since Cargo unifies features across the dependency graph.
  `--write-preset` is refused outside BigBits' own checkout.
- **`init` and missing-file handling.** `cargo bigbits init [--file FILE]` idempotently writes
  `BIGBITS_TUNING = { value = "bigbits-tuning.toml", relative = true }` under `[env]` in
  `.cargo/config.toml` (preserving comments and existing sections, and refusing to overwrite an
  existing `BIGBITS_TUNING` unless `--file` is explicit). When `tune` runs before `init`, it
  defaults `--out` to `<workspace_root>/bigbits-tuning.toml` and reminds the user to run
  `cargo bigbits init`. In `build.rs`, a missing `bigbits-tuning.toml` (like `presets/local.toml`)
  falls back silently to the target preset or defaults with no warning, and `cargo bigbits tune`
  runs `cargo clean -p big_bits` if it newly created a configured tuning file so the next build
  picks it up immediately. Bundled presets are loaded from `env!("CARGO_MANIFEST_DIR")/presets/`.
- **Publishing checklist (verified):** `tune` not a default feature; no `[build-dependencies]`;
  `presets/`, `src/tuning/`, `build/`, and `src/bin/cargo-bigbits.rs` included (`Cargo.toml`
  `exclude` strips checkout clutter); `cargo-bigbits` builds with `--no-default-features` using
  only `std`; `[package.metadata.docs.rs]` builds cleanly with no tuning file.

### Phase 4

- **`runtime-tuning`**, for one binary shipped to many machines: accessors read a
  `OnceLock<Params>` filled at startup, falling back to the resolved values (FFTW's wisdom).
- **Sections for the number types**: radix conversion cutoffs, a float type's precision policy.

## Decided

0. **What Phase 1 added (2026-11-09):** `resolve.rs`; the `resolved::` constants; `apply`/`spec`;
   the random-knob test in its own process; `benches/tuning_bias.rs`; `knob_generic!`; knob bundles
   only where a predicate needed explicit values.
1. **FFT odd-part factors (2026-11-08):** hard-coded per architecture, not measured knobs.
2. **Thread counts (2026-11-08, revised 2026-11-11):** nothing is stored per thread count. A
   thread-dependent decision is a serial/parallel pair of plain knobs.
3. **Unequal cores:** not modelled. 4. **Cache levels:** not modelled.
5. **Two-dimensional boundaries (2026-11-08, revised 2026-11-12):** large inputs compare equations
   at run time; tables only where that costs more than 5% of the call, and measured.
6. **Phase timing (2026-11-08):** Phases 0–2 in one pass; code outside `src/utils` may break, and
   comparisons with the old harnesses run in a worktree at `faa9971`.
7. **Fitted forms for mid-range composites (2026-11-09):** superseded by 8.
8. **Sweeps for one input, fitted equations for several (2026-11-10).** One-input decisions are
   sweeps; multi-input dispatchers compare runtime equations whose constants are fitted to each
   algorithm's own measurements; nothing is derived purely from other algorithms' models; the fits
   use a library (`nalgebra`) under the `tune` feature. This replaced the plan's first method
   (measure base units and leaf kernels, derive everything else), which failed its end-to-end
   checks.
9. **Any checkout can tune itself (2026-11-10):** the machine's file is a third layer in `build.rs`
   now; every tune ends each section with the gate; a rejected fit is still written, marked.
10. **Tables are measured, under one rule (2026-11-12);** a fit takes the shapes its equation is
    read for.
11. **Rules 1 to 4 for networks (2026-12-01):** a dispatcher on a network is tuned, accepted and
    rejected as `CLAUDE.md` states beside the rules for equations (`nn_dispatch.md`, "Rules 1 to
    4 for networks"); a council's stop is 3%, 2% or 1% by level.

## Open questions

- **How finely presets are keyed.** `build.rs` sees the architecture and OS, not the CPU model.
  Decide once a third machine has measured.
- **`FFT_RESIDUE_CHECK` as a cargo feature.**
- **The x86 preset**, and `FFT_ODD_COST` for x86-64.

## Precedents

- **GMP:** `tune/tuneup` measures crossovers into `gmp-mparam.h`, one file per CPU family chosen at
  configure time. Presets and build-time resolution follow that model.
- **FFTW:** wisdom saved to a file and loaded at run time. Phase 4 follows it.
- **ATLAS:** tuned during installation, and builds took very long. That is why tuning here is an
  explicit, modular step, never part of the build.
