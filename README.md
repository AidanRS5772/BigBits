# BigBits

> [!WARNING]
> **BigBits is under active development and is not production-ready.**
> The crate is pre-1.0 (`v0.1.0`) and is not published on crates.io. Its public API is unstable and may change without notice. Some number types are still being built. Please don't depend on it for production work yet.

BigBits is a high-performance arbitrary-precision arithmetic library for Rust. It aims to match or beat established big-number libraries by combining two things. The first is hand-written inline assembly for **x86-64** and **AArch64**. The second is adaptive algorithm selection, where every cutoff comes from benchmarks. You can keep numbers on the heap (dynamically sized) or on the stack (fixed size, no allocation).

## Goals

- **Speed.** Use the fastest known algorithm for each operand size and shape, with architecture-specific assembly in the hot inner loops.
- **Choice of memory model.** Every core operation has a *dynamic* path (heap `Vec<u64>` with pooled scratch space) and a *static* path (buffers of at most N limbs on the stack, no heap allocation).
- **`no_std`.** The static path is the crate without its `std` feature: `core` only, one thread, no allocator ([Without `std`](#without-std)).
- **Ergonomics.** Number types that work with Rust's standard operators and conversions, while still giving access to the low-level buffer routines.
- **Correctness.** A broad test suite, differential testing against reference models, and exhaustive checks at tricky algorithm boundaries.
- **Cutoffs from data.** Algorithm switch points are measured per machine by the built-in tuner (`cargo tune`), not hand-set. The reference for each area is in [`docs/`](docs/).

## Features

### Number types

| Type | Description | Status |
| --- | --- | --- |
| `UBitInt` | Unsigned arbitrary-precision integer (heap) | Available |
| `BitInt` | Signed arbitrary-precision integer (heap) | Available |
| `UBitIntStatic<N>` | Fixed-width unsigned integer (stack, `N` limbs) | Available |
| `BitIntStatic<N>` | Fixed-width signed integer (stack, `N` limbs) | Available |
| `BitFloat` | Arbitrary-precision floating point | In progress |
| `BitFloatStatic<N>` | Fixed-precision floating point | In progress |
| `BitFrac` | Arbitrary-precision rational numbers | In progress |

The shared traits live in `src/bit_nums/traits.rs`. They include `Sqr`, `DivRem`, `PowI`, `LogI`, `Abs` and `Rounding`.

### Multiplication

Multi-input and thread-dependent dispatchers pick among algorithms using small neural networks (pure `core`, running identically in both `std` and `no_std`):

1. **Single- and two-limb products** use 64×64→128-bit assembly primitives.
2. **Schoolbook** multiplication uses an assembly inner loop.
3. **Karatsuba** is recursive, halving the long side of unbalanced operands until they balance.
4. **Toom-3** bridges Karatsuba and transforms for both products and squares.
5. **FFT** uses [`bigbits-fft`](https://github.com/AidanRS5772/bigbits-fft) in both dynamic (`std`) and static (`no_std`) paths, with compile-time verification policy (`Verification::Exact` by default, or opt-in `fft-verify-{40,80,120,160,200}`) and transparent NTT fallback on verification failure.
6. **NTT** uses [`bigbits-ntt`](https://github.com/AidanRS5772/bigbits-ntt): transforms modulo five or six primes under 2^30 in SIMD lanes, and three primes under 2^60 past their reach, recombined with CRT. On the dynamic path large transforms run in parallel with Rayon, and opt-in GPU acceleration (`--features gpu`) accelerates large `Product`, `SpectrumPlan`, and cyclic `Convolution` calls via WebGPU with silent CPU fallback.

Squaring, high products, middle products (driving Newton–Raphson refinement), cyclic squares mod B^m − 1, and batched quadratic forms are all supported.

### Build-time feature flags

- `std` *(default)* — dynamic entries (`*_dyn`), `UBitInt`/`BitInt`, Rayon parallelism, and cached transform plans. Disable with `default-features = false` for `#![no_std]`.
- `gpu` *(off by default; implies `std`)* — enables WebGPU (`wgpu`) acceleration in `bigbits-ntt` for large products, middle products, cyclic squares, and batches, silently falling back to CPU when no adapter is available.
- `fft-verify-40`, `fft-verify-80`, `fft-verify-120`, `fft-verify-160`, `fft-verify-200` *(all off by default = `Exact`; works in both `std` and `no_std`)* — extends `bigbits-fft` product reach past its formal proof ceiling using probabilistic prime verification at the chosen security level (under Cargo feature unification, the strongest enabled tier wins).

### Division

- **Knuth** long division for small operands.
- **Burnikel–Ziegler** recursive division for medium operands.
- **Newton–Raphson** reciprocal-based division for large operands. If it can't produce a result, it falls back to Burnikel–Ziegler.
- The available operations are quotient-only, quotient with remainder, high-quotient windows (only the top limbs of the quotient) and reciprocal approximation. Each has a dynamic and a static entry point.

### Square root

- **Binomial** square root and **Zimmermann** (Karatsuba) square root.
- Three output modes: root with remainder, root only, and approximate root. Each has dynamic and static variants.

### Infrastructure

- `DynScratch` is a thread-local, RAII-managed scratch-buffer pool. It reuses allocations across recursive calls.
- `StaticScratch<N, K, E>` is the static path's scratch: K·N + E uninitialised limbs in the caller's stack frame, so a call pays for the limbs it uses and not for N.
- Twiddle factors are computed at runtime: cached by the process for dynamic NTTs, built in stack scratch for each static one.

### Threads

Large dynamic operations run in parallel on [rayon](https://crates.io/crates/rayon)'s global thread pool, on every CPU by default. Static operations run on the thread that calls them and never touch the pool. Choose once, at startup, from the thread that will call the library:

```rust
big_bits::utils::set_threads(1).unwrap(); // single-threaded: nothing is spawned
big_bits::utils::set_threads(0).unwrap(); // every CPU (or RAYON_NUM_THREADS)
```

The call also makes the calling thread one of the pool's, so a parallel section starts where it is called, not on another thread while the caller waits. Without it the library still uses rayon's pool as rayon starts it.

### Without `std`

```toml
[dependencies]
big_bits = { git = "https://github.com/AidanRS5772/BigBits", default-features = false }
```

With `default-features = false` the crate is `#![no_std]`. It is the static path alone: every `*_static` routine in `utils` (including static `bigbits-fft`, static `bigbits-ntt`, and static NN dispatchers), `UBitIntStatic<N>`, and `BitIntStatic<N>`. It uses `core` only, has no allocator and no threads, and its only dependencies are `bigbits-fft` and `bigbits-ntt` built the same way. The dynamic path (`*_dyn`, `UBitInt`, `BitInt`, `set_threads`, `gpu`, the tuner) needs the `std` feature. `fft-verify-{40..200}` work in both `std` and `no_std`.

- **The same results.** Static code is the same code in both builds, so a build without `std` returns the same limbs as one with it. `scripts/no_std.sh` builds the crate without `std` and runs `tests/no_std.rs` against both builds.
- **The stack is yours to size.** A static routine's whole working memory is on the stack it is called on. Products, quotients and roots take up to about 30 N limbs of it, a series up to about 95 N, and `exp` and `ln` 80 N to 120 N, roughly a kilobyte for each limb of N (0.7 MB at N = 1100, 7 MB at N = 8192, in a release build; a debug build takes two to three times as much). [`docs/scratch.md`](docs/scratch.md) has the table.
- **Instruction sets.** On AArch64 the kernels use NEON, which every target has. On x86-64 the schoolbook kernels need SSE2 (a `compile_error!` says so on a target that turns it off: add `-C target-feature=+sse2`), and use BMI2 and ADX where the CPU has them, which the crate asks the CPU once (CPUID). Building with `-C target-cpu=native`, or `-C target-feature=+bmi2,+adx`, fixes that choice at compile time. The NTT's lanes (AVX2 or AVX-512) are found the same way, or fixed with `-C target-feature=+avx2`.
- **Tuning.** A build without `std` uses the same resolved values (defaults, preset, local file): the build script reads them on the host. The tuner itself needs `std`.
- Not yet built for a target with no operating system (`x86_64-unknown-none`, `aarch64-unknown-none`).

## Project layout

```
src/utils/      Raw limb-buffer arithmetic (mul, div, sqrt, series, exp/ln, constants)
src/tuning/     Performance knobs and the tuner (`cargo tune`)
presets/        Tuned values per target
src/bit_nums/   Ergonomic number types built on utils
src/tests/      Test suite
tests/          Tests that need a process of their own, and the `no_std` suite
benches/        Criterion benchmarks and profiling harnesses
docs/           The reference for each area, and the tuning system's design
```

## Building and testing

```bash
cargo build
cargo test --lib

# The static path without `std`: the build, its dependencies, and its tests on both builds
scripts/no_std.sh

# Benchmarks (needs the internal `_bench_internals` feature)
cargo bench-utils
```

## Tuning this machine

The crossovers between algorithms (schoolbook, Karatsuba, Toom-3, FFT, NTT; Knuth, Burnikel-Ziegler,
Newton-Raphson; and so on) depend on the CPU (and GPU, if enabled). A build uses, in order: schema
defaults, the preset checked in for its target if there is one (`presets/<arch>-<os>.toml`, else
`presets/<arch>.toml`), and this machine's own measurements if it has taken them.

### From a dependent project (`cargo bigbits`)

Install the `cargo-bigbits` driver once per machine (uses only `std` and requires no extra
dependencies), then run it from your project directory:

```bash
cargo install --git https://github.com/AidanRS5772/BigBits --bin cargo-bigbits
cargo bigbits tune                 # measures your machine using your project's big_bits, features, and [profile.release]
cargo bigbits init                 # writes BIGBITS_TUNING = { value = "bigbits-tuning.toml", relative = true } to .cargo/config.toml
cargo build --release              # big_bits rebuilds with your machine's tuned values
cargo bigbits status               # shows resolved layers, active features, and which file supplies each section
```

`cargo bigbits` automatically detects your project's `big_bits` dependency, forwards its enabled
`gpu` and `fft-verify-*` features (overridable with `--gpu`, `--no-gpu`, `--fft-verify <tier>`),
refuses cross-target tuning unless `--allow-cross` is passed, and builds a temporary harness in
`target/bigbits-tune/`. Consider adding `bigbits-tuning.toml` to `.gitignore`: machines that have
not tuned yet build cleanly against the target preset or defaults with no warning.

### Inside a checkout of this repository (`cargo tune`)

```bash
cargo tune tune                    # tune all sections (use --level quick|normal|thorough)
cargo tune-gpu tune                # tune with GPU NTT enabled (`tune,gpu`)
cargo build --release              # now built with this machine's values
cargo tune status                  # which file supplies each section
```

In a checkout, `cargo tune` writes `presets/local.toml`, which git ignores and `.cargo/config.toml`
picks up automatically; delete it to return to the preset. Run on mains power with nothing else
busy: every section finishes with an end-to-end check against the values the build had before, and
a section whose workloads come out slower on average (by more than 3% quick / 2% normal / 1%
thorough) is dropped. `cargo tune check` / `cargo bigbits check` repeats that comparison at any
time. See [`docs/tuning_system.md`](docs/tuning_system.md) for the full design.

## Trying it out

BigBits isn't on crates.io yet. To experiment with it, add it as a git dependency:

```toml
[dependencies]
big_bits = { git = "https://github.com/AidanRS5772/BigBits" }
```

Expect breaking changes between commits until the API is stabilized.

## Roadmap

- [ ] Finish `BitFloat`, `BitFloatStatic<N>` and `BitFrac` and include them in the crate
- [ ] Stabilize and document the public API
- [ ] Keep re-tuning algorithm cutoffs across more hardware
- [ ] Add usage examples and API documentation
- [ ] Publish to crates.io

---

**BigBits is still under development.** Feedback, bug reports and issues are welcome.
