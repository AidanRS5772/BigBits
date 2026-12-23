# Native x86-64 Handoff Runbook (`audit-impl`)

> **Scope**: Self-contained, copy-paste-executable validation, per-optimization benchmarking,
> real-hardware AVX2 FFT soundness verification, and thorough tuning runbook for bringing
> `audit-impl` from Apple M1 (AArch64) to native x86-64 silicon (e.g. Intel Core i7-8750H or newer
> BMI2 + ADX + AVX2 + FMA hardware, plus SSE2 / non-ADX baseline checks).
>
> **Done on the i7-8750H, 2026-12-22.** Of the 14 commits below 12 are kept whole and 2 in part
> (Section 1.1), the preset is `presets/x86_64.toml`, and `docs/tuning_implementation.md`, "The x86
> preset", is the record. The rest of this file is kept as the runbook for a next x86 machine.
>
> **Status at handoff (2026-12-21)**:
> - **Base (`master`)**: `2f859fa`
> - **Wave 4C (`audit-impl`)**: `893a8af` *(Wave 4D documentation commits follow immediately on `audit-impl`; run `git rev-parse --short HEAD` to note the final branch tip).*
> - **Apple M1 verification complete**: Waves 1–4C achieved **−8.13% pooled (`0.9187×`) / −8.03% 1-thread (`0.9197×`)** end-to-end across all 300 `tuning_bias` workloads against `2f859fa` (`cargo tune check`: `0.8613 [0.8581, 0.8644]` vs defaults), with 0 exact hash mismatches, Miri clean on `StaticScratch`/`DynScratch`/`SlotPool`/`StaticPQ`, `#![no_std]` clean, and `wasm32-wasip1` portable fallbacks clean.
> - **What was verified for x86-64 on M1**: All 14 x86-64-specific or x86-sensitive commits passed `cargo test --target x86_64-apple-darwin --lib` under both baseline Rosetta and `ROSETTA_ADVERTISE_AVX=1`, instruction-level Python emulation (for ADX paths Rosetta does not advertise), and `--emit=asm` register-allocation audits. **None of these 14 commits have been timed on native x86-64 silicon yet, real-hardware AVX2 FFT soundness remains unmeasured, and `presets/x86_64.toml` has not yet been generated.**

---

## 1. Exact Commit & Baseline Inventory

| Reference | Commit | Notes |
|---|---|---|
| Base (`master`) | `2f859fa` | Pre-audit baseline (untouched); reference for Grand End-to-End `tuning_bias --compare` |
| Wave 4C (`audit-impl`) | `893a8af` | Complete code + Wave 4C M1 thorough retune (`presets/aarch64.toml` + refreshed `*_net.in`); Wave 4D doc commits follow immediately on `audit-impl` |

### All 14 x86-64-Specific or x86-Sensitive Optimization Commits

Listed in chronological order on `audit-impl` (every SHA and parent SHA verified against `git log`):

| # | OPT ID | Commit | Parent | Files & Key Symbols | Summary & M1 / Rosetta Verification Notes |
|---:|---|---|---|---|---|
| 1 | `OPT-UTILS-04` | `aa8178a` | `9c23176` | `src/utils/utils.rs` (`aors_buf`, `aors_mul`, `double_add_sqr_diag`) | `add_buf`/`sub_buf` `rhs_len == 1` fast path (avoids `#[inline(never)]` x86 asm calls), `add_mul`/`sub_mul` `d = 0/1` fast paths, simplified `double_add_sqr_diag` single-overflow carry. Already won **−10.40% geomean** on M1 (`d0` −38.6%..−92.4%, `d1` −19.6%..−27.1%). |
| 2 | `OPT-UTILS-06` | `d35d63f` | `bdf7b59` | `src/utils/utils.rs` (`fmath::sqrt`) | Hardware `sqrtsd` on x86-64 (`fsqrt` on AArch64) with bit-exact portable fallback. Rosetta baseline + AVX PASS, `--emit=asm` verified `sqrtsd`. Already won **−97.42% (38.7×)** on M1. |
| 3 | `OPT-UTILS-12` *(part 1 only)* | `8e80575` | `bb93842` | `src/utils/utils.rs` (`x86_base_row!`) | Simplifies x86-64 non-ADX `x86_base_row!` loop control to `shr + dec/jnz`. Rosetta baseline + AVX PASS, `--emit=asm` verified `shr+dec/jnz`. **Caveat**: part 2 (dropping `#[inline(always)]` on `add_mul_limb`/`sub_mul_limb`) was **reverted on M1** after causing +4.5%..+15.5% regressions (`lin/add/16..48`, `lin/sub/16..48`, +2.04% geomean); only part 1 is in `8e80575`. |
| 4 | `OPT-SQRT-08` *(part 2 only)* | `c7d90c9` | `8e80575` | `src/utils/utils.rs` (`adx_row8_impl!` `Adx::sub`) | 9-GPR 4-limb unrolled tail for x86-64 `Adx::sub` inside `adx_row8_impl` (targets `s_len = 5..15` and `binom_sqrt_core`). Verified via 11,440-case Python instruction emulator + Rosetta + `--emit=asm`. **Note**: part 1 (unpaired x86-64 `divq`) was excluded per plan to preserve `CLAUDE.md` cross-arch asm parity. |
| 5 | `OPT-TRANS-17` *(utils)* | `b237fe6` | `c7d90c9` | `src/utils/utils.rs` (`add_shl1_buf`, `add_shl1_asm`, `avg_buf`, `avg_asm`), `benches/schoolbook_profile.rs` | Paired x86-64 + AArch64 4-limb fused `add_shl1_buf` (`u += 2*v`, `adc`/`shld`) and `avg_buf` (`(a + b) >> 1`, `adc`/`rcr`) asm kernels. Rosetta baseline + AVX PASS, `--emit=asm` verified. Already won **−14.4%..−38.8%** (`add_shl1`) and **−37.9%..−55.0%** (`avg`) on M1. |
| 6 | `OPT-MOD-01` + `OPT-MOD-07` | `1722f69` | `64773c5` | `src/utils/mod.rs` (`net::layer`, `net::logits`, `logits_avx2_fma`, `layer2_avx2_fma`, `logits_aarch64`) | Fused ReLU SIMD layer, register-resident AArch64 NEON logits (**−12.3% geomean across all 12 nets**, −19.5% on 11/12 on M1), and 8-wide x86-64 AVX2+FMA fused ReLU 2-layer MLP `net::logits` (`vfmadd231ps`) vs baseline SSE2 across all 12 `(I, H, O)` shapes. Rosetta baseline + AVX PASS, `--emit=asm` verified. |
| 7 | `OPT-MOD-08` | `da2d236` | `23a92f1` | `src/utils/mod.rs` (`rows_dispatch!`, `raw_cpu_features`, `cpu_features`) | Keeps `Base` out-of-line (`#[inline(never)] fn base`) in runtime-dispatched x86-64 `rows_dispatch!`, dispatches directly inline to `Adx` under static `+bmi2,+adx` (no `#[target_feature]` wrapper), and avoids masking `INIT` bit in `raw_cpu_features()`. Rosetta + static `+bmi2,+adx` `--emit=asm` verified. |
| 8 | `OPT-MOD-06` | `1fd478d` | `da2d236` | `src/utils/mod.rs` (`Rows::set4`, `row4::<false>`) | Write-only portable `Rows::set4` default (`row4::<false>`) eliminating initial 4-row zero-fill on non-ADX SSE2 x86-64 (and portable/`wasm32`). |
| 9 | `OPT-MUL-02` | `5712022` | `5711819` | `src/utils/mul.rs` (`strips::define_strip_entries!`, `stream`, `unpack_right`, `pad_right`) | Replaces panel-by-panel strip copying for unbalanced `al > max_s` (`112`/`114`) with a single continuous sliding-window streaming loop across `avx2_28`/`fma48`/`neon28` (also shrinks stack frame by `2 * max_s`). Rosetta baseline + AVX PASS (252/252), `--emit=asm` verified. |
| 10 | `OPT-MUL-03` | `f9ad3b6` | `5712022` | `src/utils/mul.rs` (`mid_mul_buf_four_rows`, `mid_mul_buf_by_four_rows`) | 4-row middle multiplication using `Rows::add4` for `5 <= n <= k::base::four_row_max()` (up to `four_row_max = 96` on x86-64 ADX when strips are off). Already won **−3.2%..−9.3%** on M1 (`mid_buf/6..16`). |
| 11 | `OPT-MUL-09` | `1e4a42b` | `7bc459b` | `src/utils/mul.rs` (`avx2_28::strip_add`, `mul_col`, `mul_col_adx`, `mul_fixed_4_buf`) | 2×-unrolled `avx2_28::strip_add` (`ymm_stack = 0`, 8 `vpmuludq`), dual-accumulator 4-limb x86 `mul_col` + lowered `mul_col_adx` threshold from `>= 24` to `>= 8`, unified pure-Rust `mul_fixed_4_buf`. Rosetta baseline + AVX PASS (252/252), `--emit=asm` verified. **Partly undone 2026-12-22 after native timing on the i7: only the `strip_add` unroll is kept.** |
| 12 | `OPT-DIV-06` | `e7427e5` | `e547a2e` | `src/utils/div.rs`, `src/utils/mod.rs`, `src/utils/utils.rs` (`Rows::PREFER_COMP`, `knuth_step_regs`, `knuth_loop_rows`) | Gates Knuth complementation on `Rows::PREFER_COMP` (`Adx = true`, `Base = false`) and `q_len > 2`, keeps top `(r1, r0)` in registers across steps, skips remainder restore when `div` discards rem. Already won **+0.7%..+11.1%** on M1. |
| 13 | `OPT-DIV-09` + `OPT-DIV-10` | `1bd0ce9` | `f6302b8` | `src/utils/div.rs` (`div_3_2_limb_bmi2`, `div_prim_asm_bmi2`, `div_prim2_asm_bmi2`, `div_bmi2_available`) | x86-64 BMI2 `mulx` 1- and 2-limb division kernels (runtime `div_bmi2_available()` + static `+bmi2`), cached `cur` register in `div_prim2_asm`, and unshifted `s == 0` fast loops. Rosetta `ROSETTA_ADVERTISE_AVX=1` 100/100 live BMI2 PASS; `--emit=asm` verified zero XMM spills in `div_prim2_asm_bmi2` `s == 0`. **Partly undone 2026-12-22 after native timing on the i7: the 2-limb kernel is the one from before the commit; the 1-limb kernel and `div_3_2_limb_bmi2` are kept.** |
| 14 | `OPT-TRANS-17` *(trans wiring)* | `011e6f3` | `6e333de` | `src/utils/trans.rs` (`exp_reduced`, `agm_core`) | Wires Wave 3A fused `add_shl1_buf` into `exp_reduced` squaring and in-place `avg_asm` into `agm_core` means. Exercises x86-64 `add_shl1_buf`/`avg_buf` end-to-end. |

### 1.1 Verdicts on the i7-8750H (2026-12-22)

Each commit against its parent; a time, so lower is better.

| # | Commit | What | Measured | Verdict |
|---:|---|---|---|---|
| 1 | `aa8178a` | add/sub short paths | kernel 0.06–0.84 | keep |
| 2 | `d35d63f` | hardware `sqrtsd` | kernel 0.11 | keep |
| 3 | `8e80575` | rows without ADX | kernel 0.99, long subtractions 0.94–0.97 | keep |
| 4 | `c7d90c9` | 4-limb subtract tail | kernel 0.97 | keep |
| 5 | `b237fe6` | `avg`, `add_shl1` | kernels 0.48–0.66 | keep |
| 6 | `1722f69` | SIMD networks | kernel 0.48 (SSE2 0.47) | keep |
| 7 | `da2d236` | `rows_dispatch!` | 0.95 in native builds, neutral by default | keep |
| 8 | `1fd478d` | `Rows::set4` | kernel 0.95 (four-row pass on SSE2) | keep |
| 9 | `5712022` | strips for long operands | 0.88–0.92 from 256 limbs | keep (needs the preset) |
| 10 | `f9ad3b6` | four-row middle products | 0.95–0.97 at 10–28 limbs | keep (needs the preset) |
| 11 | `1e4a42b` | strip loop; column loop, thresholds, 4x4 | 0.955; undoing the rest 0.69–0.95 | keep the first, the rest undone |
| 12 | `e7427e5` | Knuth's complemented rows | kernel 0.95, small divisions 0.91 | keep |
| 13 | `1bd0ce9` | `mulx` division kernels | 1-limb 0.96–1.01; 2-limb 1.06–1.09 | keep the first, the second undone |
| 14 | `011e6f3` | #5 in `exp` and the AGM | neutral overall, `agm_dyn` 64 0.93 | keep |

---

## 2. Per-Optimization Native x86-64 Before/After Benchmark Protocol

### 2.1 Environment, Worktree Harness & Temporary `[base]` Probe Configs

Before running any timing, ensure the machine is **idle, plugged into mains power**, and has **no stale `presets/local.toml`**:

```bash
rm -f presets/local.toml
mkdir -p ../BigBits-x86-bench
export CARGO_TARGET_DIR="$(pwd)/target"
```

> [!IMPORTANT]
> **Why temporary `[base]` TOML probe files are required for commits `1fd478d`, `5712022`, `f9ad3b6`, and `1e4a42b`:**
> On untuned x86-64 (before `presets/x86_64.toml` exists), `src/tuning/schema.rs` defaults `[base]` to
> `four_row_max = 0`, `sqr_doubled_max = 0`, `simd_*_min = BASE_NEVER` (`1073741824`), and
> `x86_fma_strips = true`. Without overriding `[base]` via `BIGBITS_TUNING`, `Rows::set4` (`OPT-MOD-06`),
> streaming strips (`OPT-MUL-02`), `mid_mul_buf_four_rows` (`OPT-MUL-03`), and `avx2_28::strip_add`
> (`OPT-MUL-09`) will **never execute**!

Create these four portable probe configs (omitting `[meta] target` is explicitly supported by `resolve::layer_target_ok`, so they work on Linux, macOS, and Windows x86-64):

```bash
cat > /tmp/x86_probe_fma48.toml <<'EOF'
[meta]
format = 1

[base]
version = 5
prim_adx = 8
limb_adx = 10
mid_row_min = 5
four_row_max = 96
sqr_doubled_max = 1048576
x86_fma_strips = true
simd_mul_min = 16
simd_sqr_min = 32
simd_mid_min = 16
simd_hi_min = 16
EOF

cat > /tmp/x86_probe_avx2_28.toml <<'EOF'
[meta]
format = 1

[base]
version = 5
prim_adx = 8
limb_adx = 10
mid_row_min = 5
four_row_max = 96
x86_fma_strips = false
simd_mul_min = 16
simd_sqr_min = 32
simd_mid_min = 16
simd_hi_min = 16
EOF

cat > /tmp/x86_probe_four_row_only.toml <<'EOF'
[meta]
format = 1

[base]
version = 5
mid_row_min = 5
four_row_max = 96
simd_mul_min = 1073741824
simd_sqr_min = 1073741824
simd_mid_min = 1073741824
simd_hi_min = 1073741824
EOF

# Forces add_mul_limb / sub_mul_limb / mul_add_prim onto Base (x86_base_row!) even on ADX CPUs:
cat > /tmp/x86_probe_force_base_lin.toml <<'EOF'
[meta]
format = 1

[base]
version = 5
prim_adx = 1073741824
limb_adx = 1073741824
EOF
```

### 2.2 Testing Across CPU Feature Tiers

Run each targeted benchmark under the applicable tier(s):

1. **Default runtime CPUID (`RUSTFLAGS=""`)**: Exercises `CPUID` + `XGETBV(0)` runtime dispatch (`Adx`, `avx2_fma`, `bmi2`) as shipped by default.
2. **Static native (`RUSTFLAGS="-C target-cpu=native"`)**: Exercises static `+bmi2,+adx` inline `rows_dispatch!`, direct `div_prim*_asm_bmi2`, and native AVX2/FMA codegen.
3. **Baseline SSE2 / non-ADX (`RUSTFLAGS="-C target-feature=-adx,-bmi2,-avx2,-fma"`)**: Verifies clean compilation and no regression in baseline SSE2 codegen.
   > [!NOTE]
   > Because `adx_available()`, `avx2_fma_available()`, and `div_bmi2_available()` query live `CPUID` +
   > `XGETBV(0)` whenever those features are not statically enabled, `-C target-feature=-adx,-bmi2,-avx2,-fma`
   > compiles baseline code **while still dispatching at runtime to `Adx`/`avx2_fma`/`bmi2` on an ADX+AVX2+FMA CPU**.
   > - For `OPT-UTILS-12` (`8e80575`, `x86_base_row!`), `BIGBITS_TUNING=/tmp/x86_probe_force_base_lin.toml` routes all `lin/add/*`, `lin/sub/*`, and `lin/prim/*` calls straight to `Base` with zero code edits.
   > - To time true non-ADX / SSE2 runtime execution on an ADX+AVX2+FMA host for `OPT-MOD-06` (`1fd478d`), `OPT-MOD-07` (`1722f69` SSE2 fallback), `OPT-DIV-06` (`e7427e5` `Base` path), or `OPT-DIV-09/10` (`1bd0ce9` `*_base` path), run either on an older non-ADX x86-64 CPU or temporarily return `0`/`false` from `raw_cpu_features()` / `div_bmi2_available()` in the scratch worktree only (never commit).

### 2.3 Benchmark Runner Helper (`before` vs `after` Worktrees)

For commits where the benchmark cases already existed at `SHA~1` (11 of the 14 commits: `8e80575`, `c7d90c9` [`div/knuth` + `binom_sqrt_profile`], `011e6f3`, `1722f69`, `da2d236`, `1fd478d`, `5712022`, `f9ad3b6`, `1e4a42b`, `e7427e5`, `1bd0ce9`), check out `PARENT` vs `COMMIT` directly:

```bash
# Replace PARENT and COMMIT from the table below:
git worktree add --detach ../BigBits-x86-bench/before <PARENT>
git worktree add --detach ../BigBits-x86-bench/after  <COMMIT>

# After finishing each commit's A/B:
git worktree remove --force ../BigBits-x86-bench/before
git worktree remove --force ../BigBits-x86-bench/after
```

For **`aa8178a` (`OPT-UTILS-04`)**, **`d35d63f` (`OPT-UTILS-06`)**, and **`c7d90c9`'s `utils/sub_tail/*` cases**, `benches/schoolbook_profile.rs` gained its `utils/*` cases later in `b237fe6`. To benchmark them with the full `utils/*` suite without manually porting benchmark files, compare `audit-impl` HEAD (`after`) against a temporary `git revert --no-commit <COMMIT>` worktree (`before`):

```bash
git worktree add --detach ../BigBits-x86-bench/after  893a8af
git worktree add --detach ../BigBits-x86-bench/before 893a8af
(cd ../BigBits-x86-bench/before && git revert --no-commit <COMMIT>)
```

> [!TIP]
> **Benchmark CLI conventions (all verified from `benches/`):**
> - `schoolbook_profile`, `div_profile`, and `toom3_profile` accept default `std` (no `_bench_internals` required) and ignore Cargo's `--bench` argument.
> - `binom_sqrt_profile` panics on unknown args including `--bench` — build it with `cargo bench --bench binom_sqrt_profile --no-run` and invoke the compiled executable directly.
> - `utils_bench` uses Criterion and requires `--features _bench_internals` via `cargo bench-utils -- <FILTER>`. Save `before` with `--save-baseline <id>_before` and compare `after` with `--baseline <id>_before` (since both worktrees share `CARGO_TARGET_DIR`, Criterion compares them automatically!).

### 2.4 Exact Per-Commit Native x86-64 Benchmark Commands

Run each comparison strictly serialized on an idle machine (with `RAYON_NUM_THREADS=1` where single-threaded isolation is desired):

#### 1. `OPT-UTILS-04` — `aa8178a` (`parent=9c23176`)
Use the `HEAD` vs `git revert --no-commit aa8178a` worktree pattern so `utils/*` cases are present:
```bash
for side in before after; do
  (cd ../BigBits-x86-bench/$side && \
    cargo bench --bench schoolbook_profile -- time utils/add_buf_1 && \
    cargo bench --bench schoolbook_profile -- time utils/sub_buf_1 && \
    cargo bench --bench schoolbook_profile -- time utils/add_mul_d && \
    cargo bench --bench schoolbook_profile -- time utils/sub_mul_d1 && \
    cargo bench --bench schoolbook_profile -- time sqr_buf/ && \
    cargo bench --bench schoolbook_profile -- time hisqr_buf/) \
    > /tmp/opt_utils_04_${side}.tsv
done
```

#### 2. `OPT-UTILS-06` — `d35d63f` (`parent=bdf7b59`)
Use the `HEAD` vs `git revert --no-commit d35d63f` worktree pattern (test both default CPUID and `-C target-cpu=native`):
```bash
for side in before after; do
  (cd ../BigBits-x86-bench/$side && \
    cargo bench --bench schoolbook_profile -- time utils/fmath_sqrt/) \
    > /tmp/opt_utils_06_${side}.tsv
done
```

#### 3. `OPT-UTILS-12` (part 1) — `8e80575` (`parent=bb93842`)
Direct `bb93842` vs `8e80575` worktrees. Use `/tmp/x86_probe_force_base_lin.toml` and baseline SSE2 flags so `x86_base_row!` actually executes even on an ADX host:
```bash
for side in before after; do
  (cd ../BigBits-x86-bench/$side && \
    BIGBITS_TUNING=/tmp/x86_probe_force_base_lin.toml \
    RUSTFLAGS="-C target-feature=-adx,-bmi2,-avx2,-fma" \
    cargo bench --bench schoolbook_profile -- time lin/add/ && \
    BIGBITS_TUNING=/tmp/x86_probe_force_base_lin.toml \
    RUSTFLAGS="-C target-feature=-adx,-bmi2,-avx2,-fma" \
    cargo bench --bench schoolbook_profile -- time lin/sub/) \
    > /tmp/opt_utils_12_${side}.tsv
done
```

#### 4. `OPT-SQRT-08` (part 2) — `c7d90c9` (`parent=8e80575`)
Test `utils/sub_tail/` via `HEAD` vs `git revert --no-commit c7d90c9` AND `div/knuth/` + `binom_sqrt_profile` (`s_len = 6..16`) under both default CPUID and `-C target-cpu=native`:
```bash
for side in before after; do
  (cd ../BigBits-x86-bench/$side && \
    cargo bench --bench schoolbook_profile -- time utils/sub_tail/ && \
    cargo bench --bench schoolbook_profile -- time div/knuth/) \
    > /tmp/opt_sqrt_08_sb_${side}.tsv
  (cd ../BigBits-x86-bench/$side && \
    BIN=$(cargo bench --bench binom_sqrt_profile --no-run --message-format=json \
      | sed -n 's/.*"executable":"\([^"]*binom_sqrt_profile[^"]*\)".*/\1/p' | tail -n 1) && \
    "$BIN" --mode core --limbs 6,7,8,9,13,14,15,16 --shape full --pattern random --seconds 2.0) \
    > /tmp/opt_sqrt_08_sqrt_${side}.txt
done
```

#### 5 & 14. `OPT-TRANS-17` — `b237fe6` (`parent=c7d90c9`) & `011e6f3` (`parent=6e333de`)
`b237fe6` includes side-by-side reference baselines (`add_shl1` vs `add_shl1_ref`, `avg` vs `avg_ref`) directly in `schoolbook_profile`:
```bash
# Micro-kernel comparison (at b237fe6 or HEAD):
cargo bench --bench schoolbook_profile -- time utils/add_shl1
cargo bench --bench schoolbook_profile -- time utils/avg
RUSTFLAGS="-C target-cpu=native" cargo bench --bench schoolbook_profile -- time utils/add_shl1
RUSTFLAGS="-C target-cpu=native" cargo bench --bench schoolbook_profile -- time utils/avg
```
End-to-end `trans.rs` wiring (`6e333de` vs `011e6f3`) via Criterion `utils_bench`:
```bash
(cd ../BigBits-x86-bench/before && \
  RAYON_NUM_THREADS=1 cargo bench-utils -- trans_opt_agm --save-baseline opt_trans_17_before && \
  RAYON_NUM_THREADS=1 cargo bench-utils -- trans_opt_exp/x86_64/exp_dyn/large_x --save-baseline opt_trans_17_exp_before)
(cd ../BigBits-x86-bench/after && \
  RAYON_NUM_THREADS=1 cargo bench-utils -- trans_opt_agm --baseline opt_trans_17_before && \
  RAYON_NUM_THREADS=1 cargo bench-utils -- trans_opt_exp/x86_64/exp_dyn/large_x --baseline opt_trans_17_exp_before)
```

#### 6. `OPT-MOD-01 + OPT-MOD-07` — `1722f69` (`parent=64773c5`)
Direct `64773c5` vs `1722f69` worktrees across all 12 `(I, H, O)` network shapes (`mod_net_logits` already exists at `64773c5`). Run under default runtime CPUID, static `-C target-cpu=native`, and baseline SSE2 `-C target-feature=-adx,-bmi2,-avx2,-fma`:
```bash
# Default runtime CPUID (AVX2+FMA live dispatch):
(cd ../BigBits-x86-bench/before && cargo bench-utils -- mod_net_logits --save-baseline opt_mod_07_cpuid_before)
(cd ../BigBits-x86-bench/after  && cargo bench-utils -- mod_net_logits --baseline opt_mod_07_cpuid_before)

# Static AVX2+FMA (-C target-cpu=native):
(cd ../BigBits-x86-bench/before && RUSTFLAGS="-C target-cpu=native" cargo bench-utils -- mod_net_logits --save-baseline opt_mod_07_native_before)
(cd ../BigBits-x86-bench/after  && RUSTFLAGS="-C target-cpu=native" cargo bench-utils -- mod_net_logits --baseline opt_mod_07_native_before)

# Also verify real-hardware numerical & held-out decision parity across all 12 networks:
(cd ../BigBits-x86-bench/after && cargo test --lib test_net_logits)
```
*(To measure the pure SSE2 fallback path on an AVX2+FMA host, also repeat on a non-AVX2 machine or with a temporary uncommitted `avx2_fma_available() -> false` stub in both scratch worktrees.)*

#### 7. `OPT-MOD-08` — `da2d236` (`parent=23a92f1`)
Direct `23a92f1` vs `da2d236` worktrees (`mod_rows_dispatch` already exists at `23a92f1`):
```bash
# Default runtime CPUID (out-of-line Base framing + raw_cpu_features()):
(cd ../BigBits-x86-bench/before && cargo bench-utils -- mod_rows_dispatch --save-baseline opt_mod_08_cpuid_before)
(cd ../BigBits-x86-bench/after  && cargo bench-utils -- mod_rows_dispatch --baseline opt_mod_08_cpuid_before)

# Static +bmi2,+adx (direct inline Adx dispatch with zero target_feature wrapper):
(cd ../BigBits-x86-bench/before && RUSTFLAGS="-C target-cpu=native" cargo bench-utils -- mod_rows_dispatch --save-baseline opt_mod_08_native_before)
(cd ../BigBits-x86-bench/after  && RUSTFLAGS="-C target-cpu=native" cargo bench-utils -- mod_rows_dispatch --baseline opt_mod_08_native_before)
```

#### 8. `OPT-MOD-06` — `1fd478d` (`parent=da2d236`)
Direct `da2d236` vs `1fd478d` worktrees. Requires `four_row_max > 0` (`/tmp/x86_probe_four_row_only.toml`) AND non-ADX `Base` execution (run on a non-ADX SSE2 host, or temporarily stub `adx_available() -> false` in both scratch worktrees):
```bash
for side in before after; do
  (cd ../BigBits-x86-bench/$side && \
    BIGBITS_TUNING=/tmp/x86_probe_four_row_only.toml \
    RUSTFLAGS="-C target-feature=-adx,-bmi2,-avx2,-fma" \
    cargo bench --bench schoolbook_profile -- time mul_buf/) \
    > /tmp/opt_mod_06_${side}.tsv
done
```
Also verify no regression on native ADX via `cargo bench-utils -- mod_rows_dispatch`.

#### 9. `OPT-MUL-02` — `5712022` (`parent=5711819`)
Direct `5711819` vs `5712022` worktrees (`unbal/mul_buf/256x16..512x96` already exist at `5711819`). Benchmark BOTH `fma48` (`/tmp/x86_probe_fma48.toml`) and `avx2_28` (`/tmp/x86_probe_avx2_28.toml`) under default CPUID and `-C target-cpu=native`:
```bash
for cfg in fma48 avx2_28; do
  for side in before after; do
    (cd ../BigBits-x86-bench/$side && \
      BIGBITS_TUNING=/tmp/x86_probe_${cfg}.toml \
      cargo bench --bench schoolbook_profile -- time unbal/mul_buf/) \
      > /tmp/opt_mul_02_${cfg}_${side}.tsv
  done
done
```

#### 10. `OPT-MUL-03` — `f9ad3b6` (`parent=5712022`)
Direct `5712022` vs `f9ad3b6` worktrees. Use `/tmp/x86_probe_four_row_only.toml` so `mid_mul_buf_four_rows` runs up to `four_row_max = 96` on x86-64 ADX without SIMD strips masking it:
```bash
for side in before after; do
  (cd ../BigBits-x86-bench/$side && \
    BIGBITS_TUNING=/tmp/x86_probe_four_row_only.toml \
    cargo bench --bench schoolbook_profile -- time mid_buf/) \
    > /tmp/opt_mul_03_${side}.tsv
done
```

#### 11. `OPT-MUL-09` — `1e4a42b` (`parent=7bc459b`)
Direct `7bc459b` vs `1e4a42b` worktrees. Covers three sub-targets: (a) `avx2_28::strip_add` 2× unroll (`/tmp/x86_probe_avx2_28.toml`), (b) dual-acc `mul_col` + `len >= 8` `mul_col_adx` threshold (`lin/col/`), and (c) unified `mul_fixed_4_buf` (`mul_buf/4`):
```bash
for side in before after; do
  # (a) 2x-unrolled avx2_28::strip_add (requires x86_fma_strips = false):
  (cd ../BigBits-x86-bench/$side && \
    BIGBITS_TUNING=/tmp/x86_probe_avx2_28.toml \
    cargo bench --bench schoolbook_profile -- time mul_buf/ && \
    BIGBITS_TUNING=/tmp/x86_probe_avx2_28.toml \
    cargo bench --bench schoolbook_profile -- time unbal/mul_buf/) \
    > /tmp/opt_mul_09_avx2_${side}.tsv
  # (b) mul_col (len = 8..23 ADX threshold + SSE2 dual-acc) & (c) mul_fixed_4_buf:
  (cd ../BigBits-x86-bench/$side && \
    cargo bench --bench schoolbook_profile -- time lin/col/ && \
    cargo bench --bench schoolbook_profile -- time mul_buf/4) \
    > /tmp/opt_mul_09_col_${side}.tsv
  # Check Toom-3 leaves / sanity under toom3_profile:
  (cd ../BigBits-x86-bench/$side && \
    cargo bench --bench toom3_profile -- time toom/200x200) \
    > /tmp/opt_mul_09_toom_${side}.tsv
done
```
*(Also run `lin/col/` with `-C target-cpu=native` and baseline `-C target-feature=-adx,-bmi2,-avx2,-fma`.)*

#### 12. `OPT-DIV-06` — `e7427e5` (`parent=e547a2e`)
Direct `e547a2e` vs `e7427e5` worktrees (`dyn_div_small_16`, `dyn_div_knuth`, `dyn_div_knuth_sh20`, `dyn_div_rem_knuth` already exist at `e547a2e`). Test under default runtime CPUID, `-C target-cpu=native`, and (if available) non-ADX SSE2:
```bash
for side in before after; do
  for case in dyn_div_small_16 dyn_div_knuth dyn_div_knuth_sh20 dyn_div_rem_knuth; do
    (cd ../BigBits-x86-bench/$side && \
      RAYON_NUM_THREADS=1 cargo bench --bench div_profile -- --case "$case" --seconds 2.0)
  done > /tmp/opt_div_06_${side}.txt
done
```

#### 13. `OPT-DIV-09 + OPT-DIV-10` — `1bd0ce9` (`parent=f6302b8`)
Direct `f6302b8` vs `1bd0ce9` worktrees (`dyn_div_d1_sh0`, `dyn_div_d1_sh20`, `dyn_div_d2_sh0`, `dyn_div_d2_sh20`, `dyn_div_rem_d2_sh20` already exist at `f6302b8`). Run under default runtime CPUID, static `-C target-cpu=native`, and baseline `-C target-feature=-adx,-bmi2,-avx2,-fma`:
```bash
for side in before after; do
  for case in dyn_div_d1_sh0 dyn_div_d1_sh20 dyn_div_d2_sh0 dyn_div_d2_sh20 dyn_div_rem_d2_sh20; do
    (cd ../BigBits-x86-bench/$side && \
      RAYON_NUM_THREADS=1 cargo bench --bench div_profile -- --case "$case" --seconds 2.0)
  done > /tmp/opt_div_09_10_cpuid_${side}.txt
  for case in dyn_div_d1_sh0 dyn_div_d1_sh20 dyn_div_d2_sh0 dyn_div_d2_sh20 dyn_div_rem_d2_sh20; do
    (cd ../BigBits-x86-bench/$side && \
      RUSTFLAGS="-C target-cpu=native" \
      RAYON_NUM_THREADS=1 cargo bench --bench div_profile -- --case "$case" --seconds 2.0)
  done > /tmp/opt_div_09_10_native_${side}.txt
done
```

### 2.5 Pragmatic Keep/Revert Gate & Safe Rollback Order

Apply the exact same **Pragmatic Keep/Revert Gate** used on M1:
- **KEEP** if the commit shows `>= 2%` verified speedup on its target x86-64 regime, **OR** delivers a measurable stack/memory/allocation/binary-size win without runtime regression (or already won on M1 with neutral x86-64 behavior).
- **ALLOW** a localized `< 3%` trade-off only if end-to-end `tuning_bias` geomean improves.
- **REVERT (or narrow to arch-specific fix)** any x86-only change that is neutral-with-complexity or regresses on real x86-64 silicon.

#### Safe Reverse-Chronological Rollback Order & Cross-Commit Caveats

If any optimization fails the gate on native x86-64, roll back in **reverse chronological order** respecting these exact cross-commit dependencies and multi-arch caveats:

1. **`011e6f3` before `b237fe6` (`OPT-TRANS-17`)**: `011e6f3` calls `add_shl1_buf` and `avg_asm` introduced in `b237fe6`. Moreover, `b237fe6` already won **−14.4%..−55.0% on M1** and added the `utils/*` cases to `benches/schoolbook_profile.rs`. If only the x86-64 asm underperforms, edit/fallback **only** the `#[cfg(all(not(miri), target_arch = "x86_64"))]` arms inside `add_shl1_asm`/`avg_asm` in `src/utils/utils.rs` instead of reverting `b237fe6` whole.
2. **`1bd0ce9` (`OPT-DIV-09 + OPT-DIV-10`)**: Self-contained in `src/utils/div.rs` and `src/tests/test_div_nr.rs`; safe to revert cleanly with `git revert 1bd0ce9` (independent of `e7427e5`).
3. **`e7427e5` (`OPT-DIV-06`)**: Already won **+0.7%..+11.1% on M1**. If complementation regresses on x86-64 ADX or SSE2, flip `Adx::PREFER_COMP` / `Base::PREFER_COMP` (or the `q_len > 2` threshold) in `src/utils/utils.rs` / `src/utils/div.rs` rather than reverting the entire commit.
4. **`1e4a42b` -> `f9ad3b6` -> `5712022` (`mul.rs` stack)**: Revert in reverse order (`1e4a42b` before `f9ad3b6` before `5712022`). Note `f9ad3b6` (`OPT-MUL-03`) already won **−3.2%..−9.3% on M1**; if `mid_mul_buf_four_rows` loses only at large `n` on x86-64 ADX, cap its upper bound (or let `base` tune `four_row_max` / `simd_mid_min`) instead of dropping the M1 win.
5. **`1fd478d` before `da2d236` (`mod.rs` `Rows` stack)**: `1fd478d` (`OPT-MOD-06`) builds directly on `da2d236` (`OPT-MOD-08`). Revert `1fd478d` before `da2d236` if reverting both.
6. **`1722f69` (`OPT-MOD-01 + OPT-MOD-07`) — DO NOT BLIND-REVERT!**
   > [!CAUTION]
   > Commit `1722f69` bundles **both** the M1 AArch64 NEON `OPT-MOD-01`/`OPT-MOD-07` wins (**−12.3% geomean across all 12 nets**, −19.5% on 11/12) **and** the x86-64 AVX2+FMA `logits_avx2_fma`/`layer2_avx2_fma` branch! If `OPT-MOD-07` regresses on native x86-64, revert **only** the `#[cfg(all(not(miri), target_arch = "x86_64"))]` AVX2+FMA branch (`logits_avx2_fma` and `layer2_avx2_fma` plus its dispatch hook in `net::logits` in `src/utils/mod.rs`), leaving `net::layer` and `logits_aarch64` intact.
7. **`c7d90c9` before `8e80575` (`utils.rs` x86 row kernels)**: Both are purely `#[cfg(target_arch = "x86_64")]` inside `src/utils/utils.rs`; revert `c7d90c9` (`OPT-SQRT-08` part 2) before `8e80575` (`OPT-UTILS-12` part 1).
8. **`d35d63f` (`OPT-UTILS-06`) & `aa8178a` (`OPT-UTILS-04`)**: Both already delivered major wins on M1 (−97.42% and −10.40%). If an x86-specific issue ever arises in `d35d63f`, touch only the `#[cfg(all(not(miri), target_arch = "x86_64"))]` `sqrtsd` arm.

### 2.6 Deferred / Reverted-on-M1 x86-Only Follow-Up Candidates

After verifying the 14 landed commits above, three deferred x86-64 items remain open for optional native investigation:

1. **`OPT-TRANS-18` (64 B `SlotPool` stride padding in `theta_dyn_at`)**:
   - **Why reverted on M1**: Padding `SlotPool` stride by 8 limbs (64 B) on power-of-2 frames (`wq >= 512, wq % 64 == 0`) regressed all 8/8 cases on M1 by **+0.75%..+7.18%** because Apple M1 uses **128 B L1d cache lines** (16 KB ways), so a 64 B pad misaligned every odd slot across cache lines.
   - **Why worth a native x86-64 probe**: x86-64 has **64 B cache lines**, 8-way 32 KB L1d (4 KB/way), and 4K-aliasing store-forwarding hazards on power-of-2 strides (`wq = 512` limbs = 4,096 B). Benchmark `cargo bench-utils -- trans_opt_theta` on `pow2_wq512` and `pow2_wq1024` (both pooled and `RAYON_NUM_THREADS=1`). If it meets the `>= 2%` gate on x86-64, gate the 8-limb stride pad strictly behind `#[cfg(target_arch = "x86_64")]`.
2. **`OPT-UTILS-11` (8-limb `aors_x86!` for `add_asm`/`sub_asm`)**:
   - Excluded on M1 to avoid unpaired x86-64 asm. Remember `CLAUDE.md`'s cross-architecture parity rule (*"No asm kernel belongs to one architecture alone"*): revisiting 8-limb `add_asm`/`sub_asm` on x86-64 requires either a paired AArch64 evaluation or explicit user approval for an exception.
3. **Deferred ISA extensions (`docs/schoolbook_optimization_plan.md`)**:
   - **AVX-512 IFMA (`vpmadd52{luq,huq}`)** (modeled floor 0.19–0.38 cycles/limb-product) and **VEX `avxifma`** on capable x86-64 silicon (Rocket Lake / Zen 4+ / Arrow Lake). Feature-bit decoding hooks `X86_FEAT_AVX512IFMA` and `X86_FEAT_AVX_IFMA` are already wired in `decode_x86_features` (`src/utils/mod.rs`).

---

## 3. Native x86-64 Correctness, Feature-Matrix & Real-Hardware AVX2 FFT Soundness Checklist

### 3.1 Full Native x86-64 Correctness & Feature Matrix

> [!IMPORTANT]
> Verify correctness with **debug** builds (`cargo test --lib`), never `--release` alone: 4 `should_panic`
> tests expect `debug_assert!` messages by design.

```bash
# 1. Default runtime CPUID (exercises live CPUID + XGETBV(0) -> ADX/BMI2 + AVX2/FMA):
cargo test --lib

# 2. Static +bmi2,+adx,+avx2,+fma (exercises direct inline Adx/BMI2/AVX2+FMA paths):
RUSTFLAGS="-C target-feature=+bmi2,+adx,+avx2,+fma" cargo test --lib
RUSTFLAGS="-C target-cpu=native" cargo rustc --lib --no-default-features -- -D warnings
RUSTFLAGS="-C target-cpu=native" cargo rustc --lib --no-default-features --release -- -D warnings

# 3. Baseline SSE2 / non-ADX compile & dispatch check:
RUSTFLAGS="-C target-feature=-adx,-bmi2,-avx2,-fma" cargo test --lib
RUSTFLAGS="-C target-feature=-adx,-bmi2,-avx2,-fma" cargo test --lib --features tune

# 4. Forced frame pointers (verifies clean register allocation of all inline asm under -C force-frame-pointers=yes):
RUSTFLAGS="-C force-frame-pointers=yes" cargo rustc --release --no-default-features --lib -- -D warnings
RUSTFLAGS="-C force-frame-pointers=yes" cargo test --lib test_utils test_mul test_div

# 5. Tuner & random-knob suite:
cargo test --lib --features tune

# 6. Opt-in GPU NTT paths (exercises Vulkan/DX12 if present, or verifies silent CPU fallback):
cargo test --lib --features gpu
cargo test --lib --features gpu test_ntt_gpu

# 7. Static #![no_std] verification (warnings denied, deps == bigbits-fft + bigbits-ntt only, digest parity):
scripts/no_std.sh
scripts/no_std.sh --release

# 8. All 6 process-isolated integration tests:
cargo test --test threads --test one_thread --test static_no_pool \
  --test pi_serial_no_pool --test theta_serial_no_pool --test cargo_bigbits

# 9. Pure-std cargo-bigbits driver unit tests:
cargo test --bin cargo-bigbits --no-default-features

# 10. Independent 32-bit oracle checks for schoolbook/strips & Toom-3:
cargo bench --bench schoolbook_profile -- check
BIGBITS_TUNING=/tmp/x86_probe_fma48.toml   cargo bench --bench schoolbook_profile -- check
BIGBITS_TUNING=/tmp/x86_probe_avx2_28.toml cargo bench --bench schoolbook_profile -- check
cargo bench --bench toom3_profile -- check

# 11. Pinned transform dependency suites (in sibling checkouts matching Cargo.toml revs):
#     bigbits-fft rev 043f1716084703157fb516066c7ac63ce46b46b2
#     bigbits-ntt rev e9df36603bb3c4bccc45d3705414da222a282aa4
cargo test --manifest-path ../bigbits-fft/Cargo.toml
cargo test --manifest-path ../bigbits-ntt/Cargo.toml
```

### 3.2 Real-Hardware AVX2 FFT Soundness Verification

> [!NOTE]
> BigBits replaced `rustfft` with `bigbits-fft` (`043f171`) in commit `167224d`, which retired the
> old `--features _fft_cutoffs` feature and `benches/probes/fft_precision.rs`. Soundness proofs and
> SIMD kernels now live in `bigbits-fft`, while BigBits tests full products, squares, middle
> products, cyclic squares, batches, worst-case balanced digits (`fft_worst_operand`), and
> `Verification::{Exact, Bits40..Bits200}` rerouting across dynamic and static `#![no_std]` entries.

Run the following on real AVX2+FMA silicon to close the documented gap (*"AVX2 is unmeasured for FFT soundness on a real CPU"* in `CLAUDE.md` and `docs/fft_precision.md`):

```bash
# 1. `bigbits-fft` own soundness & kernel test suite on real AVX2+FMA (debug, release, and SSE2 fallback):
cargo test --manifest-path ../bigbits-fft/Cargo.toml
cargo test --manifest-path ../bigbits-fft/Cargo.toml --release
RUSTFLAGS="-C target-feature=-avx2,-fma" cargo test --manifest-path ../bigbits-fft/Cargo.toml

# 2. BigBits FFT exactness, worst-case operands (`fft_worst_operand`), guaranteed/checked/past-limit
#    reroutes, middle products, cyclic squares, and batch soundness under default `Verification::Exact`:
cargo test --lib test_fft
cargo test --lib test_dyn_dispatch_exact_around_fft_limits
cargo test --lib test_batch_fft
cargo test --lib test_batch_unaligned_shifts_stay_on_the_fft
cargo test --lib test_batch_window_redone_after_a_wrong_fft
cargo test --lib test_mid_mul_dyn_fft
cargo test --lib test_sqr_mod_bnm1

# 3. Same tests under static native AVX2+FMA and baseline SSE2 builds:
RUSTFLAGS="-C target-cpu=native" cargo test --lib test_fft test_dyn_dispatch_exact_around_fft_limits test_batch_fft
RUSTFLAGS="-C target-feature=-avx2,-fma" cargo test --lib test_fft test_dyn_dispatch_exact_around_fft_limits test_batch_fft

# 4. All five probabilistic `fft-verify-*` tiers (exercising `Product::is_verifiable` past
#    MAX_CHECKED_SQUARE_LIMBS = 15,809 up to 262,143 limbs on real AVX2+FMA):
for tier in 40 80 120 160 200; do
  echo "=== fft-verify-${tier} ==="
  cargo test --lib --features "fft-verify-${tier}" test_fft
  cargo test --lib --features "fft-verify-${tier}" test_dyn_dispatch_exact_around_fft_limits
done

# 5. Release cross-check of `bigbits-fft` vs exact `bigbits-ntt` at upper soundness limits via
#    `benches/probes/fft_sizes.rs` (must report zero disagreements across every entry & batch form):
cargo build --release
RLIB=$(ls -t target/release/deps/libbig_bits-*.rlib | head -n 1)
rustc --edition=2021 -O -C lto=thin -C panic=abort -C codegen-units=1 \
  benches/probes/fft_sizes.rs \
  --extern "big_bits=${RLIB}" \
  -L dependency=target/release/deps -o target/fft_sizes

./target/fft_sizes entry mul    15809 both 3
./target/fft_sizes entry sqr    15809 both 3
./target/fft_sizes entry mid    10642 both 3
./target/fft_sizes entry cyclic 14336 both 3
for form in sqr mul triple csqr complex norm cross; do
  ./target/fft_sizes batch "$form" 4096 3
done
```

---

## 4. Native x86-64 Thorough Tuning & `presets/x86_64.toml` Runbook

### 4.1 Pre-Tune Steady-Machine Checklist

1. **Power & cooling**: Plug into mains power at full charge; disable power-saving modes and allow good airflow to prevent mid-tune thermal throttling.
2. **Idle CPU**: Close browsers, IDEs, containers, and all background builds; confirm load average is near 0.
3. **CPU governor / sleep prevention**:
   - **Linux**: Check governor (`cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor`); set `performance` if permitted, and avoid background thermal/frequency storms.
   - **macOS (x86-64)**: Run under `caffeinate -di`.
   - **Windows**: Use the High Performance power plan and disable sleep during the tune.
4. **Clean slate**: Remove any existing `presets/local.toml` and temporary `/tmp/x86_probe_*.toml` env overrides (`unset BIGBITS_TUNING`) so the tune starts strictly from the schema defaults and repo state:
   ```bash
   unset BIGBITS_TUNING
   rm -f presets/local.toml
   ```

### 4.2 Running the Thorough Tune (`presets/x86_64.toml`)

> [!NOTE]
> Tune with **default `cpu,exact` features** (`cargo tune`, **not** `cargo tune-gpu`) so the bundled
> preset matches default builds (`[meta] features = "cpu,exact"`), matching `presets/aarch64.toml`.
> Users who enable `--features gpu` or `--features fft-verify-*` tune locally via `cargo bigbits` /
> `cargo tune-gpu`.

```bash
# Optional quick pre-check of `[base]` v5 alone (confirming ADX + FMA48/AVX2_28 strip picks):
cargo tune tune base --level normal
cat presets/local.toml
rm -f presets/local.toml

# Full unattended thorough tune across all 26 tunable sections in topological order:
# (Expect ~1.5–3 hours on a 6C/12T i7-class laptop; keep the machine completely idle.)
cargo tune tune --level thorough --write-preset 2>&1 | tee target/x86_thorough_tune.log
```

**What `--write-preset` writes & renaming to `presets/x86_64.toml`**:
- On a target's first tune, `HOST.preset_paths()` selects `presets/x86_64-<os>.toml` (e.g. `presets/x86_64-linux.toml`).
- Rename it to cover every x86-64 OS (just as `presets/aarch64.toml` covers every AArch64 OS):
  ```bash
  mv presets/x86_64-*.toml presets/x86_64.toml
  rm -f presets/local.toml
  ```

**All 26 tunable sections covered in dependency order** (`src/tuning/tuner/sections/mod.rs`; the 27th schema section `consts` v3 holds compile-time/schema metadata and has no runtime tuner):
1. **Base & transform crates**: `base` v5 (`prim_adx`, `limb_adx`, `mid_row_min`, `four_row_max`, `sqr_doubled_max`, `x86_fma_strips`, `simd_{mul,sqr,mid,hi}_min` for `fma48`/`avx2_28`), `fft` v1 (5 `bigbits-fft` parallel thresholds), `ntt` v2 (`bigbits-ntt` CPU thresholds).
2. **Multiplication & batch stacks**: `mul` v23 (`kara`, `sqr_small`, `toom3_leaf`, `toom3_sqr_leaf`, `karatsuba_sqr`, high-product row cutoffs), `mul_pick`, `mul_static_pick`, `mul_floors` v1, `mid_pick`, `mid_static_pick`, `bnm1_pick`, `batch_pick`, `batch_static_pick`, `batch` v11.
3. **Division, square root & series**: `div` v12, `bz_top_pick`, `div_pick`, `div_small` v1 (`dyn_small`, `dyn_rem_small`), `sqrt` v2, `bin_split` v5, `rect_len`, `series` v12 (`small` + `pick_net`).
4. **Transcendentals (including all 4 new Wave 4 knobs)**:
   - `theta` v4 — **`theta.dyn_levels_limbs`** (`OPT-TRANS-14`), `dyn_par_limbs`
   - `agm` v2
   - `exp` v5 — **`exp.small_taylor_max`** (`OPT-TRANS-02`), **`exp.dyn_chunk_par_min_bits`** (`OPT-TRANS-05`)
   - `ln` v9 — **`ln.dyn_agm_first_batch`** (`OPT-TRANS-11`, paired with stronger argument reduction `OPT-TRANS-09`)
   - `ln_pick` v1 — 2-way Series vs AGM pick network

> [!WARNING]
> **Network Rule 4 (stop-and-inspect guidance):**
> Under `CLAUDE.md` Network Rules 3 & 4, a pick network is accepted at `<= 1%` unseen mean &
> time-weighted loss (`1.5% / 1%` for `rect_len`). A rejected network is written and marked
> `REJECTED`, the section's end-to-end gate decides whether the section stays, and the developer
> stops to inspect **where the loss sits** and **whether the machine was steady**:
> - **`rect_len`** (20-rung ladder): sits close to its `1.5% / 1%` bar even on a quiet machine (on M1: `1.69%` mean / `0.87%` time, `check rect_len 0.9969`, beating defaults). Acceptable if the gate keeps it and it beats prior defaults.
> - **`series.pick_net`**: sensitive to thermal/frequency jitter on heavy unseen rows (on M1: `0.38%` mean / `1.29%` time after a 1.61× spike, `check series 0.9817`). If rejected with high pass jitter or a reference spike, re-run `cargo tune tune series --level thorough --write-preset` on a rested machine (or inspect with `scripts/net_batch.sh series collect` + `analyze`).
> - **`ln_pick`**: cleanly separates argument-reduced series (`OPT-TRANS-09`) from theta–AGM (`OPT-TRANS-11`/`14`); expect well under 1% loss (M1: `0.05%` / `0.05%`).
> - Also inspect summary lines for `samples:` (`> 5%` unsettled means noisy machine), `gate:` (any dropped section), and `edges:` (any sweep pinned at a grid boundary).

### 4.3 Post-Tune Validation & Grand End-to-End `tuning_bias --compare` vs `2f859fa`

```bash
# 1. Verify preset health (expect 0 stale/version/dropped warnings; all 26 tunable sections from presets/x86_64.toml):
cargo tune status
cargo tune status --file presets/x86_64.toml

# 2. Verify small-size dispatcher share (<= 5% decision overhead past tables):
cargo tune dispatch

# 3. Full 300-workload gate of presets/x86_64.toml against schema defaults:
cargo tune check --file presets/x86_64.toml

# 4. Re-verify tests & no_std under the newly generated presets/x86_64.toml:
cargo test --lib
cargo test --lib --features tune
scripts/no_std.sh
scripts/no_std.sh --release
cargo bench --bench schoolbook_profile -- check

# 5. Grand End-to-End A/B comparison (`master` @ 2f859fa vs tuned `audit-impl`) + hash verification:
mkdir -p /tmp/bigbits-x86-ab

# Build release tuning_bias on `2f859fa` (untouched master, no presets/x86_64.toml, no presets/local.toml):
git worktree add --detach ../BigBits-x86-bench/base-2f859fa 2f859fa
(cd ../BigBits-x86-bench/base-2f859fa && \
  rm -f presets/local.toml && \
  BIN=$(cargo bench --bench tuning_bias --no-run --message-format=json \
    | sed -n 's/.*"executable":"\([^"]*tuning_bias[^"]*\)".*/\1/p' | tail -n 1) && \
  cp "$BIN" /tmp/bigbits-x86-ab/tuning_bias_2f859fa)
git worktree remove --force ../BigBits-x86-bench/base-2f859fa

# Build release tuning_bias on tuned `audit-impl` (with presets/x86_64.toml in force):
BIN=$(cargo bench --bench tuning_bias --no-run --message-format=json \
  | sed -n 's/.*"executable":"\([^"]*tuning_bias[^"]*\)".*/\1/p' | tail -n 1)
cp "$BIN" /tmp/bigbits-x86-ab/tuning_bias_audit_impl

# Also build `--features tune` binary to confirm zero tune-build overhead/drift:
BIN_TUNE=$(cargo bench --bench tuning_bias --features tune --no-run --message-format=json \
  | sed -n 's/.*"executable":"\([^"]*tuning_bias[^"]*\)".*/\1/p' | tail -n 1)
cp "$BIN_TUNE" /tmp/bigbits-x86-ab/tuning_bias_audit_impl_tune

# Warm each freshly copied binary once (avoids first-launch cold-start bias):
/tmp/bigbits-x86-ab/tuning_bias_2f859fa    --hash > /tmp/bigbits-x86-ab/hashes_2f859fa.tsv
/tmp/bigbits-x86-ab/tuning_bias_audit_impl --hash > /tmp/bigbits-x86-ab/hashes_audit_impl.tsv

# Compare output hashes (expect 0 exact mismatches; see note below for expected approx diffs):
diff -u /tmp/bigbits-x86-ab/hashes_2f859fa.tsv /tmp/bigbits-x86-ab/hashes_audit_impl.tsv || true

# Grand End-to-End pooled comparison (all 300 workloads, 6 interleaved processes):
/tmp/bigbits-x86-ab/tuning_bias_audit_impl \
  --compare /tmp/bigbits-x86-ab/tuning_bias_2f859fa /tmp/bigbits-x86-ab/tuning_bias_audit_impl \
  --procs 6 | tee /tmp/bigbits-x86-ab/compare_pooled.txt

# Grand End-to-End 1-thread comparison:
RAYON_NUM_THREADS=1 /tmp/bigbits-x86-ab/tuning_bias_audit_impl \
  --compare /tmp/bigbits-x86-ab/tuning_bias_2f859fa /tmp/bigbits-x86-ab/tuning_bias_audit_impl \
  --procs 6 | tee /tmp/bigbits-x86-ab/compare_1thread.txt

# Normal vs `--features tune` bias check on tuned `audit-impl` (expect 0 hash mismatches, ~1.00x):
/tmp/bigbits-x86-ab/tuning_bias_audit_impl \
  --compare /tmp/bigbits-x86-ab/tuning_bias_audit_impl /tmp/bigbits-x86-ab/tuning_bias_audit_impl_tune \
  --procs 4 | tee /tmp/bigbits-x86-ab/compare_normal_vs_tune.txt
```

> [!NOTE]
> **Expected hash diffs between `2f859fa` and tuned `audit-impl`**:
> - **0 exact mismatches** are permitted (`mul_dyn`, `sqr_dyn`, `div_dyn`, `div_rem_dyn`, `sqrt_dyn`, `batch` exact forms, `ln2_dyn`, `pi_dyn`, etc.).
> - **28 `sqrt_only`/`sqrt_approx` items** intentionally shifted hashes in `BUG-TUNING-12` (which fixed `check_items.rs` to hash only promised root `&s`/`&t`, excluding unspecified mutated `x`).
> - **5 approximate `agm_*` items** intentionally shifted within 1 ULP from `OPT-TRANS-12`/`OPT-TRANS-13`.
> - Additional approximate entries (`mid_mul_*`, `hi_mul_*`, `theta_*`, `rect`, `exp_*`, `ln_*`) may shift within their documented `<= 1..2` ULP bounds once x86-64 `base` SIMD strips and tuned thresholds activate; verify normal vs `--features tune` has **0 hash mismatches** on `audit-impl`.

### 4.4 Final Documentation-Update Checklist

Done 2026-12-22 but for one item: the FFT crate's suite, its verification tiers, and products of
operands to 20,000 limbs against Python's integers pass on the i7, and no worst-case sweep was run
there, so `CLAUDE.md` still lists AVX2 as unswept.

Once native x86-64 benchmarking, AVX2 FFT soundness verification, and `presets/x86_64.toml` are complete and committed:

- [x] **`presets/x86_64.toml`**: Committed (renamed from `presets/x86_64-<os>.toml`), verified with `cargo tune status --file presets/x86_64.toml` (0 warnings) and `cargo tune check --file presets/x86_64.toml`.
- [x] **`CLAUDE.md`**:
  - Replace the `"No x86 preset yet"` note in `Known issues` and update `Layout` (`presets/`) to list `x86_64.toml` alongside `aarch64.toml`.
  - Retire the `"AVX2 is unmeasured for FFT soundness on a real CPU"` caveat once Section 3.2 passes, and remove any lingering reference to the retired `_fft_cutoffs` feature.
- [x] **`docs/tuning_implementation.md`**:
  - Update `## Status` and `## The x86 handoff` with the dated native x86-64 thorough tune record (CPU model, OS, thread count, wall time, `cargo tune check` ratio, NN acceptance/Rule 4 outcomes, key `[base]` v5 & Wave 4 values, and Grand End-to-End `tuning_bias --compare` ratios vs `2f859fa`).
- [ ] **`docs/fft_precision.md`**:
  - Record real-hardware x86-64 AVX2+FMA FFT soundness verification results (CPU model, `bigbits-fft` suite, `Exact` + `fft-verify-{40..200}`, `fft_sizes` upper-limit cross-checks, 0 wrong / 0 misses) and mark the historical `"AVX2 is unmeasured on a real CPU"` caveat resolved.
- [x] **`docs/x86_native_handoff.md`**:
  - Record each of the 14 commits' native x86-64 before/after numbers and KEEP/REVERT verdicts (plus any `OPT-TRANS-18` probe result) and mark the handoff complete.
