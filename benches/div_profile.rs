use big_bits::utils::{
    div::{
        div_2_1, div_dyn, div_prepared_dyn, div_rem_dyn, div_rem_static, div_static,
        division_preflight, rcp_dyn, rcp_prepared_dyn, rcp_static, reciprocal_preflight, DivAlg,
        RcpAlg,
    },
    mul::mul_dyn,
};
use std::{
    env,
    hint::black_box,
    process,
    time::{Duration, Instant},
};

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum Model {
    Dynamic,
    Static,
}

impl Model {
    const fn label(self) -> &'static str {
        match self {
            Self::Dynamic => "dynamic",
            Self::Static => "static",
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum Operation {
    Div,
    DivRem,
    Rcp,
    KnuthRcp,
    BzDiv,
    Div21Short,
}

impl Operation {
    const fn label(self) -> &'static str {
        match self {
            Self::Div => "div",
            Self::DivRem => "div_rem",
            Self::Rcp => "rcp",
            Self::KnuthRcp => "knuth_rcp",
            Self::BzDiv => "bz_div",
            Self::Div21Short => "div_2_1_short",
        }
    }
}

#[derive(Clone, Copy, Debug)]
struct ProfileCase {
    name: &'static str,
    model: Model,
    operation: Operation,
    divisor_limbs: usize,
    output_limbs: usize,
    exact_output: bool,
    unnormalized: bool,
    capacity: usize,
    expected_path: &'static str,
    batch: u64,
}

const fn dynamic_case(
    name: &'static str,
    operation: Operation,
    divisor_limbs: usize,
    output_limbs: usize,
    expected_path: &'static str,
    batch: u64,
) -> ProfileCase {
    ProfileCase {
        name,
        model: Model::Dynamic,
        operation,
        divisor_limbs,
        output_limbs,
        exact_output: false,
        unnormalized: false,
        capacity: 0,
        expected_path,
        batch,
    }
}

const fn dynamic_unnorm_case(
    name: &'static str,
    operation: Operation,
    divisor_limbs: usize,
    output_limbs: usize,
    expected_path: &'static str,
    batch: u64,
) -> ProfileCase {
    ProfileCase {
        name,
        model: Model::Dynamic,
        operation,
        divisor_limbs,
        output_limbs,
        exact_output: false,
        unnormalized: true,
        capacity: 0,
        expected_path,
        batch,
    }
}

const fn static_case(
    name: &'static str,
    operation: Operation,
    divisor_limbs: usize,
    output_limbs: usize,
    capacity: usize,
    expected_path: &'static str,
    batch: u64,
) -> ProfileCase {
    ProfileCase {
        name,
        model: Model::Static,
        operation,
        divisor_limbs,
        output_limbs,
        exact_output: false,
        unnormalized: false,
        capacity,
        expected_path,
        batch,
    }
}

const fn dynamic_exact_case(
    name: &'static str,
    operation: Operation,
    divisor_limbs: usize,
    output_limbs: usize,
    expected_path: &'static str,
    batch: u64,
) -> ProfileCase {
    ProfileCase {
        name,
        model: Model::Dynamic,
        operation,
        divisor_limbs,
        output_limbs,
        exact_output: true,
        unnormalized: false,
        capacity: 0,
        expected_path,
        batch,
    }
}

const fn static_exact_case(
    name: &'static str,
    operation: Operation,
    divisor_limbs: usize,
    output_limbs: usize,
    capacity: usize,
    expected_path: &'static str,
    batch: u64,
) -> ProfileCase {
    ProfileCase {
        name,
        model: Model::Static,
        operation,
        divisor_limbs,
        output_limbs,
        exact_output: true,
        unnormalized: false,
        capacity,
        expected_path,
        batch,
    }
}

// Cases deliberately cover:
// - the Knuth/BZ divisor boundary;
// - NR and BZ in both Karatsuba- and transform-sized dispatch regions;
// - the allocation-model-specific reciprocal boundary;
// - dynamic FFT and static NTT middle/full products.
const CASES: &[ProfileCase] = &[
    dynamic_case("dyn_div_knuth", Operation::Div, 88, 88, "knuth", 512),
    dynamic_case(
        "dyn_div_nr_school",
        Operation::Div,
        89,
        89,
        "nr/school-middle",
        256,
    ),
    dynamic_case(
        "dyn_div_bz_karatsuba",
        Operation::Div,
        128,
        512,
        "bz/karatsuba-region",
        32,
    ),
    dynamic_case(
        "dyn_div_nr_fft",
        Operation::Div,
        2048,
        2048,
        "nr/fft-middle",
        1,
    ),
    dynamic_exact_case(
        "dyn_div_nr_fft_exact_output",
        Operation::Div,
        2048,
        2047,
        "nr/fft-middle + quotient adapter",
        1,
    ),
    dynamic_case(
        "dyn_div_nr_ntt",
        Operation::Div,
        65536,
        65536,
        "nr/ntt-middle",
        1,
    ),
    dynamic_case(
        "dyn_div_bz_fft_region",
        Operation::Div,
        1024,
        8192,
        "bz/fft-region",
        1,
    ),
    dynamic_case("dyn_div_rem_knuth", Operation::DivRem, 88, 88, "knuth", 512),
    dynamic_case(
        "dyn_div_rem_nr_school",
        Operation::DivRem,
        89,
        89,
        "nr/school-middle",
        256,
    ),
    dynamic_case(
        "dyn_div_rem_bz_karatsuba",
        Operation::DivRem,
        128,
        256,
        "bz/karatsuba-region",
        64,
    ),
    dynamic_case(
        "dyn_div_rem_nr_fft",
        Operation::DivRem,
        2048,
        2048,
        "nr/fft-middle",
        1,
    ),
    dynamic_exact_case(
        "dyn_div_rem_nr_fft_exact_output",
        Operation::DivRem,
        2048,
        2047,
        "nr/fft-middle + quotient adapter",
        1,
    ),
    dynamic_case(
        "dyn_div_rem_nr_ntt",
        Operation::DivRem,
        65536,
        65536,
        "nr/ntt-middle",
        1,
    ),
    dynamic_case(
        "dyn_div_rem_bz_fft_region",
        Operation::DivRem,
        1024,
        4096,
        "bz/fft-region",
        1,
    ),
    dynamic_case(
        "dyn_rcp_knuth_boundary",
        Operation::Rcp,
        9,
        8,
        "knuth",
        2048,
    ),
    dynamic_case(
        "dyn_rcp_nr_boundary",
        Operation::Rcp,
        10,
        9,
        "nr/school-middle",
        2048,
    ),
    dynamic_case(
        "dyn_rcp_nr_fft",
        Operation::Rcp,
        2049,
        2048,
        "nr/fft-middle",
        2,
    ),
    dynamic_case(
        "dyn_rcp_nr_ntt",
        Operation::Rcp,
        65537,
        65536,
        "nr/ntt-middle",
        1,
    ),
    static_case(
        "static_div_knuth",
        Operation::Div,
        88,
        88,
        256,
        "knuth",
        512,
    ),
    static_case(
        "static_div_nr_school",
        Operation::Div,
        89,
        89,
        256,
        "nr/school-middle",
        256,
    ),
    static_case(
        "static_div_bz_karatsuba",
        Operation::Div,
        128,
        256,
        512,
        "bz/karatsuba-region",
        64,
    ),
    static_case(
        "static_div_nr_ntt",
        Operation::Div,
        2048,
        2048,
        4096,
        "nr/ntt-middle",
        1,
    ),
    static_exact_case(
        "static_div_nr_ntt_exact_output",
        Operation::Div,
        2048,
        2047,
        4096,
        "nr/ntt-middle + quotient adapter",
        1,
    ),
    static_case(
        "static_div_bz_ntt_region",
        Operation::Div,
        2048,
        8192,
        16384,
        "bz/ntt-region",
        1,
    ),
    static_case(
        "static_div_rem_knuth",
        Operation::DivRem,
        88,
        88,
        256,
        "knuth",
        512,
    ),
    static_case(
        "static_div_rem_nr_school",
        Operation::DivRem,
        89,
        89,
        256,
        "nr/school-middle",
        256,
    ),
    static_case(
        "static_div_rem_bz_karatsuba",
        Operation::DivRem,
        128,
        256,
        512,
        "bz/karatsuba-region",
        64,
    ),
    static_case(
        "static_div_rem_nr_ntt",
        Operation::DivRem,
        2048,
        2048,
        4096,
        "nr/ntt-middle",
        1,
    ),
    static_exact_case(
        "static_div_rem_nr_ntt_exact_output",
        Operation::DivRem,
        2048,
        2047,
        4096,
        "nr/ntt-middle + quotient adapter",
        1,
    ),
    static_case(
        "static_div_rem_bz_ntt_region",
        Operation::DivRem,
        2048,
        4096,
        8192,
        "bz/ntt-region",
        1,
    ),
    static_case(
        "static_rcp_knuth_boundary",
        Operation::Rcp,
        101,
        100,
        128,
        "knuth",
        256,
    ),
    static_case(
        "static_rcp_nr_boundary",
        Operation::Rcp,
        102,
        101,
        128,
        "nr/school-middle",
        256,
    ),
    static_case(
        "static_rcp_nr_ntt",
        Operation::Rcp,
        2049,
        2048,
        4096,
        "nr/ntt-middle",
        1,
    ),
    // R near N: guard limbs and the last divisor window pass N, and the window's
    // zero limbs past N are dropped by the static middle product.
    static_case(
        "static_rcp_nr_near_capacity",
        Operation::Rcp,
        4096,
        4095,
        4096,
        "nr/ntt-middle, padded window",
        1,
    ),
    static_case(
        "static_rcp_nr_full_capacity",
        Operation::Rcp,
        4096,
        4096,
        4096,
        "nr/ntt-middle, padded window",
        1,
    ),
    // Targeted Wave 3B optimization cases:
    dynamic_case(
        "dyn_div_small_16",
        Operation::Div,
        16,
        16,
        "knuth/small-dispatch",
        4096,
    ),
    dynamic_case(
        "dyn_div_d1_sh0",
        Operation::Div,
        1,
        1024,
        "div_prim_into/s=0",
        512,
    ),
    dynamic_unnorm_case(
        "dyn_div_d1_sh20",
        Operation::Div,
        1,
        1024,
        "div_prim_into/s=20",
        512,
    ),
    dynamic_case(
        "dyn_div_d2_sh0",
        Operation::Div,
        2,
        1024,
        "div_prim2_into/s=0",
        256,
    ),
    dynamic_unnorm_case(
        "dyn_div_d2_sh20",
        Operation::Div,
        2,
        1024,
        "div_prim2_into/s=20",
        256,
    ),
    dynamic_unnorm_case(
        "dyn_div_rem_d2_sh20",
        Operation::DivRem,
        2,
        1024,
        "div_rem_prim2_into/s=20",
        256,
    ),
    dynamic_unnorm_case(
        "dyn_div_knuth_sh20",
        Operation::Div,
        88,
        88,
        "knuth/unnormalized-sh20",
        512,
    ),
    dynamic_unnorm_case(
        "dyn_div_bz_sh20",
        Operation::Div,
        1024,
        4096,
        "bz/unnormalized-sh20",
        1,
    ),
    dynamic_case(
        "dyn_rcp_knuth_100",
        Operation::KnuthRcp,
        101,
        100,
        "knuth-rcp/ring-buffer",
        256,
    ),
    dynamic_case(
        "dyn_div_nr_256_sh0",
        Operation::Div,
        256,
        256,
        "nr/sh=0-borrow",
        32,
    ),
    dynamic_unnorm_case(
        "dyn_div_nr_256_sh20",
        Operation::Div,
        256,
        256,
        "nr/sh=20-shared-d_top",
        32,
    ),
    dynamic_case(
        "dyn_div_rem_nr_256",
        Operation::DivRem,
        256,
        256,
        "nr/div_rem-lo_mul",
        32,
    ),
    dynamic_case(
        "dyn_div_bz_short_top",
        Operation::BzDiv,
        1024,
        1400,
        "bz/short-top-block",
        4,
    ),
    dynamic_case(
        "dyn_div_2_1_short",
        Operation::Div21Short,
        1024,
        1024,
        "div_2_1/q_hi=0",
        8,
    ),
];

struct Workload {
    case: ProfileCase,
    numerator_template: Vec<u64>,
    numerator: Vec<u64>,
    divisor: Vec<u64>,
    output: Vec<u64>,
    scratch: Vec<u64>,
}

impl Workload {
    fn new(case: ProfileCase) -> Self {
        let numerator_len = match case.operation {
            Operation::Div | Operation::DivRem | Operation::BzDiv => {
                case.divisor_limbs + case.output_limbs - usize::from(!case.exact_output)
            }
            Operation::Div21Short => 2 * case.divisor_limbs,
            Operation::Rcp | Operation::KnuthRcp => 0,
        };
        let mut numerator_template = deterministic_limbs(numerator_len, 0x1234_5678_9abc_def0);
        if case.operation == Operation::Div21Short {
            let active = case.divisor_limbs + case.divisor_limbs / 3;
            numerator_template[active..].fill(0);
        }
        let numerator = numerator_template.clone();
        let mut divisor = deterministic_limbs(case.divisor_limbs, 0xfedc_ba98_7654_3210);
        if case.unnormalized {
            if let Some(last) = divisor.last_mut() {
                *last = (*last >> 20) | 1;
            }
        }
        let output = vec![0; case.output_limbs];
        let scratch = if case.operation == Operation::Div21Short {
            vec![0; 2 * case.divisor_limbs]
        } else {
            Vec::new()
        };
        Self {
            case,
            numerator_template,
            numerator,
            divisor,
            output,
            scratch,
        }
    }

    #[inline(never)]
    fn execute(&mut self) {
        match self.case.model {
            Model::Dynamic => match self.case.operation {
                Operation::Div => {
                    div_dyn(
                        black_box(&self.numerator),
                        black_box(&self.divisor),
                        black_box(&mut self.output),
                    );
                }
                Operation::DivRem => {
                    self.numerator.copy_from_slice(&self.numerator_template);
                    div_rem_dyn(
                        black_box(&mut self.numerator),
                        black_box(&self.divisor),
                        black_box(&mut self.output),
                    );
                }
                Operation::Rcp => rcp_dyn(black_box(&self.divisor), black_box(&mut self.output)),
                Operation::KnuthRcp => {
                    if reciprocal_preflight(&self.divisor, &self.output) {
                        rcp_prepared_dyn(
                            black_box(&self.divisor),
                            black_box(&mut self.output),
                            RcpAlg::Knuth,
                        );
                    }
                }
                Operation::BzDiv => {
                    if let Some(req) =
                        division_preflight(&self.numerator, &self.divisor, &mut self.output)
                    {
                        div_prepared_dyn(
                            black_box(&self.numerator),
                            black_box(&self.divisor),
                            black_box(&mut self.output),
                            req,
                            DivAlg::BZ,
                        );
                    }
                }
                Operation::Div21Short => {
                    self.numerator.copy_from_slice(&self.numerator_template);
                    let mut mul = |a: &mut [u64], b: &[u64], o: &mut [u64]| {
                        mul_dyn(a, b, o);
                    };
                    div_2_1(
                        black_box(&mut self.numerator),
                        black_box(&self.divisor),
                        black_box(&mut self.output),
                        &mut self.scratch,
                        &mut mul,
                    );
                }
            },
            Model::Static => match self.case.capacity {
                128 => self.execute_static::<128>(),
                256 => self.execute_static::<256>(),
                512 => self.execute_static::<512>(),
                1024 => self.execute_static::<1024>(),
                2048 => self.execute_static::<2048>(),
                4096 => self.execute_static::<4096>(),
                8192 => self.execute_static::<8192>(),
                16384 => self.execute_static::<16384>(),
                capacity => panic!("unsupported static capacity {capacity}"),
            },
        }
    }

    #[inline(never)]
    fn execute_static<const N: usize>(&mut self) {
        match self.case.operation {
            Operation::Div => {
                div_static::<N>(
                    black_box(&self.numerator),
                    black_box(&self.divisor),
                    black_box(&mut self.output),
                );
            }
            Operation::DivRem => {
                self.numerator.copy_from_slice(&self.numerator_template);
                div_rem_static::<N>(
                    black_box(&mut self.numerator),
                    black_box(&self.divisor),
                    black_box(&mut self.output),
                );
            }
            Operation::Rcp => {
                rcp_static::<N>(black_box(&self.divisor), black_box(&mut self.output))
            }
            Operation::KnuthRcp | Operation::BzDiv | Operation::Div21Short => {
                unreachable!("dynamic-only profile operation")
            }
        }
    }

    fn checksum(&self) -> u64 {
        self.output
            .iter()
            .chain(self.numerator.iter())
            .fold(0u64, |sum, &limb| sum.rotate_left(7) ^ limb)
    }
}

fn deterministic_limbs(len: usize, mut state: u64) -> Vec<u64> {
    let mut limbs = Vec::with_capacity(len);
    for _ in 0..len {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        limbs.push(state);
    }
    if let Some(first) = limbs.first_mut() {
        *first |= 1;
    }
    if let Some(last) = limbs.last_mut() {
        *last |= 1 << 63;
    }
    limbs
}

fn run_for(workload: &mut Workload, duration: Duration) -> (u64, Duration) {
    let start = Instant::now();
    let mut operations = 0u64;
    loop {
        for _ in 0..workload.case.batch {
            workload.execute();
            operations += 1;
        }
        if start.elapsed() >= duration {
            break;
        }
    }
    (operations, start.elapsed())
}

fn print_cases() {
    println!(
        "name\tmodel\toperation\tdivisor_limbs\toutput_limbs\texact_output\tcapacity\texpected_path"
    );
    for case in CASES {
        println!(
            "{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}",
            case.name,
            case.model.label(),
            case.operation.label(),
            case.divisor_limbs,
            case.output_limbs,
            case.exact_output,
            case.capacity,
            case.expected_path
        );
    }
}

fn usage() -> ! {
    eprintln!(
        "usage: div_profile --list | --case NAME [--seconds N] [--warmup-ms N]\n\
         profiles one deterministic end-to-end production dispatcher"
    );
    process::exit(2);
}

fn main() {
    let mut args = env::args().skip(1);
    let mut case_name = None;
    let mut seconds = 3.0f64;
    let mut warmup_ms = 100u64;
    let mut list = false;

    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--list" => list = true,
            "--case" => case_name = args.next(),
            "--seconds" => {
                seconds = args
                    .next()
                    .and_then(|s| s.parse().ok())
                    .unwrap_or_else(|| usage())
            }
            "--warmup-ms" => {
                warmup_ms = args
                    .next()
                    .and_then(|s| s.parse().ok())
                    .unwrap_or_else(|| usage())
            }
            "--bench" => {}
            _ => usage(),
        }
    }

    if list {
        print_cases();
        return;
    }

    let case_name = case_name.unwrap_or_else(|| usage());
    let case = CASES
        .iter()
        .copied()
        .find(|case| case.name == case_name)
        .unwrap_or_else(|| {
            eprintln!("unknown profile case: {case_name}");
            print_cases();
            process::exit(2);
        });
    if !seconds.is_finite() || seconds <= 0.0 {
        usage();
    }

    println!(
        "PROFILE case={} model={} operation={} divisor_limbs={} output_limbs={} exact_output={} capacity={} expected_path={}",
        case.name,
        case.model.label(),
        case.operation.label(),
        case.divisor_limbs,
        case.output_limbs,
        case.exact_output,
        case.capacity,
        case.expected_path,
    );

    let mut workload = Workload::new(case);
    workload.execute();
    if warmup_ms != 0 {
        let _ = run_for(&mut workload, Duration::from_millis(warmup_ms));
    }
    let (operations, elapsed) = run_for(&mut workload, Duration::from_secs_f64(seconds));
    let checksum = black_box(workload.checksum());
    println!(
        "RESULT operations={} elapsed_seconds={:.6} operations_per_second={:.3} checksum={checksum:016x}",
        operations,
        elapsed.as_secs_f64(),
        operations as f64 / elapsed.as_secs_f64(),
    );
}
