//! Performance knobs: the cutoffs, runtime-equation constants and parallel gates that choose
//! among correct algorithms (docs/tuning_system.md). Every knob is declared once in `schema.rs`;
//! build.rs generates an accessor `k::<section>::<knob>()` and a constant
//! `resolved::<section>::<KNOB>` for each. In a normal build an accessor is a `const fn`
//! returning the resolved value. With the `tune` feature it reads a live cell that `set`/`apply`
//! change between calls (never while a library call runs); code that needs a knob in a const
//! context reads `resolved::`, and only tests may: `src/utils` always reads accessors.
//! Doc-hidden and unstable until Phase 3.
//!
//! Without the `std` feature this module is the accessors (`k`), the resolved constants
//! (`resolved`), the network dimension constants (`dims`), `TABLE_INIT`, and `table` alone: the
//! reflection arrays (`PATHS`, `RESOLVED_BITS`, `TABLE_OF`, `NET_OF`, `NET_INIT`,
//! `all_accessor_bits`), `hash`, the schema, the file format, and the resolver are gated behind
//! `std`. `build.rs` includes those shared files by path and is compiled with the package's
//! features, so none of them can hold a `cfg(feature)`: the fence is here (and on the generated
//! reflection items), and `table` stays on `core`.

#[cfg(feature = "std")]
pub mod file;
#[cfg(feature = "std")]
pub mod hash;
#[cfg(feature = "std")]
pub mod resolve;
#[cfg(feature = "std")]
pub mod schema;
#[cfg(feature = "std")]
pub mod schema_types;
pub mod table;
#[cfg(feature = "tune")]
pub mod tuner;

include!(concat!(env!("OUT_DIR"), "/tuning.rs"));

#[cfg(feature = "std")]
pub use resolve::Value;
#[cfg(feature = "std")]
use schema_types::{Knob, Section};

// Compile-time cross-check between static dispatcher constants in `utils::mul` and the
// schema-generated `dims::*` constants (runs in both `no_std` and `std` builds).
const _: () = {
    use crate::utils::mul::{
        BATCH_STATIC_NET_HIDDEN, BATCH_STATIC_NET_IN, BATCH_STATIC_NET_OUT, MID_STATIC_NET_HIDDEN,
        MID_STATIC_NET_IN, MID_STATIC_NET_OUT, MUL_STATIC_NET_HIDDEN, MUL_STATIC_NET_IN,
        MUL_STATIC_NET_OUT,
    };
    assert!(MUL_STATIC_NET_IN == dims::mul_static_pick::NET_IN);
    assert!(MUL_STATIC_NET_HIDDEN == dims::mul_static_pick::NET_HIDDEN);
    assert!(MUL_STATIC_NET_OUT == dims::mul_static_pick::NET_OUT);
    assert!(
        dims::mul_static_pick::NET_LEN
            == crate::utils::net::len(MUL_STATIC_NET_IN, MUL_STATIC_NET_HIDDEN, MUL_STATIC_NET_OUT)
    );
    assert!(resolved::mul_static_pick::NET.len() == dims::mul_static_pick::NET_LEN);
    assert!(MID_STATIC_NET_IN == dims::mid_static_pick::NET_IN);
    assert!(MID_STATIC_NET_HIDDEN == dims::mid_static_pick::NET_HIDDEN);
    assert!(MID_STATIC_NET_OUT == dims::mid_static_pick::NET_OUT);
    assert!(
        dims::mid_static_pick::NET_LEN
            == crate::utils::net::len(MID_STATIC_NET_IN, MID_STATIC_NET_HIDDEN, MID_STATIC_NET_OUT)
    );
    assert!(resolved::mid_static_pick::NET.len() == dims::mid_static_pick::NET_LEN);
    assert!(BATCH_STATIC_NET_IN == dims::batch_static_pick::NET_IN);
    assert!(BATCH_STATIC_NET_HIDDEN == dims::batch_static_pick::NET_HIDDEN);
    assert!(BATCH_STATIC_NET_OUT == dims::batch_static_pick::NET_OUT);
    assert!(
        dims::batch_static_pick::NET_LEN
            == crate::utils::net::len(
                BATCH_STATIC_NET_IN,
                BATCH_STATIC_NET_HIDDEN,
                BATCH_STATIC_NET_OUT,
            )
    );
    assert!(resolved::batch_static_pick::NET.len() == dims::batch_static_pick::NET_LEN);
};

/// The schema every knob is declared in.
#[cfg(feature = "std")]
pub fn schema() -> &'static [Section] {
    schema::SCHEMA
}

/// `path`'s index in schema order (the order of `PATHS` and of the live cells).
#[cfg(feature = "std")]
pub fn index(path: &str) -> Option<usize> {
    PATHS.iter().position(|p| *p == path)
}

/// The declaration of the knob at `path` (`section.name`).
#[cfg(feature = "std")]
pub fn knob(path: &str) -> Option<&'static Knob> {
    let (s, k) = path.split_once('.')?;
    schema::SCHEMA
        .iter()
        .find(|x| x.name == s)?
        .knobs
        .iter()
        .find(|x| x.name == k)
}

/// A knob's current value: the resolved value in a normal build, the live one in a tune build.
#[cfg(feature = "std")]
pub fn get(path: &str) -> Option<Value> {
    let (i, k) = (index(path)?, knob(path)?);
    if TABLE_OF[i] != usize::MAX {
        return Some(Value::Table(table_now(TABLE_OF[i]).to_vec()));
    }
    if NET_OF[i] != usize::MAX {
        return Some(Value::Net(net_now(NET_OF[i]).to_vec()));
    }
    Some(Value::from_bits(k.ty, cell_bits(i)))
}

#[cfg(all(feature = "std", not(feature = "tune")))]
fn net_now(j: usize) -> &'static [f32] {
    NET_INIT[j]
}

#[cfg(feature = "tune")]
fn net_now(j: usize) -> &'static [f32] {
    net_cell(j)
}

/// A tune build's live network `j` (the generated accessors read it).
#[cfg(feature = "tune")]
#[inline(always)]
pub fn net_cell(j: usize) -> &'static [f32] {
    *net_cell_ref(j)
}

#[cfg(feature = "tune")]
#[inline(always)]
fn net_cell_ref(j: usize) -> &'static &'static [f32] {
    // SAFETY: every pointer stored in NET_CELLS points at a `&'static [f32]` that is never freed
    // (NET_INIT's entries, or a leaked one from `prepare`).
    unsafe { &*NET_CELLS[j].load(core::sync::atomic::Ordering::Acquire) }
}

#[cfg(all(feature = "std", not(feature = "tune")))]
fn table_now(j: usize) -> &'static [u32] {
    TABLE_INIT[j].t
}

#[cfg(feature = "tune")]
fn table_now(j: usize) -> &'static [u32] {
    table_cell(j).t
}

/// A tune build's live table `j` (the generated table accessors read it).
#[cfg(feature = "tune")]
#[inline(always)]
pub fn table_cell(j: usize) -> &'static table::Table2 {
    // SAFETY: every pointer stored in TABLE_CELLS points at a `Table2` that is never freed
    // (TABLE_INIT's entries, or a leaked one from `prepare`).
    unsafe { &*TABLE_CELLS[j].load(core::sync::atomic::Ordering::Acquire) }
}

#[cfg(all(feature = "std", not(feature = "tune")))]
fn cell_bits(i: usize) -> u64 {
    RESOLVED_BITS[i]
}

#[cfg(feature = "tune")]
fn cell_bits(i: usize) -> u64 {
    CELLS[i].load(core::sync::atomic::Ordering::Relaxed)
}

/// Every knob's current value as `path=value` entries joined by `;`, the form `apply` reads.
#[cfg(feature = "std")]
pub fn spec() -> String {
    PATHS
        .iter()
        .map(|p| format!("{p}={}", get(p).expect("PATHS are knobs").text()))
        .collect::<Vec<_>>()
        .join(";")
}

#[cfg(feature = "std")]
#[derive(Clone, Debug, PartialEq)]
pub enum KnobError {
    Unknown(String),
    Invalid { path: String, msg: String },
}

#[cfg(feature = "std")]
impl core::fmt::Display for KnobError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            KnobError::Unknown(p) => write!(f, "no knob `{p}`"),
            KnobError::Invalid { path, msg } => write!(f, "`{path}`: {msg}"),
        }
    }
}

#[cfg(feature = "std")]
impl core::error::Error for KnobError {}

/// Parses `path=value` entries joined by `;` (whitespace around them ignored), each value written
/// as in a tuning file, into checked values.
#[cfg(feature = "std")]
pub fn parse_spec(spec: &str) -> Result<Vec<(usize, Value)>, KnobError> {
    let mut out = Vec::new();
    for item in spec.split(';').map(str::trim).filter(|s| !s.is_empty()) {
        let (path, text) = item.split_once('=').ok_or_else(|| KnobError::Invalid {
            path: item.into(),
            msg: "expected `path=value`".into(),
        })?;
        let path = path.trim();
        let (i, k) = index(path)
            .zip(knob(path))
            .ok_or_else(|| KnobError::Unknown(path.into()))?;
        let invalid = |msg: String| KnobError::Invalid {
            path: path.into(),
            msg,
        };
        let parsed =
            file::parse(&format!("[s]\nk = {}\n", text.trim())).map_err(|e| invalid(e.msg))?;
        let raw = &parsed.sections[0].entries[0].value;
        let v = resolve::parse_raw(k, raw).map_err(invalid)?;
        resolve::check_value(k, &v).map_err(invalid)?;
        out.push((i, v));
    }
    Ok(out)
}

/// Sets the live value of the knob at `path`, after checking its type and valid range. A table
/// or a network is leaked: readers may still hold the old slice.
#[cfg(feature = "tune")]
pub fn set(path: &str, v: Value) -> Result<(), KnobError> {
    prepare(path, &v).map(install)
}

/// Sets every knob a `parse_spec` string names, or none of them if any entry is invalid.
#[cfg(feature = "tune")]
pub fn apply(spec: &str) -> Result<(), KnobError> {
    for (i, v) in parse_spec(spec)? {
        set(PATHS[i], v)?;
    }
    Ok(())
}

/// Every live value, to put back with `restore`: scalar cells, and table and network slices.
/// Compares by value (slice contents, not pointer addresses) so reinstalling equal tables or
/// networks compares equal.
#[cfg(feature = "tune")]
#[derive(Clone, Debug)]
pub struct Snapshot {
    scalars: Vec<u64>,
    tables: Vec<&'static table::Table2>,
    nets: Vec<&'static &'static [f32]>,
}

#[cfg(feature = "tune")]
impl PartialEq for Snapshot {
    fn eq(&self, other: &Self) -> bool {
        if self.scalars.len() != other.scalars.len()
            || self.tables.len() != other.tables.len()
            || self.nets.len() != other.nets.len()
        {
            return false;
        }
        for i in 0..self.scalars.len() {
            if TABLE_OF[i] == usize::MAX
                && NET_OF[i] == usize::MAX
                && self.scalars[i] != other.scalars[i]
            {
                return false;
            }
        }
        if self.tables != other.tables {
            return false;
        }
        self.nets.iter().zip(&other.nets).all(|(a, b)| {
            a.len() == b.len()
                && a.iter()
                    .zip(b.iter())
                    .all(|(x, y)| x.to_bits() == y.to_bits())
        })
    }
}

#[cfg(feature = "tune")]
impl Eq for Snapshot {}

#[cfg(feature = "tune")]
pub fn snapshot() -> Snapshot {
    let scalars = (0..NKNOBS)
        .map(|i| {
            if TABLE_OF[i] == usize::MAX && NET_OF[i] == usize::MAX {
                cell_bits(i)
            } else {
                0
            }
        })
        .collect();
    let tables = (0..NTABLES).map(table_cell).collect();
    let nets = (0..NNETS).map(net_cell_ref).collect();
    Snapshot {
        scalars,
        tables,
        nets,
    }
}

#[cfg(feature = "tune")]
pub fn restore(s: &Snapshot) {
    for (i, (c, &b)) in CELLS.iter().zip(&s.scalars).enumerate() {
        if TABLE_OF[i] == usize::MAX && NET_OF[i] == usize::MAX {
            c.store(b, core::sync::atomic::Ordering::Relaxed);
        }
    }
    for (c, &p) in TABLE_CELLS.iter().zip(&s.tables) {
        c.store(
            p as *const table::Table2 as *mut table::Table2,
            core::sync::atomic::Ordering::Release,
        );
    }
    for (c, &p) in NET_CELLS.iter().zip(&s.nets) {
        c.store(
            p as *const &'static [f32] as *mut &'static [f32],
            core::sync::atomic::Ordering::Release,
        );
    }
}

/// Puts every live value back to its resolved value.
#[cfg(feature = "tune")]
pub fn reset() {
    let scalars = (0..NKNOBS)
        .map(|i| {
            if TABLE_OF[i] == usize::MAX && NET_OF[i] == usize::MAX {
                RESOLVED_BITS[i]
            } else {
                0
            }
        })
        .collect();
    let tables = (0..NTABLES).map(|j| &TABLE_INIT[j]).collect();
    let nets = (0..NNETS).map(|j| &NET_INIT[j]).collect();
    restore(&Snapshot {
        scalars,
        tables,
        nets,
    });
}

/// The tuner's entry point (`cargo tune`): docs/tuning_system.md, "The command line".
#[cfg(feature = "tune")]
pub fn cli() {
    tuner::cli()
}

#[cfg(feature = "tune")]
#[derive(Clone, Copy)]
enum HandleInner {
    Scalar(usize, u64),
    Table(usize, &'static table::Table2),
    Net(usize, &'static &'static [f32]),
}

/// A knob value ready to install with one store. `prepare` looks its path up (and leaks a copy
/// of a table) on every call, so code that switches between values many times prepares each once.
/// Opaque: can only be constructed by [`prepare`], which validates the knob path and value.
#[cfg(feature = "tune")]
#[derive(Clone, Copy)]
pub struct Handle(HandleInner);

/// Checks `v` as the value of the knob at `path` and prepares it for `install`.
#[cfg(feature = "tune")]
pub fn prepare(path: &str, v: &Value) -> Result<Handle, KnobError> {
    let (i, k) = index(path)
        .zip(knob(path))
        .ok_or_else(|| KnobError::Unknown(path.into()))?;
    resolve::check_value(k, v).map_err(|msg| KnobError::Invalid {
        path: path.into(),
        msg,
    })?;
    Ok(Handle(match v {
        Value::Table(t) => {
            let two = matches!(k.ty, schema_types::Ty::Table { inputs: 2, .. });
            let rows = if two {
                resolve::row_index(t)
            } else {
                Vec::new()
            };
            HandleInner::Table(
                TABLE_OF[i],
                Box::leak(Box::new(table::Table2 {
                    t: Box::leak(t.clone().into_boxed_slice()),
                    rows: Box::leak(rows.into_boxed_slice()),
                })),
            )
        }
        Value::Net(w) => HandleInner::Net(
            NET_OF[i],
            Box::leak(Box::new(&*Box::leak(w.clone().into_boxed_slice()))),
        ),
        v => {
            let bits = v.bits().ok_or_else(|| KnobError::Invalid {
                path: path.into(),
                msg: "step functions arrive later".into(),
            })?;
            HandleInner::Scalar(i, bits)
        }
    }))
}

/// Makes a prepared value the live one: one store.
#[cfg(feature = "tune")]
#[inline]
pub fn install(h: Handle) {
    match h.0 {
        HandleInner::Scalar(i, bits) => CELLS[i].store(bits, core::sync::atomic::Ordering::Relaxed),
        HandleInner::Table(j, t) => TABLE_CELLS[j].store(
            t as *const _ as *mut _,
            core::sync::atomic::Ordering::Release,
        ),
        HandleInner::Net(j, w) => NET_CELLS[j].store(
            w as *const _ as *mut _,
            core::sync::atomic::Ordering::Release,
        ),
    }
}

#[cfg(all(test, feature = "std"))]
mod codegen_tests {
    use super::*;
    use crate::tuning::schema_types::{net_len, Alg, Ty};

    const GENERATED_SRC: &str = include_str!(concat!(env!("OUT_DIR"), "/tuning.rs"));

    #[test]
    fn test_ty_net_helpers_and_boundaries() {
        const SAMPLE: Ty = Ty::Net {
            inputs: 8,
            hidden: 32,
            outputs: 8,
        };
        const SAMPLE_DIMS: Option<(usize, usize, usize)> = SAMPLE.net_dims();
        const SAMPLE_LEN: Option<usize> = SAMPLE.net_len();
        assert_eq!(SAMPLE_DIMS, Some((8, 32, 8)));
        assert_eq!(SAMPLE_LEN, Some(net_len(8, 32, 8)));
        assert_eq!(SAMPLE_LEN, Some(8 * 32 + 32 + 32 * 8 + 8));

        for (i, h, o, want) in [
            (0u16, 0u16, 0u16, 0usize),
            (1, 1, 1, 4),
            (0, 5, 3, 23),
            (5, 0, 3, 3),
            (5, 3, 0, 18),
            (100, 200, 50, 100 * 200 + 200 + 200 * 50 + 50),
        ] {
            let net = Ty::Net {
                inputs: i,
                hidden: h,
                outputs: o,
            };
            assert_eq!(net.net_dims(), Some((i as usize, h as usize, o as usize)));
            assert_eq!(net.net_len(), Some(want));
            assert_eq!(net.net_len(), Some(net_len(i, h, o)));
            assert_eq!(
                net.net_len(),
                Some(crate::utils::net::len(i as usize, h as usize, o as usize))
            );
        }

        static DUMMY_ALGS: &[Alg] = &[Alg { name: "a", min: 0 }];
        for non_net in [
            Ty::Usize,
            Ty::U64,
            Ty::F64,
            Ty::Bool,
            Ty::Table {
                algs: DUMMY_ALGS,
                measure: "n",
                inputs: 1,
            },
        ] {
            assert_eq!(non_net.net_dims(), None, "{non_net:?}");
            assert_eq!(non_net.net_len(), None, "{non_net:?}");
        }
    }

    #[test]
    fn test_dims_cover_all_twelve_networks_and_match_schema() {
        let cases: &[(
            &str,
            (usize, usize, usize, usize),
            (u16, u16, u16),
            usize,
            usize,
        )] = &[
            (
                "mul_pick.net",
                (
                    dims::mul_pick::NET_IN,
                    dims::mul_pick::NET_HIDDEN,
                    dims::mul_pick::NET_OUT,
                    dims::mul_pick::NET_LEN,
                ),
                schema::MUL_NET,
                resolved::mul_pick::NET.len(),
                k::mul_pick::net().len(),
            ),
            (
                "mul_static_pick.net",
                (
                    dims::mul_static_pick::NET_IN,
                    dims::mul_static_pick::NET_HIDDEN,
                    dims::mul_static_pick::NET_OUT,
                    dims::mul_static_pick::NET_LEN,
                ),
                schema::MUL_STATIC_NET,
                resolved::mul_static_pick::NET.len(),
                k::mul_static_pick::net().len(),
            ),
            (
                "mid_pick.net",
                (
                    dims::mid_pick::NET_IN,
                    dims::mid_pick::NET_HIDDEN,
                    dims::mid_pick::NET_OUT,
                    dims::mid_pick::NET_LEN,
                ),
                schema::MID_NET,
                resolved::mid_pick::NET.len(),
                k::mid_pick::net().len(),
            ),
            (
                "mid_static_pick.net",
                (
                    dims::mid_static_pick::NET_IN,
                    dims::mid_static_pick::NET_HIDDEN,
                    dims::mid_static_pick::NET_OUT,
                    dims::mid_static_pick::NET_LEN,
                ),
                schema::MID_STATIC_NET,
                resolved::mid_static_pick::NET.len(),
                k::mid_static_pick::net().len(),
            ),
            (
                "bnm1_pick.net",
                (
                    dims::bnm1_pick::NET_IN,
                    dims::bnm1_pick::NET_HIDDEN,
                    dims::bnm1_pick::NET_OUT,
                    dims::bnm1_pick::NET_LEN,
                ),
                schema::BNM1_NET,
                resolved::bnm1_pick::NET.len(),
                k::bnm1_pick::net().len(),
            ),
            (
                "batch_pick.net",
                (
                    dims::batch_pick::NET_IN,
                    dims::batch_pick::NET_HIDDEN,
                    dims::batch_pick::NET_OUT,
                    dims::batch_pick::NET_LEN,
                ),
                schema::BATCH_NET,
                resolved::batch_pick::NET.len(),
                k::batch_pick::net().len(),
            ),
            (
                "batch_static_pick.net",
                (
                    dims::batch_static_pick::NET_IN,
                    dims::batch_static_pick::NET_HIDDEN,
                    dims::batch_static_pick::NET_OUT,
                    dims::batch_static_pick::NET_LEN,
                ),
                schema::BATCH_STATIC_NET,
                resolved::batch_static_pick::NET.len(),
                k::batch_static_pick::net().len(),
            ),
            (
                "bz_top_pick.net",
                (
                    dims::bz_top_pick::NET_IN,
                    dims::bz_top_pick::NET_HIDDEN,
                    dims::bz_top_pick::NET_OUT,
                    dims::bz_top_pick::NET_LEN,
                ),
                schema::BZ_TOP_NET,
                resolved::bz_top_pick::NET.len(),
                k::bz_top_pick::net().len(),
            ),
            (
                "div_pick.net",
                (
                    dims::div_pick::NET_IN,
                    dims::div_pick::NET_HIDDEN,
                    dims::div_pick::NET_OUT,
                    dims::div_pick::NET_LEN,
                ),
                schema::DIV_NET,
                resolved::div_pick::NET.len(),
                k::div_pick::net().len(),
            ),
            (
                "rect_len.net",
                (
                    dims::rect_len::NET_IN,
                    dims::rect_len::NET_HIDDEN,
                    dims::rect_len::NET_OUT,
                    dims::rect_len::NET_LEN,
                ),
                schema::RECT_LEN_NET,
                resolved::rect_len::NET.len(),
                k::rect_len::net().len(),
            ),
            (
                "series.pick_net",
                (
                    dims::series::PICK_NET_IN,
                    dims::series::PICK_NET_HIDDEN,
                    dims::series::PICK_NET_OUT,
                    dims::series::PICK_NET_LEN,
                ),
                schema::SERIES_NET,
                resolved::series::PICK_NET.len(),
                k::series::pick_net().len(),
            ),
            (
                "ln_pick.net",
                (
                    dims::ln_pick::NET_IN,
                    dims::ln_pick::NET_HIDDEN,
                    dims::ln_pick::NET_OUT,
                    dims::ln_pick::NET_LEN,
                ),
                schema::LN_NET,
                resolved::ln_pick::NET.len(),
                k::ln_pick::net().len(),
            ),
        ];

        // Ensure `cases` exhaustively and uniquely covers every `Ty::Net` knob in `SCHEMA`.
        let mut schema_net_paths: Vec<String> = resolve::flat(schema::SCHEMA)
            .into_iter()
            .filter(|f| matches!(f.knob.ty, Ty::Net { .. }))
            .map(|f| f.path)
            .collect();
        let mut case_paths: Vec<String> = cases.iter().map(|c| c.0.to_string()).collect();
        schema_net_paths.sort();
        case_paths.sort();
        assert_eq!(case_paths, schema_net_paths);
        assert_eq!(NNETS, cases.len());

        for &(path, (di, dh, do_, dlen), (si, sh, so), resolved_len, live_len) in cases {
            let k = knob(path).unwrap_or_else(|| panic!("missing knob {path}"));
            assert_eq!(k.ty.net_dims(), Some((di, dh, do_)), "{path} net_dims");
            assert_eq!(k.ty.net_len(), Some(dlen), "{path} net_len");
            assert_eq!(
                (di, dh, do_),
                (si as usize, sh as usize, so as usize),
                "{path} schema const"
            );
            assert_eq!(dlen, net_len(si, sh, so), "{path} schema net_len");
            assert_eq!(
                dlen,
                crate::utils::net::len(di, dh, do_),
                "{path} utils::net::len"
            );
            assert_eq!(resolved_len, dlen, "{path} resolved slice len");
            assert_eq!(live_len, dlen, "{path} accessor slice len");
        }
    }

    #[test]
    fn test_dims_usable_as_const_generics() {
        let mul_x = [0.0f32; dims::mul_static_pick::NET_IN];
        let mul_pick = crate::utils::net::pick::<
            { dims::mul_static_pick::NET_IN },
            { dims::mul_static_pick::NET_HIDDEN },
            { dims::mul_static_pick::NET_OUT },
            5,
        >(k::mul_static_pick::net(), &mul_x, [true; 5]);
        assert!(mul_pick < 5);

        let mid_x = [0.0f32; dims::mid_static_pick::NET_IN];
        let mid_pick = crate::utils::net::pick::<
            { dims::mid_static_pick::NET_IN },
            { dims::mid_static_pick::NET_HIDDEN },
            { dims::mid_static_pick::NET_OUT },
            3,
        >(k::mid_static_pick::net(), &mid_x, [true; 3]);
        assert!(mid_pick < 3);

        let batch_x = [0.0f32; dims::batch_static_pick::NET_IN];
        let batch_pick = crate::utils::net::pick::<
            { dims::batch_static_pick::NET_IN },
            { dims::batch_static_pick::NET_HIDDEN },
            { dims::batch_static_pick::NET_OUT },
            3,
        >(k::batch_static_pick::net(), &batch_x, [true; 3]);
        assert!(batch_pick < 3);

        // Also exercise the non-`net` knob name (`series.pick_net`).
        let series_x = [0.0f32; dims::series::PICK_NET_IN];
        let series_pick = crate::utils::net::pick::<
            { dims::series::PICK_NET_IN },
            { dims::series::PICK_NET_HIDDEN },
            { dims::series::PICK_NET_OUT },
            3,
        >(k::series::pick_net(), &series_x, [true; 3]);
        assert!(series_pick < 3);
    }

    #[test]
    fn test_two_input_table_accessors_match_table_init() {
        for (path, got) in [
            ("mul.kara", k::mul::kara()),
            ("div_small.dyn_small", k::div_small::dyn_small()),
            ("div_small.dyn_rem_small", k::div_small::dyn_rem_small()),
            ("series.small", k::series::small()),
        ] {
            let idx = index(path).unwrap_or_else(|| panic!("missing table knob {path}"));
            let t_idx = TABLE_OF[idx];
            assert_ne!(t_idx, usize::MAX, "{path} must be a table knob");
            assert_eq!(got, &TABLE_INIT[t_idx], "{path} accessor vs TABLE_INIT");
        }
    }

    #[test]
    fn test_codegen_reflection_gating_and_no_std_surface() {
        let lines: Vec<&str> = GENERATED_SRC.lines().collect();
        let line_of = |prefix: &str| -> usize {
            lines
                .iter()
                .position(|l| l.trim_start().starts_with(prefix))
                .unwrap_or_else(|| panic!("generated tuning.rs missing `{prefix}`"))
        };
        // Collect every contiguous doc-comment / attribute line immediately preceding `idx`.
        let attrs_of = |idx: usize| -> Vec<&str> {
            let mut start = idx;
            while start > 0 {
                let prev = lines[start - 1].trim();
                if prev.starts_with("///") || prev.starts_with("#[") {
                    start -= 1;
                } else {
                    break;
                }
            }
            lines[start..idx].iter().map(|l| l.trim()).collect()
        };

        // Items that MUST be gated behind `#[cfg(feature = "std")]` (OPT-TUNING-09).
        for prefix in [
            "pub const NKNOBS: usize =",
            "pub const PATHS: [&str; NKNOBS] =",
            "pub const RESOLVED_BITS: [u64; NKNOBS] =",
            "pub const TABLE_OF: [usize; NKNOBS] =",
            "pub const NNETS: usize =",
            "pub const NET_OF: [usize; NKNOBS] =",
            "pub static NET_INIT: [&[f32]; NNETS] =",
            "pub fn all_accessor_bits() -> [u64; NKNOBS] {",
        ] {
            let idx = line_of(prefix);
            let attrs = attrs_of(idx);
            assert!(
                attrs.contains(&"#[cfg(feature = \"std\")]"),
                "`{prefix}` must be gated behind `#[cfg(feature = \"std\")]`, attrs={attrs:?}"
            );
        }

        // Live cells MUST be gated behind `#[cfg(feature = "tune")]`.
        for prefix in [
            "pub(crate) static NET_CELLS:",
            "pub(crate) static CELLS:",
            "pub(crate) static TABLE_CELLS:",
        ] {
            let idx = line_of(prefix);
            let attrs = attrs_of(idx);
            assert!(
                attrs.contains(&"#[cfg(feature = \"tune\")]"),
                "`{prefix}` must be gated behind `#[cfg(feature = \"tune\")]`, attrs={attrs:?}"
            );
        }

        // Items that MUST remain un-gated for `#![no_std]`.
        for prefix in [
            "pub const NTABLES: usize =",
            "pub static TABLE_INIT: [crate::tuning::table::Table2; NTABLES] =",
            "pub mod dims {",
            "pub mod resolved {",
            "pub mod k {",
        ] {
            let idx = line_of(prefix);
            let attrs = attrs_of(idx);
            assert!(
                !attrs.iter().any(|a| a.contains("#[cfg(")),
                "`{prefix}` must stay un-gated for no_std, attrs={attrs:?}"
            );
        }

        // `pub mod dims` must stay completely un-gated throughout.
        let dims_start = line_of("pub mod dims {");
        let resolved_start = line_of("pub mod resolved {");
        let dims_body = lines[dims_start..resolved_start].join("\n");
        assert!(
            !dims_body.contains("#[cfg("),
            "`pub mod dims` must contain no cfg gates"
        );

        // Under `not(feature = "tune")`, accessors in `k::` must read `resolved::` directly
        // (and per-table promoted `const TABLE: Table2` for 2-input tables) rather than
        // referencing `NET_INIT` or `TABLE_INIT`, so unused dynamic tables and networks
        // dead-strip cleanly from linked `#![no_std]` binaries.
        let k_start = line_of("pub mod k {");
        let all_bits_start = line_of("pub fn all_accessor_bits()");
        let k_body = lines[k_start..all_bits_start].join("\n");
        assert!(
            !k_body.contains("NET_INIT"),
            "k:: accessors must never reference NET_INIT directly"
        );
        assert!(
            !k_body.contains("TABLE_INIT"),
            "k:: accessors must not borrow TABLE_INIT directly (pins dynamic tables in no_std)"
        );
        assert!(
            k_body.contains("const TABLE: crate::tuning::table::Table2 ="),
            "2-input table accessors must construct a per-table const Table2 from resolved::"
        );
    }
}
