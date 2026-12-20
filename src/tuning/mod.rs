//! Performance knobs: the cutoffs, runtime-equation constants and parallel gates that choose
//! among correct algorithms (docs/tuning_system.md). Every knob is declared once in `schema.rs`;
//! build.rs generates an accessor `k::<section>::<knob>()` and a constant
//! `resolved::<section>::<KNOB>` for each. In a normal build an accessor is a `const fn`
//! returning the resolved value. With the `tune` feature it reads a live cell that `set`/`apply`
//! change between calls (never while a library call runs); code that needs a knob in a const
//! context reads `resolved::`, and only tests may: `src/utils` always reads accessors.
//! Doc-hidden and unstable until Phase 3.
//!
//! Without the `std` feature this module is the accessors, the resolved constants, `table` and
//! `hash` alone (static code reads the first three): the schema, the file format and the
//! resolver are the build script's and the tools', and need the heap. build.rs includes those
//! files by path and is compiled with the package's features, so none of them can hold a
//! `cfg(feature)`: the fence is here, on the `mod` lines, and `table` and `hash` stay on `core`.

#[cfg(feature = "std")]
pub mod file;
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

#[cfg(feature = "std")]
const _: () = {
    use crate::utils::mul::{
        BATCH_STATIC_NET_HIDDEN, BATCH_STATIC_NET_IN, BATCH_STATIC_NET_OUT, MID_STATIC_NET_HIDDEN,
        MID_STATIC_NET_IN, MID_STATIC_NET_OUT, MUL_STATIC_NET_HIDDEN, MUL_STATIC_NET_IN,
        MUL_STATIC_NET_OUT,
    };
    assert!(MUL_STATIC_NET_IN == schema::MUL_STATIC_NET.0 as usize);
    assert!(MUL_STATIC_NET_HIDDEN == schema::MUL_STATIC_NET.1 as usize);
    assert!(MUL_STATIC_NET_OUT == schema::MUL_STATIC_NET.2 as usize);
    assert!(MID_STATIC_NET_IN == schema::MID_STATIC_NET.0 as usize);
    assert!(MID_STATIC_NET_HIDDEN == schema::MID_STATIC_NET.1 as usize);
    assert!(MID_STATIC_NET_OUT == schema::MID_STATIC_NET.2 as usize);
    assert!(BATCH_STATIC_NET_IN == schema::BATCH_STATIC_NET.0 as usize);
    assert!(BATCH_STATIC_NET_HIDDEN == schema::BATCH_STATIC_NET.1 as usize);
    assert!(BATCH_STATIC_NET_OUT == schema::BATCH_STATIC_NET.2 as usize);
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
    schema::SCHEMA.iter().find(|x| x.name == s)?.knobs.iter().find(|x| x.name == k)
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
        let (path, text) = item
            .split_once('=')
            .ok_or_else(|| KnobError::Invalid { path: item.into(), msg: "expected `path=value`".into() })?;
        let path = path.trim();
        let (i, k) = index(path).zip(knob(path)).ok_or_else(|| KnobError::Unknown(path.into()))?;
        let invalid = |msg: String| KnobError::Invalid { path: path.into(), msg };
        let parsed = file::parse(&format!("[s]\nk = {}\n", text.trim())).map_err(|e| invalid(e.msg))?;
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
    let (i, k) = index(path).zip(knob(path)).ok_or_else(|| KnobError::Unknown(path.into()))?;
    resolve::check_value(k, v).map_err(|msg| KnobError::Invalid { path: path.into(), msg })?;
    Ok(Handle(match v {
        Value::Table(t) => {
            let two = matches!(k.ty, schema_types::Ty::Table { inputs: 2, .. });
            let rows = if two { resolve::row_index(t) } else { Vec::new() };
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
            let bits = v
                .bits()
                .ok_or_else(|| KnobError::Invalid { path: path.into(), msg: "step functions arrive later".into() })?;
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
        HandleInner::Table(j, t) => TABLE_CELLS[j].store(t as *const _ as *mut _, core::sync::atomic::Ordering::Release),
        HandleInner::Net(j, w) => NET_CELLS[j].store(w as *const _ as *mut _, core::sync::atomic::Ordering::Release),
    }
}
