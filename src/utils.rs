// The coefficients keep every digit of their published sources, so they can
// be checked against them; the compiler rounds them.
#![allow(clippy::excessive_precision)]

//-----------------------------------------------------------------------------#
// ---- CRATES (PYTHON)
//-----------------------------------------------------------------------------#
use pyo3::prelude::*;
use pyo3::Borrowed;
use pyo3::types::{PyCapsule, PyDict, PyFloat, PyInt};
use pyo3_polars::{PyDataFrame, PySeries};

//-----------------------------------------------------------------------------#
// ---- CRATES (RUST)
//-----------------------------------------------------------------------------#
use core::f64::consts::{FRAC_1_SQRT_2, LN_2, TAU};
use std::cell::Cell;
use polars::prelude::*;
use polars_arrow::array::{Array, StructArray};
use polars_arrow::ffi::{ArrowArrayStream, ArrowArrayStreamReader};
use rayon::prelude::*;
use rayon::{ThreadPool, ThreadPoolBuilder};
use std::sync::OnceLock;
use fastrand::Rng;
use crate::pyerr::{PMFError, PMFResult};
use crate::constants::{
    ONE_ROW_TRANSPOSE_MIN_COLS, LN_2PI, LN_2PI_LO, EULER_MASCHERONI, CHUNK_SIZE, POW2_63, ATANH_TERMS, ATANH_COEFF, LN_2_LO, ONE_OVER_SQRT_2PI, LN_1P_J64, LN_1P_J64_OFFSET, ATANH_COEFF_8, TEMME_D
};
use crate::special::{beta::beta, betainc::bratio, lbeta::lbeta_dd, lgamma::lgamma, erfc::erfc};

//-----------------------------------------------------------------------------#
// ---- THREAD POOL
//-----------------------------------------------------------------------------#
/// The pool every parallel section in this crate runs on.
///
/// Polars keeps its own rayon pool rather than using the global one, sized from
/// `POLARS_MAX_THREADS`. Submitting to the global pool would therefore mean two
/// live pools of N threads each, and would make `POLARS_MAX_THREADS` a lie for
/// half the library. One pool of our own, read from the same variable, keeps a
/// single knob over the whole process.
static POOL: OnceLock<ThreadPool> = OnceLock::new();

fn pool() -> &'static ThreadPool {
    POOL.get_or_init(|| {
        let threads: usize = std::env::var("RUSTYLAB_MAX_THREADS")
            .or_else(|_| std::env::var("POLARS_MAX_THREADS"))
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .filter(|&n| n > 0)
            .unwrap_or_else(|| std::thread::available_parallelism().map_or(1, |n| n.get()));

        ThreadPoolBuilder::new()
            .num_threads(threads)
            .thread_name(|i| format!("rustylab-{i}"))
            .build()
            .expect("could not build the rustylab thread pool")
    })
}

/// Runs `f` on the crate pool - unless a rayon pool of this crate already owns this thread.
///
/// Nested inside work already on the crate pool (`rvs`, `fsum`), `f` runs where it is:
/// `install`ing again would park this worker while the work migrates, which is how nested
/// pools starve a saturated machine. Any other caller enters the pool - and that includes a
/// `#[polars_expr]` body running on a worker of Polars' pool, because the Python wheel is a
/// separate binary with its own copy of rayon, which `rayon::current_thread_index` here
/// cannot see. Plugin calls short enough not to need the pool skip it before getting here
/// (`moments::expr_work`).
///
/// Under the streaming engine Polars asks plugins not to fan out, but as of polars 1.43 it
/// hands the plugin one morsel at a time, so entering the pool is what keeps a column off
/// the serial path: 0.261s against 2.399s at 8M rows using `betainc`. Revisit if a later
/// version overlaps morsels.
pub fn in_pool<R, F>(f: F) -> R
where
    F: FnOnce() -> R + Send,
    R: Send,
{
    match rayon::current_thread_index() {
        Some(_) => f(),
        None    => pool().install(f),
    }
}

/// GIL-and-pool wrapper for the eager `rvs` entry points.
///
/// `in_pool` is unconditional. `rvs` reaches for `par_chunks_mut(CHUNK_SIZE)`
/// whatever the size, and rayon serves a non-worker caller out of its *global*
/// registry - so skipping the install on the short path would stand a second
/// pool up just to run a single chunk. One pool for the crate means entering it
/// even when there is nothing to split; the injection costs the same either way.
/// 
/// `size` therefore gates only the GIL. Below one chunk the draw is sequential
/// and shorter than the release/acquire wrapped around it - a `norm.rvs()` in a
/// Python loop must stay cheap - and there is no long-running work for another
/// thread to overlap with anyway. `CHUNK_SIZE` is the exact boundary at which
/// `rvs` starts producing a second chunk, so it is the right threshold to reuse.
pub fn rvs_detach<R, F>(py: Python<'_>, size: usize, f: F) -> PMFResult<Vec<R>>
where
    F: FnOnce() -> PMFResult<Vec<R>> + Send,
    R: Send,
{
    if size <= CHUNK_SIZE {
        return in_pool(f);
    }
    py.detach(|| in_pool(f))
}

//-----------------------------------------------------------------------------#
// ---- POLARS HELPER FUNCTIONS
//-----------------------------------------------------------------------------#

/// Every `PolarsError` that can escape a broadcast is a bad argument from the caller's
/// point of view - a non-numeric column, a dtype that will not cast, a frame that will
/// not assemble - so they all land on `PMFError::Value`, which `crate::pyerr` maps to
/// `ValueError`. Defined once here so that `misc::fsum` and
/// `stats::hypothesis_testing::ttest_1samp` share it rather than each keeping a copy.
pub fn polars_value_err(e: PolarsError) -> PyErr {
    PMFError::value(e.to_string()).into()
}

//-----------------------------------------------------------------------------#
// ---- BROADCASTING OVER POLARS SERIES
//-----------------------------------------------------------------------------#

/// A `#[pyfunction]` parameter that accepts either a Python scalar or a `pl.Series`.
pub enum Arg<T> {
    Scalar(T),
    Series(Series),
}

impl<'a, 'py, T> FromPyObject<'a, 'py> for Arg<T>
where
    T: FromPyObject<'a, 'py>,
{
    type Error = PyErr;

    fn extract(ob: Borrowed<'a, 'py, PyAny>) -> PyResult<Self> {
        // Scalar first, so the existing fast path is unchanged. This is unambiguous:
        // `PySeries::extract` needs a `_s` attribute, and `pl.Series` implements
        // neither `__float__` nor `__index__`, so neither type can be mistaken for the other.
        match T::extract(ob) {
            Ok(v) => Ok(Arg::Scalar(v)),
            Err(scalar_err) => match PySeries::extract(ob) {
                Ok(s) => Ok(Arg::Series(s.0)),
                // Neither worked: report the scalar failure, which is the message
                // today's users already see.
                Err(_) => Err(scalar_err.into()),
            },
        }
    }
}

impl<T: BroadcastIn> Arg<T> {
    /// The Series behind this argument, promoting a scalar to a length-1 column so
    /// that every `broadcastN` has exactly one Series path. Never called on the
    /// all-scalar case, which short-circuits before this.
    fn into_series(self) -> Series {
        match self {
            Arg::Series(s) => s,
            Arg::Scalar(v) => {
                // Dtype is already `T::Poly`'s, so `to_ca`'s cast short-circuits.
                ChunkedArray::<T::Poly>::from_vec(PlSmallStr::EMPTY, vec![v]).into_series()
            }
        }
    }

    /// The output name this argument contributes: a Series keeps its own, a
    /// promoted scalar contributes nothing.
    fn name(&self) -> Option<PlSmallStr> {
        match self {
            Arg::Series(s) => Some(s.name().clone()),
            Arg::Scalar(_) => None,
        }
    }
}

/// Resolves the output length of a broadcast over `lens`, the lengths of the
/// *Series* arguments only.
///
/// The rule is NumPy's and polars': a length-1 column broadcasts against
/// anything, every other column must agree on one common length `n`. A
/// disagreement is a user error and has to be reported here, because
/// `Col::get` would otherwise fabricate nulls for the out-of-range tail.
fn broadcast_len(lens: &[usize]) -> PolarsResult<usize> {
    let mut n: Option<usize> = None;
    for &len in lens {
        if len == 1 {
            continue;                       // broadcasts against anything
        }
        match n {
            None => n = Some(len),
            Some(prev) if prev == len => {}
            Some(prev) => polars_bail!(
                ShapeMismatch:
                "cannot broadcast arguments of length {} and {}", prev, len
            ),
        }
    }
    // Every argument was length 1, or there were none: the result is length 1.
    Ok(n.unwrap_or(1))
}

/// An element type an `Arg<T>` can carry, plus how to pull a column of it out of a
/// `Series`.
/// `NumericNative` is required explicitly: the `Native = Self` equality on `Poly` is
/// *not* enough for rustc to prove `Self: NativeType`, which every `PrimitiveArray`
/// method in `Col::get` needs.
pub trait BroadcastIn: NumericNative + Copy + Send + Sync + 'static {
    type Poly: PolarsNumericType<Native = Self>;
    fn to_ca(s: &Series) -> PolarsResult<ChunkedArray<Self::Poly>>;
}

impl BroadcastIn for f64 {
    type Poly = Float64Type;
    fn to_ca(s: &Series) -> PolarsResult<Float64Chunked> {
        let cast: Series = s.cast(&DataType::Float64)?;
        // `rechunk()` returns a Cow, so one chunk is guaranteed afterwards and indexing
        // can skip chunk arithmetic.
        Ok(cast.f64()?.rechunk().into_owned())
    }
}

/// An element type a core function can return.
pub trait BroadcastOut: NumericNative + Copy + Send + Sync + Default + 'static {
    type Poly: PolarsNumericType<Native = Self>;
    fn to_py(self, py: Python<'_>) -> PyResult<Py<PyAny>>;
}

impl BroadcastOut for f64 {
    type Poly = Float64Type;
    fn to_py(self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        Ok(self.into_pyobject(py)?.into_any().unbind())
    }
}

/// Casts `s` to an integer dtype under the "bad element -> null" rule.
///
/// Integer, boolean and null sources go straight through `Series::cast`, which is
/// `CastOptions::NonStrict`: a value that does not fit the target dtype - a negative
/// `Int64` feeding a `u64` parameter, say - already becomes a null, which is exactly what is wanted.
///
/// Float sources are screened element-by-element *first*, so that `2.5`, `NaN` and
/// `inf` become nulls instead of a bare NonStrict cast silently truncating `2.5` to
/// `2`. `f64::fract()` is `NaN` for both `NaN` and `+/-inf`, and `NaN == 0.0` is
/// false, so the single `fract() == 0.0` test covers all three.
fn screen_integral(s: &Series, dt: &DataType, fits: fn(f64) -> bool) -> PolarsResult<Series> {
    if !s.dtype().is_float() {
        return s.cast(dt);
    }
    let floats: Series = s.cast(&DataType::Float64)?;
    let screened: Float64Chunked = Float64Chunked::from_iter_options(
        s.name().clone(),
        floats.f64()?.iter().map(|o| o.filter(|v| fits(*v))),
    );
    screened.into_series().cast(dt)
}

impl BroadcastIn for i64 {
    type Poly = Int64Type;
    fn to_ca(s: &Series) -> PolarsResult<Int64Chunked> {
        // `i64::MAX as f64` rounds *up* to 2^63, which does not fit; compare against
        // 2^63 exclusively instead. `i64::MIN as f64` is exact.
        let cast: Series = screen_integral(s, &DataType::Int64, |v| {
            v.fract() == 0.0 && v >= (i64::MIN as f64) && v < 9_223_372_036_854_775_808.0
        })?;
        Ok(cast.i64()?.rechunk().into_owned())
    }
}

impl BroadcastIn for u64 {
    type Poly = UInt64Type;
    fn to_ca(s: &Series) -> PolarsResult<UInt64Chunked> {
        let cast: Series = screen_integral(s, &DataType::UInt64, |v| {
            v.fract() == 0.0 && v >= 0.0 && v < 18_446_744_073_709_551_616.0
        })?;
        Ok(cast.u64()?.rechunk().into_owned())
    }
}

impl BroadcastOut for i64 {
    type Poly = Int64Type;
    fn to_py(self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        Ok(self.into_pyobject(py)?.into_any().unbind())
    }
}

impl BroadcastOut for u64 {
    type Poly = UInt64Type;
    fn to_py(self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        Ok(self.into_pyobject(py)?.into_any().unbind())
    }
}

/// One resolved argument: a rechunked column read with `stride`.
///
/// There is no `Scalar` variant: `broadcastN` promotes a scalar argument to a
/// length-1 Series, which arrives here as `stride == 0`.
enum Col<'a, T: BroadcastIn> {
    /// One chunk, no nulls - the common case. Plain slice, no validity check.
    Dense { vals: &'a [T], stride: usize },
    /// Has nulls. Chunk count is always 1 here, `to_ca` rechunked.
    Sparse { ca: &'a ChunkedArray<T::Poly>, stride: usize },
}

impl<'a, T: BroadcastIn> Col<'a, T> {
    /// `n` is the resolved length from `broadcast_len`.
    fn new(ca: &'a ChunkedArray<T::Poly>, n: usize) -> PolarsResult<Self> {
        // Decide the broadcast once, here, rather than testing `len() == 1` per
        // element: stride 0 pins every index to slot 0, stride 1 reads 1:1.
        let stride: usize = match ca.len() {
            1 => 0,
            len if len == n => 1,
            len => polars_bail!(
                ShapeMismatch:
                "cannot broadcast Series of length {} against length {}", len, n
            ),
        };
        // `cont_slice` fails iff chunks != 1 or null_count != 0
        Ok(match ca.cont_slice() {
            Ok(vals) => Col::Dense { vals, stride },
            Err(_)   => Col::Sparse { ca, stride },
        })
    }

    #[inline(always)]
    fn get(&self, i: usize) -> Option<T> {
        match self {
            Col::Dense { vals, stride } => {
                let j: usize = i * stride;
                // `new` guarantees j < len for every i < n. Loud in debug, total in
                // release - a panic here would unwind across the plugin's
                // `extern "C"` boundary.
                debug_assert!(j < vals.len(), "Col::new should have rejected this");
                vals.get(j).copied()
            }
            Col::Sparse { ca, stride } => {
                let arr = ca.downcast_get(0)?;   // exactly one chunk after rechunk
                let j: usize = i * stride;
                debug_assert!(j < arr.len(), "Col::new should have rejected this");
                if arr.validity().is_none_or(|b| b.get_bit(j)) {
                    let vals: &[T] = arr.values();  // Buffer<T> derefs to &[T]
                    vals.get(j).copied()
                } else {
                    None                            // input null
                }
            }
        }
    }
}

fn assemble<R: BroadcastOut>(
    name: &str,
    values: Vec<R>,
    null: &[bool],
    any_null: bool,
) -> Series {
    let ca: ChunkedArray<R::Poly> = if !any_null {
        // No-null fast path: zero-copy, takes ownership of the Vec.
        ChunkedArray::<R::Poly>::from_vec(name.into(), values)
    } else {
        ChunkedArray::<R::Poly>::from_iter_options(
            name.into(),
            values
                .into_iter()
                .zip(null.iter().copied())
                .map(|(v, is_null)| (!is_null).then_some(v)),
        )
    };
    ca.into_series()
}

pub fn broadcast1_series<A, R, F>(name: &str, a: &Series, f: F) -> PolarsResult<Series>
where
    A: BroadcastIn,
    R: BroadcastOut,
    F: Fn(A) -> PMFResult<R> + Sync,
{
    let ca: ChunkedArray<A::Poly> = A::to_ca(a)?;
    let n: usize = ca.len();
    let col: Col<'_, A> = Col::new(&ca, n)?;

    // `.ok()` is the design rule applied literally: a core function that errors on
    // one element nulls that element, never the whole column.
    Ok(run_kernel::<R, _>(name, n, |i| col.get(i).and_then(|x| f(x).ok())))
}

pub fn broadcast1<A, R, F>(py: Python<'_>, a: Arg<A>, f: F) -> PyResult<Py<PyAny>>
where
    A: BroadcastIn,
    R: BroadcastOut,
    F: Fn(A) -> PMFResult<R> + Sync + Send,
{
    match a {
        // All-scalar: identical to today, errors and all. No Series is built.
        Arg::Scalar(x) => f(x)?.to_py(py),

        Arg::Series(s) => {
            let name: PlSmallStr = s.name().clone();
            let out: Series = py
                .detach(|| broadcast1_series::<A, R, _>(name.as_str(), &s, f))
                .map_err(polars_value_err)?;
            Ok(PySeries(out).into_pyobject(py)?.into_any().unbind())
        }
    }
}

pub fn broadcast2_series<A, B, R, F>(
    name: &str,
    a: &Series,
    b: &Series,
    f: F,
) -> PolarsResult<Series>
where
    A: BroadcastIn,
    B: BroadcastIn,
    R: BroadcastOut,
    F: Fn(A, B) -> PMFResult<R> + Sync,
{
    let ca_a: ChunkedArray<A::Poly> = A::to_ca(a)?;
    let ca_b: ChunkedArray<B::Poly> = B::to_ca(b)?;

    // The safeguard: resolve and validate before any Col exists.
    let n: usize = broadcast_len(&[ca_a.len(), ca_b.len()])?;

    let col_a: Col<'_, A> = Col::new(&ca_a, n)?;
    let col_b: Col<'_, B> = Col::new(&ca_b, n)?;

    Ok(run_kernel::<R, _>(name, n, |i| match (col_a.get(i), col_b.get(i)) {
        (Some(x), Some(y)) => f(x, y).ok(),
        _ => None,                                  // null in -> null out
    }))
}

pub fn broadcast2<A, B, R, F>(
    py: Python<'_>,
    a: Arg<A>,
    b: Arg<B>,
    f: F,
) -> PyResult<Py<PyAny>>
where
    A: BroadcastIn,
    B: BroadcastIn,
    R: BroadcastOut,
    F: Fn(A, B) -> PMFResult<R> + Sync + Send,
{
    // All-scalar: identical to today, errors and all. No Series is built.
    if let (Arg::Scalar(x), Arg::Scalar(y)) = (&a, &b) {
        return f(*x, *y)?.to_py(py);
    }

    // Output name: the first Series argument in parameter order. At least one
    // exists, or the branch above would have returned.
    let name: PlSmallStr = a.name().or_else(|| b.name()).unwrap_or(PlSmallStr::EMPTY);

    let sa: Series = a.into_series();
    let sb: Series = b.into_series();

    let out: Series = py
        .detach(|| broadcast2_series::<A, B, R, _>(name.as_str(), &sa, &sb, f))
        .map_err(polars_value_err)?;
    Ok(PySeries(out).into_pyobject(py)?.into_any().unbind())
}

pub fn broadcast3_series<A, B, C, R, F>(
    name: &str,
    a: &Series,
    b: &Series,
    c: &Series,
    f: F,
) -> PolarsResult<Series>
where
    A: BroadcastIn,
    B: BroadcastIn,
    C: BroadcastIn,
    R: BroadcastOut,
    F: Fn(A, B, C) -> PMFResult<R> + Sync,
{
    let ca_a: ChunkedArray<A::Poly> = A::to_ca(a)?;
    let ca_b: ChunkedArray<B::Poly> = B::to_ca(b)?;
    let ca_c: ChunkedArray<C::Poly> = C::to_ca(c)?;

    // The safeguard: resolve and validate before any Col exists.
    let n: usize = broadcast_len(&[ca_a.len(), ca_b.len(), ca_c.len()])?;

    let col_a: Col<'_, A> = Col::new(&ca_a, n)?;
    let col_b: Col<'_, B> = Col::new(&ca_b, n)?;
    let col_c: Col<'_, C> = Col::new(&ca_c, n)?;

    Ok(run_kernel::<R, _>(name, n, |i| {
        match (col_a.get(i), col_b.get(i), col_c.get(i)) {
            (Some(x), Some(y), Some(z)) => f(x, y, z).ok(),
            _ => None,                              // null in -> null out
        }
    }))
}

pub fn broadcast3<A, B, C, R, F>(
    py: Python<'_>,
    a: Arg<A>,
    b: Arg<B>,
    c: Arg<C>,
    f: F,
) -> PyResult<Py<PyAny>>
where
    A: BroadcastIn,
    B: BroadcastIn,
    C: BroadcastIn,
    R: BroadcastOut,
    F: Fn(A, B, C) -> PMFResult<R> + Sync + Send,
{
    // All-scalar: identical to today, errors and all. No Series is built.
    if let (Arg::Scalar(x), Arg::Scalar(y), Arg::Scalar(z)) = (&a, &b, &c) {
        return f(*x, *y, *z)?.to_py(py);
    }

    // Output name: the first Series argument in parameter order. At least one
    // exists, or the branch above would have returned.
    let name: PlSmallStr = a
        .name()
        .or_else(|| b.name())
        .or_else(|| c.name())
        .unwrap_or(PlSmallStr::EMPTY);

    let sa: Series = a.into_series();
    let sb: Series = b.into_series();
    let sc: Series = c.into_series();

    let out: Series = py
        .detach(|| broadcast3_series::<A, B, C, R, _>(name.as_str(), &sa, &sb, &sc, f))
        .map_err(polars_value_err)?;
    Ok(PySeries(out).into_pyobject(py)?.into_any().unbind())
}

pub fn broadcast4_series<A, B, C, D, R, F>(
    name: &str,
    a: &Series,
    b: &Series,
    c: &Series,
    d: &Series,
    f: F,
) -> PolarsResult<Series>
where
    A: BroadcastIn,
    B: BroadcastIn,
    C: BroadcastIn,
    D: BroadcastIn,
    R: BroadcastOut,
    F: Fn(A, B, C, D) -> PMFResult<R> + Sync,
{
    let ca_a: ChunkedArray<A::Poly> = A::to_ca(a)?;
    let ca_b: ChunkedArray<B::Poly> = B::to_ca(b)?;
    let ca_c: ChunkedArray<C::Poly> = C::to_ca(c)?;
    let ca_d: ChunkedArray<D::Poly> = D::to_ca(d)?;

    let n: usize = broadcast_len(&[ca_a.len(), ca_b.len(), ca_c.len(), ca_d.len()])?;

    let col_a: Col<'_, A> = Col::new(&ca_a, n)?;
    let col_b: Col<'_, B> = Col::new(&ca_b, n)?;
    let col_c: Col<'_, C> = Col::new(&ca_c, n)?;
    let col_d: Col<'_, D> = Col::new(&ca_d, n)?;

    Ok(run_kernel::<R, _>(name, n, |i| {
        match (col_a.get(i), col_b.get(i), col_c.get(i), col_d.get(i)) {
            (Some(w), Some(x), Some(y), Some(z)) => f(w, x, y, z).ok(),
            _ => None,                              // null in -> null out
        }
    }))
}

pub fn broadcast4<A, B, C, D, R, F>(
    py: Python<'_>,
    a: Arg<A>,
    b: Arg<B>,
    c: Arg<C>,
    d: Arg<D>,
    f: F,
) -> PyResult<Py<PyAny>>
where
    A: BroadcastIn,
    B: BroadcastIn,
    C: BroadcastIn,
    D: BroadcastIn,
    R: BroadcastOut,
    F: Fn(A, B, C, D) -> PMFResult<R> + Sync + Send,
{
    if let (Arg::Scalar(w), Arg::Scalar(x), Arg::Scalar(y), Arg::Scalar(z)) = (&a, &b, &c, &d) {
        return f(*w, *x, *y, *z)?.to_py(py);
    }

    let name: PlSmallStr = a
        .name()
        .or_else(|| b.name())
        .or_else(|| c.name())
        .or_else(|| d.name())
        .unwrap_or(PlSmallStr::EMPTY);

    let sa: Series = a.into_series();
    let sb: Series = b.into_series();
    let sc: Series = c.into_series();
    let sd: Series = d.into_series();

    let out: Series = py
        .detach(|| {
            broadcast4_series::<A, B, C, D, R, _>(name.as_str(), &sa, &sb, &sc, &sd, f)
        })
        .map_err(polars_value_err)?;
    Ok(PySeries(out).into_pyobject(py)?.into_any().unbind())
}

pub fn broadcast5_series<A, B, C, D, E, R, F>(
    name: &str,
    a: &Series,
    b: &Series,
    c: &Series,
    d: &Series,
    e: &Series,
    f: F,
) -> PolarsResult<Series>
where
    A: BroadcastIn,
    B: BroadcastIn,
    C: BroadcastIn,
    D: BroadcastIn,
    E: BroadcastIn,
    R: BroadcastOut,
    F: Fn(A, B, C, D, E) -> PMFResult<R> + Sync,
{
    let ca_a: ChunkedArray<A::Poly> = A::to_ca(a)?;
    let ca_b: ChunkedArray<B::Poly> = B::to_ca(b)?;
    let ca_c: ChunkedArray<C::Poly> = C::to_ca(c)?;
    let ca_d: ChunkedArray<D::Poly> = D::to_ca(d)?;
    let ca_e: ChunkedArray<E::Poly> = E::to_ca(e)?;

    let n: usize = broadcast_len(&[ca_a.len(), ca_b.len(), ca_c.len(), ca_d.len(), ca_e.len()])?;

    let col_a: Col<'_, A> = Col::new(&ca_a, n)?;
    let col_b: Col<'_, B> = Col::new(&ca_b, n)?;
    let col_c: Col<'_, C> = Col::new(&ca_c, n)?;
    let col_d: Col<'_, D> = Col::new(&ca_d, n)?;
    let col_e: Col<'_, E> = Col::new(&ca_e, n)?;

    Ok(run_kernel::<R, _>(name, n, |i| {
        match (col_a.get(i), col_b.get(i), col_c.get(i), col_d.get(i), col_e.get(i)) {
            (Some(v), Some(w), Some(x), Some(y), Some(z)) => f(v, w, x, y, z).ok(),
            _ => None,                              // null in -> null out
        }
    }))
}

pub fn broadcast5<A, B, C, D, E, R, F>(
    py: Python<'_>,
    a: Arg<A>,
    b: Arg<B>,
    c: Arg<C>,
    d: Arg<D>,
    e: Arg<E>,
    f: F,
) -> PyResult<Py<PyAny>>
where
    A: BroadcastIn,
    B: BroadcastIn,
    C: BroadcastIn,
    D: BroadcastIn,
    E: BroadcastIn,
    R: BroadcastOut,
    F: Fn(A, B, C, D, E) -> PMFResult<R> + Sync + Send,
{
    if let (Arg::Scalar(v), Arg::Scalar(w), Arg::Scalar(x), Arg::Scalar(y), Arg::Scalar(z)) =
        (&a, &b, &c, &d, &e)
    {
        return f(*v, *w, *x, *y, *z)?.to_py(py);
    }

    let name: PlSmallStr = a
        .name()
        .or_else(|| b.name())
        .or_else(|| c.name())
        .or_else(|| d.name())
        .or_else(|| e.name())
        .unwrap_or(PlSmallStr::EMPTY);

    let sa: Series = a.into_series();
    let sb: Series = b.into_series();
    let sc: Series = c.into_series();
    let sd: Series = d.into_series();
    let se: Series = e.into_series();

    let out: Series = py
        .detach(|| {
            broadcast5_series::<A, B, C, D, E, R, _>(name.as_str(), &sa, &sb, &sc, &sd, &se, f)
        })
        .map_err(polars_value_err)?;
    Ok(PySeries(out).into_pyobject(py)?.into_any().unbind())
}

/// Grain for the elementwise broadcasts.
///
/// Unlike `constants::CHUNK_SIZE` and `misc::fsum`'s grain, this one is free to vary:
/// `g(i)` depends only on the row index, so no split is observable in the output. Aim
/// for a few tasks per thread - enough for rayon to steal against, coarse enough that
/// the split cost disappears - and let the thread count come from the machine.
#[inline]
pub fn broadcast_grain(n: usize) -> usize {
    const MIN_GRAIN: usize = 1024;
    const MAX_GRAIN: usize = 1 << 16;

    // The pool this work will actually land on: the surrounding one when Polars
    // has already put us on a rayon thread, ours otherwise. Plain
    // `rayon::current_num_threads()` would report the global pool, which is no
    // longer where anything runs.
    let threads: usize = match rayon::current_thread_index() {
        Some(_) => rayon::current_num_threads(),
        None    => pool().current_num_threads(),
    };
    n.div_ceil(threads * 4).clamp(MIN_GRAIN, MAX_GRAIN)
}

/// Buffers, threshold, rayon split and assembly - everything in a broadcast that
/// does not depend on arity. `g(i)` returns the value for row `i`, or `None` for a
/// null: either a null input, or a core function that returned `Err`.
fn run_kernel<R, G>(name: &str, n: usize, g: G) -> Series
where
    R: BroadcastOut,
    G: Fn(usize) -> Option<R> + Sync,
{
    // `R::default()` is the all-zero bit pattern for every f64/i64/u64, so both of
    // these hit Vec's `IsZero` specialization and become `alloc_zeroed` - lazy zero
    // pages, not a memset. That is also why `null` tracks nulls rather than validity:
    // `vec![false; n]` is free, `vec![true; n]` is a memset over n bytes
    let mut values: Vec<R>   = vec![R::default(); n];
    let mut null:  Vec<bool> = vec![false; n];

    // Returns whether this span produced any null, so the caller never has to rescan
    let chunk = |vchunk: &mut [R], nchunk: &mut [bool], base: usize| -> bool {
        let mut any: bool = false;
        for (k, (v, isnull)) in vchunk.iter_mut().zip(nchunk.iter_mut()).enumerate() {
            match g(base + k) {
                Some(y) => *v = y,
                None    => { *isnull = true; any = true; }
            }
        }
        any
    };

    // Small inputs - including every length-1 Series arriving from the expression
    // path - skip rayon's split/join, and the pool handoff, entirely
    let grain: usize = broadcast_grain(n);
    let any_null: bool = if n <= grain {
        chunk(&mut values, &mut null, 0)
    } else {
        // Same par_chunks_mut idiom as every `rvs`, but sized from the machine rather
        // than from a constant. `reduce` folds the has-nulls test into the parallel
        // pass, replacing a serial O(n) scan in `assemble`
        in_pool(|| {
            values
                .par_chunks_mut(grain)
                .zip(null.par_chunks_mut(grain))
                .enumerate()
                .map(|(idx, (vchunk, nchunk))| chunk(vchunk, nchunk, idx * grain))
                .reduce(|| false, |a: bool, b: bool| a | b)
        })
    };

    assemble::<R>(name, values, &null, any_null)
}

/// Two-output twin of `run_kernel`, for `interval`. A null in either half nulls
/// both, so a single `null` buffer covers the pair.
fn run_kernel2<R, G>(name: &str, n: usize, g: G) -> (Series, Series)
where
    R: BroadcastOut,
    G: Fn(usize) -> Option<(R, R)> + Sync,
{
    let mut lo:   Vec<R>    = vec![R::default(); n];
    let mut hi:   Vec<R>    = vec![R::default(); n];
    let mut null: Vec<bool> = vec![false; n];

    // Returns whether this span produced any null, so the caller never has to rescan
    let chunk = |lchunk: &mut [R], hchunk: &mut [R], nchunk: &mut [bool], base: usize| -> bool {
        let mut any: bool = false;
        for (k, ((l, h), isnull)) in lchunk
            .iter_mut()
            .zip(hchunk.iter_mut())
            .zip(nchunk.iter_mut())
            .enumerate()
        {
            match g(base + k) {
                Some((a, b)) => { *l = a; *h = b; }
                None         => { *isnull = true; any = true; }
            }
        }
        any
    };

    // Small inputs - including every length-1 Series arriving from the expression
    // path - skip rayon's split/join entirely
    let grain: usize = broadcast_grain(n);
    let any_null: bool = if n <= grain {
        chunk(&mut lo, &mut hi, &mut null, 0)
    } else {
        // Same par_chunks_mut idiom as every `rvs`, but sized from the machine rather
        // than from a constant. `reduce` folds the has-nulls test into the parallel
        // pass, replacing a serial O(n) scan in `assemble`
        in_pool(|| lo.par_chunks_mut(grain)
            .zip(hi.par_chunks_mut(grain))
            .zip(null.par_chunks_mut(grain))
            .enumerate()
            .map(|(idx, ((lchunk, hchunk), nchunk))| {
                chunk(lchunk, hchunk, nchunk, idx * grain)
            })
            .reduce(|| false, |a: bool, b: bool| a | b))
    };

    (
        assemble::<R>(name, lo, &null, any_null),
        assemble::<R>(name, hi, &null, any_null),
    )
}

pub fn broadcast3_pair_series<A, B, C, R, F>(
    name: &str,
    a: &Series,
    b: &Series,
    c: &Series,
    f: F,
) -> PolarsResult<(Series, Series)>
where
    A: BroadcastIn,
    B: BroadcastIn,
    C: BroadcastIn,
    R: BroadcastOut,
    F: Fn(A, B, C) -> PMFResult<(R, R)> + Sync,
{
    let ca_a: ChunkedArray<A::Poly> = A::to_ca(a)?;
    let ca_b: ChunkedArray<B::Poly> = B::to_ca(b)?;
    let ca_c: ChunkedArray<C::Poly> = C::to_ca(c)?;

    let n: usize = broadcast_len(&[ca_a.len(), ca_b.len(), ca_c.len()])?;

    let col_a: Col<'_, A> = Col::new(&ca_a, n)?;
    let col_b: Col<'_, B> = Col::new(&ca_b, n)?;
    let col_c: Col<'_, C> = Col::new(&ca_c, n)?;

    Ok(run_kernel2::<R, _>(name, n, |i| {
        match (col_a.get(i), col_b.get(i), col_c.get(i)) {
            (Some(x), Some(y), Some(z)) => f(x, y, z).ok(),
            _ => None,                              // null in -> null out
        }
    }))
}

/// Two-output twin of `broadcast3`, for the `interval` of a one-parameter
/// distribution. The all-scalar case returns a Python tuple of two numbers, exactly as
/// today; any Series argument turns it into a tuple of two Series, both named after the
/// first Series argument.
pub fn broadcast3_pair<A, B, C, R, F>(
    py: Python<'_>,
    a: Arg<A>,
    b: Arg<B>,
    c: Arg<C>,
    f: F,
) -> PyResult<Py<PyAny>>
where
    A: BroadcastIn,
    B: BroadcastIn,
    C: BroadcastIn,
    R: BroadcastOut,
    F: Fn(A, B, C) -> PMFResult<(R, R)> + Sync + Send,
{
    // All-scalar: identical to today, errors and all. No Series is built.
    if let (Arg::Scalar(x), Arg::Scalar(y), Arg::Scalar(z)) = (&a, &b, &c) {
        let (lo, hi): (R, R) = f(*x, *y, *z)?;
        return Ok((lo.to_py(py)?, hi.to_py(py)?).into_pyobject(py)?.into_any().unbind());
    }

    let name: PlSmallStr = a
        .name()
        .or_else(|| b.name())
        .or_else(|| c.name())
        .unwrap_or(PlSmallStr::EMPTY);

    let sa: Series = a.into_series();
    let sb: Series = b.into_series();
    let sc: Series = c.into_series();

    let (lo, hi): (Series, Series) = py
        .detach(|| broadcast3_pair_series::<A, B, C, R, _>(name.as_str(), &sa, &sb, &sc, f))
        .map_err(polars_value_err)?;
    Ok((PySeries(lo), PySeries(hi)).into_pyobject(py)?.into_any().unbind())
}

pub fn broadcast4_pair_series<A, B, C, D, R, F>(
    name: &str,
    a: &Series,
    b: &Series,
    c: &Series,
    d: &Series,
    f: F,
) -> PolarsResult<(Series, Series)>
where
    A: BroadcastIn,
    B: BroadcastIn,
    C: BroadcastIn,
    D: BroadcastIn,
    R: BroadcastOut,
    F: Fn(A, B, C, D) -> PMFResult<(R, R)> + Sync,
{
    let ca_a: ChunkedArray<A::Poly> = A::to_ca(a)?;
    let ca_b: ChunkedArray<B::Poly> = B::to_ca(b)?;
    let ca_c: ChunkedArray<C::Poly> = C::to_ca(c)?;
    let ca_d: ChunkedArray<D::Poly> = D::to_ca(d)?;

    let n: usize = broadcast_len(&[ca_a.len(), ca_b.len(), ca_c.len(), ca_d.len()])?;

    let col_a: Col<'_, A> = Col::new(&ca_a, n)?;
    let col_b: Col<'_, B> = Col::new(&ca_b, n)?;
    let col_c: Col<'_, C> = Col::new(&ca_c, n)?;
    let col_d: Col<'_, D> = Col::new(&ca_d, n)?;

    Ok(run_kernel2::<R, _>(name, n, |i| {
        match (col_a.get(i), col_b.get(i), col_c.get(i), col_d.get(i)) {
            (Some(w), Some(x), Some(y), Some(z)) => f(w, x, y, z).ok(),
            _ => None,                              // null in -> null out
        }
    }))
}

/// Two-output twin of `broadcast4`, for `interval`. The all-scalar case returns a
/// Python tuple of two numbers, exactly as today; any Series argument turns it into a
/// tuple of two Series, both named after the first Series argument.
pub fn broadcast4_pair<A, B, C, D, R, F>(
    py: Python<'_>,
    a: Arg<A>,
    b: Arg<B>,
    c: Arg<C>,
    d: Arg<D>,
    f: F,
) -> PyResult<Py<PyAny>>
where
    A: BroadcastIn,
    B: BroadcastIn,
    C: BroadcastIn,
    D: BroadcastIn,
    R: BroadcastOut,
    F: Fn(A, B, C, D) -> PMFResult<(R, R)> + Sync + Send,
{
    // All-scalar: identical to today, errors and all. No Series is built.
    if let (Arg::Scalar(w), Arg::Scalar(x), Arg::Scalar(y), Arg::Scalar(z)) = (&a, &b, &c, &d) {
        let (lo, hi): (R, R) = f(*w, *x, *y, *z)?;
        return Ok((lo.to_py(py)?, hi.to_py(py)?).into_pyobject(py)?.into_any().unbind());
    }

    let name: PlSmallStr = a
        .name()
        .or_else(|| b.name())
        .or_else(|| c.name())
        .or_else(|| d.name())
        .unwrap_or(PlSmallStr::EMPTY);

    let sa: Series = a.into_series();
    let sb: Series = b.into_series();
    let sc: Series = c.into_series();
    let sd: Series = d.into_series();

    let (lo, hi): (Series, Series) = py
        .detach(|| {
            broadcast4_pair_series::<A, B, C, D, R, _>(name.as_str(), &sa, &sb, &sc, &sd, f)
        })
        .map_err(polars_value_err)?;
    Ok((PySeries(lo), PySeries(hi)).into_pyobject(py)?.into_any().unbind())
}

pub fn broadcast5_pair_series<A, B, C, D, E, R, F>(
    name: &str,
    a: &Series,
    b: &Series,
    c: &Series,
    d: &Series,
    e: &Series,
    f: F,
) -> PolarsResult<(Series, Series)>
where
    A: BroadcastIn,
    B: BroadcastIn,
    C: BroadcastIn,
    D: BroadcastIn,
    E: BroadcastIn,
    R: BroadcastOut,
    F: Fn(A, B, C, D, E) -> PMFResult<(R, R)> + Sync,
{
    let ca_a: ChunkedArray<A::Poly> = A::to_ca(a)?;
    let ca_b: ChunkedArray<B::Poly> = B::to_ca(b)?;
    let ca_c: ChunkedArray<C::Poly> = C::to_ca(c)?;
    let ca_d: ChunkedArray<D::Poly> = D::to_ca(d)?;
    let ca_e: ChunkedArray<E::Poly> = E::to_ca(e)?;

    let n: usize = broadcast_len(&[ca_a.len(), ca_b.len(), ca_c.len(), ca_d.len(), ca_e.len()])?;

    let col_a: Col<'_, A> = Col::new(&ca_a, n)?;
    let col_b: Col<'_, B> = Col::new(&ca_b, n)?;
    let col_c: Col<'_, C> = Col::new(&ca_c, n)?;
    let col_d: Col<'_, D> = Col::new(&ca_d, n)?;
    let col_e: Col<'_, E> = Col::new(&ca_e, n)?;

    Ok(run_kernel2::<R, _>(name, n, |i| {
        match (col_a.get(i), col_b.get(i), col_c.get(i), col_d.get(i), col_e.get(i)) {
            (Some(v), Some(w), Some(x), Some(y), Some(z)) => f(v, w, x, y, z).ok(),
            _ => None,                              // null in -> null out
        }
    }))
}

/// Two-output twin of `broadcast5`, for the `interval` of a two-shape distribution. The
/// all-scalar case returns a Python tuple of two numbers, exactly as today; any Series
/// argument turns it into a tuple of two Series, both named after the first Series
/// argument.
pub fn broadcast5_pair<A, B, C, D, E, R, F>(
    py: Python<'_>,
    a: Arg<A>,
    b: Arg<B>,
    c: Arg<C>,
    d: Arg<D>,
    e: Arg<E>,
    f: F,
) -> PyResult<Py<PyAny>>
where
    A: BroadcastIn,
    B: BroadcastIn,
    C: BroadcastIn,
    D: BroadcastIn,
    E: BroadcastIn,
    R: BroadcastOut,
    F: Fn(A, B, C, D, E) -> PMFResult<(R, R)> + Sync + Send,
{
    // All-scalar: identical to today, errors and all. No Series is built.
    if let (Arg::Scalar(v), Arg::Scalar(w), Arg::Scalar(x), Arg::Scalar(y), Arg::Scalar(z)) =
        (&a, &b, &c, &d, &e)
    {
        let (lo, hi): (R, R) = f(*v, *w, *x, *y, *z)?;
        return Ok((lo.to_py(py)?, hi.to_py(py)?).into_pyobject(py)?.into_any().unbind());
    }

    let name: PlSmallStr = a
        .name()
        .or_else(|| b.name())
        .or_else(|| c.name())
        .or_else(|| d.name())
        .or_else(|| e.name())
        .unwrap_or(PlSmallStr::EMPTY);

    let sa: Series = a.into_series();
    let sb: Series = b.into_series();
    let sc: Series = c.into_series();
    let sd: Series = d.into_series();
    let se: Series = e.into_series();

    let (lo, hi): (Series, Series) = py
        .detach(|| {
            broadcast5_pair_series::<A, B, C, D, E, R, _>(
                name.as_str(), &sa, &sb, &sc, &sd, &se, f,
            )
        })
        .map_err(polars_value_err)?;
    Ok((PySeries(lo), PySeries(hi)).into_pyobject(py)?.into_any().unbind())
}

/// Wraps a freshly generated `Vec` as a named `PySeries`, for the `rvs` wrappers.
pub fn vec_to_pyseries<R: BroadcastOut>(name: &str, v: Vec<R>) -> PySeries {
    PySeries(ChunkedArray::<R::Poly>::from_vec(name.into(), v).into_series())
}

//-----------------------------------------------------------------------------#
// ---- ERROR-FREE TRANSFORMATION FUNCTIONS
//-----------------------------------------------------------------------------#
#[inline(always)]
pub fn two_sum(a: f64, b: f64) -> (f64, f64) {
    let s: f64 = a + b;
    let bb: f64 = s - a;
    let err: f64 = (a - (s - bb)) + (b - bb);
    (s, err)
}

#[inline(always)]
pub fn two_prod(a: f64, b: f64) -> (f64, f64) {
    let p: f64 = a * b;
    let err: f64 = f64::mul_add(a, b, -p);
    (p, err)
}

//-----------------------------------------------------------------------------#
// ---- DOUBLE-DOUBLE ARITHMETIC
//-----------------------------------------------------------------------------#
#[inline(always)]
pub fn quick_two_sum(a: f64, b: f64) -> (f64, f64) {
    // Exact only when |a| ≥ |b|, which every call site below guarantees
    let s: f64 = a + b;
    let err: f64 = b - (s - a);
    (s, err)
}

#[inline(always)]
pub fn dd_add(a: (f64, f64), b: (f64, f64)) -> (f64, f64) {
    let (s, e): (f64, f64) = two_sum(a.0, b.0);
    quick_two_sum(s, e + (a.1 + b.1))
}

#[inline(always)]
pub fn dd_neg(a: (f64, f64)) -> (f64, f64) {
    (-a.0, -a.1)
}

#[inline(always)]
pub fn dd_sub(a: (f64, f64), b: (f64, f64)) -> (f64, f64) {
    dd_add(a, dd_neg(b))
}

#[inline(always)]
pub fn dd_mul(a: (f64, f64), b: (f64, f64)) -> (f64, f64) {
    let (p, e): (f64, f64) = two_prod(a.0, b.0);
    quick_two_sum(p, e + (a.0 * b.1 + a.1 * b.0))
}

#[inline(always)]
pub fn dd_div(a: (f64, f64), b: (f64, f64)) -> (f64, f64) {
    // Three corrected quotient digits: enough for the full double-double mantissa
    let q1: f64 = a.0 / b.0;
    let r1: (f64, f64) = dd_sub(a, dd_mul(b, (q1, 0.0)));
    let q2: f64 = r1.0 / b.0;
    let r2: (f64, f64) = dd_sub(r1, dd_mul(b, (q2, 0.0)));
    let q3: f64 = r2.0 / b.0;
    let head: (f64, f64) = quick_two_sum(q1, q2);
    dd_add(head, (q3, 0.0))
}

#[inline(always)]
pub fn dd_sqrt(a: (f64, f64)) -> (f64, f64) {
    // One Newton step on the f64 root, with the residual a − s² taken exactly: enough for the
    // full double-double mantissa. Where that residual would not be exact - a non-finite,
    // non-positive or subnormal a.0, or an s² that overflows - the f64 root is returned as is
    let s: f64 = a.0.sqrt();
    if !(a.0 >= f64::MIN_POSITIVE && a.0 < f64::INFINITY) {
        return (s, 0.0);
    }
    let (p, e): (f64, f64) = two_prod(s, s);
    if !p.is_finite() {
        return (s, 0.0);
    }
    // a.0 − p is exact (Sterbenz: p is within an ulp of a.0)
    let r: f64 = ((a.0 - p) - e + a.1) / (2.0 * s);
    quick_two_sum(s, r)
}

pub fn frexp(x: f64) -> (f64, i32) {
    // Splits a finite x > 0 into (m, e) with m ∈ [0.5, 1) and x = m·2^e
    let bits: u64 = x.to_bits();
    let raw_exp: i32 = ((bits >> 52) & 0x7ff) as i32;

    // Subnormal input: lift into the normal range first (exact), then correct the exponent
    if raw_exp == 0 {
        let (m, e): (f64, i32) = frexp(x * f64::from_bits(0x4350_0000_0000_0000)); // 2^54
        return (m, e - 54);
    }

    let m: f64 = f64::from_bits((bits & 0x800f_ffff_ffff_ffff) | 0x3fe0_0000_0000_0000);
    (m, raw_exp - 1022)
}

pub fn ldexp(x: f64, n: i32) -> f64 {
    // Multiplies by 2^n, exact whenever no overflow or underflow occurs. Split into steps so
    // every factor stays inside the normal range
    let mut result: f64 = x;
    let mut n: i32 = n;

    while n > 1023 {
        result *= f64::from_bits(0x7fe0_0000_0000_0000); // 2^1023
        n -= 1023;
    }

    while n < -1022 {
        result *= f64::from_bits(0x0010_0000_0000_0000); // 2^-1022
        n += 1022;
    }

    result * f64::from_bits((((n + 1023) as u64) & 0x7ff) << 52)
}

pub fn neg_ln_dd(a: (f64, f64)) -> (f64, f64) {
    // -ln(a) for a double-double a > 0, returned as a double-double.
    //
    // Argument reduction a = m·2^e with m ∈ [√½, √2), so that r = (m - 1)/(m + 1) satisfies
    // |r| ≤ 0.1716 and the atanh series converges by a factor r² ≤ 0.0295 per term
    let mut e: i32 = frexp(a.0).1;
    let mut m: (f64, f64) = (ldexp(a.0, -e), ldexp(a.1, -e)); // exponent-only, hence exact

    if m.0 < FRAC_1_SQRT_2 {
        m = (ldexp(m.0, 1), ldexp(m.1, 1));
        e -= 1;
    }

    // ln(m) = 2·atanh(r) = 2·(r + r³/3 + r⁵/5 + …)
    let r: (f64, f64) = dd_div(dd_sub(m, (1.0, 0.0)), dd_add(m, (1.0, 0.0)));
    let r2: (f64, f64) = dd_mul(r, r);
    let mut acc: (f64, f64) = (1.0 / ((2 * ATANH_TERMS + 1) as f64), 0.0);

    for k in (0..ATANH_TERMS).rev() {
        let coeff: (f64, f64) = if k < ATANH_COEFF.len() {
            ATANH_COEFF[k]
        } else {
            (1.0 / ((2 * k + 1) as f64), 0.0)
        };
        acc = dd_add(dd_mul(acc, r2), coeff);
    }

    let ln_m: (f64, f64) = dd_mul((2.0, 0.0), dd_mul(r, acc));
    let ln_a: (f64, f64) = dd_add(ln_m, dd_mul((e as f64, 0.0), (LN_2, LN_2_LO)));

    // Output(s)
    return dd_neg(ln_a);
}

//-----------------------------------------------------------------------------#
// ---- DOUBLE-DOUBLE EXPONENT SUPPORT
//-----------------------------------------------------------------------------#
// A density exponent reaches |ln f| ~ 10³. One f64 holds that to ulp(10³) ~ 2e-13
// absolute, and since d(f)/f = d(ln f) that is ~10³ ulp of the density before `exp`
// is ever called - `exp` itself contributes under half an ulp. Sub-ulp densities
// therefore need the exponent as an unevaluated pair (hi, lo) good to ~66 bits.
// 106 is more than required, so the `lo` limbs below are not renormalised beyond
// what the leading term needs.

// Natural logarithm of a double-double, for v.0 > 0.
//
// Reduce v = m·2^e with m ∈ [1/√2, √2), so that w = (m − 1)/(m + 1) obeys |w| ≤ 0.1716
// and ln m = 2·atanh(w) = 2·Σ w^(2n+1)/(2n+1) converges in ~20 terms. The scaling is by
// a power of two and therefore exact, so the reduction costs nothing, and ln 2 is the
// only irrational constant involved.
// Natural logarithm of a double-double, for v.0 > 0.
//
// Two reductions. First v = m*2^e with m in [1/sqrt(2), sqrt(2)) - exact, since it is a
// power-of-two scaling, so ln 2 is the only irrational constant it introduces. Then m is
// snapped to the nearest node c = 1 + j/64 and
//
//   ln m = ln c + 2*atanh(w),   w = (m - c)/(m + c),   |w| <= 0.0056
//
// with ln c read from `LN_1P_J64`. Without the second reduction |w| would be up to 0.1716
// and the series would converge only as w^2 <= 0.0295 per term - ~16 terms, each needing
// its own `dd_div` to divide by 2n+1. With it, w^2 <= 3.1e-5 and 8 terms with precomputed
// reciprocals suffice, so the whole function performs exactly one division chain.
//
// `c` is exact (an integer scaled by a power of two) and `m.0 - c` is exact by Sterbenz,
// so the node reduction contributes no error of its own. Measured against 60-digit mpmath
// over 300k random inputs spanning the full exponent range: 2.63e-32 relative, against
// 3.20e-32 for the single-stage form this replaces.
pub fn dd_ln(v: (f64, f64)) -> (f64, f64) {
    // Subnormal input: prescale so the exponent field is meaningful and so that the
    // rescaling below cannot overflow
    let (v, bias): ((f64, f64), i32) = if v.0 < f64::MIN_POSITIVE {
        ((ldexp(v.0, 54), ldexp(v.1, 54)), -54)
    } else {
        (v, 0)
    };

    let (m0, mut e): (f64, i32) = frexp(v.0); // v.0 = m0*2^e, m0 in [0.5, 1)
    if m0 < FRAC_1_SQRT_2 {
        e -= 1;
    }

    let m: (f64, f64) = (ldexp(v.0, -e), ldexp(v.1, -e)); // Exact - power of two

    // Node reduction. `m.0 - 1` lies in [-0.2929, 0.4143), so `j` cannot leave -19 ..= 27;
    // the clamp is there so that a table index can never be the thing that panics.
    let j: i32 = (((m.0 - 1.0) * 64.0).round() as i32).clamp(-19, 27);
    let c: f64 = 1.0 + (j as f64) * (1.0 / 64.0);

    let w:  (f64, f64) = dd_div(dd_add(m, (-c, 0.0)), dd_add(m, (c, 0.0)));
    let w2: (f64, f64) = dd_mul(w, w);

    // Horner over the precomputed odd reciprocals - fixed length, no division inside.
    let mut acc: (f64, f64) = ATANH_COEFF_8[ATANH_COEFF_8.len() - 1];
    for k in (0..ATANH_COEFF_8.len() - 1).rev() {
        acc = dd_add(dd_mul(acc, w2), ATANH_COEFF_8[k]);
    }

    let ln_m: (f64, f64) = dd_add(
        LN_1P_J64[(j + LN_1P_J64_OFFSET) as usize],
        dd_mul((2.0, 0.0), dd_mul(w, acc)),
    );

    dd_add(dd_mul(((e + bias) as f64, 0.0), (LN_2, LN_2_LO)), ln_m)
}

// -½·(ln 2π - ln s) - 1/(12s) + 1/(360 s³) - ... as a pair.
//
// Only the logarithmic part needs the extra limb: the asymptotic tail is at most
// 1/(12s) ≤ 2.6e-3 at s = 32, so its own f64 rounding is ~1e-19 - already invisible
// against the ~1e-16 the exponent is being held to. Truncating after the 1/s⁹ term
// costs 691/(360360·s¹¹) < 5e-20 for s ≥ 32.
fn stirling_corr_dd(s: f64) -> (f64, f64) {
    let d: (f64, f64) = dd_add(dd_ln((s, 0.0)), dd_neg((LN_2PI, LN_2PI_LO)));
    let lead: (f64, f64) = (0.5 * d.0, 0.5 * d.1); // Exact - halving

    let inv_s: f64 = 1.0 / s;
    let inv_s2: f64 = inv_s * inv_s;
    let tail: f64 = -inv_s / 12.0
        + inv_s * inv_s2 / 360.0
        - inv_s * inv_s2 * inv_s2 / 1260.0
        + inv_s * inv_s2 * inv_s2 * inv_s2 / 1680.0
        - inv_s * inv_s2 * inv_s2 * inv_s2 * inv_s2 / 1188.0;

    dd_add(lead, (tail, 0.0))
}

// ln( x^s·e^(-x)/Γ(s) ) = s·ln(x) - x - lnΓ(s), as an unevaluated pair, with nothing
// rounded to a single f64 until the caller exponentiates.
//
// Two regimes, and the `x < 32` guard is load-bearing.
// NOTE: on the naive branch the ceiling is `lgamma_s` itself. Held in one f64 it carries
// up to ulp(lnΓ(32))/2 ≈ 5.5e-15 of representation error, i.e. ~42 ulp of density
// (measured). Going below that needs a double-double lnΓ fed in here, not a dd wrapper
// around an already-rounded value.
pub fn log_prefactor_dd(s: f64, x: f64, lgamma_s: (f64, f64)) -> (f64, f64) {
    if s < 32.0 || x < 32.0 {
        let t1: (f64, f64) = dd_mul((s, 0.0), dd_ln((x, 0.0)));
        return dd_add(dd_add(t1, (-x, 0.0)), dd_neg(lgamma_s));
    }

    // s·log1pmx((x - s)/s) + stirling_corr. `t` needs its second limb: the exponent's
    // sensitivity is s·t/(1 + t), so at s ~ 10³ a single-f64 `t` costs hundreds of ulp
    // of density (measured: 852.6 against 0.93). No small-|t| series is needed - the
    // double-double subtraction resolves ln(1 + t) - t down to t²/2 on its own.
    let t: (f64, f64) = dd_div(dd_add((x, 0.0), (-s, 0.0)), (s, 0.0));
    let l1pmx: (f64, f64) = dd_add(dd_ln(dd_add((1.0, 0.0), t)), dd_neg(t));

    dd_add(dd_mul((s, 0.0), l1pmx), stirling_corr_dd(s))
}

// `lgamma_dd` is a pure function of `s`, and every caller in the incomplete-gamma path
// hits it with the same `s` many times in a row: once per element of a broadcast column,
// and once per root-finder evaluation. One entry keyed on the bit pattern is enough, and
// a hit is bit-for-bit the value the uncached path would have produced.
thread_local! {
    static LGAMMA_DD_MEMO: Cell<(u64, f64, f64)> =
        const { Cell::new((u64::MAX, 0.0, 0.0)) };  // u64::MAX is a NaN - never a live key
}

pub fn lgamma_dd(s: f64) -> (f64, f64) {
    let key: u64 = s.to_bits();
    let cached: (u64, f64, f64) = LGAMMA_DD_MEMO.with(|c| c.get());
    if cached.0 == key {
        return (cached.1, cached.2);
    }
    let r: (f64, f64) = lgamma_dd_uncached(s);
    LGAMMA_DD_MEMO.with(|c| c.set((key, r.0, r.1)));
    r
}

// lnΓ(s) as an unevaluated pair, for s > 0.
//
//   lnΓ(s) = lnΓ(z) − ln( s(s+1)···(z−1) ),   z = s + n ≥ 32
//   lnΓ(z) = (z − ½)·ln z − z + ½·ln 2π + stirlerr(z)
//
// The reduction to z ≥ 32 does double duty: it is where the Stirling series is accurate
// to ~3e-17 absolute (≤ 0.14 ulp of density, measured), and it keeps `cloader_stirlerr`
// out of its `n <= 15` table branch, which indexes `SFE[n as usize]` and is therefore
// only valid at integer arguments.
//
// Every factor is formed as `two_sum(s, k)` from the original `s` and an integer counter,
// never by accumulating `z += 1.0`: fl(3.7) + 1 ≠ fl(4.7), and after ~30 factors that
// drift is worth ~64 ulp of density.
pub fn lgamma_dd_uncached(s: f64) -> (f64, f64) {
    // Argument reduction
    let mut n: u32 = 0;
    while s + (n as f64) < 32.0 {
        n += 1;
    }

    let mut prod: (f64, f64) = (1.0, 0.0);
    for k in 0..n {
        prod = dd_mul(prod, two_sum(s, k as f64)); // Exact factor s + k
    }
    let z: (f64, f64) = two_sum(s, n as f64); // Exact z = s + n

    // (z − ½)·ln z − z + ½·ln 2π + stirlerr(z)
    let mut r: (f64, f64) = dd_add(dd_mul(dd_add(z, (-0.5, 0.0)), dd_ln(z)), dd_neg(z));
    r = dd_add(r, (0.5 * LN_2PI, 0.5 * LN_2PI_LO)); // Exact - halving
    r = dd_add(r, (cloader_stirlerr(z.0), 0.0));

    if n == 0 {
        r
    } else {
        dd_add(r, dd_neg(dd_ln(prod)))
    }
}

//-----------------------------------------------------------------------------#
// ---- COMPLEX ARITHMETIC
//-----------------------------------------------------------------------------#
/// A complex number in the layout NumPy's `complex128` uses: the real part,
/// then the imaginary one. Only the arithmetic the crate needs, written for
/// the whole range of `f64`: the modulus is a `hypot`, and division is
/// Smith's, guarded against overflow in the operands near `f64::MAX`.
#[derive(Debug, Clone, Copy, PartialEq)]
#[repr(C)]
pub struct Complex64 {
    pub re: f64,
    pub im: f64,
}

impl Complex64 {
    pub const fn new(re: f64, im: f64) -> Self {
        Self { re, im }
    }

    /// `|z|`, without overflow for parts beyond `√f64::MAX`.
    pub fn norm(self) -> f64 {
        self.re.hypot(self.im)
    }

    /// Either part is NaN.
    pub fn is_nan(self) -> bool {
        self.re.is_nan() || self.im.is_nan()
    }

    /// Both parts are finite.
    pub fn is_finite(self) -> bool {
        self.re.is_finite() && self.im.is_finite()
    }
}

impl std::ops::Add for Complex64 {
    type Output = Self;
    fn add(self, rhs: Self) -> Self {
        Self::new(self.re + rhs.re, self.im + rhs.im)
    }
}

impl std::ops::Sub for Complex64 {
    type Output = Self;
    fn sub(self, rhs: Self) -> Self {
        Self::new(self.re - rhs.re, self.im - rhs.im)
    }
}

impl std::ops::Mul for Complex64 {
    type Output = Self;
    fn mul(self, rhs: Self) -> Self {
        Self::new(
            self.re * rhs.re - self.im * rhs.im,
            self.re * rhs.im + self.im * rhs.re,
        )
    }
}

impl std::ops::Div for Complex64 {
    type Output = Self;
    /// Smith's algorithm: the ratio of the divisor's parts is formed first, so
    /// `c² + d²` is never computed. Its sums still add two terms as large as
    /// the parts themselves, so an operand within a factor of four of overflow
    /// is scaled down first. A zero divisor gives NaN parts.
    fn div(self, rhs: Self) -> Self {
        const BIG: f64 = f64::MAX / 4.0;
        let big = |z: Self| -> bool { z.re.abs().max(z.im.abs()) > BIG };
        let (big_n, big_d): (bool, bool) = (big(self), big(rhs));
        let (sn, sd): (f64, f64) = (if big_n { 0.25 } else { 1.0 }, if big_d { 0.25 } else { 1.0 });
        // `sd / sn`, picked rather than divided: it is exactly 4, 1/4 or 1
        let k: f64 = match (big_n, big_d) { (true, false) => 4.0, (false, true) => 0.25, _ => 1.0 };
        let (a, b, c, d): (f64, f64, f64, f64) = (self.re * sn, self.im * sn, rhs.re * sd, rhs.im * sd);
        if c.abs() >= d.abs() {
            let r: f64 = d / c;
            let den: f64 = c + d * r;
            Self::new((a + b * r) / den * k, (b - a * r) / den * k)
        } else {
            let r: f64 = c / d;
            let den: f64 = c * r + d;
            Self::new((a * r + b) / den * k, (b * r - a) / den * k)
        }
    }
}

//-----------------------------------------------------------------------------#
// ---- SEED DERIVATION HASH FUNCTIONS
//-----------------------------------------------------------------------------#
pub fn splitmix64(mut x: u64) -> u64 {
    // Stage 1: Weyl sequence — spreads sequential inputs across u64 space
    // Constant is floor(2^64 / φ), where φ is the golden ratio
    x = x.wrapping_add(0x9e3779b97f4a7c15);

    // Stage 2 & 3: xorshift-multiply rounds — full avalanche mixing
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d049bb133111eb);
    x ^ (x >> 31)
}

//-----------------------------------------------------------------------------#
// ---- INCOMPLETE BETA HELPER FUNCTIONS
//-----------------------------------------------------------------------------#
pub fn betainc_engine(a: f64, b: f64, x: f64, y: f64, regularized: bool) -> PMFResult<f64> {
    // Engine
    let result: f64 = if x == 0.0 {
        0.0
    } else if y == 0.0 {            // x == 1
        1.0
    } else if a == b && x == 0.5 {
        0.5
    } else {
        // TOMS708 engine: w = I_x(a,b),  w1 = 1 - I_x(a,b) = I_y(b,a).
        let mut w:    f64 = 0.0;
        let mut w1:   f64 = 0.0;
        let mut ierr: i32 = 0;

        bratio(a, b, x, y, &mut w, &mut w1, &mut ierr, false);

        if ierr != 0 && ierr != 11 && ierr != 14 {
            return Err(PMFError::value(format!("bratio() error code {}", ierr)));
        }

        w
    };

    // Output(s)
    if regularized {
        Ok(result)
    } else if result <= 0.0 {
        // I_x(a,b)·B(a,b) = 0. Guarding here is not cosmetic: `result` is 0.0 whenever
        // x == 0.0, and both -inf (through `two_sum`) and `dd_ln(0)` (through `frexp`'s
        // subnormal recursion) are unusable below.
        Ok(0.0)
    } else {
        let ln_beta: (f64, f64) = lbeta_dd(a, b);
        if ln_beta.0 < f64::MIN_EXP as f64 * LN_2 {
            // B(a,b) would underflow; fold ln(result) into the pair and apply the
            // residual after exp, so neither the exponent (magnitude >= 708) nor
            // ln(result) is ever rounded to one f64 before exponentiating.
            let (hi, lo): (f64, f64) = dd_add(dd_ln((result, 0.0)), ln_beta);
            let e: f64 = hi.exp();
            Ok(if e > 0.0 { e.mul_add(lo, e) } else { e })
        } else {
            Ok(result * beta(a, b)?)
        }
    }
}

//-----------------------------------------------------------------------------#
// ---- INCOMPLETE GAMMA HELPER FUNCTIONS
//-----------------------------------------------------------------------------#
/// ζ(2)..ζ(32), used in the small-argument series for `ln Γ(1 + a)`.
const ZETA_2_TO_32: [f64; 31] = [
    1.6449340668482264, // ζ(2)
    1.2020569031595942, // ζ(3)
    1.0823232337111381, // ζ(4)
    1.03692775514337, // ζ(5)
    1.0173430619844492, // ζ(6)
    1.008349277381923, // ζ(7)
    1.0040773561979444, // ζ(8)
    1.0020083928260821, // ζ(9)
    1.000994575127818, // ζ(10)
    1.0004941886041194, // ζ(11)
    1.000246086553308, // ζ(12)
    1.0001227133475785, // ζ(13)
    1.0000612481350588, // ζ(14)
    1.000030588236307, // ζ(15)
    1.0000152822594086, // ζ(16)
    1.0000076371976379, // ζ(17)
    1.000003817293265, // ζ(18)
    1.0000019082127165, // ζ(19)
    1.0000009539620338, // ζ(20)
    1.0000004769329869, // ζ(21)
    1.0000002384505027, // ζ(22)
    1.000000119219926, // ζ(23)
    1.000000059608189, // ζ(24)
    1.0000000298035034, // ζ(25)
    1.0000000149015549, // ζ(26)
    1.0000000074507118, // ζ(27)
    1.000000003725334, // ζ(28)
    1.0000000018626598, // ζ(29)
    1.0000000009313275, // ζ(30)
    1.0000000004656628, // ζ(31)
    1.000000000232831, // ζ(32)
];


// Computes `ln Γ(1 + a)` accurately. For small `|a|` the value is ≈ -γ·a, a
// tiny number that a direct `lgamma(1 + a)` cannot deliver to full *relative*
// accuracy; the series `-γ a + Σ_{k≥2} (-1)^k ζ(k)/k · a^k` does.
pub fn lgam1p(a: f64) -> PMFResult<f64> {
    if a.abs() <= 0.25 {
        // lnΓ(1 + a) = -γ·a + Σ_{k≥2} (-1)^k ζ(k)/k · a^k
        //            = a·(-γ + a·Σ_{k≥2} (-1)^k ζ(k)/k · a^(k-2)).
        // The inner sum is evaluated with Horner's scheme starting from the
        // highest-order term, so the smallest contributions are accumulated
        // first and rounding error does not pile up on the leading terms.
        let mut acc: f64 = 0.0;
        for k in (2..=32).rev() {
            let sign: f64 = if k % 2 == 0 { 1.0 } else { -1.0 };
            let c: f64 = sign * ZETA_2_TO_32[k - 2] / (k as f64);
            acc = acc.mul_add(a, c);
        }
        Ok(a * acc.mul_add(a, -EULER_MASCHERONI))
    } else {
        lgamma(1.0 + a)
    }
}

// Computes `ln(1 + t) - t` accurately, even for small `|t|` where `ln(1 + t) ≈ t`
// and the naive subtraction would lose all significant digits.
pub fn log1pmx(t: f64) -> f64 {
    if t.abs() < 1e-2 {
        // Series:  -t²/2 + t³/3 - t⁴/4 + ...  (well-conditioned for small t)
        let mut term: f64 = -t * t * 0.5; // k = 2 term
        let mut acc: f64 = term;
        let mut k: u32 = 2;
        loop {
            // term_{k+1} = term_k * (-t) * k / (k + 1)
            term *= -t * (k as f64) / (k as f64 + 1.0);
            acc += term;
            if term.abs() <= f64::EPSILON * acc.abs() {
                break;
            }
            k += 1;
        }
        acc
    } else {
        t.ln_1p() - t
    }
}

// `log1pmx` widened for the asymptotic branch: the same quantity, held to ~1e-16 relative
// out to |t| = 0.35 instead of 0.01.
//
// `log1pmx` itself deliberately does not change. It sits inside the accept/reject test of
// `marsaglia_tsang_gamma` (`utils.rs:2551`), so its last bits decide which variates are
// kept - moving them would change every seeded draw from gamma, beta, F, t and chi2, the
// same reproducibility contract `constants::CHUNK_SIZE` is documented to protect. Hence a
// second entry point rather than a wider threshold.
//
// Above |t| = 0.01 the naive `ln(1+t) - t` loses a factor |t|/|log1pmx(t)| ~ 2/|t| to
// cancellation: 4.4e-14 relative at t = 0.01 (measured 1.23e-14), falling to 1.5e-15 by
// t = 0.3. `igam_asymptotic_series` then multiplies the result by `s` before exponentiating,
// which amplifies it tenfold at a = 1e5 - the whole of the 8.79e-14 the Temme branch shows
// without this.
//
// For 0.01 <= |t| < 0.35 the identity ln(1+t) = 2·atanh(u), u = t/(2+t), gives
//
//   log1pmx(t) = 2·atanh(u) - t = -t²/(2+t) + 2·(u³/3 + u⁵/5 + u⁷/7 + …)
//
// since 2u - t = -t²/(2+t) exactly. The cancellation is therefore done in closed form, and
// what is left is a same-sign correction worth under a tenth of the result. |u| <= 0.212
// over that range, so u² <= 0.045 and the sum closes in at most 11 terms - against 31 for
// the plain -t²/2 + t³/3 - t⁴/4 + … series, which matters because `log1pmx` is not the only
// thing this competes with.
pub fn log1pmx_wide(t: f64) -> f64 {
    // Below the original threshold the two agree by construction.
    if t.abs() < 1e-2 {
        return log1pmx(t);
    }

    // Beyond 0.35 the cancellation is mild - |t|/|log1pmx(t)| < 7.1, i.e. under 8 ulp - and
    // the band this serves never reaches it anyway: |σ| < 0.3 for s <= 200, and
    // |σ| < 4.5/√s <= 0.3182 above.
    if t.abs() >= 0.35 {
        return t.ln_1p() - t;
    }

    let u:    f64 = t / (2.0 + t);
    let u2:   f64 = u * u;
    let lead: f64 = -t * t / (2.0 + t);   // = 2u - t, formed without ever cancelling

    // Σ_{k≥1} 2·u^(2k+1)/(2k+1), by the ratio u²·(2k-1)/(2k+1) between consecutive terms.
    let mut term: f64 = 2.0 * u * u2 / 3.0;
    let mut acc:  f64 = term;
    let mut k:    f64 = 1.0;
    loop {
        k += 1.0;
        term *= u2 * (2.0 * k - 1.0) / (2.0 * k + 1.0);
        acc += term;
        // Tested against the total, not against `acc`: the correction is a small part of
        // the answer, so stopping on its own magnitude would stop far later than needed.
        if term.abs() <= f64::EPSILON * (lead + acc).abs() {
            break;
        }
    }

    lead + acc
}

// Regularized upper incomplete gamma `Q(s, x)` via DLMF 8.7.3, computed
// directly (no `1 - P`). 
pub fn igamc_series(s: f64, x: f64, lgamma_s: (f64, f64)) -> PMFResult<f64> {
    let logx: f64 = x.ln();
 
    // 1 - x^s/Γ(1+s), via expm1 so the (small) exponent doesn't cancel.
    let term1: f64 = -(s.mul_add(logx, -lgam1p(s)?)).exp_m1();
 
    // Σ_{n≥1} (-x)^n / (n!·(s+n))
    let mut fac: f64 = 1.0; // (-x)^n / n!
    let mut sum: f64 = 0.0;
    let mut n: u64 = 1;
    loop {
        fac *= -x / n as f64;
        let t: f64 = fac / (s + n as f64);
        sum += t;
        if t.abs() <= f64::EPSILON * sum.abs() || n > 400 {
            break;
        }
        n += 1;
    }
 
    // prefactor x^s/Γ(s) = exp(s·ln x − lnΓ(s)), lnΓ's second limb applied after
    // exp
    let e: f64 = s.mul_add(logx, -lgamma_s.0).exp();
    let pref: f64 = if e > 0.0 && e.is_finite() {
        e.mul_add(-lgamma_s.1, e) // e·(1 − lo) = exp(hi − lo)
    } else {
        e
    };
    Ok(term1 - pref * sum)
}

// Branch predicate for the uniform asymptotic expansion, on cephes' thresholds. Outside
// this band the series and the continued fraction are both cheap and at least as accurate;
// inside it they need O(sqrt(s)) terms - 8222 at s = 1e6, 821137 at s = 1e10 (measured) -
// where the expansion is a fixed ~12.
//
// The band never reaches x <= 1.1, so it cannot shadow `igamc_series`: s > 20 together
// with |x - s|/s < 0.3 already forces x > 14.
#[inline]
pub fn igam_use_asymptotic(s: f64, x: f64) -> bool {
    let absxma_a: f64 = (x - s).abs() / s;
    (s > 20.0 && s <= 200.0 && absxma_a < 0.3) || (s > 200.0 && absxma_a < 4.5 / s.sqrt())
}

// Temme's uniform asymptotic expansion, DLMF 8.12.7:
//
//   Q(s, x) ~ ½·erfc( η·√(s/2)) + (e^(-s·η²/2)/√(2πs))·S(s, η)
//   P(s, x) ~ ½·erfc(-η·√(s/2)) - (e^(-s·η²/2)/√(2πs))·S(s, η)
//   ½·η² = λ - 1 - ln λ = -log1pmx(σ),   λ = x/s,   σ = (x - s)/s,   sign η = sign σ
//   S(s, η) = Σ_k c_k(η)/s^k,   c_k(η) = Σ_n TEMME_D[k][n]·η^n
//
// `η` is used only as a polynomial argument and for a sign. The two quantities that carry
// the value — the erfc argument and the Gaussian — are formed from `log1pmx` directly:
// |η|·√(s/2) = √(-s·log1pmx(σ)) and e^(-s·η²/2) = e^(s·log1pmx(σ)). Going through `η·η`
// instead would square away half the digits `log1pmx` exists to protect, and at s = 1e10
// that alone costs three orders of magnitude (3.4e-11 measured, against 8.8e-14 this way).
//
// Both tails are computed directly, so `1 - P` is never formed anywhere in the band.
#[allow(clippy::needless_range_loop)] // the index walks several arrays in lockstep
pub fn igam_asymptotic_series(s: f64, x: f64, upper: bool) -> PMFResult<f64> {
    let sigma: f64 = (x - s) / s;
    let l1pmx: f64 = log1pmx_wide(sigma);      // = -η²/2, and <= 0

    let eta_abs: f64 = (-2.0 * l1pmx).sqrt();
    let eta: f64 = if sigma < 0.0 { -eta_abs } else { eta_abs };

    let sgn: f64 = if upper { 1.0 } else { -1.0 };

    // ½·erfc(sgn·η·√(s/2)), magnitude taken from `l1pmx` rather than from `η`.
    let z: f64 = (-s * l1pmx).sqrt();
    let res: f64 = 0.5 * erfc(if sgn * eta < 0.0 { -z } else { z })?;

    let mut sum:  f64 = 0.0;
    let mut afac: f64 = 1.0;
    let mut prev: f64 = f64::INFINITY;

    for k in 0..TEMME_D.len() {
        // c_k(η) in ascending powers, stopped as soon as a term falls under the running
        // value — at the |η| ≤ 0.36 this band allows, that is typically 6-8 of the 25.
        let mut ck: f64 = TEMME_D[k][0];
        let mut ep: f64 = 1.0;
        for n in 1..TEMME_D[k].len() {
            ep *= eta;
            let t: f64 = TEMME_D[k][n] * ep;
            ck += t;
            if t.abs() < f64::EPSILON * ck.abs() {
                break;
            }
        }

        let term: f64 = ck * afac;

        // Asymptotic, not convergent. Once the terms stop shrinking the expansion has hit
        // its own accuracy floor for this (s, η) and continuing makes the answer worse —
        // so this is an exit, not a failure, and there is no error path here.
        if term.abs() > prev {
            break;
        }
        sum += term;
        if term.abs() < f64::EPSILON * sum.abs() {
            break;
        }
        prev = term.abs();
        afac /= s;
    }

    Ok(res + sgn * (s * l1pmx).exp() * sum / (TAU * s).sqrt())
}

// One Newton step on  g(u) = ln P(a, e^u) − ln p  in u = ln x, for x ≤ 1.1, shared by
// gammaincinv (p = y) and gammainccinv (p = 1 − y, formed exactly by the caller):
//   P(a, x) = x^a/Γ(1+a) · (1 + a·S(x)),   S(x) = Σ_{n≥1} (-x)^n / (n!·(a+n))   (DLMF 8.7.1)
//   g(u)    = a·u − ln p − lnΓ(1+a) + ln1p(a·S(x))
// a·u and ln p are each of size ~|ln p| and cancel, together with the small lnΓ(1+a), to
// g ≈ 0. That sum is formed in double-double, so what error is left comes from the small
// f64 parts (lgam1p, ln1p(a·S)), ~ε·a absolute. Divided by g'(u) = O(a), that is ~ε in
// ln x instead of ~ε/a.
//
// `ln_p` is ln p as a double-double pair; `p` is its f64 value, needed only for g'(u).
pub fn gammainc_inv_polish(a: f64, x: f64, ln_p: (f64, f64), p: f64, ln_gamma_a: (f64, f64)) -> PMFResult<f64> {
    // lnΓ(1 + a): the dedicated series keeps relative accuracy for a ≤ 1/4, where
    // lnΓ(a) + ln a would cancel; above that the double-double pair is the better one.
    let ln_g1p: (f64, f64) = if a <= 0.25 {
        (lgam1p(a)?, 0.0)
    } else {
        dd_add(ln_gamma_a, dd_ln((a, 0.0)))
    };
    let u:   (f64, f64) = dd_ln((x, 0.0));
    let big: (f64, f64) = dd_sub(dd_sub(dd_mul((a, 0.0), u), ln_p), ln_g1p);

    // S(x), alternating; x ≤ 1.1 keeps every term below 1.1 so the cancellation is mild.
    let mut fac: f64 = 1.0;
    let mut s:   f64 = 0.0;
    let mut n:   f64 = 1.0;
    loop {
        fac *= -x / n;
        let t: f64 = fac / (a + n);
        s += t;
        if t.abs() <= f64::EPSILON * s.abs() || n > 60.0 {
            break;
        }
        n += 1.0;
    }
    let g: f64 = big.0 + (big.1 + (a * s).ln_1p());

    // g'(u) = x·dens(x)/P(x), with dens the Gamma(a, 1) density and P = p at the root.
    // First-order only, so plain f64 suffices; formed as x^a·e^(-x)/Γ(a) directly so tiny x
    // cannot overflow the x^(a-1) factor.
    let gp: f64 = (a * x.ln() - x - ln_gamma_a.0).exp() / p;
    if !(gp > 0.0 && gp.is_finite()) {
        return Ok(x);
    }

    let un: (f64, f64) = dd_sub(u, (g / gp, 0.0));
    let e:  f64 = un.0.exp();
    Ok(if e > 0.0 && e.is_finite() { e.mul_add(un.1, e) } else { x })
}

pub fn gammainc_engine(s: f64, x: f64, lgamma_s: (f64, f64)) -> PMFResult<(f64, f64)> {
    // x == 0  =>  P(s, 0) = 0. The prefactor is unused by callers at x = 0
    // (the density there is 0), so a sentinel is returned.
    if x == 0.0 {
        return Ok((0.0, f64::NEG_INFINITY));
    }

    // Shared, cancellation-free prefactor — computed once, reused by both the
    // series/continued-fraction value and (by the caller) the density.
    // The residual has to survive to the exponentiation: `pref` scales every branch
    // below, and exp() of a single f64 exponent is capped at |log_pref|·ε - over 1200
    // ulp at the far end of the (s, x) range.
    let log_pref_dd: (f64, f64) = log_prefactor_dd(s, x, lgamma_s);
    let log_pref: f64 = log_pref_dd.0;

    let e: f64 = log_pref.exp();
    let pref: f64 = if e > 0.0 && e.is_finite() {
        e.mul_add(log_pref_dd.1, e) // e·(1 + lo) = exp(hi + lo)
    } else {
        e // Under/overflowed: the residual cannot be applied, and is worth nothing there
    };
 
    let result: f64 = if igam_use_asymptotic(s, x) {
        // Uniform asymptotic expansion (DLMF 8.12.7) — a fixed ~12 terms where the series
        // below would need O(sqrt(s)).
        igam_asymptotic_series(s, x, false)?

    } else if x <= s + 1.0 {
        // Series expansion for the lower incomplete gamma (x <= s + 1).
        let mut sum:  f64 = 1.0 / s;
        let mut cs:   f64 = 0.0;
        let mut term: f64 = sum;
        let mut fi:   f64 = 1.0;
        let mut r:    f64 = x / (s + fi);   // ratio to the next term - one divide per iteration
        // Safety net only. The series needs ~8.2*sqrt(s) terms at x ~= s (measured:
        // 8222 at s = 1e6, 821137 at s = 1e10), so any cap that a real input can reach
        // is a truncation, not a guard - and a truncated partial sum is indistinguishable
        // from a converged one at the call site. Hitting this is a bug, so it errors.
        const MAX_TERMS: u64 = 2_000_000;
        let mut n: u64 = 1;

        loop {
            term *= r;

            // Kahan-Babuska-Neumaier. Every term is > 0, so `sum` is monotone and the
            // second-level compensation the previous revision carried has nothing to correct.
            let t: f64 = sum + term;
            cs += if sum.abs() >= term.abs() { (sum - t) + term } else { (term - t) + sum };
            sum = t;

            fi += 1.0;
            r = x / (s + fi);               // reused as the next multiplier AND the tail ratio

            // Geometric tail bound  term*r/(1 - r) < eps*|sum|, rearranged so `1 - r` multiplies
            // instead of divides.
            let comp: f64 = sum + cs;
            if r < 1.0 && term * r <= f64::EPSILON * comp.abs() * (1.0 - r) {
                break;
            }

            // Loop counter control
            if n > MAX_TERMS {
                return Err(PMFError::convergence(
                    "incomplete gamma series failed to converge.",
                    Some(n as usize),
                    Some(x),
                ));
            }
            n += 1;
        }
        let sum_compensated: f64 = sum + cs;
        sum_compensated * pref
 
    } else {
        // Continued fraction (Lentz's algorithm) for the upper incomplete gamma
        // (x > s + 1), converted to the lower tail by complement.
        let mut b: f64 = x + 1.0 - s;
        let mut c: f64 = 1.0 / f64::MIN_POSITIVE;
        let mut d: f64 = 1.0 / b;
        let mut h: f64 = d;
        let mut fi: f64 = 1.0; // Counter carried as f64
        // Safety net only. Lentz needs ~1.9*sqrt(s) iterations at x ~= s (measured:
        // 19276 at s = 1e10). Hitting this cap is a bug, so it errors rather than
        // returning the partial convergent.
        const MAX_TERMS: u64 = 1_000_000;
        let mut n: u64 = 1;
 
        loop {
            let an: f64 = fi * (s - fi);
            b += 2.0;
            d = an * d + b;
            if d.abs() < f64::MIN_POSITIVE {
                d = f64::MIN_POSITIVE;
            }
            c = b + an / c;
            if c.abs() < f64::MIN_POSITIVE {
                c = f64::MIN_POSITIVE;
            }
            d = 1.0 / d;
            let delta: f64 = d * c;
            h *= delta;
            if (1.0 - delta).abs() < f64::EPSILON * delta.abs().max(1.0) {
                break;
            }
            fi += 1.0;

            // Loop counter control
            if n > MAX_TERMS {
                return Err(PMFError::convergence(
                    "incomplete gamma continued fraction failed to converge.",
                    Some(n as usize),
                    Some(x),
                ));
            }
            n += 1;
        }
 
        // Upper incomplete gamma, then convert to the lower incomplete gamma.
        let upper: f64 = h * pref;
        1.0 - upper
    };
 
    return Ok((result, log_pref))
}

pub fn gammainc_with_lg(s: f64, x: f64, regularized: bool, lgamma_s: (f64, f64)) -> PMFResult<f64> {
    let (result, _log_pref) = gammainc_engine(s, x, lgamma_s)?;

    if regularized {
        return Ok(result);
    } else if result <= 0.0 {
        return Ok(0.0);
    } else {
        // lnΓ(s) is already held as a (hi, lo) pair, and `result.ln()` would round its
        // own value into one f64 before the sum - |ln result|·eps/2, 5.5e-14 absolute
        // where the exponent nears -690, against the ~2.3e-13 the dropped limb costs at
        // s = 500. `dd_ln` keeps that limb too, so the only error left in the exponent
        // is `result`'s own, and the residual is applied after exp rather than folded
        // into it. `result > 0.0` is guaranteed by the arm above, which is what `dd_ln`
        // needs.
        let (hi, lo): (f64, f64) = dd_add(dd_ln((result, 0.0)), lgamma_s);
        let e: f64 = hi.exp();
        return Ok(if e > 0.0 && e.is_finite() {
            e.mul_add(lo, e)
        } else {
            e
        });
    }
}

pub fn gammaincc_engine(s: f64, x: f64, lgamma_s: (f64, f64)) -> PMFResult<(f64, f64)> {
    // x == 0  =>  Q(s, 0) = 1. The prefactor is unused by callers at x = 0
    // (the density there is 0), so a sentinel is returned.
    if x == 0.0 {
        return Ok((1.0, f64::NEG_INFINITY));
    }

    // Shared, cancellation-free prefactor — computed once, reused by both the
    // series/continued-fraction value and (by the caller) the density.
    // The residual has to survive to the exponentiation: `pref` scales every branch
    // below, and exp() of a single f64 exponent is capped at |log_pref|·ε - over 1200
    // ulp at the far end of the (s, x) range.
    let log_pref_dd: (f64, f64) = log_prefactor_dd(s, x, lgamma_s);
    let log_pref: f64 = log_pref_dd.0;

    let e: f64 = log_pref.exp();
    let pref: f64 = if e > 0.0 && e.is_finite() {
        e.mul_add(log_pref_dd.1, e) // e·(1 + lo) = exp(hi + lo)
    } else {
        e // Under/overflowed: the residual cannot be applied, and is worth nothing there
    };

    let result: f64 = if igam_use_asymptotic(s, x) {
        // Uniform asymptotic expansion (DLMF 8.12.7). Returns Q directly, so the
        // `1 - P` the `1.1 < x <= s` band below relies on is never formed in this range.
        igam_asymptotic_series(s, x, true)?

    } else if x <= 1.1 {
        // Direct upper-tail series (DLMF 8.7.3) — avoids forming 1 - P where
        // the cancellation would otherwise destroy the deep tail.
        igamc_series(s, x, lgamma_s)?

    } else if x > s + 1.0 {
        // Continued fraction (Lentz's algorithm) for the upper incomplete gamma
        // — returns Q directly.
        let mut b: f64 = x + 1.0 - s;      // x > s + 1  =>  b > 2, bounded away from 0
        let mut c: f64 = 1.0 / f64::MIN_POSITIVE;
        let mut d: f64 = 1.0 / b;
        let mut h: f64 = d;
        let mut fi: f64 = 1.0; // Counter carried as f64
        // Safety net only. Lentz needs ~1.9*sqrt(s) iterations at x ~= s (measured:
        // 19276 at s = 1e10). Hitting this cap is a bug, so it errors rather than
        // returning the partial convergent.
        const MAX_TERMS: u64 = 1_000_000;
        let mut n: u64 = 1;

        loop {
            let an: f64 = fi * (s - fi);
            b += 2.0;
            d = an * d + b;
            if d.abs() < f64::MIN_POSITIVE {
                d = f64::MIN_POSITIVE;
            }
            c = b + an / c;
            if c.abs() < f64::MIN_POSITIVE {
                c = f64::MIN_POSITIVE;
            }
            d = 1.0 / d;
            let delta: f64 = d * c;
            h *= delta;
            if (1.0 - delta).abs() < f64::EPSILON * delta.abs().max(1.0) {
                break;
            }
            fi += 1.0;

            // Loop counter control
            if n > MAX_TERMS {
                return Err(PMFError::convergence(
                    "incomplete gamma continued fraction failed to converge.",
                    Some(n as usize),
                    Some(x),
                ));
            }
            n += 1;
        }

        // Value of the upper incomplete gamma.
        h * pref

    } else {
        // Band 1.1 < x <= s + 1: lower-incomplete-gamma series, then Q = 1 - P.
        let mut sum:  f64 = 1.0 / s;
        let mut cs:   f64 = 0.0;
        let mut term: f64 = sum;
        let mut fi:   f64 = 1.0;
        let mut r:    f64 = x / (s + fi);   // ratio to the next term - one divide per iteration
        // Safety net only. The series needs ~8.2*sqrt(s) terms at x ~= s (measured:
        // 8222 at s = 1e6, 821137 at s = 1e10), so any cap that a real input can reach
        // is a truncation, not a guard - and a truncated partial sum is indistinguishable
        // from a converged one at the call site. Hitting this is a bug, so it errors.
        const MAX_TERMS: u64 = 2_000_000;
        let mut n: u64 = 1;

        loop {
            term *= r;

            // Kahan-Babuska-Neumaier. Every term is > 0, so `sum` is monotone and the
            // second-level compensation the previous revision carried has nothing to correct.
            let t: f64 = sum + term;
            cs += if sum.abs() >= term.abs() { (sum - t) + term } else { (term - t) + sum };
            sum = t;

            fi += 1.0;
            r = x / (s + fi);               // reused as the next multiplier AND the tail ratio

            // Geometric tail bound  term*r/(1 - r) < eps*|sum|, rearranged so `1 - r` multiplies
            // instead of divides.
            let comp: f64 = sum + cs;
            if r < 1.0 && term * r <= f64::EPSILON * comp.abs() * (1.0 - r) {
                break;
            }

            // Loop counter control
            if n > MAX_TERMS {
                return Err(PMFError::convergence(
                    "incomplete gamma series failed to converge.",
                    Some(n as usize),
                    Some(x),
                ));
            }
            n += 1;
        }
        let sum_compensated: f64 = sum + cs;
        1.0 - sum_compensated * pref
    };

    Ok((result, log_pref))
}

pub fn gammaincc_with_lg(s: f64, x: f64, regularized: bool, lgamma_s: (f64, f64)) -> PMFResult<f64> {
    let (result, _log_pref) = gammaincc_engine(s, x, lgamma_s)?;
 
    if regularized {
        return Ok(result);
    } else if result <= 0.0 {
        return Ok(0.0);
    } else {
        // lnΓ(s) is already held as a (hi, lo) pair, and `result.ln()` would round its
        // own value into one f64 before the sum - |ln result|·eps/2, 5.5e-14 absolute
        // where the exponent nears -690, against the ~2.3e-13 the dropped limb costs at
        // s = 500. `dd_ln` keeps that limb too, so the only error left in the exponent
        // is `result`'s own, and the residual is applied after exp rather than folded
        // into it. `result > 0.0` is guaranteed by the arm above, which is what `dd_ln`
        // needs.
        let (hi, lo): (f64, f64) = dd_add(dd_ln((result, 0.0)), lgamma_s);
        let e: f64 = hi.exp();
        return Ok(if e > 0.0 && e.is_finite() {
            e.mul_add(lo, e)
        } else {
            e
        });
    }
}

//-----------------------------------------------------------------------------#
// ---- BINOMIAL AND POISSON PMF HELPER FUNCTIONS
//-----------------------------------------------------------------------------#
// Stirling's approximation error:  stirlerr(n) = ln(n!) − [n·ln(n) − n + ½·ln(2πn)].
// Values taken from the Saddle Point Algorithm in the paper "Fast and Accurate Computation of Binomial Probabilities"
pub fn cloader_stirlerr(n: f64) -> f64 {
    const SFE: [f64; 16] = [
        0.0, 0.081061466795327258219670264,
        0.041340695955409294093822081, 0.0276779256849983391487892927,
        0.020790672103765093111522771, 0.0166446911898211921631948653,
        0.013876128823070747998745727, 0.0118967099458917700950557241,
        0.010411265261972096497478567, 0.0092554621827127329177286366,
        0.008330563433362871256469318, 0.0075736754879518407949720242,
        0.006942840107209529865664152, 0.0064089941880042070684396310,
        0.005951370112758847735624416, 0.0055547335519628013710386899
    ];
    if n <= 15.0 {
        return SFE[n as usize];
    }
    let nn: f64 = n * n;
    const S0: f64 = 1.0 / 12.0;
    const S1: f64 = 1.0 / 360.0;
    const S2: f64 = 1.0 / 1260.0;
    const S3: f64 = 1.0 / 1680.0;
    const S4: f64 = 1.0 / 1188.0;
    if n > 500.0       { (S0 - S1 / nn) / n }
    else if n > 80.0   { (S0 - (S1 - S2 / nn) / nn) / n }
    else if n > 35.0   { (S0 - (S1 - (S2 - S3 / nn) / nn) / nn) / n }
    else               { (S0 - (S1 - (S2 - (S3 - S4 / nn) / nn) / nn) / nn) / n }
}

// Binomial deviance:  bd0(x, μ) = x·ln(x/μ) + μ − x.
// Uses a rapidly-convergent series when x ≈ μ, where the naïve form cancels.
pub fn cloader_bd0(x: f64, mu: f64) -> f64 {
    if (x - mu).abs() < 0.1 * (x + mu) {
        let v: f64 = (x - mu) / (x + mu);
        let mut s: f64 = (x - mu) * v;
        let mut ej: f64 = 2.0 * x * v;
        let v2: f64 = v * v;
        let mut denom: f64 = 3.0;
        loop {
            ej *= v2;
            let s1: f64 = s + ej / denom;
            if s1 == s { return s1; }
            s = s1;
            denom += 2.0;
        }
    }
    x * (x / mu).ln() + mu - x
}

//-----------------------------------------------------------------------------#
// ---- NORMAL PDF HELPER FUNCTIONS
//-----------------------------------------------------------------------------#
pub fn norm_ppf_raw(mut q: f64) -> f64 {
    // Coefficients for q close to 0.5    
    const A: [f64; 8] = [
        3.3871328727963666080e+00,
        1.3314166789178437745e+02,
        1.9715909503065514427e+03,
        1.3731693765509461125e+04,
        4.5921953931549871457e+04,
        6.7265770927008700853e+04,
        3.3430575583588128105e+04,
        2.5090809287301226727e+03,
    ];

    const B: [f64; 8] = [
        1.0e+00,
        4.2313330701600911252e+01,
        6.8718700749205790830e+02,
        5.3941960214247511077e+03,
        2.1213794301586595867e+04,
        3.9307895800092710610e+04,
        2.8729085735721942674e+04,
        5.2264952788528545610e+03,
    ];

    // Coefficients for q not close to 0.0, 0.5 and 1.0
    const C: [f64; 8] = [
        1.42343711074968357734e+00,
        4.63033784615654529590e+00,
        5.76949722146069140550e+00,
        3.64784832476320460504e+00,
        1.27045825245236838258e+00,
        2.41780725177450611770e-01,
        2.27238449892691845833e-02,
        7.74545014278341407640e-04,
    ];

    const D: [f64; 8] = [
        1.0e+00,
        2.05319162663775882187e+00,
        1.67638483018380384940e+00,
        6.89767334985100004550e-01,
        1.48103976427480074590e-01,
        1.51986665636164571966e-02,
        5.47593808499534494600e-04,
        1.05075007164441684324e-09,
    ];

    // Coefficiens for q close to 0.0 or 1.0
    const E: [f64; 8] = [
        6.65790464350110377720e+00,
        5.46378491116411436990e+00,
        1.78482653991729133580e+00,
        2.96560571828504891230e-01,
        2.65321895265761230930e-02,
        1.24266094738807843860e-03,
        2.71155556874348757815e-05,
        2.01033439929228813265e-07,
    ];

    const F: [f64; 8] = [
        1.0e+00,
        5.99832206555887937690e-01,
        1.36929880922735805310e-01,
        1.48753612908506148525e-02,
        7.86869131145613259100e-04,
        1.84631831751005468180e-05,
        1.42151175831644588870e-07,
        2.04426310338993978564e-15,
    ];

    const CONST1: f64 = 0.180625e+00;
    const CONST2: f64 = 1.6e+00;
    const SPLIT1: f64 = 0.425e+00;
    const SPLIT2: f64 = 5.0e+00;

    // Algorithm
    let mut r: f64;
    let p: f64 = q;
    q -= 0.5;
    let z: f64 = if q.abs() <= SPLIT1 {
        // Central region
        r = CONST1 - q * q;

        // Compensated Horner Scheme
        let mut chs_s: f64 = A[7];
        let mut chs_c: f64 = 0.0;
        for &coeff in &[A[6], A[5], A[4], A[3], A[2], A[1], A[0]] {
            let (p2, p_err) = two_prod(chs_s, r);
            let (s, s_err) = two_sum(p2, coeff);
            chs_s = s;
            let (c_prod, c_prod_err) = two_prod(chs_c, r);
            let (c_sum, c_sum_err) = two_sum(c_prod, p_err + s_err);
            chs_c = c_sum + (c_prod_err + c_sum_err);
        }
        let num: f64 = chs_s + chs_c;

        // Compensated Horner Scheme
        let mut chs_s: f64 = B[7];
        let mut chs_c: f64 = 0.0;
        for &coeff in &[B[6], B[5], B[4], B[3], B[2], B[1], B[0]] {
            let (p2, p_err) = two_prod(chs_s, r);
            let (s, s_err) = two_sum(p2, coeff);
            chs_s = s;
            let (c_prod, c_prod_err) = two_prod(chs_c, r);
            let (c_sum, c_sum_err) = two_sum(c_prod, p_err + s_err);
            chs_c = c_sum + (c_prod_err + c_sum_err);
        }
        let den: f64 = chs_s + chs_c;

        q * num / den

    } else {
        // Tail region
        r = if q < 0.0 {
            p.ln()
        } else {
            (-p).ln_1p()
        };
        r = (-r).sqrt();

        let result: f64 = if r <= SPLIT2 {
            r -= CONST2;

            // Compensated Horner Scheme
            let mut chs_s: f64 = C[7];
            let mut chs_c: f64 = 0.0;
            for &coeff in &[C[6], C[5], C[4], C[3], C[2], C[1], C[0]] {
                let (p2, p_err) = two_prod(chs_s, r);
                let (s, s_err) = two_sum(p2, coeff);
                chs_s = s;
                let (c_prod, c_prod_err) = two_prod(chs_c, r);
                let (c_sum, c_sum_err) = two_sum(c_prod, p_err + s_err);
                chs_c = c_sum + (c_prod_err + c_sum_err);
            }
            let num: f64 = chs_s + chs_c;

            // Compensated Horner Scheme
            let mut chs_s: f64 = D[7];
            let mut chs_c: f64 = 0.0;
            for &coeff in &[D[6], D[5], D[4], D[3], D[2], D[1], D[0]] {
                let (p2, p_err) = two_prod(chs_s, r);
                let (s, s_err) = two_sum(p2, coeff);
                chs_s = s;
                let (c_prod, c_prod_err) = two_prod(chs_c, r);
                let (c_sum, c_sum_err) = two_sum(c_prod, p_err + s_err);
                chs_c = c_sum + (c_prod_err + c_sum_err);
            }
            let den: f64 = chs_s + chs_c;

            num / den

        } else {
            r -= SPLIT2;

            // Compensated Horner Scheme
            let mut chs_s: f64 = E[7];
            let mut chs_c: f64 = 0.0;
            for &coeff in &[E[6], E[5], E[4], E[3], E[2], E[1], E[0]] {
                let (p2, p_err) = two_prod(chs_s, r);
                let (s, s_err) = two_sum(p2, coeff);
                chs_s = s;
                let (c_prod, c_prod_err) = two_prod(chs_c, r);
                let (c_sum, c_sum_err) = two_sum(c_prod, p_err + s_err);
                chs_c = c_sum + (c_prod_err + c_sum_err);
            }
            let num: f64 = chs_s + chs_c;

            // Compensated Horner Scheme
            let mut chs_s: f64 = F[7];
            let mut chs_c: f64 = 0.0;
            for &coeff in &[F[6], F[5], F[4], F[3], F[2], F[1], F[0]] {
                let (p2, p_err) = two_prod(chs_s, r);
                let (s, s_err) = two_sum(p2, coeff);
                chs_s = s;
                let (c_prod, c_prod_err) = two_prod(chs_c, r);
                let (c_sum, c_sum_err) = two_sum(c_prod, p_err + s_err);
                chs_c = c_sum + (c_prod_err + c_sum_err);
            }
            let den: f64 = chs_s + chs_c;

            num / den
        };

        let x: f64 = if q < 0.0 {
            -result
        } else {
            result
        };

        // Halley refinement
        let d: f64 = ONE_OVER_SQRT_2PI * (-0.5 * x * x).exp();
        if d >= f64::MIN_POSITIVE && x.is_finite() {
            let g: f64 = if q < 0.0 {
                0.5 * erfc(-x * FRAC_1_SQRT_2).unwrap() - p
            } else {
                (1.0 - p) - 0.5 * erfc(x * FRAC_1_SQRT_2).unwrap()
            };
            let u: f64 = g / d;
            u.mul_add(-1.0 / (0.5f64.mul_add(x * u, 1.0)), x)  // x - u/(1 + x·u/2), Halley since φ'= -xφ
        } else {
            x
        }
    };
    z
}

//-----------------------------------------------------------------------------#
// ---- RANDOM VARIATES HELPER FUNCTIONS
//-----------------------------------------------------------------------------#
const NORM_BINS: usize = 253;
const NORM_X_0: f64 = 3.636_006_625_5_f64;
const J_INFLECTION: usize = 205;
const NORM_MAX_IE: i64 = 2_269_182_951_627_975_918;
const NORM_MIN_IE: i64 = 760_463_704_284_035_181;
 
static NORM_X: [f64; NORM_BINS + 1] = [
    3.94216628254e-19, 3.72049450041e-19, 3.58270244806e-19, 3.48074762365e-19,
    3.39901771719e-19, 3.33037783603e-19, 3.27094388176e-19, 3.21835771325e-19,
    3.17107585418e-19, 3.1280307407e-19, 3.08845206558e-19, 3.05176506241e-19,
    3.01752902926e-19, 2.98539834407e-19, 2.95509674628e-19, 2.92639979885e-19,
    2.899122587e-19, 2.87311087802e-19, 2.84823463271e-19, 2.82438315352e-19,
    2.80146139647e-19, 2.77938712618e-19, 2.75808869214e-19, 2.73750326983e-19,
    2.71757545434e-19, 2.69825612475e-19, 2.67950151888e-19, 2.66127247304e-19,
    2.6435337928e-19, 2.6262537282e-19, 2.60940353352e-19, 2.59295709543e-19,
    2.57689061732e-19, 2.56118234977e-19, 2.54581235934e-19, 2.53076232924e-19,
    2.51601538678e-19, 2.50155595336e-19, 2.48736961354e-19, 2.47344300031e-19,
    2.45976369429e-19, 2.44632013479e-19, 2.43310154111e-19, 2.42009784271e-19,
    2.40729961704e-19, 2.39469803409e-19, 2.38228480673e-19, 2.37005214619e-19,
    2.35799272207e-19, 2.34609962621e-19, 2.33436634011e-19, 2.32278670547e-19,
    2.31135489743e-19, 2.30006540027e-19, 2.28891298528e-19, 2.27789269059e-19,
    2.26699980275e-19, 2.25622983985e-19, 2.24557853607e-19, 2.23504182749e-19,
    2.22461583905e-19, 2.21429687253e-19, 2.20408139549e-19, 2.19396603103e-19,
    2.18394754837e-19, 2.17402285409e-19, 2.164188984e-19, 2.15444309566e-19,
    2.14478246135e-19, 2.13520446164e-19, 2.12570657924e-19, 2.11628639347e-19,
    2.10694157491e-19, 2.09766988055e-19, 2.08846914916e-19, 2.079337297e-19,
    2.0702723138e-19, 2.06127225897e-19, 2.05233525809e-19, 2.04345949953e-19,
    2.03464323137e-19, 2.02588475842e-19, 2.01718243948e-19, 2.00853468469e-19,
    1.99993995309e-19, 1.9913967503e-19, 1.9829036263e-19, 1.97445917335e-19,
    1.96606202405e-19, 1.95771084943e-19, 1.94940435722e-19, 1.9411412902e-19,
    1.93292042452e-19, 1.92474056827e-19, 1.91660056003e-19, 1.90849926746e-19,
    1.90043558606e-19, 1.89240843788e-19, 1.88441677035e-19, 1.87645955517e-19,
    1.86853578721e-19, 1.8606444835e-19, 1.85278468221e-19, 1.84495544175e-19,
    1.83715583984e-19, 1.82938497262e-19, 1.82164195388e-19, 1.81392591419e-19,
    1.80623600019e-19, 1.7985713738e-19, 1.79093121154e-19, 1.78331470384e-19,
    1.77572105435e-19, 1.76814947933e-19, 1.76059920701e-19, 1.753069477e-19,
    1.74555953971e-19, 1.73806865576e-19, 1.73059609547e-19, 1.72314113829e-19,
    1.71570307233e-19, 1.70828119379e-19, 1.7008748065e-19, 1.69348322146e-19,
    1.68610575631e-19, 1.67874173493e-19, 1.67139048692e-19, 1.66405134721e-19,
    1.6567236556e-19, 1.64940675631e-19, 1.64209999755e-19, 1.63480273116e-19,
    1.62751431209e-19, 1.62023409806e-19, 1.61296144913e-19, 1.60569572726e-19,
    1.59843629593e-19, 1.59118251972e-19, 1.58393376391e-19, 1.57668939404e-19,
    1.56944877552e-19, 1.56221127324e-19, 1.55497625108e-19, 1.54774307158e-19,
    1.54051109542e-19, 1.53327968107e-19, 1.52604818431e-19, 1.51881595777e-19,
    1.51158235054e-19, 1.50434670764e-19, 1.49710836959e-19, 1.48986667191e-19,
    1.48262094465e-19, 1.47537051186e-19, 1.46811469107e-19, 1.46085279278e-19,
    1.4535841199e-19, 1.44630796717e-19, 1.43902362058e-19, 1.43173035676e-19,
    1.42442744238e-19, 1.41711413344e-19, 1.40978967466e-19, 1.40245329873e-19,
    1.39510422558e-19, 1.38774166165e-19, 1.38036479905e-19, 1.37297281475e-19,
    1.36556486972e-19, 1.35814010798e-19, 1.35069765568e-19, 1.34323662007e-19,
    1.33575608847e-19, 1.32825512715e-19, 1.32073278015e-19, 1.31318806805e-19,
    1.30561998669e-19, 1.29802750579e-19, 1.29040956749e-19, 1.28276508483e-19,
    1.2750929401e-19, 1.26739198313e-19, 1.25966102948e-19, 1.25189885844e-19,
    1.24410421101e-19, 1.23627578765e-19, 1.22841224598e-19, 1.2205121982e-19,
    1.21257420848e-19, 1.20459679002e-19, 1.19657840201e-19, 1.18851744634e-19,
    1.18041226403e-19, 1.17226113142e-19, 1.16406225609e-19, 1.15581377245e-19,
    1.14751373693e-19, 1.13916012285e-19, 1.13075081485e-19, 1.12228360281e-19,
    1.11375617531e-19, 1.10516611251e-19, 1.09651087832e-19, 1.08778781199e-19,
    1.07899411881e-19, 1.07012685997e-19, 1.06118294148e-19, 1.05215910191e-19,
    1.043051899e-19, 1.0338576948e-19, 1.02457263929e-19, 1.01519265222e-19,
    1.00571340295e-19, 9.96130287997e-20, 9.86438405995e-20, 9.76632529648e-20,
    9.66707074276e-20, 9.56656062409e-20, 9.46473083804e-20, 9.36151250173e-20,
    9.25683143709e-20, 9.15060758376e-20, 9.04275432677e-20, 8.93317772338e-20,
    8.82177561023e-20, 8.70843656749e-20, 8.59303871096e-20, 8.47544827642e-20,
    8.35551795085e-20, 8.23308489336e-20, 8.10796837291e-20, 7.97996692841e-20,
    7.84885492861e-20, 7.71437837009e-20, 7.57624969795e-20, 7.43414135785e-20,
    7.28767768074e-20, 7.13642454435e-20, 6.97987602408e-20, 6.81743689448e-20,
    6.64839929862e-20, 6.47191103452e-20, 6.28693148131e-20, 6.09216875483e-20,
    5.88598735756e-20, 5.66626751161e-20, 5.43018136309e-20, 5.17381717445e-20,
    4.89150317224e-20, 4.57447418908e-20, 4.20788025686e-20, 3.76259867224e-20,
    3.16285898059e-20, 0.0
];
 
static NORM_Y: [f64; NORM_BINS + 1] = [
    1.45984107966e-22, 3.00666134279e-22, 4.61297288151e-22, 6.26633500492e-22,
    7.95945247619e-22, 9.68746550217e-22, 1.14468770024e-21, 1.32350363044e-21,
    1.50498576921e-21, 1.68896530007e-21, 1.87530253827e-21, 2.06387984237e-21,
    2.25459669136e-21, 2.44736615188e-21, 2.64211227278e-21, 2.83876811879e-21,
    3.03727425675e-21, 3.23757757e-21, 3.43963031579e-21, 3.6433893658e-21,
    3.84881558689e-21, 4.05587333095e-21, 4.26453001043e-21, 4.47475574223e-21,
    4.68652304654e-21, 4.89980659028e-21, 5.11458296721e-21, 5.3308305082e-21,
    5.5485291167e-21, 5.76766012527e-21, 5.98820616992e-21, 6.21015107954e-21,
    6.43347977823e-21, 6.65817819857e-21, 6.88423320459e-21, 7.1116325228e-21,
    7.34036468049e-21, 7.57041895029e-21, 7.80178530014e-21, 8.03445434816e-21,
    8.26841732173e-21, 8.50366602039e-21, 8.74019278201e-21, 8.97799045203e-21,
    9.21705235531e-21, 9.45737227039e-21, 9.69894440593e-21, 9.94176337898e-21,
    1.01858241951e-20, 1.04311222301e-20, 1.0677653213e-20, 1.09254132104e-20,
    1.11743986124e-20, 1.14246061187e-20, 1.16760327269e-20, 1.19286757204e-20,
    1.21825326583e-20, 1.24376013654e-20, 1.2693879923e-20, 1.29513666605e-20,
    1.32100601473e-20, 1.34699591858e-20, 1.37310628045e-20, 1.39933702514e-20,
    1.42568809885e-20, 1.4521594686e-20, 1.47875112175e-20, 1.50546306552e-20,
    1.53229532653e-20, 1.55924795044e-20, 1.58632100153e-20, 1.61351456238e-20,
    1.64082873355e-20, 1.66826363327e-20, 1.69581939719e-20, 1.72349617811e-20,
    1.75129414576e-20, 1.77921348663e-20, 1.80725440373e-20, 1.83541711644e-20,
    1.86370186038e-20, 1.89210888728e-20, 1.92063846482e-20, 1.94929087658e-20,
    1.97806642193e-20, 2.00696541597e-20, 2.03598818948e-20, 2.06513508884e-20,
    2.09440647607e-20, 2.12380272876e-20, 2.15332424009e-20, 2.18297141884e-20,
    2.21274468943e-20, 2.24264449191e-20, 2.27267128206e-20, 2.30282553143e-20,
    2.33310772738e-20, 2.36351837324e-20, 2.39405798832e-20, 2.42472710808e-20,
    2.45552628422e-20, 2.48645608479e-20, 2.5175170944e-20, 2.54870991431e-20,
    2.58003516259e-20, 2.61149347436e-20, 2.64308550193e-20, 2.67481191499e-20,
    2.70667340088e-20, 2.73867066474e-20, 2.77080442982e-20, 2.80307543767e-20,
    2.83548444847e-20, 2.86803224123e-20, 2.90071961414e-20, 2.93354738484e-20,
    2.96651639078e-20, 2.99962748948e-20, 3.03288155897e-20, 3.06627949809e-20,
    3.09982222687e-20, 3.13351068696e-20, 3.16734584202e-20, 3.20132867816e-20,
    3.23546020438e-20, 3.26974145302e-20, 3.30417348029e-20, 3.33875736673e-20,
    3.37349421775e-20, 3.40838516421e-20, 3.44343136293e-20, 3.4786339973e-20,
    3.51399427794e-20, 3.54951344328e-20, 3.58519276026e-20, 3.62103352501e-20,
    3.65703706358e-20, 3.69320473266e-20, 3.7295379204e-20, 3.76603804721e-20,
    3.80270656658e-20, 3.83954496597e-20, 3.87655476775e-20, 3.91373753011e-20,
    3.95109484807e-20, 3.98862835454e-20, 4.02633972133e-20, 4.06423066034e-20,
    4.10230292468e-20, 4.14055830991e-20, 4.1789986553e-20, 4.21762584518e-20,
    4.25644181026e-20, 4.29544852916e-20, 4.33464802983e-20, 4.3740423912e-20,
    4.41363374476e-20, 4.45342427632e-20, 4.49341622781e-20, 4.53361189911e-20,
    4.5740136501e-20, 4.61462390263e-20, 4.65544514274e-20, 4.69647992292e-20,
    4.73773086444e-20, 4.77920065987e-20, 4.82089207569e-20, 4.86280795501e-20,
    4.90495122048e-20, 4.94732487728e-20, 4.98993201633e-20, 5.03277581761e-20,
    5.07585955372e-20, 5.11918659356e-20, 5.16276040629e-20, 5.20658456539e-20,
    5.25066275307e-20, 5.29499876488e-20, 5.33959651452e-20, 5.38446003902e-20,
    5.42959350421e-20, 5.47500121042e-20, 5.52068759864e-20, 5.566657257e-20,
    5.61291492763e-20, 5.65946551399e-20, 5.70631408865e-20, 5.75346590156e-20,
    5.80092638886e-20, 5.8487011823e-20, 5.89679611927e-20, 5.94521725351e-20,
    5.99397086661e-20, 6.04306348026e-20, 6.09250186942e-20, 6.14229307644e-20,
    6.19244442624e-20, 6.24296354262e-20, 6.29385836583e-20, 6.34513717154e-20,
    6.39680859128e-20, 6.44888163458e-20, 6.5013657129e-20, 6.55427066567e-20,
    6.60760678847e-20, 6.66138486374e-20, 6.71561619424e-20, 6.7703126396e-20,
    6.82548665622e-20, 6.88115134113e-20, 6.93732047997e-20, 6.9940085999e-20,
    7.05123102793e-20, 7.10900395534e-20, 7.16734450906e-20, 7.22627083097e-20,
    7.28580216611e-20, 7.3459589613e-20, 7.4067629755e-20, 7.46823740371e-20,
    7.53040701672e-20, 7.59329831907e-20, 7.65693972825e-20, 7.72136177895e-20,
    7.78659735664e-20, 7.85268196595e-20, 7.91965404039e-20, 7.9875553017e-20,
    8.05643117889e-20, 8.12633129964e-20, 8.19731007037e-20, 8.26942736526e-20,
    8.34274935088e-20, 8.41734948075e-20, 8.49330970528e-20, 8.57072195782e-20,
    8.64968999859e-20, 8.73033172957e-20, 8.81278213789e-20, 8.89719709282e-20,
    8.98375832393e-20, 9.07268006979e-20, 9.16421814841e-20, 9.25868264067e-20,
    9.35645614803e-20, 9.45802100126e-20, 9.56400155509e-20, 9.67523347705e-20,
    9.79288516978e-20, 9.91869058575e-20, 1.00554562713e-19, 1.02084073773e-19,
    1.03903609932e-19, 1.08420217249e-19
];
 
static NORM_MAP: [u8; 256] = [
    0, 0, 239, 2, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 253, 253, 253, 253, 253,
    253, 253, 253, 253, 253, 253, 253, 253, 253, 253, 253, 253, 253, 253, 253, 253, 253, 253,
    253, 253, 253, 253, 253, 253, 253, 253, 253, 253, 253, 253, 253, 253, 253, 253, 253, 253,
    253, 253, 253, 253, 253, 253, 253, 253, 253, 253, 253, 253, 253, 253, 253, 253, 253, 253,
    253, 253, 253, 253, 253, 253, 253, 253, 253, 253, 253, 253, 253, 253, 253, 253, 253, 253,
    253, 253, 253, 253, 253, 253, 253, 253, 253, 253, 253, 253, 253, 253, 253, 253, 253, 253,
    253, 253, 253, 253, 253, 253, 253, 253, 253, 253, 253, 253, 253, 253, 253, 253, 253, 253,
    253, 253, 253, 253, 253, 253, 253, 253, 253, 253, 253, 253, 253, 253, 253, 253, 253, 253,
    253, 253, 253, 253, 253, 253, 253, 253, 253, 253, 253, 253, 253, 253, 253, 253, 253, 253,
    253, 253, 253, 253, 253, 253, 253, 253, 253, 253, 253, 253, 253, 253, 253, 253, 253, 253,
    253, 253, 253, 253, 253, 253, 253, 253, 253, 253, 253, 253, 252, 252, 252, 252, 252, 252,
    252, 252, 252, 252, 251, 251, 251, 251, 251, 251, 251, 250, 250, 250, 250, 250, 249, 249,
    249, 248, 248, 248, 247, 247, 247, 246, 246, 245, 244, 244, 243, 242, 240, 2, 2, 3, 3, 0,
    0, 240, 241, 242, 243, 244, 245, 246, 247, 248, 249, 250, 251, 252, 253, 1, 0, 0 
];

static NORM_IPMF: [i64; 256] = [
     9223372036854775807, 1100243796532604147, 7866600928978262881, 6788754710654027089,
     9022865200181691852, 6522434035205505475, 4723064097359993915, 3360495653216419673,
     2289663232373874393, 1423968905551925104, 708364817827802907, 106102487305606492,
     -408333464665790208, -853239722779020926, -1242095211825517037, -1585059631105792592,
     -1889943050287164616, -2162852901990665326, -2408637386594506662, -2631196530262949902,
     -2833704942520918738, -3018774289025815052, -3188573753472182441, -3344920681707440829,
     -3489349705062145773, -3623166100042174483, -3747487436868330185, -3863276422712168700,
     -3971367044063122321, -4072485557029853479, -4167267476830907467, -4256271432240150335,
     -4339990541927301065, -4418861817133796561, -4493273980372371289, -4563574004462236379,
     -4630072609770443287, -4693048910430993529, -4752754358862853623, -4809416110052798111,
     -4863239903586974371, -4914412541515869230, -4963104028439154501, -5009469424769141876,
     -5053650458856546947, -5095776932695070785, -5135967952544950843, -5174333008451188631,
     -5210972924952682065, -5245980700100453012, -5279442247516290042, -5311437055462362013,
     -5342038772315636138, -5371315728843324427, -5399331404632497705, -5426144845493682879,
     -5451811038474681565, -5476381248265612057, -5499903320558330825, -5522421955752302985,
     -5543978956085246988, -5564613449659052023, -5584362093436129148, -5603259257517445975,
     -5621337193070977432, -5638626184974114133, -5655154691220924683, -5670949470294749069,
     -5686035697601828417, -5700437072199142976, -5714175914219797723, -5727273255295211389,
     -5739748920272022600, -5751621603810396917, -5762908939773930926, -5773627565914992314,
     -5783793183152402325, -5793420610475612574, -5802523835894645221, -5811116062947594592,
     -5819209754516104281, -5826816672854561136, -5833947916825296227, -5840613956570562553,
     -5846824665591787384, -5852589350491064419, -5857916778480708968, -5862815203334817577,
     -5867292388935689664, -5871355631762300668, -5875011781262872391, -5878267259039068099,
     -5881128076579864607, -5883599852028866964, -5885687825288587920, -5887396872144944193,
     -5888731517955022366, -5889695949247708370, -5890294025706661862, -5890529289910843690,
     -5890404977676009159, -5889924026487152552, -5889089083913561497, -5887902514965187544,
     -5886366408898350160, -5884482585690660648, -5882252601321067956, -5879677752995005083,
     -5876759083794187244, -5873497386318817608, -5869893206505495615, -5865946846617000703,
     -5861658367354170141, -5857027590486142268, -5852054100063403979, -5846737243971479915,
     -5841076134082348607, -5835069647234555080, -5828716424754558627, -5822014871949050545,
     -5814963157357505615, -5807559211080035948, -5799800723447248431, -5791685142338046612,
     -5783209670985131963, -5774371264582507258, -5765166627072198898, -5755592207057629351,
     -5745644193442020886, -5735318510777140130, -5724610813433637581, -5713516480385064197,
     -5702030608511931905, -5690148005851000163, -5677863184109376595, -5665170350903283020,
     -5652063400924584736, -5638535907000098559, -5624581109999495711, -5610191908627545348,
     -5595360848093635657, -5580080108034221525, -5564341489875517452, -5548136403221361788,
     -5531455851545388194, -5514290416638313566, -5496630242181647032, -5478465016761708394,
     -5459783954986630496, -5440575777891763554, -5420828692432362328, -5400530368638759086,
     -5379667916699386572, -5358227861294079939, -5336196115274289941, -5313557951078348351,
     -5290297970633413513, -5266400072915204637, -5241847420213976978, -5216622401043707762,
     -5190706591719514516, -5164080714589163015, -5136724594099061292, -5108617109269271995,
     -5079736143458208314, -5050058530461699570, -5019559997031867155, -4988215101008300666,
     -4955997165600740840, -4922878208651982466, -4888828866780310778, -4853818314258448763,
     -4817814175855136221, -4780782432601640934, -4742687321746673837, -4703491227581398702,
     -4663154564978669839, -4621635653358718847, -4578890580370737438, -4534873055659651863,
     -4489534251700544707, -4442822631898778778, -4394683764809052552, -4345060121983309848,
     -4293890858708851568, -4241111576153757717, -4186654061692562932, -4130446006804691432,
     -4072410698657642967, -4012466683838341666, -3950527400304957273, -3886500774061817392,
     -3820288777467775968, -3751786943594814089, -3680883832433444937, -3607460442623855428,
     -3531389562483238811, -3452535052936037985, -3370751053395794721, -3285881101589156030,
     -3197757155301271700, -3106198503156390075, -3011010550911843739, -2911983463883482375,
     -2808890647470171482, -2701487041141041038, -2589507199690499622, -2472663129329060997,
     -2350641842139723534, -2223102583769914387, -2089673683729348624, -1949948966045216354,
     -1803483646855866339, -1649789631524907106, -1488330106094837958, -1318513295725471712,
     -1139685236971903433, -951121376551959675, -752016768184573709, -541474585687415681,
     -318492605680814263, -81947227248966622, 169425512568350963, 437052607277165029,
     722551297569085274, 1027761939300002045, 1354787941578333500, 1706044619204253453,
     2084319374409947591, 2492846399638817506, 2935400169348911565, 3416413484613541924,
     3941127949861028145, 4515787798749165735, 5147892401484995974, 5846529325380992513,
     6622819682194933019, 7490522659874903812, 8466869998278641829, 8216968526368126501,
     4550693915471153825, 7628019504122306461, 6605080500893076940, 7121156327637209657,
     2484871780365768829, 7179104797069433749, 7066086283825115773, 1516500120794063563,
     216305945442773460, 6295963418513296140, 2889316805672339623, -2712587580543026574,
     6562498853519217374, 7975754821145999232, -9223372036854775807, -9223372036854775807
];

/// Uniform sample on [actual_x[j], actual_x[j-1]).
/// `u` is a non-negative i63 value from `rand_i63`.
#[inline(always)]
fn sample_x(j: usize, u: i64) -> f64 {
    NORM_X[j] * POW2_63 + (NORM_X[j - 1] - NORM_X[j]) * (u as f64)
}

/// Uniform sample on [actual_y[i-1], actual_y[i]).
/// `u` is a non-negative f64 value ≤ 2^63.
#[inline(always)]
fn sample_y(i: usize, u: f64) -> f64 {
    NORM_Y[i - 1] * POW2_63 + (NORM_Y[i] - NORM_Y[i - 1]) * u
}

/// Non-negative random integer in [0, 2^63).
#[inline(always)]
fn rand_i63(rng: &mut Rng) -> i64 {
    (rng.u64(..) & 0x7fff_ffff_ffff_ffff) as i64
}

/// Alias-method layer selection.
/// Both the low byte (bucket index) and the full signed value (coin flip)
/// come from the same 64-bit draw.
#[inline(always)]
fn norm_sample_a(rng: &mut Rng) -> u8 {
    let u: i64 = rng.u64(..) as i64;
    let j: u8 = (u & 0xff) as u8;
    if u >= NORM_IPMF[j as usize] { NORM_MAP[j as usize] } else { j }
}

/// Rate-1 exponential variate via inverse transform  –ln(U).
/// Used only for tail sampling (j == 0).  Guards against ln(0).
#[inline(always)]
fn rand_exp(rng: &mut Rng) -> f64 {
    -(rng.f64().max(f64::MIN_POSITIVE)).ln()
}

// ---- CORE ZIGGURAT SAMPLER
/// Draw one standard-normal variate using the modified Ziggurat algorithm.
///  The algorithm has four paths:
///
///   (1) Early exit        – ~98.8 % of draws (layer clearly below pdf).
///   (2) Convex overhang   – j > J_INFLECTION: implicit-accept triangle test.
///   (3) Tail              – j == 0: exponential-based rejection.
///   (4) Concave overhang  – 0 < j < J_INFLECTION: two-sample triangle trick.
///   (5) Inflection layer  – j == J_INFLECTION: full-rectangle rejection.
pub fn ziggurat_normal(rng: &mut Rng) -> f64 {
    // ── (1) Early exit ────────────────────────────────────────────────
    // The low 8 bits of a raw u64 select the strip; the full signed
    // value (scaled by the pre-divided X[i]) gives the x-coordinate.
    // This covers layers 0-252, giving ~253/256 ≈ 98.8 % acceptance.
    let u: u64 = rng.u64(..);
    let i: usize = (u & 0xff) as usize;
    if i < NORM_BINS {
        // Both the strip index and the x-sample come from the same draw.
        return NORM_X[i] * (u as i64) as f64;
    }

    // ── Complex path: select layer and overhang type ──────────────────
    let u1: i64 = rand_i63(rng);
    // Recycle bit 8 of u1 for sign (it's "squashed" by the integer-to-
    // float conversion used in sample_x, so it carries no x information).
    let sign: f64 = if u1 & 0x100 != 0 { 1.0 } else { -1.0 };
    let j = norm_sample_a(rng) as usize;

    let x: f64;

    if j > J_INFLECTION {
        // ── (2) Convex overhang ───────────────────────────────────────
        // x is in [actual_x[j], actual_x[j-1]).  The pdf bulges above
        // the lower-left triangle, so an implicit-accept test on U_diff
        // is cheap; fine-grained squeeze reduces exp() calls further.
        let mut u1: i64 = u1;
        loop {
            let xc: f64 = sample_x(j, u1);
            let u2: i64 = rand_i63(rng);
            let u_diff: i64 = u2 - u1;     // signed; u2, u1 ∈ [0, 2^63)
            if u_diff > NORM_MIN_IE {
                x = xc; break;             // implicit accept
            }
            if u_diff >= -NORM_MAX_IE {
                // Fine-grained test: y ~ [Y[j-1], Y[j]) using 2^63 - u2
                if sample_y(j, POW2_63 - u2 as f64) < (-0.5 * xc * xc).exp() {
                    x = xc; break;
                }
            }
            // else: implicit reject (u_diff < -MAX_IE)
            u1 = rand_i63(rng);
        }
    } else if j == 0 {
        // ── (3) Tail ──────────────────────────────────────────────────
        // Samples x ∈ [0, ∞) conditioned on x > X_0, then shifts by X_0.
        x = loop {
            let e1: f64 = rand_exp(rng);
            let xc: f64 = e1 / NORM_X_0;
            if rand_exp(rng) >= 0.5 * xc * xc {
                break xc + NORM_X_0;
            }
        };
    } else if j < J_INFLECTION {
        // ── (4) Concave overhang ──────────────────────────────────────
        // Two-sample triangle trick: swap so u1 = min(u1, u2),
        // u_diff = |u2 - u1|, giving x from the lower-left triangle.
        // Then a squeeze / fine-grained test filters the remainder.
        let mut u1: i64 = u1;
        loop {
            let u2: i64 = rand_i63(rng);
            let mut u_diff: i64 = u2 - u1;
            if u_diff < 0 {
                u_diff = -u_diff;
                u1 -= u_diff;              // u1 = min(orig_u1, u2)
            }
            // u_diff = |u2 - orig_u1|, u1 = min; their sum = max.
            let xc: f64 = sample_x(j, u1);
            if u_diff > NORM_MIN_IE {
                x = xc; break;             // implicit accept
            }
            // Fine-grained squeeze; y coordinate = 2^63 - max(u1, u2)
            let y_arg: f64 = POW2_63 - (u1 + u_diff) as f64;
            if sample_y(j, y_arg) < (-0.5 * xc * xc).exp() {
                x = xc; break;
            }
            u1 = rand_i63(rng);
        }
    } else {
        // ── (5) Inflection layer (j == J_INFLECTION) ─────────────────
        // Must test against the entire rectangle; no implicit-accept
        // shortcut is available at the inflection point of the pdf.
        let mut u1: i64 = u1;
        loop {
            let xc: f64 = sample_x(j, u1);
            let u2: i64 = rand_i63(rng);
            if sample_y(j, u2 as f64) < (-0.5 * xc * xc).exp() {
                x = xc; break;
            }
            u1 = rand_i63(rng);
        }
    }

    return sign * x;
}

pub fn marsaglia_tsang_gamma(a: f64, rng: &mut Rng) -> f64 {
    // Setup
    let d:f64 = a - 1.0 / 3.0;
    let c: f64 = 1.0 / (9.0 * d).sqrt();
    
    // Generate random variates
    loop {
        let x: f64 = ziggurat_normal(rng);
        let mut v: f64 = 1.0 + c * x;

        if v <= 0.0 {
            continue;
        }

        v = v.powi(3);
        let u: f64 = rng.f64().max(f64::MIN_POSITIVE);

        // Squeeze test
        if u < 1.0 - 0.0331 * x.powi(4) {
            return d * v;
        }
        // Log test
        if u.ln() < 0.5 * x * x + d * log1pmx(v - 1.0)  {
            return d * v;
        }
    }
}

const EXP_BINS: usize = 252;
const EXP_X_0: f64 = 7.56927469415; // tail threshold  (≈ EXP_X[0] * 2^63)
const EXP_MAX_IE: i64 = 853965788476313646; // overhang early-exit threshold

static EXP_X: [f64; EXP_BINS + 1] = [
    8.20662406753e-19, 7.39737323516e-19, 6.91333133779e-19, 6.5647358821e-19,
    6.29125399598e-19, 6.06572241296e-19, 5.87352761037e-19, 5.70588505285e-19,
    5.55709456916e-19, 5.42324389037e-19, 5.30152976965e-19, 5.18987392577e-19,
    5.0866922618e-19, 4.99074929388e-19, 4.90106258944e-19, 4.81683790106e-19,
    4.73742386536e-19, 4.66227958072e-19, 4.59095090178e-19, 4.52305277907e-19,
    4.45825588164e-19, 4.39627631264e-19, 4.33686759671e-19, 4.27981436185e-19,
    4.22492730271e-19, 4.17203912535e-19, 4.12100125225e-19, 4.07168112259e-19,
    4.0239599631e-19, 3.97773093429e-19, 3.93289757853e-19, 3.88937251293e-19,
    3.84707632187e-19, 3.80593661382e-19, 3.76588721385e-19, 3.7268674692e-19,
    3.68882164922e-19, 3.65169842488e-19, 3.61545041533e-19, 3.58003379153e-19,
    3.54540792845e-19, 3.51153509888e-19, 3.478380203e-19, 3.44591052889e-19,
    3.41409553966e-19, 3.38290668387e-19, 3.35231722623e-19, 3.32230209587e-19,
    3.29283775028e-19, 3.26390205282e-19, 3.23547416228e-19, 3.20753443311e-19,
    3.18006432505e-19, 3.15304632118e-19, 3.12646385343e-19, 3.10030123469e-19,
    3.07454359701e-19, 3.049176835e-19, 3.02418755411e-19, 2.99956302321e-19,
    2.97529113107e-19, 2.95136034631e-19, 2.92775968057e-19, 2.90447865454e-19,
    2.88150726664e-19, 2.85883596399e-19, 2.83645561563e-19, 2.81435748768e-19,
    2.79253322026e-19, 2.77097480612e-19, 2.74967457073e-19, 2.72862515379e-19,
    2.70781949192e-19, 2.68725080264e-19, 2.66691256932e-19, 2.64679852713e-19,
    2.62690264997e-19, 2.60721913814e-19, 2.58774240685e-19, 2.56846707542e-19,
    2.54938795718e-19, 2.53050004991e-19, 2.51179852691e-19, 2.49327872862e-19,
    2.47493615466e-19, 2.45676645638e-19, 2.43876542983e-19, 2.42092900908e-19,
    2.40325326001e-19, 2.38573437435e-19, 2.36836866406e-19, 2.35115255607e-19,
    2.33408258722e-19, 2.31715539953e-19, 2.3003677357e-19, 2.28371643478e-19,
    2.2671984282e-19, 2.2508107358e-19, 2.23455046227e-19, 2.21841479361e-19,
    2.20240099382e-19, 2.18650640175e-19, 2.17072842808e-19, 2.15506455249e-19,
    2.13951232087e-19, 2.12406934276e-19, 2.10873328882e-19, 2.09350188851e-19,
    2.07837292773e-19, 2.06334424671e-19, 2.04841373792e-19, 2.03357934403e-19,
    2.01883905608e-19, 2.00419091156e-19, 1.98963299272e-19, 1.97516342486e-19,
    1.96078037473e-19, 1.94648204892e-19, 1.93226669243e-19, 1.9181325872e-19,
    1.90407805074e-19, 1.89010143478e-19, 1.87620112397e-19, 1.86237553469e-19,
    1.8486231138e-19, 1.83494233754e-19, 1.82133171034e-19, 1.80778976379e-19,
    1.79431505561e-19, 1.78090616856e-19, 1.76756170954e-19, 1.75428030858e-19,
    1.74106061794e-19, 1.7279013112e-19, 1.71480108238e-19, 1.7017586451e-19,
    1.68877273172e-19, 1.67584209255e-19, 1.66296549505e-19, 1.65014172306e-19,
    1.63736957602e-19, 1.62464786823e-19, 1.61197542813e-19, 1.59935109756e-19,
    1.58677373107e-19, 1.57424219521e-19, 1.56175536784e-19, 1.54931213746e-19,
    1.5369114025e-19, 1.52455207068e-19, 1.51223305837e-19, 1.49995328986e-19,
    1.48771169674e-19, 1.47550721726e-19, 1.46333879563e-19, 1.4512053814e-19,
    1.43910592874e-19, 1.42703939586e-19, 1.41500474425e-19, 1.40300093807e-19,
    1.39102694344e-19, 1.37908172772e-19, 1.36716425886e-19, 1.35527350466e-19,
    1.34340843201e-19, 1.3315680062e-19, 1.31975119012e-19, 1.3079569435e-19,
    1.29618422208e-19, 1.28443197683e-19, 1.27269915307e-19, 1.26098468959e-19,
    1.24928751776e-19, 1.23760656057e-19, 1.22594073168e-19, 1.21428893439e-19,
    1.20265006056e-19, 1.19102298955e-19, 1.17940658704e-19, 1.16779970383e-19,
    1.15620117456e-19, 1.14460981638e-19, 1.13302442758e-19, 1.12144378607e-19,
    1.10986664787e-19, 1.0982917454e-19, 1.08671778581e-19, 1.07514344905e-19,
    1.06356738599e-19, 1.05198821625e-19, 1.04040452605e-19, 1.02881486575e-19,
    1.01721774741e-19, 1.00561164199e-19, 9.93994976483e-20, 9.82366130767e-20,
    9.70723434263e-20, 9.59065162307e-20, 9.47389532242e-20, 9.35694699202e-20,
    9.23978751546e-20, 9.12239705906e-20, 9.00475501809e-20, 8.88683995826e-20,
    8.76862955198e-20, 8.65010050861e-20, 8.53122849831e-20, 8.41198806844e-20,
    8.29235255165e-20, 8.1722939648e-20, 8.05178289728e-20, 7.93078838751e-20,
    7.80927778595e-20, 7.68721660284e-20, 7.5645683384e-20, 7.44129429302e-20,
    7.31735335451e-20, 7.19270175876e-20, 7.06729281977e-20, 6.94107662395e-20,
    6.81399968293e-20, 6.68600453746e-20, 6.55702930402e-20, 6.42700715334e-20,
    6.29586570809e-20, 6.16352634381e-20, 6.02990337322e-20, 5.89490308929e-20,
    5.75842263599e-20, 5.62034866696e-20, 5.48055574135e-20, 5.3389043909e-20,
    5.1952387718e-20, 5.04938378663e-20, 4.90114152226e-20, 4.75028679334e-20,
    4.59656150013e-20, 4.4396673898e-20, 4.27925663021e-20, 4.11491932734e-20,
    3.94616667626e-20, 3.77240771314e-20, 3.59291640862e-20, 3.40678366911e-20,
    3.21284476416e-20, 3.00956469164e-20, 2.79484694556e-20, 2.56569130487e-20,
    2.31752097568e-20, 2.04266952283e-20, 1.72617703302e-20, 1.32818892594e-20,
    0.0
];

static EXP_Y: [f64; EXP_BINS + 1] = [
    5.59520549511e-23, 1.18025099827e-22, 1.84444233867e-22, 2.54390304667e-22,
    3.27376943115e-22, 4.03077321327e-22, 4.81254783195e-22, 5.61729148966e-22,
    6.44358205404e-22, 7.29026623435e-22, 8.15638884563e-22, 9.04114536835e-22,
    9.94384884864e-22, 1.0863906046e-21, 1.18007997755e-21, 1.27540755348e-21,
    1.37233311764e-21, 1.47082087944e-21, 1.57083882574e-21, 1.67235819844e-21,
    1.7753530675e-21, 1.87979997851e-21, 1.98567765878e-21, 2.09296677041e-21,
    2.201649701e-21, 2.31171038523e-21, 2.42313415161e-21, 2.53590759014e-21,
    2.65001843742e-21, 2.76545547637e-21, 2.88220844835e-21, 3.00026797575e-21,
    3.11962549361e-21, 3.24027318888e-21, 3.36220394642e-21, 3.48541130074e-21,
    3.60988939279e-21, 3.7356329311e-21, 3.86263715686e-21, 3.99089781236e-21,
    4.12041111239e-21, 4.25117371845e-21, 4.38318271516e-21, 4.51643558895e-21,
    4.65093020852e-21, 4.78666480711e-21, 4.92363796621e-21, 5.06184860075e-21,
    5.20129594544e-21, 5.34197954236e-21, 5.48389922948e-21, 5.62705513018e-21,
    5.77144764362e-21, 5.9170774359e-21, 6.06394543192e-21, 6.21205280795e-21,
    6.36140098478e-21, 6.51199162141e-21, 6.66382660935e-21, 6.81690806729e-21,
    6.97123833635e-21, 7.12681997563e-21, 7.28365575824e-21, 7.44174866764e-21,
    7.60110189437e-21, 7.76171883308e-21, 7.92360307983e-21, 8.08675842978e-21,
    8.25118887504e-21, 8.41689860281e-21, 8.58389199384e-21, 8.752173621e-21,
    8.92174824817e-21, 9.0926208293e-21, 9.26479650768e-21, 9.43828061539e-21,
    9.61307867302e-21, 9.78919638943e-21, 9.96663966183e-21, 1.01454145759e-20,
    1.03255274063e-20, 1.05069846171e-20, 1.06897928622e-20, 1.08739589867e-20,
    1.10594900275e-20, 1.12463932147e-20, 1.14346759725e-20, 1.16243459211e-20,
    1.18154108781e-20, 1.20078788602e-20, 1.22017580851e-20, 1.23970569735e-20,
    1.25937841516e-20, 1.27919484529e-20, 1.29915589212e-20, 1.31926248126e-20,
    1.33951555991e-20, 1.35991609708e-20, 1.38046508394e-20, 1.40116353411e-20,
    1.42201248406e-20, 1.44301299338e-20, 1.46416614524e-20, 1.48547304671e-20,
    1.50693482921e-20, 1.5285526489e-20, 1.55032768718e-20, 1.57226115107e-20,
    1.59435427376e-20, 1.61660831506e-20, 1.63902456195e-20, 1.6616043291e-20,
    1.68434895946e-20, 1.70725982479e-20, 1.73033832633e-20, 1.75358589536e-20,
    1.77700399393e-20, 1.80059411545e-20, 1.82435778548e-20, 1.84829656238e-20,
    1.87241203814e-20, 1.89670583912e-20, 1.92117962687e-20, 1.94583509899e-20,
    1.97067399002e-20, 1.99569807232e-20, 2.02090915706e-20, 2.04630909515e-20,
    2.07189977831e-20, 2.09768314011e-20, 2.12366115708e-20, 2.14983584983e-20,
    2.17620928428e-20, 2.20278357286e-20, 2.2295608758e-20, 2.2565434025e-20,
    2.28373341287e-20, 2.31113321878e-20, 2.33874518561e-20, 2.36657173374e-20,
    2.39461534023e-20, 2.42287854051e-20, 2.4513639301e-20, 2.48007416649e-20,
    2.50901197103e-20, 2.53818013093e-20, 2.56758150136e-20, 2.59721900756e-20,
    2.62709564716e-20, 2.65721449254e-20, 2.68757869323e-20, 2.71819147857e-20,
    2.74905616033e-20, 2.78017613558e-20, 2.81155488957e-20, 2.84319599887e-20,
    2.87510313451e-20, 2.90728006545e-20, 2.939730662e-20, 2.97245889962e-20,
    3.00546886272e-20, 3.03876474879e-20, 3.07235087261e-20, 3.10623167078e-20,
    3.14041170641e-20, 3.17489567409e-20, 3.20968840504e-20, 3.24479487265e-20,
    3.28022019823e-20, 3.31596965706e-20, 3.35204868483e-20, 3.38846288435e-20,
    3.42521803272e-20, 3.46232008885e-20, 3.4997752014e-20, 3.53758971719e-20,
    3.57577019011e-20, 3.61432339058e-20, 3.65325631548e-20, 3.69257619879e-20,
    3.73229052281e-20, 3.77240703013e-20, 3.81293373632e-20, 3.85387894342e-20,
    3.89525125438e-20, 3.93705958834e-20, 3.97931319704e-20, 4.02202168223e-20,
    4.06519501444e-20, 4.10884355286e-20, 4.15297806682e-20, 4.19760975869e-20,
    4.24275028853e-20, 4.28841180055e-20, 4.3346069516e-20, 4.38134894182e-20,
    4.42865154775e-20, 4.47652915804e-20, 4.52499681207e-20, 4.57407024181e-20,
    4.62376591717e-20, 4.67410109528e-20, 4.72509387408e-20, 4.77676325071e-20,
    4.82912918521e-20, 4.88221267023e-20, 4.93603580729e-20, 4.99062189052e-20,
    5.04599549866e-20, 5.10218259653e-20, 5.15921064692e-20, 5.21710873452e-20,
    5.2759077033e-20, 5.33564030933e-20, 5.39634139104e-20, 5.45804805963e-20,
    5.52079991245e-20, 5.58463927299e-20, 5.64961146142e-20, 5.71576510093e-20,
    5.7831524655e-20, 5.85182987638e-20, 5.92185815588e-20, 5.99330314883e-20,
    6.06623632468e-20, 6.14073547584e-20, 6.21688553205e-20, 6.29477951501e-20,
    6.37451966432e-20, 6.45621877375e-20, 6.54000178819e-20, 6.62600772633e-20,
    6.71439201451e-20, 6.80532934473e-20, 6.89901720881e-20, 6.99568031586e-20,
    7.09557617949e-20, 7.19900227889e-20, 7.30630537391e-20, 7.41789382663e-20,
    7.53425421342e-20, 7.65597421711e-20, 7.78377498634e-20, 7.9185582674e-20,
    8.06147755374e-20, 8.21405027698e-20, 8.37834459783e-20, 8.55731292497e-20,
    8.75544596696e-20, 8.98023880577e-20, 9.24624714212e-20, 9.5919641345e-20,
    1.08420217249e-19
];

static EXP_MAP: [u8; 256] = [
      0, 0, 1, 235, 3, 4, 5, 0, 0, 0, 0, 0, 0, 0, 0, 0,
      0, 0, 1, 1, 1, 1, 2, 2, 252, 252, 252, 252, 252, 252, 252, 252,
      252, 252, 252, 252, 252, 252, 252, 252, 252, 252, 252, 252, 252,
      252, 252, 252, 252, 252, 252, 252, 252, 252, 252, 252, 252, 252,
      252, 252, 252, 252, 252, 252, 252, 252, 252, 252, 252, 252, 252,
      252, 252, 252, 252, 252, 252, 252, 252, 252, 252, 252, 252, 252,
      252, 252, 252, 252, 252, 252, 252, 252, 252, 252, 252, 252, 252,
      252, 252, 252, 252, 252, 252, 252, 252, 252, 252, 252, 252, 252,
      252, 252, 252, 252, 252, 252, 252, 252, 252, 252, 252, 252, 252,
      252, 252, 252, 252, 252, 252, 252, 252, 252, 252, 252, 252, 252,
      252, 252, 252, 252, 252, 252, 252, 252, 252, 252, 252, 252, 252,
      252, 252, 252, 252, 252, 252, 252, 252, 252, 252, 252, 252, 252,
      252, 252, 252, 252, 252, 252, 252, 252, 252, 252, 252, 252, 252,
      252, 252, 251, 251, 251, 251, 251, 251, 251, 251, 251, 251, 251,
      251, 251, 250, 250, 250, 250, 250, 250, 250, 249, 249, 249, 249,
      249, 249, 248, 248, 248, 248, 247, 247, 247, 247, 246, 246, 246,
      245, 245, 244, 244, 243, 243, 242, 241, 241, 240, 239, 237, 3, 3, 4, 4,
      6, 0, 0, 0, 0, 236, 237, 238, 239, 240, 241, 242, 243, 244, 245, 246,
      247, 248, 249, 250, 251, 252, 2, 0, 0, 0
];

static EXP_IPMF: [i64; 256] = [
    9223372036854775328, 1623796909450838420, 2664290944894293715, 7387971354164060121,
    6515064486552739054, 8840508362680717952, 6099647593382935246, 7673130333659513959,
    6220332867583438265, 5045979640552813853, 4075305837223955667, 3258413672162525563,
    2560664887087762661, 1957224924672899759, 1429800935350577626, 964606309710808357,
    551043923599587249, 180827629096890397, -152619738120023526, -454588624410291449,
    -729385126147774875, -980551509819446846, -1211029700667463872, -1423284293868547154,
    -1619396356369050292, -1801135830956212822, -1970018048575618008, -2127348289059705241,
    -2274257249303686299, -2411729520096655228, -2540626634159182525, -2661705860113406462,
    -2775635634532448735, -2883008316030465121, -2984350790383654722, -3080133339198118434,
    -3170777096303091107, -3256660348483804932, -3338123885075152741, -3415475560473282822,
    -3488994201966444710, -3558932970354470759, -3625522261068041096, -3688972217741992040,
    -3749474917563782729, -3807206277531056234, -3862327722496827274, -3914987649156779787,
    -3965322714631865323, -4013458973776912076, -4059512885612767084, -4103592206186241133,
    -4145796782586128173, -4186219260694363437, -4224945717447258894, -4262056226866285614,
    -4297625367836519694, -4331722680528537423, -4364413077437472623, -4395757214229418223,
    -4425811824915119504, -4454630025296932688, -4482261588141311280, -4508753193105271888,
    -4534148654077804689, -4558489126279970065, -4581813295192216657, -4604157549138257681,
    -4625556137145250418, -4646041313519109426, -4665643470413305970, -4684391259530326642,
    -4702311703971761747, -4719430301145086931, -4735771117539946355, -4751356876102103699,
    -4766209036859128403, -4780347871386013331, -4793792531638892019, -4806561113635122292,
    -4818670716409312756, -4830137496634465780, -4840976719260854452, -4851202804490332660,
    -4860829371376460084, -4869869278311657652, -4878334660640771092, -4886236965617427412,
    -4893586984900802772, -4900394884772702964, -4906670234238885493, -4912422031164489589,
    -4917658726580136309, -4922388247283532373, -4926618016851059029, -4930354975163335189,
    -4933605596540651285, -4936375906575303797, -4938671497741365845, -4940497543854575637,
    -4941858813449629493, -4942759682136114997, -4943204143989086773, -4943195822025527893,
    -4942737977813206357, -4941833520255033237, -4940485013586738773, -4938694684624359381,
    -4936464429291795925, -4933795818458825557, -4930690103114057941, -4927148218896868949,
    -4923170790008275925, -4918758132519202261, -4913910257091645845, -4908626871126550421,
    -4902907380349522964, -4896750889844289364, -4890156204540514772, -4883121829162554452,
    -4875645967641803284, -4867726521994894420, -4859361090668136340, -4850546966345097428,
    -4841281133215539220, -4831560263698486164, -4821380714613453652, -4810738522790066260,
    -4799629400105482131, -4788048727936313747, -4775991551010508883, -4763452570642098131,
    -4750426137329511059, -4736906242696389331, -4722886510751361491, -4708360188440098835,
    -4693320135461437394, -4677758813316075410, -4661668273553512594, -4645040145179234642,
    -4627865621182772242, -4610135444140937425, -4591839890849345681, -4572968755929937937,
    -4553511334358205905, -4533456402849118097, -4512792200036279121, -4491506405372581072,
    -4469586116675402576, -4447017826233108176, -4423787395382268560, -4399880027458432847,
    -4375280239014115151, -4349971829190464271, -4323937847117722127, -4297160557210950158,
    -4269621402214950094, -4241300963840749518, -4212178920821845518, -4182234004204468173,
    -4151443949668868493, -4119785446662289613, -4087234084103201932, -4053764292396157324,
    -4019349281473091724, -3983960974549676683, -3947569937258407435, -3910145301787369227,
    -3871654685619016074, -3832064104425399050, -3791337878631545353, -3749438533114317833,
    -3706326689447995081, -3661960950051848712, -3616297773528535240, -3569291340409179143,
    -3520893408440946503, -3471053156460654726, -3419717015797782918, -3366828488034800645,
    -3312327947826472069, -3256152429334011012, -3198235394669703364, -3138506482563184963,
    -3076891235255163586, -3013310801389731586, -2947681612411375617, -2879915029671665601,
    -2809916959107518656, -2737587429961872959, -2662820133571326270, -2585501917733374398,
    -2505512231579382333, -2422722515205206076, -2336995527534112187, -2248184604988688954,
    -2156132842510798521, -2060672187261006776, -1961622433929382455, -1858790108950092598,
    -1751967229002903349, -1640929916937143604, -1525436855617592627, -1405227557075244850,
    -1280020420662660017, -1149510549536587824, -1013367289578705710, -871231448632088621,
    -722712146453685035, -567383236774420522, -404779231966955560, -234390647591522471,
    -55658667960120229, 132030985907824093, 329355128892810847, 537061298001092449,
    755977262693571427, 987022116608031845, 1231219266829421544, 1489711711346525930,
    1763780090187560429, 2054864117341776240, 2364588157623792755, 2694791916990483702,
    3047567482883492729, 3425304305830814717, 3830744187097279873, 4267048975685831301,
    4737884547990035082, 5247525842198997007, 5800989391535354004, 6404202162993293978,
    7064218894258529185, 7789505049452340392, 8590309807749443504, 7643763810684498323,
    8891950541491447639, 5457384281016226081, 9083704440929275131, 7976211653914439517,
    8178631350487107662, 2821287825726743868, 6322989683301723979, 4309503753387603546,
    4685170734960182655, 8404845967535219911, 7330522972447586582, 1960945799077017972,
    4742910674644930459, -751799822533465632, 7023456603741994979, 3843116882594690323,
    3927231442413903597, -9223372036854775807, -9223372036854775807, -9223372036854775807
];

/// Draw a non-negative 63-bit integer from the RNG.
#[inline(always)]
fn random_int63(rng: &mut Rng) -> i64 {
    // Mask the high bit so the result lies in [0, 2^63 - 1].
    (rng.u64(..) & 0x7fff_ffff_ffff_ffff) as i64
}

/// Pick a layer index in 0..=252.
/// A single 64-bit word provides both the candidate index (low 8 bits) and
/// the comparison value (full signed word).
#[inline(always)]
fn alias_sample(rng: &mut Rng) -> usize {
    let r: i64 = rng.u64(..) as i64;
    let j: usize = (r as u8) as usize;
    if r >= EXP_IPMF[j] { EXP_MAP[j] as usize } else { j }
}

/// Sample from overhang `j` (1 ≤ j ≤ 252) using the square-to-triangle trick.
/// Two 63-bit integers are ordered to obtain a point that is uniform inside
/// the right triangle formed by the overhang.  An early-exit threshold avoids
/// calling `exp()` when the point is guaranteed to lie under the curve.
/// Returns `Some(x)` on acceptance, `None` on rejection (retry required).
#[inline(always)]
fn overhang(j: usize, rng: &mut Rng) -> Option<f64> {
    // Draw two uniform 63-bit integers and sort them so that
    //   u_x   = min(u1, u2)  — horizontal position within the layer
    //   u_dist = |u1 - u2|   — determines the vertical position via the triangle
    let u1: i64 = random_int63(rng);
    let u2: i64 = random_int63(rng);
    let (u_x, u_dist) = if u2 < u1 { (u2, u1 - u2) } else { (u1, u2 - u1) };
 
    // Map u_x into the actual x coordinate for layer j:
    //   x ∈ [EXP_X[j]*2^63,  EXP_X[j-1]*2^63]
    let x: f64 = EXP_X[j] * POW2_63 + (EXP_X[j - 1] - EXP_X[j]) * (u_x as f64);
 
    // Early exit: if u_dist ≥ iE_max, the sampled point is probably under
    // the exponential curve — skip the expensive exp() evaluation.
    if u_dist >= EXP_MAX_IE {
        return Some(x);
    }
 
    // Full acceptance check: y_sample ≤ exp(-x)?
    // The y coordinate is derived from the complementary triangle dimension.
    let u_y: f64 = POW2_63 - (u_x + u_dist) as f64;
    let y: f64 = EXP_Y[j - 1] * POW2_63 + (EXP_Y[j] - EXP_Y[j - 1]) * u_y;
 
    if y <= (-x).exp() { Some(x) } else { None }
}

/// Draw one standard-exponential variate (mean = 1) using the modified Ziggurat.
/// Layout of the 8 random bits drawn per outer loop iteration:
///   • i < 252 (≈98.4 % of calls): fast path — return X[i] * u63, where both
///     i and u63 come from the *same* 64-bit word (low 8 bits for i, full
///     masked value for the multiplier).
///   • i ≥ 252: alias-sample a layer j, then either recurse into the tail
///     (j == 0) or attempt an overhang draw (rejection loop).
pub fn ziggurat_exponential(rng: &mut Rng) -> f64 {
    loop {
        // One 64-bit word serves two purposes (mirrors C's single Rand++ read):
        //   low 8 bits  → fast-path layer index i
        //   full 63 bits → uniform multiplier for the fast-path return value
        let r: i64  = rng.u64(..) as i64;
        let i: usize  = (r as u8) as usize;
 
        if i < EXP_BINS {
            // Fast path: x is uniform in [0, EXP_X[i] * 2^63].
            // No acceptance check needed — the rectangle is fully inside the
            // exponential curve for these interior layers.
            return EXP_X[i] * (r & 0x7fff_ffff_ffff_ffff) as f64;
        }
 
        // Slow path: alias-sample to select an overhang or the tail.
        // The `r` drawn above is discarded.
        let j: usize = alias_sample(rng);
 
        if j == 0 {
            // Tail: by the memoryless property, Exp(1) | X > X0  =  X0 + Exp(1).
            return EXP_X_0 + ziggurat_exponential(rng);
        }
 
        // Overhang rejection — retry outer loop on rejection.
        if let Some(x) = overhang(j, rng) {
            return x;
        }
    }
}

pub fn rvs_gamma(a: f64, loc: f64, scale: f64, size: usize, random_state: Option<u64>) -> PMFResult<Vec<f64>> {
    // Input(s)
    if a <= 0.0 || !(a.is_finite()) {
        return Err(PMFError::value("Parameter 'a' must be > 0 and finite."));
    }

    if !(loc.is_finite()) {
        return Err(PMFError::value("Parameter 'loc' must be a finite value."));
    }

    if scale < 0.0 || !(scale.is_finite()) {
        return Err(PMFError::value("Parameter 'scale' must be ≥ 0 and finite."));
    }

    if size == 0 {
        return Err(PMFError::value("Parameter 'size' must be greater than 0."));
    }

    // Engine
    let mut result: Vec<f64>;

    // Edge Cases
    if scale == 0.0 {
        result = vec![loc; size];
    }
    
    // Normal
    else {
        let base_seed: u64 = random_state.unwrap_or_else(|| fastrand::u64(..));
        if a == 1.0 {
            result = vec![0.0_f64; size];
            result
            .par_chunks_mut(CHUNK_SIZE)
            .enumerate()
            .for_each(|(chunk_idx, chunk)| {
                let seed: u64 = splitmix64(base_seed.wrapping_add(chunk_idx as u64));
                let mut rng: Rng = Rng::with_seed(seed);
                for val in chunk.iter_mut() {
                    *val = {
                        let sample: f64 = -rng.f64().max(f64::MIN_POSITIVE).ln();
                        sample.mul_add(scale, loc)
                    }
                }
            });
        } else {
            result = vec![0.0_f64; size];
            result
            .par_chunks_mut(CHUNK_SIZE)
            .enumerate()
            .for_each(|(chunk_idx, chunk)| {
                let seed: u64 = splitmix64(base_seed.wrapping_add(chunk_idx as u64));
                let mut rng: Rng = Rng::with_seed(seed);
                for val in chunk.iter_mut() {
                    *val = {
                        let sample: f64 = if a < 1.0 {
                            let boosted: f64 = marsaglia_tsang_gamma(a + 1.0, &mut rng);
                            let u: f64 = rng.f64().max(f64::MIN_POSITIVE);
                            boosted * u.powf(1.0 / a)
                        } else {
                            marsaglia_tsang_gamma(a, &mut rng)
                        };
                        sample.mul_add(scale, loc)
                    }
                }
            });
        }
    }
    
    // Output(s)
    return Ok(result);
}

/// One gamma draw, keyed by `index` rather than by position in a stream.
///
/// The value depends only on this row's own `(a, loc, scale, base_seed, index)`, so it
/// survives however Polars decides to split, reorder or slice the column - and it does
/// split: under the streaming engine an elementwise plugin is called once per morsel,
/// out of order. `splitmix64` is a bijection, so distinct indices give distinct,
/// decorrelated seeds.
///
/// This is deliberately *not* the seeding `rvs_gamma` uses, which walks one sequential
/// stream per `CHUNK_SIZE` chunk. That stream is only well defined when `a`, `loc` and
/// `scale` are constant down the whole column - which the expression form does not
/// require - so seed reproducibility holds *within* each form, never across them.
pub fn rvs_gamma_at(a: f64, loc: f64, scale: f64, base_seed: u64, index: u64) -> PMFResult<f64> {
    // Input(s)
    if a <= 0.0 || !(a.is_finite()) {
        return Err(PMFError::value("Parameter 'a' must be > 0 and finite."));
    }

    if !(loc.is_finite()) {
        return Err(PMFError::value("Parameter 'loc' must be a finite value."));
    }

    if scale < 0.0 || !(scale.is_finite()) {
        return Err(PMFError::value("Parameter 'scale' must be ≥ 0 and finite."));
    }

    // Engine
    // The `scale == 0.0` branch mirrors `rvs_gamma`: a degenerate scale is answered
    // without touching the generator at all.
    if scale == 0.0 {
        return Ok(loc);
    }

    let mut rng: Rng = Rng::with_seed(splitmix64(base_seed ^ splitmix64(index)));
    let sample: f64 = if a == 1.0 {
        -rng.f64().max(f64::MIN_POSITIVE).ln()
    } else if a < 1.0 {
        let boosted: f64 = marsaglia_tsang_gamma(a + 1.0, &mut rng);
        let u: f64 = rng.f64().max(f64::MIN_POSITIVE);
        boosted * u.powf(1.0 / a)
    } else {
        marsaglia_tsang_gamma(a, &mut rng)
    };

    // Output(s)
    return Ok(sample.mul_add(scale, loc));
}

//-----------------------------------------------------------------------------#
// ---- FRAMES ACROSS THE PYTHON BOUNDARY
//-----------------------------------------------------------------------------#
/// Reads an Arrow C stream - any object with `__arrow_c_stream__`, such as
/// `LazyFrame.collect_batches(...)` - one record batch at a time, each as a `DataFrame`.
///
/// `PyDataFrame` extraction crosses into Python once per column (`get_columns`, then one
/// `_export` call per Series, ~1.6 us each), and a streamed LazyFrame pays that again for
/// every batch: on a wide frame it is most of the reduction. The Arrow C stream crosses once
/// for the whole query, and each batch is imported in Rust, without the GIL.
pub struct ArrowFrames {
    reader: ArrowArrayStreamReader<Box<ArrowArrayStream>>,
}

impl ArrowFrames {
    pub fn new(obj: &Bound<'_, PyAny>) -> PyResult<Self> {
        let capsule: Bound<'_, PyAny> = obj.call_method0("__arrow_c_stream__")?;
        let capsule: &Bound<'_, PyCapsule> = capsule.cast::<PyCapsule>()?;
        let ptr = capsule
            .pointer_checked(Some(c"arrow_array_stream"))?
            .cast::<ArrowArrayStream>();
        // SAFETY: the name check above makes this a live `ArrowArrayStream`. Moving it out and
        // leaving an empty one behind - its release callback null - is how the PyCapsule
        // interface hands a stream over: the capsule's destructor then releases nothing.
        let stream: ArrowArrayStream =
            unsafe { core::ptr::replace(ptr.as_ptr(), ArrowArrayStream::empty()) };
        // SAFETY: `stream` is a valid stream, and owned here from now on.
        let reader = unsafe { ArrowArrayStreamReader::try_new(Box::new(stream)) }
            .map_err(polars_value_err)?;
        Ok(Self { reader })
    }

    /// The next batch as a frame, `None` once the stream is exhausted.
    pub fn next_frame(&mut self) -> PolarsResult<Option<DataFrame>> {
        // SAFETY: the reader owns a valid stream, and imports each array against the schema
        // it read when it was built.
        let Some(arr) = (unsafe { self.reader.next() }) else {
            return Ok(None);
        };
        let arr: Box<dyn Array> = arr?;
        let batch: StructArray = arr
            .as_any()
            .downcast_ref::<StructArray>()
            .ok_or_else(|| polars_err!(ComputeError: "an Arrow C stream batch was not a struct array"))?
            .clone();
        DataFrame::try_from(batch).map(Some)
    }
}

/// A one-row frame with a column per name, from the `k` values in `values`.
///
/// `PyDataFrame` crosses into Python once per column (~2.7 us each), which a wide frame feels.
/// From `ONE_ROW_TRANSPOSE_MIN_COLS` columns on, the values cross instead as a single Series
/// that Polars turns on its side - once whatever the width - and the dtype, nulls included,
/// carries over. A narrower frame, the empty one included (which `transpose` refuses), is
/// still handed over column by column.
pub fn one_row_frame(
    py: Python<'_>,
    names: &[PlSmallStr],
    values: Series,
) -> PyResult<Py<PyAny>> {
    if names.len() < ONE_ROW_TRANSPOSE_MIN_COLS {
        let cols: Vec<Column> = names
            .iter()
            .enumerate()
            .map(|(i, name): (usize, &PlSmallStr)| {
                values.slice(i as i64, 1).with_name(name.clone()).into_column()
            })
            .collect();
        let out: DataFrame = DataFrame::new(1, cols).map_err(polars_value_err)?;
        return Ok(PyDataFrame(out).into_pyobject(py)?.into_any().unbind());
    }
    let kwargs: Bound<'_, PyDict> = PyDict::new(py);
    kwargs.set_item("column_names", names.iter().map(|n: &PlSmallStr| n.as_str()).collect::<Vec<&str>>())?;
    Ok(PySeries(values)
        .into_pyobject(py)?
        .call_method0("to_frame")?
        .call_method("transpose", (), Some(&kwargs))?
        .unbind())
}

//-----------------------------------------------------------------------------#
// ---- EXACT PAIRS AND VALIDITY BITMAPS
//-----------------------------------------------------------------------------#
/// One observation as an exact pair of doubles, x = h + l with h the nearest double to x.
/// A float is its own h. An integer beyond 2^53 also carries the l that a cast to f64 would
/// round away - |l| <= 2^10 for a 64-bit integer, more for a wider Python int - which is what
/// lets an Int64 column of nanosecond timestamps reduce exactly instead of on a 256-wide grid.
pub(crate) trait Obs: Copy + Send + Sync {
    fn split(self) -> (f64, f64);
}

impl Obs for f64 {
    #[inline(always)]
    fn split(self) -> (f64, f64) {
        (self, 0.0)
    }
}

impl Obs for i64 {
    #[inline(always)]
    fn split(self) -> (f64, f64) {
        let h: f64 = self as f64;
        // |self − h| <= 2^10, so l is exact. `h as i64` is exact too, except when h rounded up
        // to 2^63, one past `i64::MAX`. Plain 64-bit casts: an `i128` one is a library call.
        let l: i64 = if h < 9_223_372_036_854_775_808.0 {
            self - h as i64
        } else {
            (self - i64::MAX) - 1
        };
        (h, l as f64)
    }
}

impl Obs for u64 {
    #[inline(always)]
    fn split(self) -> (f64, f64) {
        let h: f64 = self as f64;
        // As for `i64`, with 2^64 the one value of h past `u64::MAX`. The difference is within
        // ±2^10, so the wrapping subtraction read as an `i64` is exact.
        let l: i64 = if h < 18_446_744_073_709_551_616.0 {
            self.wrapping_sub(h as u64) as i64
        } else {
            self.wrapping_sub(u64::MAX) as i64 - 1
        };
        (h, l as f64)
    }
}

impl Obs for i128 {
    #[inline(always)]
    fn split(self) -> (f64, f64) {
        let h: f64 = self as f64;
        // As for `i64`, with 2^127 the one value of h past `i128::MAX`. The difference is an
        // integer below 2^75: exact as an f64 while |self| < 2^106, and rounded once beyond,
        // as for a Python int that wide (see `number_pair`).
        let l: i128 = if h < 170_141_183_460_469_231_731_687_303_715_884_105_728.0 {
            self - h as i128
        } else {
            (self - i128::MAX) - 1
        };
        (h, l as f64)
    }
}

impl Obs for u128 {
    #[inline(always)]
    fn split(self) -> (f64, f64) {
        let h: f64 = self as f64;
        // As for `u64`, with 2^128 the one value of h past `u128::MAX`; exact while
        // self < 2^106, as for `i128`.
        let l: i128 = if h < 340_282_366_920_938_463_463_374_607_431_768_211_456.0 {
            self.wrapping_sub(h as u128) as i128
        } else {
            self.wrapping_sub(u128::MAX) as i128 - 1
        };
        (h, l as f64)
    }
}

/// The narrow numeric types: every one of their values is exactly a double, so the tail is a
/// literal zero and each `l != 0.0` branch behind `split` compiles away, as it does for `f64`.
/// They let a narrow column be read in its own dtype instead of through a cast to `f64`.
macro_rules! exact_obs {
    ($($t:ty),*) => {
        $(
            impl Obs for $t {
                #[inline(always)]
                fn split(self) -> (f64, f64) {
                    (self as f64, 0.0)
                }
            }
        )*
    };
}

exact_obs!(f32, i8, i16, i32, u8, u16, u32);

/// Arrow's validity bitmap for one slice: bit `off + i` of `bytes` is set when row `i` holds a
/// value and clear when it is null (least-significant bit first). Plain bytes plus an offset,
/// so it is `Copy + Send + Sync` and can be re-based per rayon chunk without touching the bitmap.
#[derive(Clone, Copy)]
pub(crate) struct Validity<'a> {
    bytes: &'a [u8],
    off: usize,
}

impl<'a> Validity<'a> {
    /// Wraps the bytes and bit offset `Bitmap::as_slice` returns.
    #[inline(always)]
    pub(crate) fn new(bytes: &'a [u8], off: usize) -> Self {
        Validity { bytes, off }
    }

    #[inline(always)]
    pub(crate) fn is_set(self, i: usize) -> bool {
        let bit: usize = self.off + i;
        (self.bytes[bit >> 3] >> (bit & 7)) & 1 == 1
    }

    /// The same bitmap, seen from row `start` onwards.
    #[inline(always)]
    pub(crate) fn at(self, start: usize) -> Self {
        Validity { bytes: self.bytes, off: self.off + start }
    }

    /// How many rows come before the first one that starts a byte of the bitmap.
    #[inline(always)]
    pub(crate) fn lead(self) -> usize {
        (8 - (self.off & 7)) & 7
    }

    /// The bitmap from row `start` onwards as whole bytes, eight rows each, least-significant
    /// bit first. Row `start` must start a byte: `start` is `lead()` plus a multiple of eight.
    #[inline(always)]
    pub(crate) fn bytes_from(self, start: usize) -> &'a [u8] {
        debug_assert_eq!((self.off + start) & 7, 0);
        &self.bytes[(self.off + start) >> 3..]
    }
}

/// Splits one Python number into its exact pair (h, l): x = h + l, h the nearest double.
///
/// A float is its own h. An integer - a Python int, a bool, a NumPy integer: anything with
/// `__index__` - is split through `Obs` when it fits 64 bits, and in Python's own integers
/// when it does not, so l is exact for any |x| < 2^106 and rounded once beyond. Anything
/// else is read as `float(x)` would read it.
pub(crate) fn number_pair(obj: &Bound<'_, PyAny>) -> PyResult<(f64, f64)> {
    // The exact type only: a float subclass (a NumPy float64, say) takes the generic route
    // below to the same value, and the cheaper test keeps an int list off a subtype walk.
    if obj.is_exact_instance_of::<PyFloat>() {
        return Ok((obj.extract::<f64>()?, 0.0));
    }
    // A plain int that fits 64 bits - nearly every integer a list holds - needs no type probe.
    if obj.is_exact_instance_of::<PyInt>()
        && let Ok(i) = obj.extract::<i64>() {
            return Ok(i.split());
        }
    // SAFETY: `obj` is a live object for the whole call. `PyIndex_Check` only reads its type
    // slots and never raises, unlike a failed integer extraction.
    if unsafe { pyo3::ffi::PyIndex_Check(obj.as_ptr()) } == 0 {
        return Ok((obj.extract::<f64>()?, 0.0));
    }
    if let Ok(i) = obj.extract::<i64>() {
        return Ok(i.split());
    }
    if let Ok(u) = obj.extract::<u64>() {
        return Ok(u.split());
    }
    // Wider than 64 bits. float(x) is correctly rounded (and an OverflowError past
    // `f64::MAX`, as before), and x − int(h) is exact in Python's integers before its one
    // conversion.
    let h: f64 = obj.extract::<f64>()?;
    let rest: Bound<'_, PyAny> = obj.sub(PyFloat::new(obj.py(), h).call_method0("__int__")?)?;
    Ok((h, rest.extract::<f64>()?))
}
