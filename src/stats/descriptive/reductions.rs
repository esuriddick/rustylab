//-----------------------------------------------------------------------------#
// ---- CRATES (PYTHON)
//-----------------------------------------------------------------------------#
use pyo3::prelude::*;
use pyo3_polars::PyDataFrame;
use pyo3_polars::derive::polars_expr;
use crate::pyerr::{PMFError, PMFResult};

//-----------------------------------------------------------------------------#
// ---- CRATES (RUST)
//-----------------------------------------------------------------------------#
use core::f64::NAN;
use polars::prelude::*;
use serde::Deserialize;
use crate::stats::descriptive::moments::{
    reduce, sample_from, series_moments, Moments, NanPolicy, Order, Sample,
};
use crate::utils::{in_pool, polars_value_err};

//-----------------------------------------------------------------------------#
// ---- DESCRIPTIVE REDUCTIONS
//-----------------------------------------------------------------------------#

// RUST
//-----------------------------------------------------------------------------#
/// What `nan_policy` makes of one finished column: `Err` when `raise` meets a missing
/// value, `Ok(false)` when `propagate` does (the caller reports NaN), and `Ok(true)` when
/// the kept observations are to be used.
fn policy_admits(m: &Moments, policy: NanPolicy) -> PMFResult<bool> {
    match policy {
        NanPolicy::Raise if m.missing > 0 => Err(PMFError::value(format!(
            "The input contains {} null or nan value(s) and 'nan_policy' is 'raise'.",
            m.missing
        ))),
        NanPolicy::Propagate if m.missing > 0 => Ok(false),
        _ => Ok(true),
    }
}

/// The count `len` reports. There is no NaN integer to propagate, so `propagate` counts
/// the missing rows instead of poisoning the answer.
fn count_of(m: &Moments, policy: NanPolicy) -> PMFResult<u64> {
    policy_admits(m, policy)?;
    Ok(if policy == NanPolicy::Propagate { m.n + m.missing } else { m.n })
}

/// `ddof` arrives as a Python int; a negative one has no meaning.
fn ddof_from(ddof: i64) -> PMFResult<u64> {
    u64::try_from(ddof)
        .map_err(|_| PMFError::value("Parameter 'ddof' must be a non-negative integer."))
}

/// The eager half every float reduction here shares: resolve `a`, fold it with a zero
/// shift up to `order`, apply `nan_policy`, then read one number off each column with `f`.
///
/// A single column answers with a float, and an overflowing sum is its `OverflowError`. A
/// frame answers with a one-row frame of the same column names, and an overflow nulls only
/// that cell - `misc.fsum`'s rule. `nan_policy = 'raise'` meeting a missing value fails
/// the call either way.
fn eager_f64(
    py: Python<'_>,
    a: &Bound<'_, PyAny>,
    order: Order,
    nan_policy: &str,
    caller: &'static str,
    f: impl Fn(&Moments) -> f64,
) -> PyResult<Py<PyAny>> {
    let policy: NanPolicy = NanPolicy::from_name(nan_policy)?;
    let (names, sample): (Vec<PlSmallStr>, Sample) = sample_from(a, caller)?;
    let shifts: Vec<f64> = vec![0.0; names.len()];
    let results: Vec<PMFResult<Moments>> = reduce(py, &sample, &shifts, order, caller)?;

    if sample.is_column() {
        let m: Moments = results.into_iter().next().expect("one result per column")?;
        let v: f64 = if policy_admits(&m, policy)? { f(&m) } else { NAN };
        return Ok(v.into_pyobject(py)?.into_any().unbind());
    }

    let mut cols: Vec<Column> = Vec::with_capacity(names.len());
    for (name, r) in names.into_iter().zip(results) {
        // `?` on the policy fails the whole frame; an overflow nulls only this cell.
        let v: Option<f64> = match r {
            Ok(m) => Some(if policy_admits(&m, policy)? { f(&m) } else { NAN }),
            Err(_) => None,
        };
        cols.push(Float64Chunked::from_iter_options(name, core::iter::once(v)).into_column());
    }
    let out: DataFrame = DataFrame::new(1, cols).map_err(polars_value_err)?;
    Ok(PyDataFrame(out).into_pyobject(py)?.into_any().unbind())
}

// PYTHON
//-----------------------------------------------------------------------------#
/// # Number of Observations [len]
/// Counts the observations in a sample, with or without the missing ones.
///
/// `len` is the `n` the other reductions here divide by. Under `nan_policy = 'omit'` it is
/// exactly that `n`: the observations that are neither a Polars `null` nor a float `NaN`.
/// Under `'propagate'` it counts every row, missing ones included, and under `'raise'` a
/// missing value is an error.
///
/// ## Arguments
/// * `a` — The sample. A Python list (where a `None` is a missing observation), any other
///   iterable of numbers, a `pl.Series`, a `pl.DataFrame` or a `pl.LazyFrame`. A frame is
///   counted one column at a time, and a LazyFrame is consumed in streaming batches, never
///   materialised (see `misc.fsum` for what the query itself may hold).
/// * `nan_policy` — What to do with a missing observation: `'propagate'` counts it,
///   `'omit'` leaves it out and `'raise'` fails (default: 'propagate').
///
/// ## Returns
/// An `int` for a list, an iterable or a `pl.Series`; for a frame, a one-row `pl.DataFrame`
/// with the same column names and one `UInt64` count per column.
///
/// ## Notes
/// * `'propagate'` is the one spelling under which `len` does not report the `n` that
///   `mean` and `var` use: there is no `NaN` integer to propagate, so the missing rows are
///   counted instead.
///
/// ## Examples
/// ```
/// >>> import polars as pl
/// >>> from rustylab.stats import descriptive as rl
///
/// >>> rl.len([1.0, None, 3.0, float("nan")])
/// 4
/// >>> rl.len([1.0, None, 3.0, float("nan")], nan_policy = "omit")
/// 2
///
/// >>> lf = pl.LazyFrame({"x": [1.0, 2.0, None], "y": [4, 5, 6]})
/// >>> rl.len(lf, nan_policy = "omit").row(0)
/// (2, 3)
/// ```
///
/// ## Expression
/// Returns one `UInt64` per group. Like every plugin reduction, it is handed the column
/// already materialised, under the in-memory and the streaming engine alike; for a single
/// column too large to hold, pass the LazyFrame to the eager form instead.
///
/// ```python
/// >>> from rustylab import expr
/// >>> df = pl.DataFrame({"g": ["x", "x", "y"], "v": [1.0, None, 3.0]})
/// >>> df.group_by("g").agg(expr.stats.descriptive.len("v", nan_policy="omit")).sort("g")["v"].to_list()
/// [1, 1]
/// ```
///
/// ## References
/// * [Sample (statistics)](https://en.wikipedia.org/wiki/Sample_%28statistics%29)
/// * [Missing data](https://en.wikipedia.org/wiki/Missing_data)
#[pyfunction(name = "len")]
#[pyo3(signature = (a, nan_policy = "propagate"))]
#[pyo3(text_signature = "(a, nan_policy='propagate')")]
pub fn len_py(py: Python<'_>, a: &Bound<'_, PyAny>, nan_policy: &str) -> PyResult<Py<PyAny>> {
    const CALLER: &str = "len";
    let policy: NanPolicy = NanPolicy::from_name(nan_policy)?;
    let (names, sample): (Vec<PlSmallStr>, Sample) = sample_from(a, CALLER)?;
    let shifts: Vec<f64> = vec![0.0; names.len()];

    // `Order::Count` folds no sum, so no slot here can hold an overflow.
    let counts: Vec<u64> = reduce(py, &sample, &shifts, Order::Count, CALLER)?
        .into_iter()
        .map(|r: PMFResult<Moments>| count_of(&r?, policy))
        .collect::<PMFResult<Vec<u64>>>()?;

    if sample.is_column() {
        return Ok(counts[0].into_pyobject(py)?.into_any().unbind());
    }

    let cols: Vec<Column> = names
        .into_iter()
        .zip(counts)
        .map(|(name, c): (PlSmallStr, u64)| UInt64Chunked::from_vec(name, vec![c]).into_column())
        .collect();
    let out: DataFrame = DataFrame::new(1, cols).map_err(polars_value_err)?;
    Ok(PyDataFrame(out).into_pyobject(py)?.into_any().unbind())
}

/// # Exact Sum [sum]
/// Adds up a sample exactly, rounding once at the end.
///
/// The total is the nearest double to the exact sum of the observations - the number
/// `misc.fsum` returns - so it does not depend on how many threads ran, how Polars split
/// the scan, or which morsel landed first. What `sum` adds over `fsum` is the missing-data
/// policy every reduction here shares: a Polars `null` is a missing observation, like a
/// float `NaN`, and `nan_policy` decides what becomes of both.
///
/// ## Mathematical Definition
/// ![sum](https://latex.codecogs.com/svg.image?S=%5Cmathrm%7Bround%7D%5Cleft%28%5Csum_%7Bi=1%7D%5E%7Bn%7Dx_i%5Cright%29)
///
/// ## Arguments
/// * `a` — The sample. A Python list (where a `None` is a missing observation), any other
///   iterable of numbers, a `pl.Series`, a `pl.DataFrame` or a `pl.LazyFrame`. A frame is
///   reduced one column at a time, and a LazyFrame is consumed in streaming batches, never
///   materialised (see `misc.fsum` for what the query itself may hold).
/// * `nan_policy` — What to do with a missing observation: `'propagate'` returns `NaN`,
///   `'omit'` drops it and `'raise'` fails (default: 'propagate').
///
/// ## Returns
/// A `float` for a list, an iterable or a `pl.Series`; for a frame, a one-row `pl.DataFrame`
/// with the same column names and one `Float64` per column.
///
/// ## Notes
/// * The sum of no observation is `0.0`.
/// * Integer columns (`Int64`, `UInt64`, `Int128`, `UInt128`) and lists of Python integers are
///   summed from the integers themselves rather than from their nearest doubles, so values
///   beyond `2**53` lose nothing: `sum([2**53 + 1, 1])` is `9007199254740994.0`, where a cast
///   to `f64` first gives `9007199254740992.0`. An integer column is summed exactly whatever
///   its width; a Python integer beyond `2**106` keeps its leading 106 bits exactly and has the
///   rest rounded once, as in `misc.fsum`.
/// * An infinity is summed like any other value, so `inf` and `-inf` together give `NaN`.
/// * A total of finite values that leaves the range of `f64` raises `OverflowError` for a
///   single column, and is a `null` cell in a frame or an expression, as in `misc.fsum`.
///
/// ## Examples
/// ```
/// >>> import polars as pl
/// >>> from rustylab.stats import descriptive as rl
///
/// >>> rl.sum([0.1, 0.2, 0.3])
/// 0.6
/// >>> rl.sum([1e100, 1.0, -1e100])
/// 1.0
///
/// >>> rl.sum([1.0, None, 3.0])
/// nan
/// >>> rl.sum([1.0, None, 3.0], nan_policy = "omit")
/// 4.0
///
/// >>> rl.sum(pl.LazyFrame({"a": [1e100, 1.0, -1e100, 1.0]})).row(0)
/// (2.0,)
/// ```
///
/// ## Expression
/// Returns one `Float64` per group. Like every plugin reduction, it is handed the column
/// already materialised, under the in-memory and the streaming engine alike; for a single
/// column too large to hold, pass the LazyFrame to the eager form instead. An overflowing
/// sum nulls the cell; `nan_policy = 'raise'` fails the query.
///
/// ```python
/// >>> from rustylab import expr
/// >>> df = pl.DataFrame({"g": ["x", "x", "y", "y"], "v": [1.0, 3.0, 10.0, 14.0]})
/// >>> df.group_by("g").agg(expr.stats.descriptive.sum("v")).sort("g")["v"].to_list()
/// [4.0, 24.0]
/// ```
///
/// ## References
/// * [Shewchuk (1997) — Adaptive Precision Floating-Point Arithmetic](https://doi.org/10.1007/PL00009321)
#[pyfunction(name = "sum")]
#[pyo3(signature = (a, nan_policy = "propagate"))]
#[pyo3(text_signature = "(a, nan_policy='propagate')")]
pub fn sum_py(py: Python<'_>, a: &Bound<'_, PyAny>, nan_policy: &str) -> PyResult<Py<PyAny>> {
    eager_f64(py, a, Order::First, nan_policy, "sum", Moments::sum)
}

/// # Arithmetic Mean [mean]
/// Computes the mean of a sample from its exact sum, rounding once at the end.
///
/// The sum is exact and the division by `n` is carried in double-double, so the answer is
/// the nearest double to the true mean of the observations as stored - where a running f64
/// sum would have already rounded `n - 1` times. Like the other reductions here, it does not
/// depend on how many threads ran, how Polars split the scan, or which morsel landed first.
///
/// ## Mathematical Definition
/// ![mean](https://latex.codecogs.com/svg.image?%5Cbar%7Bx%7D=%5Cmathrm%7Bround%7D%5Cleft%28%5Cfrac%7B1%7D%7Bn%7D%5Csum_%7Bi=1%7D%5E%7Bn%7Dx_i%5Cright%29)
///
/// ## Arguments
/// * `a` — The sample. A Python list (where a `None` is a missing observation), any other
///   iterable of numbers, a `pl.Series`, a `pl.DataFrame` or a `pl.LazyFrame`. A frame is
///   reduced one column at a time, and a LazyFrame is consumed in streaming batches, never
///   materialised (see `misc.fsum` for what the query itself may hold).
/// * `nan_policy` — What to do with a missing observation: `'propagate'` returns `NaN`,
///   `'omit'` drops it and `'raise'` fails (default: 'propagate').
///
/// ## Returns
/// A `float` for a list, an iterable or a `pl.Series`; for a frame, a one-row `pl.DataFrame`
/// with the same column names and one `Float64` per column.
///
/// ## Notes
/// * The mean of no observation is `NaN`.
/// * A constant sample returns its value exactly.
/// * Integer columns (`Int64`, `UInt64`, `Int128`, `UInt128`) and lists of Python integers are
///   averaged from the integers themselves rather than from their nearest doubles, so values
///   beyond `2**53` lose nothing (up to `2**106` for a Python integer).
/// * An infinity gives `inf` or `-inf`, and both together give `NaN`.
/// * A sum of finite values that leaves the range of `f64` raises `OverflowError` for a
///   single column, and is a `null` cell in a frame or an expression, as in `misc.fsum`.
///
/// ## Examples
/// ```
/// >>> import polars as pl
/// >>> from rustylab.stats import descriptive as rl
///
/// >>> rl.mean([0.1, 0.2, 0.3])
/// 0.2
/// >>> rl.mean([5.1, 4.9, 6.2, 5.7, 5.5, 5.0, 6.1, 5.8])
/// 5.5375
///
/// >>> rl.mean([1.0, float("nan"), 3.0])
/// nan
/// >>> rl.mean([1.0, float("nan"), 3.0], nan_policy = "omit")
/// 2.0
///
/// >>> df = pl.DataFrame({"x": [1.0, 2.0, 3.0], "y": [10, 20, 60]})
/// >>> rl.mean(df).row(0)
/// (2.0, 30.0)
/// ```
///
/// ## Expression
/// Returns one `Float64` per group. Like every plugin reduction, it is handed the column
/// already materialised, under the in-memory and the streaming engine alike; for a single
/// column too large to hold, pass the LazyFrame to the eager form instead. An overflowing
/// sum nulls the cell; `nan_policy = 'raise'` fails the query.
///
/// ```python
/// >>> from rustylab import expr
/// >>> df = pl.DataFrame({"g": ["x", "x", "y", "y"], "v": [1.0, 3.0, 10.0, 14.0]})
/// >>> df.group_by("g").agg(expr.stats.descriptive.mean("v")).sort("g")["v"].to_list()
/// [2.0, 12.0]
/// ```
///
/// ## References
/// * [Arithmetic mean](https://en.wikipedia.org/wiki/Arithmetic_mean)
/// * [Shewchuk (1997) — Adaptive Precision Floating-Point Arithmetic](https://doi.org/10.1007/PL00009321)
#[pyfunction(name = "mean")]
#[pyo3(signature = (a, nan_policy = "propagate"))]
#[pyo3(text_signature = "(a, nan_policy='propagate')")]
pub fn mean_py(py: Python<'_>, a: &Bound<'_, PyAny>, nan_policy: &str) -> PyResult<Py<PyAny>> {
    eager_f64(py, a, Order::First, nan_policy, "mean", Moments::mean)
}

/// # Variance [var]
/// Computes the variance of a sample in one pass, from two exact sums.
///
/// Σx and Σx² are both accumulated exactly, and n·M2 = n·Σx² − (Σx)² is formed from them
/// exactly before anything is rounded, so the answer is the variance of the stored
/// observations to within an ulp - however far the mean sits from zero, where a one-pass
/// f64 formula collapses and a two-pass one gradually loses digits. The exact sums are also
/// what make it reproducible: the answer does not depend on how many threads ran, how Polars
/// split the scan, which morsel landed first, or even on the order of the rows.
///
/// ## Mathematical Definition
/// With `δ` for `ddof`:
///
/// ![var](https://latex.codecogs.com/svg.image?s%5E2=%5Cfrac%7B1%7D%7Bn-%5Cdelta%7D%5Csum_%7Bi=1%7D%5E%7Bn%7D%5Cleft%28x_i-%5Cbar%7Bx%7D%5Cright%29%5E2=%5Cfrac%7B1%7D%7Bn-%5Cdelta%7D%5Cleft%5B%5Csum_%7Bi=1%7D%5E%7Bn%7Dx_i%5E2-%5Cfrac%7B1%7D%7Bn%7D%5Cleft%28%5Csum_%7Bi=1%7D%5E%7Bn%7Dx_i%5Cright%29%5E2%5Cright%5D)
///
/// The right-hand form is the one computed, multiplied through by `n`: `n·Σx² − (Σx)²` is
/// exact, so the final division is the only rounding.
///
/// ## Arguments
/// * `a` — The sample. A Python list (where a `None` is a missing observation), any other
///   iterable of numbers, a `pl.Series`, a `pl.DataFrame` or a `pl.LazyFrame`. A frame is
///   reduced one column at a time, and a LazyFrame is consumed in streaming batches, never
///   materialised (see `misc.fsum` for what the query itself may hold).
/// * `ddof` — Delta degrees of freedom `δ`: the divisor is `n - ddof`. `0` gives the
///   population variance, `1` the unbiased sample variance (default: 0).
/// * `nan_policy` — What to do with a missing observation: `'propagate'` returns `NaN`,
///   `'omit'` drops it and `'raise'` fails (default: 'propagate').
///
/// ## Returns
/// A `float` for a list, an iterable or a `pl.Series`; for a frame, a one-row `pl.DataFrame`
/// with the same column names and one `Float64` per column.
///
/// ## Notes
/// * The default `ddof = 0` follows NumPy; Polars, pandas and `scipy.stats.tvar` default
///   to `1`, the unbiased sample variance.
/// * `n <= ddof` gives `NaN`, the empty sample included.
/// * A constant sample has a variance of exactly `0`, decided from its min and max rather
///   than from the cancelled sums (for integers beyond `2**53`, from the exact sums).
/// * Integer columns (`Int64`, `UInt64`, `Int128`, `UInt128`) and lists of Python integers are
///   reduced from the integers themselves rather than from their nearest doubles, so values
///   beyond `2**53` lose nothing: the variance of an `Int64` column of nanosecond timestamps
///   is exact, not taken on the 256-wide grid of their nearest doubles. A 128-bit or Python
///   integer beyond `2**106` keeps its leading 106 bits exactly and has the rest rounded once.
/// * An infinity makes the variance `NaN`.
/// * Observations beyond about `1e154` in magnitude have squares outside the range of
///   `f64`: the result is then `inf`, `NaN` or an `OverflowError`.
///
/// ## Examples
/// ```
/// >>> import polars as pl
/// >>> from rustylab.stats import descriptive as rl
///
/// >>> a = [2.0, 4.0, 4.0, 4.0, 5.0, 5.0, 7.0, 9.0]
/// >>> rl.var(a)
/// 4.0
/// >>> rl.var(a, ddof = 1)
/// 4.571428571428571
///
/// >>> x = [1e9 + 0.1, 1e9 + 0.2, 1e9 + 0.3, 1e9 + 0.4]
/// >>> rl.var(x)
/// 0.012499994039536944
///
/// >>> rl.var([])
/// nan
/// >>> rl.var([3.0], ddof = 1)
/// nan
/// ```
///
/// ## Expression
/// Returns one `Float64` per group. Like every plugin reduction, it is handed the column
/// already materialised, under the in-memory and the streaming engine alike; for a single
/// column too large to hold, pass the LazyFrame to the eager form instead. An overflowing
/// sum nulls the cell; `nan_policy = 'raise'` fails the query.
///
/// ```python
/// >>> from rustylab import expr
/// >>> df = pl.DataFrame({"g": ["x", "x", "y", "y"], "v": [1.0, 3.0, 10.0, 14.0]})
/// >>> df.group_by("g").agg(expr.stats.descriptive.var("v")).sort("g")["v"].to_list()
/// [2.0, 8.0]
/// ```
///
/// ## References
/// * [Variance](https://en.wikipedia.org/wiki/Variance)
/// * [Chan, Golub & LeVeque (1983) — Algorithms for Computing the Sample Variance: Analysis and Recommendations](https://doi.org/10.1080/00031305.1983.10483115)
/// * [Shewchuk (1997) — Adaptive Precision Floating-Point Arithmetic](https://doi.org/10.1007/PL00009321)
#[pyfunction(name = "var")]
#[pyo3(signature = (a, ddof = 0, nan_policy = "propagate"))]
#[pyo3(text_signature = "(a, ddof=0, nan_policy='propagate')")]
pub fn var_py(
    py: Python<'_>,
    a: &Bound<'_, PyAny>,
    ddof: i64,
    nan_policy: &str,
) -> PyResult<Py<PyAny>> {
    let ddof: u64 = ddof_from(ddof)?;
    eager_f64(py, a, Order::Second, nan_policy, "var", |m: &Moments| m.var(ddof))
}

/// # Standard Deviation [std]
/// Computes the standard deviation of a sample: the square root of `var`.
///
/// The square root is taken in double-double of the same one-pass, exact-sum variance `var`
/// computes, before that variance is rounded, so the standard deviation is itself rounded once:
/// it is the nearest double to the true value, not the root of an already-rounded variance. It
/// inherits `var`'s reproducibility: the answer does not depend on how many threads ran, how
/// Polars split the scan, which morsel landed first, or the order of the rows.
///
/// ## Mathematical Definition
/// With `δ` for `ddof`:
///
/// ![std](https://latex.codecogs.com/svg.image?s=%5Csqrt%7B%5Cfrac%7B1%7D%7Bn-%5Cdelta%7D%5Csum_%7Bi=1%7D%5E%7Bn%7D%5Cleft%28x_i-%5Cbar%7Bx%7D%5Cright%29%5E2%7D)
///
/// ## Arguments
/// * `a` — The sample. A Python list (where a `None` is a missing observation), any other
///   iterable of numbers, a `pl.Series`, a `pl.DataFrame` or a `pl.LazyFrame`. A frame is
///   reduced one column at a time, and a LazyFrame is consumed in streaming batches, never
///   materialised (see `misc.fsum` for what the query itself may hold).
/// * `ddof` — Delta degrees of freedom `δ`: the divisor under the root is `n - ddof`
///   (default: 0).
/// * `nan_policy` — What to do with a missing observation: `'propagate'` returns `NaN`,
///   `'omit'` drops it and `'raise'` fails (default: 'propagate').
///
/// ## Returns
/// A `float` for a list, an iterable or a `pl.Series`; for a frame, a one-row `pl.DataFrame`
/// with the same column names and one `Float64` per column.
///
/// ## Notes
/// * Every degenerate case is `var`'s: `n <= ddof` gives `NaN`, a constant sample `0` and
///   an infinity `NaN`.
/// * As in `var`, integer columns of up to 128 bits and lists of Python integers are reduced
///   from the integers themselves, so values beyond `2**53` lose nothing.
/// * With `ddof = 1` the square root of the unbiased variance is itself slightly biased low;
///   that is the conventional sample standard deviation, not a defect.
///
/// ## Examples
/// ```
/// >>> import polars as pl
/// >>> from rustylab.stats import descriptive as rl
///
/// >>> a = [2.0, 4.0, 4.0, 4.0, 5.0, 5.0, 7.0, 9.0]
/// >>> rl.std(a)
/// 2.0
/// >>> rl.std(a, ddof = 1)
/// 2.138089935299395
/// ```
///
/// ## Expression
/// Returns one `Float64` per group. Like every plugin reduction, it is handed the column
/// already materialised, under the in-memory and the streaming engine alike; for a single
/// column too large to hold, pass the LazyFrame to the eager form instead. An overflowing
/// sum nulls the cell; `nan_policy = 'raise'` fails the query.
///
/// ```python
/// >>> from rustylab import expr
/// >>> df = pl.DataFrame({"g": ["x", "x", "y", "y"], "v": [1.0, 3.0, 10.0, 14.0]})
/// >>> df.group_by("g").agg(expr.stats.descriptive.std("v")).sort("g")["v"].to_list()
/// [1.0, 2.0]
/// ```
///
/// ## References
/// * [Standard deviation](https://en.wikipedia.org/wiki/Standard_deviation)
/// * [Chan, Golub & LeVeque (1983) — Algorithms for Computing the Sample Variance: Analysis and Recommendations](https://doi.org/10.1080/00031305.1983.10483115)
#[pyfunction(name = "std")]
#[pyo3(signature = (a, ddof = 0, nan_policy = "propagate"))]
#[pyo3(text_signature = "(a, ddof=0, nan_policy='propagate')")]
pub fn std_py(
    py: Python<'_>,
    a: &Bound<'_, PyAny>,
    ddof: i64,
    nan_policy: &str,
) -> PyResult<Py<PyAny>> {
    let ddof: u64 = ddof_from(ddof)?;
    eager_f64(py, a, Order::Second, nan_policy, "std", |m: &Moments| m.std(ddof))
}

//-----------------------------------------------------------------------------#
// ---- POLARS EXPRESSION PLUGINS
//-----------------------------------------------------------------------------#
/// The string parameter the Python wrappers serialise into `len`, `sum` and `mean`.
#[derive(Deserialize)]
struct PolicyKwargs {
    nan_policy: String,
}

/// `var` and `std` add the delta degrees of freedom.
#[derive(Deserialize)]
struct DdofKwargs {
    ddof: i64,
    nan_policy: String,
}

fn to_polars(e: PMFError) -> PolarsError {
    polars_err!(ComputeError: "{}", e)
}

/// One plugin call of a float reduction: fold the column, null the cell on overflow,
/// report NaN for `propagate` meeting a missing value, and fail the query for `raise`.
fn expr_f64(
    s: &Series,
    order: Order,
    nan_policy: &str,
    caller: &'static str,
    f: impl Fn(&Moments) -> f64,
) -> PolarsResult<Series> {
    let policy: NanPolicy = NanPolicy::from_name(nan_policy).map_err(to_polars)?;
    let value: Option<f64> = match in_pool(|| series_moments(s, 0.0, order, caller))? {
        Ok(m) => Some(if policy_admits(&m, policy).map_err(to_polars)? { f(&m) } else { NAN }),
        Err(_) => None,
    };
    Ok(Float64Chunked::from_iter_options(s.name().clone(), core::iter::once(value)).into_series())
}

#[polars_expr(output_type = UInt64)]
fn stats_descriptive_len_expr(inputs: &[Series], kwargs: PolicyKwargs) -> PolarsResult<Series> {
    let s: &Series = &inputs[0];
    let policy: NanPolicy = NanPolicy::from_name(&kwargs.nan_policy).map_err(to_polars)?;
    let m: Moments = in_pool(|| series_moments(s, 0.0, Order::Count, "len"))?.map_err(to_polars)?;
    let count: u64 = count_of(&m, policy).map_err(to_polars)?;
    Ok(UInt64Chunked::from_vec(s.name().clone(), vec![count]).into_series())
}

#[polars_expr(output_type = Float64)]
fn stats_descriptive_sum_expr(inputs: &[Series], kwargs: PolicyKwargs) -> PolarsResult<Series> {
    expr_f64(&inputs[0], Order::First, &kwargs.nan_policy, "sum", Moments::sum)
}

#[polars_expr(output_type = Float64)]
fn stats_descriptive_mean_expr(inputs: &[Series], kwargs: PolicyKwargs) -> PolarsResult<Series> {
    expr_f64(&inputs[0], Order::First, &kwargs.nan_policy, "mean", Moments::mean)
}

#[polars_expr(output_type = Float64)]
fn stats_descriptive_var_expr(inputs: &[Series], kwargs: DdofKwargs) -> PolarsResult<Series> {
    let ddof: u64 = ddof_from(kwargs.ddof).map_err(to_polars)?;
    expr_f64(&inputs[0], Order::Second, &kwargs.nan_policy, "var", |m: &Moments| m.var(ddof))
}

#[polars_expr(output_type = Float64)]
fn stats_descriptive_std_expr(inputs: &[Series], kwargs: DdofKwargs) -> PolarsResult<Series> {
    let ddof: u64 = ddof_from(kwargs.ddof).map_err(to_polars)?;
    expr_f64(&inputs[0], Order::Second, &kwargs.nan_policy, "std", |m: &Moments| m.std(ddof))
}
