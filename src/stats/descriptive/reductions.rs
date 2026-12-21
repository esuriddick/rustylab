//-----------------------------------------------------------------------------#
// ---- CRATES (PYTHON)
//-----------------------------------------------------------------------------#
use pyo3::prelude::*;
use pyo3::types::PyList;
use pyo3_polars::{derive::polars_expr, PyDataFrame};
use crate::pyerr::{PMFError, PMFResult};

//-----------------------------------------------------------------------------#
// ---- CRATES (RUST)
//-----------------------------------------------------------------------------#
use polars::prelude::*;
use serde::Deserialize;
use crate::stats::descriptive::moments::{
    expr_work, lazy_rows, policy_keeps, reduce, require_numeric, sample_from, series_moments,
    Moments, NanPolicy, Order, Sample,
};
use crate::stats::descriptive::order::{
    order_select, restore_sorted, series_select, QuantileMethod, Request, Select,
};
use crate::utils::{one_row_frame, polars_value_err};

//-----------------------------------------------------------------------------#
// ---- DESCRIPTIVE REDUCTIONS
//-----------------------------------------------------------------------------#

// RUST
//-----------------------------------------------------------------------------#
/// What `nan_policy` makes of one finished column, read off its missing count.
fn policy_admits(m: &Moments, policy: NanPolicy) -> PMFResult<bool> {
    policy_keeps(m.missing, policy)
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

/// `q` as it arrived: one level, or a sequence of them.
///
/// The second half of the pair is what decides the output shape - a float answers with a
/// number and a sequence with a list, even a sequence of one.
///
/// `q` is a list of quantile *levels*, broadcast across every column. That is the opposite of
/// `ttest_1samp`'s `popmean`, which is one value per column, so `param_values` and
/// `broadcast_param` are deliberately not reused here however alike the two look.
fn levels_from(q: &Bound<'_, PyAny>) -> PyResult<(Vec<f64>, bool)> {
    // Scalar first, so the common case never pays for a failed sequence extraction.
    if let Ok(v) = q.extract::<f64>() {
        return Ok((vec![v], true));
    }
    match q.extract::<Vec<f64>>() {
        Ok(v) => Ok((v, false)),
        Err(_) => Err(PMFError::value(
            "Parameter 'q' must be a float or a sequence of floats.",
        )
        .into()),
    }
}

/// Every level has to be a probability. A NaN fails the first test, as it should.
fn check_levels(q: &[f64]) -> PMFResult<()> {
    if q.is_empty() {
        return Err(PMFError::value("Parameter 'q' must hold at least one level."));
    }
    for &v in q.iter() {
        if !(v >= 0.0 && v <= 1.0) {
            return Err(PMFError::value(format!(
                "Parameter 'q' must lie in [0; 1], got {v}."
            )));
        }
    }
    Ok(())
}

/// The eager half every selection here shares: resolve `a`, select what each column needs,
/// then hand the numbers back in the shape the input had.
///
/// A single column answers with a float - or a list, when a sequence of levels was asked
/// for - and a frame with a frame of the same column names: one row for one level, one row
/// per level otherwise. `nan_policy = 'raise'` meeting a missing value fails the call either
/// way, and so does a non-numeric column; nothing here is a per-column failure, because a
/// selection cannot overflow the way a sum can.
fn eager_select(
    py: Python<'_>,
    a: &Bound<'_, PyAny>,
    request: Request,
    nan_policy: &str,
    scalar: bool,
    caller: &'static str,
) -> PyResult<Py<PyAny>> {
    let policy: NanPolicy = NanPolicy::from_name(nan_policy)?;
    let sel: Select = Select { request, policy, caller };
    let w: usize = sel.width();
    let (names, mut sample): (Vec<PlSmallStr>, Sample) = sample_from(a, caller)?;
    restore_sorted(a, &mut sample)?;
    let cells: Vec<Vec<f64>> = order_select(py, &sample, &sel)?;

    if sample.is_column() {
        let v: &Vec<f64> = &cells[0];
        if scalar {
            return Ok(v[0].into_pyobject(py)?.into_any().unbind());
        }
        return Ok(PyList::new(py, v.iter().copied())?.into_any().unbind());
    }

    // One level: `sum`'s one-row shape, so a wide frame keeps the transpose path.
    if w == 1 {
        let flat: Vec<f64> = cells.iter().map(|v: &Vec<f64>| v[0]).collect();
        let values: Series = Float64Chunked::from_vec(PlSmallStr::EMPTY, flat).into_series();
        return one_row_frame(py, &names, values);
    }
    // Several levels: the same shape extended downwards, row `i` for level `i`. No label
    // column - `sum` and `mean` return pure wide frames, and adding one only when `q` is a
    // sequence would be inconsistent (and could collide with a data column called `q`).
    let cols: Vec<Column> = names
        .iter()
        .zip(cells)
        .map(|(name, v): (&PlSmallStr, Vec<f64>)| {
            Float64Chunked::from_vec(name.clone(), v).into_column()
        })
        .collect();
    let height: usize = if cols.is_empty() { 0 } else { w };
    let out: DataFrame = DataFrame::new(height, cols).map_err(polars_value_err)?;
    Ok(PyDataFrame(out).into_pyobject(py)?.into_any().unbind())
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
        let v: f64 = if policy_admits(&m, policy)? { f(&m) } else { f64::NAN };
        return Ok(v.into_pyobject(py)?.into_any().unbind());
    }

    let mut cells: Vec<Option<f64>> = Vec::with_capacity(names.len());
    for r in results {
        // `?` on the policy fails the whole frame; an overflow nulls only this cell.
        cells.push(match r {
            Ok(m) => Some(if policy_admits(&m, policy)? { f(&m) } else { f64::NAN }),
            Err(_) => None,
        });
    }
    let values: Series = Float64Chunked::from_iter_options(PlSmallStr::EMPTY, cells.into_iter()).into_series();
    one_row_frame(py, &names, values)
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
/// >>> from rustylab import stats as rl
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
/// >>> df.group_by("g").agg(expr.stats.len("v", nan_policy="omit")).sort("g")["v"].to_list()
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

    // `propagate` counts every row, so for data already in memory the lengths alone answer:
    // no value is read, and neither the GIL nor the pool (~20 us to enter) is worth giving up
    // for that. A LazyFrame runs its whole query whatever the policy: counting its rows
    // without the columns would report rows that `collect` fails to produce. Under `propagate`
    // it is still streamed in full, but only the batch heights are read (`lazy_rows`); its
    // dtypes were already checked by `sample_from`.
    let lengths: Option<Vec<u64>> = match &sample {
        _ if policy != NanPolicy::Propagate => None,
        Sample::Column(s) => {
            require_numeric(s.name(), s.dtype(), CALLER).map_err(polars_value_err)?;
            Some(vec![s.len() as u64])
        }
        Sample::Pairs(p) => Some(vec![p.len() as u64]),
        Sample::Frame(df) => {
            for c in df.columns() {
                require_numeric(c.name(), c.dtype(), CALLER).map_err(polars_value_err)?;
            }
            Some(vec![df.height() as u64; df.width()])
        }
        Sample::Lazy(obj) => {
            let rows: u64 = lazy_rows(py, obj.bind(py), names.len(), CALLER)?;
            Some(vec![rows; names.len()])
        }
    };

    let counts: Vec<u64> = match lengths {
        Some(c) => c,
        None => {
            let shifts: Vec<f64> = vec![0.0; names.len()];
            // `Order::Count` folds no sum, so no slot here can hold an overflow.
            reduce(py, &sample, &shifts, Order::Count, CALLER)?
                .into_iter()
                .map(|r: PMFResult<Moments>| count_of(&r?, policy))
                .collect::<PMFResult<Vec<u64>>>()?
        }
    };

    if sample.is_column() {
        return Ok(counts[0].into_pyobject(py)?.into_any().unbind());
    }

    one_row_frame(py, &names, UInt64Chunked::from_vec(PlSmallStr::EMPTY, counts).into_series())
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
// tex: S=\mathrm{round}\left(\sum_{i=1}^{n}x_i\right)
/// ![sum](https://codeberg.org/esuriddick/rustylab/raw/branch/main/images/equations/5ec7d3201e08e79e.svg)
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
/// >>> from rustylab import stats as rl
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
/// >>> df.group_by("g").agg(expr.stats.sum("v")).sort("g")["v"].to_list()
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
// tex: \bar{x}=\mathrm{round}\left(\frac{1}{n}\sum_{i=1}^{n}x_i\right)
/// ![mean](https://codeberg.org/esuriddick/rustylab/raw/branch/main/images/equations/6773b440eee8164b.svg)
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
/// >>> from rustylab import stats as rl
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
/// >>> df.group_by("g").agg(expr.stats.mean("v")).sort("g")["v"].to_list()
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
// tex: s^2=\frac{1}{n-\delta}\sum_{i=1}^{n}\left(x_i-\bar{x}\right)^2=\frac{1}{n-\delta}\left[\sum_{i=1}^{n}x_i^2-\frac{1}{n}\left(\sum_{i=1}^{n}x_i\right)^2\right]
/// ![var](https://codeberg.org/esuriddick/rustylab/raw/branch/main/images/equations/90054f7663186fcc.svg)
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
/// * The default `ddof = 0` gives the population variance; pass `ddof = 1` for the
///   unbiased sample variance.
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
/// >>> from rustylab import stats as rl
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
/// >>> df.group_by("g").agg(expr.stats.var("v")).sort("g")["v"].to_list()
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
// tex: s=\sqrt{\frac{1}{n-\delta}\sum_{i=1}^{n}\left(x_i-\bar{x}\right)^2}
/// ![std](https://codeberg.org/esuriddick/rustylab/raw/branch/main/images/equations/2abfc60cb809d873.svg)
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
/// >>> from rustylab import stats as rl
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
/// >>> df.group_by("g").agg(expr.stats.std("v")).sort("g")["v"].to_list()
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

/// # Quantile [quantile]
/// Computes the quantiles of a sample from its exact order statistics.
///
/// Every observation is mapped to an unsigned integer that sorts the way the observation does,
/// and each pass over the data histograms one digit of that key and keeps the bucket the wanted
/// rank fell into. A key is pinned in four passes at worst (eight for a 128-bit integer column),
/// usually in two, because a bucket small enough to hold is finished in memory, and in one when
/// the whole query fits the same allowance (4 Mi values, shared across the columns).
///
/// Peak memory is one streaming batch, a counter table per column and per level still being
/// narrowed, and at most that allowance of buffered values, however many rows the query
/// returns. The narrowing is also what makes the answer exact rather
/// than approximate - it is the true order statistic of the observations as stored, not a sketch
/// of it - and reproducible: it does not depend on how many threads ran, how Polars split the
/// scan, which morsel landed first, or the order of the rows.
///
/// ## Mathematical Definition
/// With the order statistics `x₍₁₎ ≤ … ≤ x₍ₙ₎` and the virtual index `h = q·(n − 1)`, the
/// default `'linear'` method reads
///
// tex: Q(q)=x_{(\lfloor h\rfloor+1)}+\left(h-\lfloor h\rfloor\right)\left(x_{(\lceil h\rceil+1)}-x_{(\lfloor h\rfloor+1)}\right)
/// ![quantile](https://codeberg.org/esuriddick/rustylab/raw/branch/main/images/equations/6ea075ee7d55e33c.svg)
///
/// ## Arguments
/// * `a` — The sample. A Python list (where a `None` is a missing observation), any other
///   iterable of numbers, a `pl.Series`, a `pl.DataFrame` or a `pl.LazyFrame`. A frame is
///   selected from one column at a time, and a LazyFrame is consumed in streaming batches,
///   never materialised.
/// * `q` — The quantile level, or a sequence of levels, each in `[0; 1]`. A sequence is
///   answered in the order it was given, and every level shares the passes over the data.
/// * `method` — How a level falling between two observations is read: `'linear'`,
///   `'lower'`, `'higher'`, `'nearest'` or `'midpoint'` (default: 'linear').
/// * `nan_policy` — What to do with a missing observation: `'propagate'` returns `NaN`,
///   `'omit'` drops it and `'raise'` fails (default: 'propagate').
///
/// ## Returns
/// For a list, an iterable or a `pl.Series`: a `float` when `q` is a single level, and a
/// `list` of them when `q` is a sequence. For a frame: a `pl.DataFrame` with the same column
/// names and one `Float64` column each, of one row for a single level and of one row per level
/// - in the order the levels were given - for a sequence.
///
/// ## Notes
/// * The quantile of no observation is `NaN`.
/// * `'linear'` and `'midpoint'` are computed exactly from the two neighbours' exact values
///   and rounded once, so the answer holds even when the two sides nearly cancel, and two
///   finite neighbours cannot overflow in between.
/// * The virtual index `h = q·(n − 1)` is formed in `f64` and floored in `f64`. Rounding the
///   product is deliberate: `q` is itself only the nearest double to the level asked for, and
///   `1/3 · 6` rounding back up to `2` is what recovers the rank the caller meant rather than
///   the one the double happens to fall below. A sample of more than `2**53` observations
///   therefore cannot name adjacent ranks - a limit  of the definition, not of the engine.
/// * Integer columns (`Int64`, `UInt64`, `Int128`, `UInt128`) and lists of Python integers are
///   selected on the integers themselves rather than on their nearest doubles, so the order
///   statistic picked is the right one past `2**53`: the median of an `Int64` column of
///   nanosecond timestamps is the true middle value, not the middle of their nearest doubles.
///   The value *reported* is still a `Float64`, so one past `2**53` is rounded on the way out.
/// * `'nearest'` resolves an exact half to the even rank.
/// * An infinity is an observation like any other. Interpolating towards one gives that
///   infinity, and `'linear'` between `-inf` and `inf` is `NaN`.
/// * A `pl.Series`, or a column of a `pl.DataFrame` of at least 65 536 rows, that Polars has
///   flagged as sorted is read directly rather than scanned, so the answer relies on the flag:
///   `Series.set_sorted` on values that are not sorted gives a wrong one. An expression does
///   not see the flag and always scans.
/// * A `pl.LazyFrame` larger than the allowance is read once per narrowing pass, so the query
///   has to return the same rows every time. A non-deterministic source raises `RuntimeError`
///   rather than answering from rows that no longer agree; `collect()` it first if that is a
///   problem. One that fits is read once, and is then simply one execution of the query, as for
///   `min` and `max`.
///
/// ## Examples
/// ```
/// >>> import polars as pl
/// >>> from rustylab import stats as rl
///
/// >>> a = [1.0, 2.0, 3.0, 4.0]
/// >>> rl.quantile(a, 0.5)
/// 2.5
/// >>> rl.quantile(a, [0.25, 0.75])
/// [1.75, 3.25]
/// >>> rl.quantile(a, 0.25, method = "lower")
/// 1.0
/// >>> rl.quantile(a, 0.25, method = "higher")
/// 2.0
///
/// >>> rl.quantile([1.0, None, 3.0], 0.5)
/// nan
/// >>> rl.quantile([1.0, None, 3.0], 0.5, nan_policy = "omit")
/// 2.0
///
/// >>> rl.quantile(pl.LazyFrame({"x": [1.0, 2.0, 3.0, 4.0]}), 0.5).row(0)
/// (2.5,)
/// ```
///
/// ## Expression
/// Takes a single level and returns one `Float64` per group. Like every plugin reduction, it
/// is handed the column already materialised, under the in-memory and the streaming engine
/// alike, and selects from it in one pass; for a single column too large to hold, pass the
/// LazyFrame to the eager form instead, where the narrowing passes are what keep memory
/// bounded. `nan_policy = 'raise'` fails the query.
///
/// ```python
/// >>> from rustylab import expr
/// >>> df = pl.DataFrame({"g": ["x", "x", "y", "y"], "v": [1.0, 3.0, 10.0, 14.0]})
/// >>> df.group_by("g").agg(expr.stats.quantile("v", 0.5)).sort("g")["v"].to_list()
/// [2.0, 12.0]
/// ```
///
/// ## References
/// * [Quantile](https://en.wikipedia.org/wiki/Quantile)
/// * [Hyndman & Fan (1996) — Sample Quantiles in Statistical Packages](https://doi.org/10.1080/00031305.1996.10473566)
/// * [Blum, Floyd, Pratt, Rivest & Tarjan (1973) — Time Bounds for Selection](https://doi.org/10.1016/S0022-0000%2873%2980033-9)
#[pyfunction(name = "quantile")]
#[pyo3(signature = (a, q, method = "linear", nan_policy = "propagate"))]
#[pyo3(text_signature = "(a, q, method='linear', nan_policy='propagate')")]
pub fn quantile_py(
    py: Python<'_>,
    a: &Bound<'_, PyAny>,
    q: &Bound<'_, PyAny>,
    method: &str,
    nan_policy: &str,
) -> PyResult<Py<PyAny>> {
    const CALLER: &str = "quantile";
    let (levels, scalar): (Vec<f64>, bool) = levels_from(q)?;
    check_levels(&levels)?;
    let method: QuantileMethod = QuantileMethod::from_name(method)?;
    eager_select(
        py,
        a,
        Request::Quantile { q: levels, method },
        nan_policy,
        scalar,
        CALLER,
    )
}

/// # Median [median]
/// Computes the median of a sample: its exact `0.5` quantile.
///
/// The middle observation when `n` is odd, and the midpoint of the two middle ones when it is
/// even - interpolated exactly, so it is rounded once. It is `quantile(a, 0.5)` in
/// full, narrowing passes and all, so a LazyFrame is selected from in bounded memory and the
/// answer does not depend on how the scan was split.
///
/// ## Mathematical Definition
// tex: \tilde{x}=\begin{cases}x_{((n+1)/2)}&n\text{ odd}\\\frac{1}{2}\left(x_{(n/2)}+x_{(n/2+1)}\right)&n\text{ even}\end{cases}
/// ![median](https://codeberg.org/esuriddick/rustylab/raw/branch/main/images/equations/1706989a12e07ec3.svg)
///
/// ## Arguments
/// * `a` — The sample. A Python list (where a `None` is a missing observation), any other
///   iterable of numbers, a `pl.Series`, a `pl.DataFrame` or a `pl.LazyFrame`. A frame is
///   selected from one column at a time, and a LazyFrame is consumed in streaming batches,
///   never materialised.
/// * `nan_policy` — What to do with a missing observation: `'propagate'` returns `NaN`,
///   `'omit'` drops it and `'raise'` fails (default: 'propagate').
///
/// ## Returns
/// A `float` for a list, an iterable or a `pl.Series`; for a frame, a one-row `pl.DataFrame`
/// with the same column names and one `Float64` per column.
///
/// ## Notes
/// * The median of no observation is `NaN`.
/// * Every other degenerate case is `quantile`'s, the exact selection past `2**53` and the
///   LazyFrame being re-read once per pass included.
///
/// ## Examples
/// ```
/// >>> import polars as pl
/// >>> from rustylab import stats as rl
///
/// >>> rl.median([1.0, 3.0, 2.0])
/// 2.0
/// >>> rl.median([1.0, 2.0, 3.0, 4.0])
/// 2.5
///
/// >>> rl.median([1.0, None, 3.0], nan_policy = "omit")
/// 2.0
///
/// >>> df = pl.DataFrame({"x": [1.0, 2.0, 3.0], "y": [10, 20, 60]})
/// >>> rl.median(df).row(0)
/// (2.0, 20.0)
/// ```
///
/// ## Expression
/// Returns one `Float64` per group. Like every plugin reduction, it is handed the column
/// already materialised, under the in-memory and the streaming engine alike; for a single
/// column too large to hold, pass the LazyFrame to the eager form instead.
/// `nan_policy = 'raise'` fails the query.
///
/// ```python
/// >>> from rustylab import expr
/// >>> df = pl.DataFrame({"g": ["x", "x", "y", "y"], "v": [1.0, 3.0, 10.0, 14.0]})
/// >>> df.group_by("g").agg(expr.stats.median("v")).sort("g")["v"].to_list()
/// [2.0, 12.0]
/// ```
///
/// ## References
/// * [Median](https://en.wikipedia.org/wiki/Median)
/// * [Hyndman & Fan (1996) — Sample Quantiles in Statistical Packages](https://doi.org/10.1080/00031305.1996.10473566)
#[pyfunction(name = "median")]
#[pyo3(signature = (a, nan_policy = "propagate"))]
#[pyo3(text_signature = "(a, nan_policy='propagate')")]
pub fn median_py(py: Python<'_>, a: &Bound<'_, PyAny>, nan_policy: &str) -> PyResult<Py<PyAny>> {
    const CALLER: &str = "median";
    eager_select(
        py,
        a,
        Request::Quantile { q: vec![0.5], method: QuantileMethod::Linear },
        nan_policy,
        true,
        CALLER,
    )
}

/// # Smallest Observation [min]
/// Returns the smallest observation in a sample.
///
/// The `0.0` quantile, but it needs no narrowing: one pass keeping the smallest sort key
/// answers it, so a LazyFrame is read exactly once. Selecting on the key rather than on the
/// value is what makes it exact for a wide integer column, where a running `f64` minimum
/// would already have rounded every candidate.
///
/// ## Arguments
/// * `a` — The sample. A Python list (where a `None` is a missing observation), any other
///   iterable of numbers, a `pl.Series`, a `pl.DataFrame` or a `pl.LazyFrame`. A frame is
///   reduced one column at a time, and a LazyFrame is consumed in streaming batches, never
///   materialised.
/// * `nan_policy` — What to do with a missing observation: `'propagate'` returns `NaN`,
///   `'omit'` drops it and `'raise'` fails (default: 'propagate').
///
/// ## Returns
/// A `float` for a list, an iterable or a `pl.Series`; for a frame, a one-row `pl.DataFrame`
/// with the same column names and one `Float64` per column.
///
/// ## Notes
/// * The minimum of no observation is `NaN`.
/// * The comparison is exact for integer columns of up to 128 bits and for lists of Python
///   integers, but the value is reported as a `Float64`, so one past `2**53` is rounded on the
///   way out.
/// * `-0.0` and `0.0` are the same observation, and `0.0` is what is reported.
/// * A `pl.Series`, or a column of a `pl.DataFrame` of at least 65 536 rows, that Polars has
///   flagged as sorted is read directly rather than scanned, so the answer relies on the flag:
///   `Series.set_sorted` on values that are not sorted gives a wrong one. An expression does
///   not see the flag and always scans.
/// * Unlike `quantile`, this reads a `pl.LazyFrame` once, so a non-deterministic source is
///   not an error - it is simply one arbitrary execution of the query.
///
/// ## Examples
/// ```
/// >>> import polars as pl
/// >>> from rustylab import stats as rl
///
/// >>> rl.min([3.0, 1.0, 2.0])
/// 1.0
/// >>> rl.min([1.0, None, 3.0], nan_policy = "omit")
/// 1.0
///
/// >>> rl.min(pl.LazyFrame({"x": [3, 1, 2]})).row(0)
/// (1.0,)
/// ```
///
/// ## Expression
/// Returns one `Float64` per group. Like every plugin reduction, it is handed the column
/// already materialised, under the in-memory and the streaming engine alike.
/// `nan_policy = 'raise'` fails the query.
///
/// ```python
/// >>> from rustylab import expr
/// >>> df = pl.DataFrame({"g": ["x", "x", "y", "y"], "v": [1.0, 3.0, 10.0, 14.0]})
/// >>> df.group_by("g").agg(expr.stats.min("v")).sort("g")["v"].to_list()
/// [1.0, 10.0]
/// ```
///
/// ## References
/// * [Sample maximum and minimum](https://en.wikipedia.org/wiki/Sample_maximum_and_minimum)
/// * [Order statistic](https://en.wikipedia.org/wiki/Order_statistic)
#[pyfunction(name = "min")]
#[pyo3(signature = (a, nan_policy = "propagate"))]
#[pyo3(text_signature = "(a, nan_policy='propagate')")]
pub fn min_py(py: Python<'_>, a: &Bound<'_, PyAny>, nan_policy: &str) -> PyResult<Py<PyAny>> {
    const CALLER: &str = "min";
    eager_select(py, a, Request::Extreme { max: false }, nan_policy, true, CALLER)
}

/// # Largest Observation [max]
/// Returns the largest observation in a sample.
/// 
/// The `1.0` quantile, but it needs no narrowing: one pass keeping the largest sort key
/// answers it, so a LazyFrame is read exactly once. Selecting on the key rather than on the
/// value is what makes it exact for a wide integer column, where a running `f64` minimum
/// would already have rounded every candidate.
///
/// ## Arguments
/// * `a` — The sample. A Python list (where a `None` is a missing observation), any other
///   iterable of numbers, a `pl.Series`, a `pl.DataFrame` or a `pl.LazyFrame`. A frame is
///   reduced one column at a time, and a LazyFrame is consumed in streaming batches, never
///   materialised.
/// * `nan_policy` — What to do with a missing observation: `'propagate'` returns `NaN`,
///   `'omit'` drops it and `'raise'` fails (default: 'propagate').
///
/// ## Returns
/// A `float` for a list, an iterable or a `pl.Series`; for a frame, a one-row `pl.DataFrame`
/// with the same column names and one `Float64` per column.
///
/// ## Notes
/// * The maximum of no observation is `NaN`.
/// * The comparison is exact for integer columns of up to 128 bits and for lists of Python
///   integers, but the value is reported as a `Float64`, so one past `2**53` is rounded on the
///   way out.
/// * `-0.0` and `0.0` are the same observation, and `0.0` is what is reported.
/// * A `pl.Series`, or a column of a `pl.DataFrame` of at least 65 536 rows, that Polars has
///   flagged as sorted is read directly rather than scanned, so the answer relies on the flag:
///   `Series.set_sorted` on values that are not sorted gives a wrong one. An expression does
///   not see the flag and always scans.
/// * Unlike `quantile`, this reads a `pl.LazyFrame` once, so a non-deterministic source is
///   not an error - it is simply one arbitrary execution of the query.
///
/// ## Examples
/// ```
/// >>> import polars as pl
/// >>> from rustylab import stats as rl
///
/// >>> rl.max([3.0, 1.0, 2.0])
/// 3.0
/// >>> rl.max([1.0, None, 3.0], nan_policy = "omit")
/// 3.0
///
/// >>> rl.max(pl.LazyFrame({"x": [3, 1, 2]})).row(0)
/// (3.0,)
/// ```
///
/// ## Expression
/// Returns one `Float64` per group. Like every plugin reduction, it is handed the column
/// already materialised, under the in-memory and the streaming engine alike.
/// `nan_policy = 'raise'` fails the query.
///
/// ```python
/// >>> from rustylab import expr
/// >>> df = pl.DataFrame({"g": ["x", "x", "y", "y"], "v": [1.0, 3.0, 10.0, 14.0]})
/// >>> df.group_by("g").agg(expr.stats.max("v")).sort("g")["v"].to_list()
/// [3.0, 14.0]
/// ```
///
/// ## References
/// * [Sample maximum and minimum](https://en.wikipedia.org/wiki/Sample_maximum_and_minimum)
/// * [Order statistic](https://en.wikipedia.org/wiki/Order_statistic)
#[pyfunction(name = "max")]
#[pyo3(signature = (a, nan_policy = "propagate"))]
#[pyo3(text_signature = "(a, nan_policy='propagate')")]
pub fn max_py(py: Python<'_>, a: &Bound<'_, PyAny>, nan_policy: &str) -> PyResult<Py<PyAny>> {
    const CALLER: &str = "max";
    eager_select(py, a, Request::Extreme { max: true }, nan_policy, true, CALLER)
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
    let value: Option<f64> = match expr_work(s.len(), || series_moments(s, 0.0, order, caller))? {
        Ok(m) => Some(if policy_admits(&m, policy).map_err(to_polars)? { f(&m) } else { f64::NAN }),
        Err(_) => None,
    };
    Ok(Float64Chunked::from_iter_options(s.name().clone(), core::iter::once(value)).into_series())
}

#[polars_expr(output_type = UInt64)]
fn stats_descriptive_len_expr(inputs: &[Series], kwargs: PolicyKwargs) -> PolarsResult<Series> {
    let s: &Series = &inputs[0];
    let policy: NanPolicy = NanPolicy::from_name(&kwargs.nan_policy).map_err(to_polars)?;
    // `propagate` counts every row: the length answers without reading a value.
    if policy == NanPolicy::Propagate {
        require_numeric(s.name(), s.dtype(), "len")?;
        return Ok(UInt64Chunked::from_vec(s.name().clone(), vec![s.len() as u64]).into_series());
    }
    let m: Moments =
        expr_work(s.len(), || series_moments(s, 0.0, Order::Count, "len"))?.map_err(to_polars)?;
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

/// `quantile` adds the level and the method. A single level only: an expression answers with
/// one scalar per group, and a list of levels would have to become a `List(Float64)`.
#[derive(Deserialize)]
struct QuantileKwargs {
    q: f64,
    method: String,
    nan_policy: String,
}

/// One plugin call of a selection: the column arrives materialised, so the in-memory route
/// answers it in one pass. `propagate` meeting a missing value reports NaN; `raise` fails the
/// query. No cell can be nulled here - a selection cannot overflow.
fn expr_select(
    s: &Series,
    request: Request,
    nan_policy: &str,
    caller: &'static str,
) -> PolarsResult<Series> {
    let policy: NanPolicy = NanPolicy::from_name(nan_policy).map_err(to_polars)?;
    let sel: Select = Select { request, policy, caller };
    let v: Vec<f64> = expr_work(s.len(), || series_select(s, &sel))?.map_err(to_polars)?;
    Ok(Float64Chunked::from_vec(s.name().clone(), v).into_series())
}

#[polars_expr(output_type = Float64)]
fn stats_descriptive_quantile_expr(
    inputs: &[Series],
    kwargs: QuantileKwargs,
) -> PolarsResult<Series> {
    check_levels(&[kwargs.q]).map_err(to_polars)?;
    let method: QuantileMethod = QuantileMethod::from_name(&kwargs.method).map_err(to_polars)?;
    expr_select(
        &inputs[0],
        Request::Quantile { q: vec![kwargs.q], method },
        &kwargs.nan_policy,
        "quantile",
    )
}

#[polars_expr(output_type = Float64)]
fn stats_descriptive_median_expr(inputs: &[Series], kwargs: PolicyKwargs) -> PolarsResult<Series> {
    expr_select(
        &inputs[0],
        Request::Quantile { q: vec![0.5], method: QuantileMethod::Linear },
        &kwargs.nan_policy,
        "median",
    )
}

#[polars_expr(output_type = Float64)]
fn stats_descriptive_min_expr(inputs: &[Series], kwargs: PolicyKwargs) -> PolarsResult<Series> {
    expr_select(&inputs[0], Request::Extreme { max: false }, &kwargs.nan_policy, "min")
}

#[polars_expr(output_type = Float64)]
fn stats_descriptive_max_expr(inputs: &[Series], kwargs: PolicyKwargs) -> PolarsResult<Series> {
    expr_select(&inputs[0], Request::Extreme { max: true }, &kwargs.nan_policy, "max")
}
