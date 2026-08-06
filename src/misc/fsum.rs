//-----------------------------------------------------------------------------#
// ---- CRATES (PYTHON)
//-----------------------------------------------------------------------------#
use pyo3::prelude::*;
use pyo3::types::{PyList, PyIterator};
use pyo3::exceptions::PyValueError;
use pyo3_polars::{PySeries, PyDataFrame};
use pyo3_polars::derive::polars_expr;
use crate::pyerr::{PMFError, PMFResult};

//-----------------------------------------------------------------------------#
// ---- CRATES (RUST)
//-----------------------------------------------------------------------------#
use core::f64::{NAN, INFINITY, NEG_INFINITY};
use polars::prelude::*;
use crate::utils::{BroadcastIn, two_sum};

//-----------------------------------------------------------------------------#
// ---- FSUM FUNCTION
//-----------------------------------------------------------------------------#

// RUST
//-----------------------------------------------------------------------------#
pub fn fsum<I>(iter: I) -> PMFResult<f64>
where
    I: IntoIterator<Item = f64>,
{
    // Input(s)
    let mut pos_inf: bool = false;
    let mut neg_inf: bool = false;
    let mut partials: Vec<f64> = Vec::with_capacity(64);
 
    // Engine
    for mut x in iter {
 
        // Edge cases
        if !x.is_finite() {
            if x.is_nan() {
                return Ok(NAN);
            }
            if x.is_sign_positive() {
                pos_inf = true;
            } else {
                neg_inf = true;
            }
            continue;
        }
 
        if partials.len() == partials.capacity() {
            partials.reserve(1);
        }
 
        // Main distillation loop
        unsafe {
            let len: usize = partials.len();
            let ptr: *mut f64 = partials.as_mut_ptr();
            let mut i: usize = 0usize;
 
            for j in 0..len {
                let y: f64 = *ptr.add(j);
                let (hi, lo) = two_sum(x, y);
                if lo != 0.0 {
                    *ptr.add(i) = lo;
                    i += 1;
                }
                x = hi;
            }
            *ptr.add(i) = x;
            partials.set_len(i + 1);
        }
    }
 
    // Resolve infinities
    match (pos_inf, neg_inf) {
        (true, true)  => return Ok(NAN),
        (true, false) => return Ok(INFINITY),
        (false, true) => return Ok(NEG_INFINITY),
        (false, false) => {}
    }
 
    // Final summation
    let mut n: usize = partials.len();
    let result: f64 = if n == 0 { 0.0 } else {
        let mut hi: f64 = partials[n - 1];
        let mut lo: f64 = 0.0;
        while n > 1 {
            n -= 1;
            let (s, e) = two_sum(hi, partials[n - 1]);
            hi = s;
            lo = e;
            if lo != 0.0 { break; }
        }
        // Round-half-even across partials
        if n > 1 && ((lo < 0.0 && partials[n - 2] < 0.0)
                || (lo > 0.0 && partials[n - 2] > 0.0)) {
            let y: f64 = 2.0 * lo;
            let x2: f64 = hi + y;
            if y == x2 - hi { hi = x2; }
        }
        hi
    };
 
    // Output(s)
    if result.is_nan() {
        return Err(PMFError::overflow("An overflow error was encountered."));
    } else {
        return Ok(result)
    };
}

/// Exact sum of one numeric column, nulls skipped.
///
/// Two failure kinds, two channels, because the callers treat them differently:
/// the outer `PolarsResult` is a wrong dtype - a user error that must reach Python
/// as an exception on every path - while the inner `PMFResult` is the kernel's own
/// overflow, which the DataFrame and expression paths turn into a null.
fn fsum_series(s: &Series) -> PolarsResult<PMFResult<f64>> {
    // `Series::cast` would *parse* a Utf8 column into floats, so the dtype has to be
    // screened first. `is_primitive_numeric()` also excludes Boolean, Decimal and the
    // temporal dtypes, none of which have a meaningful floating-point sum.
    if !s.dtype().is_primitive_numeric() {
        polars_bail!(
            InvalidOperation:
            "fsum expected a numeric column, got '{}' of dtype {}", s.name(), s.dtype()
        );
    }

    // Same cast-and-rechunk the `special` broadcasts use, so an Int64 or Float32
    // column arrives here as a single Float64 chunk.
    let ca: Float64Chunked = <f64 as BroadcastIn>::to_ca(s)?;

    // `cont_slice` succeeds iff there is one chunk and no nulls: the whole column is
    // one `&[f64]` and `fsum` streams it without touching the validity bitmap. The
    // fallback drops nulls on the way through.
    Ok(match ca.cont_slice() {
        Ok(vals) => fsum(vals.iter().copied()),
        Err(_)   => fsum(ca.iter().flatten()),
    })
}

/// Reduces every column of `df` to its exact sum, returning a one-row frame with the
/// same column names - the shape of `DataFrame::sum()`.
fn fsum_dataframe(py: Python<'_>, df: DataFrame) -> PyResult<Py<PyAny>> {
    let out: DataFrame = py
        .detach(|| -> PolarsResult<DataFrame> {
            let cols: Vec<Column> = df
                .columns()
                .iter()
                .map(|c| {
                    let s: &Series = c.as_materialized_series();
                    // `?` on the dtype error fails the whole frame; `.ok()` on the
                    // kernel error nulls only this cell. That is the module rule:
                    // a Polars result never fails wholesale on a value error.
                    let v: Option<f64> = fsum_series(s)?.ok();
                    Ok(Float64Chunked::from_iter_options(
                        s.name().clone(),
                        core::iter::once(v),
                    ).into_column())
                })
                .collect::<PolarsResult<Vec<Column>>>()?;
            DataFrame::new(1, cols)
        })
        .map_err(|e: PolarsError| PyValueError::new_err(e.to_string()))?;

    Ok(PyDataFrame(out).into_pyobject(py)?.into_any().unbind())
}

// PYTHON
//-----------------------------------------------------------------------------#
/// # fsum
/// Computes the exact floating-point sum of an iterable of values.
///
/// ## Mathematical Definition
/// Given a sequence of floating-point values `x₁, x₂, ..., xₙ`, `fsum` returns
/// the nearest IEEE 754 double to the exact infinite-precision sum:
/// 
/// ![fsum](https://latex.codecogs.com/svg.image?%5Ctext%7Bfsum%7D(x_1,%5Cldots,x_n)=%5Ctext%7Bround%7D%5C!%5Cleft(%5Csum_%7Bi=1%7D%5E%7Bn%7Dx_i%5Cright))
///
/// ## Arguments
/// * `iter` — An iterable of `f64` values.
/// 
/// ## Returns
/// The correctly-rounded sum of all input values.
///
/// ## Examples
/// ```
/// >>> from rustylab import misc as rl
/// 
/// >>> rl.fsum([0.1, 0.2, 0.3])
/// 0.6
/// 
/// >>> rl.fsum([1e100, -1e100, 1.0])
/// 1.0
/// 
/// >>> rl.fsum([1, float('inf'), 2])
/// inf
/// ```
/// 
/// ## References
/// * [Shewchuk (1997) — Adaptive Precision Floating-Point Arithmetic](https://doi.org/10.1007/PL00009321)
#[pyfunction(name = "fsum")]
pub fn fsum_py(py: Python<'_>, iterable: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
    // Fast path: Python list — stream elements straight into `fsum` instead of
    // collecting a throwaway `Vec<f64>` first. This drops one O(n) allocation
    // and the extra pass over that buffer. Extraction can fail, so the first
    // error is captured out-of-band; `map_while` stops the iterator on that
    // error (mirroring the short-circuit of the old `collect::<Result<_>>()?`),
    // and it takes precedence over whatever `fsum` computed on the prefix.
    if let Ok(list) = iterable.cast::<PyList>() {
        let mut err: Option<PMFError> = None;
        let result = fsum(list.iter().map_while(|item| {
            match item.extract::<f64>() {
                Ok(v) => Some(v),
                Err(e) => {
                    err = Some(PMFError::from(e));
                    None
                }
            }
        }));
        let value: f64 = match err {
            Some(e) => return Err(e.into()),
            None => result?,
        };
        return Ok(value.into_pyobject(py)?.into_any().unbind());
    }

    // Polars Series: one column in, one Python float out. This branch has to come
    // before the generic iterator fallback, which would otherwise sum a `pl.Series`
    // one FFI crossing at a time - and raise on the first null instead of skipping
    // it. `PySeries::extract` duck-types on the `_s` attribute, exactly like
    // `crate::utils::Arg`.
    if let Ok(s) = iterable.extract::<PySeries>() {
        let value: f64 = py
            .detach(|| fsum_series(&s.0))
            .map_err(|e: PolarsError| PyValueError::new_err(e.to_string()))??;
        return Ok(value.into_pyobject(py)?.into_any().unbind());
    }

    // Polars DataFrame: reduced column by column into a one-row frame.
    if let Ok(df) = iterable.extract::<PyDataFrame>() {
        return fsum_dataframe(py, df.0);
    }

    // Polars LazyFrame: collected here rather than through `pyo3_polars::PyLazyFrame`,
    // which would mean enabling the `lazy` feature on both `pyo3-polars` and `polars`
    // (the latter is `default-features = false`) to buy a single `.collect()` call.
    // `_ldf` is the LazyFrame's internal handle, the same duck-type `PySeries` uses.
    if iterable.hasattr("_ldf")? {
        let df: PyDataFrame = iterable.call_method0("collect")?.extract()?;
        return fsum_dataframe(py, df.0);
    }

    // Slow path: arbitrary iterable — unavoidable per-element FFI crossing, but
    // still streamed (no intermediate Vec). Both the iteration step and the
    // extraction can fail; either failure is captured and stops the iterator.
    let mut err: Option<PMFError> = None;
    let result = fsum(
        PyIterator::from_object(iterable)?.map_while(|item| {
            match item.and_then(|obj| obj.extract::<f64>()) {
                Ok(v) => Some(v),
                Err(e) => {
                    err = Some(PMFError::from(e));
                    None
                }
            }
        })
    );
    let value: f64 = match err {
        Some(e) => return Err(e.into()),
        None => result?,
    };
    Ok(value.into_pyobject(py)?.into_any().unbind())
}

//-----------------------------------------------------------------------------#
// ---- POLARS EXPRESSION PLUGIN
//-----------------------------------------------------------------------------#
// The symbol is exported from the cdylib by function name, so it must be unique
// across the whole crate - hence the `misc_` prefix. Unlike every `special_*`
// expression this one is a reduction rather than a map: n rows in, one row out,
// which is why the Python wrapper registers it `returns_scalar=True` instead of
// `is_elementwise=True`.
#[polars_expr(output_type = Float64)]
fn misc_fsum_expr(inputs: &[Series]) -> PolarsResult<Series> {
    let s: &Series = &inputs[0];
    // Overflow nulls the single output cell; only a wrong dtype fails the query.
    let value: Option<f64> = fsum_series(s)?.ok();
    Ok(Float64Chunked::from_iter_options(
        s.name().clone(),
        core::iter::once(value),
    ).into_series())
}