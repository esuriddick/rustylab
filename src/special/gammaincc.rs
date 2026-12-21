//-----------------------------------------------------------------------------#
// ---- CRATES (PYTHON)
//-----------------------------------------------------------------------------#
use pyo3::prelude::*;
use pyo3_polars::derive::polars_expr;
use crate::pyerr::{PMFError, PMFResult};
use crate::utils::{Arg, broadcast1, broadcast2, broadcast2_series};

//-----------------------------------------------------------------------------#
// ---- CRATES (RUST)
//-----------------------------------------------------------------------------#
use polars::prelude::*;
use serde::Deserialize;
use crate::utils::{gammaincc_with_lg, lgamma_dd};

//-----------------------------------------------------------------------------#
// ---- UPPER INCOMPLETE GAMMA FUNCTION
//-----------------------------------------------------------------------------#

// RUST
//-----------------------------------------------------------------------------#
pub fn gammaincc(s: f64, x: f64, regularized: bool) -> PMFResult<f64> {
    // Input(s)
    if s <= 0.0 {
        return Err(PMFError::value("Parameter 's' must be > 0.0."));
    }

    if x < 0.0 {
        return Err(PMFError::value("Parameter 'x' must be >= 0.0."));
    }

    if !(s.is_finite() && x.is_finite()) {
        return Ok(f64::NAN)
    }

    // Engine
    let lgamma_s: (f64, f64) = lgamma_dd(s);
    let result: f64 = gammaincc_with_lg(s, x, regularized, lgamma_s)?;

    // Output(s)
    return Ok(result);
}

// PYTHON
//-----------------------------------------------------------------------------#
/// # Upper Incomplete Gamma [gammaincc]
/// Calculates the value of the (non-)regularized upper incomplete gamma function, which is a generalization of
/// the Gamma function.
///
/// ## Mathematical Definition
/// The function `gammaincc(s, x)` is defined as:
/// 
// tex: \text{gammaincc}(s,x,\text{False})=\int_x^{\infty}t^{s-1}e^{-t}\,dt
/// ![gammaincc(s, x, False)](https://codeberg.org/esuriddick/rustylab/raw/branch/main/images/equations/80baa5aff5512270.svg)
/// 
// tex: \text{gammaincc}(s,x,\text{True})=\frac{1}{\Gamma(s)}\int_x^{\infty}t^{s-1}e^{-t}\,dt
/// ![gammaincc(s, x, True)](https://codeberg.org/esuriddick/rustylab/raw/branch/main/images/equations/c397ad01e5e45cbd.svg)
///
/// ## Arguments
/// * `s` — Input value of type `f64`.
/// * `x` — Input value of type `f64`.
/// * `regularized` — Input value of type `bool` (default: True).
/// 
/// ## Returns
/// By default, it returns the value of the regularized upper incomplete Gamma function given the parameters `s` and `x` as a `f64`.
/// If `regularized = False`, it returns the value of the non-regularized upper incomplete Gamma function given the parameters `s` and `x` as a `f64`.
///
/// ## Examples
/// ```
/// >>> from rustylab import special as sp
/// 
/// >>> sp.gammaincc(0.1, 0.5)
/// 0.05859755410986649
///
/// >>> sp.gammaincc(5, 1000)
/// 0.0
///
/// >>> sp.gammaincc(1.5, 2.5)
/// 0.17179714429673332
/// ```
/// 
/// ## References
/// * [Incomplete Gamma Function](https://en.wikipedia.org/wiki/Incomplete_gamma_function)
/// * [Digital Library of Mathematical Functions](https://dlmf.nist.gov/8.2)
/// * [Digital Library of Mathematical Functions](https://dlmf.nist.gov/8.7)
/// * [Digital Library of Mathematical Functions](https://dlmf.nist.gov/8.12)
/// * [The Asymptotic Expansion of the Incomplete Gamma Functions](https://doi.org/10.1137/0510071)
/// * [Series Expansion](https://en.wikipedia.org/wiki/Series_expansion)
/// * [Improved Kahan–Babuška algorithm](https://en.wikipedia.org/wiki/Kahan_summation_algorithm#Precision)
/// * [Stirling's approximation](https://en.wikipedia.org/wiki/Stirling%27s_approximation)
/// * [Continued Fraction](https://en.wikipedia.org/wiki/Continued_fraction)
/// * [Lentz's algorithm](https://en.wikipedia.org/wiki/Lentz%27s_algorithm)
/// * [Error Function](https://en.wikipedia.org/wiki/Error_function)
#[pyfunction(name = "gammaincc")]
#[pyo3(signature = (s, x, regularized = true))]
pub fn gammaincc_py(
    py: Python<'_>,
    s: Arg<f64>,
    x: Arg<f64>,
    regularized: bool,
) -> PyResult<Py<PyAny>> {
    // Scalar `s` against a column of `x`: lnGamma(s) does not depend on `x`, so compute
    // it once instead of once per element. `pre` is None exactly when `s` is invalid, and
    // that case falls through to `gammaincc` so the error is raised verbatim - a per-
    // element `Err` still becomes a null on the Series path, as before.
    if let Arg::Scalar(sv) = s {
        let pre: Option<(f64, f64)> = if sv > 0.0 && sv.is_finite() {
            Some(lgamma_dd(sv))
        } else {
            None
        };
        return broadcast1(py, x, move |xv: f64| match pre {
            Some(lg) if xv >= 0.0 && xv.is_finite() =>
                gammaincc_with_lg(sv, xv, regularized, lg),
            _ => gammaincc(sv, xv, regularized),
        });
    }
    broadcast2(py, s, x, move |s: f64, x: f64| gammaincc(s, x, regularized))
}

//-----------------------------------------------------------------------------#
// ---- POLARS EXPRESSION PLUGIN
//-----------------------------------------------------------------------------#
#[derive(Deserialize)]
struct GammainccKwargs {
    regularized: bool,
}

#[polars_expr(output_type = Float64)]
fn special_gammaincc_expr(inputs: &[Series], kwargs: GammainccKwargs) -> PolarsResult<Series> {
    let regularized: bool = kwargs.regularized;
    broadcast2_series(
        inputs[0].name().as_str(),
        &inputs[0],
        &inputs[1],
        move |s: f64, x: f64| gammaincc(s, x, regularized),
    )
}
