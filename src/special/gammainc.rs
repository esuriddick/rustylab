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
use crate::utils::{gammainc_with_lg, lgamma_dd};

//-----------------------------------------------------------------------------#
// ---- LOWER INCOMPLETE GAMMA FUNCTION
//-----------------------------------------------------------------------------#

// RUST
//-----------------------------------------------------------------------------#
pub fn gammainc(s: f64, x: f64, regularized: bool) -> PMFResult<f64> {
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
    let result: f64 = gammainc_with_lg(s, x, regularized, lgamma_s)?;

    // Output(s)
    return Ok(result);
}

// PYTHON
//-----------------------------------------------------------------------------#
/// # Lower Incomplete Gamma [gammainc]
/// Calculates the value of the (non-)regularized lower incomplete gamma function, which is a generalization of
/// the Gamma function.
///
/// ## Mathematical Definition
/// The function `gammainc(s, x)` is defined as:
/// 
// tex: \text{gammainc}(s,x,\text{False})=\int_0^x t^{s-1}e^{-t}\,dt
/// ![gammainc(s, x, False)](https://codeberg.org/esuriddick/rustylab/raw/branch/main/images/equations/fc86997cfdfd123d.svg)
/// 
// tex: \text{gammainc}(s,x,\text{True})=\frac{1}{\Gamma(s)}\int_0^x t^{s-1}e^{-t}\,dt
/// ![gammainc(s, x, True)](https://codeberg.org/esuriddick/rustylab/raw/branch/main/images/equations/d4568fc7f3c71aa8.svg)
///
/// ## Arguments
/// * `s` — Input value of type `f64`.
/// * `x` — Input value of type `f64`.
/// * `regularized` — Input value of type `bool` (default: True).
/// 
/// ## Returns
/// By default, it returns the value of the regularized lower incomplete Gamma function given the parameters `s` and `x` as a `f64`.
/// If `regularized = False`, it returns the value of the non-regularized lower incomplete Gamma function given the parameters `s` and `x` as a `f64`.
///
/// ## Examples
/// ```
/// >>> from rustylab import special as sp
/// 
/// >>> sp.gammainc(0.1, 0.5)
/// 0.9414024458901336
///
/// >>> sp.gammainc(5, 1000)
/// 1.0
///
/// >>> sp.gammainc(1.5, 2.5)
/// 0.8282028557032667
/// ```
/// 
/// ## References
/// * [Incomplete Gamma Function](https://en.wikipedia.org/wiki/Incomplete_gamma_function)
/// * [Digital Library of Mathematical Functions](https://dlmf.nist.gov/8.2)
/// * [Digital Library of Mathematical Functions](https://dlmf.nist.gov/8.12)
/// * [The Asymptotic Expansion of the Incomplete Gamma Functions](https://doi.org/10.1137/0510071)
/// * [Series Expansion](https://en.wikipedia.org/wiki/Series_expansion)
/// * [Improved Kahan–Babuška algorithm](https://en.wikipedia.org/wiki/Kahan_summation_algorithm#Precision)
/// * [Stirling's approximation](https://en.wikipedia.org/wiki/Stirling%27s_approximation)
/// * [Continued Fraction](https://en.wikipedia.org/wiki/Continued_fraction)
/// * [Lentz's algorithm](https://en.wikipedia.org/wiki/Lentz%27s_algorithm)
/// * [Error Function](https://en.wikipedia.org/wiki/Error_function)
#[pyfunction(name = "gammainc")]
#[pyo3(signature = (s, x, regularized = true))]
pub fn gammainc_py(
    py: Python<'_>,
    s: Arg<f64>,
    x: Arg<f64>,
    regularized: bool,
) -> PyResult<Py<PyAny>> {
    // Scalar `s` against a column of `x`: lnGamma(s) does not depend on `x`, so compute
    // it once instead of once per element. `pre` is None exactly when `s` is invalid, and
    // that case falls through to `gammainc` so the error is raised verbatim - a per-
    // element `Err` still becomes a null on the Series path, as before.
    if let Arg::Scalar(sv) = s {
        let pre: Option<(f64, f64)> = if sv > 0.0 && sv.is_finite() {
            Some(lgamma_dd(sv))
        } else {
            None
        };
        return broadcast1(py, x, move |xv: f64| match pre {
            Some(lg) if xv >= 0.0 && xv.is_finite() =>
                gammainc_with_lg(sv, xv, regularized, lg),
            _ => gammainc(sv, xv, regularized),
        });
    }
    broadcast2(py, s, x, move |s: f64, x: f64| gammainc(s, x, regularized))
}

//-----------------------------------------------------------------------------#
// ---- POLARS EXPRESSION PLUGIN
//-----------------------------------------------------------------------------#
#[derive(Deserialize)]
struct GammaincKwargs {
    regularized: bool,
}

#[polars_expr(output_type = Float64)]
fn special_gammainc_expr(inputs: &[Series], kwargs: GammaincKwargs) -> PolarsResult<Series> {
    let regularized: bool = kwargs.regularized;
    broadcast2_series(
        inputs[0].name().as_str(),
        &inputs[0],
        &inputs[1],
        move |s: f64, x: f64| gammainc(s, x, regularized),
    )
}