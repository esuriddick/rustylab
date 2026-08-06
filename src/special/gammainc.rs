//-----------------------------------------------------------------------------#
// ---- CRATES (PYTHON)
//-----------------------------------------------------------------------------#
use pyo3::prelude::*;
use pyo3_polars::derive::polars_expr;
use crate::pyerr::{PMFError, PMFResult};
use crate::utils::{Arg, broadcast2, broadcast2_series};

//-----------------------------------------------------------------------------#
// ---- CRATES (RUST)
//-----------------------------------------------------------------------------#
use polars::prelude::*;
use serde::Deserialize;
use core::f64::{NAN};
use crate::utils::gammainc_with_lg;
use crate::special::lgamma::lgamma;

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
        return Ok(NAN)
    }

    // Engine
    let lgamma_s:f64 = lgamma(s)?;
    let result: f64 = gammainc_with_lg(s, x, regularized, lgamma_s)?;

    // Output(s)
    return Ok(result);
}

// PYTHON
//-----------------------------------------------------------------------------#
/// # gammainc
/// Calculates the value of the (non-)regularized lower incomplete gamma function, which is a generalization of
/// the Gamma function.
///
/// ## Mathematical Definition
/// The function `gammainc(s, x)` is defined as:
/// 
/// ![gammainc(s, x, False)](https://latex.codecogs.com/svg.image?\text{gammainc}(s,x,\text{False})=\int_0^st^{s-1}e^{-t}\,dt)
/// 
/// ![gammainc(s, x, True)](https://latex.codecogs.com/svg.image?\text{gammainc}(s,x,\text{True})=\frac{1}{\Gamma(a)}\times\int_0^st^{s-1}e^{-t}\,dt)
///
/// ## Arguments
/// * `s` — Input value of type `f64`.
/// * `x` — Input value of type `f64`.
/// * `regularized` - Input value of type `bool` (default: True).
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
/// 0.9414024458901326
///
/// >>> sp.gammainc(5, 1000)
/// 1.0
///
/// >>> sp.gammainc(1.5, 2.5)
/// 0.8282028557032658
/// ```
/// 
/// ## References
/// * [Incomplete Gamma Function](https://en.wikipedia.org/wiki/Incomplete_gamma_function)
/// * [Digital Library of Mathematical Functions](https://dlmf.nist.gov/8.2)
/// * [Series Expansion](https://en.wikipedia.org/wiki/Series_expansion)
/// * [Improved Kahan–Babuška algorithm](https://en.wikipedia.org/wiki/Kahan_summation_algorithm#Precision)
/// * [Stirling's approximation](https://en.wikipedia.org/wiki/Stirling%27s_approximation)
/// * [Continued Fraction](https://en.wikipedia.org/wiki/Continued_fraction)
/// * [Lentz's algorithm](https://en.wikipedia.org/wiki/Lentz%27s_algorithm)
#[pyfunction(name = "gammainc")]
#[pyo3(signature = (s, x, regularized = true))]
pub fn gammainc_py(
    py: Python<'_>,
    s: Arg<f64>,
    x: Arg<f64>,
    regularized: bool,
) -> PyResult<Py<PyAny>> {
    broadcast2(py, s, x, move |s: f64, x: f64| gammainc(s, x, regularized))
}

//-----------------------------------------------------------------------------#
// ---- POLARS EXPRESSION PLUGIN
//-----------------------------------------------------------------------------#
// `regularized` is a scalar flag rather than per-element data, and `BroadcastIn`
// only covers numeric natives, so it cannot arrive as a third `Series`. It
// travels as plugin kwargs instead: polars pickles the Python dict, and
// `pyo3_polars` decodes it here through `serde`.
#[derive(Deserialize)]
struct GammaincKwargs {
    regularized: bool,
}

// The symbol is exported from the cdylib by function name, so it must be unique
// across the whole crate - hence the `special_` prefix.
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