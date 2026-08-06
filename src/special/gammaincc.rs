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
use crate::utils::gammaincc_with_lg;
use crate::special::lgamma::lgamma;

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
        return Ok(NAN)
    }

    // Engine
    let lgamma_s:f64 = lgamma(s)?;
    let result: f64 = gammaincc_with_lg(s, x, regularized, lgamma_s)?;

    // Output(s)
    return Ok(result);
}

// PYTHON
//-----------------------------------------------------------------------------#
/// # gammaincc
/// Calculates the value of the (non-)regularized upper incomplete gamma function, which is a generalization of
/// the Gamma function.
///
/// ## Mathematical Definition
/// The function `gammaincc(s, x)` is defined as:
/// 
/// ![gammaincc(s, x, False)](https://latex.codecogs.com/svg.image?\text{gammaincc}(s,x,\text{False})=\int_x^{\infty}t^{s-1}e^{-t}\,dt)
/// 
/// ![gammaincc(s, x, True)](https://latex.codecogs.com/svg.image?\text{gammaincc}(s,x,\text{True})=\frac{1}{\Gamma(a)}\times\int_x^{\infty}t^{s-1}e^{-t}\,dt)
///
/// ## Arguments
/// * `s` — Input value of type `f64`.
/// * `x` — Input value of type `f64`.
/// * `regularized` - Input value of type `bool` (default: True).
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
/// 0.058597554109866445
///
/// >>> sp.gammaincc(5, 1000)
/// 0.0
///
/// >>> sp.gammaincc(1.5, 2.5)
/// 0.17179714429673326
/// ```
/// 
/// ## References
/// * [Incomplete Gamma Function](https://en.wikipedia.org/wiki/Incomplete_gamma_function)
/// * [Digital Library of Mathematical Functions](https://dlmf.nist.gov/8.2)
/// * [Digital Library of Mathematical Functions](https://dlmf.nist.gov/8.7)
/// * [Series Expansion](https://en.wikipedia.org/wiki/Series_expansion)
/// * [Improved Kahan–Babuška algorithm](https://en.wikipedia.org/wiki/Kahan_summation_algorithm#Precision)
/// * [Stirling's approximation](https://en.wikipedia.org/wiki/Stirling%27s_approximation)
/// * [Continued Fraction](https://en.wikipedia.org/wiki/Continued_fraction)
/// * [Lentz's algorithm](https://en.wikipedia.org/wiki/Lentz%27s_algorithm)
#[pyfunction(name = "gammaincc")]
#[pyo3(signature = (s, x, regularized = true))]
pub fn gammaincc_py(
    py: Python<'_>,
    s: Arg<f64>,
    x: Arg<f64>,
    regularized: bool,
) -> PyResult<Py<PyAny>> {
    broadcast2(py, s, x, move |s: f64, x: f64| gammaincc(s, x, regularized))
}

//-----------------------------------------------------------------------------#
// ---- POLARS EXPRESSION PLUGIN
//-----------------------------------------------------------------------------#
// `regularized` is a scalar flag rather than per-element data, and `BroadcastIn`
// only covers numeric natives, so it cannot arrive as a third `Series`. It
// travels as plugin kwargs instead: polars pickles the Python dict, and
// `pyo3_polars` decodes it here through `serde`.
#[derive(Deserialize)]
struct GammainccKwargs {
    regularized: bool,
}

// The symbol is exported from the cdylib by function name, so it must be unique
// across the whole crate - hence the `special_` prefix.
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
