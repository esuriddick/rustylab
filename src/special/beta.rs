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
use crate::special::{lbeta::lbeta_dd, factorial::factorial};

//-----------------------------------------------------------------------------#
// ---- BETA FUNCTION
//-----------------------------------------------------------------------------#

// RUST
//-----------------------------------------------------------------------------#
pub fn beta(a: f64, b: f64) -> PMFResult<f64> {
    // Input(s)
    if a <= 0.0 {
        return Err(PMFError::value("Parameter 'a' must be > 0.0."));
    }

    if b <= 0.0 {
        return Err(PMFError::value("Parameter 'b' must be > 0.0."));
    }

    if !(a.is_finite() && b.is_finite()) {
        return Ok(f64::NAN)
    }

    // Engine
    let result: f64 = if a.fract() == 0.0 && b.fract() == 0.0 && (a + b - 1.0) <= 170.0  {
        (factorial(a - 1.0)? * factorial(b - 1.0)?) / factorial(a + b - 1.0)?
    }

    else {
        // ln B(a, b) as an unevaluated (hi, lo) pair: exp of a single-f64 exponent
        // caps the result at |ln B|·eps — 2.9e-14 at (175, 200) — while applying the
        // residual after exp restores ~1e-16 relative.
        let (hi, lo): (f64, f64) = lbeta_dd(a, b);
        let e: f64 = hi.exp();
        if e > 0.0 && e.is_finite() {
            e.mul_add(lo, e) // e·(1 + lo) = exp(hi + lo)
        } else {
            e // Under/overflowed: the residual is worth nothing there
        }
    };

    // Output(s)
    return Ok(result);
}

// PYTHON
//-----------------------------------------------------------------------------#
/// # Beta [beta]
/// Computes the Beta function.
///
/// ## Mathematical Definition
/// The function `beta(a, b)` is defined as:
/// 
// tex: \text{beta}(a,b)=\int_{0}^{1}t^{a-1}(1-t)^{b-1}\,dt=\frac{\Gamma(a)\Gamma(b)}{\Gamma(a+b)}
/// ![beta(a, b)](https://codeberg.org/esuriddick/rustylab/raw/branch/main/images/equations/00f4f124f4f377e2.svg)
///
/// ## Arguments
/// * `a` — Input value of type `f64`.
/// * `b` — Input value of type `f64`.
/// 
/// ## Returns
/// The value of the Beta function given the parameters `a` and `b` as a `f64`.
///
/// ## Examples
/// ```
/// >>> from rustylab import special as sp
/// 
/// >>> sp.beta(1, 20)
/// 0.05
/// 
/// >>> sp.beta(175, 200)
/// 7.767746671880116e-114
/// 
/// >>> sp.beta(5, 3)
/// 0.009523809523809525
/// ```
/// 
/// ## References
/// * [Beta Function](https://en.wikipedia.org/wiki/Beta_function)
#[pyfunction(name = "beta")]
pub fn beta_py(py: Python<'_>, a: Arg<f64>, b: Arg<f64>) -> PyResult<Py<PyAny>> {
    broadcast2(py, a, b, beta)
}

//-----------------------------------------------------------------------------#
// ---- POLARS EXPRESSION PLUGIN
//-----------------------------------------------------------------------------#
#[polars_expr(output_type = Float64)]
fn special_beta_expr(inputs: &[Series]) -> PolarsResult<Series> {
    broadcast2_series(inputs[0].name().as_str(), &inputs[0], &inputs[1], beta)
}