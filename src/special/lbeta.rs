//-----------------------------------------------------------------------------#
// ---- CRATES (PYTHON)
//-----------------------------------------------------------------------------#
use pyo3::prelude::*;
use crate::pyerr::{PMFError, PMFResult};

//-----------------------------------------------------------------------------#
// ---- CRATES (RUST)
//-----------------------------------------------------------------------------#
use core::f64::NAN;
use crate::utils::smart_round;
use crate::special::lfactorial::lfactorial;
use crate::special::lgamma::lgamma;

//-----------------------------------------------------------------------------#
// ---- NATURAL LOGARITHM BETA FUNCTION
//-----------------------------------------------------------------------------#

// RUST
//-----------------------------------------------------------------------------#
pub fn lbeta(a: f64, b: f64) -> PMFResult<f64> {
    // Input(s)
    if a <= 0.0 {
        return Err(PMFError::value("Parameter 'a' must be > 0.0."));
    }

    if b <= 0.0 {
        return Err(PMFError::value("Parameter 'b' must be > 0.0."));
    }

    if !(a.is_finite() && b.is_finite()) {
        return Ok(NAN)
    }

    // Engine
    let result: f64;
    if a.fract() == 0.0 && b.fract() == 0.0 {
        result = lfactorial(a - 1.0)? + lfactorial(b - 1.0)? - lfactorial(a + b - 1.0)?;
    }

    else {
        result = lgamma(a)? + lgamma(b)? - lgamma(a + b)?;
    }

    // Output(s)
    return Ok(smart_round(result));
}

// PYTHON
//-----------------------------------------------------------------------------#
/// # lbeta
/// Computes the natural logarithm of the Beta function.
///
/// ## Mathematical Definition
/// The function `lbeta(a, b)` is defined as:
/// 
/// ![lbeta(a, b)](https://latex.codecogs.com/svg.image?\text{betaln}(a,b)=\ln\!\left(\int_{0}^{1}t^{a-1}(1-t)^{b-1}\,dt\right)=\ln\Gamma(a)&plus;\ln\Gamma(b)-\ln\Gamma(a&plus;b))
///
/// ## Arguments
/// * `a` — Input value of type `f64`.
/// * `b` — Input value of type `f64`.
/// 
/// ## Returns
/// The value of the natural logarithm of the Beta function given the parameters `a` and `b`
/// as a `f64`.
///
/// ## Examples
/// ```
/// >>> from rustylab import special as sp
/// 
/// >>> sp.lbeta(1, 20)
/// -2.9957322735539904
/// 
/// >>> sp.lbeta(175, 200)
/// -260.4447204826197
/// 
/// >>> sp.lbeta(5, 3)
/// -4.653960350157524
/// ```
/// 
/// ## References
/// * [Beta Function](https://en.wikipedia.org/wiki/Beta_function)
#[pyfunction(name = "lbeta")]
pub fn lbeta_py(a: f64, b: f64) -> PMFResult<f64> {
    lbeta(a, b)
}