//-----------------------------------------------------------------------------#
// ---- CRATES (PYTHON)
//-----------------------------------------------------------------------------#
use pyo3::prelude::*;
use crate::pyerr::{PMFError, PMFResult};

//-----------------------------------------------------------------------------#
// ---- CRATES (RUST)
//-----------------------------------------------------------------------------#
use std::f64::NAN;
use crate::utils::smart_round;
use crate::special::lgamma::lgamma;
use crate::special::factorial::factorial;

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
        return Ok(NAN)
    }

    // Engine
    let result: f64;
    if a.fract() == 0.0 && b.fract() == 0.0 && (a + b - 1.0) <= 170.0  {
       let num: f64 = factorial(a - 1.0)? * factorial(b - 1.0)?;
        let den: f64 = factorial(a + b - 1.0)?;
        result = num / den;
    }

    else {
        let num: f64 = lgamma(a)? + lgamma(b)?;
        let den: f64 = lgamma(a + b)?;
        result = (num - den).exp();
    }

    // Output(s)
    return Ok(smart_round(result));
}

// PYTHON
//-----------------------------------------------------------------------------#
/// # beta
/// Computes the Beta function.
///
/// ## Mathematical Definition
/// The function `beta(a, b)` is defined as:
/// 
/// ![beta(a, b)](https://latex.codecogs.com/svg.image?\text{beta}(a,b)=\int_{0}^{1}t^{a-1}(1-t)^{b-1}\,dt=\frac{\Gamma(a)\Gamma(b)}{\Gamma(a&plus;b)})
///
/// ## Arguments
/// * `a` - Input value of type `f64`.
/// * `b` - Input value of type `f64`.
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
/// 7.767746671883274e-114
/// 
/// >>> sp.beta(5, 3)
/// 0.00952380952380989
/// ```
/// 
/// ## References
/// * [Beta Function](https://en.wikipedia.org/wiki/Beta_function)
#[pyfunction(name = "beta")]
pub fn beta_py(a: f64, b: f64) -> PMFResult<f64> {
    beta(a, b)
}