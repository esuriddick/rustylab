//-----------------------------------------------------------------------------#
// ---- CRATES (PYTHON)
//-----------------------------------------------------------------------------#
use pyo3::prelude::*;
use crate::pyerr::{PMFError, PMFResult};

//-----------------------------------------------------------------------------#
// ---- CRATES (RUST)
//-----------------------------------------------------------------------------#
use core::f64::NAN;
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
        result = (factorial(a - 1.0)? * factorial(b - 1.0)?) / factorial(a + b - 1.0)?;
    }

    else {
        // Asymptotic expansion of ln B(big, small) to avoid catastrophic cancellation
        let (big, small) = if a >= b { (a, b) } else { (b, a) };
        if big > 1e3 && small < big * 1e-3 {
            let x: f64 = big;
            let d: f64 = small;
            let xd: f64 = x + d;

            let lgamma_diff: f64 =
                (-d).mul_add(x.ln(), d)                  // -d*ln(x) + d
                - (x + d - 0.5) * (d / x).ln_1p()             // -(x+d-0.5)*ln1p(d/x)
                + (1.0 / 12.0)  * (d / (x * xd))              // 1/(12x) - 1/(12(x+d))
                - (1.0 / 360.0) * (1.0 / x.powi(3) - 1.0 / xd.powi(3))
                + (1.0 / 1260.0)* (1.0 / x.powi(5) - 1.0 / xd.powi(5));

            result = (lgamma(small)? + lgamma_diff).exp();
        } else {
            result = (lgamma(a)? + lgamma(b)? - lgamma(a + b)?).exp();
        }
    }

    // Output(s)
    return Ok(result);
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
/// 7.767746671881509e-114
/// 
/// >>> sp.beta(5, 3)
/// 0.009523809523809525
/// ```
/// 
/// ## References
/// * [Beta Function](https://en.wikipedia.org/wiki/Beta_function)
#[pyfunction(name = "beta")]
pub fn beta_py(a: f64, b: f64) -> PMFResult<f64> {
    beta(a, b)
}