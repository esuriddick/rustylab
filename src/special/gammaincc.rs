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
use crate::special::gamma::gamma;
use crate::special::gammainc::gammainc;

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
    let result: f64 = match x {
        // x == 0
        0.0 => 1.0,

        // x > 0
        _ => 1.0 - gammainc(s, x, true)?
    };

    // Output(s)
    if regularized {
        return Ok(smart_round(result));
    } else {
        return Ok(smart_round(result) * gamma(s)?);
    }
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
/// * `s` - Input value of type `f64`.
/// * `x` - Input value of type `f64`.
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
/// 0.058597554109867445
///
/// >>> sp.gammaincc(5, 1000)
/// 0.0
///
/// >>> sp.gammaincc(1.5, 2.5)
/// 0.17179714429673476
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
#[pyfunction(name = "gammaincc")]
#[pyo3(signature = (s, x, regularized = true))]
pub fn gammaincc_py(s: f64, x: f64, regularized: bool) -> PMFResult<f64> {
    gammaincc(s, x, regularized)
}