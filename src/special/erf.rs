//-----------------------------------------------------------------------------#
// ---- CRATES (PYTHON)
//-----------------------------------------------------------------------------#
use pyo3::prelude::*;
use crate::pyerr::PMFResult;

//-----------------------------------------------------------------------------#
// ---- CRATES (RUST)
//-----------------------------------------------------------------------------#
use std::f64::NAN;
use crate::utils::smart_round;
use crate::special::erfc::erfc;

//-----------------------------------------------------------------------------#
// ---- ERROR FUNCTIONS
//-----------------------------------------------------------------------------#

// RUST
//-----------------------------------------------------------------------------#
pub fn erf(x: f64) -> PMFResult<f64> {
    if !(x.is_finite()) {
        return Ok(NAN)
    } else {
        return Ok(smart_round(1.0 - erfc(x)?))
    }
}

// PYTHON
//-----------------------------------------------------------------------------#
/// # erf
/// Computes the Error function (also called the Gauss error function).
///
/// ## Mathematical Definition
/// The function `erf(x)` is defined as:
/// 
/// ![erf(x)](https://latex.codecogs.com/svg.image?\text{erf}(x)=\frac{2}{\sqrt{\pi}}\int_{0}^{x}e^{-t^2}\,dt&space;)
///
/// ## Arguments
/// * `x` - Input value of type `f64`.
/// 
/// ## Returns
/// The value of the Error function given the parameter `x` as a `f64`.
///
/// ## Examples
/// ```
/// >>> from rustylab import special as sp
/// 
/// >>> sp.erf(1)
/// 0.8427007929497148
/// 
/// >>> sp.erf(-1)
/// -0.8427007929497148
/// 
/// >>> sp.erf(3)
/// 0.9999779095030014
/// ```
/// 
/// ## References
/// * [Error Function](https://en.wikipedia.org/wiki/Error_function)
/// * [Rational Chebyshev Approximations for the Error Function](https://www.ams.org/journals/mcom/1969-23-107/S0025-5718-1969-0247736-4/S0025-5718-1969-0247736-4.pdf)
#[pyfunction(name = "erf")]
pub fn erf_py(x: f64) -> PMFResult<f64> {
    erf(x)
}