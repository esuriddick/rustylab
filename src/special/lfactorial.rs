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
use crate::special::lgamma::lgamma;

//-----------------------------------------------------------------------------#
// ---- FACTORIAL FUNCTION
//-----------------------------------------------------------------------------#

// RUST
//-----------------------------------------------------------------------------#
pub fn lfactorial(n: f64) -> PMFResult<f64> {
    // Input(s)
    if n < 0.0 {
        return Err(PMFError::value("Parameter 'n' must be >= 0.0."));
    }
    if n.fract() != 0.0 {
        return Err(PMFError::value("Parameter 'n' must be an integer."));
    }
    if !(n.is_finite()) {
        return Ok(NAN);
    }

    // Engine & Output(s)
    let n_int: u32 = n as u32;
    let result: f64 = match n_int {
        // ln(0!) = ln(1!) = 0
        0 | 1 => 0.0,

        // Sum of natural logarithms (up to and including 20)
        2..=20 => (2..=n_int).map(|k: u32| (k as f64).ln()).sum(),

        // Natural logarithm of the gamma function
        _ => lgamma(n + 1.0)?
    };

    // Output(s)
    return Ok(smart_round(result));
}

// PYTHON
//-----------------------------------------------------------------------------#
/// # lfactorial
/// Computes the natural logarithm of the factorial of value `n` (i.e., `ln(n!)`).
///
/// ## Mathematical Definition
/// The function `lfactorial(n)` is defined as the sum of the natural logarithms of all integers from 1 to `n`:
/// 
/// ![lfactorial(n)](https://latex.codecogs.com/svg.image?$%5Cln(n!)=%5Csum_%7Bk=1%7D%5E%7Bn%7D%5Cln(k)$)
///
/// ## Arguments
/// * `n` — Input value of type `f64`.
/// 
/// ## Returns
/// The natural logarithm of `n!`.
///
/// ## Examples
/// ```
/// >>> from rustylab import special as sp
/// 
/// >>> sp.lfactorial(10)
/// 15.104412573075518
/// 
/// >>> sp.lfactorial(30)
/// 74.65823634883017
///
/// >>> sp.lfactorial(5)
/// 4.787491742782046
/// ```
/// 
/// ## References
/// * [Factorial](https://en.wikipedia.org/wiki/Factorial)
#[pyfunction(name = "lfactorial")]
pub fn lfactorial_py(n: f64) -> PMFResult<f64> {
    lfactorial(n)
}