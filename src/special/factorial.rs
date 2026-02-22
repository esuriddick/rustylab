//-----------------------------------------------------------------------------#
// ---- CRATES (PYTHON)
//-----------------------------------------------------------------------------#
use pyo3::prelude::*;
use crate::pyerr::{PMFError, PMFResult};

//-----------------------------------------------------------------------------#
// ---- CRATES (RUST)
//-----------------------------------------------------------------------------#
use std::f64::{NAN, INFINITY};
use crate::utils::smart_round;

//-----------------------------------------------------------------------------#
// ---- FACTORIAL FUNCTION
//-----------------------------------------------------------------------------#

// RUST
//-----------------------------------------------------------------------------#
pub fn factorial(n: f64) -> PMFResult<f64> {
    // Input(s)
    if n < 0.0 {
        return Err(PMFError::value("Parameter 'n' must be >= 0.0."));
    }
    if n.fract() != 0.0 {
        return Err(PMFError::value("Parameter 'n' must be an integer."));
    }
    if n > 170.0 {
        return Ok(INFINITY);
    }

    if !(n.is_finite()) {
        return Ok(NAN)
    }

    // Engine & Output(s)
    match n {
        // n in {0; 1}
        0.0 | 1.0 => return Ok(1.0),

        // Exact factorial
        _ => {
            let result: f64 = (2..=n as u128).map(|x: u128| x as f64).product();
            return Ok(smart_round(result));
        }
    }
}

// PYTHON
//-----------------------------------------------------------------------------#
/// # factorial
/// Computes the factorial of value `n`.
///
/// ## Mathematical Definition
/// The function `factorial(n)` is defined as the product of all integers from 1 until `n` :
/// 
/// ![factorial(n)](https://latex.codecogs.com/svg.image?\text{factorial}(n)=n!=1\times&space;2\times\dots\times&space;n)
///
/// ## Arguments
/// * `n` - Input value of type `u64`.
/// 
/// ## Returns
/// The factorial of `n` as a `f64`.
///
/// ## Examples
/// ```
/// >>> from rustylab import special as sp
/// 
/// >>> int(sp.factorial(10))
/// 3628800
/// 
/// >>> int(sp.factorial(30))
/// 265252859812191032188804700045312
///
/// >>> int(sp.factorial(5))
/// 120
/// ```
/// 
/// ## References
/// * [Factorial](https://en.wikipedia.org/wiki/Factorial)
#[pyfunction(name = "factorial")]
pub fn factorial_py(n: f64) -> PMFResult<f64> {
    factorial(n)
}