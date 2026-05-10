//-----------------------------------------------------------------------------#
// ---- CRATES (PYTHON)
//-----------------------------------------------------------------------------#
use pyo3::prelude::*;
use crate::pyerr::{PMFError, PMFResult};

//-----------------------------------------------------------------------------#
// ---- CRATES (RUST)
//-----------------------------------------------------------------------------#
use core::f64::{NAN, INFINITY};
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
    if !(n.is_finite()) {
        return Ok(NAN);
    }
    if n > 170.0 {
        return Ok(INFINITY);
    }

    // Engine & Output(s)
    let n_int: u32 = n as u32;
    let result: f64 = match n_int {
        // n in {0; 1}
        0 | 1 => 1.0,

        // Exact factorial
        _ => {
            fn pairwise_product(factors: &[u32]) -> f64 {
                match factors.len() {
                    0 => 1.0,
                    1 => factors[0] as f64,
                    _ => {
                        let mid = factors.len() / 2;
                        pairwise_product(&factors[..mid]) * pairwise_product(&factors[mid..])
                    }
                }
            }
            let factors: Vec<u32> = (2..=n_int).collect();
            pairwise_product(&factors)
        }
    };

    // Output(s)
    return Ok(smart_round(result));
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
/// * `n` — Input value of type `u64`.
/// 
/// ## Returns
/// The factorial of `n` as a `f64`.
///
/// ## Examples
/// ```
/// >>> from rustylab import special as sp
/// 
/// >>> sp.factorial(10)
/// 3628800.0
/// 
/// >>> sp.factorial(30)
/// 2.6525285981219107e+32
///
/// >>> sp.factorial(5)
/// 120.0
/// ```
/// 
/// ## References
/// * [Factorial](https://en.wikipedia.org/wiki/Factorial)
#[pyfunction(name = "factorial")]
pub fn factorial_py(n: f64) -> PMFResult<f64> {
    factorial(n)
}