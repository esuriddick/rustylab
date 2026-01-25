use pyo3::prelude::*;

//-----------------------------------------------------------------------------#
// ---- CRATES
//-----------------------------------------------------------------------------#
use crate::constants::LN_PI;
use crate::constants::GAMMA_DK;
use crate::constants::GAMMA_R;
use crate::constants::LN_2_SQRT_E_OVER_PI;

//-----------------------------------------------------------------------------#
// ---- PYTHON ERROR HANDLING
//-----------------------------------------------------------------------------#
use pyo3::exceptions::PyValueError;
use std::error::Error;
use std::fmt;

#[derive(Debug)]
struct PMFError(String);

impl fmt::Display for PMFError {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        write!(f, "{}", self.0)
    }
}

impl Error for PMFError {}

impl From<PMFError> for PyErr {
    fn from(err: PMFError) -> PyErr {
        PyValueError::new_err(err.0)
    }
}

//-----------------------------------------------------------------------------#
// ---- FUNCTIONS
//-----------------------------------------------------------------------------#
/// # lgamma
/// Computes the natural logarithm of the Gamma function (`ln(Γ(x))`) for real-valued input `x`, with an approximate precision of 16 decimal digits.
/// The implementation is derived from "An Analysis of the Lanczos Gamma Approximation", Glendon Ralph Pugh, 2004 p. 116
///
/// # Mathematical Definition
/// The function `lgamma(x)` is defined as the natural logarithm of the Gamma function:
/// 
/// ```
/// lgamma(x) = ln(Γ(x))
/// ```
///
/// # Arguments
/// * `x` - Input value of type `f64`.
/// 
/// # Returns
/// The natural logarithm of the Gamma function at `x` as an `f64`.
///
/// # Examples
/// ```
/// from rustylab import special
/// 
/// special.lgamma(0.2)
/// 1.5240638224307845
/// 
/// special.lgamma(20)
/// 39.33988418719949
/// 
/// special.lgamma(30)
/// 71.25703896716804
/// ```
/// 
/// # References
/// This implementation follows the structure and numerical approach used in the
/// `statrs` crate, which is licensed under the MIT License.
/// The full MIT License text is available at <https://opensource.org/license/MIT>.
#[pyfunction]
#[allow(dead_code)]
pub fn lgamma(x: f64) -> PyResult<f64> {
    // Input(s)
    if x < 0.0 {
        let msg: &str = "Parameter 'x' has to be equal or greater than 0.";
        return Err(PMFError(format!("{}", msg)).into());
    }
    
    // Engine & Output(s)
    if x < 0.5 {
        let s = GAMMA_DK
            .iter()
            .enumerate()
            .skip(1)
            .fold(GAMMA_DK[0], |s, t| s + t.1 / (t.0 as f64 - x));

        return Ok(LN_PI
            - (std::f64::consts::PI * x).sin().ln()
            - s.ln()
            - LN_2_SQRT_E_OVER_PI
            - (0.5 - x) * ((0.5 - x + GAMMA_R) / std::f64::consts::E).ln());
    } else {
        let s = GAMMA_DK
            .iter()
            .enumerate()
            .skip(1)
            .fold(GAMMA_DK[0], |s, t| s + t.1 / (x + t.0 as f64 - 1.0));

        return Ok(s.ln()
            + LN_2_SQRT_E_OVER_PI
            + (x - 0.5) * ((x - 0.5 + GAMMA_R) / std::f64::consts::E).ln());
    }
}

/// # factorial
/// Computes the factorial of value `n`.
///
/// # Mathematical Definition
/// The function `factorial(n)` is defined as the product of all integers from 1 until `n` :
/// 
/// ```
/// factorial(n) = n! = 1 x 2 x ... x n
/// ```
///
/// # Arguments
/// * `n` - Input value of type `u64`.
/// 
/// # Returns
/// The factorial of `n` as an `f64`.
///
/// # Examples
/// ```
/// from rustylab import special
/// 
/// int(special.factorial(10))
/// 3628800
/// 
/// int(special.factorial(30))
/// 265252859812191032188804700045312
///
/// int(special.factorial(5))
/// 120
/// ```
/// 
/// # References
/// [Factorial](https://en.wikipedia.org/wiki/Factorial)
#[pyfunction]
#[allow(dead_code)]
pub fn factorial(n: f64) -> PyResult<f64> {
    // Input(s)
    if n < 0.0 {
        let msg: &str = "Parameter 'n' has to be equal or greater than 0.";
        return Err(PMFError(format!("{}", msg)).into());
    }
    if n.fract() != 0.0 {
        let msg: &str = "Parameter 'n' must be an integer.";
        return Err(PMFError(format!("{}", msg)).into());
    }
    if n > 170.0 {
        let msg: &str = "Parameter 'n' must be lower or equal to 170. Otherwise, the function overflows.";
        return Err(PMFError(format!("{}", msg)).into());
    }

    // Engine & Output
    match n {
        // n in {0; 1}
        0.0 | 1.0 => return Ok(1.0),

        // Exact factorial
        _ => {
            let result: f64 = (2..=n as u128).map(|x| x as f64).product();
            return Ok(result);
        }
    }
}

//-----------------------------------------------------------------------------#
// ---- PYTHON INTEGRATION
//-----------------------------------------------------------------------------#
#[allow(dead_code)]
pub fn init(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(factorial, m)?)?;
    m.add_function(wrap_pyfunction!(lgamma, m)?)?;

    Ok(())
}
