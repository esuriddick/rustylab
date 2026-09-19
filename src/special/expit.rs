//-----------------------------------------------------------------------------#
// ---- CRATES (PYTHON)
//-----------------------------------------------------------------------------#
use pyo3::prelude::*;
use pyo3_polars::derive::polars_expr;
use crate::pyerr::PMFResult;
use crate::utils::{Arg, broadcast1, broadcast1_series};

//-----------------------------------------------------------------------------#
// ---- CRATES (RUST)
//-----------------------------------------------------------------------------#
use polars::prelude::*;

//-----------------------------------------------------------------------------#
// ---- EXPIT FUNCTION
//-----------------------------------------------------------------------------#

// RUST
//-----------------------------------------------------------------------------#
pub fn expit(x: f64) -> PMFResult<f64> {
    // Engine
    let result: f64;

    // Both forms are the same function, and neither cancels: 1 + e^(-|x|) lies in (1; 2],
    // so each keeps full relative precision. The exponent is always <= 0, so it never
    // overflows. For x < 0, e^x / (1 + e^x) also follows the true value e^x into the
    // subnormal range, where 1 / (1 + e^(-x)) would already have flushed to 0. The limits
    // come out naturally: x = inf -> 1 / (1 + 0) = 1 and x = -inf -> 0 / (1 + 0) = 0.
    // NaN fails the comparison and propagates through the second branch.
    if x >= 0.0 {
        result = 1.0 / (1.0 + (-x).exp());
    } else {
        let e: f64 = x.exp();
        result = e / (1.0 + e);
    }

    // Output(s)
    return Ok(result);
}

// PYTHON
//-----------------------------------------------------------------------------#
/// # Logistic Sigmoid Function [expit]
/// Computes the standard logistic sigmoid function (`expit`), the inverse of the logit
/// function (`logit`).
///
/// ## Mathematical Definition
/// The function `expit(x)` is defined as:
///
/// ![expit(x)](https://latex.codecogs.com/svg.image?%5Ctext%7Bexpit%7D(x)=%5Cfrac%7B1%7D%7B1&plus;e%5E%7B-x%7D%7D,%5Cquad%20x%5Cin%5Cmathbb%7BR%7D)
///
/// ## Arguments
/// * `x` — Input value of type `f64`.
///
/// ## Returns
/// The value of the logistic sigmoid function given the parameter `x` as a `f64`.
///
/// ## Examples
/// ```
/// >>> from rustylab import special as sp
///
/// >>> sp.expit(-2.0)
/// 0.11920292202211755
///
/// >>> sp.expit(0.0)
/// 0.5
///
/// >>> sp.expit(1.0)
/// 0.7310585786300049
/// ```
///
/// ## References
/// * [Logistic function](https://en.wikipedia.org/wiki/Logistic_function)
/// * [Sigmoid function](https://en.wikipedia.org/wiki/Sigmoid_function)
/// * [Logit](https://en.wikipedia.org/wiki/Logit)
#[pyfunction(name = "expit")]
pub fn expit_py(py: Python<'_>, x: Arg<f64>) -> PyResult<Py<PyAny>> {
    broadcast1(py, x, expit)
}

//-----------------------------------------------------------------------------#
// ---- POLARS EXPRESSION PLUGIN
//-----------------------------------------------------------------------------#
#[polars_expr(output_type = Float64)]
fn special_expit_expr(inputs: &[Series]) -> PolarsResult<Series> {
    broadcast1_series(inputs[0].name().as_str(), &inputs[0], expit)
}
