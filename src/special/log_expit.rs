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
// ---- LOG_EXPIT FUNCTION
//-----------------------------------------------------------------------------#

// RUST
//-----------------------------------------------------------------------------#
pub fn log_expit(x: f64) -> PMFResult<f64> {
    // Engine
    let result: f64;

    // ln(expit(x)) directly fails at both ends: for large x expit rounds to 1 and the log
    // returns 0, and for x < -745 expit underflows and the log returns -inf. Instead:
    // for x >= 0, -ln(1 + e^(-x)) with e^(-x) in (0; 1], so there is no overflow, and
    // ln_1p keeps -e^(-x) at full relative precision down into the subnormal range.
    // For x < 0, x - ln(1 + e^x): both terms are <= 0, so nothing cancels, and for
    // x << 0 the result is exactly x instead of underflowing. The limits come out
    // naturally: x = inf -> -ln_1p(0) = -0 and x = -inf -> -inf - 0 = -inf.
    // NaN fails the comparison and propagates through the second branch.
    if x >= 0.0 {
        result = -(-x).exp().ln_1p();
    } else {
        result = x - x.exp().ln_1p();
    }

    // Output(s)
    return Ok(result);
}

// PYTHON
//-----------------------------------------------------------------------------#
/// # Logarithm of the Logistic Sigmoid Function [log_expit]
/// Computes the natural logarithm of the standard logistic sigmoid function (`expit`),
/// accurate even where `expit(x)` itself rounds to 1 or underflows to 0.
///
/// ## Mathematical Definition
/// The function `log_expit(x)` is defined as:
///
/// ![log_expit(x)](https://latex.codecogs.com/svg.image?%5Ctext%7Blog%5C_expit%7D(x)=%5Cln%5Cleft(%5Cfrac%7B1%7D%7B1&plus;e%5E%7B-x%7D%7D%5Cright)=-%5Cln%5Cleft(1&plus;e%5E%7B-x%7D%5Cright),%5Cquad%20x%5Cin%5Cmathbb%7BR%7D)
///
/// ## Arguments
/// * `x` — Input value of type `f64`.
///
/// ## Returns
/// The value of the logarithm of the logistic sigmoid function given the parameter `x` as a `f64`.
///
/// ## Examples
/// ```
/// >>> from rustylab import special as sp
///
/// >>> sp.log_expit(-2.0)
/// -2.1269280110429727
///
/// >>> sp.log_expit(0.0)
/// -0.6931471805599453
///
/// >>> sp.log_expit(1.0)
/// -0.31326168751822286
/// ```
///
/// ## References
/// * [Logistic function](https://en.wikipedia.org/wiki/Logistic_function)
/// * [Softplus](https://en.wikipedia.org/wiki/Softplus)
/// * [Accurately computing log(1 − exp(−|a|))](https://cran.r-project.org/web/packages/Rmpfr/vignettes/log1mexp-note.pdf)
#[pyfunction(name = "log_expit")]
pub fn log_expit_py(py: Python<'_>, x: Arg<f64>) -> PyResult<Py<PyAny>> {
    broadcast1(py, x, log_expit)
}

//-----------------------------------------------------------------------------#
// ---- POLARS EXPRESSION PLUGIN
//-----------------------------------------------------------------------------#
#[polars_expr(output_type = Float64)]
fn special_log_expit_expr(inputs: &[Series]) -> PolarsResult<Series> {
    broadcast1_series(inputs[0].name().as_str(), &inputs[0], log_expit)
}
