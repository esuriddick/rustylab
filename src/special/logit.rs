//-----------------------------------------------------------------------------#
// ---- CRATES (PYTHON)
//-----------------------------------------------------------------------------#
use pyo3::prelude::*;
use pyo3_polars::derive::polars_expr;
use crate::pyerr::{PMFError, PMFResult};
use crate::utils::{Arg, broadcast1, broadcast1_series};

//-----------------------------------------------------------------------------#
// ---- CRATES (RUST)
//-----------------------------------------------------------------------------#
use polars::prelude::*;

//-----------------------------------------------------------------------------#
// ---- LOGIT FUNCTION
//-----------------------------------------------------------------------------#

// RUST
//-----------------------------------------------------------------------------#
pub fn logit(x: f64) -> PMFResult<f64> {
    // Input(s)
    if x < 0.0 || x > 1.0 {
        return Err(PMFError::value("Parameter 'x' must be within [0; 1]"));
    }

    // Engine
    
    // ln(x / (1 - x)) is accurate away from 0.5: for x > 0.5, 1 - x is exact (Sterbenz),
    // and for x < 0.3 the rounding of 1 - x costs at most ~eps absolute against
    // |logit(x)| > 0.84. The endpoints fall out naturally: x = 0 -> ln(0) = -inf and
    // x = 1 -> ln(inf) = inf. Near 0.5 the quotient is ~1 and the logarithm cancels, so
    // there s = 2(x - 0.5) (exact) is used in ln(1 + s) - ln(1 - s), which keeps full
    // relative precision. NaN fails both comparisons and propagates through that branch.
    let result: f64 = if x < 0.3 || x > 0.65 {
        (x / (1.0 - x)).ln()
    } else {
        let s: f64 = 2.0 * (x - 0.5);
        s.ln_1p() - (-s).ln_1p()
    };

    // Output(s)
    return Ok(result);
}

// PYTHON
//-----------------------------------------------------------------------------#
/// # Logit Function [logit]
/// Computes the logit function (i.e., the log-odds), the inverse of the standard logistic
/// sigmoid function (`expit`).
///
/// ## Mathematical Definition
/// The function `logit(x)` is defined as:
///
// tex: \text{logit}(x)=\ln\left(\frac{x}{1-x}\right),\quad 0\leq x\leq 1
/// ![logit(x)](https://codeberg.org/esuriddick/rustylab/raw/branch/main/images/equations/53f200fb66929d4a.svg)
///
/// ## Arguments
/// * `x` — Input value of type `f64`.
///
/// ## Returns
/// The value of the logit function given the parameter `x` as a `f64`.
///
/// ## Examples
/// ```
/// >>> from rustylab import special as sp
///
/// >>> sp.logit(0.25)
/// -1.0986122886681098
///
/// >>> sp.logit(0.5)
/// 0.0
///
/// >>> sp.logit(0.9)
/// 2.1972245773362196
/// ```
///
/// ## References
/// * [Logit](https://en.wikipedia.org/wiki/Logit)
/// * [Logistic function](https://en.wikipedia.org/wiki/Logistic_function)
/// * [Sterbenz lemma](https://en.wikipedia.org/wiki/Sterbenz_lemma)
#[pyfunction(name = "logit")]
pub fn logit_py(py: Python<'_>, x: Arg<f64>) -> PyResult<Py<PyAny>> {
    broadcast1(py, x, logit)
}

//-----------------------------------------------------------------------------#
// ---- POLARS EXPRESSION PLUGIN
//-----------------------------------------------------------------------------#
#[polars_expr(output_type = Float64)]
fn special_logit_expr(inputs: &[Series]) -> PolarsResult<Series> {
    broadcast1_series(inputs[0].name().as_str(), &inputs[0], logit)
}