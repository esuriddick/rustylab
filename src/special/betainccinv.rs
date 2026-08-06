//-----------------------------------------------------------------------------#
// ---- CRATES (PYTHON)
//-----------------------------------------------------------------------------#
use pyo3::prelude::*;
use pyo3_polars::derive::polars_expr;
use crate::pyerr::{PMFError, PMFResult};
use crate::utils::{Arg, broadcast3, broadcast3_series};

//-----------------------------------------------------------------------------#
// ---- CRATES (RUST)
//-----------------------------------------------------------------------------#
use polars::prelude::*;
use core::f64::NAN;
use crate::special::{betaincinv::betaincinv, lbeta::lbeta};

//-----------------------------------------------------------------------------#
// ---- INVERSE OF THE COMPLEMENTED REGULARIZED INCOMPLETE BETA FUNCTION
//-----------------------------------------------------------------------------#

// RUST
//-----------------------------------------------------------------------------#
pub fn betainccinv(a: f64, b: f64, y: f64) -> PMFResult<f64> {
    // Input(s)
    if a <= 0.0 {
        return Err(PMFError::value("Parameter 'a' must be > 0.0."));
    }

    if b <= 0.0 {
        return Err(PMFError::value("Parameter 'b' must be > 0.0."));
    }

    if y < 0.0 || y > 1.0 {
        return Err(PMFError::value("Parameter 'y' must be within [0; 1]"));
    }

    if !(a.is_finite() && b.is_finite() && y.is_finite()) {
        return Ok(NAN);
    }

    // Engine
    let ln_beta: f64 = lbeta(a, b)?;
    let l_small: f64 = ((-y).ln_1p() + a.ln() + ln_beta) / a; // ln(1 - y) via ln_1p(-y)
    let l_near1: f64 = (y.ln()       + b.ln() + ln_beta) / b;
 
    let result: f64 = if l_near1 < l_small {
        // root near 1: keep 1 - x as the small variable, feed y in directly
        1.0 - betaincinv(b, a, y)?
    } else {
        // root near 0: compute x directly (no outer complement -> no cancellation)
        betaincinv(a, b, 1.0 - y)?
    };

    // Output(s)
    return Ok(result);
}

// PYTHON
//-----------------------------------------------------------------------------#
/// # betainccinv
/// Calculates the inverse of the regularized complemented incomplete beta function (i.e., the
/// value `x` for which `betaincc(a, b, x) == y`). The root is obtained by exploiting the
/// symmetry identity `I_x^c(a, b) = I_{1 - x}(b, a)`, which reduces the problem to a single
/// call to `betaincinv`. To preserve full precision across the entire range of `y`, two
/// complementary branches are used: for `y ≤ 0.5`, the call is `1 − betaincinv(b, a, y)`
/// (parameters swapped, avoids cancellation when the root is near 1); for `y > 0.5`, the call
/// is `betaincinv(a, b, 1 − y)` (complement taken on `y`, avoids cancellation when the root
/// is near 0). Both branches reduce to a single delegate call with no iteration of its own.
///
/// ## Mathematical Definition
/// The function `betainccinv(a, b, y)` returns the unique `x` in `[0, 1]` satisfying:
///
/// ![betainccinv(a, b, y)](https://latex.codecogs.com/svg.image?%5Ctext%7Bbetainccinv%7D%28a%2Cb%2Cy%29%3D%5Cleft%28I%5E%7B%5Cmathrm%7Bc%7D%7D%5Cright%29%5E%7B-1%7D_%7By%7D%28a%2Cb%29%3Dx%5Cquad%5Ctext%7Bsuch%26space%3Bthat%7D%5Cquad%26space%3B%20I_x%5E%7B%5Cmathrm%7Bc%7D%7D%28a%2Cb%29%3D1-I_x%28a%2Cb%29%3Dy)
///
/// ## Arguments
/// * `a` — Input value of type `f64`.
/// * `b` — Input value of type `f64`.
/// * `y` — Input value of type `f64`.
///
/// ## Returns
/// The value `x` within `[0; 1]` such that `betaincc(a, b, x) == y`, as a `f64`.
///
/// ## Examples
/// ```
/// >>> from rustylab import special as sp
///
/// >>> sp.betainccinv(2, 3, 0.5)
/// 0.38572756813238956
///
/// >>> sp.betainccinv(0.5, 0.5, 0.6)
/// 0.3454915028125266
///
/// >>> sp.betainccinv(20, 1, 1e-06)
/// 0.9999999499999762
/// ```
///
/// ## References
/// * [Incomplete Beta Function](https://en.wikipedia.org/wiki/Beta_function#Incomplete_beta_function)
/// * [Digital Library of Mathematical Functions](https://dlmf.nist.gov/8.17#SS5.p1)
/// * [Algorithm 708: Significant Digit Computation of the Incomplete Beta Function Ratios](https://doi.org/10.1145/131766.131776)
/// * [Halley's method](https://en.wikipedia.org/wiki/Halley%27s_method)
/// * [Newton–Raphson method](https://en.wikipedia.org/wiki/Newton%27s_method)
/// * [Bisection method](https://en.wikipedia.org/wiki/Bisection_method)
#[pyfunction(name = "betainccinv")]
#[pyo3(signature = (a, b, y))]
pub fn betainccinv_py(
    py: Python<'_>,
    a: Arg<f64>,
    b: Arg<f64>,
    y: Arg<f64>,
) -> PyResult<Py<PyAny>> {
    broadcast3(py, a, b, y, move |a: f64, b: f64, y: f64| betainccinv(a, b, y))
}

//-----------------------------------------------------------------------------#
// ---- POLARS EXPRESSION PLUGIN
//-----------------------------------------------------------------------------#
// The symbol is exported from the cdylib by function name, so it must be unique
// across the whole crate - hence the `special_` prefix.
#[polars_expr(output_type = Float64)]
fn special_betainccinv_expr(inputs: &[Series]) -> PolarsResult<Series> {
    broadcast3_series(
        inputs[0].name().as_str(),
        &inputs[0],
        &inputs[1],
        &inputs[2],
        move |a: f64, b: f64, y: f64| betainccinv(a, b, y),
    )
}