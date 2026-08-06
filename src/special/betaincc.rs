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
use serde::Deserialize;
use core::f64::NAN;
use crate::utils::betainc_engine;

//-----------------------------------------------------------------------------#
// ---- COMPLEMENTED INCOMPLETE BETA FUNCTION
//-----------------------------------------------------------------------------#

// RUST
//-----------------------------------------------------------------------------#
pub fn betaincc(a: f64, b: f64, x: f64, regularized: bool) -> PMFResult<f64> {
    // Input(s)
    if a <= 0.0 {
        return Err(PMFError::value("Parameter 'a' must be > 0.0."));
    }

    if b <= 0.0 {
        return Err(PMFError::value("Parameter 'b' must be > 0.0."));
    }

    if x < 0.0 || x > 1.0 {
        return Err(PMFError::value("Parameter 'x' must be within [0; 1]"));
    }

    if !(a.is_finite() && b.is_finite() && x.is_finite()) {
        return Ok(NAN);
    }

    // Engine
    let result: f64 = betainc_engine(b, a, 1.0 - x, x, regularized)?;

    // Output(s)
    return Ok(result);
}

// PYTHON
//-----------------------------------------------------------------------------#
/// # betaincc
/// Calculates the value of the (non-)regularized complemented incomplete beta function
/// using the symmetry identity:
/// 
/// ![betaincc(a, b, x, True)](https://latex.codecogs.com/svg.image?\text{betaincc}(a,b,x)=I_{1-x}(b,a))
/// 
/// This avoids the numerical instability that occurs when computing `1 - betainc(a, b, x)`
/// directly, especially when `x` is close to 1.
///  
/// ## Mathematical Definition
/// The complemented incomplete beta function is defined as:
/// 
/// ![betaincc(a, b, x, True)](https://latex.codecogs.com/svg.image?B_x^{\mathrm{c}}(a,b)=B(a,b)-B_x(a,b)=\int_{x}^{1}t^{a-1}(1-t)^{\,b-1}\,dt)
/// 
/// and its regularized form:
/// 
/// ![betaincc(a, b, x, True)](https://latex.codecogs.com/svg.image?I_x^{\mathrm{c}}(a,b)=1-I_x(a,b)=\frac{B_x^{\mathrm{c}}(a,b)}{B(a,b)})
///
/// Using the symmetry identity:
/// 
/// ![betaincc(a, b, x, True)](https://latex.codecogs.com/svg.image?I_x^{\mathrm{c}}(a,b)=I_{1-x}(b,a))
/// 
/// ## Arguments
/// * `a` — Input value of type `f64`.
/// * `b` — Input value of type `f64`.
/// * `x` — Input value of type `f64`.
/// * `regularized` - Input value of type `bool` (default: True).
/// 
/// ## Returns
/// By default, it returns the value of the regularized complemented incomplete Beta function given the parameters `a`, `b` and `x` as a `f64`.
/// If `regularized = False`, it returns the value of the non-regularized complemented incomplete Beta function given the parameters `a`, `b` and `x` as a `f64`.
///
/// ## Examples
/// ```
/// >>> from rustylab import special as sp
/// 
/// >>> sp.betaincc(1, 20, 0.1)
/// 0.1215766545905693
///
/// >>> sp.betaincc(1.5, 5, 0.765)
/// 0.0017394649084310257
///
/// >>> sp.betaincc(20, 1, 0.5)
/// 0.9999990463256836
/// ```
/// 
/// ## References
/// * [Incomplete Beta Function](https://en.wikipedia.org/wiki/Beta_function#Incomplete_beta_function)
/// * [Digital Library of Mathematical Functions](https://dlmf.nist.gov/8.17#SS5.p1)
/// * [Algorithm 708: Significant Digit Computation of the Incomplete Beta Function Ratios](https://doi.org/10.1145/131766.131776)
/// * [Fortran90 - TOMS708](https://people.sc.fsu.edu/~jburkardt/f_src/toms708/toms708.html)
/// * [Fortran90 - Licence](https://opensource.org/license/MIT)
/// * [Stand-alone implementation of TOMS708 in C](https://github.com/rikhuijzer/toms708.c)
/// * [Stand-alone implementation of TOMS708 in C - Licence](https://opensource.org/license/MIT)
/// * [Horner's method](https://en.wikipedia.org/wiki/Horner%27s_method)
/// * [Compensated Horner Scheme](https://doi.org/10.4230/DagSemProc.05391.3)
#[pyfunction(name = "betaincc")]
#[pyo3(signature = (a, b, x, regularized = true))]
pub fn betaincc_py(
    py: Python<'_>,
    a: Arg<f64>,
    b: Arg<f64>,
    x: Arg<f64>,
    regularized: bool,
) -> PyResult<Py<PyAny>> {
    broadcast3(py, a, b, x, move |a: f64, b: f64, x: f64| betaincc(a, b, x, regularized))
}

//-----------------------------------------------------------------------------#
// ---- POLARS EXPRESSION PLUGIN
//-----------------------------------------------------------------------------#
// `regularized` is a scalar flag rather than per-element data, and `BroadcastIn`
// only covers numeric natives, so it cannot arrive as a third `Series`. It
// travels as plugin kwargs instead: polars pickles the Python dict, and
// `pyo3_polars` decodes it here through `serde`.
#[derive(Deserialize)]
struct BetainccKwargs {
    regularized: bool,
}

// The symbol is exported from the cdylib by function name, so it must be unique
// across the whole crate - hence the `special_` prefix.
#[polars_expr(output_type = Float64)]
fn special_betaincc_expr(inputs: &[Series], kwargs: BetainccKwargs) -> PolarsResult<Series> {
    let regularized: bool = kwargs.regularized;
    broadcast3_series(
        inputs[0].name().as_str(),
        &inputs[0],
        &inputs[1],
        &inputs[2],
        move |a: f64, b: f64, x: f64| betaincc(a, b, x, regularized),
    )
}