//-----------------------------------------------------------------------------#
// ---- CRATES (PYTHON)
//-----------------------------------------------------------------------------#
use pyo3::prelude::*;
use crate::pyerr::{PMFError, PMFResult};

//-----------------------------------------------------------------------------#
// ---- CRATES (RUST)
//-----------------------------------------------------------------------------#
use core::f64;
use std::f64::NAN;
use crate::utils::smart_round;
use crate::special::beta::beta;
use crate::special::betainc::betainc;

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
    let result: f64 = match x {
        // x == 0 or x == 1
        0.0 | 1.0 => 1.0 - x,

        // 0 < x < 1
        _ => {
            betainc(b, a, 1.0 - x, true)?
        }
    };

    // Output(s)
    if regularized {
        return Ok(smart_round(result));
    } else {
        return Ok(smart_round(result) * beta(a, b)?);
    }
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
pub fn betaincc_py(a: f64, b: f64, x: f64, regularized: bool) -> PMFResult<f64> {
    betaincc(a, b, x, regularized)
}