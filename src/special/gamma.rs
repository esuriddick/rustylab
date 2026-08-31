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
use core::f64::{NAN, INFINITY, consts::{E, PI}};
use crate::constants::TWO_SQRT_E_OVER_PI;
use crate::special::{factorial::factorial};
use crate::utils::{lgamma_dd};

//-----------------------------------------------------------------------------#
// ---- GAMMA FUNCTION
//-----------------------------------------------------------------------------#
/// Paper "An Analysis of the Lanczos Gamma Approximation", Glendon Ralph Pugh, 2004 p. 116 (Table 8.5: Sample coefficients)
pub const GAMMA_R: f64 = 10.900511;

/// Paper "An Analysis of the Lanczos Gamma Approximation", Glendon Ralph Pugh, 2004 p. 116 (Table 8.5: Sample coefficients)
pub const GAMMA_DK: &[f64] = &[
    2.48574089138753565546e-5,
    1.05142378581721974210,
    -3.45687097222016235469,
    4.51227709466894823700,
    -2.98285225323576655721,
    1.05639711577126713077,
    -1.95428773191645869583e-1,
    1.70970543404441224307e-2,
    -5.71926117404305781283e-4,
    4.63399473359905636708e-6,
    -2.71994908488607703910e-9,
];

// RUST
//-----------------------------------------------------------------------------#
pub fn gamma(x: f64) -> PMFResult<f64> {
    // Input(s)
    if x < 0.0 {
        return Err(PMFError::value("Parameter 'x' must be >= 0.0."));
    }
    if !(x.is_finite()) {
        return Ok(NAN)
    }
    
    // Engine
    let result: f64 = match x {
        // x = 0
        0.0 => INFINITY,

        // Integer case
        _ if x.fract() == 0.0 && (x - 1.0) <= 170.0  => {
            factorial(x - 1.0)?
        },

        // Reflection branch
        _ if x < 0.5 => {
            // Iterative Kahan-Babuška-Neumaier compensated sum for s
            let mut s: f64 = GAMMA_DK[0];
            let mut cs: f64 = 0.0;  // First-level compensation
            let mut ccs: f64 = 0.0; // Second-level compensation

            for (i, dk) in GAMMA_DK.iter().enumerate().skip(1) {
                let cc: f64;
                let term: f64 = dk / (i as f64 - x);
                let mut t: f64 = s + term;
                
                // First-level compensation (Kahan-Babuška-Neumaier)
                let c: f64 = if s.abs() >= term.abs() {
                    (s - t) + term
                } else {
                    (term - t) + s
                };
                s = t;

                // Second-level compensation (iterative Kahan-Babuška)
                t = cs + c;
                if cs.abs() >= c.abs() {
                    cc = (cs - t) + c;
                } else {
                    cc = (c - t) + cs;
                }
                cs = t;
                ccs += cc;
                
            }
            s += cs + ccs;

            let z: f64 = 0.5 - x;
            PI / ((PI * x).sin() * s * TWO_SQRT_E_OVER_PI * ((z + GAMMA_R) / E).powf(z))
        },

        // Direct branch
        _ if x <= 170.0 => {
            // Iterative Kahan-Babuška-Neumaier compensated sum for s
            let mut s: f64 = GAMMA_DK[0];
            let mut cs: f64 = 0.0;  // First-level compensation
            let mut ccs: f64 = 0.0; // Second-level compensation

            for (i, dk) in GAMMA_DK.iter().enumerate().skip(1) {
                let cc: f64;
                let term: f64 = dk / (x + i as f64 - 1.0);
                let t: f64 = s + term;
                
                // First-level compensation (Kahan-Babuška-Neumaier)
                let c: f64 = if s.abs() >= term.abs() {
                    (s - t) + term
                } else {
                    (term - t) + s
                };
                s = t;

                // Second-level compensation (iterative Kahan-Babuška)
                let t: f64 = cs + c;
                if cs.abs() >= c.abs() {
                    cc = (cs - t) + c;
                } else {
                    cc = (c - t) + cs;
                }
                cs = t;
                ccs += cc;
                
            }
            s += cs + ccs;

            let z: f64 = x - 0.5;
            s * TWO_SQRT_E_OVER_PI * ((z + GAMMA_R) / E).powf(z)
        },

        // Very large values of x (> 170)
        _ => {
            // lnΓ(x) as an unevaluated (hi, lo) pair: exp of a single-f64 exponent
            // caps the result at |lnΓ|·eps ≈ 8e-14 near the overflow edge; applying
            // the residual after exp restores ~1e-16. Overflow still yields +∞.
            let (hi, lo): (f64, f64) = lgamma_dd(x);
            let e: f64 = hi.exp();
            if e.is_finite() {
                e.mul_add(lo, e)
            } else {
                e
            }
        }
    };

    // Output(s)
    return Ok(result)
}

// PYTHON
//-----------------------------------------------------------------------------#
/// # Gamma [gamma]
/// Computes the Gamma function (`Γ(x)`) for real-valued input `x`, with an approximate precision of 16 decimal digits.
/// The implementation is derived from "*An Analysis of the Lanczos Gamma Approximation*", Glendon Ralph Pugh, 2004 p. 116.
///
/// ## Mathematical Definition
/// The function `gamma(x)` is defined as equal to the Gamma function:
/// 
/// ![gamma(x)](https://latex.codecogs.com/svg.image?%5Ctext%7Bgamma%7D(x)=%5CGamma(x)=%5Cint_0%5E%5Cinfty&space;t%5E%7Bx-1%7De%5E%7B-t%7D%5C,dt)
///
/// ## Arguments
/// * `x` — Input value of type `f64`.
/// 
/// ## Returns
/// The Gamma function at `x` as a `f64`.
///
/// ## Examples
/// ```
/// >>> from rustylab import special as sp
/// 
/// >>> sp.gamma(0.2)
/// 4.5908437119988035
/// 
/// >>> sp.gamma(20)
/// 1.21645100408832e+17
/// 
/// >>> sp.gamma(30)
/// 8.841761993739702e+30
/// ```
/// 
/// ## References
/// * [Gamma Function](https://en.wikipedia.org/wiki/Gamma_function)
/// * [Kahan summation algorithm](https://en.wikipedia.org/wiki/Kahan_summation_algorithm)
/// * [An Analysis of the Lanczos Gamma Approximation](http://hdl.handle.net/2429/16989)
/// * [statrs - Implementation](https://docs.rs/statrs/latest/statrs/function/gamma/)
/// * [statrs - License](https://opensource.org/license/MIT)
#[pyfunction(name = "gamma")]
pub fn gamma_py(py: Python<'_>, x: Arg<f64>) -> PyResult<Py<PyAny>> {
    broadcast1(py, x, gamma)
}

//-----------------------------------------------------------------------------#
// ---- POLARS EXPRESSION PLUGIN
//-----------------------------------------------------------------------------#
#[polars_expr(output_type = Float64)]
fn special_gamma_expr(inputs: &[Series]) -> PolarsResult<Series> {
    broadcast1_series(inputs[0].name().as_str(), &inputs[0], gamma)
}
