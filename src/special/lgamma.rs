//-----------------------------------------------------------------------------#
// ---- CRATES (PYTHON)
//-----------------------------------------------------------------------------#
use pyo3::prelude::*;
use crate::pyerr::{PMFError, PMFResult};

//-----------------------------------------------------------------------------#
// ---- CRATES (RUST)
//-----------------------------------------------------------------------------#
use core::f64::{NAN, INFINITY, consts::PI};
use crate::constants::{LN_PI, LN_2_SQRT_E_OVER_PI, LN_2PI};
use crate::utils::lgam1p;

//-----------------------------------------------------------------------------#
// ---- NATURAL LOGARITHM GAMMA FUNCTION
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
pub fn lgamma(x: f64) -> PMFResult<f64> {
    // Input(s)
    if x < 0.0 {
        return Err(PMFError::value("Parameter 'x' must be >= 0.0."));
    }
    if x.is_nan() {
        return Ok(NAN)
    }
    if x.is_infinite() || x == 0.0 {
        return Ok(INFINITY)
    }
    
    // Engine
    let result: f64 = match x {
        // Integer case
        _ if x.fract() == 0.0 && x <= 171.0 => {
            // Iterative Kahan-Babuška-Neumaier compensated sum for s
            let n: u64 = x as u64;
            let mut s: f64 = 0.0;
            let mut cs: f64 = 0.0;  // First-level compensation
            let mut ccs: f64 = 0.0; // Second-level compensation

            for k in 1..n {
                let cc: f64;
                let term: f64 = (k as f64).ln();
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
            s
        }

        // Near the zeros, route through the lnΓ(1+a) series for full relative accuracy when x≈1 (almost full for x≈2)
        // NOTE: this 0.25 must stay ≤ lgam1p's series domain (|a| ≤ 0.25, utils.rs); a wider bound makes lgam1p fall back to lgamma(1+a) and recurse on the same x.
        _ if (x - 1.0).abs() <= 0.25 => lgam1p(x - 1.0)?,
        _ if (x - 2.0).abs() <= 0.25 => {
            let e: f64 = x - 2.0;
            e.ln_1p() + lgam1p(e)?   // lnΓ(2+e) = ln(1+e) + lnΓ(1+e)
        }

        // Sterling's approximation (x > 171.6243769563027 -> SciPy's threshold)
        _ if x > 171.6243769563027 => {
            (x - 0.5).mul_add(
                x.ln(),
                0.5_f64.mul_add(LN_2PI, -x)
            )
            + 1.0 / (12.0 * x)
            - 1.0 / (360.0 * x.powi(3))
        }

        // Reflection branch
        _ if x < 0.5 => {
            // Iterative Kahan-Babuška-Neumaier compensated sum for s
            let mut s: f64 = GAMMA_DK[0];
            let mut cs: f64 = 0.0;  // First-level compensation
            let mut ccs: f64 = 0.0; // Second-level compensation

            for (i, dk) in GAMMA_DK.iter().enumerate().skip(1) {
                let cc: f64;
                let term: f64 = *dk / (i as f64 - x);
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
            LN_PI - (PI * x).sin().ln() - s.ln() - z.mul_add((z + GAMMA_R).ln() - 1.0, LN_2_SQRT_E_OVER_PI)
        },

        // Direct branch (Lanczos approximation)
        _ => {
            // Iterative Kahan-Babuška-Neumaier compensated sum for s
            let mut s: f64 = GAMMA_DK[0];
            let mut cs: f64 = 0.0;  // First-level compensation
            let mut ccs: f64 = 0.0; // Second-level compensation

            for (i, dk) in GAMMA_DK.iter().enumerate().skip(1) {
                let cc: f64;
                let term: f64 = *dk / (x + i as f64 - 1.0);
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

            let z: f64 = x - 0.5;
            s.ln() + z.mul_add((z + GAMMA_R).ln() - 1.0, LN_2_SQRT_E_OVER_PI)
        }
    };

    // Output(s)
    return Ok(result)
}

// PYTHON
//-----------------------------------------------------------------------------#
/// # lgamma
/// Computes the natural logarithm of the Gamma function (`ln(Γ(x))`) for real-valued input `x`,
/// with an approximate precision of 16 decimal digits.
/// The implementation is derived from "An Analysis of the Lanczos Gamma Approximation",
/// Glendon Ralph Pugh, 2004 p. 116
///
/// ## Mathematical Definition
/// The function `lgamma(x)` is defined as the natural logarithm of the Gamma function:
/// 
/// ![lgamma(x)](https://latex.codecogs.com/svg.image?\text{lgamma}(x)=\ln\left(\Gamma(x)\right))
///
/// ## Arguments
/// * `x` — Input value of type `f64`.
/// 
/// ## Returns
/// The natural logarithm of the Gamma function at `x` as a `f64`.
///
/// ## Examples
/// ```
/// >>> from rustylab import special as sp
/// 
/// >>> sp.lgamma(0.2)
/// 1.5240638224307848
/// 
/// >>> sp.lgamma(20)
/// 39.339884187199495
/// 
/// >>> sp.lgamma(30)
/// 71.25703896716801
/// ```
/// 
/// ## References
/// * [Gamma Function](https://en.wikipedia.org/wiki/Gamma_function)
/// * [Kahan summation algorithm](https://en.wikipedia.org/wiki/Kahan_summation_algorithm)
/// * [Stirling's approximation](https://en.wikipedia.org/wiki/Stirling%27s_approximation)
/// * [An Analysis of the Lanczos Gamma Approximation](http://hdl.handle.net/2429/16989)
/// * [statrs - Implementation](https://docs.rs/statrs/latest/statrs/function/gamma/)
/// * [statrs - License](https://opensource.org/license/MIT)
#[pyfunction(name = "lgamma")]
pub fn lgamma_py(x: f64) -> PMFResult<f64> {
    lgamma(x)
}