//-----------------------------------------------------------------------------#
// ---- CRATES (PYTHON)
//-----------------------------------------------------------------------------#
use pyo3::prelude::*;
use crate::pyerr::{PMFError, PMFResult};

//-----------------------------------------------------------------------------#
// ---- CRATES (RUST)
//-----------------------------------------------------------------------------#
use std::f64::NAN;
use std::f64::consts::{E, PI};
use crate::constants::LN_PI;
use crate::constants::LN_2_SQRT_E_OVER_PI;

//-----------------------------------------------------------------------------#
// ---- LGAMMA FUNCTION
//-----------------------------------------------------------------------------#
/// Paper "An Analysis of the Lanczos Gamma Approximation", Glendon Ralph Pugh, 2004 p. 116 (Table 8.5: Sample coefficients)
#[allow(dead_code)]
pub const GAMMA_R: f64 = 10.900511;

/// Paper "An Analysis of the Lanczos Gamma Approximation", Glendon Ralph Pugh, 2004 p. 116 (Table 8.5: Sample coefficients)
#[allow(dead_code)]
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

    if !(x.is_finite()) {
        return Ok(NAN)
    }
    
    // Engine & Output(s)
    if x < 0.5 {
        let s: f64 = GAMMA_DK
            .iter()
            .enumerate()
            .skip(1)
            .fold(GAMMA_DK[0], |s: f64, t: (usize, &f64)| s + t.1 / (t.0 as f64 - x));

        return Ok(LN_PI
            - (PI * x).sin().ln()
            - s.ln()
            - LN_2_SQRT_E_OVER_PI
            - (0.5 - x) * ((0.5 - x + GAMMA_R) / E).ln());
    } else {
        let s: f64 = GAMMA_DK
            .iter()
            .enumerate()
            .skip(1)
            .fold(GAMMA_DK[0], |s: f64, t: (usize, &f64)| s + t.1 / (x + t.0 as f64 - 1.0));

        return Ok(s.ln()
            + LN_2_SQRT_E_OVER_PI
            + (x - 0.5) * ((x - 0.5 + GAMMA_R) / E).ln());
    }
}

// PYTHON
//-----------------------------------------------------------------------------#
/// # lgamma
/// Computes the natural logarithm of the Gamma function (`ln(Γ(x))`) for real-valued input `x`, with an approximate precision of 16 decimal digits.
/// The implementation is derived from "An Analysis of the Lanczos Gamma Approximation", Glendon Ralph Pugh, 2004 p. 116
///
/// ## Mathematical Definition
/// The function `lgamma(x)` is defined as the natural logarithm of the Gamma function:
/// 
/// ![lgamma(x)](https://latex.codecogs.com/svg.image?\text{lgamma}(x)=\ln\left(\Gamma(x)\right))
///
/// ## Arguments
/// * `x` - Input value of type `f64`.
/// 
/// ## Returns
/// The natural logarithm of the Gamma function at `x` as a `f64`.
///
/// ## Examples
/// ```
/// >>> from rustylab import special as sp
/// 
/// >>> sp.lgamma(0.2)
/// 1.5240638224307845
/// 
/// >>> sp.lgamma(20)
/// 39.33988418719949
/// 
/// >>> sp.lgamma(30)
/// 71.25703896716804
/// ```
/// 
/// ## References
/// This implementation follows the structure and numerical approach used in the
/// `statrs` crate, which is licensed under the MIT Licence.
/// The full MIT Licence text is available at <https://opensource.org/license/MIT>.
#[pyfunction(name = "lgamma")]
pub fn lgamma_py(x: f64) -> PMFResult<f64> {
    lgamma(x)
}