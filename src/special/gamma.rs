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
use crate::constants::TWO_SQRT_E_OVER_PI;

//-----------------------------------------------------------------------------#
// ---- GAMMA FUNCTION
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
pub fn gamma(x: f64) -> PMFResult<f64> {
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

        return Ok(PI
            / ((PI * x).sin()
                * s
                * TWO_SQRT_E_OVER_PI
                * ((0.5 - x + GAMMA_R) / E).powf(0.5 - x)));
    } else {
        let s: f64 = GAMMA_DK
            .iter()
            .enumerate()
            .skip(1)
            .fold(GAMMA_DK[0], |s: f64, t: (usize, &f64)| s + t.1 / (x + t.0 as f64 - 1.0));

        return Ok(s * TWO_SQRT_E_OVER_PI * ((x - 0.5 + GAMMA_R) / E).powf(x - 0.5));
    }
}

// PYTHON
//-----------------------------------------------------------------------------#
/// # gamma
/// Computes the Gamma function (`Γ(x)`) for real-valued input `x`, with an approximate precision of 16 decimal digits.
/// The implementation is derived from "An Analysis of the Lanczos Gamma Approximation", Glendon Ralph Pugh, 2004 p. 116
///
/// ## Mathematical Definition
/// The function `gamma(x)` is defined as equal to the Gamma function:
/// 
/// ![gamma(x)](https://latex.codecogs.com/svg.image?\text{gamma}(x)=\Gamma(x)=\int_0^\infty&space;t^{x-1}e^{-t}\,dt)
///
/// ## Arguments
/// * `x` - Input value of type `f64`.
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
/// 1.2164510040883152e+17
/// 
/// >>> sp.gamma(30)
/// 8.841761993740075e+30
/// ```
/// 
/// ## References
/// This implementation follows the structure and numerical approach used in the
/// `statrs` crate, which is licensed under the MIT Licence.
/// The full MIT Licence text is available at <https://opensource.org/license/MIT>.
#[pyfunction(name = "gamma")]
pub fn gamma_py(x: f64) -> PMFResult<f64> {
    gamma(x)
}