//-----------------------------------------------------------------------------#
// ---- CRATES (PYTHON)
//-----------------------------------------------------------------------------#
use pyo3::prelude::*;
use crate::pyerr::{PMFError, PMFResult};

//-----------------------------------------------------------------------------#
// ---- CRATES (RUST)
//-----------------------------------------------------------------------------#


//-----------------------------------------------------------------------------#
// ---- SMART_ROUND FUNCTION
//-----------------------------------------------------------------------------#

// RUST
//-----------------------------------------------------------------------------#
pub fn smart_round(x: f64, k: i32) -> PMFResult<f64> {
    // Input(s)
    if !(x.is_finite()) {
        return Err(PMFError::value("Parameter 'x' must be finite."));
    }

    // Engine
    let result: f64;

    // Step 01: If the integer part has more than 1 digit → skip
    if x.abs().floor() >= 10.0 {
        result = x;
    }

    // Step 02: If the number is too small, rounding would zero it out → skip
    else if x.abs() < 10f64.powi(-k) {
        result = x;
    }

    else {
        // Step 03: Round to k decimals
        let factor: f64 = 10_f64.powi(k);
        let rounded: f64 = (x * factor).round() / factor;

        // Step 04: Count meaningful decimals in the rounded value
        let s: String = format!("{:.1$}", rounded, k as usize);
        let meaningful: usize = if let Some(pos) = s.find('.') {
            let frac: &str = &s[pos + 1..];
            frac.trim_end_matches('0').len()
        } else {
            0
        };

        // Step 05: If meaningful decimals < k - 2 (to avoid to consider useful when the 14th decimal is a zero)
        // rounding helped → use rounded; otherwise → keep original
        if meaningful < (k - 2) as usize {
            result = rounded;
        } else {
            result = x;
        }
    }

    // Output(s)
    return Ok(result);
}

// PYTHON
//-----------------------------------------------------------------------------#
/// # smart_round
/// Rounds a floating-point number by removing spurious precision artifacts.
///
/// ## Mathematical Definition
/// Given a floating-point value `x` and a precision parameter `k`, `smart_round`
/// attempts to find the shortest decimal representation that rounds back to the
/// same IEEE 754 double, up to `k` significant decimal places:
/// 
/// ![smart_round](https://latex.codecogs.com/svg.image?%5Ctext%7Bsmart%5C_round%7D(x)=%5Cbegin%7Bcases%7Dx&%5Ctext%7Bif%5C;%7D%7Cx%7C%5Cgeq%2010%5C%5Cx&%5Ctext%7Bif%5C;%7D%7Cx%7C%3C10%5E%7B-k%7D%5C%5C%5Ctext%7Bround%7D(x,%5C,k)&%5Ctext%7Botherwise%7D%5Cend%7Bcases%7D)
/// 
/// The threshold `k - 2` avoids misidentifying a trailing zero in the `k`-th
/// decimal place as a spurious artifact.
/// 
/// ## Arguments
/// * `x` — A finite `f64` value to round.
/// * `k` — Number of decimal places to round to. Controls both the rounding
///          precision and the minimum magnitude threshold (`10⁻ᵏ`) below which
///          `x` is returned unchanged.
/// 
/// ## Returns
/// The cleaned value if spurious decimals were detected, otherwise `x` unchanged.
///
/// ## Examples
/// ```
/// >>> from rustylab import misc as rl
/// 
/// >>> rl.smart_round(0.1 + 0.2)
/// 0.3
/// 
/// >>> rl.smart_round(0.012795198400000023)
/// 0.0127951984
/// 
/// >>> rl.smart_round(4.199999999999999)
/// 4.2
/// ```
#[pyfunction(name = "smart_round")]
#[pyo3(signature = (x, k = 14))]
pub fn smart_round_py(x: f64, k:i32) -> PMFResult<f64> {
    smart_round(x, k)
}