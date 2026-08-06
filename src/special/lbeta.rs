//-----------------------------------------------------------------------------#
// ---- CRATES (PYTHON)
//-----------------------------------------------------------------------------#
use pyo3::prelude::*;
use pyo3_polars::derive::polars_expr;
use crate::pyerr::{PMFError, PMFResult};
use crate::utils::{Arg, broadcast2, broadcast2_series};

//-----------------------------------------------------------------------------#
// ---- CRATES (RUST)
//-----------------------------------------------------------------------------#
use core::f64::NAN;
use polars::prelude::*;
use crate::constants::LN_SQRT_2PI;
use crate::special::{lfactorial::lfactorial, lgamma::lgamma};
use crate::utils::cloader_stirlerr;
//-----------------------------------------------------------------------------#
// ---- NATURAL LOGARITHM BETA FUNCTION
//-----------------------------------------------------------------------------#

// RUST
//-----------------------------------------------------------------------------#
pub fn lbeta(a: f64, b: f64) -> PMFResult<f64> {
    // Input(s)
    if a <= 0.0 {
        return Err(PMFError::value("Parameter 'a' must be > 0.0."));
    }

    if b <= 0.0 {
        return Err(PMFError::value("Parameter 'b' must be > 0.0."));
    }

    if !(a.is_finite() && b.is_finite()) {
        return Ok(NAN)
    }

    // Engine
    let result: f64;
    let (small, big) = if a <= b { (a, b) } else { (b, a) };

    if small >= 16.0 {
        let ratio: f64 = small / (small + big);
        let corr: f64 = cloader_stirlerr(small) + cloader_stirlerr(big)
                      - cloader_stirlerr(small + big);
 
        result = (-0.5_f64).mul_add(big.ln(), LN_SQRT_2PI)
            + corr
            + (small - 0.5) * ratio.ln()
            + big * (-ratio).ln_1p();
    }

    else if a.fract() == 0.0 && b.fract() == 0.0 {
        let (big, small) = if a >= b { (a, b) } else { (b, a) };

        if big > 1e3 && small < big * 1e-3 {
            // Cancellation-free telescoping identity for integers:
            // ln B(a, b) = ln (small-1)! - Σ_{k=0}^{small-1} ln(big + k)
            // Builds the small log-difference additively instead of subtracting
            // two near-equal huge log-factorials.
            let n: u64 = small as u64;

            // Iterative Kahan-Babuška-Neumaier compensated sum for s
            let mut s: f64 = 0.0;
            let mut cs: f64 = 0.0;  // First-level compensation
            let mut ccs: f64 = 0.0; // Second-level compensation

            for k in 0..n {
                let cc: f64;
                let term: f64 = (big + k as f64).ln();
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

            result = lfactorial(small - 1.0)? - s;
        } else {
            result = lfactorial(a - 1.0)? + lfactorial(b - 1.0)? - lfactorial(a + b - 1.0)?;
        }
    }

    else {
        // Asymptotic expansion of ln B(big, small) to avoid catastrophic cancellation
        let (big, small) = if a >= b { (a, b) } else { (b, a) };
        if big > 1e3 && small < big * 1e-3 {
            // ln B = lgamma(q) + [lgamma(p) - lgamma(p+q)], where the bracket is
            // computed from the Stirling-series difference (no huge-minus-huge).
            let x: f64 = big;
            let d: f64 = small;
            let xd: f64 = x + d;

            let lgamma_diff: f64 =
                (-d).mul_add(x.ln(), d)                  // -d*ln(x) + d
                - (x + d - 0.5) * (d / x).ln_1p()             // -(x+d-0.5)*ln1p(d/x)
                + (1.0 / 12.0)  * (d / (x * xd))              // 1/(12x) - 1/(12(x+d))
                - (1.0 / 360.0) * (1.0 / x.powi(3) - 1.0 / xd.powi(3))
                + (1.0 / 1260.0)* (1.0 / x.powi(5) - 1.0 / xd.powi(5));

            result = lgamma(small)? + lgamma_diff;
        } else {
            result = lgamma(a)? + lgamma(b)? - lgamma(a + b)?;
        }
    }

    // Output(s)
    return Ok(result);
}

// PYTHON
//-----------------------------------------------------------------------------#
/// # lbeta
/// Computes the natural logarithm of the Beta function.
///
/// ## Mathematical Definition
/// The function `lbeta(a, b)` is defined as:
/// 
/// ![lbeta(a, b)](https://latex.codecogs.com/svg.image?\text{betaln}(a,b)=\ln\!\left(\int_{0}^{1}t^{a-1}(1-t)^{b-1}\,dt\right)=\ln\Gamma(a)&plus;\ln\Gamma(b)-\ln\Gamma(a&plus;b))
///
/// ## Arguments
/// * `a` — Input value of type `f64`.
/// * `b` — Input value of type `f64`.
/// 
/// ## Returns
/// The value of the natural logarithm of the Beta function given the parameters `a` and `b`
/// as a `f64`.
///
/// ## Examples
/// ```
/// >>> from rustylab import special as sp
/// 
/// >>> sp.lbeta(1, 20)
/// -2.9957322735539904
/// 
/// >>> sp.lbeta(175, 200)
/// -260.44472048261986
/// 
/// >>> sp.lbeta(5, 3)
/// -4.653960350157524
/// ```
/// 
/// ## References
/// * [Beta Function](https://en.wikipedia.org/wiki/Beta_function)
/// * [Log-Gamma Function](https://en.wikipedia.org/wiki/Gamma_function#The_log-gamma_function)
/// * [Digamma Function](https://en.wikipedia.org/wiki/Digamma_function)
/// * [Handbook of Mathematical Functions](https://personal.math.ubc.ca/~cbm/aands) 
#[pyfunction(name = "lbeta")]
pub fn lbeta_py(py: Python<'_>, a: Arg<f64>, b: Arg<f64>) -> PyResult<Py<PyAny>> {
    broadcast2(py, a, b, lbeta)
}

//-----------------------------------------------------------------------------#
// ---- POLARS EXPRESSION PLUGIN
//-----------------------------------------------------------------------------#
#[polars_expr(output_type = Float64)]
fn special_lbeta_expr(inputs: &[Series]) -> PolarsResult<Series> {
    broadcast2_series(inputs[0].name().as_str(), &inputs[0], &inputs[1], lbeta)
}