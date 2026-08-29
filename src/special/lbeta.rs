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
use polars::prelude::*;
use core::f64::NAN;
use crate::constants::LN_SQRT_2PI;
use crate::special::lgamma::lgamma;
use crate::utils::{cloader_stirlerr, lgamma_dd, dd_add, dd_sub};
//-----------------------------------------------------------------------------#
// ---- NATURAL LOGARITHM BETA FUNCTION
//-----------------------------------------------------------------------------#

// RUST
//-----------------------------------------------------------------------------#
/// `ln B(a, b)` as an unevaluated `(hi, lo)` pair, for `a, b > 0`.
///
/// The identity `lbeta` uses on its last branch, evaluated in double-double so that the
/// cancellation between `lnG(a) + lnG(b)` and `lnG(a + b)` stops costing anything: at
/// a = b = 5e3 the two sides agree to four digits out of five, which is 1.5e-12 absolute
/// in one f64 and 8e-28 in a pair. No branch on the shapes is needed here - the
/// cancellation the branches of `lbeta` exist to dodge is exactly what the extra limb
/// removes.
///
/// Callers exponentiate `hi` and correct with `lo`, so what matters is the *absolute*
/// accuracy of the pair: that is what caps the *relative* accuracy of `exp`. It is set by
/// `lgamma_dd`, whose Stirling correction is itself held in a single f64 and is good to
/// ~3e-17, so the pair lands at ~1e-16 absolute however large the shapes get.
///
/// `a + b` is rounded before `lgamma_dd` ever sees it, exactly as in `lbeta`. When the two
/// shapes sit decades apart that rounding, not this arithmetic, is the limit.
pub fn lbeta_dd(a: f64, b: f64) -> (f64, f64) {
    dd_sub(dd_add(lgamma_dd(a), lgamma_dd(b)), lgamma_dd(a + b))
}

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

    else if big >= 16.0 {
        // One shape too small for the Stirling branch, the other large enough for the
        // Stirling *correction*. Substituting
        //   lnG(z) = (z - 1/2)*ln z - z + (1/2)*ln 2pi + stirlerr(z)
        // into ln B = lnG(small) + [lnG(big) - lnG(small + big)] cancels the (1/2)*ln 2pi
        // and the leading (z - 1/2)*ln z algebraically, leaving
        //   lnG(big) - lnG(small + big)
        //     = (big - 1/2)*ln(1 - small/(small + big)) + small - small*ln(small + big)
        //       + stirlerr(big) - stirlerr(small + big)
        // - every term O(small*ln(small + big)) instead of two O(big*ln big) logs that
        // then subtract. The naive `lgamma(a) + lgamma(b) - lgamma(a + b)` below costs
        // eps*|lgamma(a + b)|, which is 3.5e-11 at (15, 8611); this form is 4.5e-14.
        //
        // Both `cloader_stirlerr` calls sit above 16, so neither reaches the integer
        // table that indexes `SFE[n as usize]`.
        let s: f64 = small + big;
        let corr: f64 = cloader_stirlerr(big) - cloader_stirlerr(s);

        result = lgamma(small)?
            + corr
            + small
            - small * s.ln()
            + (big - 0.5) * (-(small / s)).ln_1p();
    }

    else {
        // Both shapes below 16, so a + b < 32 and the largest log-gamma in play is
        // ln G(32) ~ 78: the cancellation is bounded by 78*eps ~ 9e-15 absolute.
        result = lgamma(a)? + lgamma(b)? - lgamma(a + b)?;
    }

    // Output(s)
    return Ok(result);
}

// PYTHON
//-----------------------------------------------------------------------------#
/// # Natural Logarithm of Beta [lbeta]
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
/// -2.995732273553991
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