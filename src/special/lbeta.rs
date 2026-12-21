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
use crate::constants::LN_SQRT_2PI;
use crate::special::{lgamma::lgamma, digamma::digamma_engine};
use crate::utils::{cloader_stirlerr, lgamma_dd, dd_add, dd_sub, two_prod, two_sum};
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
/// in one f64 and 8e-28 in a pair.
///
/// Callers exponentiate `hi` and correct with `lo`, so what matters is the *absolute*
/// accuracy of the pair: that is what caps the *relative* accuracy of `exp`. It is set by
/// `lgamma_dd`, whose Stirling correction is itself held in a single f64 and is good to
/// ~3e-17, so the pair lands at ~1e-16 absolute however large the shapes get.
///
/// `a + b` is rounded before `lgamma_dd` ever sees it. `two_sum` returns that rounding
/// exactly and one Taylor step through `digamma_engine` puts it back, so the pair is not
/// restricted to shapes whose sum happens to be representable.
pub fn lbeta_dd(a: f64, b: f64) -> (f64, f64) {
    // `two_sum` is exact, so a + b = s + e with nothing lost. The identity wants
    // lnG(s + e), not lnG(s):
    //
    //   lnG(s + e) = lnG(s) + psi(s)*e + psi'(s)*e^2/2 + ...
    //
    // The first-order term is the whole of the inexact-sum error, and it is large:
    // measured against 60-digit mpmath it is 1.05e-10 at (1e-6, 1e6), 6.48e-04 at
    // (1e-3, 1e12) and 19.57 at (0.5, 1e17), where the 0.5 is absorbed whole. Restoring
    // it takes those to 8.1e-27, 1.6e-20 and 5.1e-16. It is also *already* down at
    // eps*|lnG(s)|, since |e| <= ulp(s)/2, so a single-f64 digamma places it to eps^2 and
    // no double-double psi is needed. `two_prod` then carries psi(s)*e in with no
    // rounding of its own.
    let (s, e): (f64, f64) = two_sum(a, b);

    let lab: (f64, f64) = dd_add(lgamma_dd(a), lgamma_dd(b));
    let mut ls: (f64, f64) = lgamma_dd(s);
    let mut corr: f64 = 0.0;
    if e != 0.0 {
        let c: (f64, f64) = two_prod(digamma_engine(s), e);
        corr = c.0;
        ls = dd_add(ls, c);
    }
    let result: (f64, f64) = dd_sub(lab, ls);

    // The correction fixes the *argument*. It cannot fix the *cancellation*, which is a
    // separate limit: when the shapes sit decades apart lnG(s) dwarfs ln B - 3.8e18
    // against 19 at (0.5, 1e17) - and the pair's own rounding, eps^2*|lnG(s)|, is 1.9e-13
    // there against the 1.9e-15 `lbeta` manages. `lbeta`'s middle branch never constructs
    // lnG(a + b) at all, so every term in it stays O(|ln B|) and its error tracks
    // |ln B|*eps. Estimate both and take whichever is smaller.
    //
    // FLOOR is the ~1e-16 absolute floor the two forms share, set by the single-f64
    // `cloader_stirlerr` folded into `lgamma_dd`. Scaling it by |ln B| turns an absolute
    // test into a relative one once ln B is itself large - in that regime B has
    // underflowed and only the log's relative accuracy is observable.
    const FLOOR: f64 = 1e-16;
    let budget: f64 = FLOOR * result.0.abs().max(1.0);

    // `digamma_engine`'s own relative error, scaled by the correction. This is the binding
    // term whenever the correction is large: 19.57 * 2.6e-17 is the 5.1e-16 residual
    // measured at (0.5, 1e17).
    let corr_err: f64 = f64::EPSILON * corr.abs();

    // Dropped second-order term. psi'(s) <= 1/s^2 + 1/s holds for every s > 0.
    let taylor2: f64 = 0.5 * e * e * (1.0 + s) / (s * s);

    // Three double-double roundings, each below eps^2 of the largest operand in play.
    let cancel: f64 = (f64::EPSILON * f64::EPSILON) * ls.0.abs();

    // A non-finite shape makes every estimate NaN, so the comparison is false and the
    // fallback runs - returning `lbeta`'s NaN, which is what the pair would have given.
    // `lbeta` errors only for a <= 0 or b <= 0, which every caller has already rejected.
    if corr_err + taylor2 + cancel <= budget {
        result
    } else {
        (lbeta(a, b).unwrap_or(f64::NAN), 0.0)
    }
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
        return Ok(f64::NAN)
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
// tex: \text{lbeta}(a,b)=\ln\!\left(\int_{0}^{1}t^{a-1}(1-t)^{b-1}\,dt\right)=\ln\Gamma(a)+\ln\Gamma(b)-\ln\Gamma(a+b)
/// ![lbeta(a, b)](https://codeberg.org/esuriddick/rustylab/raw/branch/main/images/equations/58e6d18d18df5c6e.svg)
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