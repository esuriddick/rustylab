//-----------------------------------------------------------------------------#
// ---- CRATES (PYTHON)
//-----------------------------------------------------------------------------#
use pyo3::prelude::*;
use crate::pyerr::{PMFError, PMFResult};

//-----------------------------------------------------------------------------#
// ---- CRATES (RUST)
//-----------------------------------------------------------------------------#
use core::f64::{EPSILON, NAN};
use crate::special::betainc::betainc;
use crate::special::lbeta::lbeta;

//-----------------------------------------------------------------------------#
// ---- INVERSE OF THE REGULARIZED INCOMPLETE BETA FUNCTION
//-----------------------------------------------------------------------------#

// RUST
//-----------------------------------------------------------------------------#
pub fn betaincinv(a: f64, b: f64, y: f64) -> PMFResult<f64> {
    // Input(s)
    if a <= 0.0 {
        return Err(PMFError::value("Parameter 'a' must be > 0.0."));
    }

    if b <= 0.0 {
        return Err(PMFError::value("Parameter 'b' must be > 0.0."));
    }

    if y < 0.0 || y > 1.0 {
        return Err(PMFError::value("Parameter 'y' must be within [0; 1]"));
    }

    if !(a.is_finite() && b.is_finite() && y.is_finite()) {
        return Ok(NAN);
    }

    // Engine
    let result: f64;

    // Edge cases
    if y == 0.0 {
        result = 0.0;
    }
    else if y == 1.0 {
        result = 1.0;
    }

    // Exact closed forms
    // I_x(a, 1) = x^a => x = y^(1/a)
    else if b == 1.0 {
        result = (y.ln() / a).exp();
    }
    //   I_x(1, b) = 1 - (1 - x)^b    =>  x = 1 - (1 - y)^(1/b)
    else if a == 1.0 {
        result = -((-y).ln_1p() / b).exp_m1();
    }

    else {
        // ln B(a, b) = ln B(b, a)
        let ln_beta: f64 = lbeta(a, b)?;

        // Orientation: solve on the better-conditioned side (smaller tail seed);
        // report 1 - x when working on the complement.
        let ld: f64 = (y.ln()       + a.ln() + ln_beta) / a;
        let lc: f64 = ((-y).ln_1p() + b.ln() + ln_beta) / b;
        let use_complement: bool = lc < ld;
        let (aa, bb, yy): (f64, f64, f64) = if use_complement {
            (b, a, 1.0 - y)
        } else {
            (a, b, y)
        };

        // Initial guess (Numerical Recipes `invbetai`): a Wilson-Hilferty / normal
        // approximation when aa, bb >= 1, otherwise the tail power law. Far closer
        // to the root than the log-space tail seed across the bulk of the domain,
        // which is what cuts the number of (expensive) betainc evaluations.
        let mut x: f64 = if aa >= 1.0 && bb >= 1.0 {
            let pp: f64 = if yy < 0.5 { yy } else { 1.0 - yy };
            let t: f64 = (-2.0 * pp.ln()).sqrt();
            let mut xn: f64 =
                (2.30753 + t * 0.27061) / (1.0 + t * (0.99229 + t * 0.04481)) - t;
            if yy < 0.5 { xn = -xn; }
            let al: f64 = (xn * xn - 3.0) / 6.0;
            let h:  f64 = 2.0 / (1.0 / (2.0 * aa - 1.0) + 1.0 / (2.0 * bb - 1.0));
            let w:  f64 = xn * (al + h).sqrt() / h
                - (1.0 / (2.0 * bb - 1.0) - 1.0 / (2.0 * aa - 1.0))
                    * (al + 5.0 / 6.0 - 2.0 / (3.0 * h));
            aa / (aa + bb * (2.0 * w).exp())
        } else {
            let lna: f64 = (aa / (aa + bb)).ln();
            let lnb: f64 = (bb / (aa + bb)).ln();
            let t:   f64 = (aa * lna).exp() / aa;
            let u:   f64 = (bb * lnb).exp() / bb;
            let w:   f64 = t + u;
            if yy < t / w {
                (aa * w * yy).powf(1.0 / aa)
            } else {
                1.0 - (bb * w * (1.0 - yy)).powf(1.0 / bb)
            }
        };
        if !(x > 0.0 && x < 1.0) {
            x = 0.5;
        }

        // Density of Beta(aa, bb): f'(x) = x^(aa-1)(1-x)^(bb-1) / B(aa, bb).
        let density = |x: f64| -> f64 {
            ((aa - 1.0) * x.ln() + (bb - 1.0) * (-x).ln_1p() - ln_beta).exp()
        };

        // Safeguarded Halley iteration (Halley/Newton steps bracketed by bisection).
        let mut xlo: f64 = 0.0;     // F(xlo) <= 0
        let mut xhi: f64 = 1.0;     // F(xhi) >= 0
        let mut dx_old: f64 = 1.0;
        let mut dx: f64 = 1.0;

        let mut f:  f64 = betainc(aa, bb, x, true)? - yy;
        let mut df: f64 = density(x);

        for _ in 0..1000 {
            let out_of_range: bool = ((x - xhi) * df - f) * ((x - xlo) * df - f) > 0.0;
            let too_slow:     bool = (2.0 * f).abs() > (dx_old * df).abs();

            if !(df > 0.0 && df.is_finite()) || out_of_range || too_slow {
                // Bisection
                dx_old = dx;
                dx = 0.5 * (xhi - xlo);
                let xnew: f64 = xlo + dx;
                if xnew == xlo {
                    break;          // step has fallen below f64 resolution
                }
                x = xnew;
            } else {
                // Halley step. f'' = f' * ((aa-1)/x - (bb-1)/(1-x)), so the
                // curvature term needs no extra betainc evaluation. Fall back to
                // the plain Newton step if the Halley denominator is ill-behaved.
                dx_old = dx;
                let t:     f64 = f / df;
                let d2:    f64 = df * ((aa - 1.0) / x - (bb - 1.0) / (1.0 - x));
                let denom: f64 = 1.0 - 0.5 * t * (d2 / df);
                dx = if denom > 0.5 && denom.is_finite() { t / denom } else { t };
                let xnew: f64 = x - dx;
                if xnew == x {
                    break;          // step has fallen below f64 resolution
                }
                x = xnew;
            }

            if dx.abs() <= 4.0 * EPSILON * x.abs() + 1e-300 {
                break;
            }

            f  = betainc(aa, bb, x, true)? - yy;
            df = density(x);
            if f < 0.0 {
                xlo = x;
            } else if f > 0.0 {
                xhi = x;
            }
        }

        result = if use_complement { 1.0 - x } else { x };
    }

    // Output(s)
    return Ok(result);
}

// PYTHON
//-----------------------------------------------------------------------------#
/// # betaincinv
/// Calculates the inverse of the regularized incomplete beta function (i.e., the value `x`
/// for which `betainc(a, b, x) == y`). The root is obtained with a safeguarded Halley
/// iteration (Halley/Newton steps bracketed by bisection over `[0, 1]`), seeded from the
/// Wilson-Hilferty normal approximation to the beta quantile so that convergence is both
/// guaranteed and fast.
///
/// ## Mathematical Definition
/// The function `betaincinv(a, b, y)` returns the unique `x` in `[0, 1]` satisfying:
///
/// ![betaincinv(a, b, y)](https://latex.codecogs.com/svg.image?\text{betaincinv}(a,b,y)=I^{-1}_{y}(a,b)=x\quad\text{such&space;that}\quad&space;I_x(a,b)=\frac{1}{B(a,b)}\int_{0}^{x}t^{a-1}(1-t)^{b-1}\,dt=y)
///
/// It is the inverse, with respect to `x`, of the regularized incomplete beta function `betainc(a, b, x)`.
///
/// ## Arguments
/// * `a` — Input value of type `f64`.
/// * `b` — Input value of type `f64`.
/// * `y` — Input value of type `f64`.
///
/// ## Returns
/// The value `x` within `[0; 1]` such that `betainc(a, b, x) == y`, as a `f64`.
///
/// ## Examples
/// ```
/// >>> from rustylab import special as sp
///
/// >>> sp.betaincinv(2, 3, 0.5)
/// 0.38572756813238956
///
/// >>> sp.betaincinv(0.5, 0.5, 0.6)
/// 0.6545084971874734
///
/// >>> sp.betaincinv(20, 1, 1e-06)
/// 0.5011872336272722
/// ```
///
/// ## References
/// * [Incomplete Beta Function](https://en.wikipedia.org/wiki/Beta_function#Incomplete_beta_function)
/// * [Digital Library of Mathematical Functions](https://dlmf.nist.gov/8.17#SS5.p1)
/// * [Algorithm 708: Significant Digit Computation of the Incomplete Beta Function Ratios](https://doi.org/10.1145/131766.131776)
/// * [Halley's method](https://en.wikipedia.org/wiki/Halley%27s_method)
/// * [Newton–Raphson method](https://en.wikipedia.org/wiki/Newton%27s_method)
/// * [Bisection method](https://en.wikipedia.org/wiki/Bisection_method)
#[pyfunction(name = "betaincinv")]
#[pyo3(signature = (a, b, y))]
pub fn betaincinv_py(a: f64, b: f64, y: f64) -> PMFResult<f64> {
    betaincinv(a, b, y)
}