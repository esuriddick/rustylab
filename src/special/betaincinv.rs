
//-----------------------------------------------------------------------------#
// ---- CRATES (PYTHON)
//-----------------------------------------------------------------------------#
use pyo3::prelude::*;
use pyo3_polars::derive::polars_expr;
use crate::pyerr::{PMFError, PMFResult};
use crate::utils::{Arg, broadcast3, broadcast3_series};
 
//-----------------------------------------------------------------------------#
// ---- CRATES (RUST)
//-----------------------------------------------------------------------------#
use polars::prelude::*;
use core::f64::{EPSILON, NAN, MIN_POSITIVE};
use crate::constants::LN_MIN_SUBNORMAL;
use crate::special::{betainc::betainc, betaincc::betaincc, lbeta::lbeta};
 
//-----------------------------------------------------------------------------#
// ---- INVERSE OF THE REGULARIZED INCOMPLETE BETA FUNCTION
//-----------------------------------------------------------------------------#
 
// RUST
//-----------------------------------------------------------------------------#
/// Initial guess for the root of `I_x(aa, bb) = p`: a Wilson-Hilferty / normal
/// approximation when `aa, bb >= 1`, otherwise the leading-order tail power law. Far
/// closer to the root than the log-space tail seed across the bulk of the domain, which
/// is what cuts the number of (expensive) `betainc` evaluations.
///
/// `q` is the caller's `1 - p`, passed rather than recomputed: for an upper tail below
/// `eps` the subtraction returns exactly 0 and the Wilson-Hilferty branch is handed
/// `ln 0`, which throws the seed away in precisely the regime it is needed.
fn beta_seed(aa: f64, bb: f64, p: f64, q: f64, ln_x0: f64) -> f64 {
    let mut x: f64 = if aa >= 1.0 && bb >= 1.0 {
        let tail: f64 = if p < q { p } else { q };
        let t: f64 = (-2.0 * tail.ln()).sqrt();
        let mut xn: f64 =
            (2.30753 + t * 0.27061) / (1.0 + t * (0.99229 + t * 0.04481)) - t;
        if p < q { xn = -xn; }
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
        if p < t / w {
            (aa * w * p).powf(1.0 / aa)
        } else {
            1.0 - (bb * w * q).powf(1.0 / bb)
        }
    };

    // Fallbacks, in order of quality. The linear-space power law above underflows to 0
    // for small aa (a base below 1 raised to 1/aa >= 1e3), and its `w` sits a factor of
    // ~aa away from B(aa, bb), which 1/aa amplifies. `ln_x0` has neither problem.
    if !(x > 0.0 && x < 1.0) {
        x = ln_x0.exp();
    }

    if !(x > 0.0 && x < 1.0) {
        x = 0.5;
    }

    x
}

/// Solves `I_x(a, b) = p` for `x`, where `q` is the caller's value of `1 - p`.
///
/// Both tails are arguments rather than one being derived from the other, because the
/// derivation is lossy in exactly the place it matters. `1 - q` carries an absolute error
/// of `ulp(1)/2`, so a `q` of 1e-15 is only known to 7.8e-4 relative, and a `q` below
/// `eps/2` collapses to a literal `1.0` - at which point there is no residual left to
/// solve against and the endpoint short-circuit returns 1. Callers holding the small tail
/// exactly (`betainccinv`, and through it `beta::isf`) pass it in and keep it.
pub(crate) fn betaincinv_pq(a: f64, b: f64, p: f64, q: f64) -> PMFResult<f64> {
    // Engine
    let result: f64;

    // Edge cases - keyed off the pair, so a `q` under `eps` never reads as `p == 1`.
    if p == 0.0 {
        result = 0.0;
    }
    else if q == 0.0 {
        result = 1.0;
    }

    // Exact closed forms
    // I_x(a, 1) = x^a => x = p^(1/a), with ln p taken from whichever tail is exact
    else if b == 1.0 {
        let ln_p: f64 = if q < p { (-q).ln_1p() } else { p.ln() };
        result = (ln_p / a).exp();
    }
    //   I_x(1, b) = 1 - (1 - x)^b    =>  x = 1 - q^(1/b) = -expm1((ln q)/b)
    else if a == 1.0 {
        let ln_q: f64 = if p < q { (-p).ln_1p() } else { q.ln() };
        result = -(ln_q / b).exp_m1();
    }

    else {
        // ln B(a, b) = ln B(b, a)
        let ln_beta: f64 = lbeta(a, b)?;

        // ln of the leading-order tail seed on each side. I_x(a, b) ~ x^a / (a*B(a, b))
        // as x -> 0, so ln x ~ (ln p + ln a + ln B)/a; `lc` is the same for the
        // complement, approximating ln(1 - x).
        let ld: f64 = (p.ln() + a.ln() + ln_beta) / a;
        let lc: f64 = (q.ln() + b.ln() + ln_beta) / b;

        // Orientation. The residual below is always evaluated against the *smaller* of
        // p, q, so both orientations are equally well conditioned and the choice reduces
        // to REPRESENTATION alone: solving for the smaller of x, 1 - x resolves it to its
        // own ulp, and recovering the other one is then an exact Sterbenz subtraction.
        // Solving for the larger one instead floors the answer at ulp(1)/2 absolute.
        let use_complement: bool = if ld < LN_MIN_SUBNORMAL {
            // Direct root underflows f64; the gate below answers it as 0.0. At most one
            // side can underflow - x and 1 - x cannot both be < 1e-308.
            false
        } else if lc < LN_MIN_SUBNORMAL {
            // Complement root underflows; the gate below answers it as 1.0.
            true
        } else {
            // `ld` estimates ln x from the lower tail and `lc` estimates ln(1 - x) from
            // the upper one; each is only trustworthy on its own side, but the comparison
            // picks whichever root is smaller as soon as either tail is extreme - which is
            // the only regime where the choice can cost anything. A seed cannot stand in
            // for this: for p ~ 1 `ld` is positive, `beta_seed` falls through to its 0.5
            // last resort, and the test then points the solve at the variable that is
            // pinned against 1.
            lc < ld
        };

        let (aa, bb, pp, qq): (f64, f64, f64, f64) = if use_complement {
            (b, a, q, p)
        } else {
            (a, b, p, q)
        };

        let ln_x0: f64 = if use_complement { lc } else { ld };

        // The root lies below the smallest representable positive f64. The power law is
        // exact to O(x) at this scale, so no amount of iteration improves on the
        // endpoint. Mirrors the LN_MIN_SUBNORMAL gate in `gammainccinv`.
        if ln_x0 < LN_MIN_SUBNORMAL {
            result = if use_complement { 1.0 } else { 0.0 };
        }

        else {
            let mut x: f64 = beta_seed(aa, bb, pp, qq, ln_x0);

            // Density of Beta(aa, bb): f'(x) = x^(aa-1)(1-x)^(bb-1) / B(aa, bb).
            let density = |x: f64| -> f64 {
                ((aa - 1.0) * x.ln() + (bb - 1.0) * (-x).ln_1p() - ln_beta).exp()
            };

            // F(x) = I_x(aa, bb) - pp, increasing in x - but read off whichever tail is
            // the smaller probability, because only that one carries full relative
            // precision. `qq - I^c_x(aa, bb)` is the same function with the same sign,
            // and `betaincc` evaluates the upper tail through the symmetry identity, so
            // no complement is formed in f64 at any point.
            let upper: bool = qq < pp;
            let residual = |x: f64| -> PMFResult<f64> {
                if upper {
                    Ok(qq - betaincc(aa, bb, x, true)?)
                } else {
                    Ok(betainc(aa, bb, x, true)? - pp)
                }
            };

            // Safeguarded Halley iteration (Halley/Newton steps bracketed by bisection)
            //
            // `xlo` is floored at MIN_POSITIVE rather than 0.0: I_x -> 0 as x -> 0, so
            // F(MIN_POSITIVE) = -pp < 0 and the bracket is still valid, but the bracket
            // now has a finite log-width, which is what makes the geometric bisection
            // below well defined.
            let mut xlo: f64 = MIN_POSITIVE;    // F(xlo) <= 0
            let mut xhi: f64 = 1.0;             // F(xhi) >= 0
            let mut dx_old: f64 = 1.0;
            let mut dx: f64 = 1.0;

            let mut f:  f64 = residual(x)?;
            let mut df: f64 = density(x);
            const MAX_ITER: usize = 1000;
            let mut converged: bool = false;
            let mut iters: usize = 0;

            for i in 0..MAX_ITER {
                iters = i + 1;

                let out_of_range: bool = ((x - xhi) * df - f) * ((x - xlo) * df - f) > 0.0;
                let too_slow:     bool = (2.0 * f).abs() > (dx_old * df).abs();

                if !(df > 0.0 && df.is_finite()) || out_of_range || too_slow {
                    // Bisection - geometric while the bracket still spans decades,
                    // arithmetic once it is local.
                    dx_old = dx;
                    let xnew: f64 = if xhi > 4.0 * xlo {
                        let mut g: f64 = xlo.sqrt() * xhi.sqrt();
                        if !(g > xlo && g < xhi) {
                            g = xlo + 0.5 * (xhi - xlo);
                        }
                        dx = xhi - g;
                        g
                    } else {
                        dx = 0.5 * (xhi - xlo);
                        xlo + dx
                    };

                    if xnew == xlo || xnew == xhi {
                        // Bracket is down to adjacent f64s - the root is resolved to the
                        // limit of the type. This is convergence, not failure.
                        converged = true;
                        break;
                    }
                    x = xnew;
                } else {
                    // Halley step. f''/f' = (aa-1)/x - (bb-1)/(1-x), so the curvature
                    // term needs no extra betainc evaluation. Fall back to the plain
                    // Newton step if the Halley denominator is ill-behaved or if the
                    // Halley step leaves the bracket - `out_of_range`
                    dx_old = dx;
                    let t:     f64 = f / df;
                    let d2:    f64 = (aa - 1.0) / x - (bb - 1.0) / (1.0 - x);
                    let denom: f64 = 1.0 - 0.5 * t * d2;
                    dx = if denom > 0.5 && denom.is_finite() { t / denom } else { t };
                    let mut xnew: f64 = x - dx;
                    if !(xnew > xlo && xnew < xhi) {
                        dx = t;
                        xnew = x - dx;
                    }

                    if xnew == x {
                        // Step has fallen below f64 resolution at `x`.
                        converged = true;
                        break;
                    }
                    x = xnew;
                }

                // Tolerance reached - the normal exit.
                if dx.abs() <= EPSILON * x.abs() {
                    converged = true;
                    break;
                }

                f  = residual(x)?;
                df = density(x);
                if f == 0.0 {
                    converged = true;
                    break;
                } else if f < 0.0 {
                    xlo = x;
                } else {
                    xhi = x;
                }
            }

            // `last` is reported on the caller's orientation so the diagnostic stays
            // meaningful when the solve ran on the complement.
            if !converged {
                return Err(PMFError::convergence(
                    "betaincinv failed to converge.",
                    Some(iters),
                    Some(if use_complement { 1.0 - x } else { x }),
                ));
            }

            result = if use_complement { 1.0 - x } else { x };
        }
    }

    // Output(s)
    return Ok(result);
}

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
    // Only the lower tail is on offer here, so the complement is the best that can be
    // formed from it. `betainccinv` is the entry point that keeps an exact upper tail.
    let result: f64 = betaincinv_pq(a, b, y, 1.0 - y)?;

    // Output(s)
    return Ok(result);
}

// PYTHON
//-----------------------------------------------------------------------------#
/// # Inverse of the Regularized Incomplete Beta [betaincinv]
/// Calculates the inverse of the regularized incomplete beta function (i.e., the value `x`
/// for which `betainc(a, b, x) == y`). The root is obtained with a safeguarded Halley
/// iteration (Halley/Newton steps bracketed by geometric/arithmetic bisection over
/// `[0, 1]`), seeded from the Wilson-Hilferty normal approximation to the beta quantile so
/// that convergence is both guaranteed and fast.
///
/// ## Mathematical Definition
/// The function `betaincinv(a, b, y)` returns the unique `x` in `[0, 1]` satisfying:
///
/// ![betaincinv(a, b, y)](https://latex.codecogs.com/svg.image?%5Ctext%7Bbetaincinv%7D%28a%2Cb%2Cy%29%3DI%5E%7B-1%7D_%7By%7D%28a%2Cb%29%3Dx%5Cquad%5Ctext%7Bsuch%26space%3Bthat%7D%5Cquad%26space%3B%20I_x%28a%2Cb%29%3D%5Cfrac%7B1%7D%7BB%28a%2Cb%29%7D%5Cint_%7B0%7D%5E%7Bx%7Dt%5E%7Ba-1%7D%281-t%29%5E%7Bb-1%7D%5C%2Cdt%3Dy)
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
/// 0.6545084971874733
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
pub fn betaincinv_py(
    py: Python<'_>,
    a: Arg<f64>,
    b: Arg<f64>,
    y: Arg<f64>,
) -> PyResult<Py<PyAny>> {
    broadcast3(py, a, b, y, move |a: f64, b: f64, y: f64| betaincinv(a, b, y))
}

//-----------------------------------------------------------------------------#
// ---- POLARS EXPRESSION PLUGIN
//-----------------------------------------------------------------------------#
#[polars_expr(output_type = Float64)]
fn special_betaincinv_expr(inputs: &[Series]) -> PolarsResult<Series> {
    broadcast3_series(
        inputs[0].name().as_str(),
        &inputs[0],
        &inputs[1],
        &inputs[2],
        move |a: f64, b: f64, y: f64| betaincinv(a, b, y),
    )
}