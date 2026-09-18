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
use core::f64::{EPSILON, INFINITY, NAN};
use crate::constants::LN_MIN_SUBNORMAL;
use crate::utils::{gammainc_engine, gammaincc_engine, lgamma_dd, norm_ppf_raw,
                   lgam1p, dd_add, dd_sub, dd_mul, dd_ln};

//-----------------------------------------------------------------------------#
// ---- INVERSE OF THE REGULARIZED LOWER INCOMPLETE GAMMA FUNCTION
//-----------------------------------------------------------------------------#

// RUST
//-----------------------------------------------------------------------------#
// One Newton step on  g(u) = ln P(a, e^u) − ln y  in u = ln x, for x ≤ 1.1:
//   P(a, x) = x^a/Γ(1+a) · (1 + a·S(x)),   S(x) = Σ_{n≥1} (-x)^n / (n!·(a+n))   (DLMF 8.7.1)
//   g(u)    = a·u − ln y − lnΓ(1+a) + ln1p(a·S(x))
// a·u and ln y are each of size ~|ln y| and cancel, together with the small lnΓ(1+a), to
// g ≈ 0. That sum is formed in double-double, so what error is left comes from the small
// f64 parts (lgam1p, ln1p(a·S)), ~ε·a absolute. Divided by g'(u) = O(a), that is ~ε in
// ln x instead of ~ε/a.
fn polish_small_x(a: f64, y: f64, x: f64, ln_gamma_a: (f64, f64)) -> PMFResult<f64> {
    // lnΓ(1 + a): the dedicated series keeps relative accuracy for a ≤ 1/4, where
    // lnΓ(a) + ln a would cancel; above that the double-double pair is the better one.
    let ln_g1p: (f64, f64) = if a <= 0.25 {
        (lgam1p(a)?, 0.0)
    } else {
        dd_add(ln_gamma_a, dd_ln((a, 0.0)))
    };
    let u:   (f64, f64) = dd_ln((x, 0.0));
    let big: (f64, f64) = dd_sub(dd_sub(dd_mul((a, 0.0), u), dd_ln((y, 0.0))), ln_g1p);

    // S(x), alternating; x ≤ 1.1 keeps every term below 1.1 so the cancellation is mild.
    let mut fac: f64 = 1.0;
    let mut s:   f64 = 0.0;
    let mut n:   f64 = 1.0;
    loop {
        fac *= -x / n;
        let t: f64 = fac / (a + n);
        s += t;
        if t.abs() <= EPSILON * s.abs() || n > 60.0 {
            break;
        }
        n += 1.0;
    }
    let g: f64 = big.0 + (big.1 + (a * s).ln_1p());

    // g'(u) = x·p(x)/P(x), with P = y at the root. First-order only, so plain f64 suffices;
    // formed as x^a·e^(-x)/Γ(a) directly so tiny x cannot overflow the x^(a-1) factor.
    let gp: f64 = (a * x.ln() - x - ln_gamma_a.0).exp() / y;
    if !(gp > 0.0 && gp.is_finite()) {
        return Ok(x);
    }

    let un: (f64, f64) = dd_sub(u, (g / gp, 0.0));
    let e:  f64 = un.0.exp();
    Ok(if e > 0.0 && e.is_finite() { e.mul_add(un.1, e) } else { x })
}

pub fn gammaincinv(a: f64, y: f64) -> PMFResult<f64> {
    // Input(s)
    if a <= 0.0 {
        return Err(PMFError::value("Parameter 'a' must be > 0.0."));
    }
 
    if y < 0.0 || y > 1.0 {
        return Err(PMFError::value("Parameter 'y' must be within [0; 1]"));
    }
 
    if !(a.is_finite() && y.is_finite()) {
        return Ok(NAN);
    }
 
    // Engine
    let result: f64;
 
    // Edge cases
    if y == 0.0 {
        result = 0.0;
    }
    else if y == 1.0 {
        result = INFINITY;
    }
 
    // Exact closed form
    //   P(1, x) = 1 - e^(-x) = y   =>   x = -ln(1 - y)
    else if a == 1.0 {
        result = -(-y).ln_1p();
    }
 
    else {
        // ln Γ(a) — reused by both the density and the tail seed.
        let ln_gamma_a: (f64, f64) = lgamma_dd(a);
 
        let ln_x0: f64 = (y.ln() + ln_gamma_a.0 + a.ln()) / a;
        if ln_x0 < LN_MIN_SUBNORMAL {
            result = 0.0;
        }
 
        else {
            // Orientation: for y > 1/2 evaluate the residual through the upper tail Q
            // (computed directly, not as 1 - P) so the difference (1 - y) - Q(a, x) is
            // formed from two same-magnitude small numbers near the root.
            let use_upper: bool = y > 0.5;
 
            // Single evaluation returns BOTH the residual `f` and its derivative `df`,
            // the Gamma(a, 1) density. The engine hands back the shared log-prefactor
            //   log_pref = a·ln x − x − lnΓ(a)
            // so the density  x^(a-1) e^(-x)/Γ(a) = exp(log_pref)/x  costs one `exp`
            // and one divide instead of an independent evaluation. The density
            // is the derivative of BOTH residual orientations since P'(a,x) = -Q'(a,x).
            let eval = |x: f64| -> PMFResult<(f64, f64)> {
                let (f, log_pref) = if use_upper {
                    let (q, lp) = gammaincc_engine(a, x, ln_gamma_a)?;
                    ((1.0 - y) - q, lp)
                } else {
                    let (p, lp) = gammainc_engine(a, x, ln_gamma_a)?;
                    (p - y, lp)
                };
                let df: f64 = if x > 0.0 { log_pref.exp() / x } else { 0.0 };
                Ok((f, df))
            };
 
            // Initial guess (Wilson-Hilferty): x ~= a*(1 - g + Φ^-1(y)·√g)^3,
            // g = 1/(9a). Φ^-1 is Algorithm AS 241 (`crate::utils::norm_ppf_raw`),
            // shared with `stats::norm::ppf` - accurate to ~1e-16. At 1e-16 the seed is
            // limited by Wilson-Hilferty itself (~1e-3 relative), and Halley's cubic
            // convergence takes that to 1e-9 then 1e-27 - two steps.
            let z: f64 = norm_ppf_raw(y);
 
            let g: f64 = 1.0 / (9.0 * a);
            let mut x: f64 = a * (1.0 - g + z * g.sqrt()).powi(3);
 
            // Fallbacks when Wilson-Hilferty is non-positive (small a): the lower-tail
            // power law  P(a, x) ≈ x^a / Γ(a+1), else a crude positive seed. Any of
            // these is fine — the safeguarded loop below guarantees convergence.
            if !(x > 0.0 && x.is_finite()) {
                x = ln_x0.exp();
            }
            if !(x > 0.0 && x.is_finite()) {
                x = a.max(1.0);
            }
 
            // Bracket [xlo, xhi] with resid(xlo) <= 0 <= resid(xhi). The upper side is found
            // lazily: from an accurate seed the first Halley step already lands near the root,
            // so evaluating a probe at 2x just to learn its sign would be wasted.
            let mut xlo: f64 = 0.0;
            let mut xhi: f64 = INFINITY;
            let (mut f, mut df) = eval(x)?;

            // Seed overshoots the root, so [0, x] already brackets it.
            if f >= 0.0 {
                xhi = x;

            // Seed undershoots: it becomes the lower bound. The upper bound stays at +∞ until
            // an iterate (a Halley/Newton step, or a geometric expansion after a rejected step)
            // lands past the root.
            } else {
                xlo = x;
            }
            
            // Safeguarded Halley iteration (Halley/Newton steps bracketed by bisection).
            let mut dx_old: f64 = xhi - xlo;
            let mut dx:     f64 = dx_old;
 
            // Reaching the cap means broken, not slow — report it rather than return an
            // unrefined `x`. Every other exit below is a genuine convergence.
            const MAX_ITER: usize = 1000;
            let mut converged: bool = false;
            let mut iters: usize = 0;
            let f_floor: f64 = 4.0 * EPSILON * if use_upper { 1.0 - y } else { y };
 
            for i in 0..MAX_ITER {
                iters = i + 1;
 
                let out_of_range: bool = ((x - xhi) * df - f) * ((x - xlo) * df - f) > 0.0;
                let too_slow:     bool = (2.0 * f).abs() > (dx_old * df).abs();
 
                if !(df > 0.0 && df.is_finite()) || out_of_range || too_slow {
                    // Bisection - or, while no upper bound is known yet, geometric expansion.
                    dx_old = dx;
                    if xhi.is_infinite() {
                        let xnew: f64 = 2.0 * xlo;
                        if !xnew.is_finite() {
                            // The root lies beyond the representable f64 range.
                            return Ok(INFINITY);
                        }
                        dx = xlo - xnew;
                        x = xnew;
                    } else {
                        dx = 0.5 * (xhi - xlo);
                        let xnew: f64 = xlo + dx;
                        if xnew == xlo {
                            // Bracket is down to adjacent f64s — resolved to the limit of
                            // the type. This is convergence, not failure.
                            converged = true;
                            break;
                        }
                        x = xnew;
                    }
                } else {
                    // Halley step. f'' = f' * ((a-1)/x - 1), so the curvature term needs
                    // no extra gamma evaluation. Fall back to the plain Newton step if
                    // the Halley denominator is ill-behaved or if the Halley step leaves
                    // the bracket — `out_of_range`
                    dx_old = dx;
                    let t:     f64 = f / df;
                    let d2:    f64 = (a - 1.0) / x - 1.0;
                    let denom: f64 = 1.0 - 0.5 * t * d2;
                    dx = if denom > 0.5 && denom.is_finite() { t / denom } else { t };
                    let mut xnew: f64 = x - dx;
                    if !(xnew > xlo && xnew < xhi) {
                        dx = t;
                        xnew = x - dx;
                    }

                    if !xnew.is_finite() {
                        // Only reachable while no upper bound is known: expand instead.
                        xnew = 2.0 * xlo;
                        if !xnew.is_finite() {
                            // The root lies beyond the representable f64 range.
                            return Ok(INFINITY);
                        }
                        dx = x - xnew;
                    }
 
                    if xnew == x {
                        // Step has fallen below f64 resolution at `x`.
                        converged = true;
                        break;
                    }
                    x = xnew;
                }
 
                // Tolerance reached — the normal exit.
                if dx.abs() <= EPSILON * x.abs() {
                    converged = true;
                    break;
                }
 
                let (fv, dfv) = eval(x)?;
                f  = fv;
                df = dfv;

                if f.abs() <= f_floor {
                    converged = true;
                    break;
                }
                if f == 0.0 {
                    converged = true;
                    break;
                } else if f < 0.0 {
                    xlo = x;
                } else {
                    xhi = x;
                }
            }
 
            if !converged {
                return Err(PMFError::convergence(
                    "gammaincinv failed to converge.",
                    Some(iters),
                    Some(x),
                ));
            }
 
            // The x-space residual carries ~ε relative noise, which the inverse amplifies
            // by ≈ 1/a where P ≈ x^a/Γ(1+a). One Newton step in ln x, with the large
            // cancelling terms in double-double, removes that amplification. For a ≥ 1 the
            // factor is O(1) and the step buys nothing; x ≤ 1.1 keeps the series S(x) short
            // and its alternating cancellation mild.
            if a < 1.0 && x <= 1.1 && x.is_normal() {
                x = polish_small_x(a, y, x, ln_gamma_a)?;
            }

            result = x;
        }
    }
 
    // Output(s)
    return Ok(result);
}

// PYTHON
//-----------------------------------------------------------------------------#
/// # Inverse of the Regularized Lower Incomplete Gamma [gammaincinv]
/// Calculates the inverse of the regularized lower incomplete gamma function (i.e., the value
/// `x` for which `gammainc(a, x) == y`). The root is obtained with a safeguarded Halley
/// iteration (Halley/Newton steps bracketed by bisection over `[0, ∞)`), seeded from the
/// Wilson-Hilferty normal approximation to the gamma quantile so that convergence is both
/// guaranteed and fast.
///
/// ## Mathematical Definition
/// The function `gammaincinv(a, y)` returns the unique `x` in `[0, ∞)` satisfying:
///
/// ![gammaincinv(a, y)](https://latex.codecogs.com/svg.image?%5Ctext%7Bgammaincinv%7D%28a%2Cy%29%3DP%5E%7B-1%7D%28a%2Cy%29%3Dx%5Cquad%5Ctext%7Bsuch%26space%3Bthat%7D%5Cquad%26space%3BP%28a%2Cx%29%3D%5Cfrac%7B1%7D%7B%5CGamma%28a%29%7D%5Cint_%7B0%7D%5E%7Bx%7Dt%5E%7Ba-1%7De%5E%7B-t%7D%5C%2Cdt%3Dy)
///
/// ## Arguments
/// * `a` — Input value of type `f64`.
/// * `y` — Input value of type `f64`.
///
/// ## Returns
/// The value `x` within `[0; ∞)` such that `gammainc(a, x) == y`, as a `f64`.
///
/// ## Examples
/// ```
/// >>> from rustylab import special as sp
///
/// >>> sp.gammaincinv(2, 0.5)
/// 1.6783469900166608
///
/// >>> sp.gammaincinv(0.5, 0.9)
/// 1.352771727047709
///
/// >>> sp.gammaincinv(3, 1e-06)
/// 0.018254282963279293
/// ```
///
/// ## References
/// * [Incomplete Gamma Function](https://en.wikipedia.org/wiki/Incomplete_gamma_function)
/// * [Digital Library of Mathematical Functions (§8.7 series)](https://dlmf.nist.gov/8.7)
/// * [Digital Library of Mathematical Functions (§8.11 asymptotics)](https://dlmf.nist.gov/8.11)
/// * [Wilson-Hilferty transformation](https://en.wikipedia.org/wiki/Chi-squared_distribution#Approximation)
/// * [Algorithm AS 241: The Percentage Points of the Normal Distribution](https://doi.org/10.2307/2347330)
/// * [Computation of the Incomplete Gamma Function Ratios and their Inverse](https://doi.org/10.1145/22721.23109)
/// * [Halley's method](https://en.wikipedia.org/wiki/Halley%27s_method)
/// * [Newton–Raphson method](https://en.wikipedia.org/wiki/Newton%27s_method)
/// * [Bisection method](https://en.wikipedia.org/wiki/Bisection_method)
#[pyfunction(name = "gammaincinv")]
#[pyo3(signature = (a, y))]
pub fn gammaincinv_py(py: Python<'_>, a: Arg<f64>, y: Arg<f64>) -> PyResult<Py<PyAny>> {
    broadcast2(py, a, y, gammaincinv)
}

//-----------------------------------------------------------------------------#
// ---- POLARS EXPRESSION PLUGIN
//-----------------------------------------------------------------------------#
#[polars_expr(output_type = Float64)]
fn special_gammaincinv_expr(inputs: &[Series]) -> PolarsResult<Series> {
    broadcast2_series(inputs[0].name().as_str(), &inputs[0], &inputs[1], gammaincinv)
}
