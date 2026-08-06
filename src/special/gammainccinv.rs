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
use crate::special::lgamma::lgamma;
use crate::utils::{gammainc_engine, gammaincc_engine};

//-----------------------------------------------------------------------------#
// ---- INVERSE OF THE COMPLEMENTED REGULARIZED INCOMPLETE GAMMA FUNCTION
//-----------------------------------------------------------------------------#

// RUST
//-----------------------------------------------------------------------------#
pub fn gammainccinv(a: f64, y: f64) -> PMFResult<f64> {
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
    //   Q(a, x) = y  is monotone decreasing:  x = 0 at y = 1,  x -> +inf at y = 0.
    if y == 0.0 {
        result = INFINITY;
    }
    else if y == 1.0 {
        result = 0.0;
    }
 
    // Exact closed form
    //   Q(1, x) = e^(-x) = y   =>   x = -ln(y)
    else if a == 1.0 {
        result = -y.ln();
    }
 
    else {
        // ln Γ(a) — reused by both the density and the tail seed.
        let ln_gamma_a: f64 = lgamma(a)?;
 
        let ln_x0: f64 = ((-y).ln_1p() + ln_gamma_a + a.ln()) / a;
        if ln_x0 < LN_MIN_SUBNORMAL {
            result = 0.0;
        }
 
        else {
            // Orientation: `y` is the UPPER-tail probability. For y <= 1/2 the root is on
            // the large-x side and the residual is driven directly by Q — the survival
            // probability `y` is fed straight through, so 1 - y is never formed and the
            // deep tail keeps full relative precision. For y > 1/2 the root is near 0;
            // there 1 - y is small and representable, so the better-conditioned residual
            // is the lower side P(a, x) - (1 - y).
            let use_lower: bool = y > 0.5;
 
            // Single evaluation returns BOTH the residual `f` and its derivative `df`,
            // the Gamma(a, 1) density. The engine hands back the shared log-prefactor
            //   log_pref = a·ln x − x − lnΓ(a)
            // so the density  x^(a-1) e^(-x)/Γ(a) = exp(log_pref)/x  costs one `exp`
            // and one divide instead of an independent evaluation. The density
            // is the derivative of BOTH residual orientations since P'(a,x) = -Q'(a,x).
            let eval = |x: f64| -> PMFResult<(f64, f64)> {
                let (f, log_pref) = if use_lower {
                    let (p, lp) = gammainc_engine(a, x, ln_gamma_a)?;
                    (p - (1.0 - y), lp)
                } else {
                    let (q, lp) = gammaincc_engine(a, x, ln_gamma_a)?;
                    (y - q, lp)
                };
                let df: f64 = if x > 0.0 { log_pref.exp() / x } else { 0.0 };
                Ok((f, df))
            };
 
            // Initial guess (Wilson-Hilferty), evaluated at the LOWER probability 1 - y:
            //   x ≈ a·(1 - g + Φ⁻¹(1 - y)·√g)³,  g = 1/(9a).
            // The normal quantile reuses the same A&S 26.2.22 rational approximation as
            // `betaincinv`; the sign is taken from `y < 0.5` so 1 - y is never formed.
            let pp: f64 = if y < 0.5 { y } else { 1.0 - y };
            let t:  f64 = (-2.0 * pp.ln()).sqrt();
            let m:  f64 =
                (2.30753 + t * 0.27061) / (1.0 + t * (0.99229 + t * 0.04481)) - t;
            let z:  f64 = if y < 0.5 { -m } else { m };   // = Φ⁻¹(1 - y)
 
            let g: f64 = 1.0 / (9.0 * a);
            let mut x: f64 = a * (1.0 - g + z * g.sqrt()).powi(3);
 
            // Fallbacks when Wilson-Hilferty is non-positive (small a): the lower-tail
            // power law  P(a, x) ≈ x^a / Γ(a+1) at probability 1 - y, else a crude
            // positive seed. Any of these is fine — the safeguarded loop guarantees it.
            if !(x > 0.0 && x.is_finite()) {
                x = ln_x0.exp();    // ln(1 - y) already folded in via ln_1p(-y)
            }
            if !(x > 0.0 && x.is_finite()) {
                x = a.max(1.0);
            }
 
            // Establish a finite bracket [xlo, xhi] with resid(xlo) <= 0 <= resid(xhi).
            // Domain is [0, ∞): grow the upper bound geometrically. Bracket expansion
            // only needs the residual, so the density is discarded.
            let mut xlo: f64 = 0.0;
            let mut xhi: f64 = x;
            let mut fhi: f64 = eval(xhi)?.0;
            let mut guard: usize = 0;
            while fhi < 0.0 {
                xlo = xhi;
                xhi *= 2.0;
                fhi = eval(xhi)?.0;
                guard += 1;
                if guard > 100 || !xhi.is_finite() {
                    break;
                }
            }
 
            // The root lies beyond the representable f64 range.
            if !xhi.is_finite() || fhi < 0.0 {
                return Ok(INFINITY);
            }
 
            // Seed must sit strictly inside the bracket.
            if !(x > xlo && x < xhi) {
                x = 0.5 * (xlo + xhi);
            }
 
            // Safeguarded Halley iteration (Halley/Newton steps bracketed by bisection).
            let mut dx_old: f64 = xhi - xlo;
            let mut dx:     f64 = dx_old;
 
            let (mut f, mut df) = eval(x)?;
 
            // Reaching the cap means broken, not slow — report it rather than return an
            // unrefined `x`. Every other exit below is a genuine convergence.
            const MAX_ITER: usize = 1000;
            let mut converged: bool = false;
            let mut iters: usize = 0;
 
            for i in 0..MAX_ITER {
                iters = i + 1;
 
                let out_of_range: bool = ((x - xhi) * df - f) * ((x - xlo) * df - f) > 0.0;
                let too_slow:     bool = (2.0 * f).abs() > (dx_old * df).abs();
 
                if !(df > 0.0 && df.is_finite()) || out_of_range || too_slow {
                    // Bisection
                    dx_old = dx;
                    dx = 0.5 * (xhi - xlo);
                    let xnew: f64 = xlo + dx;
                    if xnew == xlo {
                        // Bracket is down to adjacent f64s — resolved to the limit of
                        // the type. This is convergence, not failure.
                        converged = true;
                        break;
                    }
                    x = xnew;
                } else {
                    // Halley step. f''/f' = (a-1)/x - 1, so the curvature term needs
                    // no extra gamma evaluation. Fall back to the plain Newton step if
                    // the Halley denominator is ill-behaved or if the Halley step leaves
                    // the bracket — `out_of_range`
                    dx_old = dx;
                    let t:        f64 = f / df;
                    let d2_ratio: f64 = (a - 1.0) / x - 1.0;
                    let denom:    f64 = 1.0 - 0.5 * t * d2_ratio;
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
 
                // Tolerance reached — the normal exit.
                if dx.abs() <= EPSILON * x.abs() {
                    converged = true;
                    break;
                }
 
                let (fv, dfv) = eval(x)?;
                f  = fv;
                df = dfv;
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
                    "gammainccinv failed to converge.",
                    Some(iters),
                    Some(x),
                ));
            }
 
            result = x;
        }
    }
 
    // Output(s)
    return Ok(result);
}

// PYTHON
//-----------------------------------------------------------------------------#
/// # gammainccinv
/// Calculates the inverse of the regularized complemented (upper) incomplete gamma function
/// (i.e., the value `x` for which `gammaincc(a, x) == y`). The root is obtained with a
/// safeguarded Halley iteration (Halley/Newton steps bracketed by bisection over `[0, ∞)`),
/// seeded from the Wilson-Hilferty normal approximation. The upper-tail probability `y` is
/// driven through the residual directly, so `1 - y` is never formed for small `y` and the
/// deep survival tail retains full relative precision.
///
/// ## Mathematical Definition
/// The function `gammainccinv(a, y)` returns the unique `x` in `[0, ∞)` satisfying:
///
/// ![gammainccinv(a, y)](https://latex.codecogs.com/svg.image?%5Ctext%7Bgammainccinv%7D%28a%2Cy%29%3D%5Cleft%28Q%5Cright%29%5E%7B-1%7D_%7By%7D%28a%29%3Dx%5Cquad%5Ctext%7Bsuch%26space%3Bthat%7D%5Cquad%26space%3BQ%28a%2Cx%29%3D1-P%28a%2Cx%29%3D%5Cfrac%7B1%7D%7B%5CGamma%28a%29%7D%5Cint_%7Bx%7D%5E%7B%5Cinfty%7Dt%5E%7Ba-1%7De%5E%7B-t%7D%5C%2Cdt%3Dy)
///
/// ## Arguments
/// * `a` — Input value of type `f64`.
/// * `y` — Input value of type `f64`.
///
/// ## Returns
/// The value `x` within `[0; ∞)` such that `gammaincc(a, x) == y`, as a `f64`.
///
/// ## Examples
/// ```
/// >>> from rustylab import special as sp
///
/// >>> sp.gammainccinv(2, 0.5)
/// 1.6783469900166605
///
/// >>> sp.gammainccinv(0.5, 0.1)
/// 1.352771727047705
///
/// >>> sp.gammainccinv(3, 1e-06)
/// 19.12916818860484
/// ```
///
/// ## References
/// * [Incomplete Gamma Function](https://en.wikipedia.org/wiki/Incomplete_gamma_function)
/// * [Digital Library of Mathematical Functions](https://dlmf.nist.gov/8.11)
/// * [Wilson-Hilferty transformation](https://en.wikipedia.org/wiki/Chi-squared_distribution#Approximation)
/// * [Computation of the Incomplete Gamma Function Ratios and their Inverse](https://doi.org/10.1145/22721.23109)
/// * [Halley's method](https://en.wikipedia.org/wiki/Halley%27s_method)
/// * [Newton–Raphson method](https://en.wikipedia.org/wiki/Newton%27s_method)
/// * [Bisection method](https://en.wikipedia.org/wiki/Bisection_method)
#[pyfunction(name = "gammainccinv")]
#[pyo3(signature = (a, y))]
pub fn gammainccinv_py(py: Python<'_>, a: Arg<f64>, y: Arg<f64>) -> PyResult<Py<PyAny>> {
    broadcast2(py, a, y, gammainccinv)
}

//-----------------------------------------------------------------------------#
// ---- POLARS EXPRESSION PLUGIN
//-----------------------------------------------------------------------------#
// The symbol is exported from the cdylib by function name, so it must be unique
// across the whole crate - hence the `special_` prefix.
#[polars_expr(output_type = Float64)]
fn special_gammainccinv_expr(inputs: &[Series]) -> PolarsResult<Series> {
    broadcast2_series(inputs[0].name().as_str(), &inputs[0], &inputs[1], gammainccinv)
}
