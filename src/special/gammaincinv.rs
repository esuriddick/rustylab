//-----------------------------------------------------------------------------#
// ---- CRATES (PYTHON)
//-----------------------------------------------------------------------------#
use pyo3::prelude::*;
use crate::pyerr::{PMFError, PMFResult};

//-----------------------------------------------------------------------------#
// ---- CRATES (RUST)
//-----------------------------------------------------------------------------#
use core::f64::{EPSILON, INFINITY, NAN};
use crate::constants::LN_MIN_POSITIVE;
use crate::special::lgamma::lgamma;
use crate::utils::{gammainc_engine, gammaincc_engine};

//-----------------------------------------------------------------------------#
// ---- INVERSE OF THE REGULARIZED LOWER INCOMPLETE GAMMA FUNCTION
//-----------------------------------------------------------------------------#

// RUST
//-----------------------------------------------------------------------------#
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
        let ln_gamma_a: f64 = lgamma(a)?;

        let ln_x0: f64 = (y.ln() + ln_gamma_a + a.ln()) / a;
        if ln_x0 < LN_MIN_POSITIVE {
            result = 0.0;
        }

        else {
            // Orientation: for y > 1/2 evaluate the residual through the upper tail Q
            // (computed directly, not as 1 - P) so the difference (1 - y) - Q(a, x) is
            // formed from two same-magnitude small numbers near the root. This is the
            // gamma analogue of `betaincinv` solving on the better-conditioned side.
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

            // Initial guess (Wilson-Hilferty): the standard high-quality seed for the
            // gamma/chi-squared quantile. The normal quantile Φ⁻¹(y) reuses the same
            // rational approximation as `betaincinv`, keeping `special` self-contained.
            let pp: f64 = if y < 0.5 { y } else { 1.0 - y };
            let t:  f64 = (-2.0 * pp.ln()).sqrt();
            let mut z: f64 =
                (2.30753 + t * 0.27061) / (1.0 + t * (0.99229 + t * 0.04481)) - t;
            if y < 0.5 { z = -z; }

            let g: f64 = 1.0 / (9.0 * a);
            let mut x: f64 = a * (1.0 - g + z * g.sqrt()).powi(3);

            // Fallbacks when Wilson-Hilferty is non-positive (small a): the lower-tail
            // power law  P(a, x) ≈ x^a / Γ(a+1), else a crude positive seed. Any of
            // these is fine — the safeguarded loop below guarantees convergence.
            if !(x > 0.0 && x.is_finite()) {
                x = ((y.ln() + ln_gamma_a + a.ln()) / a).exp();
            }
            if !(x > 0.0 && x.is_finite()) {
                x = a.max(1.0);
            }

            // Establish a finite bracket [xlo, xhi] with resid(xlo) <= 0 <= resid(xhi).
            // Unlike beta, the domain is [0, ∞): grow the upper bound geometrically.
            // Bracket expansion only needs the residual, so the density is discarded.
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
                    // Halley step. f'' = f' * ((a-1)/x - 1), so the curvature term needs
                    // no extra gamma evaluation. Fall back to the plain Newton step if
                    // the Halley denominator is ill-behaved.
                    dx_old = dx;
                    let t:     f64 = f / df;
                    let d2:    f64 = df * ((a - 1.0) / x - 1.0);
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
 
                let (fv, dfv) = eval(x)?;
                f  = fv;
                df = dfv;
                if f < 0.0 {
                    xlo = x;
                } else if f > 0.0 {
                    xhi = x;
                }
            }

            result = x;
        }
    }

    // Output(s)
    return Ok(result);
}

// PYTHON
//-----------------------------------------------------------------------------#
/// # gammaincinv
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
/// 1.678346990016661
///
/// >>> sp.gammaincinv(0.5, 0.9)
/// 1.3527717270477082
///
/// >>> sp.gammaincinv(3, 1e-06)
/// 0.0182542829632793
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
#[pyfunction(name = "gammaincinv")]
#[pyo3(signature = (a, y))]
pub fn gammaincinv_py(a: f64, y: f64) -> PMFResult<f64> {
    gammaincinv(a, y)
}