//-----------------------------------------------------------------------------#
// ---- CRATES (PYTHON)
//-----------------------------------------------------------------------------#
use pyo3::prelude::*;
use crate::pyerr::{PMFError, PMFResult};

//-----------------------------------------------------------------------------#
// ---- CRATES (RUST)
//-----------------------------------------------------------------------------#
use core::f64::{NAN, MIN_POSITIVE, EPSILON, INFINITY};
use crate::utils::{log_prefactor, igamc_series};
use crate::special::lgamma::lgamma;

//-----------------------------------------------------------------------------#
// ---- UPPER INCOMPLETE GAMMA FUNCTION
//-----------------------------------------------------------------------------#

// RUST
//-----------------------------------------------------------------------------#
pub fn gammaincc(s: f64, x: f64, regularized: bool) -> PMFResult<f64> {
    // Input(s)
    if s <= 0.0 {
        return Err(PMFError::value("Parameter 's' must be > 0.0."));
    }

    if x < 0.0 {
        return Err(PMFError::value("Parameter 'x' must be >= 0.0."));
    }

    if !(s.is_finite() && x.is_finite()) {
        return Ok(NAN)
    }

    // Engine
    let lgamma_s:f64 = lgamma(s)?;
    let result: f64 = match x {
        // x == 0
        0.0 => 1.0,

        // x > 0
        _ => {
            // Series Expansion (x <= s + 1)
            if x <= s + 1.0 {
                if x <= 1.1 {
                    igamc_series(s, x, lgamma_s)?
                } else {
                    let mut sum: f64 = 1.0 / s;
                    let mut cs: f64 = 0.0;  // First-level compensation
                    let mut ccs: f64 = 0.0; // Second-level compensation
                    let mut term: f64 = sum;
                    let mut i: u64 = 1;     // Counter

                    loop {
                        term *= x / (s + i as f64);

                        // First-level compensation (Kahan-Babuška-Neumaier)
                        let mut t: f64 = sum + term;
                        let c: f64 = if sum.abs() >= term.abs() {
                            (sum - t) + term
                        } else {
                            (term - t) + sum
                        };
                        sum = t;

                        // Second-level compensation (iterative Kahan-Babuška)
                        t = cs + c;
                        let cc: f64 = if cs.abs() >= c.abs() {
                            (cs - t) + c
                        } else {
                            (c - t) + cs
                        };
                        cs = t;
                        ccs += cc;

                        let comp: f64 = sum + cs + ccs;
                        let r: f64 = x / (s + i as f64 + 1.0);
                        let tail: f64 = if r < 1.0 {
                            term.abs() * r / (1.0 - r)
                        } else {
                            INFINITY
                        };
                        if tail < EPSILON * comp.abs() {
                            break;
                        }
                        i += 1;
                    }
                    let sum_compensated: f64 = sum + cs + ccs;
                    let exponent: f64 = log_prefactor(s, x, lgamma_s);
                    1.0 - sum_compensated * exponent.exp()
                }

            } else {
                // Continued Fraction (Lentz's Algorithm) for the upper incomplete gamma (x > s + 1)
                let mut b: f64 = x + 1.0 - s;
                let mut c: f64 = 1.0 / MIN_POSITIVE;
                let mut d: f64 = 1.0 / b;
                let mut h: f64 = d;
                let mut i: u64 = 1; // Counter

                loop {
                    let an: f64 = i as f64 * (s - i as f64);
                    b += 2.0;
                    d = an * d + b;
                    if d.abs() < MIN_POSITIVE {
                        d = MIN_POSITIVE;
                    }
                    c = b + an / c;
                    if c.abs() < MIN_POSITIVE {
                        c = MIN_POSITIVE;
                    }
                    d = 1.0 / d;
                    let delta: f64 = d * c;
                    h *= delta;
                    if (1.0 - delta).abs() < EPSILON * delta.abs().max(1.0) {
                        break;
                    }
                    i += 1;
                }

                // Calculate upper incomplete gamma
                let exponent: f64 = log_prefactor(s, x, lgamma_s);
                let upper: f64 = h * exponent.exp();

                // Value of the upper incomplete gamma
                upper
            }
        }
    };

    // Output(s)
    if regularized {
        return Ok(result);
    } else {
        if result <= 0.0 {
            return Ok(0.0);
        } else {
            return Ok((result.ln() + lgamma_s).exp());
        }
    }
}

// PYTHON
//-----------------------------------------------------------------------------#
/// # gammaincc
/// Calculates the value of the (non-)regularized upper incomplete gamma function, which is a generalization of
/// the Gamma function.
///
/// ## Mathematical Definition
/// The function `gammaincc(s, x)` is defined as:
/// 
/// ![gammaincc(s, x, False)](https://latex.codecogs.com/svg.image?\text{gammaincc}(s,x,\text{False})=\int_x^{\infty}t^{s-1}e^{-t}\,dt)
/// 
/// ![gammaincc(s, x, True)](https://latex.codecogs.com/svg.image?\text{gammaincc}(s,x,\text{True})=\frac{1}{\Gamma(a)}\times\int_x^{\infty}t^{s-1}e^{-t}\,dt)
///
/// ## Arguments
/// * `s` — Input value of type `f64`.
/// * `x` — Input value of type `f64`.
/// * `regularized` - Input value of type `bool` (default: True).
/// 
/// ## Returns
/// By default, it returns the value of the regularized upper incomplete Gamma function given the parameters `s` and `x` as a `f64`.
/// If `regularized = False`, it returns the value of the non-regularized upper incomplete Gamma function given the parameters `s` and `x` as a `f64`.
///
/// ## Examples
/// ```
/// >>> from rustylab import special as sp
/// 
/// >>> sp.gammaincc(0.1, 0.5)
/// 0.05859755410986643
///
/// >>> sp.gammaincc(5, 1000)
/// 0.0
///
/// >>> sp.gammaincc(1.5, 2.5)
/// 0.1717971442967342
/// ```
/// 
/// ## References
/// * [Incomplete Gamma Function](https://en.wikipedia.org/wiki/Incomplete_gamma_function)
/// * [Digital Library of Mathematical Functions](https://dlmf.nist.gov/8.2)
/// * [Digital Library of Mathematical Functions](https://dlmf.nist.gov/8.7)
/// * [Series Expansion](https://en.wikipedia.org/wiki/Series_expansion)
/// * [Improved Kahan–Babuška algorithm](https://en.wikipedia.org/wiki/Kahan_summation_algorithm#Precision)
/// * [Stirling's approximation](https://en.wikipedia.org/wiki/Stirling%27s_approximation)
/// * [Continued Fraction](https://en.wikipedia.org/wiki/Continued_fraction)
/// * [Lentz's algorithm](https://en.wikipedia.org/wiki/Lentz%27s_algorithm)
#[pyfunction(name = "gammaincc")]
#[pyo3(signature = (s, x, regularized = true))]
pub fn gammaincc_py(s: f64, x: f64, regularized: bool) -> PMFResult<f64> {
    gammaincc(s, x, regularized)
}