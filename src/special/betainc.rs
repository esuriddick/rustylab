//-----------------------------------------------------------------------------#
// ---- CRATES (PYTHON)
//-----------------------------------------------------------------------------#
use pyo3::prelude::*;
use crate::pyerr::{PMFError, PMFResult};

//-----------------------------------------------------------------------------#
// ---- CRATES (RUST)
//-----------------------------------------------------------------------------#
use std::f64::NAN;
use std::f64::consts::SQRT_2;
use crate::special::lgamma::lgamma;
use crate::special::beta::beta;
use crate::special::erfc::erfc;

//-----------------------------------------------------------------------------#
// ---- INCOMPLETE BETA FUNCTION
//-----------------------------------------------------------------------------#

// RUST
//-----------------------------------------------------------------------------#
pub fn betainc(a: f64, b: f64, x: f64, regularized: bool) -> PMFResult<f64> {
    // Input(s)
    if a <= 0.0 {
        return Err(PMFError::value("Parameter 'a' must be > 0.0."));
    }

    if b <= 0.0 {
        return Err(PMFError::value("Parameter 'b' must be > 0.0."));
    }

    if x < 0.0 || x > 1.0 {
        return Err(PMFError::value("Parameter 'x' must be within [0; 1]"));
    }

    if !(a.is_finite() && b.is_finite() && x.is_finite()) {
        return Ok(NAN)
    }

    // Engine
    let precision: f64 = 1e-15;
    let beta_val: f64 = lgamma(a)? + lgamma(b)? - lgamma(a + b)?;

    // Symmetry: compute smaller tail to reduce cancellation
    let cx0: f64 = 1.0 - x;
    let xt : f64 = a / (a + b);
    let (aa, bb, xx, cx, swapped) = if x > xt {
        (b, a, cx0, x, true)
    } else {
        (a, b, x, cx0, false)
    };
    let ln_x: f64 = xx.ln();
    let ln_cx: f64 = cx.ln();

    let mut result: f64 = match x {
        // x == 0 or x == 1
        0.0 | 1.0 => x,

        // 0 < x < 1
        _ => {

            // Normal-approximation
            let mut a_plus_b: f64 = a + b;
            let a_over_a_plus_b: f64 = a / a_plus_b;
            let b_over_a_plus_b: f64 = b / a_plus_b;
            let beta_var: f64 = a_over_a_plus_b * b_over_a_plus_b / (a_plus_b + 1.0); // Beta variance
            let sigma: f64 = beta_var.sqrt();
            let z: f64 = (x - a_over_a_plus_b) / sigma;
            if  a_plus_b >= 2.0e4                                  // Large total shape
                && a_over_a_plus_b.min(b_over_a_plus_b) >= 1e-3    // Avoid extreme skew
                && z.abs() <= 6.0                                  // Near the center
                && sigma > 1e-12 {                                 // Avoid degeneracy
                // Normal CDF via erfc
                    let phi: f64 = 0.5 * erfc(-z / SQRT_2)?;

                    // Clamp for safety
                    phi.clamp(0.0, 1.0)
            } else {
                // Soper Reduction formula
                let mut term: f64 = 1.0;
                let mut iteration: f64 = 1.0;
                let mut value: f64 = 1.0;
                let mut ratio_x: f64 = xx / cx;
                let mut delta: f64 = bb - iteration;
                let mut n_steps: i32 = (bb + cx * a_plus_b) as i32;
                if n_steps == 0 {
                    ratio_x = xx;
                }

                loop {
                    term = term * delta * ratio_x / (aa + iteration);
                    value += term;
                    delta = term.abs();

                    if delta <= precision && delta <= precision * value {
                        value = value * ((aa * ln_x) + ((bb - 1.0) * ln_cx) - beta_val).exp() / aa;
                        break;
                    }

                    iteration += 1.0;
                    n_steps -= 1;
                    if n_steps >= 0 {
                        delta = bb - iteration;
                        if n_steps == 0 {
                            ratio_x = xx;
                        }
                    } else {
                        delta = a_plus_b;
                        a_plus_b += 1.0;
                    }
                }
                if swapped {
                    1.0 - value
                } else {
                    value
                }
            }
        }
    };

    // Regularized result or not
    if !regularized {
        result = result * beta(a, b)?;
    }

    // Output(s)
    return Ok(result);
}

// PYTHON
//-----------------------------------------------------------------------------#
/// # betainc
/// Calculates the value of the (non-)regularized incomplete beta function, which is a generalization of
/// the Beta function, using the algorithm described in *Algorithm AS 63: The Incomplete Beta Integral* by
/// Majumder and Bhattacharjee (Applied Statistics, 1973).
/// 
/// AS 63 provides a numerically stable evaluation of the incomplete beta function by:
/// 
/// * Applying a symmetry transformation to evaluate the smaller tail and reduce cancellation;
/// * Using the Soper reduction series to compute the core integral, iterating until convergence;
/// * Evaluating logarithmic forms of the beta function to avoid overflow/underflow.
///  
/// ## Mathematical Definition
/// The function `betainc(a, b, x)` is defined as:
/// 
/// ![betainc(a, b, x, False)](https://latex.codecogs.com/svg.image?\text{betainc}(a,b,x,\text{False})=B_x(a,b)=\int_{0}^{x}t^{a-1}(1-t)^{b-1}\,dt)
/// 
/// ![betainc(a, b, x, True)](https://latex.codecogs.com/svg.image?\text{betainc}(a,b,x,\text{True})=\frac{B_x(a,b)}{B(a,b)}=\frac{1}{B(a,b)}\times\int_{0}^{x}t^{a-1}(1-t)^{b-1}\,dt)
///
/// ## Arguments
/// * `a` - Input value of type `f64`.
/// * `b` - Input value of type `f64`.
/// * `x` - Input value of type `f64`.
/// * `regularized` - Input value of type `bool` (default: True).
/// 
/// ## Returns
/// By default, it returns the value of the regularized incomplete Beta function given the parameters `a`, `b` and `x` as an `f64`.
/// If `regularized = False`, it returns the value of the non-regularized incomplete Beta function given the parameters `a`, `b` and `x` as an `f64`.
///
/// ## Examples
/// ```
/// from rustylab import special as sp
/// 
/// sp.betainc(1, 20, 0.1)
/// 0.8784233454094299
///
/// sp.betainc(1.5, 5, 0.765)
/// 0.998260535091569
///
/// sp.betainc(20, 1, 0.5)
/// 9.536743164062564e-07
/// ```
/// 
/// ## References
/// * [Incomplete Beta Function](https://en.wikipedia.org/wiki/Beta_function#Incomplete_beta_function)
/// * [Digital Library of Mathematical Functions](https://dlmf.nist.gov/8.17#SS5.p1)
/// * [Algorithm AS 63: The Incomplete Beta Integral](https://doi.org/10.2307/2346797)
/// * [Fortran77 - ASA063](https://people.sc.fsu.edu/~jburkardt/f77_src/asa063/asa063.html)
/// * [MIT License](https://opensource.org/license/MIT)
/// * [The Numerical Evaluation of the Incomplete B-function](https://books.google.nl/books/about/The_numerical_evaluation_of_the_incomple.html?id=AvbuAAAAMAAJ)
#[pyfunction(name = "betainc")]
#[pyo3(signature = (a, b, x, regularized = true))]
pub fn betainc_py(a: f64, b: f64, x: f64, regularized: bool) -> PMFResult<f64> {
    betainc(a, b, x, regularized)
}