use pyo3::prelude::*;

//-----------------------------------------------------------------------------#
// ---- CRATES
//-----------------------------------------------------------------------------#
use std::f64::consts::E; // Euler number
use std::f64::consts::PI; // π number
use std::f64::MIN_POSITIVE; // Smallest safe positive f64 (to avoid divide by zero errors or underflow)
use std::f64::EPSILON; // Smallest relative increment (for convergence tests)
use crate::constants::LN_PI; // Natural logarithm of π
use crate::constants::GAMMA_DK;
use crate::constants::GAMMA_R;
use crate::constants::TWO_SQRT_E_OVER_PI;
use crate::constants::LN_2_SQRT_E_OVER_PI;
use crate::constants::LN_2PI;

//-----------------------------------------------------------------------------#
// ---- PYTHON ERROR HANDLING
//-----------------------------------------------------------------------------#
use pyo3::exceptions::PyValueError;
use std::error::Error;
use std::fmt;

#[derive(Debug)]
struct PMFError(String);

impl fmt::Display for PMFError {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        write!(f, "{}", self.0)
    }
}

impl Error for PMFError {}

impl From<PMFError> for PyErr {
    fn from(err: PMFError) -> PyErr {
        PyValueError::new_err(err.0)
    }
}

//-----------------------------------------------------------------------------#
// ---- FUNCTIONS - GAMMA
//-----------------------------------------------------------------------------#
/// # gamma
/// Computes the Gamma function (`Γ(x)`) for real-valued input `x`, with an approximate precision of 16 decimal digits.
/// The implementation is derived from "An Analysis of the Lanczos Gamma Approximation", Glendon Ralph Pugh, 2004 p. 116
///
/// ## Mathematical Definition
/// The function `gamma(x)` is defined as equal to the Gamma function:
/// 
/// ![gamma(x)](https://latex.codecogs.com/svg.image?\text{gamma}(x)=\Gamma(x)=\int_0^\infty&space;t^{x-1}e^{-t}\,dt)
///
/// ## Arguments
/// * `x` - Input value of type `f64`.
/// 
/// ## Returns
/// The Gamma function at `x` as an `f64`.
///
/// ## Examples
/// ```
/// from rustylab import special as sp
/// 
/// sp.gamma(0.2)
/// 4.5908437119988035
/// 
/// sp.gamma(20)
/// 1.2164510040883152e+17
/// 
/// sp.gamma(30)
/// 8.841761993740075e+30
/// ```
/// 
/// ## References
/// This implementation follows the structure and numerical approach used in the
/// `statrs` crate, which is licensed under the MIT License.
/// The full MIT License text is available at <https://opensource.org/license/MIT>.
#[pyfunction]
#[allow(dead_code)]
pub fn gamma(x: f64) -> PyResult<f64> {
    // Input(s)
    if x < 0.0 {
        let msg: &str = "Parameter 'x' must be >= 0.0.";
        return Err(PMFError(format!("{}", msg)).into());
    }
    
    // Engine & Output(s)
    if x < 0.5 {
        let s: f64 = GAMMA_DK
            .iter()
            .enumerate()
            .skip(1)
            .fold(GAMMA_DK[0], |s: f64, t: (usize, &f64)| s + t.1 / (t.0 as f64 - x));

        return Ok(PI
            / ((PI * x).sin()
                * s
                * TWO_SQRT_E_OVER_PI
                * ((0.5 - x + GAMMA_R) / E).powf(0.5 - x)));
    } else {
        let s: f64 = GAMMA_DK
            .iter()
            .enumerate()
            .skip(1)
            .fold(GAMMA_DK[0], |s: f64, t: (usize, &f64)| s + t.1 / (x + t.0 as f64 - 1.0));

        return Ok(s * TWO_SQRT_E_OVER_PI * ((x - 0.5 + GAMMA_R) / E).powf(x - 0.5));
    }
}

//-----------------------------------------------------------------------------#
// ---- FUNCTIONS - LGAMMA
//-----------------------------------------------------------------------------#
/// # lgamma
/// Computes the natural logarithm of the Gamma function (`ln(Γ(x))`) for real-valued input `x`, with an approximate precision of 16 decimal digits.
/// The implementation is derived from "An Analysis of the Lanczos Gamma Approximation", Glendon Ralph Pugh, 2004 p. 116
///
/// ## Mathematical Definition
/// The function `lgamma(x)` is defined as the natural logarithm of the Gamma function:
/// 
/// ![lgamma(x)](https://latex.codecogs.com/svg.image?\text{lgamma}(x)=\ln\left(\Gamma(x)\right))
///
/// ## Arguments
/// * `x` - Input value of type `f64`.
/// 
/// ## Returns
/// The natural logarithm of the Gamma function at `x` as an `f64`.
///
/// ## Examples
/// ```
/// from rustylab import special as sp
/// 
/// sp.lgamma(0.2)
/// 1.5240638224307845
/// 
/// sp.lgamma(20)
/// 39.33988418719949
/// 
/// sp.lgamma(30)
/// 71.25703896716804
/// ```
/// 
/// References
/// ----------
/// This implementation follows the structure and numerical approach used in the
/// `statrs` crate, which is licensed under the MIT License.
/// The full MIT License text is available at <https://opensource.org/license/MIT>.
#[pyfunction]
#[allow(dead_code)]
pub fn lgamma(x: f64) -> PyResult<f64> {
    // Input(s)
    if x < 0.0 {
        let msg: &str = "Parameter 'x' must be >= 0.0.";
        return Err(PMFError(format!("{}", msg)).into());
    }
    
    // Engine & Output(s)
    if x < 0.5 {
        let s: f64 = GAMMA_DK
            .iter()
            .enumerate()
            .skip(1)
            .fold(GAMMA_DK[0], |s: f64, t: (usize, &f64)| s + t.1 / (t.0 as f64 - x));

        return Ok(LN_PI
            - (PI * x).sin().ln()
            - s.ln()
            - LN_2_SQRT_E_OVER_PI
            - (0.5 - x) * ((0.5 - x + GAMMA_R) / E).ln());
    } else {
        let s: f64 = GAMMA_DK
            .iter()
            .enumerate()
            .skip(1)
            .fold(GAMMA_DK[0], |s: f64, t: (usize, &f64)| s + t.1 / (x + t.0 as f64 - 1.0));

        return Ok(s.ln()
            + LN_2_SQRT_E_OVER_PI
            + (x - 0.5) * ((x - 0.5 + GAMMA_R) / E).ln());
    }
}

//-----------------------------------------------------------------------------#
// ---- FUNCTIONS - LOWER INCOMPLETE GAMMA
//-----------------------------------------------------------------------------#
/// # gammainc
/// Calculates the value of the (non-)regularized lower incomplete gamma function, which is a generalization of
/// the Gamma function.
///
/// ## Mathematical Definition
/// The function `gammainc(s, x)` is defined as:
/// 
/// ![gammainc(s, x, False)](https://latex.codecogs.com/svg.image?\text{gammainc}(s,x,\text{False})=\int_0^st^{s-1}e^{-t}\,dt)
/// 
/// ![gammainc(s, x, True)](https://latex.codecogs.com/svg.image?\text{gammainc}(s,x,\text{True})=\frac{1}{\Gamma(a)}\times\int_0^st^{s-1}e^{-t}\,dt)
///
/// ## Arguments
/// * `s` - Input value of type `f64`.
/// * `x` - Input value of type `f64`.
/// * `regularized` - Input value of type `bool` (default: True).
/// 
/// ## Returns
/// By default, it returns the value of the regularized lower incomplete Gamma function given the parameters `s` and `x` as an `f64`.
/// If `regularized = False`, it returns the value of the non-regularized lower incomplete Gamma function given the parameters `s` and `x` as an `f64`.
///
/// ## Examples
/// ```
/// from rustylab import special as sp
/// 
/// sp.gammainc(0.1, 0.5)
/// 0.9414024458901326
///
/// sp.gammainc(5, 1000)
/// 1.0
///
/// sp.gammainc(1.5, 2.5)
/// 0.8282028557032649
/// ```
/// 
/// ## References
/// * [Incomplete Gamma Function](https://en.wikipedia.org/wiki/Incomplete_gamma_function)
/// * [Digital Library of Mathematical Functions](https://dlmf.nist.gov/8.2)
/// * [Series Expansion](https://en.wikipedia.org/wiki/Series_expansion)
/// * [Improved Kahan–Babuška algorithm](https://en.wikipedia.org/wiki/Kahan_summation_algorithm#Precision)
/// * [Stirling's approximation](https://en.wikipedia.org/wiki/Stirling%27s_approximation)
/// * [Continued Fraction](https://en.wikipedia.org/wiki/Continued_fraction)
/// * [Lentz's algorithm](https://en.wikipedia.org/wiki/Lentz%27s_algorithm)
#[pyfunction]
#[pyo3(signature = (s, x, regularized = true))]
#[allow(dead_code)]
pub fn gammainc(s: f64, x: f64, regularized: bool) -> PyResult<f64> {
    // Input(s)
    if s <= 0.0 {
        let msg: &str = "Parameter 's' must be > 0.0.";
        return Err(PMFError(format!("{}", msg)).into());
    }

    if x < 0.0 {
        let msg: &str = "Parameter 'x' must be >= 0.0.";
        return Err(PMFError(format!("{}", msg)).into());
    }

    // Engine
    let lgamma_s:f64 = lgamma(s)?;
    let mut result: f64 = match x {
        // x == 0
        0.0 => 0.0,

        // x > 0
        _ => {
            // Series Expansion (x <= s + 1) - Improved Kahan–Babuška algorithm
            if x <= s + 1.0 {
                let mut sum: f64 = 1.0 / s;
                let mut c: f64 = 0.0; // Compensation
                let mut term: f64 = sum;
                let mut i: u64 = 1; // Counter

                loop {
                    term *= x / (s + i as f64);

                    let t: f64 = sum + term;
                    if sum.abs() >= term.abs() {
                        c += (sum - t) + term;
                    } else {
                        c += (term - t) + sum;
                    }
                    sum = t;
                    if term.abs() < EPSILON * (1.0 + (sum + c).abs()) {
                        break
                    }
                    i += 1;
                }
                let sum_compensated: f64 = sum + c;
                let exponent: f64 = {

                    // For moderate sizes of s and x, direct approach is OK
                    if s < 64.0 || x < 64.0 {
                        -x + s * x.ln() - lgamma_s
                    } else {

                        // Stable when x ≈ s
                        let t: f64 = (x - s) / s;
                        let log_x_over_s: f64 = t.ln_1p();

                        // Stirling's approximation for s * ln(s) - ln(Γ(s)) (very accurate for large s)
                        let inv_s: f64 = 1.0 / s;
                        let inv_s3: f64 = inv_s * inv_s * inv_s;
                        let inv_s5: f64 = inv_s3 * inv_s * inv_s;
                        let inv_s7: f64 = inv_s5 * inv_s * inv_s;
                        let s_ln_s_minus_lgamma: f64 = s - 0.5 * (LN_2PI - s.ln()) - inv_s / 12.0 + inv_s3 / 360.0 - inv_s5 / 1260.0 + inv_s7 / 1680.0;

                        s_ln_s_minus_lgamma - x + s * log_x_over_s
                    }
                };
                sum_compensated * exponent.exp()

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
                let exponent: f64 = {

                    // For moderate sizes of s and x, direct approach is OK as lgamma_s is generally more accurate
                    if s < 64.0 || x < 64.0 {
                        -x + s * x.ln() - lgamma_s
                    } else {

                        // Stable when x ≈ s
                        let t: f64 = (x - s) / s;
                        let log_x_over_s: f64 = t.ln_1p();

                        // Stirling's approximation for s * ln(s) - ln(Γ(s)) (very accurate for large s)
                        let inv_s: f64 = 1.0 / s;
                        let inv_s3: f64 = inv_s * inv_s * inv_s;
                        let inv_s5: f64 = inv_s3 * inv_s * inv_s;
                        let inv_s7: f64 = inv_s5 * inv_s * inv_s;
                        let s_ln_s_minus_lgamma: f64 = s - 0.5 * (LN_2PI - s.ln()) - inv_s / 12.0 + inv_s3 / 360.0 - inv_s5 / 1260.0 + inv_s7 / 1680.0;

                        s_ln_s_minus_lgamma - x + s * log_x_over_s
                    }
                };
                let upper: f64 = h * exponent.exp();

                // Convert to lower incomplete gamma
                1.0 - upper
            }
        }
    };

    // Regularized result or not
    if regularized {
        result = result;
    } else {
        result *= lgamma_s.exp();
    }

    // Output(s)
    return Ok(result);
}

//-----------------------------------------------------------------------------#
// ---- FUNCTIONS - UPPER INCOMPLETE GAMMA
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
/// * `s` - Input value of type `f64`.
/// * `x` - Input value of type `f64`.
/// * `regularized` - Input value of type `bool` (default: True).
/// 
/// ## Returns
/// By default, it returns the value of the regularized upper incomplete Gamma function given the parameters `s` and `x` as an `f64`.
/// If `regularized = False`, it returns the value of the non-regularized upper incomplete Gamma function given the parameters `s` and `x` as an `f64`.
///
/// ## Examples
/// ```
/// from rustylab import special as sp
/// 
/// sp.gammaincc(0.1, 0.5)
/// 0.058597554109867445
///
/// sp.gammaincc(5, 1000)
/// 0.0
///
/// sp.gammaincc(1.5, 2.5)
/// 0.1717971442967351
/// ```
/// 
/// ## References
/// * [Incomplete Gamma Function](https://en.wikipedia.org/wiki/Incomplete_gamma_function)
/// * [Digital Library of Mathematical Functions](https://dlmf.nist.gov/8.2)
/// * [Series Expansion](https://en.wikipedia.org/wiki/Series_expansion)
/// * [Improved Kahan–Babuška algorithm](https://en.wikipedia.org/wiki/Kahan_summation_algorithm#Precision)
/// * [Stirling's approximation](https://en.wikipedia.org/wiki/Stirling%27s_approximation)
/// * [Continued Fraction](https://en.wikipedia.org/wiki/Continued_fraction)
/// * [Lentz's algorithm](https://en.wikipedia.org/wiki/Lentz%27s_algorithm)
#[pyfunction]
#[pyo3(signature = (s, x, regularized = true))]
#[allow(dead_code)]
pub fn gammaincc(s: f64, x: f64, regularized: bool) -> PyResult<f64> {
    // Input(s)
    if s <= 0.0 {
        let msg: &str = "Parameter 's' must be > 0.0.";
        return Err(PMFError(format!("{}", msg)).into());
    }

    if x < 0.0 {
        let msg: &str = "Parameter 'x' must be >= 0.0.";
        return Err(PMFError(format!("{}", msg)).into());
    }

    // Engine
    let lgamma_s:f64 = if x > s + 1.0 || !regularized {lgamma(s)?} else {std::f64::NAN};
    let mut result: f64 = match x {
        // x == 0
        0.0 => 1.0,

        // x > 0
        _ => 1.0 - gammainc(s, x, true)?
    };

    // Regularized result or not
    if regularized {
        result = result;
    } else {
        result = result * lgamma_s.exp();
    }

    // Output(s)
    return Ok(result);
}

//-----------------------------------------------------------------------------#
// ---- FUNCTIONS - BETA
//-----------------------------------------------------------------------------#
/// # beta
/// Computes the Beta function.
///
/// ## Mathematical Definition
/// The function `beta(a, b)` is defined as:
/// 
/// ![beta(a, b)](https://latex.codecogs.com/svg.image?\text{beta}(a,b)=\int_{0}^{1}t^{a-1}(1-t)^{b-1}\,dt=\frac{\Gamma(a)\Gamma(b)}{\Gamma(a&plus;b)})
///
/// ## Arguments
/// * `a` - Input value of type `f64`.
/// * `b` - Input value of type `f64`.
/// 
/// ## Returns
/// The value of the Beta function given the parameters `a` and `b` as an `f64`.
///
/// ## Examples
/// ```
/// from rustylab import special as sp
/// 
/// sp.beta(1, 20)
/// 0.04999999999999968
/// 
/// sp.beta(175, 200)
/// 7.767746671883274e-114
/// 
/// sp.beta(5, 3)
/// 0.00952380952380989
/// ```
/// 
/// ## References
/// * [Beta Function](https://en.wikipedia.org/wiki/Beta_function)
#[pyfunction]
#[allow(dead_code)]
pub fn beta(a: f64, b: f64) -> PyResult<f64> {
    // Input(s)
    if a <= 0.0 {
        let msg: &str = "Parameter 'a' must be > 0.0.";
        return Err(PMFError(format!("{}", msg)).into());
    }

    if b <= 0.0 {
        let msg: &str = "Parameter 'b' must be > 0.0.";
        return Err(PMFError(format!("{}", msg)).into());
    }

    // Engine
    let result: f64;
    let num: f64 = lgamma(a)? + lgamma(b)?;
    let den: f64 = lgamma(a + b)?;
    result = num - den;

    // Output(s)
    return Ok(result.exp());
}

//-----------------------------------------------------------------------------#
// ---- FUNCTIONS - INCOMPLETE BETA
//-----------------------------------------------------------------------------#
/// # betainc
/// Calculates the value of the (non-)regularized incomplete beta function, which is a generalization of
/// the Beta function.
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
/// 9.536743164062568e-07
/// ```
/// 
/// ## References
/// * [Incomplete Beta Function](https://en.wikipedia.org/wiki/Beta_function#Incomplete_beta_function)
/// * [Digital Library of Mathematical Functions](https://dlmf.nist.gov/8.17#SS5.p1)
/// * [Continued Fraction](https://en.wikipedia.org/wiki/Continued_fraction)
/// * [Lentz's algorithm](https://en.wikipedia.org/wiki/Lentz%27s_algorithm)
/// * [CodePlea - Article](https://codeplea.com/incomplete-beta-function-c)
/// * [CodePlea - GitHub](https://github.com/codeplea/incbeta)
/// * [CodePlea - License](https://opensource.org/license/zlib)
#[pyfunction]
#[pyo3(signature = (a, b, x, regularized = true))]
#[allow(dead_code)]
pub fn betainc(a: f64, b: f64, x: f64, regularized: bool) -> PyResult<f64> {
    // Input(s)
    if a <= 0.0 {
        let msg: &str = "Parameter 'a' must be > 0.0.";
        return Err(PMFError(format!("{}", msg)).into());
    }

    if b <= 0.0 {
        let msg: &str = "Parameter 'b' must be > 0.0.";
        return Err(PMFError(format!("{}", msg)).into());
    }

    if x < 0.0 || x > 1.0 {
        let msg: &str = "Parameter 'x' must be within [0; 1]";
        return Err(PMFError(format!("{}", msg)).into());
    }

    // Engine
    let mut result: f64 = match x {
        // x == 0 or x == 1
        0.0 | 1.0 => x,

        // 0 < x < 1
        _ => {
            // Continued Fraction
            // Special case
            if x == 0.5 && a == b {
                0.5
            }

            // Converges nicely for x < (a + 1) / (a + b + 2) and the beta is symmetrical
            else if x > (a + 1.0) / (a + b + 2.0) {
                1.0 - betainc(b, a, 1.0 - x, true)? // Use the fact that the beta is symmetrical

            // Continued Fraction
            } else {
                // Find the first part before the continued fraction
                //let lbeta_ab: f64 = lgamma(a)? + lgamma(b)? - lgamma(a + b)?;
                let lbeta_ab: f64 = {

                    // For moderate sizes of a and b, direct approach is OK as lgamma is generally more accurate
                    if a < 100.0 || b < 100.0 {
                        lgamma(a)? + lgamma(b)? - lgamma(a + b)?

                    // Stirling's approximation for ln(Γ(x)) (very accurate for large x)
                    } else {
                        let inv_a: f64 = 1.0 / a;
                        let inv_a3: f64 = inv_a * inv_a * inv_a;
                        let inv_a5: f64 = inv_a3 * inv_a * inv_a;
                        let inv_a7: f64 = inv_a5 * inv_a * inv_a;
                        let corrections_a: f64 = inv_a / 12.0 - inv_a3 / 360.0 + inv_a5 / 1260.0 - inv_a7 / 1680.0;
                        let lgamma_a: f64 = a * a.ln() - a + 0.5 * (2.0 * PI / a).ln() + corrections_a;


                        let inv_b: f64 = 1.0 / b;
                        let inv_b3: f64 = inv_b * inv_b * inv_b;
                        let inv_b5: f64 = inv_b3 * inv_b * inv_b;
                        let inv_b7: f64 = inv_b5 * inv_b * inv_b;
                        let corrections_b: f64 = inv_b / 12.0 - inv_b3 / 360.0 + inv_b5 / 1260.0 - inv_b7 / 1680.0;
                        let lgamma_b: f64 = b * b.ln() - b + 0.5 * (2.0 * PI / b).ln() + corrections_b;

                        let ab: f64 = a + b;
                        let inv_ab: f64 = 1.0 / ab;
                        let inv_ab3: f64 = inv_ab * inv_ab * inv_ab;
                        let inv_ab5: f64 = inv_ab3 * inv_ab * inv_ab;
                        let inv_ab7: f64 = inv_ab5 * inv_ab * inv_ab;
                        let corrections_ab: f64 = inv_ab / 12.0 - inv_ab3 / 360.0 + inv_ab5 / 1260.0 - inv_ab7 / 1680.0;
                        let lgamma_ab: f64 = ab * ab.ln() - ab + 0.5 * (2.0 * PI / ab).ln() + corrections_ab;

                        lgamma_a + lgamma_b - lgamma_ab
                    }
                };

                let log_front: f64 = a * x.ln() + b * (-x).ln_1p() - lbeta_ab - a.ln();
                let front: f64 = log_front.exp();

                // Lentz's Algorithm
                let mut f: f64 = 1.0;
                let mut c: f64 = 1.0;
                let mut d: f64 = 0.0;
                let mut i: u64 = 0;

                loop {
                    let m: f64 = (i / 2) as f64;

                    let numerator: f64 = {
                        if i == 0 {
                            1.0
                        } else if i % 2 == 0 { // Even term
                            (m  * (b - m) * x) / ((a + 2.0 * m - 1.0) * (a + 2.0 * m))
                        } else { // Odd term
                            -((a + m ) * (a + b + m ) * x) / ((a + 2.0 * m ) * (a + 2.0 * m + 1.0))
                        }
                    };

                    // Lentz's algorithm's iteration
                    d = 1.0 + numerator * d;
                    if d.abs() < MIN_POSITIVE {
                        d = MIN_POSITIVE;
                    };
                    d = 1.0 / d;

                    c = 1.0 + numerator / c;
                    if c.abs() < MIN_POSITIVE {
                        c = MIN_POSITIVE;
                    };

                    let delta: f64 = c * d;
                    f *= delta;

                    // Check for convergence
                    if (1.0 - delta).abs() < EPSILON * delta.abs().max(1.0) {
                        break
                    }
                    i += 1;
                }
                front * (f - 1.0)
            }
        }
    };

    // Regularized result or not
    if regularized {
        result = result;
    } else {
        result = result * beta(a, b)?;
    }

    // Output(s)
    return Ok(result);
}

//-----------------------------------------------------------------------------#
// ---- FUNCTIONS - FACTORIAL
//-----------------------------------------------------------------------------#
/// # factorial
/// Computes the factorial of value `n`.
///
/// ## Mathematical Definition
/// The function `factorial(n)` is defined as the product of all integers from 1 until `n` :
/// 
/// ![factorial(n)](https://latex.codecogs.com/svg.image?\text{factorial}(n)=n!=1\times&space;2\times\dots\times&space;n)
///
/// ## Arguments
/// * `n` - Input value of type `u64`.
/// 
/// ## Returns
/// The factorial of `n` as an `f64`.
///
/// ## Examples
/// ```
/// from rustylab import special as sp
/// 
/// int(sp.factorial(10))
/// 3628800
/// 
/// int(sp.factorial(30))
/// 265252859812191032188804700045312
///
/// int(sp.factorial(5))
/// 120
/// ```
/// 
/// ## References
/// * [Factorial](https://en.wikipedia.org/wiki/Factorial)
#[pyfunction]
#[allow(dead_code)]
pub fn factorial(n: f64) -> PyResult<f64> {
    // Input(s)
    if n < 0.0 {
        let msg: &str = "Parameter 'n' must be >= 0.0.";
        return Err(PMFError(format!("{}", msg)).into());
    }
    if n.fract() != 0.0 {
        let msg: &str = "Parameter 'n' must be an integer.";
        return Err(PMFError(format!("{}", msg)).into());
    }
    if n > 170.0 {
        let msg: &str = "Parameter 'n' must be <= 170. Otherwise, an overflow error occurs.";
        return Err(PMFError(format!("{}", msg)).into());
    }

    // Engine & Output(s)
    match n {
        // n in {0; 1}
        0.0 | 1.0 => return Ok(1.0),

        // Exact factorial
        _ => {
            let result: f64 = (2..=n as u128).map(|x: u128| x as f64).product();
            return Ok(result);
        }
    }
}

//-----------------------------------------------------------------------------#
// ---- PYTHON INTEGRATION
//-----------------------------------------------------------------------------#
#[allow(dead_code)]
pub fn init(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(gamma, m)?)?;
    m.add_function(wrap_pyfunction!(lgamma, m)?)?;
    m.add_function(wrap_pyfunction!(gammainc, m)?)?;
    m.add_function(wrap_pyfunction!(gammaincc, m)?)?;
    m.add_function(wrap_pyfunction!(beta, m)?)?;
    m.add_function(wrap_pyfunction!(betainc, m)?)?;
    m.add_function(wrap_pyfunction!(factorial, m)?)?;

    Ok(())
}
