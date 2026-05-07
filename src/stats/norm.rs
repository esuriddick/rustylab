//-----------------------------------------------------------------------------#
// ---- CRATES (PYTHON)
//-----------------------------------------------------------------------------#
use pyo3::prelude::*;
use crate::pyerr::{PMFError, PMFResult};

//-----------------------------------------------------------------------------#
// ---- CRATES (RUST)
//-----------------------------------------------------------------------------#
use core::f64::{INFINITY, NEG_INFINITY, EPSILON, MIN_POSITIVE};
use core::f64::consts::PI;
use fastrand::Rng;
use crate::constants::{ONE_OVER_SQRT_2, ONE_OVER_SQRT_2PI};
use crate::utils::{smart_round, chs_two_sum, chs_two_prod};
use crate::special::erfc::erfc;

//-----------------------------------------------------------------------------#
// ---- NORMAL DISTRIBUTION
//-----------------------------------------------------------------------------#

// RUST
//-----------------------------------------------------------------------------#
pub fn rvs(loc: f64, scale: f64, size: usize, random_state: Option<u64>) -> PMFResult<Vec<f64>> {
    // Input(s)
    if !(loc.is_finite()) {
        return Err(PMFError::value("Parameter 'loc' must be a finite value."));
    }

    if scale < 0.0 || !(scale.is_finite()) {
        return Err(PMFError::value("Parameter 'scale' must be ≥ 0 and finite."));
    }

    // Engine
    let mut rng: Rng = Rng::new();
    if let Some(seed) = random_state {
        rng.seed(seed);
    }

    let mut result: Vec<f64> = Vec::with_capacity(size);

    // Edge Cases
    if scale == 0.0 {
        result.extend((0..size).map(|_| loc));
    }
    
    // Normal
    else {
        result.extend((0..size).map(|_| {
          // Guard u1 away from 0.0 to avoid ln(0.0)
          let u1: f64 = rng.f64().max(MIN_POSITIVE);
          let u2: f64 = rng.f64();

          loc + scale * (-2.0 * u1.ln()).sqrt() * (2.0 * PI * u2).cos()
        }));
    }
    
    // Output(s)
    return Ok(result);
}

pub fn pdf(x: f64, loc: f64, scale: f64) -> PMFResult<f64> {
    // Input(s)
    if !(x.is_finite()) {
        return Err(PMFError::value("Parameter 'x' must be a finite value."));
    }

    if !(loc.is_finite()) {
        return Err(PMFError::value("Parameter 'loc' must be a finite value."));
    }

    if scale <= 0.0 || scale.is_nan() {
        return Err(PMFError::value("Parameter 'scale' must be > 0 and not missing."));
    }

    // Engine
    let z: f64 = if scale == INFINITY {
        0.0
    } else {
        (x - loc) / scale
    };
    let exponent: f64 = -0.5 * z * z;

    // Safeguard: true mathematical result is smaller than the smallest representable positive f64, so it underflows to zero
    let result: f64 = if exponent < MIN_POSITIVE.ln() {
      0.0
    } else {
      (ONE_OVER_SQRT_2PI / scale) * exponent.exp()
    };
    
    // Output(s)
    return Ok(smart_round(result));
}

pub fn cdf(x: f64, loc: f64, scale: f64) -> PMFResult<f64> {
    // Input(s)
    if !(x.is_finite()) {
        return Err(PMFError::value("Parameter 'x' must be a finite value."));
    }

    if !(loc.is_finite()) {
        return Err(PMFError::value("Parameter 'loc' must be a finite value."));
    }

    if scale <= 0.0 || scale.is_nan() {
        return Err(PMFError::value("Parameter 'scale' must be > 0 and not missing."));
    }

    // Engine
    let z: f64 = if scale == INFINITY {
        0.0
    } else {
        (x - loc) / scale
    };
    let t: f64 = z * ONE_OVER_SQRT_2;
    let result: f64 = if z < 0.0 {
        0.5 * erfc(-t)?
    } else {
        (-0.5_f64).mul_add(erfc(t)?, 1.0)
    };
    
    // Output(s)
    return Ok(smart_round(result));
}

pub fn sf(x: f64, loc: f64, scale: f64) -> PMFResult<f64> {
    // Input(s)
    if !(x.is_finite()) {
        return Err(PMFError::value("Parameter 'x' must be a finite value."));
    }

    if !(loc.is_finite()) {
        return Err(PMFError::value("Parameter 'loc' must be a finite value."));
    }

    if scale <= 0.0 || scale.is_nan() {
        return Err(PMFError::value("Parameter 'scale' must be > 0 and not missing."));
    }

    // Engine
    let z: f64 = (x - loc) / scale;
    let t: f64 = z * ONE_OVER_SQRT_2;
    let result: f64 = if z < 0.0 {
        (-0.5_f64).mul_add(erfc(-t)?, 1.0)
    } else {
        0.5 * erfc(t)?
    };
    
    // Output(s)
    return Ok(result);
}

pub fn ppf(q: f64, loc: f64, scale: f64) -> PMFResult<f64> {
    // Input(s)
    if q < 0.0 || q > 1.0 || !(q.is_finite()) {
        return Err(PMFError::value("Parameter 'q' must be within the interval [0; 1]."));
    }

    if !(loc.is_finite()) {
        return Err(PMFError::value("Parameter 'loc' must be a finite value."));
    }

    if scale <= 0.0 || scale.is_nan() {
        return Err(PMFError::value("Parameter 'scale' must be > 0 and not missing."));
    }

    // Engine
    // Edge cases
    let mut result: f64 = 
    if q == 0.0 {
        NEG_INFINITY
    }
    else if q == 1.0 {
        INFINITY
    }

    // Peter John Acklam's rational approximation
    else {
        const A: [f64; 6] = [
            -3.969683028665376e+01,
            2.209460984245205e+02,
            -2.759285104469687e+02,
            1.383577518672690e+02,
            -3.066479806614716e+01,
            2.506628277459239e+00,
        ];
        const B: [f64; 5] = [
            -5.447609879822406e+01,
            1.615858368580409e+02,
            -1.556989798598866e+02,
            6.680131188771972e+01,
            -1.328068155288572e+01,
        ];
        const C: [f64; 6] = [
            -7.784894002430293e-03,
            -3.223964580411365e-01,
            -2.400758277161838e+00,
            -2.549732539343734e+00,
            4.374664141464968e+00,
            2.938163982698783e+00,
        ];
        const D: [f64; 4] = [
            7.784695709041462e-03,
            3.224671290700398e-01,
            2.445134137142996e+00,
            3.754408661907416e+00,
        ];
        const PLOW: f64 = 0.02425;
        const PHIGH: f64 = 0.97575;
        let p: f64;

        // Lower region
        if q < PLOW {
            p = (-2.0 * q.ln()).sqrt();

            // Compensated Horner Scheme
            let mut chs_s: f64 = C[0];
            let mut chs_c: f64 = 0.0;
            for &coeff in &C[1..] {
                let (p2, p_err) = chs_two_prod(chs_s, p);
                let (s, s_err) = chs_two_sum(p2, coeff);
                chs_s = s;
                let (c_prod, c_prod_err) = chs_two_prod(chs_c, p);
                let (c_sum, c_sum_err) = chs_two_sum(c_prod, p_err + s_err);
                chs_c = c_sum + (c_prod_err + c_sum_err);
            }
            let top: f64 = chs_s + chs_c;

            // Compensated Horner Scheme
            let mut chs_s: f64 = D[0];
            let mut chs_c: f64 = 0.0;
            for &coeff in &[D[1], D[2], D[3], 1.0] {
                let (p2, p_err) = chs_two_prod(chs_s, p);
                let (s, s_err) = chs_two_sum(p2, coeff);
                chs_s = s;
                let (c_prod, c_prod_err) = chs_two_prod(chs_c, p);
                let (c_sum, c_sum_err) = chs_two_sum(c_prod, p_err + s_err);
                chs_c = c_sum + (c_prod_err + c_sum_err);
            }
            let bot: f64 = chs_s + chs_c;

            top / bot
        }

        // Central region
        else if q <= PHIGH {
            p = q - 0.5;
            let r: f64 = p * p;

            // Compensated Horner Scheme
            let mut chs_s: f64 = A[0];
            let mut chs_c: f64 = 0.0;
            for &coeff in &A[1..] {
                let (p2, p_err) = chs_two_prod(chs_s, r);
                let (s, s_err) = chs_two_sum(p2, coeff);
                chs_s = s;
                let (c_prod, c_prod_err) = chs_two_prod(chs_c, r);
                let (c_sum, c_sum_err) = chs_two_sum(c_prod, p_err + s_err);
                chs_c = c_sum + (c_prod_err + c_sum_err);
            }
            let top: f64 = (chs_s + chs_c) * p;

            // Compensated Horner Scheme
            let mut chs_s: f64 = B[0];
            let mut chs_c: f64 = 0.0;
            for &coeff in &[B[1], B[2], B[3], B[4], 1.0] {
                let (p2, p_err) = chs_two_prod(chs_s, r);
                let (s, s_err) = chs_two_sum(p2, coeff);
                chs_s = s;
                let (c_prod, c_prod_err) = chs_two_prod(chs_c, r);
                let (c_sum, c_sum_err) = chs_two_sum(c_prod, p_err + s_err);
                chs_c = c_sum + (c_prod_err + c_sum_err);
            }
            let bot: f64 = chs_s + chs_c;

            top / bot
        }

        // Upper region
        else {
            p = (-2.0 * (1.0 - q).ln()).sqrt();

            // Compensated Horner Scheme
            let mut chs_s: f64 = C[0];
            let mut chs_c: f64 = 0.0;
            for &coeff in &C[1..] {
                let (p2, p_err) = chs_two_prod(chs_s, p);
                let (s, s_err) = chs_two_sum(p2, coeff);
                chs_s = s;
                let (c_prod, c_prod_err) = chs_two_prod(chs_c, p);
                let (c_sum, c_sum_err) = chs_two_sum(c_prod, p_err + s_err);
                chs_c = c_sum + (c_prod_err + c_sum_err);
            }
            let top: f64 = chs_s + chs_c;

            // Compensated Horner Scheme
            let mut chs_s: f64 = D[0];
            let mut chs_c: f64 = 0.0;
            for &coeff in &[D[1], D[2], D[3], 1.0] {
                let (p2, p_err) = chs_two_prod(chs_s, p);
                let (s, s_err) = chs_two_sum(p2, coeff);
                chs_s = s;
                let (c_prod, c_prod_err) = chs_two_prod(chs_c, p);
                let (c_sum, c_sum_err) = chs_two_sum(c_prod, p_err + s_err);
                chs_c = c_sum + (c_prod_err + c_sum_err);
            }
            let bot: f64 = chs_s + chs_c;

            -(top / bot)
        }
    };

    // Halley's method
    if q != 0.0 && q != 1.0 {
        for _ in 0..3 {
            let e: f64 = if result >= 0.0 {
                (-0.5_f64).mul_add(erfc(result * ONE_OVER_SQRT_2)?, 1.0 - q)
            } else {
                (0.5_f64).mul_add(erfc(-result * ONE_OVER_SQRT_2)?, -q)
            };
            let u: f64 = e * (2.0 * PI).sqrt() * (0.5 * result * result).exp();
            let denom: f64 = (0.5_f64).mul_add(result * u, 1.0);
            if denom.abs() <= EPSILON {
                break;
            }
            let delta: f64 = u / denom;
            result -= delta;
            if delta.abs() <= result.abs() * f64::EPSILON {
                break;
            }
        }
    }
   
    // Output(s)
    return Ok(smart_round(result.mul_add(scale, loc)));
}

pub fn median(loc: f64, scale: f64) -> PMFResult<f64> {
    // Input(s)
    if !(loc.is_finite()) {
        return Err(PMFError::value("Parameter 'loc' must be a finite value."));
    }

    if scale <= 0.0 || scale.is_nan() {
        return Err(PMFError::value("Parameter 'scale' must be > 0 and not missing."));
    }

    // Engine
    let result: f64 = loc;

    // Output(s)
    return Ok(smart_round(result));
}

pub fn mean(loc: f64, scale: f64) -> PMFResult<f64> {
    // Input(s)
    if !(loc.is_finite()) {
        return Err(PMFError::value("Parameter 'loc' must be a finite value."));
    }

    if scale <= 0.0 || scale.is_nan() {
        return Err(PMFError::value("Parameter 'scale' must be > 0 and not missing."));
    }

    // Engine
    let result: f64 = loc;

    // Output(s)
    return Ok(smart_round(result));
}

pub fn var(_loc: f64, scale: f64) -> PMFResult<f64> {
    // Input(s)
    if scale <= 0.0 || scale.is_nan() {
        return Err(PMFError::value("Parameter 'scale' must be > 0 and not missing."));
    }

    // Engine
    let result: f64 = scale * scale;

    // Output(s)
    return Ok(smart_round(result));
}

pub fn std(_loc: f64, scale: f64) -> PMFResult<f64> {
    // Input(s)
    if scale <= 0.0 || scale.is_nan() {
        return Err(PMFError::value("Parameter 'scale' must be > 0 and not missing."));
    }

    // Engine
    let result: f64 = scale;

    // Output(s)
    return Ok(smart_round(result));
}

pub fn interval(confidence: f64, loc: f64, scale: f64) -> PMFResult<(f64, f64)> {
    // Input(s)
    if confidence < 0.0 || confidence > 1.0 || !(confidence.is_finite()) {
        return Err(PMFError::value("Parameter 'confidence' must be within the interval [0; 1]."));
    }

    if !(loc.is_finite()) {
        return Err(PMFError::value("Parameter 'loc' must be a finite value."));
    }

    if scale <= 0.0 || scale.is_nan() {
        return Err(PMFError::value("Parameter 'scale' must be > 0 and not missing."));
    }

    // Engine
    let alpha: f64 = smart_round(1.0 - confidence);
    let lower_q: f64 = alpha / 2.0;
    let lower: f64 = ppf(lower_q, loc, scale)?;
    let upper: f64 = 2.0 * loc - lower; 
    let result: (f64, f64) = (lower, upper);
    
    // Output(s)
    return Ok(result);
}

// PYTHON
//-----------------------------------------------------------------------------#
/// # rvs
/// Generates random variates from the normal (Gaussian) distribution with mean `loc` and
/// standard deviation `scale`.
/// 
/// The normal distribution is a continuous probability distribution characterized by its
/// symmetric bell-shaped curve.
/// 
/// The returned values are sampled using the Box-Muller transform, which converts uniformly
/// distributed random numbers into normally distributed random numbers.
/// 
/// ## Arguments
/// * `loc` — Mean (μ) of the distribution (default: 0).
/// * `scale` — Standard deviation (σ) of the distribution (default: 1).
/// * `size` — Number of random variates to generate (default: 1).
/// * `random_state` — Seed for reproducible sampling (default: None).
///
/// ## Returns
/// A vector of length `size` containing independent normal random variates with mean `loc`
/// and standard deviation `scale`. If `scale` is 0, the output is a vector of `loc` values.
/// 
/// ## Examples
/// ```
/// >>> from rustylab.stats import norm
/// 
/// >>> norm.rvs(0, 1, 5, 123)
/// [-0.4695274642284387,
/// 0.618122923195912,
/// -0.48529196425858057,
/// 0.48521037438239273,
/// 1.4100121125554517]
///
/// >>> norm.rvs(-10, 1, random_state = 123)
/// [-10.469527464228438]
///
/// >>> norm.rvs(0, 2, random_state = 123)
/// [-0.9390549284568774]
/// ```
///
/// ## References
/// * [Normal Distribution](https://en.wikipedia.org/wiki/Normal_distribution)
/// * [Box-Muller Transform](https://en.wikipedia.org/wiki/Box%E2%80%93Muller_transform)
#[pyfunction(name = "rvs")]
#[pyo3(signature = (loc = 0.0, scale = 1.0, size = 1, random_state = None))]
pub fn rvs_py(loc: f64, scale: f64, size: usize, random_state: Option<u64>) -> PMFResult<Vec<f64>> {
    rvs(loc, scale, size, random_state)
}

/// # pdf
/// Computes the Probability Density Function (PDF) of the normal (Gaussian) distribution,
/// parameterized by location (`loc`) and scale (`scale`).
///
/// The normal distribution is a continuous probability distribution characterized by its
/// symmetric bell-shaped curve. The PDF gives the relative likelihood of the random variable
/// taking a specific value `x`, given the distribution's mean (`loc`) and standard deviation
/// (`scale`).
/// 
/// ## Mathematical Definition
/// For a normal distribution with mean `loc` and standard deviation `scale`, the PDF is:
///
/// ![norm.pdf(x, loc, scale)](https://latex.codecogs.com/svg.image?f%28x%7C%5Cmu%2C%5Csigma%29%3D%5Cfrac%7B1%7D%7B%5Csigma%5Csqrt%7B2%5Cpi%7D%7D%5Cexp%5Cleft%28-%5Cfrac%7B1%7D%7B2%7D%5Cleft%28%5Cfrac%7Bx-%5Cmu%7D%7B%5Csigma%7D%5Cright%29%5E2%5Cright%29)
/// 
/// ## Arguments
/// * `x` — Evaluation point of the PDF.
/// * `loc` — Mean (μ) of the distribution (default: 0).
/// * `scale` — Standard deviation (σ) of the distribution (default: 1).
/// 
/// ## Returns
/// The value of the PDF at `x` for a normal distribution with mean `loc` and standard
/// deviation `scale`.
/// 
/// ## Examples
/// ```
/// >>> from rustylab.stats import norm
///
/// >>> norm.pdf(0.0, 0.0, 1.0)
/// 0.3989422804014327
///
/// >>> norm.pdf(1.0, 0.0, 1.0)
/// 0.24197072451914337
///
/// >>> norm.pdf(0.0, 0.0, 0.5)
/// 0.7978845608028654
/// ```
/// 
/// ## References
/// * [Normal Distribution](https://en.wikipedia.org/wiki/Normal_distribution)
#[pyfunction(name = "pdf")]
#[pyo3(signature = (x, loc = 0.0, scale = 1.0))]
pub fn pdf_py(x: f64, loc: f64, scale: f64) -> PMFResult<f64> {
    pdf(x, loc, scale)
}

/// # cdf
/// Computes the Cumulative Distribution Function (CDF) of the normal (Gaussian) distribution,
/// parameterized by location (`loc`) and scale (`scale`).
///
/// The CDF of a normal distribution gives the probability that a random variable drawn from
/// the distribution is less than or equal to a value `x`. The normal distribution is a continuous
/// probability distribution characterized by its symmetric bell-shaped curve.
///
/// ## Mathematical Definition
/// For a normal distribution with mean `loc` and standard deviation `scale`, the CDF is:
///
/// ![norm.cdf(x, loc, scale)](https://latex.codecogs.com/svg.image?F%28x%7C%5Cmu%2C%5Csigma%29%3D%5Cfrac%7B1%7D%7B2%7D%5Ctext%7Berfc%7D%5Cleft%28-%5Cfrac%7Bx-%5Cmu%7D%7B%5Csigma%5Csqrt%7B2%7D%7D%5Cright%29)
///
/// Where `erfc` is the complementary error function.
///
/// ## Arguments
/// * `x` — Evaluation point of the CDF.
/// * `loc` — Mean (μ) of the distribution (default: 0).
/// * `scale` — Standard deviation (σ) of the distribution (default: 1).
///
/// ## Returns
/// The value of the CDF at `x` for a normal distribution with mean `loc` and standard
/// deviation `scale`.
///
/// ## Examples
/// ```
/// >>> from rustylab.stats import norm
///
/// >>> norm.cdf(0)
/// 0.5
/// 
/// >>> norm.cdf(1)
/// 0.8413447460685429
/// 
/// >>> norm.cdf(0, 0, 0.5)
/// 0.5
/// ```
///
/// ## References
/// * [Normal Distribution](https://en.wikipedia.org/wiki/Normal_distribution)
/// * [Error Function](https://en.wikipedia.org/wiki/Error_function)
#[pyfunction(name = "cdf")]
#[pyo3(signature = (x, loc = 0.0, scale = 1.0))]
pub fn cdf_py(x: f64, loc: f64, scale: f64) -> PMFResult<f64> {
    cdf(x, loc, scale)
}

/// # sf
/// Computes the Survival Function (SF) of the normal (Gaussian) distribution,
/// parameterized by location (`loc`) and scale (`scale`).
///
/// The SF of a normal distribution gives the probability that a random variable drawn from
/// the distribution is greater than a value `x`. The normal distribution is a continuous
/// probability distribution characterized by its symmetric bell-shaped curve.
///
/// ## Mathematical Definition
/// For a normal distribution with mean `loc` and standard deviation `scale`, the SF is:
///
/// ![norm.sf(x, loc, scale)](https://latex.codecogs.com/svg.image?S%28x%7C%5Cmu%2C%5Csigma%29%3D%5Cfrac%7B1%7D%7B2%7D%5Ctext%7Berfc%7D%5Cleft%28%5Cfrac%7Bx-%5Cmu%7D%7B%5Csigma%5Csqrt%7B2%7D%7D%5Cright%29)
///
/// where `erfc` is the complementary error function.
///
/// ## Arguments
/// * `x` — Evaluation point of the SF.
/// * `loc` — Mean (μ) of the distribution (default: 0).
/// * `scale` — Standard deviation (σ) of the distribution (default: 1).
///
/// ## Returns
/// The value of the SF at `x` for a normal distribution with mean `loc` and standard
/// deviation `scale`.
///
/// ## Examples
/// ```
/// >>> from rustylab.stats import norm
///
/// >>> norm.sf(0)
/// 0.5
///
/// >>> norm.sf(1)
/// 0.15865525393145705
///
/// >>> norm.sf(0, 0, 0.5)
/// 0.5
/// ```
///
/// ## References
/// * [Normal Distribution](https://en.wikipedia.org/wiki/Normal_distribution)
/// * [Error Function](https://en.wikipedia.org/wiki/Error_function)
#[pyfunction(name = "sf")]
#[pyo3(signature = (x, loc = 0.0, scale = 1.0))]
pub fn sf_py(x: f64, loc: f64, scale: f64) -> PMFResult<f64> {
    sf(x, loc, scale)
}

/// # ppf
/// Computes the Percent Point Function (PPF), also known as the quantile function, of the
/// normal (Gaussian) distribution, parameterized by location (`loc`) and scale (`scale`).
///
/// The PPF of a normal distribution gives the value `x` such that the probability of a random
/// variable drawn from the distribution being less than or equal to `x` is `q`. The normal
/// distribution is a continuous probability distribution characterized by its symmetric bell-shaped
/// curve.
///
/// ## Mathematical Definition
/// For a normal distribution with mean `loc` and standard deviation `scale`, the PPF is:
/// 
/// ![norm.ppf(q, loc, scale)](https://latex.codecogs.com/svg.image?F%5E%7B-1%7D%28q%7C%5Cmu%2C%5Csigma%29%3D%5Cinf%5C%7Bk%5Cin%5Cmathbb%7BR%7D%3AP%28X%5Cleq%20k%29%5Cgeq%20q%5C%7D)
///
/// ## Arguments
/// * `q` — Target cumulative probability.
/// * `loc` — Mean (μ) of the distribution (default: 0).
/// * `scale` — Standard deviation (σ) of the distribution (default: 1).
///
/// ## Returns
/// The value `x` such that `P(X ≤ x) = q` for a normal distribution with mean `loc` and
/// standard deviation `scale`. Returns `-∞` when `q = 0` and `+∞` when `q = 1`.
///
/// ## Examples
/// ```
/// >>> from rustylab.stats import norm
///
/// >>> norm.ppf(0.5)
/// 0.0
///
/// >>> norm.ppf(0.8413447460685429)
/// 1.0
///
/// >>> norm.ppf(0.5, 0, 0.5)
/// 0.0
/// ```
///
/// ## References
/// * [Normal Distribution](https://en.wikipedia.org/wiki/Normal_distribution)
/// * [Quantile Function](https://en.wikipedia.org/wiki/Quantile_function)
/// * [Acklam's Approximation](https://web.archive.org/web/20151110174102/http://home.online.no/~pjacklam/notes/invnorm)
/// * [Horner's method](https://en.wikipedia.org/wiki/Horner%27s_method)
/// * [Compensated Horner Scheme](https://doi.org/10.4230/DagSemProc.05391.3)
/// * [Halley's method](https://en.wikipedia.org/wiki/Halley%27s_method)
#[pyfunction(name = "ppf")]
#[pyo3(signature = (q, loc = 0.0, scale = 1.0))]
pub fn ppf_py(q: f64, loc: f64, scale: f64) -> PMFResult<f64> {
    ppf(q, loc, scale)
}

/// # median
/// Computes the median of the normal (Gaussian) distribution,
/// parameterized by location (`loc`) and scale (`scale`).
///
/// The median of a normal distribution is equal to its mean (`loc`), as the normal
/// distribution is symmetric about its mean.
///
/// ## Mathematical Definition
/// For a normal distribution with mean `loc` and standard deviation `scale`,
/// the median is:
///
/// ![norm.median(loc, scale) = μ](https://latex.codecogs.com/svg.image?m%3D%5Cmu)
///
/// ## Arguments
/// * `loc` — Mean (μ) of the distribution (default: 0).
/// * `scale` — Standard deviation (σ) of the distribution (default: 1).
///
/// ## Returns
/// The median of the normal distribution with mean `loc` and standard deviation `scale`.
///
/// ## Examples
/// ```
/// >>> from rustylab.stats import norm
///
/// >>> norm.median(0.0, 1.0)
/// 0.0
/// 
/// >>> norm.median(2.0, 0.5)
/// 2.0
/// 
/// >>> norm.median(3.5, 1.2)
/// 3.5
/// ```
///
/// ## References
/// * [Normal Distribution](https://en.wikipedia.org/wiki/Normal_distribution)
#[pyfunction(name = "median")]
#[pyo3(signature = (loc = 0.0, scale = 1.0))]
pub fn median_py(loc: f64, scale: f64) -> PMFResult<f64> {
    median(loc, scale)
}

/// # mean
/// Computes the mean of the normal (Gaussian) distribution,
/// parameterized by location (`loc`) and scale (`scale`).
///
/// The mean of a normal distribution is equal to its location (`loc`) parameter.
///
/// ## Mathematical Definition
/// For a normal distribution with mean `loc` and standard deviation `scale`,
/// the mean is:
///
/// ![norm.mean(loc, scale)](https://latex.codecogs.com/svg.image?%5Cmathbb%7BE%7D%5BX%5D%3D%5Cmu)
///
/// ## Arguments
/// * `loc` — Mean (μ) of the distribution (default: 0).
/// * `scale` — Standard deviation (σ) of the distribution (default: 1).
///
/// ## Returns
/// The mean of the normal distribution with mean `loc` and standard deviation `scale`.
///
/// ## Examples
/// ```
/// >>> from rustylab.stats import norm
///
/// >>> norm.mean(0.0, 1.0)
/// 0.0
///
/// >>> norm.mean(2.0, 0.5)
/// 2.0
///
/// >>> norm.mean(3.5, 1.2)
/// 3.5
/// ```
///
/// ## References
/// * [Normal Distribution](https://en.wikipedia.org/wiki/Normal_distribution)
#[pyfunction(name = "mean")]
#[pyo3(signature = (loc = 0.0, scale = 1.0))]
pub fn mean_py(loc: f64, scale: f64) -> PMFResult<f64> {
    mean(loc, scale)
}

/// # var
/// Computes the variance of the normal (Gaussian) distribution,
/// parameterized by location (`loc`) and scale (`scale`).
///
/// The variance of a normal distribution is equal to the square of its scale (`scale`) parameter.
///
/// ## Mathematical Definition
/// For a normal distribution with mean `loc` and standard deviation `scale`,
/// the variance is:
///
/// ![norm.var(loc, scale)](https://latex.codecogs.com/svg.image?%5Csigma%5E2%28X%29%20%3D%20%5Csigma%5E2)
///
/// ## Arguments
/// * `loc` — Mean (μ) of the distribution (default: 0).
/// * `scale` — Standard deviation (σ) of the distribution (default: 1).
///
/// ## Returns
/// The variance of the normal distribution with mean `loc` and standard deviation `scale`.
///
/// ## Examples
/// ```
/// >>> from rustylab.stats import norm
///
/// >>> norm.var(0.0, 1.0)
/// 1.0
///
/// >>> norm.var(2.0, 0.5)
/// 0.25
///
/// >>> norm.var(3.5, 1.2)
/// 1.44
/// ```
///
/// ## References
/// * [Normal Distribution](https://en.wikipedia.org/wiki/Normal_distribution)
#[pyfunction(name = "var")]
#[pyo3(signature = (loc = 0.0, scale = 1.0))]
pub fn var_py(loc: f64, scale: f64) -> PMFResult<f64> {
    var(loc, scale)
}

/// # std
/// Computes the standard deviation of the normal (Gaussian) distribution,
/// parameterized by location (`loc`) and scale (`scale`).
///
/// The standard deviation of a normal distribution is equal to its scale (`scale`) parameter.
///
/// ## Mathematical Definition
/// For a normal distribution with mean `loc` and standard deviation `scale`,
/// the standard deviation is:
///
/// ![norm.std(loc, scale)](https://latex.codecogs.com/svg.image?%5Csigma%28X%29%20%3D%20%5Csigma)
///
/// ## Arguments
/// * `loc` — Mean (μ) of the distribution (default: 0).
/// * `scale` — Standard deviation (σ) of the distribution (default: 1).
///
/// ## Returns
/// The standard deviation of the normal distribution with mean `loc` and standard deviation `scale`.
///
/// ## Examples
/// ```
/// >>> from rustylab.stats import norm
///
/// >>> norm.std(0.0, 1.0)
/// 1.0
///
/// >>> norm.std(2.0, 0.5)
/// 0.5
///
/// >>> norm.std(3.5, 1.2)
/// 1.2
/// ```
///
/// ## References
/// * [Normal Distribution](https://en.wikipedia.org/wiki/Normal_distribution)
#[pyfunction(name = "std")]
#[pyo3(signature = (loc = 0.0, scale = 1.0))]
pub fn std_py(loc: f64, scale: f64) -> PMFResult<f64> {
    std(loc, scale)
}

/// # interval
/// Computes the confidence interval of the normal (Gaussian) distribution,
/// parameterized by location (`loc`) and scale (`scale`).
///
/// ## Mathematical Definition
/// For a normal distribution with mean `loc` and standard deviation `scale`, the central
/// confidence interval at confidence level `confidence` is:
///
/// ![normal.interval(confidence, loc, scale)](https://latex.codecogs.com/svg.image?%5BL%2CU%5D%3D%5Cleft%5B%5Ctext%7BQ%7D%5Cleft%28%5Cfrac%7B%5Calpha%7D%7B2%7D%2Cloc%2Cscale%5Cright%29%2C%5Ctext%7BQ%7D%5Cleft%281-%5Cfrac%7B%5Calpha%7D%7B2%7D%2Cloc%2Cscale%5Cright%29%5Cright%5D%2C%5Cquad%5Calpha%3D1-%5Ctext%7Bconfidence%7D)
///
/// Where `Q(q, loc, scale)` is the normal distribution quantile function (PPF).
///
/// ## Arguments
/// * `confidence` — Desired confidence level in `[0, 1]`.
/// * `loc` — Mean (μ) of the distribution (default: 0).
/// * `scale` — Standard deviation (σ) of the distribution (default: 1).
///
/// ## Returns
/// A tuple `(L, U)` representing the lower and upper bounds of the
/// central confidence interval for the normal distribution.
///
/// ## Examples
/// ```
/// >>> from rustylab.stats import norm
///
/// norm.interval(0.95, 0.0, 1.0)
/// (-1.959963984540054, 1.959963984540054)
///
/// norm.interval(0.99, 5.0, 2.0)
/// (-0.15165860709780077, 10.1516586070978)
///
/// norm.interval(0.27, 3.0, 0.5)
/// (2.827437234264764, 3.172562765735236)
/// ```
///
/// ## References
/// * [Normal Distribution](https://en.wikipedia.org/wiki/Normal_distribution)
/// * [Confidence Interval](https://en.wikipedia.org/wiki/Confidence_interval)
/// * [Quantile Function](https://en.wikipedia.org/wiki/Quantile_function)
#[pyfunction(name = "interval")]
#[pyo3(signature = (confidence, loc = 0.0, scale = 1.0))]
pub fn interval_py(confidence: f64, loc: f64, scale: f64) -> PMFResult<(f64, f64)> {
    interval(confidence, loc, scale)
}

//-----------------------------------------------------------------------------#
// ---- REGISTER FUNCTION(S)
//-----------------------------------------------------------------------------#
pub fn register_py(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(rvs_py, m)?)?;
    m.add_function(wrap_pyfunction!(pdf_py, m)?)?;
    m.add_function(wrap_pyfunction!(cdf_py, m)?)?;
    m.add_function(wrap_pyfunction!(sf_py, m)?)?;
    m.add_function(wrap_pyfunction!(ppf_py, m)?)?;
    m.add_function(wrap_pyfunction!(median_py, m)?)?;
    m.add_function(wrap_pyfunction!(mean_py, m)?)?;
    m.add_function(wrap_pyfunction!(var_py, m)?)?;
    m.add_function(wrap_pyfunction!(std_py, m)?)?;
    m.add_function(wrap_pyfunction!(interval_py, m)?)?;
    Ok(())
}
