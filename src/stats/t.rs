//-----------------------------------------------------------------------------#
// ---- CRATES (PYTHON)
//-----------------------------------------------------------------------------#
use pyo3::prelude::*;
use pyo3::Python;
use numpy::{IntoPyArray, PyArray1};
use crate::pyerr::{PMFError, PMFResult};

//-----------------------------------------------------------------------------#
// ---- CRATES (RUST)
//-----------------------------------------------------------------------------#
use core::f64::{INFINITY, NEG_INFINITY, EPSILON};
use core::f64::consts::FRAC_PI_2;
use rayon::prelude::*;
use fastrand::Rng;
use crate::constants::CHUNK_SIZE;
use crate::optimize::newton::newton;
use crate::special::betainc::betainc;
use crate::special::betaincc::betaincc;
use crate::special::lbeta::lbeta;
use crate::stats::gamma::rvs_rust as gamma_rvs_func;
use crate::stats::norm::{ziggurat_normal, ppf as norm_ppf_func};
use crate::utils::{splitmix64, two_sum, two_prod};

//-----------------------------------------------------------------------------#
// ---- STUDENT'S T DISTRIBUTION
//-----------------------------------------------------------------------------#

// RUST
//-----------------------------------------------------------------------------#
pub fn rvs<'py>(py: Python<'py>, df: f64, loc: f64, scale: f64, size: usize, random_state: Option<u64>) -> PMFResult<Bound<'py, PyArray1<f64>>> {
    // Input(s)
    if df <= 0.0 || !(df.is_finite()) {
        return Err(PMFError::value("Parameter 'df' must be > 0 and finite."));
    }

    if !(loc.is_finite()) {
        return Err(PMFError::value("Parameter 'loc' must be a finite value."));
    }

    if scale < 0.0 || !(scale.is_finite()) {
        return Err(PMFError::value("Parameter 'scale' must be ≥ 0 and finite."));
    }

    if size <= 0 {
        return Err(PMFError::value("Parameter 'size' must be greater than 0."));
    }

    // Engine
    let mut result: Vec<f64>;

    // Edge Cases
    if scale == 0.0 {
        result = vec![loc; size];
    }
    
    // Normal
    else {
        let base_seed: u64 = random_state.unwrap_or_else(|| fastrand::u64(..));
        result = vec![0.0; size];
        result
            .par_chunks_mut(CHUNK_SIZE)
            .enumerate()
            .for_each(|(chunk_idx, chunk)| {
                let seed: u64 = splitmix64(base_seed.wrapping_add(chunk_idx as u64));
                let mut rng: Rng = Rng::with_seed(seed);
                let half_df: f64 = df / 2.0;
                for val in chunk.iter_mut() {
                    *val = {
                        // Z ~ N(0, 1)
                        let z: f64 = ziggurat_normal(&mut rng);

                        // V ~ 2 * Chi-squared(df) = 2 * Gamma(df/2, scale = 1)
                        let gamma_standard: f64 = gamma_rvs_func(half_df, 0.0, 1.0, 1, Some(rng.get_seed())).unwrap()[0];
                        let v: f64 = 2.0 * gamma_standard;

                        // T = Z / sqrt(V / df)
                        let t: f64 = z / (v / df).sqrt();
                        scale.mul_add(t, loc)
                    };
                }
            });
    }

    // Output(s)
    return Ok(result.into_pyarray(py));
}

pub fn pdf(x: f64, df: f64, loc: f64, scale: f64) -> PMFResult<f64> {
    // Input(s)
    if !(x.is_finite()) {
        return Err(PMFError::value("Parameter 'x' must be a finite value."));
    }

    if df <= 0.0 || !(df.is_finite()) {
        return Err(PMFError::value("Parameter 'df' must be > 0 and finite."));
    }

    if !(loc.is_finite()) {
        return Err(PMFError::value("Parameter 'loc' must be a finite value."));
    }

    if scale <= 0.0 || scale.is_nan() {
        return Err(PMFError::value("Parameter 'scale' must be > 0 and not missing."));
    }

    // Engine
    let result: f64 = if scale == INFINITY {
        0.0
    } else {
        let t: f64 = (x - loc) / scale;
        let log_norm: f64 = df.ln().mul_add(-0.5, -lbeta(df / 2.0, 0.5)?);
        let log_term: f64 = if t.abs() > 1e154 {
            2.0 * t.abs().ln() - df.ln()
        } else {
            (t * t / df).ln_1p()
        };
        let mult: f64 = -((df + 1.0) / 2.0) * log_term;
        (log_norm + mult).exp() / scale
    };

    // Output(s)
    return Ok(result);
}

pub fn cdf(x: f64, df: f64, loc: f64, scale: f64) -> PMFResult<f64> {
    // Input(s)
    if !(x.is_finite()) {
        return Err(PMFError::value("Parameter 'x' must be a finite value."));
    }

    if df <= 0.0 || !(df.is_finite()) {
        return Err(PMFError::value("Parameter 'df' must be > 0 and finite."));
    }

    if !(loc.is_finite()) {
        return Err(PMFError::value("Parameter 'loc' must be a finite value."));
    }

    if scale <= 0.0 || scale.is_nan() {
        return Err(PMFError::value("Parameter 'scale' must be > 0 and not missing."));
    }

    // Engine
    let result: f64 = if scale == INFINITY {
        0.0
    } else {
        let x: f64 = (x - loc) / scale;
        let t: f64 = df / (x.mul_add(x, df));
        if x == 0.0 {
            0.5
        }
        else if x > 0.0 {
            betaincc(df / 2.0, 0.5, t, true)?.mul_add(0.5, 0.5)
        } else {
            0.5 * betainc(df / 2.0, 0.5, t, true)?
        }
    };

    // Output(s)
    return Ok(result);
}

pub fn sf(x: f64, df: f64, loc: f64, scale: f64) -> PMFResult<f64> {
    // Input(s)
    if !(x.is_finite()) {
        return Err(PMFError::value("Parameter 'x' must be a finite value."));
    }

    if df <= 0.0 || !(df.is_finite()) {
        return Err(PMFError::value("Parameter 'df' must be > 0 and finite."));
    }

    if !(loc.is_finite()) {
        return Err(PMFError::value("Parameter 'loc' must be a finite value."));
    }

    if scale <= 0.0 || scale.is_nan() {
        return Err(PMFError::value("Parameter 'scale' must be > 0 and not missing."));
    }

    // Engine
    let result: f64 = if scale == INFINITY {
        0.0
    } else {
        let x: f64 = (x - loc) / scale;
        let t: f64 = df / (x.mul_add(x, df));
        if x == 0.0 {
            0.5
        }
        else if x > 0.0 {
            0.5 * betainc(df / 2.0, 0.5, t, true)?
        } else {
            betaincc(df / 2.0, 0.5, t, true)?.mul_add(0.5, 0.5)
        }
    };

    // Output(s)
    return Ok(result);
}

pub fn ppf(q: f64, df: f64, loc: f64, scale: f64) -> PMFResult<f64> {
    // Input(s)
    if q < 0.0 || q > 1.0 || !(q.is_finite()) {
        return Err(PMFError::value("Parameter 'q' must be within the interval [0; 1]."));
    }

    if df <= 0.0 || !(df.is_finite()) {
        return Err(PMFError::value("Parameter 'df' must be > 0 and finite."));
    }

    if !(loc.is_finite()) {
        return Err(PMFError::value("Parameter 'loc' must be a finite value."));
    }

    if scale <= 0.0 || scale.is_nan() {
        return Err(PMFError::value("Parameter 'scale' must be > 0 and not missing."));
    }

    // Engine
    let result: f64;

    // Edge cases
    if q == 0.5 {
        result = loc;
    }
    else if q == 0.0 {
        result = NEG_INFINITY;
    }
    else if q == 1.0 {
        result = INFINITY;
    }
    else if scale == INFINITY {
        if q > 0.5 {
            result = INFINITY;
        } else {
            result = -INFINITY;
        }
    }

    else {
        let args: (f64, f64, f64, f64) = (df, loc, scale, q);
        fn opt_f(x: f64, args: &(f64, f64, f64, f64)) -> f64 {
            let (df, loc, scale, q) = args;
            cdf(x, *df, *loc, *scale).unwrap() - q
        }
        fn opt_fprime(x: f64, args: &(f64, f64, f64, f64)) -> f64 {
            let (df, loc, scale, _q) = args;
            pdf(x, *df, *loc, *scale).unwrap()
        }
        fn opt_fprime2(x: f64, args: &(f64, f64, f64, f64)) -> f64 {
            let (df, loc, scale, _q) = args;
            let x_std = (x - loc) / scale;
            -pdf(x, *df, *loc, *scale).unwrap() * (df + 1.0) * x_std / ((df + x_std * x_std) * scale)
        }
    
        // df < 1: Algorithm 396 is invalid in this region
        if df < 1.0 {        
            // Initial guess - Cornish-Fisher expansion
            let z: f64 = norm_ppf_func(q, 0.0, 1.0)?;
            let z2: f64 = z * z;
            let g1: f64 = (z2 + 1.0) * z / (4.0 * df);
            let g2: f64 = ((5.0 * z2 + 16.0) * z2 + 3.0) * z / (96.0 * df * df);
            let g3: f64 = (((3.0 * z2 + 19.0) * z2 + 17.0) * z2 - 15.0) * z / (384.0 * df * df * df);
            let g4: f64 = ((((79.0 * z2 + 776.0) * z2 + 1482.0) * z2 - 1920.0) * z2 - 945.0) * z / (92160.0 * df * df * df * df);
            let x0: f64 = (z + g1 + g2 + g3 + g4) * scale + loc;
            
            // Halley's Method
            result = newton(
                opt_f,
                x0,
                Some(opt_fprime),
                args,
                1e-12,
                100,
                Some(opt_fprime2),
                None,
                1e-8,
                false
            )?;
        }

        // Algorithm 396
        else {
            // Convert lower-tail probability q to the two-tail probability p
            // expected by Algorithm 396, and track the sign separately.
            let p: f64 = if q <= 0.5 { 2.0 * q } else { 2.0 * (1.0 - q) };
            let sign: f64 = if q < 0.5 { -1.0 } else { 1.0 };

            // Exact result for df = 2: t^2 = 2/(p*(2-p)) - 2
            if (df - 2.0).abs() < EPSILON {
                // Initial guess
                let x0: f64 = (sign * scale).mul_add((2.0 / (p * (2.0 - p)) - 2.0).sqrt(), loc);

                // Halley's Method
                result = newton(
                    opt_f,
                    x0,
                    Some(opt_fprime),
                    args,
                    1e-12,
                    100,
                    Some(opt_fprime2),
                    None,
                    1e-8,
                    false
                )?;
            }

            // Exact result for df = 1: t = cos(p*π/2) / sin(p*π/2) = cot(p*π/2)
            else if (df - 1.0).abs() < EPSILON {
                // Initial guess
                let angle: f64 = p * FRAC_PI_2;
                let x0: f64 = (sign * scale).mul_add(angle.cos() / angle.sin(), loc);

                // Halley's Method
                result = newton(
                    opt_f,
                    x0,
                    Some(opt_fprime),
                    args,
                    1e-12,
                    100,
                    Some(opt_fprime2),
                    None,
                    1e-8,
                    false
                )?;
            }

            // General case: asymptotic and series methods
            else {
                let a: f64 = 1.0 / (df - 0.5);
                let b: f64 = 48.0 / (a * a);
                let c: f64 = ((20700.0 * a / b - 98.0) * a - 16.0) * a + 96.36;
                let d: f64 = ((94.5 / (b + c) - 3.0) / b + 1.0) * (a * FRAC_PI_2).sqrt() * df;
                let x_init: f64 = d * p;
                let y_init: f64 = (x_init).powf(2.0 / df);

                let y: f64 = if (df < 2.1 && p > 0.5) || y_init > 0.05 + a {
                    // Asymptotic inverse expansion (Cornish-Fisher)
                    let x: f64 = norm_ppf_func(p / 2.0, 0.0, 1.0)?;
                    let x2: f64 = x * x;
                    let mut c_adj: f64 = c;
                    if df < 5.0 {
                        c_adj += 0.3 * (df - 4.5) * (x + 0.6);
                    }

                    // Compensated Horner Scheme
                    let mut chs_s: f64 = 0.05 * d;
                    let mut chs_c: f64 = 0.0;
                    for &coeff in &[-5.0, -7.0, -2.0, b + c_adj] {
                        let (p2, p_err) = two_prod(chs_s, x);
                        let (s, s_err) = two_sum(p2, coeff);
                        chs_s = s;
                        let (c_prod, c_prod_err) = two_prod(chs_c, x);
                        let (c_sum,  c_sum_err)  = two_sum(c_prod, p_err + s_err);
                        chs_c = c_sum + (c_prod_err + c_sum_err);
                    }
                    c_adj = chs_s + chs_c;

                    // Compensated Horner Scheme
                    let mut chs_s: f64 = 0.4;
                    let mut chs_c: f64 = 0.0;
                    for &coeff in &[6.3, 36.0, 94.5] {
                        let (p2, p_err) = two_prod(chs_s, x2);
                        let (s, s_err) = two_sum(p2, coeff);
                        chs_s = s;
                        let (c_prod, c_prod_err) = two_prod(chs_c, x2);
                        let (c_sum,  c_sum_err)  = two_sum(c_prod, p_err + s_err);
                        chs_c = c_sum + (c_prod_err + c_sum_err);
                    }
                    let num: f64 = chs_s + chs_c;
                    let y_cf: f64 = (num / c_adj - x2 - 3.0) / b + 1.0;
                    let y_scaled: f64 = a * (y_cf * x).powi(2);
                    if y_scaled > 0.002 {
                        y_scaled.exp() - 1.0
                    } else {
                        0.5 * y_scaled.powi(2) + y_scaled
                    }
                } else {
                    // Series expansion for small q        
                    let y: f64 = y_init;
            
                    // Approximate allowance for higher-order terms, empirically adjusted
                    // (replaces -1.0 with -0.822 - 0.089*d as noted in the paper)
                    ((1.0
                        / (((df + 6.0) / (df * y) - 0.089 * d - 0.822) * (df + 2.0) * 3.0)
                        + 0.5 / (df + 4.0))
                        * y
                        - 1.0)
                        * (df + 1.0)
                        / (df + 2.0)
                        + 1.0 / y
                };

                // Initial guess
                let x0: f64 = scale.mul_add(sign * (df * y).sqrt(), loc);

                // Halley's method
                result = newton(
                    opt_f,
                    x0,
                    Some(opt_fprime),
                    args,
                    1e-12,
                    100,
                    Some(opt_fprime2),
                    None,
                    1e-8,
                    false
                )?;
            }
        }
    }

    // Output(s)
    return Ok(result);
}

// PYTHON
//-----------------------------------------------------------------------------#
/// # rvs
/// Generates random variates from the Student's t-distribution with degrees of freedom `df`,
/// shifted by `loc` and scaled by `scale`.
///
/// The Student's t-distribution is a continuous probability distribution that arises when
/// estimating the mean of a normally distributed population in situations where the sample
/// size is small and population standard deviation is unknown. It has heavier tails than
/// the normal distribution, meaning it is more prone to producing values that fall far
/// from its mean.
///
/// The implementation uses the relationship between the Student's t-distribution, normal
/// distribution, and gamma distribution: if Z is standard normal and G is gamma-distributed
/// with shape ν/2 and scale 2, then Z/√(G/ν) follows a t-distribution with ν degrees of freedom.
/// 
/// ## Arguments
/// * `df` — Degrees of freedom (ν) of the distribution.
/// * `loc` — Mean (μ) of the distribution (default: 0).
/// * `scale` — Standard deviation (σ) of the distribution (default: 1).
/// * `size` — Number of random variates to generate (default: 1).
/// * `random_state` — Seed for reproducible sampling (default: None).
///
/// ## Returns
/// A vector of length `size` containing independent Student's t-distributed random variates.
/// If `scale` is 0, the output is a vector of `loc` values.
/// 
/// ## Examples
/// ```
/// >>> from rustylab.stats import t
/// 
/// >>> t.rvs(10.0, 0.0, 1.0, 5, 123)
/// [1.7814432206934414,
/// 1.3666908599972822,
/// 0.6633121606376262,
/// 0.13450806578119137,
/// -1.14376342109923]
///
/// >>> t.rvs(5.0, -10.0, 1.0, 1, 123)
/// [-8.21592992286194]
///
/// >>> t.rvs(2, 0, 2, random_state = 123)
/// [2.501753066244408]
/// ```
///
/// ## References
/// * [Student's t Distribution](https://en.wikipedia.org/wiki/Student%27s_t-distribution)
#[pyfunction(name = "rvs")]
#[pyo3(signature = (df, loc = 0.0, scale = 1.0, size = 1, random_state = None))]
pub fn rvs_py<'py>(py: Python<'py>, df: f64, loc: f64, scale: f64, size: usize, random_state: Option<u64>) -> PMFResult<Bound<'py, PyArray1<f64>>> {
    rvs(py, df, loc, scale, size, random_state)
}

/// # pdf
/// Computes the Probability Density Function (PDF) of the Student's t-distribution
/// parameterized by degrees of freedom (`df`), location (`loc`), and scale (`scale`).
///
/// The Student's t-distribution is a continuous probability distribution that arises when
/// estimating the mean of a normally distributed population in situations where the sample size
/// is small and the population standard deviation is unknown. It is symmetric and bell-shaped,
/// like the normal distribution, but has heavier tails, meaning it is more prone to producing
/// values that fall far from its mean. As the degrees of freedom (`df`) increase, the t-distribution
/// approaches the normal distribution.
/// 
/// ## Mathematical Definition
/// For a Student's t-distribution with `df` degrees of freedom, location `loc`, and scale `scale`,
/// the PDF is:
///
/// ![t.pdf(x, df, loc, scale)](https://latex.codecogs.com/svg.image?f%28x%7C%5Cnu%2C%5Cmu%2C%5Csigma%29%3D%5Cfrac%7B%5CGamma%5Cleft%28%5Cfrac%7B%5Cnu%2B1%7D%7B2%7D%5Cright%29%7D%7B%5Csigma%5Csqrt%7B%5Cnu%5Cpi%7D%5CGamma%5Cleft%28%5Cfrac%7B%5Cnu%7D%7B2%7D%5Cright%29%7D%5Cleft%281%2B%5Cfrac%7B1%7D%7B%5Cnu%7D%5Cleft%28%5Cfrac%7Bx-%5Cmu%7D%7B%5Csigma%7D%5Cright%29%5E2%5Cright%29%5E%7B-%5Cfrac%7B%5Cnu%2B1%7D%7B2%7D%7D)
///
/// Where:
/// - `ν` is the degrees of freedom (`df`).
/// - `μ` is the location parameter (`loc`).
/// - `σ` is the scale parameter (`scale`).
/// - `Γ` is the gamma function.
/// 
/// ## Arguments
/// * `x` — Evaluation point of the PDF.
/// * `df` — Degrees of freedom (ν) of the distribution.
/// * `loc` — Mean (μ) of the distribution (default: 0).
/// * `scale` — Standard deviation (σ) of the distribution (default: 1).
/// 
/// ## Returns
/// The value of the PDF at `x` for a Student's t-distribution with degrees of freedom `df`,
/// location `loc`, and scale `scale`.
/// 
/// ## Examples
/// ```
/// >>> from rustylab.stats import t
///
/// >>> t.pdf(0.0, 2.0)
/// 0.3535533905932742
///
/// >>> t.pdf(0.5, 7.0, 5.0, 10.0)
/// 0.03434868995251074
///
/// >>> t.pdf(-1.0, 20.3, -2.5, 7.5)
/// 0.051451460415562485
/// ```
/// 
/// ## References
/// * [Student's t-distribution](https://en.wikipedia.org/wiki/Student's_t-distribution)
#[pyfunction(name = "pdf")]
#[pyo3(signature = (x, df, loc = 0.0, scale = 1.0))]
pub fn pdf_py(x: f64, df: f64, loc: f64, scale: f64) -> PMFResult<f64> {
    pdf(x, df, loc, scale)
}

/// # cdf
/// Computes the Cumulative Distribution Function (CDF) of the Student's t-distribution,
/// parameterized by degrees of freedom (`df`).
///
/// The CDF of the Student's t-distribution gives the probability that a random variable drawn from
/// the distribution is less than or equal to a value `x`. The Student's t-distribution is a continuous
/// probability distribution characterized by its bell-shaped curve, which is symmetric but heavier-tailed
/// than the normal distribution, especially for small degrees of freedom.
///
/// 
/// ## Mathematical Definition
/// For a Student's t-distribution with `df` degrees of freedom, location `loc`, and scale `scale`, the CDF is:
///
/// ![t.cdf(x, df, loc, scale)](https://latex.codecogs.com/svg.image?F%28x%7C%5Cnu%2C%5Cmu%2C%5Csigma%29%3D%5Cint_%7B-%5Cinfty%7D%5E%7B%5Cfrac%7Bx-%5Cmu%7D%7B%5Csigma%7D%7D%5Cfrac%7B%5CGamma%5Cleft%28%5Cfrac%7B%5Cnu%2B1%7D%7B2%7D%5Cright%29%7D%7B%5Csqrt%7B%5Cnu%5Cpi%7D%5CGamma%5Cleft%28%5Cfrac%7B%5Cnu%7D%7B2%7D%5Cright%29%7D%5Cleft%281%2B%5Cfrac%7Bt%5E%7B2%7D%7D%7B%5Cnu%7D%5Cright%29%5E%7B-%5Cfrac%7B%5Cnu%2B1%7D%7B2%7D%7Ddt)
/// 
/// Where:
/// - `ν` is the degrees of freedom (`df`).
/// - `μ` is the location parameter (`loc`).
/// - `σ` is the scale parameter (`scale`).
/// - `Γ` is the gamma function.
/// 
/// ## Arguments
/// * `x` — Evaluation point of the CDF.
/// * `df` — Degrees of freedom (ν) of the distribution.
/// * `loc` — Mean (μ) of the distribution (default: 0).
/// * `scale` — Standard deviation (σ) of the distribution (default: 1).
/// 
/// ## Returns
/// The value of the CDF at `x` for a Student's t-distribution with `df` degrees of freedom,
/// location `loc`, and scale `scale`.
/// 
/// ## Examples
/// ```
/// >>> from rustylab.stats import t
///
/// >>> t.cdf(0.0, 2.0)
/// 0.5
///
/// >>> t.cdf(0.5, 7.0, 5.0, 10.0)
/// 0.3331577611027119
///
/// >>> t.cdf(-1.0, 20.3, -2.5, 7.5)
/// 0.578264733517196
/// ```
/// 
/// ## References
/// * [Student's t-distribution](https://en.wikipedia.org/wiki/Student's_t-distribution)
/// * [Incomplete Beta Function](https://en.wikipedia.org/wiki/Beta_function#Incomplete_beta_function)
#[pyfunction(name = "cdf")]
#[pyo3(signature = (x, df, loc = 0.0, scale = 1.0))]
pub fn cdf_py(x: f64, df: f64, loc: f64, scale: f64) -> PMFResult<f64> {
    cdf(x, df, loc, scale)
}

/// # sf
/// Computes the Survival Function (SF) of the Student's t-distribution,
/// parameterized by degrees of freedom (`df`).
///
/// The Survival Function (SF) of the Student's t-distribution gives the probability that a random variable drawn from
/// the distribution is **greater than** a value `x`. The Student's t-distribution is a continuous
/// probability distribution characterized by its bell-shaped curve, which is symmetric but heavier-tailed
/// than the normal distribution, especially for small degrees of freedom.
/// 
/// ## Mathematical Definition
/// For a Student's t-distribution with `df` degrees of freedom, location `loc`, and scale `scale`, the SF is:
///
/// ![t.sf(x, df, loc, scale)](https://latex.codecogs.com/svg.image?S%28x%7C%5Cnu%2C%5Cmu%2C%5Csigma%29%3D1-F%28x%7C%5Cnu%2C%5Cmu%2C%5Csigma%29%3D%5Cint_%7B%5Cfrac%7Bx-%5Cmu%7D%7B%5Csigma%7D%7D%5E%7B%5Cinfty%7D%5Cfrac%7B%5CGamma%5Cleft%28%5Cfrac%7B%5Cnu%2B1%7D%7B2%7D%5Cright%29%7D%7B%5Csqrt%7B%5Cnu%5Cpi%7D%5CGamma%5Cleft%28%5Cfrac%7B%5Cnu%7D%7B2%7D%5Cright%29%7D%5Cleft%281%2B%5Cfrac%7Bt%5E%7B2%7D%7D%7B%5Cnu%7D%5Cright%29%5E%7B-%5Cfrac%7B%5Cnu%2B1%7D%7B2%7D%7Ddt)
/// 
/// Where:
/// - `ν` is the degrees of freedom (`df`).
/// - `μ` is the location parameter (`loc`).
/// - `σ` is the scale parameter (`scale`).
/// - `Γ` is the gamma function.
/// 
/// ## Arguments
/// * `x` — Evaluation point of the SF.
/// * `df` — Degrees of freedom (ν) of the distribution.
/// * `loc` — Mean (μ) of the distribution (default: 0).
/// * `scale` — Standard deviation (σ) of the distribution (default: 1).
/// 
/// ## Returns
/// The value of the SF at `x` for a Student's t-distribution with `df` degrees of freedom,
/// location `loc`, and scale `scale`.
/// 
/// ## Examples
/// ```
/// >>> from rustylab.stats import t
///
/// >>> t.sf(0.0, 2.0)
/// 0.5
///
/// >>> t.sf(0.5, 7.0, 5.0, 10.0)
/// 0.6668422388972881
///
/// >>> t.sf(-1.0, 20.3, -2.5, 7.5)
/// 0.421735266482804
/// ```
/// 
/// ## References
/// * [Student's t-distribution](https://en.wikipedia.org/wiki/Student's_t-distribution)
/// * [Incomplete Beta Function](https://en.wikipedia.org/wiki/Beta_function#Incomplete_beta_function)
#[pyfunction(name = "sf")]
#[pyo3(signature = (x, df, loc = 0.0, scale = 1.0))]
pub fn sf_py(x: f64, df: f64, loc: f64, scale: f64) -> PMFResult<f64> {
    sf(x, df, loc, scale)
}

/// # ppf
/// Computes the Percent Point Function (PPF), also known as the quantile function, of the
/// Student's t-distribution, parameterized by degrees of freedom (`df`), location (`loc`), and scale (`scale`).
///
/// The PPF of a Student's t-distribution gives the value `x` such that the probability of a random
/// variable drawn from the distribution being less than or equal to `x` is `q`. The Student's t-distribution
/// is a continuous probability distribution characterized by its symmetric, bell-shaped curve, which
/// has heavier tails than the normal distribution. It is commonly used in hypothesis testing and
/// confidence interval estimation when the sample size is small.
/// 
/// ## Mathematical Definition
/// For a Student's t-distribution with `df` degrees of freedom, location `loc`, and scale `scale`, the PPF is:
///
/// ![t.ppf(q, df, loc, scale)](https://latex.codecogs.com/svg.image?F%5E%7B-1%7D%28q%7C%5Cnu%2C%5Cmu%2C%5Csigma%29%3D%5Cinf%5C%7Bk%5Cin%5Cmathbb%7BR%7D%3AP%28X%5Cleq%20k%29%5Cgeq%20q%5C%7D)
/// 
/// Where:
/// - `ν` is the degrees of freedom (`df`).
/// - `μ` is the location parameter (`loc`).
/// - `σ` is the scale parameter (`scale`).
/// 
/// ## Arguments
/// * `q` — Target cumulative probability.
/// * `df` — Degrees of freedom (ν) of the distribution.
/// * `loc` — Mean (μ) of the distribution (default: 0).
/// * `scale` — Standard deviation (σ) of the distribution (default: 1).
/// 
/// ## Returns
/// The value `x` such that `P(X ≤ x) = q` for a Student's t-distribution with degrees of freedom `df`,
/// location `loc`, and scale `scale`. Returns `-∞` when `q = 0` and `+∞` when `q = 1`.
/// 
/// ## Examples
/// ```
/// >>> from rustylab.stats import t
///
/// >>> t.ppf(0.5, 2.0)
/// 0.0
///
/// >>> t.ppf(0.3331577611027119, 7.0, 5.0, 10.0)
/// 0.5000000000000051
///
/// >>> t.ppf(0.578264733517196, 20.3, -2.5, 7.5)
/// -1.0000000000000353
/// ```
/// 
/// ## References
/// * [Student's t-distribution](https://en.wikipedia.org/wiki/Student's_t-distribution)
/// * [Algorithm 396: Student's t-Quantiles](https://doi.org/10.1145/355598.355600)
/// * [Cornish-Fisher expansion](https://en.wikipedia.org/wiki/Cornish%E2%80%93Fisher_expansion)
/// * [Halley's method](https://en.wikipedia.org/wiki/Halley%27s_method)
/// * [Horner's method](https://en.wikipedia.org/wiki/Horner%27s_method)
/// * [Compensated Horner Scheme](https://doi.org/10.4230/DagSemProc.05391.3)
#[pyfunction(name = "ppf")]
#[pyo3(signature = (q, df, loc = 0.0, scale = 1.0))]
pub fn ppf_py(q: f64, df: f64, loc: f64, scale: f64) -> PMFResult<f64> {
    ppf(q, df, loc, scale)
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
    // m.add_function(wrap_pyfunction!(median_py, m)?)?;
    // m.add_function(wrap_pyfunction!(mean_py, m)?)?;
    // m.add_function(wrap_pyfunction!(var_py, m)?)?;
    // m.add_function(wrap_pyfunction!(std_py, m)?)?;
    // m.add_function(wrap_pyfunction!(interval_py, m)?)?;
    Ok(())
}
