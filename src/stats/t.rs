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
use core::f64::{INFINITY, NEG_INFINITY};
use rayon::prelude::*;
use fastrand::Rng;
use crate::constants::CHUNK_SIZE;
use crate::special::betainc::betainc;
use crate::special::betaincc::betaincc;
use crate::special::lbeta::lbeta;
use crate::stats::gamma::rvs_rust as gamma_rvs_func;
use crate::stats::norm::{ziggurat_normal, ppf as norm_ppf_func};
use crate::utils::splitmix64;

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
        let x: f64 = (x - loc) / scale;
        let log_norm: f64 = df.ln().mul_add(-0.5, -lbeta(df / 2.0, 0.5)?);
        let mult: f64 = -((df + 1.0) / 2.0) * (x * x / df).ln_1p();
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
    let result: f64 =
        if q == 0.5 {
            loc
        } else if q == 0.0 {
            NEG_INFINITY
        } else if q == 1.0 {
            INFINITY
        } else if scale == INFINITY {
            if q > 0.5 {
                INFINITY
            } else {
                -INFINITY
            }
        } else {
            // Initial Guess
            let mut x: f64;
            if df > 30.0 {
                x = norm_ppf_func(q, loc, scale)?;
            } else {
                // Cornish-Fisher approximation for low df
                let z: f64 = norm_ppf_func(q, 0.0, 1.0)?;
                let z2: f64 = z * z;
                let g1: f64 = (z2 + 1.0) * z / (4.0 * df);
                let g2: f64 = ((5.0 * z2 + 16.0) * z2 + 3.0) * z / (96.0 * df * df);
                let g3: f64 = (((3.0 * z2 + 19.0) * z2 + 17.0) * z2 - 15.0) * z / (384.0 * df * df * df);
                let g4: f64 = ((((79.0 * z2 + 776.0) * z2 + 1482.0) * z2 - 1920.0) * z2 - 945.0) * z / (92160.0 * df * df * df * df);
                x = (z + g1 + g2 + g3 + g4) * scale + loc;
            }
            
            // Iterations
            let mut iters: usize = 0usize;
            let max_iter: usize = 1000;
            loop {
                // Calculate the function value and its derivative
                let f_x: f64 = cdf(x, df, loc, scale)? - q;
                let f_prime_x: f64 = pdf(x, df, loc, scale)?;

                // Check for error
                if f_prime_x == 0.0 || iters >= max_iter {
                    return Err(PMFError::convergence("Convergence was not achieved.", Some(iters), Some(x)))
                }
                iters += 1;

                // Second derivative of CDF = first derivative of PDF
                // d/dx [pdf(x)] = -pdf(x) * (df + 1) * x_std / (df + x_std^2)
                let x_std: f64 = (x - loc) / scale;
                let f_pp_x: f64 = -f_prime_x * (df + 1.0) * x_std / ((df + x_std * x_std) * scale);

                // Halley's method update
                let denom: f64 = f_prime_x - 0.5 * f_x * f_pp_x / f_prime_x;

                // Check for convergence
                let delta: f64 = f_x / denom;
                if f_x.abs() < 1e-16 || delta.abs() < 1e-13 * (1.0 + x.abs()) {
                    break x;
                }

                // Update the guess
                x = x - delta;
            }
        };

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
/// * [Cornish-Fisher expansion](https://en.wikipedia.org/wiki/Cornish%E2%80%93Fisher_expansion)
/// * [Newton–Raphson method](https://en.wikipedia.org/wiki/Newton%27s_method)
/// * [Halley's method](https://en.wikipedia.org/wiki/Halley%27s_method)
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
