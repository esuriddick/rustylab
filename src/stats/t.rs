//-----------------------------------------------------------------------------#
// ---- CRATES (PYTHON)
//-----------------------------------------------------------------------------#
use pyo3::prelude::*;
use crate::pyerr::{PMFError, PMFResult};

//-----------------------------------------------------------------------------#
// ---- CRATES (RUST)
//-----------------------------------------------------------------------------#
use fastrand::Rng;
use crate::constants::TWO_PI;

//-----------------------------------------------------------------------------#
// ---- STUDENT'S T DISTRIBUTION
//-----------------------------------------------------------------------------#

// RUST
//-----------------------------------------------------------------------------#
fn next_normal(rng: &mut Rng, spare: &mut Option<f64>) -> f64 {
    if let Some(z) = spare.take() {
        return z;
    }
    let u1: f64 = rng.f64().max(f64::MIN_POSITIVE);
    let u2: f64 = rng.f64();
    let r: f64 = (-2.0 * u1.ln()).sqrt();
    *spare = Some(r * (TWO_PI * u2).sin());
    return r * (TWO_PI * u2).cos();
}

fn marsaglia_tsang(a: f64, rng: &mut Rng, spare: &mut Option<f64>) -> f64 {
    // Setup
    let d:f64 = a - 1.0 / 3.0;
    let c: f64 = 1.0 / (9.0 * d).sqrt();
    
    // Generate random variates
    loop {
        let x: f64 = next_normal(rng, spare);
        let mut v: f64 = 1.0 + c * x;

        if v <= 0.0 {
            continue;
        }

        v = v.powi(3);
        let u: f64 = rng.f64().max(f64::MIN_POSITIVE);

        // Squeeze test
        if u < 1.0 - 0.0331 * x.powi(4) {
            return d * v;
        }
        // Log test
        if u.ln() < 0.5 * x * x + d * (1.0 - v + v.ln()) {
            return d * v;
        }
    }
}

pub fn rvs(df: f64, loc: f64, scale: f64, size: usize, random_state: Option<u64>) -> PMFResult<Vec<f64>> {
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

    // Engine
    let mut result: Vec<f64> = Vec::with_capacity(size);

    // Edge Cases
    if scale == 0.0 {
        result.extend((0..size).map(|_| loc));
    }
    
    // Normal
    else {
        let mut rng: Rng = Rng::new();
        if let Some(seed) = random_state {
            rng.seed(seed);
        }
        let mut spare: Option<f64> = None;
        let half_df: f64 = df / 2.0;

        for _ in 0..size {
            // Z ~ N(0, 1)
            let z: f64 = next_normal(&mut rng, &mut spare);

            // V ~ Chi-squared(df) = 2 * Gamma(df/2, scale = 1)
            let gamma_standard: f64 = if half_df < 1.0 {
                let boosted: f64 = marsaglia_tsang(half_df + 1.0, &mut rng, &mut spare);
                let u: f64 = rng.f64().max(f64::MIN_POSITIVE);
                boosted * u.powf(1.0 / half_df)
            } else {
                marsaglia_tsang(half_df, &mut rng, &mut spare)
            };
            let v: f64 = 2.0 * gamma_standard;

            // T = Z / sqrt(V / df)
            let t: f64 = z / (v / df).sqrt();
            result.push(loc + scale * t);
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
/// [-0.4331491554507514,
/// 0.1433878633724146,
/// 0.6605518443601118,
/// -1.4597840898610301,
/// 0.5971892276858503]
///
/// >>> t.rvs(5.0, -10.0, 1.0, 1, 123)
/// [-10.427171681631123]
///
/// >>> t.rvs(2, 0, 2, random_state = 123)
/// [-0.8629252779682074]
/// ```
///
/// ## References
/// * [Student's t Distribution](https://en.wikipedia.org/wiki/Student%27s_t-distribution)
/// * [Normal Distribution](https://en.wikipedia.org/wiki/Normal_distribution)
/// * [Box-Muller Transform](https://en.wikipedia.org/wiki/Box%E2%80%93Muller_transform)
/// * [Chi-Squared Distribution](https://en.wikipedia.org/wiki/Chi-squared_distribution)
/// * [Gamma Distribution](https://en.wikipedia.org/wiki/Gamma_distribution)
/// * [A simple method for generating gamma variables](https://doi.org/10.1145/358407.358414)
#[pyfunction(name = "rvs")]
#[pyo3(signature = (df, loc = 0.0, scale = 1.0, size = 1, random_state = None))]
pub fn rvs_py(df: f64, loc: f64, scale: f64, size: usize, random_state: Option<u64>) -> PMFResult<Vec<f64>> {
    rvs(df, loc, scale, size, random_state)
}

//-----------------------------------------------------------------------------#
// ---- REGISTER FUNCTION(S)
//-----------------------------------------------------------------------------#
pub fn register_py(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(rvs_py, m)?)?;
    // m.add_function(wrap_pyfunction!(pdf_py, m)?)?;
    // m.add_function(wrap_pyfunction!(cdf_py, m)?)?;
    // m.add_function(wrap_pyfunction!(sf_py, m)?)?;
    // m.add_function(wrap_pyfunction!(ppf_py, m)?)?;
    // m.add_function(wrap_pyfunction!(median_py, m)?)?;
    // m.add_function(wrap_pyfunction!(mean_py, m)?)?;
    // m.add_function(wrap_pyfunction!(var_py, m)?)?;
    // m.add_function(wrap_pyfunction!(std_py, m)?)?;
    // m.add_function(wrap_pyfunction!(interval_py, m)?)?;
    Ok(())
}
