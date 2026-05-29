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
use rayon::prelude::*;
use fastrand::Rng;
use crate::constants::CHUNK_SIZE;
use crate::stats::gamma::rvs_rust as gamma_rvs_func;
use crate::stats::norm::ziggurat_normal;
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
