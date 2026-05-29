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
use crate::stats::norm::ziggurat_normal;
use crate::utils::splitmix64;

//-----------------------------------------------------------------------------#
// ---- GAMMA DISTRIBUTION
//-----------------------------------------------------------------------------#

// RUST
//-----------------------------------------------------------------------------#
pub fn marsaglia_tsang(a: f64, rng: &mut Rng) -> f64 {
    // Setup
    let d:f64 = a - 1.0 / 3.0;
    let c: f64 = 1.0 / (9.0 * d).sqrt();
    
    // Generate random variates
    loop {
        let x: f64 = ziggurat_normal(rng);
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

pub fn rvs<'py>(py: Python<'py>, a: f64, loc: f64, scale: f64, size: usize, random_state: Option<u64>) -> PMFResult<Bound<'py, PyArray1<f64>>> {
    // Input(s)
    if a <= 0.0 || !(a.is_finite()) {
        return Err(PMFError::value("Parameter 'a' must be > 0 and finite."));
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
        if a == 1.0 {
            result = vec![0.0_f64; size];
            result
            .par_chunks_mut(CHUNK_SIZE)
            .enumerate()
            .for_each(|(chunk_idx, chunk)| {
                let seed: u64 = splitmix64(base_seed.wrapping_add(chunk_idx as u64));
                let mut rng: Rng = Rng::with_seed(seed);
                for val in chunk.iter_mut() {
                    *val = {
                        let sample: f64 = -rng.f64().max(f64::MIN_POSITIVE).ln();
                        sample.mul_add(scale, loc)
                    }
                }
            });
        } else {
            result = vec![0.0_f64; size];
            result
            .par_chunks_mut(CHUNK_SIZE)
            .enumerate()
            .for_each(|(chunk_idx, chunk)| {
                let seed: u64 = splitmix64(base_seed.wrapping_add(chunk_idx as u64));
                let mut rng: Rng = Rng::with_seed(seed);
                for val in chunk.iter_mut() {
                    *val = {
                        let sample: f64 = if a < 1.0 {
                            let boosted: f64 = marsaglia_tsang(a + 1.0, &mut rng);
                            let u: f64 = rng.f64().max(f64::MIN_POSITIVE);
                            boosted * u.powf(1.0 / a)
                        } else {
                            marsaglia_tsang(a, &mut rng)
                        };
                        sample.mul_add(scale, loc)
                    }
                }
            });
        }
    }
    
    // Output(s)
    return Ok(result.into_pyarray(py));
}

pub fn rvs_rust(a: f64, loc: f64, scale: f64, size: usize, random_state: Option<u64>) -> PMFResult<Vec<f64>> {
    // Input(s)
    if a <= 0.0 || !(a.is_finite()) {
        return Err(PMFError::value("Parameter 'a' must be > 0 and finite."));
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
        if a == 1.0 {
            result = vec![0.0_f64; size];
            result
            .par_chunks_mut(CHUNK_SIZE)
            .enumerate()
            .for_each(|(chunk_idx, chunk)| {
                let seed: u64 = splitmix64(base_seed.wrapping_add(chunk_idx as u64));
                let mut rng: Rng = Rng::with_seed(seed);
                for val in chunk.iter_mut() {
                    *val = {
                        let sample: f64 = -rng.f64().max(f64::MIN_POSITIVE).ln();
                        sample.mul_add(scale, loc)
                    }
                }
            });
        } else {
            result = vec![0.0_f64; size];
            result
            .par_chunks_mut(CHUNK_SIZE)
            .enumerate()
            .for_each(|(chunk_idx, chunk)| {
                let seed: u64 = splitmix64(base_seed.wrapping_add(chunk_idx as u64));
                let mut rng: Rng = Rng::with_seed(seed);
                for val in chunk.iter_mut() {
                    *val = {
                        let sample: f64 = if a < 1.0 {
                            let boosted: f64 = marsaglia_tsang(a + 1.0, &mut rng);
                            let u: f64 = rng.f64().max(f64::MIN_POSITIVE);
                            boosted * u.powf(1.0 / a)
                        } else {
                            marsaglia_tsang(a, &mut rng)
                        };
                        sample.mul_add(scale, loc)
                    }
                }
            });
        }
    }
    
    // Output(s)
    return Ok(result);
}

// PYTHON
//-----------------------------------------------------------------------------#
/// # rvs
/// Generates random variates from the gamma distribution with shape parameter `a`,
/// shifted by `loc` and scaled by `scale`.
///
/// The gamma distribution is a continuous probability distribution that generalizes
/// the exponential and chi-squared distributions. It is widely used in Bayesian statistics,
/// survival analysis, and queuing theory. Gamma distributions are sometimes parameterized
/// with two variables (i.e., `α`, which is equal to `a`, and `β`, which is equal to `1 / scale`).
///
/// The returned values are sampled using the Marsaglia-Tsang algorithm, which efficiently
/// generates gamma variates by transforming normal random variables.
/// 
/// ## Arguments
/// * `a` — Shape parameter of the distribution.
/// * `loc` — Location parameter to shift the distribution (default: 0).
/// * `scale` — Scale parameter to stretch the distribution (default: 1).
/// * `size` — Number of random variates to generate (default: 1).
/// * `random_state` — Seed for reproducible sampling (default: None).
///
/// ## Returns
/// A vector of length `size` containing independent gamma random variates with shape `a`,
/// shifted by `loc` and scaled by `scale`. If `scale` is 0, the output is a vector of
/// `loc` values.
/// 
/// ## Examples
/// ```
/// >>> from rustylab.stats import gamma
/// 
/// >>> gamma.rvs(2.0, 0.0, 1.0, 5, 123).tolist()
/// [5.413095188277962,
/// 2.63790245775032,
/// 0.6304136917981381,
/// 1.8977294387504955,
/// 3.156351488722945]
///
/// >>> gamma.rvs(1.0, random_state = 123).tolist()
/// [0.9431259821128833]
///
/// >>> gamma.rvs(3.0, 0.0, 2.0, random_state = 123).tolist()
/// [14.02255661278178]
/// ```
///
/// ## References
/// * [Gamma Distribution](https://en.wikipedia.org/wiki/Gamma_distribution)
/// * [A simple method for generating gamma variables](https://doi.org/10.1145/358407.358414)
#[pyfunction(name = "rvs")]
#[pyo3(signature = (a, loc = 0.0, scale = 1.0, size = 1, random_state = None))]
pub fn rvs_py<'py>(py: Python<'py>, a: f64, loc: f64, scale: f64, size: usize, random_state: Option<u64>) -> PMFResult<Bound<'py, PyArray1<f64>>> {
    rvs(py, a, loc, scale, size, random_state)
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
