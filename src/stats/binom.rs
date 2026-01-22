use pyo3::prelude::*;

// Crates
use crate::utils::factorial;

// Error Handling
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

// Functions
/// Computes the Probability Mass Function (PMF) of the Binomial distribution.
///
/// The Binomial PMF gives the probability of observing exactly `k` successes in `n`
/// independent Bernoulli trials, each with success probability `p`.
///
/// # Mathematical Definition
/// The PMF is defined as:
///
/// \[
/// \text{PMF}_B(k; n, p) = \binom{n}{k} p^k (1 - p)^{n - k}
/// \]
///
/// Where:
/// - \(\binom{n}{k}\) is the binomial coefficient: \(\frac{n!}{k!(n - k)!}\)
/// - \(k\) is the number of successes
/// - \(n\) is the number of trials
/// - \(p\) is the probability of success in each trial
///
/// # Arguments
/// * `k` - The number of successes. Must be in the range `[0, n]`.
/// * `n` - The total number of independent trials (must be non-negative).
/// * `p` - Probability of success in a single trial. Must be in the interval `[0, 1]`.
///
/// # Returns
/// The probability of observing exactly `k` successes in `n` trials.
///
/// # Examples
/// ```
/// let pmf = pmf(3, 20, 0.1);
/// assert!((pmf - 0.19011987137619907).abs() < 1e-10);
///
/// let pmf = pmf(0, 20, 0.0);
/// assert_eq!(pmf, 1.0);
///
/// let pmf = pmf(3, 5, 0.5);
/// assert!((pmf - 0.3125).abs() < 1e-10);
/// ```
///
/// # References
/// [Wikipedia: Binomial Distribution](https://en.wikipedia.org/wiki/Binomial_distribution)
#[pyfunction]
#[allow(dead_code)]
fn pmf(k: u128, n: u128, p: f64) -> PyResult<f64> {
    // Input(s)
    if p < 0.0 || p > 1.0 {
        let msg: &str = "Parameter 'p' must be within the interval [0; 1].";
        return Err(PMFError(format!(
            "{}", msg
        )).into());
    }

    if k > n {
        return Err(PMFError("'k' must be less than or equal to 'n'.".to_string()).into());
    }
    if k > i32::MAX as u128 || (n - k) > i32::MAX as u128 {
        return Err(PMFError(format!(
            "'k' or ('n' - 'k') is too large (maximum allowed is {}).",
            i32::MAX
        )).into());
    }

    // Engine
    let num: f64 = factorial(n) as f64 * p.powi(k as i32) * (1.0 - p).powi((n - k) as i32);
    let den: f64 = factorial(k) as f64 * factorial(n - k) as f64;

    // Output
    Ok(num / den)
}

#[pyfunction]
#[allow(dead_code)]
fn cdf(k: u128, n: u128, p: f64) -> PyResult<f64> {
    // Input(s)
    // Controls here...

    // Engine
    let mut result = 0.0;
    for i in 0u128..=k {
        result += pmf(i, n, p)?;
    }

    // Output
    Ok(result)
}

pub fn init(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(pmf, m)?)?;
    m.add_function(wrap_pyfunction!(cdf, m)?)?;
    Ok(())
}
