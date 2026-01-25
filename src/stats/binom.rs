use pyo3::prelude::*;

//-----------------------------------------------------------------------------#
// ---- CRATES
//-----------------------------------------------------------------------------#
use crate::special::factorial;
use crate::special::lgamma;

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
// ---- FUNCTIONS
//-----------------------------------------------------------------------------#
/// Computes the Probability Mass Function (PMF) of the Binomial distribution.
///
/// The Binomial PMF gives the probability of observing exactly `k` successes in `n`
/// independent Bernoulli trials, each with success probability `p`.
///
/// # Mathematical Definition
/// ```
/// PMF_B(k; n, p) = C(n, k) * p^k * (1 - p)^(n - k)
/// ```
///
/// Where:
/// - `C(n, k)` is the binomial coefficient (number of ways to choose `k` successes from `n` trials)
/// - `k` is the number of successes
/// - `n` is the total number of trials
/// - `p` is the probability of success for each trial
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
/// from rustylab import stats
/// 
/// stats.binom.pmf(3, 20, 0.1)
/// 0.190119871376199
///
/// stats.binom.pmf(0, 20, 0)
/// 1.0
///
/// stats.binom.pmf(300, 500, 0.5)
/// 1.544255011223486e-06
/// ```
///
/// # References
/// [Binomial Distribution](https://en.wikipedia.org/wiki/Binomial_distribution)
#[pyfunction]
#[allow(dead_code)]
fn pmf(k: u128, n: u128, p: f64) -> PyResult<f64> {
    // Input(s)
    if p < 0.0 || p > 1.0 {
        let msg: &str = "Parameter 'p' must be within the interval [0; 1].";
        return Err(PMFError(format!("{}", msg)).into());
    }

    if k > n {
        let msg: &str = "'k' must be less than or equal to 'n'.";
        return Err(PMFError(format!("{}", msg)).into());
    }

    // Engine
    if p == 0.0 {
        return Ok(if k == 0 { 1.0 } else { 0.0 });
    }

    if p == 1.0 {
        return Ok(if k == n { 1.0 } else { 0.0 });
    }

    let result: f64;
    if k > 170 || n > 170 {
        let log_comb: f64 = lgamma((n + 1) as f64)? - lgamma((k + 1) as f64)? - lgamma((n - k + 1) as f64)?;
        let log_pmf: f64 = log_comb + (k as f64) * p.ln() + ((n - k) as f64) * (1.0 - p).ln();
        result = log_pmf.exp();
    } else {
        let num: f64 = factorial(n as f64)? * p.powi(k as i32) * (1.0 - p).powi((n - k) as i32);
        let den: f64 = factorial(k as f64)? * factorial((n - k) as f64)?;
        result = num / den;
    }

    // Output
    return Ok(result);
}

//-----------------------------------------------------------------------------#
// ---- PYTHON INTEGRATION
//-----------------------------------------------------------------------------#
#[pyfunction]
#[allow(dead_code)]
fn cdf(k: i32, n: i32, p: f64) -> PyResult<f64> {
    // Input(s)
    // Controls here...

    // Engine
    let mut result = 0.0;
    for i in 0i32..=k {
        //result += pmf(i, n, p)?;
    }

    // Output
    Ok(result)
}

pub fn init(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(pmf, m)?)?;
    m.add_function(wrap_pyfunction!(cdf, m)?)?;
    Ok(())
}
