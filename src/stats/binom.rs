//-----------------------------------------------------------------------------#
// ---- CRATES (PYTHON)
//-----------------------------------------------------------------------------#
use pyo3::prelude::*;
use crate::pyerr::{PMFError, PMFResult};

//-----------------------------------------------------------------------------#
// ---- CRATES (RUST)
//-----------------------------------------------------------------------------#
use std::f64::NAN;
use crate::special::betainc::betainc;
use crate::special::factorial::factorial;
use crate::special::lgamma::lgamma;

//-----------------------------------------------------------------------------#
// ---- PROBABILITY MASS FUNCTION
//-----------------------------------------------------------------------------#

// RUST
//-----------------------------------------------------------------------------#
fn pmf(k: u64, n: u64, p: f64, loc: i64) -> PMFResult<f64> {
    // Input(s)
    if k as i64 > loc + n as i64 {
        return Err(PMFError::value("Parameter 'k' must be ≤ 'loc + n'."));
    }
    if k < loc.abs() as u64 && loc > 0 {
        return Err(PMFError::value("Parameter 'k' must be ≥ 'loc'."));
    }

    if !(p.is_finite()) {
        return Ok(NAN)
    }
    if p < 0.0 || p > 1.0 {
        return Err(PMFError::value("Parameter 'p' must be within the interval [0; 1]."));
    }

    // Engine
    let k_shifted: i64 = k as i64 - loc;
    if p == 0.0 {
        return Ok(if k_shifted == 0 { 1.0 } else { 0.0 });
    }
    if p == 1.0 {
        return Ok(if k_shifted == n as i64 { 1.0 } else { 0.0 });
    }

    let result: f64;
    if k_shifted > 170 || n > 170 {
        let log_comb: f64 = lgamma((n + 1) as f64)? - lgamma((k_shifted + 1) as f64)? - lgamma((n as i64 - k_shifted + 1) as f64)?;
        let log_pmf: f64 = log_comb + (k_shifted as f64) * p.ln() + ((n as i64 - k_shifted) as f64) * (-p).ln_1p();
        result = log_pmf.exp();
    } else {
        let num: f64 = factorial(n as f64)? * p.powi(k_shifted as i32) * (1.0 - p).powi((n as i64 - k_shifted) as i32);
        let den: f64 = factorial(k_shifted as f64)? * factorial((n as i64 - k_shifted) as f64)?;
        result = num / den;
    }

    // Output
    return Ok(result);
}

fn cdf(k: u64, n: u64, p: f64, loc: i64) -> PMFResult<f64> {
    // Input(s)
    if k as i64 > loc + n as i64 {
        return Err(PMFError::value("Parameter 'k' must be ≤ 'loc + n'."));
    }
    if k < loc.abs() as u64 && loc > 0 {
        return Err(PMFError::value("Parameter 'k' must be ≥ 'loc'."));
    }

    if !(p.is_finite()) {
        return Ok(NAN)
    }
    if p < 0.0 || p > 1.0 {
        return Err(PMFError::value("Parameter 'p' must be within the interval [0; 1]."));
    }

    // Engine
    let k_shifted: i64 = k as i64 - loc;
    if k_shifted >= n as i64 {
        return Ok(1.0);
    }

    let result: f64;
    result = betainc((n as i64 - k_shifted) as f64, (k_shifted + 1) as f64, 1.0 - p, true)?;

    // Output
    return Ok(result);
}

// PYTHON
//-----------------------------------------------------------------------------#
/// # pmf
/// Computes the Probability Mass Function (PMF) of the Binomial distribution,
/// optionally shifted by a location parameter `loc`.
///
/// The Binomial PMF gives the probability of observing exactly `k` successes in `n`
/// independent Bernoulli trials, each with success probability `p`. The optional `loc`
/// parameter shifts the support of the distribution so that the random variable takes
/// values in `{loc, loc+1, ..., loc+n}`.
///
/// ## Mathematical Definition
/// For a Binomial(`n`, `p`) distribution with location shift `loc`, the PMF is:
/// 
/// ![binom.pmf(n, k, p, loc=0)](https://latex.codecogs.com/svg.image?P(X=k)=\binom{n}{k-loc}p^{\,k-loc}(1-p)^{\,n-(k-loc)},\quad&space;k=loc,loc&plus;1,...,loc&plus;n)
///
/// ## Arguments
/// * `k` - Number of successes.
/// * `n` - Total number of independent trials.
/// * `p` - Probability of success in a single trial.
/// * `loc` - Location shift applied to the support of the distribution (default: 0).
/// When non‑zero, the PMF is evaluated at `k - loc`.
///
/// ## Returns
/// The probability of observing exactly `k` (shifted) successes in `n` trials, given the
/// probability of success in a single trial `p`.
/// 
/// ## Examples
/// ```
/// >>> from rustylab.stats import binom
/// 
/// >>> binom.pmf(3, 20, 0.1)
/// 0.19011987137619907
///
/// >>> binom.pmf(0, 20, 0)
/// 1.0
///
/// >>> binom.pmf(300, 500, 0.5)
/// 1.544255011223486e-06
/// ```
///
/// ## References
/// * [Binomial Distribution](https://en.wikipedia.org/wiki/Binomial_distribution)
#[pyfunction(name = "pmf")]
#[pyo3(signature = (k, n, p, loc = 0))]
pub fn pmf_py(k: u64, n: u64, p: f64, loc: i64) -> PMFResult<f64> {
    pmf(k, n, p, loc)
}

/// # cdf
/// Computes the Cumulative Distribution Function (CDF) of the Binomial distribution,
/// optionally shifted by a location parameter `loc`.
///
/// The Binomial CDF gives the probability of observing **at most** `k` successes in `n`
/// independent Bernoulli trials, each with success probability `p`. The optional `loc`
/// parameter shifts the support of the distribution so that the random variable takes
/// values in `{loc, loc+1, ..., loc+n}`.
///
/// ## Mathematical Definition
/// For a Binomial(`n`, `p`) distribution with location shift `loc`, the CDF is:
/// 
/// ![binom.cdf(n, k, p, loc=0)](https://latex.codecogs.com/svg.image?F(k)=P(X\le&space;k)=\sum_{i=0}^{k-loc}\binom{n}{i}p^{\,i}(1-p)^{\,n-i},\quad&space;k=loc,loc&plus;1,...,loc&plus;n)
///
/// Equivalently, using the regularized incomplete beta function:
/// 
/// ![binom.cdf(n, k, p, loc=0)](https://latex.codecogs.com/svg.image?F(k)=I_{1-p}(n-(k-loc),\;k-loc+1))
/// 
/// ## Arguments
/// * `k` - Upper bound on the number of observed successes.
/// * `n` - Total number of independent trials.
/// * `p` - Probability of success in a single trial.
/// * `loc` - Location shift applied to the support of the distribution (default: 0).
/// When non‑zero, the PMF is evaluated at `k - loc`.
///
/// ## Returns
/// The probability of observing **at most** `k` (shifted) successes in `n` trials, given
/// the probability of success in a single trial `p`.
/// 
/// ## Examples
/// ```
/// >>> from rustylab.stats import binom
/// 
/// >>> binom.cdf(3, 20, 0.1)
/// 0.8670466765656641
///
/// >>> binom.cdf(0, 20, 0)
/// 1.0
///
/// >>> binom.cdf(300, 500, 0.5)
/// 0.9999970742217401
/// ```
///
/// ## References
/// * [Binomial Distribution](https://en.wikipedia.org/wiki/Binomial_distribution)
#[pyfunction(name = "cdf")]
#[pyo3(signature = (k, n, p, loc = 0))]
pub fn cdf_py(k: u64, n: u64, p: f64, loc: i64) -> PMFResult<f64> {
    cdf(k, n, p, loc)
}

//-----------------------------------------------------------------------------#
// ---- REGISTER FUNCTION(S)
//-----------------------------------------------------------------------------#
pub fn register_py(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(pmf_py, m)?)?;
    m.add_function(wrap_pyfunction!(cdf_py, m)?)?;
    Ok(())
}