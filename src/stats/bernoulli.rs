//-----------------------------------------------------------------------------#
// ---- CRATES (PYTHON)
//-----------------------------------------------------------------------------#
use pyo3::prelude::*;
use polars::prelude::*;
use pyo3_polars::PySeries;
use crate::pyerr::{PMFError, PMFResult};

//-----------------------------------------------------------------------------#
// ---- CRATES (RUST)
//-----------------------------------------------------------------------------#
use rayon::prelude::*;
use fastrand::Rng;
use crate::constants::CHUNK_SIZE;
use crate::utils::splitmix64;

//-----------------------------------------------------------------------------#
// ---- BERNOULLI DISTRIBUTION
//-----------------------------------------------------------------------------#

// RUST
//-----------------------------------------------------------------------------#
pub fn rvs(p: f64, loc: i64, size: usize, random_state: Option<u64>) -> PMFResult<Vec<i64>> {
    // Input(s)
    if p < 0.0 || p > 1.0 || !(p.is_finite()) {
        return Err(PMFError::value("Parameter 'p' must be within the interval [0; 1]."));
    }

    if size <= 0 {
        return Err(PMFError::value("Parameter 'size' must be greater than 0."));
    }

    // Engine
    let mut result: Vec<i64>;

    // Edge Cases
    if p == 0.0 {
        result = vec![loc; size];
    } else if p == 1.0 {
        result = vec![loc + 1; size];
    }
    
    // Normal
    else {
        let base_seed: u64 = random_state.unwrap_or_else(|| fastrand::u64(..));
        result = vec![0; size];
        result
            .par_chunks_mut(CHUNK_SIZE)
            .enumerate()
            .for_each(|(chunk_idx, chunk)| {
                let seed: u64 = splitmix64(base_seed.wrapping_add(chunk_idx as u64));
                let mut rng: Rng = Rng::with_seed(seed);
                for val in chunk.iter_mut() {
                    *val = (rng.f64() < p) as i64 + loc;
                }
            });
    }
    
    // Output(s)
    return Ok(result);
}

pub fn pmf(k: i64, p: f64, loc: i64) -> PMFResult<f64> {
    // Input(s)
    if p < 0.0 || p > 1.0 || !(p.is_finite()) {
        return Err(PMFError::value("Parameter 'p' must be within the interval [0; 1]."));
    }

    // Engine
    let k_shifted: i64 = k - loc;
    let result: f64 = match k_shifted {
        0 => 1.0 - p,

        1 => p,

        _ => 0.0
    };

    // Output(s)
    return Ok(result);
}

pub fn cdf(k: i64, p: f64, loc: i64) -> PMFResult<f64> {
    // Input(s)
    if p < 0.0 || p > 1.0 || !(p.is_finite()) {
        return Err(PMFError::value("Parameter 'p' must be within the interval [0; 1]."));
    }

    // Engine
    let k_shifted: i64 = k - loc;
    let result: f64 = match k_shifted {
        _ if k_shifted < 0 => 0.0,

        _ if k_shifted >= 0 && k_shifted < 1 => 1.0 - p,

        _ => 1.0
    };

    // Output(s)
    return Ok(result);
}

pub fn sf(k: i64, p: f64, loc: i64) -> PMFResult<f64> {
    // Input(s)
    if p < 0.0 || p > 1.0 || !(p.is_finite()) {
        return Err(PMFError::value("Parameter 'p' must be within the interval [0; 1]."));
    }

    // Engine
    let k_shifted: i64 = k - loc;
    let result: f64 = match k_shifted {
        _ if k_shifted < 0 => 1.0,

        _ if k_shifted >= 0 && k_shifted < 1 => p,

        _ => 0.0
    };

    // Output(s)
    return Ok(result);
}

pub fn ppf(q: f64, p: f64, loc: i64) -> PMFResult<i64> {
    // Input(s)
    if q < 0.0 || q > 1.0 || !(q.is_finite()) {
        return Err(PMFError::value("Parameter 'q' must be within the interval [0; 1]."));
    }

    if p < 0.0 || p > 1.0 || !(p.is_finite()) {
        return Err(PMFError::value("Parameter 'p' must be within the interval [0; 1]."));
    }

    // Engine
    let at_lower: bool = if p >= 0.5 {
        q <= 1.0 - p
    } else if q >= 0.5 {
        1.0 - q >= p
    } else {
        true
    };

    let result: i64 = match at_lower {
        true  => loc,

        false => loc + 1
    };

    // Output(s)
    return Ok(result);
}

pub fn isf(q: f64, p: f64, loc: i64) -> PMFResult<i64> {
    // Input(s)
    if q < 0.0 || q > 1.0 || !(q.is_finite()) {
        return Err(PMFError::value("Parameter 'q' must be within the interval [0; 1]."));
    }

    if p < 0.0 || p > 1.0 || !(p.is_finite()) {
        return Err(PMFError::value("Parameter 'p' must be within the interval [0; 1]."));
    }

    // Engine
    let result: i64 = match q {
        _ if q < p => loc + 1,

        _ => loc
    };

    // Output(s)
    return Ok(result);
}

pub fn median(p: f64, loc: i64) -> PMFResult<i64> {
    // Input(s)
    if p < 0.0 || p > 1.0 || !(p.is_finite()) {
        return Err(PMFError::value("Parameter 'p' must be within the interval [0; 1]."));
    }

    // Engine
    let result: i64 = match p {
        _ if p > 0.5 => loc + 1,

        _ => loc
    };

    // Output(s)
    return Ok(result);
}

pub fn mean(p: f64, loc: i64) -> PMFResult<f64> {
    // Input(s)
    if p < 0.0 || p > 1.0 || !(p.is_finite()) {
        return Err(PMFError::value("Parameter 'p' must be within the interval [0; 1]."));
    }

    // Engine
    let result: f64 = p + (loc as f64);
    
    // Output(s)
    return Ok(result);
}

pub fn var(p: f64, _loc: i64) -> PMFResult<f64> {
    // Input(s)
    if p < 0.0 || p > 1.0 || !(p.is_finite()) {
        return Err(PMFError::value("Parameter 'p' must be within the interval [0; 1]."));
    }

    // Engine
    let result: f64 = p * (1.0 - p);
    
    // Output(s)
    return Ok(result);
}

pub fn std(p: f64, _loc: i64) -> PMFResult<f64> {
    // Input(s)
    if p < 0.0 || p > 1.0 || !(p.is_finite()) {
        return Err(PMFError::value("Parameter 'p' must be within the interval [0; 1]."));
    }

    // Engine
    let result: f64 = (p * (1.0 - p)).sqrt();
    
    // Output(s)
    return Ok(result);
}

pub fn interval(confidence: f64, p: f64, loc: i64) -> PMFResult<(i64, i64)> {
    // Input(s)
    if confidence < 0.0 || confidence > 1.0 || !(confidence.is_finite()) {
        return Err(PMFError::value("Parameter 'confidence' must be within the interval [0; 1]."));
    }

    if p < 0.0 || p > 1.0 || !(p.is_finite()) {
        return Err(PMFError::value("Parameter 'p' must be within the interval [0; 1]."));
    }

    // Engine
    let alpha: f64 = 1.0 - confidence;
    let lower_q: f64 = alpha / 2.0;
    let lower: i64 = ppf(lower_q, p, loc)?;
    let upper: i64 = isf(lower_q, p, loc)?;
    let result: (i64, i64) = (lower, upper);
    
    // Output(s)
    return Ok(result);
}

// PYTHON
//-----------------------------------------------------------------------------#
/// # rvs
/// Generates random variates from the Bernoulli distribution, optionally shifted
/// by a location parameter `loc`.
/// 
/// The Bernoulli distribution models a single trial with success probability `p`.
/// The returned values are:
///
/// ```text
/// loc       with probability 1 - p
/// loc + 1   with probability p
/// ```
/// 
/// ## Arguments
/// * `p` — Probability of success in a single trial.
/// * `loc` — Location shift applied to the support of the distribution (default: 0).
/// * `size` — Number of random variates to generate (default: 1).
/// * `random_state` — Seed for reproducible sampling (default: None).
///
/// ## Returns
/// A Polars Series of length `size` containing independent Bernoulli(`p`) random variates, each
/// shifted by `loc`.
/// 
/// ## Examples
/// ```
/// >>> from rustylab.stats import bernoulli
/// 
/// >>> bernoulli.rvs(0.3, 0, 5, 123).to_list()
/// [0, 0, 1, 1, 0]
///
/// >>> bernoulli.rvs(1.0, 5, 3).to_list()
/// [6, 6, 6]
///
/// >>> bernoulli.rvs(0.0, -2, 4).to_list()
/// [-2, -2, -2, -2]
/// ```
///
/// ## References
/// * [Bernoulli Distribution](https://en.wikipedia.org/wiki/Bernoulli_distribution)
#[pyfunction(name = "rvs")]
#[pyo3(signature = (p, loc = 0, size = 1, random_state = None))]
pub fn rvs_py(p: f64, loc: i64, size: usize, random_state: Option<u64>) -> PMFResult<PySeries> {
    let result: Vec<i64> = rvs(p, loc, size, random_state)?;
    let s: Series = Int64Chunked::from_vec("bernoulli".into(), result).into_series();
    return Ok(PySeries(s));
}

/// # pmf
/// Computes the Probability Mass Function (PMF) of the Bernoulli distribution,
/// optionally shifted by a location parameter `loc`.
///
/// A Bernoulli random variable takes values in `{0, 1}` with:
/// 
/// - Probability `1 - p` of returning `0`;
/// - Probability `p` of returning `1`.
///
/// ## Mathematical Definition
/// For a Bernoulli(`p`) distribution with location shift `loc`, the PMF is:
/// 
/// ![bernoulli.pmf(k, p, loc)](https://latex.codecogs.com/svg.image?f%28k%7Cp%2Cloc%29%3D%5Cleft%5C%7B%5Cbegin%7Bmatrix%7D1-p%2C%26%5Ctext%7Bif%7D%5C%3Bk-%5Ctext%7Bloc%7D%3D0%2C%5C%5Cp%2C%26%5Ctext%7Bif%7D%5C%3Bk-%5Ctext%7Bloc%7D%3D1%2C%5C%5C0%2C%26%5Ctext%7Botherwise%7D%5Cend%7Bmatrix%7D%5Cright.)
///
/// ## Arguments
/// * `k` — Evaluation point of the PMF.
/// * `p` — Probability of success in a single trial.
/// * `loc` — Location shift applied to the support of the distribution (default: 0).
/// When non‑zero, the PMF is evaluated at `k - loc`.
///
/// ## Returns
/// The probability of observing a `k` (shifted) success in a single trial, given the
/// probability of success `p`.
/// 
/// ## Examples
/// ```
/// >>> from rustylab.stats import bernoulli
/// 
/// >>> bernoulli.pmf(0, 0.3, 0)
/// 0.7
///
/// >>> bernoulli.pmf(1, 0.3, 0)
/// 0.3
///
/// >>> bernoulli.pmf(5, 0.8, 5)
/// 0.19999999999999996
/// ```
///
/// ## References
/// * [Bernoulli Distribution](https://en.wikipedia.org/wiki/Bernoulli_distribution)
/// * [Probability Mass Function](https://en.wikipedia.org/wiki/Probability_mass_function)
#[pyfunction(name = "pmf")]
#[pyo3(signature = (k, p, loc = 0))]
pub fn pmf_py(k: i64, p: f64, loc: i64) -> PMFResult<f64> {
    pmf(k, p, loc)
}

/// # cdf
/// Computes the Cumulative Distribution Function (CDF) of the Bernoulli distribution,
/// optionally shifted by a location parameter `loc`.
///
/// A Bernoulli random variable takes the value `1` with probability `p` and
/// `0` with probability `1 - p`. The CDF therefore has only three possible
/// values depending on the evaluation point `k`:
///
/// * `0` for all `k < loc`
/// * `1 - p` for `loc ≤ k < loc + 1`
/// * `1` for all `k ≥ loc + 1`
///
/// ## Mathematical Definition
/// For a Bernoulli(`p`) distribution with location shift `loc`, the CDF is:
/// 
/// ![bernoulli.cdf(k, p, loc)](https://latex.codecogs.com/svg.image?F%28k%7Cp%2Cloc%29%3D%5Cleft%5C%7B%5Cbegin%7Bmatrix%7D0%2C%26%5Ctext%7Bif%7D%5C%3Bk%3C%5Ctext%7Bloc%7D%2C%5C%5C1-p%2C%26%5Ctext%7Bif%7D%5C%3B%5Ctext%7Bloc%7D%3Ck%3Cloc%2B1%2C%5C%5C1%2C%26%5Ctext%7Botherwise%7D%5C%5C%5Cend%7Bmatrix%7D%5Cright.)
///
/// ## Arguments
/// * `k` — Evaluation point of the CDF.
/// * `p` — Probability of success in a single trial.
/// * `loc` — Location shift applied to the support of the distribution (default: 0).
/// When non‑zero, the CDF is evaluated at `k - loc`.
///
/// ## Returns
/// The probability `P(X ≤ k)` for a Bernoulli random variable with success
/// probability `p`, optionally shifted by `loc`.
/// 
/// ## Examples
/// ```
/// >>> from rustylab.stats import bernoulli
/// 
/// >>> bernoulli.cdf(0, 0.3)
/// 0.7
///
/// >>> bernoulli.cdf(-1, 0.3)
/// 0.0
/// 
/// >>> bernoulli.cdf(5, 0.3, 5)
/// 0.7
/// ```
///
/// ## References
/// * [Bernoulli Distribution](https://en.wikipedia.org/wiki/Bernoulli_distribution)
/// * [Cumulative Distribution Function](https://en.wikipedia.org/wiki/Cumulative_distribution_function)
#[pyfunction(name = "cdf")]
#[pyo3(signature = (k, p, loc = 0))]
pub fn cdf_py(k: i64, p: f64, loc: i64) -> PMFResult<f64> {
    cdf(k, p, loc)
}

/// # sf
/// Computes the Survival Function (SF) of the Bernoulli distribution,
/// optionally shifted by a location parameter `loc`.
///
/// The Bernoulli SF gives the probability that a Bernoulli‑distributed
/// random variable exceeds a threshold `k`. Since a Bernoulli variable
/// takes values only in `{0, 1}`, the survival function is piecewise
/// constant and extremely simple.
///
/// ## Mathematical Definition
/// For a Bernoulli(`p`) distribution with location shift `loc`, the survival
/// function is:
/// 
/// ![bernoulli.sf(k, p, loc)](https://latex.codecogs.com/svg.image?S%28k%7Cp%2C%5Ctext%7Bloc%7D%29%3D%5Cleft%5C%7B%5Cbegin%7Bmatrix%7D1%2C%26%5Ctext%7Bif%7D%5C%3Bk%3C%5Ctext%7Bloc%7D%2C%5C%5Cp%2C%26%5Ctext%7Bif%7D%5C%3B%5Ctext%7Bloc%7D%3Ck%3Cloc%2B1%2C%5C%5C0%2C%26%5Ctext%7Botherwise%7D%5C%5C%5Cend%7Bmatrix%7D%5Cright.)
/// 
/// ## Arguments
/// * `k` — Threshold value at which the survival probability is evaluated.
/// * `p` — Probability of success in a single trial.
/// * `loc` — Location shift applied to the support of the distribution (default: 0).
/// When non‑zero, the SF is evaluated at `k - loc`.
///
/// ## Returns
/// The probability that a Bernoulli(`p`) random variable (optionally shifted
/// by `loc`) takes a value **strictly greater** than `k`.
/// 
/// ## Examples
/// ```
/// >>> from rustylab.stats import bernoulli
/// 
/// >>> bernoulli.sf(-1, 0.3)
/// 1.0
///
/// >>> bernoulli.sf(0, 0.3)
/// 0.3
///
/// >>> bernoulli.sf(1, 0.3)
/// 0.0
/// ```
///
/// ## References
/// * [Bernoulli Distribution](https://en.wikipedia.org/wiki/Bernoulli_distribution)
/// * [Survival Function](https://en.wikipedia.org/wiki/Survival_function)
#[pyfunction(name = "sf")]
#[pyo3(signature = (k, p, loc = 0))]
pub fn sf_py(k: i64, p: f64, loc: i64) -> PMFResult<f64> {
    sf(k, p, loc)
}

/// # ppf
/// Computes the Percent‑Point Function (PPF), also known as the quantile
/// function or inverse Cumulative Distribution Function (CDF), of the Bernoulli distribution,
/// optionally shifted by a location parameter `loc`.
/// 
/// A Bernoulli random variable takes values in `{0, 1}` with  
/// `P(X = 1) = p` and `P(X = 0) = 1 - p`.  
/// The optional `loc` parameter shifts the support to `{loc, loc + 1}`.
/// Therefore, the returned quantile is either `loc` or `loc + 1`.
///
/// ## Mathematical Definition
/// For a Bernoulli(`p`) distribution with location shift `loc`, the PPF is:
/// 
/// ![bernoulli.ppf(q, p, loc)](https://latex.codecogs.com/svg.image?F%5E%7B-1%7D%28q%7Cp%2Cloc%29%3D%5Cmin%5C%2Ck%5Cin%5C%7B%5C%2Cloc%2C%5C%3Bloc%2B1%5C%2C%5C%7D%3AP%28X%5Cle%20k%29%5Cge%20q)
///
/// ## Arguments
/// * `q` — Target cumulative probability.
/// * `p` — Probability of success in a single trial.
/// * `loc` — Location shift applied to the support of the distribution (default: 0).
///
/// ## Returns
/// The smallest integer `k + loc` such that the Bernoulli CDF evaluated at
/// `k + loc` is greater than or equal to `q`.
/// 
/// ## Examples
/// ```
/// >>> from rustylab.stats import bernoulli
/// 
/// >>> bernoulli.ppf(0.2, 0.3)
/// 0
///
/// >>> bernoulli.ppf(0.8, 0.3)
/// 1
///
/// >>> bernoulli.ppf(0.5, 0.7, loc=5)
/// 6
/// ```
///
/// ## References
/// * [Bernoulli Distribution](https://en.wikipedia.org/wiki/Bernoulli_distribution)
/// * [Quantile Function](https://en.wikipedia.org/wiki/Quantile_function)
/// * [Sterbenz's lemma](https://en.wikipedia.org/wiki/Sterbenz_lemma)
#[pyfunction(name = "ppf")]
#[pyo3(signature = (q, p, loc = 0))]
pub fn ppf_py(q: f64, p: f64, loc: i64) -> PMFResult<i64> {
    ppf(q, p, loc)
}

/// # isf
/// Computes the Inverse Survival Function (ISF), i.e. the inverse of the Survival
/// Function (SF), of the Bernoulli distribution, optionally shifted by a location
/// parameter `loc`.
///
/// The ISF returns the smallest integer `k + loc` whose survival probability does not
/// exceed `q`; equivalently `isf(q) = ppf(1 − q)`. Because the upper‑tail probability
/// `q` is compared against `p` directly rather than forming `1 − q`, the ISF keeps full
/// precision for very small survival probabilities.
///
/// ## Mathematical Definition
/// For a Bernoulli(`p`) distribution with location shift `loc`, the ISF is:
///
/// ![bernoulli.isf(q, p, loc)](https://latex.codecogs.com/svg.image?%20S%5E%7B-1%7D(q%7Cp,loc)=%5Cbegin%7Bcases%7Dloc&plus;1&q%3Cp%5C%5Cloc&q%5Cge%20p%5Cend%7Bcases%7D)
///
/// ## Arguments
/// * `q` — Target upper‑tail (survival) probability.
/// * `p` — Probability of success in a single trial.
/// * `loc` — Location shift applied to the support of the distribution (default: 0).
///
/// ## Returns
/// The smallest integer `k + loc` such that the Bernoulli SF evaluated at `k + loc`
/// is less than or equal to `q`.
///
/// ## Examples
/// ```
/// >>> from rustylab.stats import bernoulli
///
/// >>> bernoulli.isf(0.2, 0.3)
/// 1
///
/// >>> bernoulli.isf(0.8, 0.3)
/// 0
///
/// >>> bernoulli.isf(0.5, 0.7, loc = 5)
/// 6
/// ```
///
/// ## References
/// * [Bernoulli Distribution](https://en.wikipedia.org/wiki/Bernoulli_distribution)
/// * [Survival Function](https://en.wikipedia.org/wiki/Survival_function)
#[pyfunction(name = "isf")]
#[pyo3(signature = (q, p, loc = 0))]
pub fn isf_py(q: f64, p: f64, loc: i64) -> PMFResult<i64> {
    isf(q, p, loc)
}

/// # median
/// Computes the median of the Bernoulli distribution, optionally shifted by a
/// location parameter `loc`.
///
/// The median of a discrete distribution is defined as the smallest integer `m` such
/// that the cumulative distribution function (CDF) satisfies `P(X ≤ m) ≥ 0.5`.
/// For a Bernoulli(`p`) distribution, the random variable takes values in
/// `{loc, loc + 1}` with probabilities `1 - p` and `p`, respectively.
///
/// Because the Bernoulli distribution has only two support points, the median is
/// determined entirely by comparing `p` to `0.5`:
/// * If `p ≤ 0.5`, then `P(X ≤ loc) = 1 - p ≥ 0.5`, so the median is `loc`.
/// * If `p > 0.5`, then `P(X ≤ loc) < 0.5`, so the median is `loc + 1`.
///
/// ## Mathematical Definition
/// For a Bernoulli(`p`) distribution with location shift `loc`, the median is:
///
/// ![bernoulli.median(p, loc)](https://latex.codecogs.com/svg.image?m%3D%5Cmin%5C%7Bk%5Cin%5C%7Bloc%2Cloc%2B1%5C%7D%3AP%28X%5Cle%20k%29%5Cge%201%2F2%5C%7D)
///
/// ## Arguments
/// * `p` — Probability of success in a single trial.
/// * `loc` — Location shift applied to the support of the distribution (default: 0).
///
/// ## Returns
/// The smallest integer `m` in `{loc, loc + 1}` such that the Bernoulli CDF
/// evaluated at `m` is at least `0.5`.
///
/// ## Examples
/// ```
/// >>> from rustylab.stats import bernoulli
///
/// >>> bernoulli.median(0.25)
/// 0
///
/// >>> bernoulli.median(0.75)
/// 1
///
/// >>> bernoulli.median(0.75, 10)
/// 11
/// ```
///
/// ## References
/// * [Bernoulli Distribution](https://en.wikipedia.org/wiki/Bernoulli_distribution)
/// * [Median](https://en.wikipedia.org/wiki/Median)
#[pyfunction(name = "median")]
#[pyo3(signature = (p, loc = 0))]
pub fn median_py(p: f64, loc: i64) -> PMFResult<i64> {
    median(p, loc)
}

/// # mean
/// Computes the mean of the Bernoulli distribution, optionally shifted by a
/// location parameter `loc`.
///
/// A Bernoulli(`p`) distribution models a single binary trial taking values in
/// `{0, 1}` with success probability `p`. Its mean (expected value) is the
/// well‑known closed‑form expression `p`. When a location shift `loc` is applied,
/// the support becomes `{loc, loc+1}`, and therefore the mean becomes `p + loc`.
///
/// ## Mathematical Definition
/// For a Bernoulli(`p`) distribution with location shift `loc`, the mean is:
///
/// ![bernoulli.mean(p, loc)](https://latex.codecogs.com/svg.image?%5Cmathbb%7BE%7D%5BX%5D%3Dp%2Bloc)
///
/// ## Arguments
/// * `p` — Probability of success in a single trial.
/// * `loc` — Location shift applied to the support of the distribution (default: 0).
///
/// ## Returns
/// The expected value of the Bernoulli(`p`) distribution with the specified
/// location shift `loc`.
///
/// ## Examples
/// ```
/// >>> from rustylab.stats import bernoulli
///
/// >>> bernoulli.mean(0.0)
/// 0.0
///
/// >>> bernoulli.mean(0.7)
/// 0.7
///
/// >>> bernoulli.mean(0.7, loc = 2)
/// 2.7
/// ```
///
/// ## References
/// * [Bernoulli Distribution](https://en.wikipedia.org/wiki/Bernoulli_distribution)
/// * [Expected Value](https://en.wikipedia.org/wiki/Expected_value)
#[pyfunction(name = "mean")]
#[pyo3(signature = (p, loc = 0))]
pub fn mean_py(p: f64, loc: i64) -> PMFResult<f64> {
    mean(p, loc)
}

/// # var
/// Computes the variance of the Bernoulli distribution.
///
/// For a Bernoulli(`p`) distribution, the variance is given by the classical
/// closed‑form expression `p * (1 - p)`. Because a location shift `loc` simply
/// translates the support of the distribution without altering its spread, the
/// variance is **independent** of `loc`.
///
/// ## Mathematical Definition
/// For a Bernoulli(`p`) distribution with location shift `loc`, the variance is:
///
/// ![bernoulli.var(p, loc)](https://latex.codecogs.com/svg.image?%5Csigma%5E2%28X%29%3Dp%281-p%29)
///
/// ## Arguments
/// * `p` — Probability of success in a single trial.
/// * `loc` — Location shift applied to the support of the distribution (default: 0).
///           This parameter does not affect the variance.
///
/// ## Returns
/// The variance of the Bernoulli(`p`) distribution. The result is unaffected by
/// the location shift `loc`.
///
/// ## Examples
/// ```
/// >>> from rustylab.stats import bernoulli
///
/// >>> bernoulli.var(0.5)
/// 0.25
///
/// >>> bernoulli.var(0.8)
/// 0.15999999999999998
///
/// >>> bernoulli.var(0.8, loc = 3)
/// 0.15999999999999998
/// ```
///
/// ## References
/// * [Bernoulli Distribution](https://en.wikipedia.org/wiki/Bernoulli_distribution)
/// * [Variance](https://en.wikipedia.org/wiki/Variance)
#[pyfunction(name = "var")]
#[pyo3(signature = (p, loc = 0))]
pub fn var_py(p: f64, loc: i64) -> PMFResult<f64> {
    var(p, loc)
}

/// # std
/// Computes the standard deviation of the Bernoulli distribution.
///
/// For a Bernoulli(`p`) distribution, the standard deviation is given by the classical
/// closed‑form expression `√(p * (1 - p))`. Because a location shift `loc` simply
/// translates the support of the distribution without altering its spread, the
/// standard deviation is **independent** of `loc`.
///
/// ## Mathematical Definition
/// For a Bernoulli(`p`) distribution with location shift `loc`, the standard deviation is:
///
/// ![bernoulli.std(p, loc)](https://latex.codecogs.com/svg.image?%5Csigma%28X%29%3D%5Csqrt%7Bp%5Ctimes%281-p%29%7D)
///
/// ## Arguments
/// * `p` — Probability of success in a single trial.
/// * `loc` — Location shift applied to the support of the distribution (default: 0).
///            This parameter does not affect the standard deviation.
///
/// ## Returns
/// The standard deviation of the Bernoulli(`p`) distribution. The result is unaffected by
/// the location shift `loc`.
///
/// ## Examples
/// ```
/// >>> from rustylab.stats import bernoulli
///
/// >>> bernoulli.std(0.5)
/// 0.5
///
/// >>> bernoulli.std(0.75)
/// 0.4330127018922193
///
/// >>> bernoulli.std(0.75, loc = 3)
/// 0.4330127018922193
/// ```
///
/// ## References
/// * [Bernoulli Distribution](https://en.wikipedia.org/wiki/Bernoulli_distribution)
/// * [Standard Deviation](https://en.wikipedia.org/wiki/Standard_deviation)
#[pyfunction(name = "std")]
#[pyo3(signature = (p, loc = 0))]
pub fn std_py(p: f64, loc: i64) -> PMFResult<f64> {
    std(p, loc)
}

/// # interval
/// Computes the central confidence interval for a Bernoulli distribution.
///
/// Given a confidence level `confidence`, success probability `p`,
/// and an optional location shift `loc`, this function returns the
/// smallest integer interval `[L, U]` such that:
///
/// ![Confidence interval](https://latex.codecogs.com/svg.image?P(L\leq&space;X\leq&space;U)\geq\text{confidence})
/// 
/// ## Mathematical Definition
/// 
/// For a Bernoulli(`p`) distribution with optional location shift `loc`,
/// the central confidence interval is defined as:
///
/// ![bernoulli.interval(confidence, p, loc)](https://latex.codecogs.com/svg.image?%5BL%2CU%5D%3D%5Cleft%5BQ%5Cleft%28%5Ctfrac%7B%5Calpha%7D%7B2%7D%2Cp%2Cloc%5Cright%29%2CQ%5Cleft%281-%5Ctfrac%7B%5Calpha%7D%7B2%7D%2Cp%2Cloc%5Cright%29%5Cright%5D%2C%5Cquad%5Calpha%3D1-%5Ctext%7Bconfidence%7D)
///
/// Where `Q(q, p, loc)` is the Bernoulli quantile function (PPF).
/// 
/// ## Arguments
/// * `confidence` — Desired confidence level in `[0, 1]`.
/// * `p` — Probability of success in a single trial.
/// * `loc` — Location shift applied to the support of the distribution (default: 0).
/// 
/// ## Returns
/// A tuple `(L, U)` representing the lower and upper bounds of the
/// central confidence interval for the shifted Bernoulli distribution.
/// 
/// ## Examples
/// ```
/// >>> from rustylab.stats import bernoulli
///
/// >>> bernoulli.interval(0.95, 0.1)
/// (0, 1)
///
/// >>> bernoulli.interval(0.90, 0.75)
/// (0, 1)
///
/// >>> bernoulli.interval(0.80, 0.5, 5)
/// (5, 6)
/// ```
///
/// ## References
/// * [Bernoulli Distribution](https://en.wikipedia.org/wiki/Bernoulli_distribution)
/// * [Confidence Interval](https://en.wikipedia.org/wiki/Confidence_interval)
/// * [Quantile Function](https://en.wikipedia.org/wiki/Quantile_function)
#[pyfunction(name = "interval")]
#[pyo3(signature = (confidence, p, loc = 0))]
pub fn interval_py(confidence: f64, p: f64, loc: i64) -> PMFResult<(i64, i64)> {
    interval(confidence, p, loc)
}

//-----------------------------------------------------------------------------#
// ---- REGISTER FUNCTION(S)
//-----------------------------------------------------------------------------#
pub fn register_py(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(rvs_py, m)?)?;
    m.add_function(wrap_pyfunction!(pmf_py, m)?)?;
    m.add_function(wrap_pyfunction!(cdf_py, m)?)?;
    m.add_function(wrap_pyfunction!(sf_py, m)?)?;
    m.add_function(wrap_pyfunction!(ppf_py, m)?)?;
    m.add_function(wrap_pyfunction!(isf_py, m)?)?;
    m.add_function(wrap_pyfunction!(median_py, m)?)?;
    m.add_function(wrap_pyfunction!(mean_py, m)?)?;
    m.add_function(wrap_pyfunction!(var_py, m)?)?;
    m.add_function(wrap_pyfunction!(std_py, m)?)?;
    m.add_function(wrap_pyfunction!(interval_py, m)?)?;
    Ok(())
}