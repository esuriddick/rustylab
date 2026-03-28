//-----------------------------------------------------------------------------#
// ---- CRATES (PYTHON)
//-----------------------------------------------------------------------------#
use pyo3::prelude::*;
use crate::pyerr::{PMFError, PMFResult};

//-----------------------------------------------------------------------------#
// ---- CRATES (RUST)
//-----------------------------------------------------------------------------#
use crate::utils::smart_round;
use fastrand::Rng;

//-----------------------------------------------------------------------------#
// ---- DISCRETE UNIFORM DISTRIBUTION
//-----------------------------------------------------------------------------#

// RUST
//-----------------------------------------------------------------------------#
pub fn rvs(low: i64, high: i64, loc: i64, size: usize, random_state: Option<u64>) -> PMFResult<Vec<i64>> {
    // Input(s)
    if low > high {
        return Err(PMFError::value("Parameter 'low' must be ≤ 'high'."));
    }

    // Engine
    let mut rng: Rng = Rng::new();
    if let Some(seed) = random_state {
        rng.seed(seed);
    }

    let mut result: Vec<i64> = Vec::with_capacity(size);
    result.extend((0..size).map(|_| rng.i64(low..=high) + loc));
    
    // Output(s)
    return Ok(result);
}

pub fn pmf(k: i64, low: i64, high: i64, loc: i64) -> PMFResult<f64> {
    // Input(s)
    if low > high {
        return Err(PMFError::value("Parameter 'low' must be ≤ 'high'."));
    }

    // Engine
    let k_shifted: i64 = k - loc;
    let result: f64 = match k_shifted {
        _ if k_shifted < low || k_shifted > high => 0.0,

        _ => {
            let n: i64 = high - low + 1;
            1.0 / (n as f64)
        }
    };

    // Output(s)
    return Ok(smart_round(result));
}

pub fn cdf(k: i64, low: i64, high: i64, loc: i64) -> PMFResult<f64> {
    // Input(s)
    if low > high {
        return Err(PMFError::value("Parameter 'low' must be ≤ 'high'."));
    }

    // Engine
    let k_shifted: i64 = k - loc;
    let result: f64 = match k_shifted {
        _ if k_shifted < low => 0.0,

        _ if k_shifted >= high => 1.0,

        _ => {
            let n: f64 = (high - low + 1) as f64;
            (k_shifted - low + 1) as f64 / n
        }
    };

    // Output(s)
    return Ok(smart_round(result));
}

pub fn sf(k: i64, low: i64, high: i64, loc: i64) -> PMFResult<f64> {
    // Input(s)
    if low > high {
        return Err(PMFError::value("Parameter 'low' must be ≤ 'high'."));
    }

    // Engine
    let k_shifted: i64 = k - loc;
    let result: f64 = match k_shifted {
        _ if k_shifted < low => 1.0,

        _ if k_shifted >= high => 0.0,

        _ => {
            let n: f64 = (high - low + 1) as f64;
            (high - k_shifted) as f64 / n
        }
    };

    // Output(s)
    return Ok(smart_round(result));
}

pub fn ppf(q: f64, low: i64, high: i64, loc: i64) -> PMFResult<i64> {
    // Input(s)
    if q < 0.0 || q > 1.0 || !(q.is_finite()) {
        return Err(PMFError::value("Parameter 'q' must be within the interval [0; 1]."));
    }

    if low > high {
        return Err(PMFError::value("Parameter 'low' must be ≤ 'high'."));
    }

    // Engine
    let result: i64 = match q {
        0.0 => low,

        1.0 => high,

        _ => {
            (q * (high - low + 1) as f64).ceil() as i64 + low - 1
        }
    };

    // Output(s)
    return Ok(result + loc);
}

pub fn median(low: i64, high: i64, loc: i64) -> PMFResult<i64> {
    // Input(s)
    if low > high {
        return Err(PMFError::value("Parameter 'low' must be ≤ 'high'."));
    }

    // Engine
    let result: i64 = ((high as f64 + low as f64)  / 2.0).floor() as i64 + loc;

    // Output(s)
    return Ok(result);
}

pub fn mean(low: i64, high: i64, loc: i64) -> PMFResult<f64> {
    // Input(s)
    if low > high {
        return Err(PMFError::value("Parameter 'low' must be ≤ 'high'."));
    }

    // Engine
    let result: f64 = (low as f64 + high as f64)  / 2.0 + (loc as f64);

    // Output(s)
    return Ok(smart_round(result));
}

pub fn var(low: i64, high: i64, _loc: i64) -> PMFResult<f64> {
    // Input(s)
    if low > high {
        return Err(PMFError::value("Parameter 'low' must be ≤ 'high'."));
    }
 
    // Engine
    let result: f64 = ((high as f64 - low as f64 + 1.0).powf(2.0) - 1.0) / 12.0;

    // Output(s)
    return Ok(smart_round(result));
}

pub fn std(low: i64, high: i64, _loc: i64) -> PMFResult<f64> {
    // Input(s)
    if low > high {
        return Err(PMFError::value("Parameter 'low' must be ≤ 'high'."));
    }

    // Engine
    let result: f64 = (((high as f64 - low as f64 + 1.0).powf(2.0) - 1.0) / 12.0).sqrt();

    // Output(s)
    return Ok(smart_round(result));
}

pub fn interval(confidence: f64, low: i64, high: i64, loc: i64) -> PMFResult<(i64, i64)> {
    // Input(s)
    if confidence < 0.0 || confidence > 1.0 || !(confidence.is_finite()) {
        return Err(PMFError::value("Parameter 'confidence' must be within the interval [0; 1]."));
    }

    if low > high {
        return Err(PMFError::value("Parameter 'low' must be ≤ 'high'."));
    }

    // Engine
    let alpha: f64 = smart_round(1.0 - confidence);
    let lower_q: f64 = alpha / 2.0;
    let upper_q: f64 = smart_round(1.0 - alpha / 2.0);
    let lower: i64 = ppf(lower_q, low, high, loc)?;
    let upper: i64 = ppf(upper_q, low, high, loc)?;
    let result: (i64, i64) = (lower, upper);
    
    // Output(s)
    return Ok(result);
}

// PYTHON
//-----------------------------------------------------------------------------#
/// # rvs
/// Generates random variates from the discrete uniform distribution, optionally
/// shifted by a location parameter `loc`.
/// 
/// The discrete uniform distribution assigns equal probability to each integer
/// in the closed interval `[low, high]`. After sampling, each variate is shifted
/// by the value of `loc`, producing output values in:
///
/// ```text
/// [low + loc, high + loc]
/// ```
/// 
/// ## Arguments
/// * `low` — Lower bound of the integer support (inclusive).
/// * `high` — Upper bound of the integer support (inclusive).
/// * `loc` — Location shift applied to the support of the distribution (default: 0).
/// * `size` — Number of random variates to generate.
/// * `random_state` — Seed for reproducible sampling.
///
/// ## Returns
/// A vector of length `size` containing independent samples from the discrete
/// uniform distribution on `[low, high]`, each shifted by `loc`.
/// 
/// ## Examples
/// ```
/// >>> from rustylab.stats import randint
/// 
/// >>> randint.rvs(1, 6, 0, 5, 123)
/// [5, 3, 5, 6, 5]
///
/// >>> randint.rvs(10, 10, 5, 3)
/// [15, 15, 15]
///
/// >>> randint.rvs(-3, 0, -2, 4, 101)
/// [-2, -3, -3, -3]
/// ```
///
/// ## References
/// * [Discrete Uniform Distribution](https://en.wikipedia.org/wiki/Discrete_uniform_distribution)
#[pyfunction(name = "rvs")]
#[pyo3(signature = (low, high, loc = 0, size = 1, random_state = None))]
pub fn rvs_py(low: i64, high: i64, loc: i64, size: usize, random_state: Option<u64>) -> PMFResult<Vec<i64>> {
    rvs(low, high, loc, size, random_state)
}

/// # pmf
/// Computes the Probability Mass Function (PMF) of the discrete uniform
/// distribution over the integer interval `[low, high]`, optionally shifted
/// by a location parameter `loc`.
///
/// A discrete uniform random variable assigns equal probability to each
/// integer value in its support. All outcomes in the interval have the same
/// likelihood, and values outside the interval have probability `0`.
///
/// ## Mathematical Definition
/// For a discrete uniform distribution on the integers `{low, low+1, …, high}`
/// with location shift `loc`, the PMF is:
/// 
/// ![randint.pmf(k, low, high, loc)](https://latex.codecogs.com/svg.image?P(X=k)=%5Cleft%5C%7B%5Cbegin%7Bmatrix%7D%5Cfrac%7B1%7D%7B%5C,high-low&plus;1%5C,%7D,&%5Ctext%7Bif%7D%5C;low%5Cle(k-loc)%5Cle%20high,%5C%5C0,&%5Ctext%7Botherwise%7D%5Cend%7Bmatrix%7D%5Cright.)
///
/// ## Arguments
/// * `k` — Evaluation point of the PMF.
/// * `low` — Lower bound of the discrete uniform support (inclusive).
/// * `high` — Upper bound of the discrete uniform support (inclusive).
/// * `loc` — Location shift applied to the support of the distribution (default: 0).
/// When non‑zero, the PMF is evaluated at `k - loc`.
///
/// ## Returns
/// The probability of observing the value `k` under a discrete uniform
/// distribution supported on `[low + loc, high + loc]`.
/// 
/// ## Examples
/// ```
/// >>> from rustylab.stats import randint
/// 
/// >>> randint.pmf(3, 1, 5, 0)
/// 0.2
///
/// >>> randint.pmf(10, 10, 10, 0)
/// 1.0
///
/// >>> randint.pmf(7, 0, 4, 3)
/// 0.2
/// ```
///
/// ## References
/// * [Discrete Uniform Distribution](https://en.wikipedia.org/wiki/Discrete_uniform_distribution)
#[pyfunction(name = "pmf")]
#[pyo3(signature = (k, low, high, loc = 0))]
pub fn pmf_py(k: i64, low: i64, high: i64, loc: i64) -> PMFResult<f64> {
    pmf(k, low, high, loc)
}

/// # cdf
/// Computes the Cumulative Distribution Function (CDF) of a discrete uniform
/// distribution over the integer interval `[low, high]`, optionally shifted by
/// a location parameter `loc`.
///
/// A discrete uniform random variable assigns equal probability to each integer
/// in its support. For a support of size `n = high - low + 1`, each value has
/// probability `1 / n`. The CDF therefore increases linearly across the support:
///
/// * `0` for all `k < low + loc`
/// * `(k - (low + loc) + 1) / n` for `low + loc ≤ k < high + loc`
/// * `1` for all `k >= high + loc`
///
/// ## Mathematical Definition
/// For a discrete uniform distribution on the integers `{low, low+1, …, high}`
/// with location shift `loc`, the CDF is:
/// 
/// ![randint.cdf(k, low, high, loc)](https://latex.codecogs.com/svg.image?%20P(X%5Cleq%20k)=%5Cbegin%7Bcases%7D0,&k%3C%5Ctext%7Blow%7D&plus;%5Ctext%7Bloc%7D,%5C%5C%5Cdfrac%7Bk-(%5Ctext%7Blow%7D&plus;%5Ctext%7Bloc%7D)&plus;1%7D%7B%5Ctext%7Bhigh%7D-%5Ctext%7Blow%7D&plus;1%7D,&%5Ctext%7Blow%7D&plus;%5Ctext%7Bloc%7D%5Cleq%20k%3C%5Ctext%7Bhigh%7D&plus;%5Ctext%7Bloc%7D,%5C%5C1,&k%5Cgeq%5Ctext%7Bhigh%7D&plus;%5Ctext%7Bloc%7D.%5Cend%7Bcases%7D)
///
/// ## Arguments
/// * `k` — Evaluation point of the CDF.
/// * `low` — Lower bound of the discrete uniform support (inclusive).
/// * `high` — Upper bound of the discrete uniform support (inclusive).
/// * `loc` — Location shift applied to the support of the distribution (default: 0).
/// When non‑zero, the CDF is evaluated at `k - loc`.
///
/// ## Returns
/// The probability `P(X ≤ k)` for a discrete uniform random variable supported
/// on `[low, high]`, optionally shifted by `loc`.
/// 
/// ## Examples
/// ```
/// >>> from rustylab.stats import randint
/// 
/// >>> randint.cdf(2, 0, 4)
/// 0.6
///
/// >>> randint.cdf(-5, 0, 4)
/// 0.0
/// 
/// >>> randint.cdf(10, 3, 7, loc=5)
/// 0.6
/// ```
///
/// ## References
/// * [Discrete Uniform Distribution](https://en.wikipedia.org/wiki/Discrete_uniform_distribution)
#[pyfunction(name = "cdf")]
#[pyo3(signature = (k, low, high, loc = 0))]
pub fn cdf_py(k: i64, low: i64, high: i64, loc: i64) -> PMFResult<f64> {
    cdf(k, low, high, loc)
}

/// # sf
/// Computes the Survival Function (SF) of the discrete uniform distribution,
/// optionally shifted by a location parameter `loc`.
///
/// The survival function of a discrete uniform distribution gives the
/// probability that a uniformly distributed integer-valued random variable
/// exceeds a threshold `k`. Since the distribution assigns equal probability
/// to each integer in the interval `[low, high]`, the SF is a simple
/// piecewise‑linear (in discrete steps) function.
///
/// ## Mathematical Definition
/// For a discrete uniform distribution over the integers `{low, low+1, …, high}`
/// with location shift `loc`, the survival function is:
/// 
/// ![randint.sf(k, low, high, loc)](https://latex.codecogs.com/svg.image?P(X%3Ek)=%5Cbegin%7Bcases%7D1,&k%3C%5Ctext%7Blow%7D,%5C%5C%5Cdfrac%7B%5Ctext%7Bhigh%7D-k%7D%7B%5Ctext%7Bhigh%7D-%5Ctext%7Blow%7D&plus;1%7D,&%5Ctext%7Blow%7D%5Cle%20k%3C%5Ctext%7Bhigh%7D,%5C%5C0,&k%5Cge%5Ctext%7Bhigh%7D.%5Cend%7Bcases%7D)
/// 
/// ## Arguments
/// * `k` — Threshold value at which the survival probability is evaluated.
/// * `low` — Lower bound of the discrete uniform support.
/// * `high` — Upper bound of the discrete uniform support.
/// * `loc` — Location shift applied to the support of the distribution (default: 0).
/// When non‑zero, the SF is evaluated at `k - loc`.
///
/// ## Returns
/// The probability that a discrete uniform random variable (optionally shifted
/// by `loc`) takes a value **strictly greater** than `k`.
/// 
/// ## Examples
/// ```
/// >>> from rustylab.stats import randint
/// 
/// >>> randint.sf(-1, 0, 4)
/// 1.0
///
/// >>> randint.sf(1, 0, 4)
/// 0.6
///
/// >>> randint.sf(4, 0, 4)
/// 0.0
/// ```
///
/// ## References
/// * [Discrete Uniform Distribution](https://en.wikipedia.org/wiki/Discrete_uniform_distribution)
#[pyfunction(name = "sf")]
#[pyo3(signature = (k, low, high, loc = 0))]
pub fn sf_py(k: i64, low: i64, high: i64, loc: i64) -> PMFResult<f64> {
    sf(k, low, high, loc)
}

/// # ppf
/// Computes the Percent‑Point Function (PPF), also known as the quantile
/// function or inverse Cumulative Distribution Function (CDF), of the
/// discrete uniform distribution, optionally shifted by a location
/// parameter `loc`.
/// 
/// A discrete uniform random variable takes integer values in the set  
/// `{low, low + 1, …, high}`, each with equal probability  
/// `1 / (high - low + 1)`.  
/// The optional `loc` parameter shifts the entire support to  
/// `{low + loc, …, high + loc}`.
///
/// ## Mathematical Definition
/// For a discrete uniform distribution over the integers `{low, low+1, …, high}`
/// with location shift `loc`, the PPF is:
/// 
/// ![randint.ppf(q, low, high, loc)](https://latex.codecogs.com/svg.image?%5Cmin%5C,k%5Cin%5C%7B%5C,low&plus;loc,%5C;low&plus;1&plus;loc,%5C;%5Cldots,%5C;high&plus;loc%5C,%5C%7D:P(X%5Cle%20k)%5Cge%20q%5C;)
///
/// ## Arguments
/// * `q` — Target cumulative probability.
/// * `low` — Lower bound of the discrete uniform support.
/// * `high` — Upper bound of the discrete uniform support.
/// * `loc` — Location shift applied to the support of the distribution (default: 0).
///
/// ## Returns
/// The smallest integer `k + loc` such that the discrete uniform CDF evaluated at
/// `k + loc` is greater than or equal to `q`.
/// 
/// ## Examples
/// ```
/// >>> from rustylab.stats import randint
/// 
/// >>> randint.ppf(0.0, 1, 6)
/// 1
///
/// >>> randint.ppf(0.5, 1, 6)
/// 3
///
/// >>> randint.ppf(0.9, 1, 6, loc=10)
/// 16
/// ```
///
/// ## References
/// * [Discrete Uniform Distribution](https://en.wikipedia.org/wiki/Discrete_uniform_distribution)
/// * [Quantile Function](https://en.wikipedia.org/wiki/Quantile_function)
#[pyfunction(name = "ppf")]
#[pyo3(signature = (q, low, high, loc = 0))]
pub fn ppf_py(q: f64, low: i64, high: i64, loc: i64) -> PMFResult<i64> {
    ppf(q, low, high, loc)
}

/// # median
/// Computes the median of a discrete uniform distribution defined on the closed
/// integer interval `[low, high]`, optionally shifted by a location parameter `loc`.
///
/// For a discrete uniform distribution supported on all integers from `low` to `high`
/// (inclusive), each value has equal probability. The theoretical median is the midpoint
/// of the interval. When the number of support points is odd, this midpoint is an integer
/// and is returned directly. When the number of support points is even, the midpoint lies
/// halfway between the two central integers; in this case, the function returns the **lower**
/// of the two central integers, corresponding to the lowest integer not exceeding the midpoint.
///
/// ## Mathematical Definition
/// For a discrete uniform distribution over the integers `{low, low+1, …, high}`
/// with location shift `loc`, the median is:
/// 
/// ![randint.median(low, high, loc)](https://latex.codecogs.com/svg.image?m=\min\{k\in\mathbb{R}:P(X\le&space;k)\ge&space;1/2\})
///
/// ## Arguments
/// * `low` — Lower bound of the discrete uniform support.
/// * `high` — Upper bound of the discrete uniform support.
/// * `loc` — Location shift applied to the support of the distribution (default: 0).
///
/// ## Returns
/// The smallest integer `m + loc` such that the discrete uniform CDF evaluated at `m + loc`
/// is greater than or equal to `0.5`.
///
/// ## Examples
/// ```
/// >>> from rustylab.stats import randint
///
/// >>> randint.median(0, 4)
/// 2
///
/// >>> randint.median(0, 3)
/// 1
///
/// >>> randint.median(10, 20, loc=5)
/// 20
/// ```
///
/// ## References
/// * [Discrete Uniform Distribution](https://en.wikipedia.org/wiki/Discrete_uniform_distribution)
#[pyfunction(name = "median")]
#[pyo3(signature = (low, high, loc = 0))]
pub fn median_py(low: i64, high: i64, loc: i64) -> PMFResult<i64> {
    median(low, high, loc)
}

/// # mean
/// Computes the mean of a discrete uniform distribution on the integer interval
/// `[low, high]`, optionally shifted by a location parameter `loc`.
///
/// A discrete uniform distribution over integers assigns equal probability to
/// every value in its support. For the interval `[low, high]`, the support
/// contains all integers `x` such that `low ≤ x ≤ high`.  When a location shift `loc`
/// is applied, the entire support is translated by `loc`.
///
/// ## Mathematical Definition
/// For a discrete uniform distribution over the integers `{low, low+1, …, high}`
/// with location shift `loc`, the mean is:
///
/// ![randint.mean(low, high, loc)](https://latex.codecogs.com/svg.image?%5Cmathbb%7BE%7D%5BX%5D=%5Cfrac%7Blow&plus;high%7D%7B2%7D&plus;loc)
///
/// ## Arguments
/// * `low` — Lower bound of the discrete uniform support.
/// * `high` — Upper bound of the discrete uniform support.
/// * `loc` — Location shift applied to the support of the distribution (default: 0).
///
/// ## Returns
/// The expected value of the discrete uniform distribution with the specified
/// location shift `loc`.
///
/// ## Examples
/// ```
/// >>> from rustylab.stats import randint
///
/// >>> randint.mean(0, 0)
/// 0.0
///
/// >>> randint.mean(2, 4)
/// 3.0
///
/// >>> randint.mean(2, 4, loc = 10)
/// 13.0
/// ```
///
/// ## References
/// * [Discrete Uniform Distribution](https://en.wikipedia.org/wiki/Discrete_uniform_distribution)
#[pyfunction(name = "mean")]
#[pyo3(signature = (low, high, loc = 0))]
pub fn mean_py(low: i64, high: i64, loc: i64) -> PMFResult<f64> {
    mean(low, high, loc)
}

/// # var
/// Computes the variance of a discrete uniform distribution on the integer
/// interval `[low, high]`.
///
/// A discrete uniform distribution over integers assigns equal probability to
/// every value in its support. For the interval `[low, high]`, the support
/// contains all integers `x` such that `low ≤ x ≤ high`. When a location shift
/// `loc` is applied, the entire support is translated by `loc`, but the variance
/// remains unchanged because it is invariant under constant shifts.
///
/// ## Mathematical Definition
/// For a discrete uniform distribution over the integers `{low, low+1, …, high}`, the variance is:
///
/// ![randint.var(low, high, loc)](https://latex.codecogs.com/svg.image?%5Csigma%5E2(X)=%5Cfrac%7B(high-low&plus;1)%5E%7B2%7D-1%7D%7B12%7D)
///
/// ## Arguments
/// * `low` — Lower bound of the discrete uniform support.
/// * `high` — Upper bound of the discrete uniform support.
/// * `loc` — Location shift applied to the support of the distribution (default: 0).
///           This parameter does not affect the variance.
///
/// ## Returns
/// The variance of the discrete uniform distribution over `[low, high]`.
/// The result is unaffected by the location shift `loc`.
///
/// ## Examples
/// ```
/// >>> from rustylab.stats import randint
///
/// >>> randint.var(0, 0)
/// 0.0
///
/// >>> randint.var(2, 4)
/// 0.6666666666666666
///
/// >>> randint.var(2, 4, loc = 10)
/// 0.6666666666666666
/// ```
///
/// ## References
/// * [Discrete Uniform Distribution](https://en.wikipedia.org/wiki/Discrete_uniform_distribution)
#[pyfunction(name = "var")]
#[pyo3(signature = (low, high, loc = 0))]
pub fn var_py(low: i64, high: i64, loc: i64) -> PMFResult<f64> {
    var(low, high, loc)
}

/// # std
/// Computes the standard deviation of a discrete uniform distribution on the
/// integer interval `[low, high]`.
///
/// A discrete uniform distribution over integers assigns equal probability to
/// every value in its support. For the interval `[low, high]`, the support
/// contains all integers `x` such that `low ≤ x ≤ high`. When a location shift
/// `loc` is applied, the entire support is translated by `loc`, but the standard
/// deviation remains unchanged because it is invariant under constant shifts.
///
/// ## Mathematical Definition
/// For a discrete uniform distribution over the integers `{low, low+1, …, high}`, the standard deviation is:
///
/// ![randint.std(low, high, loc)](https://latex.codecogs.com/svg.image?%5Csigma(X)=%5Csqrt%7B%5Cfrac%7B(high-low&plus;1)%5E%7B2%7D-1%7D%7B12%7D%7D)
///
/// ## Arguments
/// * `low` — Lower bound of the discrete uniform support.
/// * `high` — Upper bound of the discrete uniform support.
/// * `loc` — Location shift applied to the support of the distribution (default: 0).
///           This parameter does not affect the standard deviation.
///
/// ## Returns
/// The standard deviation of the discrete uniform distribution over `[low, high]`.
/// The result is unaffected by the location shift `loc`.
///
/// ## Examples
/// ```
/// >>> from rustylab.stats import randint
///
/// >>> randint.std(0, 0)
/// 0.0
///
/// >>> randint.std(2, 4)
/// 0.816496580927726
///
/// >>> randint.std(2, 4, loc = 10)
/// 0.816496580927726
/// ```
///
/// ## References
/// * [Discrete Uniform Distribution](https://en.wikipedia.org/wiki/Discrete_uniform_distribution)
#[pyfunction(name = "std")]
#[pyo3(signature = (low, high, loc = 0))]
pub fn std_py(low: i64, high: i64, loc: i64) -> PMFResult<f64> {
    std(low, high, loc)
}

/// # interval
/// Computes the central confidence interval for a discrete uniform distribution.
///
/// For a discrete uniform distribution supported on the integers `[low, high]`,
/// optionally shifted by `loc`, this function returns the central quantile
/// interval `[L, U]` corresponding to the desired confidence level, such that:
///
/// ![Confidence interval](https://latex.codecogs.com/svg.image?P(L\leq&space;X\leq&space;U)\geq\text{confidence})
/// 
/// ## Mathematical Definition
/// 
/// For a discrete uniform distribution over the integers `{low, low+1, …, high}`
/// with location shift `loc`, the central confidence interval is:
///
/// ![randint.interval(confidence, low, high, loc)](https://latex.codecogs.com/svg.image?%5BL%2CU%5D%3D%5Cbigl%5BQ%28%5Ctfrac%7B%5Calpha%7D%7B2%7D%2C%5Ctext%7Blow%7D%2C%5Ctext%7Bhigh%7D%2C%5Ctext%7Bloc%7D%29%2CQ%281-%5Ctfrac%7B%5Calpha%7D%7B2%7D%2C%5Ctext%7Blow%7D%2C%5Ctext%7Bhigh%7D%2C%5Ctext%7Bloc%7D%29%5Cbigr%5D%2C%5Cquad%5Calpha%3D1-%5Ctext%7Bconfidence%7D)
///
/// Where `Q(q, low, high, loc)` is the discrete uniform distribution quantile function (PPF).
/// 
/// ## Arguments
/// * `confidence` — Desired confidence level in `[0, 1]`.
/// * `low` — Lower bound of the discrete uniform support.
/// * `high` — Upper bound of the discrete uniform support.
/// * `loc` — Location shift applied to the support of the distribution (default: 0).
/// 
/// ## Returns
/// A tuple `(L, U)` representing the lower and upper bounds of the
/// central confidence interval for the shifted discrete uniform distribution.
/// 
/// ## Examples
/// ```
/// >>> from rustylab.stats import randint
///
/// >>> randint.interval(0.95, 0, 10)
/// (0, 10)
///
/// >>> randint.interval(0.90, 2, 6)
/// (2, 6)
///
/// >>> randint.interval(0.80, 0, 3, 5)
/// (5, 8)
/// ```
///
/// ## References
/// * [Discrete Uniform Distribution](https://en.wikipedia.org/wiki/Discrete_uniform_distribution)
/// * [Confidence Interval](https://en.wikipedia.org/wiki/Confidence_interval)
/// * [Quantile Function](https://en.wikipedia.org/wiki/Quantile_function)
#[pyfunction(name = "interval")]
#[pyo3(signature = (confidence, low, high, loc = 0))]
pub fn interval_py(confidence: f64, low: i64, high: i64, loc: i64) -> PMFResult<(i64, i64)> {
    interval(confidence, low, high, loc)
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
    m.add_function(wrap_pyfunction!(median_py, m)?)?;
    m.add_function(wrap_pyfunction!(mean_py, m)?)?;
    m.add_function(wrap_pyfunction!(var_py, m)?)?;
    m.add_function(wrap_pyfunction!(std_py, m)?)?;
    m.add_function(wrap_pyfunction!(interval_py, m)?)?;
    Ok(())
}