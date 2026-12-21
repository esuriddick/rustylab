//-----------------------------------------------------------------------------#
// ---- CRATES (PYTHON)
//-----------------------------------------------------------------------------#
use pyo3::prelude::*;
use pyo3_polars::PySeries;
use pyo3_polars::derive::polars_expr;
use crate::pyerr::{PMFError, PMFResult};
use crate::utils::{
    Arg, rvs_detach, broadcast3, broadcast3_series, broadcast4, broadcast4_pair, broadcast4_series
};

//-----------------------------------------------------------------------------#
// ---- CRATES (RUST)
//-----------------------------------------------------------------------------#
use polars::prelude::*;
use rayon::prelude::*;
use fastrand::Rng;
use serde::Deserialize;
use crate::constants::CHUNK_SIZE;
use crate::utils::{vec_to_pyseries, splitmix64};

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

    if size == 0 {
        return Err(PMFError::value("Parameter 'size' must be greater than 0."));
    }

    // Engine
    let mut result: Vec<i64>;

    // Edge Cases
    if low == high {
        result = vec![low + loc; size];
    }
    
    // Normal
    else {
        let base_seed: u64 = random_state.unwrap_or_else(|| fastrand::u64(..));
        result = vec![0; size];
        let adjusted_low: i64  = low + loc;
        let adjusted_high: i64 = high + loc;
        result
            .par_chunks_mut(CHUNK_SIZE)
            .enumerate()
            .for_each(|(chunk_idx, chunk)| {
                let seed: u64 = splitmix64(base_seed.wrapping_add(chunk_idx as u64));
                let mut rng: Rng = Rng::with_seed(seed);
                for val in chunk.iter_mut() {
                    *val = rng.i64(adjusted_low..=adjusted_high);
                }
            });
    }
    
    // Output(s)
    return Ok(result);
}

/// One discrete uniform draw, keyed by `index` rather than by position in a stream.
///
/// The value depends only on this row's own `(low, high, loc, base_seed, index)`, so it
/// survives however Polars decides to split, reorder or slice the column - and it does
/// split: under the streaming engine an elementwise plugin is called once per morsel,
/// out of order. `splitmix64` is a bijection, so distinct indices give distinct,
/// decorrelated seeds.
///
/// This is deliberately *not* the seeding `rvs` uses, which walks one sequential stream
/// per `CHUNK_SIZE` chunk. That stream is only well defined when `low`, `high` and `loc`
/// are constant down the whole column - which the expression form does not require - so
/// seed reproducibility holds *within* each form, never across them.
fn rvs_at(low: i64, high: i64, loc: i64, base_seed: u64, index: u64) -> PMFResult<i64> {
    // Input(s)
    if low > high {
        return Err(PMFError::value("Parameter 'low' must be ≤ 'high'."));
    }

    // Engine
    // The `low == high` branch mirrors `rvs`: a one-element range is answered without
    // touching the generator at all.
    let draw: i64 = if low == high {
        low + loc
    } else {
        let mut rng: Rng = Rng::with_seed(splitmix64(base_seed ^ splitmix64(index)));
        rng.i64((low + loc)..=(high + loc))
    };

    // Output(s)
    return Ok(draw);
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
    return Ok(result);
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
    return Ok(result);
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
    return Ok(result);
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
            let n: f64 = (high - low + 1) as f64;
            let mut cand: i64 = (q * n).ceil() as i64 + low - 1;
            cand = cand.clamp(low, high);

            while cand > low && cdf(cand - 1, low, high, 0)? >= q {
                cand -= 1;
            }
            while cand < high && cdf(cand, low, high, 0)? < q {
                cand += 1;
            }

            cand
        }
    };

    // Output(s)
    return Ok(result + loc);
}

pub fn isf(q: f64, low: i64, high: i64, loc: i64) -> PMFResult<i64> {
    // Input(s)
    if q < 0.0 || q > 1.0 || !(q.is_finite()) {
        return Err(PMFError::value("Parameter 'q' must be within the interval [0; 1]."));
    }

    if low > high {
        return Err(PMFError::value("Parameter 'low' must be ≤ 'high'."));
    }

    // Engine
    let result: i64 = match q {
        0.0 => high,

        1.0 => low,

        _ => {
            let n: f64 = (high - low + 1) as f64;
            let mut cand: i64 = (high as f64 - q * n).ceil() as i64;
            cand = cand.clamp(low, high);

            while cand > low && sf(cand - 1, low, high, 0)? <= q {
                cand -= 1;
            }
            while cand < high && sf(cand, low, high, 0)? > q {
                cand += 1;
            }

            cand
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
    return Ok(result);
}

pub fn var(low: i64, high: i64, _loc: i64) -> PMFResult<f64> {
    // Input(s)
    if low > high {
        return Err(PMFError::value("Parameter 'low' must be ≤ 'high'."));
    }
 
    // Engine
    let n: f64 = high as f64 - low as f64 + 1.0;
    let result: f64 = (n * n - 1.0) / 12.0;

    // Output(s)
    return Ok(result);
}

pub fn std(low: i64, high: i64, _loc: i64) -> PMFResult<f64> {
    // Input(s)
    if low > high {
        return Err(PMFError::value("Parameter 'low' must be ≤ 'high'."));
    }

    // Engine
    let n: f64 = high as f64 - low as f64 + 1.0;
    let result: f64 = ((n * n - 1.0) / 12.0).sqrt();

    // Output(s)
    return Ok(result);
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
    let alpha: f64 = 1.0 - confidence;
    let lower_q: f64 = alpha / 2.0;
    let lower: i64 = ppf(lower_q, low, high, loc)?;
    let upper: i64 = isf(lower_q, low, high, loc)?;
    let result: (i64, i64) = (lower, upper);
    
    // Output(s)
    return Ok(result);
}

// PYTHON
//-----------------------------------------------------------------------------#
/// # Random Variates [rvs]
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
/// * `size` — Number of random variates to generate (default: 1).
/// * `random_state` — Seed for reproducible sampling (default: None).
///
/// ## Returns
/// A Polars Series of length `size` containing independent samples from the discrete
/// uniform distribution on `[low, high]`, each shifted by `loc`.
/// 
/// ## Examples
/// ```
/// >>> from rustylab.stats import randint
/// 
/// >>> randint.rvs(1, 6, 0, 5, 123).to_list()
/// [3, 3, 2, 1, 5]
///
/// >>> randint.rvs(10, 10, 5, 3).to_list()
/// [15, 15, 15]
///
/// >>> randint.rvs(-3, 0, -2, 4, 101).to_list()
/// [-2, -5, -3, -2]
/// ```
///
/// ## Polars
/// Unlike every other function in this module, `low`, `high` and `loc` are scalars here: `size`
/// already says how many variates to draw, so a Series-valued parameter would be a second,
/// conflicting way to spell the same thing. To draw one variate per row of a frame - each
/// with that row's own `low`, `high` and `loc` - use the expression form, where the frame supplies
/// the length:
///
/// ```python
/// >>> import polars as pl
/// >>> from rustylab import expr
/// >>> (pl.LazyFrame({"low": [1, 2, 3, 10], "high": [3, 6, 9, 30]})
/// ...     .with_columns(draw = expr.stats.randint.rvs("low", "high", random_state = 123))
/// ...     .collect())
/// ```
///
/// `randint.rvs` and `expr.stats.randint.rvs` do **not** produce the same values for the same
/// `random_state`, and cannot be made to. The function `randint.rvs` walks one sequential stream
/// per `CHUNK_SIZE` chunk, so the j-th variate is unreachable without first drawing and discarding
/// the `j % CHUNK_SIZE` before it; the expression keys each draw off the row index instead, so that
/// the result survives however Polars splits, reorders or slices the column. Seed reproducibility
/// holds *within* each form, never across them.
///
/// Inside `group_by(...).agg(...)` or `.over(...)` the row index restarts at 0 for each group, so every group silently receives the same draws — with or without a `random_state`. Pass a global identifier through the expression's `index` argument, for instance a column added by `with_row_index()` before grouping, to avoid it.
///
/// ```python
/// import polars as pl
/// from rustylab import expr
/// df = pl.DataFrame({"site": ["A"]*4 + ["B"]*4, "low": [2]*8, "high": [8]*8})
/// df.with_columns(draw = expr.stats.randint.rvs("low", "high", random_state=404).over("site"))
/// ```
///
/// ```
/// ┌──────┬─────┬──────┬──────┐
/// │ site ┆ low ┆ high ┆ draw │
/// ╞══════╪═════╪══════╪══════╡
/// │ A    ┆  2  ┆  8   ┆  7   │
/// │ A    ┆  2  ┆  8   ┆  3   │
/// │ A    ┆  2  ┆  8   ┆  6   │
/// │ A    ┆  2  ┆  8   ┆  4   │
/// │ B    ┆  2  ┆  8   ┆  7   │  ← site B is a carbon copy of site A
/// │ B    ┆  2  ┆  8   ┆  3   │
/// │ B    ┆  2  ┆  8   ┆  6   │
/// │ B    ┆  2  ┆  8   ┆  4   │
/// └──────┴─────┴──────┴──────┘
/// ```
///
/// `group_by().agg()` does the same thing — `A` and `B` both receive `[7, 3, 6, 4]`.
/// Two sites you meant to simulate independently are perfectly correlated, and nothing
/// errors.
///
/// In order to fix this, add a global row index before grouping and pass it as `index`:
///
/// ```python
/// df.with_row_index("row").with_columns(
///     draw = expr.stats.randint.rvs("low", "high", random_state=404, index="row").over("site")
/// )
/// ```
///
/// ```
/// ┌─────┬──────┬─────┬──────┬──────┐
/// │ row ┆ site ┆ low ┆ high ┆ draw │
/// ╞═════╪══════╪═════╪══════╪══════╡
/// │ 0   ┆ A    ┆  2  ┆  8   ┆  7   │
/// │ 1   ┆ A    ┆  2  ┆  8   ┆  3   │
/// │ 2   ┆ A    ┆  2  ┆  8   ┆  6   │
/// │ 3   ┆ A    ┆  2  ┆  8   ┆  4   │
/// │ 4   ┆ B    ┆  2  ┆  8   ┆  2   │  ← independent now
/// │ 5   ┆ B    ┆  2  ┆  8   ┆  6   │
/// │ 6   ┆ B    ┆  2  ┆  8   ┆  4   │
/// │ 7   ┆ B    ┆  2  ┆  8   ┆  7   │
/// └─────┴──────┴─────┴──────┴──────┘
/// ```
///
/// And for `agg`, with `with_row_index` before the `group_by`:
///
/// ```python
/// df.with_row_index("row").group_by("site", maintain_order=True).agg(
///     draws = expr.stats.randint.rvs("low", "high", random_state=404, index="row")
/// )
/// ```
///
/// Because the index rides along with the row, grouping order stops mattering entirely.
/// Shuffling the frame before the `over` and sorting back gives a result bit-identical to
/// the ungrouped one.
/// 
/// ## Expression
/// Each draw is keyed by `index` - by default the row's position in the frame - so the
/// result is identical under the in-memory and streaming engines and stable under
/// slicing. It is *not* equal to `stats.randint.rvs` with the same `random_state`: the
/// eager form walks a sequential stream instead.
///
/// Inside `group_by(...).agg(...)` the default index restarts at 0 for each group; pass
/// a global id (`with_row_index()` before grouping) as `index` there.
///
/// With `random_state=None`, two identical `rvs` expressions in one query are the same
/// node and may be collapsed by common-subexpression elimination; give them different
/// `random_state` values to get independent columns.
/// 
/// ## References
/// * [Discrete Uniform Distribution](https://en.wikipedia.org/wiki/Discrete_uniform_distribution)
#[pyfunction(name = "rvs")]
#[pyo3(signature = (low, high, loc = 0, size = 1, random_state = None))]
pub fn rvs_py(py: Python<'_>, low: i64, high: i64, loc: i64, size: usize, random_state: Option<u64>) -> PMFResult<PySeries> {
    let result: Vec<i64> = rvs_detach(py, size, || rvs(low, high, loc, size, random_state))?;
    return Ok(vec_to_pyseries("randint", result));
}

/// # Probability Mass Function [pmf]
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
// tex: f(k\mid\mathrm{low},\mathrm{high},\mathrm{loc})=\begin{cases}\dfrac{1}{\mathrm{high}-\mathrm{low}+1}, & \mathrm{low}\leq k-\mathrm{loc}\leq\mathrm{high}\\0, & \text{otherwise}\end{cases}
/// ![randint.pmf(k, low, high, loc)](https://codeberg.org/esuriddick/rustylab/raw/branch/main/images/equations/ea38d5135852561c.svg)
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
/// * [Probability Mass Function](https://en.wikipedia.org/wiki/Probability_mass_function)
#[pyfunction(name = "pmf")]
#[pyo3(signature = (k, low, high, loc = Arg::Scalar(0)))]
#[pyo3(text_signature = "(k, low, high, loc=0)")]
pub fn pmf_py(py: Python<'_>, k: Arg<i64>, low: Arg<i64>, high: Arg<i64>, loc: Arg<i64>) -> PyResult<Py<PyAny>> {
    broadcast4(py, k, low, high, loc, pmf)
}

/// # Cumulative Distribution Function [cdf]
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
// tex: F(k\mid \mathrm{low},\mathrm{high},\mathrm{loc})=\begin{cases}0,&k-\mathrm{loc}<\mathrm{low}\\\dfrac{k-(\mathrm{low}+\mathrm{loc})+1}{\mathrm{high}-\mathrm{low}+1},&\mathrm{low}\leq k-\mathrm{loc}<\mathrm{high}\\1,&k-\mathrm{loc}\geq \mathrm{high}\end{cases}
/// ![randint.cdf(k, low, high, loc)](https://codeberg.org/esuriddick/rustylab/raw/branch/main/images/equations/dc80eb752d1fdf92.svg)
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
/// * [Cumulative Distribution Function](https://en.wikipedia.org/wiki/Cumulative_distribution_function)
#[pyfunction(name = "cdf")]
#[pyo3(signature = (k, low, high, loc = Arg::Scalar(0)))]
#[pyo3(text_signature = "(k, low, high, loc=0)")]
pub fn cdf_py(py: Python<'_>, k: Arg<i64>, low: Arg<i64>, high: Arg<i64>, loc: Arg<i64>) -> PyResult<Py<PyAny>> {
    broadcast4(py, k, low, high, loc, cdf)
}

/// # Survival Function [sf]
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
// tex: S(k\mid \mathrm{low},\mathrm{high},\mathrm{loc})=\begin{cases}1,&k-\mathrm{loc}<\mathrm{low}\\\dfrac{\mathrm{high}+\mathrm{loc}-k}{\mathrm{high}-\mathrm{low}+1},&\mathrm{low}\leq k-\mathrm{loc}<\mathrm{high}\\0,&k-\mathrm{loc}\geq \mathrm{high}\end{cases}
/// ![randint.sf(k, low, high, loc)](https://codeberg.org/esuriddick/rustylab/raw/branch/main/images/equations/ded54589719e6d30.svg)
/// 
/// ## Arguments
/// * `k` — Threshold value at which the survival probability is evaluated.
/// * `low` — Lower bound of the discrete uniform support (inclusive).
/// * `high` — Upper bound of the discrete uniform support (inclusive).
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
/// * [Survival Function](https://en.wikipedia.org/wiki/Survival_function)
#[pyfunction(name = "sf")]
#[pyo3(signature = (k, low, high, loc = Arg::Scalar(0)))]
#[pyo3(text_signature = "(k, low, high, loc=0)")]
pub fn sf_py(py: Python<'_>, k: Arg<i64>, low: Arg<i64>, high: Arg<i64>, loc: Arg<i64>) -> PyResult<Py<PyAny>> {
    broadcast4(py, k, low, high, loc, sf)
}


/// # Percent-Point Function [ppf]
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
// tex: F^{-1}(q\mid\mathrm{low},\mathrm{high},\mathrm{loc})=\min\{k\in\{\mathrm{low}+\mathrm{loc},\mathrm{low}+\mathrm{loc}+1,\ldots,\mathrm{high}+\mathrm{loc}\}:P(X\leq k)\geq q\}
/// ![randint.ppf(q, low, high, loc)](https://codeberg.org/esuriddick/rustylab/raw/branch/main/images/equations/e1d657914dbb89d8.svg)
///
/// ## Arguments
/// * `q` — Target cumulative probability.
/// * `low` — Lower bound of the discrete uniform support (inclusive).
/// * `high` — Upper bound of the discrete uniform support (inclusive).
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
#[pyo3(signature = (q, low, high, loc = Arg::Scalar(0)))]
#[pyo3(text_signature = "(q, low, high, loc=0)")]
pub fn ppf_py(py: Python<'_>, q: Arg<f64>, low: Arg<i64>, high: Arg<i64>, loc: Arg<i64>) -> PyResult<Py<PyAny>> {
    broadcast4(py, q, low, high, loc, ppf)
}

/// # Inverse Survival Function [isf]
/// Computes the Inverse Survival Function (ISF), i.e. the inverse of the Survival
/// Function (SF), of the discrete uniform (randint) distribution, optionally shifted
/// by a location parameter `loc`.
///
/// The ISF returns the smallest integer `k + loc` whose survival probability does not
/// exceed `q`; equivalently `isf(q) = ppf(1 − q)`. Because the upper‑tail probability
/// `q` is fed straight into the ceiling rather than as `1 − q`, the ISF keeps full
/// precision for very small survival probabilities.
///
/// ## Mathematical Definition
/// For a discrete uniform distribution on `{low, ..., high}` with location shift `loc`,
/// the ISF is:
///
// tex: S^{-1}(q\mid\mathrm{low},\mathrm{high},\mathrm{loc})=\min\{k\in\{\mathrm{low}+\mathrm{loc},\mathrm{low}+\mathrm{loc}+1,\ldots,\mathrm{high}+\mathrm{loc}\}:P(X>k)\leq q\}
/// ![randint.isf(q, low, high, loc)](https://codeberg.org/esuriddick/rustylab/raw/branch/main/images/equations/1bc81cd0fd1b3146.svg)
///
/// ## Arguments
/// * `q` — Target upper‑tail (survival) probability.
/// * `low` — Lower bound of the discrete uniform support (inclusive).
/// * `high` — Upper bound of the discrete uniform support (inclusive).
/// * `loc` — Location shift applied to the support of the distribution (default: 0).
///
/// ## Returns
/// The smallest integer `k + loc` such that the randint SF evaluated at `k + loc`
/// is less than or equal to `q`.
///
/// ## Examples
/// ```
/// >>> from rustylab.stats import randint
///
/// >>> randint.isf(0.3, 2, 9)
/// 7
///
/// >>> randint.isf(0.5, 0, 100)
/// 50
///
/// >>> randint.isf(0.0, 2, 9)
/// 9
/// ```
///
/// ## References
/// * [Discrete Uniform Distribution](https://en.wikipedia.org/wiki/Discrete_uniform_distribution)
/// * [Survival Function](https://en.wikipedia.org/wiki/Survival_function)
#[pyfunction(name = "isf")]
#[pyo3(signature = (q, low, high, loc = Arg::Scalar(0)))]
#[pyo3(text_signature = "(q, low, high, loc=0)")]
pub fn isf_py(py: Python<'_>, q: Arg<f64>, low: Arg<i64>, high: Arg<i64>, loc: Arg<i64>) -> PyResult<Py<PyAny>> {
    broadcast4(py, q, low, high, loc, isf)
}


/// # Median [median]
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
// tex: m=\min\{k\in\{\mathrm{low}+\mathrm{loc},\ldots,\mathrm{high}+\mathrm{loc}\}:P(X\le k)\ge 1/2\}
/// ![randint.median(low, high, loc)](https://codeberg.org/esuriddick/rustylab/raw/branch/main/images/equations/de378067e141e552.svg)
///
/// ## Arguments
/// * `low` — Lower bound of the discrete uniform support (inclusive).
/// * `high` — Upper bound of the discrete uniform support (inclusive).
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
/// * [Median](https://en.wikipedia.org/wiki/Median)
#[pyfunction(name = "median")]
#[pyo3(signature = (low, high, loc = Arg::Scalar(0)))]
#[pyo3(text_signature = "(low, high, loc=0)")]
pub fn median_py(py: Python<'_>, low: Arg<i64>, high: Arg<i64>, loc: Arg<i64>) -> PyResult<Py<PyAny>> {
    broadcast3(py, low, high, loc, median)
}


/// # Mean [mean]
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
// tex: \mathbb{E}[X]=\frac{\mathrm{low}+\mathrm{high}}{2}+\mathrm{loc}
/// ![randint.mean(low, high, loc)](https://codeberg.org/esuriddick/rustylab/raw/branch/main/images/equations/2b1d7f3bc8c8ea38.svg)
///
/// ## Arguments
/// * `low` — Lower bound of the discrete uniform support (inclusive).
/// * `high` — Upper bound of the discrete uniform support (inclusive).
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
/// * [Expected Value](https://en.wikipedia.org/wiki/Expected_value)
#[pyfunction(name = "mean")]
#[pyo3(signature = (low, high, loc = Arg::Scalar(0)))]
#[pyo3(text_signature = "(low, high, loc=0)")]
pub fn mean_py(py: Python<'_>, low: Arg<i64>, high: Arg<i64>, loc: Arg<i64>) -> PyResult<Py<PyAny>> {
    broadcast3(py, low, high, loc, mean)
}

/// # Variance [var]
/// Computes the variance of a discrete uniform distribution on the integer
/// interval `[low, high]`, optionally shifted by a location parameter `loc`.
///
/// A discrete uniform distribution over integers assigns equal probability to
/// every value in its support. For the interval `[low, high]`, the support
/// contains all integers `x` such that `low ≤ x ≤ high`. When a location shift
/// `loc` is applied, the entire support is translated by `loc`, but the variance
/// remains unchanged because it is invariant under constant shifts.
///
/// ## Mathematical Definition
/// For a discrete uniform distribution over the integers `{low, low+1, …, high}` with location shift `loc`, the variance is:
///
// tex: \sigma^2(X)=\frac{(\mathrm{high}-\mathrm{low}+1)^{2}-1}{12}
/// ![randint.var(low, high, loc)](https://codeberg.org/esuriddick/rustylab/raw/branch/main/images/equations/13ce83d6fb9d0d63.svg)
///
/// ## Arguments
/// * `low` — Lower bound of the discrete uniform support (inclusive).
/// * `high` — Upper bound of the discrete uniform support (inclusive).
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
/// * [Variance](https://en.wikipedia.org/wiki/Variance)
#[pyfunction(name = "var")]
#[pyo3(signature = (low, high, loc = Arg::Scalar(0)))]
#[pyo3(text_signature = "(low, high, loc=0)")]
pub fn var_py(py: Python<'_>, low: Arg<i64>, high: Arg<i64>, loc: Arg<i64>) -> PyResult<Py<PyAny>> {
    broadcast3(py, low, high, loc, var)
}

/// # Standard Deviation [std]
/// Computes the standard deviation of a discrete uniform distribution on the
/// integer interval `[low, high]`, optionally shifted by a location parameter `loc`.
///
/// A discrete uniform distribution over integers assigns equal probability to
/// every value in its support. For the interval `[low, high]`, the support
/// contains all integers `x` such that `low ≤ x ≤ high`. When a location shift
/// `loc` is applied, the entire support is translated by `loc`, but the standard
/// deviation remains unchanged because it is invariant under constant shifts.
///
/// ## Mathematical Definition
/// For a discrete uniform distribution over the integers `{low, low+1, …, high}` with location shift `loc`, the standard deviation is:
///
// tex: \sigma(X)=\sqrt{\frac{(\mathrm{high}-\mathrm{low}+1)^{2}-1}{12}}
/// ![randint.std(low, high, loc)](https://codeberg.org/esuriddick/rustylab/raw/branch/main/images/equations/cbbeac1f7f463f2a.svg)
///
/// ## Arguments
/// * `low` — Lower bound of the discrete uniform support (inclusive).
/// * `high` — Upper bound of the discrete uniform support (inclusive).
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
/// * [Standard Deviation](https://en.wikipedia.org/wiki/Standard_deviation)
#[pyfunction(name = "std")]
#[pyo3(signature = (low, high, loc = Arg::Scalar(0)))]
#[pyo3(text_signature = "(low, high, loc=0)")]
pub fn std_py(py: Python<'_>, low: Arg<i64>, high: Arg<i64>, loc: Arg<i64>) -> PyResult<Py<PyAny>> {
    broadcast3(py, low, high, loc, std)
}

/// # Confidence Interval [interval]
/// Computes the central confidence interval for a discrete uniform distribution.
///
/// For a discrete uniform distribution supported on the integers `[low, high]`,
/// optionally shifted by `loc`, this function returns the central quantile
/// interval `[L, U]` corresponding to the desired confidence level, such that:
///
// tex: P(L\leq X\leq U)\geq\mathrm{confidence}
/// ![Confidence interval](https://codeberg.org/esuriddick/rustylab/raw/branch/main/images/equations/24eb196517a53257.svg)
/// 
/// ## Mathematical Definition
/// 
/// For a discrete uniform distribution over the integers `{low, low+1, …, high}`
/// with location shift `loc`, the central confidence interval is:
///
// tex: [L,U]=\left[F^{-1}\!\left(\tfrac{\alpha}{2}\mid \mathrm{low},\mathrm{high},\mathrm{loc}\right),F^{-1}\!\left(1-\tfrac{\alpha}{2}\mid \mathrm{low},\mathrm{high},\mathrm{loc}\right)\right],\quad\alpha=1-\mathrm{confidence}
/// ![randint.interval(confidence, low, high, loc)](https://codeberg.org/esuriddick/rustylab/raw/branch/main/images/equations/eb7cccb34e2c7393.svg)
///
/// Where `F⁻¹(q | low, high, loc)` is the discrete uniform distribution quantile function (PPF).
/// 
/// ## Arguments
/// * `confidence` — Desired confidence level in `[0, 1]`.
/// * `low` — Lower bound of the discrete uniform support (inclusive).
/// * `high` — Upper bound of the discrete uniform support (inclusive).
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
/// ## Expression
/// A struct column with fields `lower` and `upper`.
///
/// ## References
/// * [Discrete Uniform Distribution](https://en.wikipedia.org/wiki/Discrete_uniform_distribution)
/// * [Confidence Interval](https://en.wikipedia.org/wiki/Confidence_interval)
/// * [Quantile Function](https://en.wikipedia.org/wiki/Quantile_function)
#[pyfunction(name = "interval")]
#[pyo3(signature = (confidence, low, high, loc = Arg::Scalar(0)))]
#[pyo3(text_signature = "(confidence, low, high, loc=0)")]
pub fn interval_py(py: Python<'_>, confidence: Arg<f64>, low: Arg<i64>, high: Arg<i64>, loc: Arg<i64>) -> PyResult<Py<PyAny>> {
    broadcast4_pair(py, confidence, low, high, loc, interval)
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

//-----------------------------------------------------------------------------#
// ---- POLARS EXPRESSION PLUGINS
//-----------------------------------------------------------------------------#
#[derive(Deserialize)]
struct RvsKwargs {
    random_state: Option<i64>,
}

#[polars_expr(output_type = Int64)]
fn stats_randint_rvs_expr(inputs: &[Series], kwargs: RvsKwargs) -> PolarsResult<Series> {
    // Drawn once per call, so an unseeded expression is still random even when Polars
    // calls the plugin once per streaming morsel. A seeded one keys off `inputs[3]`,
    // the row index, so the split does not matter.
    let base_seed: u64 = kwargs
        .random_state
        .map(|s: i64| s as u64)
        .unwrap_or_else(|| fastrand::u64(..));
    broadcast4_series(
        inputs[0].name().as_str(),
        &inputs[0],
        &inputs[1],
        &inputs[2],
        &inputs[3],
        move |low: i64, high: i64, loc: i64, index: u64| rvs_at(low, high, loc, base_seed, index),
    )
}

#[polars_expr(output_type = Float64)]
fn stats_randint_pmf_expr(inputs: &[Series]) -> PolarsResult<Series> {
    broadcast4_series(inputs[0].name().as_str(), &inputs[0], &inputs[1], &inputs[2], &inputs[3], pmf)
}

#[polars_expr(output_type = Float64)]
fn stats_randint_cdf_expr(inputs: &[Series]) -> PolarsResult<Series> {
    broadcast4_series(inputs[0].name().as_str(), &inputs[0], &inputs[1], &inputs[2], &inputs[3], cdf)
}

#[polars_expr(output_type = Float64)]
fn stats_randint_sf_expr(inputs: &[Series]) -> PolarsResult<Series> {
    broadcast4_series(inputs[0].name().as_str(), &inputs[0], &inputs[1], &inputs[2], &inputs[3], sf)
}

#[polars_expr(output_type = Int64)]
fn stats_randint_ppf_expr(inputs: &[Series]) -> PolarsResult<Series> {
    broadcast4_series(inputs[0].name().as_str(), &inputs[0], &inputs[1], &inputs[2], &inputs[3], ppf)
}

#[polars_expr(output_type = Int64)]
fn stats_randint_isf_expr(inputs: &[Series]) -> PolarsResult<Series> {
    broadcast4_series(inputs[0].name().as_str(), &inputs[0], &inputs[1], &inputs[2], &inputs[3], isf)
}

#[polars_expr(output_type = Int64)]
fn stats_randint_median_expr(inputs: &[Series]) -> PolarsResult<Series> {
    broadcast3_series(inputs[0].name().as_str(), &inputs[0], &inputs[1], &inputs[2], median)
}

#[polars_expr(output_type = Float64)]
fn stats_randint_mean_expr(inputs: &[Series]) -> PolarsResult<Series> {
    broadcast3_series(inputs[0].name().as_str(), &inputs[0], &inputs[1], &inputs[2], mean)
}

#[polars_expr(output_type = Float64)]
fn stats_randint_var_expr(inputs: &[Series]) -> PolarsResult<Series> {
    broadcast3_series(inputs[0].name().as_str(), &inputs[0], &inputs[1], &inputs[2], var)
}

#[polars_expr(output_type = Float64)]
fn stats_randint_std_expr(inputs: &[Series]) -> PolarsResult<Series> {
    broadcast3_series(inputs[0].name().as_str(), &inputs[0], &inputs[1], &inputs[2], std)
}

#[polars_expr(output_type = Int64)]
fn stats_randint_interval_low_expr(inputs: &[Series]) -> PolarsResult<Series> {
    broadcast4_series(
        inputs[0].name().as_str(), &inputs[0], &inputs[1], &inputs[2], &inputs[3],
        |confidence: f64, low: i64, high: i64, loc: i64| {
            if confidence < 0.0 || confidence > 1.0 || !(confidence.is_finite()) {
                return Err(PMFError::value("Parameter 'confidence' must be within the interval [0; 1]."));
            }
            ppf((1.0 - confidence) / 2.0, low, high, loc)
        },
    )
}

#[polars_expr(output_type = Int64)]
fn stats_randint_interval_high_expr(inputs: &[Series]) -> PolarsResult<Series> {
    broadcast4_series(
        inputs[0].name().as_str(), &inputs[0], &inputs[1], &inputs[2], &inputs[3],
        |confidence: f64, low: i64, high: i64, loc: i64| {
            if confidence < 0.0 || confidence > 1.0 || !(confidence.is_finite()) {
                return Err(PMFError::value("Parameter 'confidence' must be within the interval [0; 1]."));
            }
            isf((1.0 - confidence) / 2.0, low, high, loc)
        },
    )
}
