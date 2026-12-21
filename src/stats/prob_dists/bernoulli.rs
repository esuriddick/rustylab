//-----------------------------------------------------------------------------#
// ---- CRATES (PYTHON)
//-----------------------------------------------------------------------------#
use pyo3::prelude::*;
use pyo3_polars::PySeries;
use pyo3_polars::derive::polars_expr;
use crate::pyerr::{PMFError, PMFResult};
use crate::utils::{
    Arg, rvs_detach, broadcast2, broadcast2_series, broadcast3, broadcast3_pair, broadcast3_series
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
// ---- BERNOULLI DISTRIBUTION
//-----------------------------------------------------------------------------#

// RUST
//-----------------------------------------------------------------------------#
pub fn rvs(p: f64, loc: i64, size: usize, random_state: Option<u64>) -> PMFResult<Vec<i64>> {
    // Input(s)
    if p < 0.0 || p > 1.0 || !(p.is_finite()) {
        return Err(PMFError::value("Parameter 'p' must be within the interval [0; 1]."));
    }

    if size == 0 {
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

/// One Bernoulli draw, keyed by `index` rather than by position in a stream.
///
/// The value depends only on this row's own `(p, loc, base_seed, index)`, so it
/// survives however Polars decides to split, reorder or slice the column - and it does
/// split: under the streaming engine an elementwise plugin is called once per morsel,
/// out of order. `splitmix64` is a bijection, so distinct indices give distinct,
/// decorrelated seeds.
///
/// This is deliberately *not* the seeding `rvs` uses, which walks one sequential stream
/// per `CHUNK_SIZE` chunk. Landing on the j-th variate of such a stream means drawing
/// and discarding the `j % CHUNK_SIZE` before it, and the stream is only well defined
/// when `p` and `loc` are constant down the whole column - which the expression form
/// does not require. Seed reproducibility therefore holds *within* each form, never
/// across them.
fn rvs_at(p: f64, loc: i64, base_seed: u64, index: u64) -> PMFResult<i64> {
    // Input(s)
    if p < 0.0 || p > 1.0 || !(p.is_finite()) {
        return Err(PMFError::value("Parameter 'p' must be within the interval [0; 1]."));
    }

    // Engine
    let mut rng: Rng = Rng::with_seed(splitmix64(base_seed ^ splitmix64(index)));

    // `rng.f64()` is drawn from [0; 1), so `p == 0.0` never fires and `p == 1.0` always
    // does: the two edge cases `rvs` special-cases need no branch of their own here.
    let draw: i64 = (rng.f64() < p) as i64;

    // Output(s)
    return Ok(draw + loc);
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
/// # Random Variates [rvs]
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
/// ## Polars
/// Unlike every other function in this module, `p` and `loc` are scalars here: `size`
/// already says how many variates to draw, so a Series-valued parameter would be a second,
/// conflicting way to spell the same thing. To draw one variate per row of a frame - each
/// with that row's own `p` and `loc` - use the expression form, where the frame supplies
/// the length:
///
/// ```python
/// >>> import polars as pl
/// >>> from rustylab import expr
/// >>> (pl.LazyFrame({"p": [0.25, 0.5, 0.75, 1.0]})
/// ...     .with_columns(draw = expr.stats.bernoulli.rvs("p", random_state = 123))
/// ...     .collect())
/// ```
///
/// `bernoulli.rvs` and `expr.stats.bernoulli.rvs` do **not** produce the same values for the same
/// `random_state`, and cannot be made to. The function `bernoulli.rvs` walks one sequential stream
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
/// df = pl.DataFrame({"site": ["A"]*4 + ["B"]*4, "p": [0.5]*8})
/// df.with_columns(draw = expr.stats.bernoulli.rvs("p", random_state=404).over("site"))
/// ```
///
/// ```
/// ┌──────┬─────┬──────┐
/// │ site ┆ p   ┆ draw │
/// ╞══════╪═════╪══════╡
/// │ A    ┆ 0.5 ┆ 0    │
/// │ A    ┆ 0.5 ┆ 1    │
/// │ A    ┆ 0.5 ┆ 0    │
/// │ A    ┆ 0.5 ┆ 1    │
/// │ B    ┆ 0.5 ┆ 0    │  ← site B is a carbon copy of site A
/// │ B    ┆ 0.5 ┆ 1    │
/// │ B    ┆ 0.5 ┆ 0    │
/// │ B    ┆ 0.5 ┆ 1    │
/// └──────┴─────┴──────┘
/// ```
///
/// `group_by().agg()` does the same thing — `A` and `B` both receive `[0, 1, 0, 1]`.
/// Two sites you meant to simulate independently are perfectly correlated, and nothing
/// errors.
///
/// In order to fix this, add a global row index before grouping and pass it as `index`:
///
/// ```python
/// df.with_row_index("row").with_columns(
///     draw = expr.stats.bernoulli.rvs("p", random_state=404, index="row").over("site")
/// )
/// ```
///
/// ```
/// ┌─────┬──────┬─────┬──────┐
/// │ row ┆ site ┆ p   ┆ draw │
/// ╞═════╪══════╪═════╪══════╡
/// │ 0   ┆ A    ┆ 0.5 ┆ 0    │
/// │ 1   ┆ A    ┆ 0.5 ┆ 1    │
/// │ 2   ┆ A    ┆ 0.5 ┆ 0    │
/// │ 3   ┆ A    ┆ 0.5 ┆ 1    │
/// │ 4   ┆ B    ┆ 0.5 ┆ 1    │  ← independent now
/// │ 5   ┆ B    ┆ 0.5 ┆ 0    │
/// │ 6   ┆ B    ┆ 0.5 ┆ 1    │
/// │ 7   ┆ B    ┆ 0.5 ┆ 0    │
/// └─────┴──────┴─────┴──────┘
/// ```
///
/// And for `agg`, with `with_row_index` before the `group_by`:
///
/// ```python
/// df.with_row_index("row").group_by("site", maintain_order=True).agg(
///     draws = expr.stats.bernoulli.rvs("p", random_state=404, index="row")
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
/// slicing. It is *not* equal to `stats.bernoulli.rvs` with the same `random_state`: the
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
/// * [Bernoulli Distribution](https://en.wikipedia.org/wiki/Bernoulli_distribution)
#[pyfunction(name = "rvs")]
#[pyo3(signature = (p, loc = 0, size = 1, random_state = None))]
pub fn rvs_py(py: Python<'_>, p: f64, loc: i64, size: usize, random_state: Option<u64>) -> PMFResult<PySeries> {
    let result: Vec<i64> = rvs_detach(py, size, || rvs(p, loc, size, random_state))?;
    return Ok(vec_to_pyseries("bernoulli", result));
}

/// # Probability Mass Function [pmf]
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
// tex: f(k\mid p,\mathrm{loc})=\begin{cases}1-p, & k-\mathrm{loc}=0\\p, & k-\mathrm{loc}=1\\0, & \text{otherwise}\end{cases}
/// ![bernoulli.pmf(k, p, loc)](https://codeberg.org/esuriddick/rustylab/raw/branch/main/images/equations/cdb4f65de4cbb668.svg)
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
#[pyo3(signature = (k, p, loc = Arg::Scalar(0)))]
#[pyo3(text_signature = "(k, p, loc=0)")]
pub fn pmf_py(py: Python<'_>, k: Arg<i64>, p: Arg<f64>, loc: Arg<i64>) -> PyResult<Py<PyAny>> {
    broadcast3(py, k, p, loc, pmf)
}

/// # Cumulative Distribution Function [cdf]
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
// tex: F(k\mid p,\mathrm{loc})=\begin{cases}0, & k<\mathrm{loc}\\1-p, & k=\mathrm{loc}\\1, & \text{otherwise}\end{cases}
/// ![bernoulli.cdf(k, p, loc)](https://codeberg.org/esuriddick/rustylab/raw/branch/main/images/equations/baea4d1054c8139a.svg)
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
#[pyo3(signature = (k, p, loc = Arg::Scalar(0)))]
#[pyo3(text_signature = "(k, p, loc=0)")]
pub fn cdf_py(py: Python<'_>, k: Arg<i64>, p: Arg<f64>, loc: Arg<i64>) -> PyResult<Py<PyAny>> {
    broadcast3(py, k, p, loc, cdf)
}

/// # Survival Function [sf]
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
// tex: S(k\mid p,\mathrm{loc})=\begin{cases}1, & k<\mathrm{loc}\\p, & k=\mathrm{loc}\\0, & \text{otherwise}\end{cases}
/// ![bernoulli.sf(k, p, loc)](https://codeberg.org/esuriddick/rustylab/raw/branch/main/images/equations/2f8c61b8aab3fb7d.svg)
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
#[pyo3(signature = (k, p, loc = Arg::Scalar(0)))]
#[pyo3(text_signature = "(k, p, loc=0)")]
pub fn sf_py(py: Python<'_>, k: Arg<i64>, p: Arg<f64>, loc: Arg<i64>) -> PyResult<Py<PyAny>> {
    broadcast3(py, k, p, loc, sf)
}

/// # Percent-Point Function [ppf]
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
// tex: F^{-1}(q\mid p,\mathrm{loc})=\min\{k\in\{\mathrm{loc},\mathrm{loc}+1\}:P(X\le k)\ge q\}
/// ![bernoulli.ppf(q, p, loc)](https://codeberg.org/esuriddick/rustylab/raw/branch/main/images/equations/55e1ca22960143c7.svg)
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
#[pyo3(signature = (q, p, loc = Arg::Scalar(0)))]
#[pyo3(text_signature = "(q, p, loc=0)")]
pub fn ppf_py(py: Python<'_>, q: Arg<f64>, p: Arg<f64>, loc: Arg<i64>) -> PyResult<Py<PyAny>> {
    broadcast3(py, q, p, loc, ppf)
}

/// # Inverse Survival Function [isf]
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
// tex: S^{-1}(q\mid p,\mathrm{loc})=\begin{cases}\mathrm{loc}+1, & q<p\\\mathrm{loc}, & q\ge p\end{cases}
/// ![bernoulli.isf(q, p, loc)](https://codeberg.org/esuriddick/rustylab/raw/branch/main/images/equations/a07b034b87f06c6c.svg)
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
#[pyo3(signature = (q, p, loc = Arg::Scalar(0)))]
#[pyo3(text_signature = "(q, p, loc=0)")]
pub fn isf_py(py: Python<'_>, q: Arg<f64>, p: Arg<f64>, loc: Arg<i64>) -> PyResult<Py<PyAny>> {
    broadcast3(py, q, p, loc, isf)
}

/// # Median [median]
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
// tex: m=\min\{k\in\{\mathrm{loc},\mathrm{loc}+1\}:P(X\le k)\ge 1/2\}
/// ![bernoulli.median(p, loc)](https://codeberg.org/esuriddick/rustylab/raw/branch/main/images/equations/d3e3dfa75eacfac3.svg)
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
#[pyo3(signature = (p, loc = Arg::Scalar(0)))]
#[pyo3(text_signature = "(p, loc=0)")]
pub fn median_py(py: Python<'_>, p: Arg<f64>, loc: Arg<i64>) -> PyResult<Py<PyAny>> {
    broadcast2(py, p, loc, median)
}

/// # Mean [mean]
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
// tex: \mathbb{E}[X]=p+\mathrm{loc}
/// ![bernoulli.mean(p, loc)](https://codeberg.org/esuriddick/rustylab/raw/branch/main/images/equations/e6e1367fa3b3b4bc.svg)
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
#[pyo3(signature = (p, loc = Arg::Scalar(0)))]
#[pyo3(text_signature = "(p, loc=0)")]
pub fn mean_py(py: Python<'_>, p: Arg<f64>, loc: Arg<i64>) -> PyResult<Py<PyAny>> {
    broadcast2(py, p, loc, mean)
}

/// # Variance [var]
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
// tex: \sigma^2(X)=p(1-p)
/// ![bernoulli.var(p, loc)](https://codeberg.org/esuriddick/rustylab/raw/branch/main/images/equations/59a6e4dfb9ed82aa.svg)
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
#[pyo3(signature = (p, loc = Arg::Scalar(0)))]
#[pyo3(text_signature = "(p, loc=0)")]
pub fn var_py(py: Python<'_>, p: Arg<f64>, loc: Arg<i64>) -> PyResult<Py<PyAny>> {
    broadcast2(py, p, loc, var)
}

/// # Standard Deviation [std]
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
// tex: \sigma(X)=\sqrt{p(1-p)}
/// ![bernoulli.std(p, loc)](https://codeberg.org/esuriddick/rustylab/raw/branch/main/images/equations/cf21f1390de9ba51.svg)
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
#[pyo3(signature = (p, loc = Arg::Scalar(0)))]
#[pyo3(text_signature = "(p, loc=0)")]
pub fn std_py(py: Python<'_>, p: Arg<f64>, loc: Arg<i64>) -> PyResult<Py<PyAny>> {
    broadcast2(py, p, loc, std)
}

/// # Confidence Interval [interval]
/// Computes the central confidence interval for a Bernoulli distribution.
///
/// Given a confidence level `confidence`, success probability `p`,
/// and an optional location shift `loc`, this function returns the
/// smallest integer interval `[L, U]` such that:
///
// tex: P(L\leq X\leq U)\geq\mathrm{confidence}
/// ![Confidence interval](https://codeberg.org/esuriddick/rustylab/raw/branch/main/images/equations/24eb196517a53257.svg)
/// 
/// ## Mathematical Definition
/// 
/// For a Bernoulli(`p`) distribution with optional location shift `loc`,
/// the central confidence interval is defined as:
///
// tex: [L,U]=\left[F^{-1}\!\left(\tfrac{\alpha}{2}\mid p,\mathrm{loc}\right),F^{-1}\!\left(1-\tfrac{\alpha}{2}\mid p,\mathrm{loc}\right)\right],\quad\alpha=1-\mathrm{confidence}
/// ![bernoulli.interval(confidence, p, loc)](https://codeberg.org/esuriddick/rustylab/raw/branch/main/images/equations/47883e65a1c6fd2b.svg)
///
/// Where `F⁻¹(q | p, loc)` is the Bernoulli quantile function (PPF).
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
/// ## Expression
/// A struct column with fields `lower` and `upper`.
///
/// ## References
/// * [Bernoulli Distribution](https://en.wikipedia.org/wiki/Bernoulli_distribution)
/// * [Confidence Interval](https://en.wikipedia.org/wiki/Confidence_interval)
/// * [Quantile Function](https://en.wikipedia.org/wiki/Quantile_function)
#[pyfunction(name = "interval")]
#[pyo3(signature = (confidence, p, loc = Arg::Scalar(0)))]
#[pyo3(text_signature = "(confidence, p, loc=0)")]
pub fn interval_py(py: Python<'_>, confidence: Arg<f64>, p: Arg<f64>, loc: Arg<i64>) -> PyResult<Py<PyAny>> {
    broadcast3_pair(py, confidence, p, loc, interval)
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
fn stats_bernoulli_rvs_expr(inputs: &[Series], kwargs: RvsKwargs) -> PolarsResult<Series> {
    // Drawn once per call, so an unseeded expression is still random even when Polars
    // calls the plugin once per streaming morsel. A seeded one keys off `inputs[2]`,
    // the row index, so the split does not matter.
    let base_seed: u64 = kwargs
        .random_state
        .map(|s: i64| s as u64)
        .unwrap_or_else(|| fastrand::u64(..));
    broadcast3_series(
        inputs[0].name().as_str(),
        &inputs[0],
        &inputs[1],
        &inputs[2],
        move |p: f64, loc: i64, index: u64| rvs_at(p, loc, base_seed, index),
    )
}

#[polars_expr(output_type = Float64)]
fn stats_bernoulli_pmf_expr(inputs: &[Series]) -> PolarsResult<Series> {
    broadcast3_series(inputs[0].name().as_str(), &inputs[0], &inputs[1], &inputs[2], pmf)
}

#[polars_expr(output_type = Float64)]
fn stats_bernoulli_cdf_expr(inputs: &[Series]) -> PolarsResult<Series> {
    broadcast3_series(inputs[0].name().as_str(), &inputs[0], &inputs[1], &inputs[2], cdf)
}

#[polars_expr(output_type = Float64)]
fn stats_bernoulli_sf_expr(inputs: &[Series]) -> PolarsResult<Series> {
    broadcast3_series(inputs[0].name().as_str(), &inputs[0], &inputs[1], &inputs[2], sf)
}

#[polars_expr(output_type = Int64)]
fn stats_bernoulli_ppf_expr(inputs: &[Series]) -> PolarsResult<Series> {
    broadcast3_series(inputs[0].name().as_str(), &inputs[0], &inputs[1], &inputs[2], ppf)
}

#[polars_expr(output_type = Int64)]
fn stats_bernoulli_isf_expr(inputs: &[Series]) -> PolarsResult<Series> {
    broadcast3_series(inputs[0].name().as_str(), &inputs[0], &inputs[1], &inputs[2], isf)
}

#[polars_expr(output_type = Int64)]
fn stats_bernoulli_median_expr(inputs: &[Series]) -> PolarsResult<Series> {
    broadcast2_series(inputs[0].name().as_str(), &inputs[0], &inputs[1], median)
}

#[polars_expr(output_type = Float64)]
fn stats_bernoulli_mean_expr(inputs: &[Series]) -> PolarsResult<Series> {
    broadcast2_series(inputs[0].name().as_str(), &inputs[0], &inputs[1], mean)
}

#[polars_expr(output_type = Float64)]
fn stats_bernoulli_var_expr(inputs: &[Series]) -> PolarsResult<Series> {
    broadcast2_series(inputs[0].name().as_str(), &inputs[0], &inputs[1], var)
}

#[polars_expr(output_type = Float64)]
fn stats_bernoulli_std_expr(inputs: &[Series]) -> PolarsResult<Series> {
    broadcast2_series(inputs[0].name().as_str(), &inputs[0], &inputs[1], std)
}

#[polars_expr(output_type = Int64)]
fn stats_bernoulli_interval_low_expr(inputs: &[Series]) -> PolarsResult<Series> {
    broadcast3_series(
        inputs[0].name().as_str(), &inputs[0], &inputs[1], &inputs[2],
        |confidence: f64, p: f64, loc: i64| {
            // Kept explicitly: `ppf` only rejects q outside [0; 1], and
            // (1 - confidence) / 2 stays in range for confidence down to -1.
            if confidence < 0.0 || confidence > 1.0 || !(confidence.is_finite()) {
                return Err(PMFError::value("Parameter 'confidence' must be within the interval [0; 1]."));
            }
            ppf((1.0 - confidence) / 2.0, p, loc)
        },
    )
}

#[polars_expr(output_type = Int64)]
fn stats_bernoulli_interval_high_expr(inputs: &[Series]) -> PolarsResult<Series> {
    broadcast3_series(
        inputs[0].name().as_str(), &inputs[0], &inputs[1], &inputs[2],
        |confidence: f64, p: f64, loc: i64| {
            // Kept explicitly: `isf` only rejects q outside [0; 1], and
            // (1 - confidence) / 2 stays in range for confidence down to -1.
            if confidence < 0.0 || confidence > 1.0 || !(confidence.is_finite()) {
                return Err(PMFError::value("Parameter 'confidence' must be within the interval [0; 1]."));
            }
            isf((1.0 - confidence) / 2.0, p, loc)
        },
    )
}
