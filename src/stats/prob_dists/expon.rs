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
use core::f64::consts::LN_2;
use polars::prelude::*;
use serde::Deserialize;
use rayon::prelude::*;
use fastrand::Rng;
use crate::constants::{CHUNK_SIZE};
use crate::utils::{vec_to_pyseries, splitmix64, ziggurat_exponential, neg_ln_dd, two_prod, two_sum};

//-----------------------------------------------------------------------------#
// ---- EXPONENTIAL DISTRIBUTION
//-----------------------------------------------------------------------------#

// RUST
//-----------------------------------------------------------------------------#
pub fn rvs(loc: f64, scale: f64, size: usize, random_state: Option<u64>) -> PMFResult<Vec<f64>> {
    // Input(s)
    if !(loc.is_finite()) {
        return Err(PMFError::value("Parameter 'loc' must be a finite value."));
    }

    if scale < 0.0 || !(scale.is_finite()) {
        return Err(PMFError::value("Parameter 'scale' must be ≥ 0 and finite."));
    }

    if size == 0 {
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
        result = vec![0.0_f64; size];
        result
            .par_chunks_mut(CHUNK_SIZE)
            .enumerate()
            .for_each(|(chunk_idx, chunk)| {
                let seed: u64 = splitmix64(base_seed.wrapping_add(chunk_idx as u64));
                let mut rng: Rng = Rng::with_seed(seed);
                for val in chunk.iter_mut() {
                    *val = loc + scale * ziggurat_exponential(&mut rng);
                }
            });
    };
    
    // Output(s)
    return Ok(result);
}

/// One exponential draw, keyed by `index` rather than by position in a stream.
///
/// The value depends only on this row's own `(loc, scale, base_seed, index)`, so it
/// survives however Polars splits, reorders or slices the column - and it does split:
/// under the streaming engine an elementwise plugin is called once per morsel, out of
/// order. `splitmix64` is a bijection, so distinct indices give distinct, decorrelated
/// seeds.
///
/// This is deliberately *not* the seeding `rvs` uses, which walks one sequential stream
/// per `CHUNK_SIZE` chunk; the j-th variate of such a stream is unreachable without
/// drawing the j-1 before it, and the stream is only well defined when `loc` and
/// `scale` are constant down the whole column - which the expression form does not
/// require. Seed reproducibility therefore holds *within* each form, never across them.
fn rvs_at(loc: f64, scale: f64, base_seed: u64, index: u64) -> PMFResult<f64> {
    // Input(s)
    if !(loc.is_finite()) {
        return Err(PMFError::value("Parameter 'loc' must be a finite value."));
    }

    if scale < 0.0 || !(scale.is_finite()) {
        return Err(PMFError::value("Parameter 'scale' must be ≥ 0 and finite."));
    }

    // Engine
    // Mirrors `rvs`: a degenerate scale is answered without touching the generator.
    if scale == 0.0 {
        return Ok(loc);
    }

    let mut rng: Rng = Rng::with_seed(splitmix64(base_seed ^ splitmix64(index)));
    let result: f64 = loc + scale * ziggurat_exponential(&mut rng);

    // Output(s)
    return Ok(result);
}

pub fn pdf(x: f64, loc: f64, scale: f64) -> PMFResult<f64> {
    // Input(s)
    if !(x.is_finite()) {
        return Err(PMFError::value("Parameter 'x' must be a finite value."));
    }

    if !(loc.is_finite()) {
        return Err(PMFError::value("Parameter 'loc' must be a finite value."));
    }

    if scale <= 0.0 || scale.is_nan() {
        return Err(PMFError::value("Parameter 'scale' must be > 0 and not missing."));
    }
    // Engine
    let z: f64 = if scale == f64::INFINITY {
        0.0
    } else {
        (x - loc) / scale
    };

    let result: f64 = if x.is_nan() {
        f64::NAN
    } else if z < 0.0 {
        0.0
    } else {
        let e: f64 = (-z).exp();

        // Safeguard: true density underflows the smallest representable positive f64
        if e > f64::MIN_POSITIVE {
            e / scale
        } else {
            (-z - scale.ln()).exp()
        }
    };

    // Output(s)
    return Ok(result);
}

pub fn cdf(x: f64, loc: f64, scale: f64) -> PMFResult<f64> {
    // Input(s)
    if !(x.is_finite()) {
        return Err(PMFError::value("Parameter 'x' must be a finite value."));
    }

    if !(loc.is_finite()) {
        return Err(PMFError::value("Parameter 'loc' must be a finite value."));
    }

    if scale <= 0.0 || scale.is_nan() {
        return Err(PMFError::value("Parameter 'scale' must be > 0 and not missing."));
    }

    // Engine
    let z: f64 = (x - loc) / scale;

    let result: f64 = if z <= 0.0 {
        0.0
    } else {
        -((-z).exp_m1())
    };

    // Output(s)
    return Ok(result);
}

pub fn sf(x: f64, loc: f64, scale: f64) -> PMFResult<f64> {
    // Input(s)
    if !(x.is_finite()) {
        return Err(PMFError::value("Parameter 'x' must be a finite value."));
    }

    if !(loc.is_finite()) {
        return Err(PMFError::value("Parameter 'loc' must be a finite value."));
    }

    if scale <= 0.0 || scale.is_nan() {
        return Err(PMFError::value("Parameter 'scale' must be > 0 and not missing."));
    }

    // Engine
    let z: f64 = (x - loc) / scale;

    let result: f64 = if z <= 0.0 {
        1.0
    } else {
        (-z).exp()
    };

    // Output(s)
    return Ok(result);
}

pub fn ppf(q: f64, loc: f64, scale: f64) -> PMFResult<f64> {
    // Input(s)
    if q < 0.0 || q > 1.0 || !(q.is_finite()) {
        return Err(PMFError::value("Parameter 'q' must be within the interval [0; 1]."));
    }

    if !(loc.is_finite()) {
        return Err(PMFError::value("Parameter 'loc' must be a finite value."));
    }

    if scale <= 0.0 || scale.is_nan() {
        return Err(PMFError::value("Parameter 'scale' must be > 0 and not missing."));
    }

    // Engine
    let result: f64 = if q == 0.0 {
        loc
    } else if q == 1.0 || scale == f64::INFINITY {
        f64::INFINITY
    } else {
        let t: (f64, f64) = neg_ln_dd(two_sum(1.0, -q));
        let (p, p_err): (f64, f64) = two_prod(t.0, scale);
        let (s, s_err): (f64, f64) = two_sum(p, loc);
        s + ((s_err + p_err) + t.1 * scale)
    };

    // Output(s)
    return Ok(result);
}

pub fn isf(q: f64, loc: f64, scale: f64) -> PMFResult<f64> {
    // Input(s)
    if q < 0.0 || q > 1.0 || !(q.is_finite()) {
        return Err(PMFError::value("Parameter 'q' must be within the interval [0; 1]."));
    }

    if !(loc.is_finite()) {
        return Err(PMFError::value("Parameter 'loc' must be a finite value."));
    }

    if scale <= 0.0 || scale.is_nan() {
        return Err(PMFError::value("Parameter 'scale' must be > 0 and not missing."));
    }

    // Engine
    let result: f64 = if q == 1.0 {
        loc
    } else if q == 0.0 || scale == f64::INFINITY {
        f64::INFINITY
    } else {
        let t: (f64, f64) = neg_ln_dd((q, 0.0));
        let (p, p_err): (f64, f64) = two_prod(t.0, scale);
        let (s, s_err): (f64, f64) = two_sum(p, loc);
        s + ((s_err + p_err) + t.1 * scale)
    };

    // Output(s)
    return Ok(result);
}

pub fn median(loc: f64, scale: f64) -> PMFResult<f64> {
    // Input(s)
    if !(loc.is_finite()) {
        return Err(PMFError::value("Parameter 'loc' must be a finite value."));
    }

    if scale <= 0.0 || scale.is_nan() {
        return Err(PMFError::value("Parameter 'scale' must be > 0 and not missing."));
    }

    // Engine
    let result: f64 = LN_2.mul_add(scale, loc);

    // Output(s)
    return Ok(result);
}

pub fn mean(loc: f64, scale: f64) -> PMFResult<f64> {
    // Input(s)
    if !(loc.is_finite()) {
        return Err(PMFError::value("Parameter 'loc' must be a finite value."));
    }

    if scale <= 0.0 || scale.is_nan() {
        return Err(PMFError::value("Parameter 'scale' must be > 0 and not missing."));
    }

    // Engine
    let result: f64 = loc + scale;

    // Output(s)
    return Ok(result);
}

pub fn var(_loc: f64, scale: f64) -> PMFResult<f64> {
    // Input(s)
    if scale <= 0.0 || scale.is_nan() {
        return Err(PMFError::value("Parameter 'scale' must be > 0 and not missing."));
    }

    // Engine
    let result: f64 = scale * scale;

    // Output(s)
    return Ok(result);
}

pub fn std(_loc: f64, scale: f64) -> PMFResult<f64> {
    // Input(s)
    if scale <= 0.0 || scale.is_nan() {
        return Err(PMFError::value("Parameter 'scale' must be > 0 and not missing."));
    }

    // Engine
    let result: f64 = scale;

    // Output(s)
    return Ok(result);
}

pub fn interval(confidence: f64, loc: f64, scale: f64) -> PMFResult<(f64, f64)> {
    // Input(s)
    if confidence < 0.0 || confidence > 1.0 || !(confidence.is_finite()) {
        return Err(PMFError::value("Parameter 'confidence' must be within the interval [0; 1]."));
    }

    if !(loc.is_finite()) {
        return Err(PMFError::value("Parameter 'loc' must be a finite value."));
    }

    if scale <= 0.0 || scale.is_nan() {
        return Err(PMFError::value("Parameter 'scale' must be > 0 and not missing."));
    }

    // Engine
    let lower_q: f64 = (1.0 - confidence) / 2.0;
    let lower: f64 = ppf(lower_q, loc, scale)?;
    let upper: f64 = isf(lower_q, loc, scale)?;
    let result: (f64, f64) = (lower, upper);

    // Output(s)
    return Ok(result);
}

// PYTHON
//-----------------------------------------------------------------------------#
/// # Random Variates [rvs]
/// Generates random variates from the exponential distribution with rate parameter `1/scale`,
/// shifted by `loc`.
///
/// The exponential distribution is a continuous probability distribution commonly used to model
/// the time between events in a Poisson process, such as the lifetime of components or the
/// arrival time of customers. It is memoryless, meaning the probability of an event occurring
/// in the next interval is independent of how much time has already elapsed.
///
/// The returned values are sampled using a modified version of the Ziggurat method.
/// 
/// ## Arguments
/// * `loc` — Location parameter to shift the distribution (default: 0).
/// * `scale` — Scale parameter (θ = 1/λ) that defines the mean of the distribution (default: 1).
/// * `size` — Number of random variates to generate (default: 1).
/// * `random_state` — Seed for reproducible sampling (default: None).
///
/// ## Returns
/// A Polars Series of length `size` containing independent exponential random variates with rate `1/scale`,
/// shifted by `loc`. If `scale` is 0, the output is a Polars Series of `loc` values.
/// 
/// ## Examples
/// ```
/// >>> from rustylab.stats import expon
/// 
/// >>> expon.rvs(0, 1, 5, 123).to_list()
/// [2.7938613732359556,
/// 0.813505434786042,
/// 0.5854391226485987,
/// 0.09099264060173368,
/// 1.6999775197620859]
///
/// >>> expon.rvs(1, random_state = 123).to_list()
/// [3.7938613732359556]
///
/// >>> expon.rvs(0, 2, random_state = 123).to_list()
/// [5.587722746471911]
/// ```
/// 
/// ## Polars
/// Unlike every other function in this module, `loc` and `scale` are scalars here: `size`
/// already says how many variates to draw, so a Series-valued parameter would be a second,
/// conflicting way to spell the same thing. To draw one variate per row of a frame - each
/// with that row's own `loc` and `scale` - use the expression form, where the frame supplies
/// the length:
///
/// ```python
/// >>> import polars as pl
/// >>> from rustylab import expr
/// >>> (pl.LazyFrame({"loc": [1, 2, 3, 10]})
/// ...     .with_columns(draw = expr.stats.expon.rvs("loc", random_state = 123))
/// ...     .collect())
/// ```
///
/// `expon.rvs` and `expr.stats.expon.rvs` do **not** produce the same values for the same
/// `random_state`, and cannot be made to. The function `expon.rvs` walks one sequential stream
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
/// df = pl.DataFrame({"site": ["A"]*4 + ["B"]*4, "loc": [2]*8})
/// df.with_columns(draw = expr.stats.expon.rvs("loc", random_state=404).over("site"))
/// ```
///
/// ```
/// ┌──────┬──────┬─────────────┐
/// │ site ┆ loc  ┆  draw       │
/// ╞══════╪══════╪═════════════╡
/// │ A    ┆  2   ┆  2.576714   │
/// │ A    ┆  2   ┆  3.06795    │
/// │ A    ┆  2   ┆  2.257617   │
/// │ A    ┆  2   ┆  2.64554    │
/// │ B    ┆  2   ┆  2.576714   │  ← site B is a carbon copy of site A
/// │ B    ┆  2   ┆  3.06795    │
/// │ B    ┆  2   ┆  2.257617   │
/// │ B    ┆  2   ┆  2.64554    │
/// └──────┴──────┴─────────────┘
/// ```
///
/// `group_by().agg()` does the same thing — `A` and `B` both receive `[2.576714, 3.06795, 2.257617, 2.64554]`.
/// Two sites you meant to simulate independently are perfectly correlated, and nothing
/// errors.
///
/// In order to fix this, add a global row index before grouping and pass it as `index`:
///
/// ```python
/// df.with_row_index("row").with_columns(
///     draw = expr.stats.expon.rvs("loc", random_state=404, index="row").over("site")
/// )
/// ```
///
/// ```
/// ┌─────┬──────┬──────┬─────────────┐
/// │ row ┆ site ┆ loc  ┆  draw       │
/// ╞═════╪══════╪══════╪═════════════╡
/// │ 0   ┆ A    ┆  2   ┆  2.576714   │
/// │ 1   ┆ A    ┆  2   ┆  3.06795    │
/// │ 2   ┆ A    ┆  2   ┆  2.257617   │
/// │ 3   ┆ A    ┆  2   ┆  2.64554    │
/// │ 4   ┆ B    ┆  2   ┆  2.31593    │  ← independent now
/// │ 5   ┆ B    ┆  2   ┆  2.130126   │
/// │ 6   ┆ B    ┆  2   ┆  2.3231     │
/// │ 7   ┆ B    ┆  2   ┆  3.860292   │
/// └─────┴──────┴──────┴─────────────┘
/// ```
///
/// And for `agg`, with `with_row_index` before the `group_by`:
///
/// ```python
/// df.with_row_index("row").group_by("site", maintain_order=True).agg(
///     draws = expr.stats.expon.rvs("loc", random_state=404, index="row")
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
/// slicing. It is *not* equal to `stats.expon.rvs` with the same `random_state`: the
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
/// * [Exponential Distribution](https://en.wikipedia.org/wiki/Exponential_distribution)
/// * [Ziggurat Algorithm](https://en.wikipedia.org/wiki/Ziggurat_algorithm)
/// * [The Ziggurat Method for Generating Random Variables](https://doi.org/10.18637/jss.v005.i08)
/// * [A modified ziggurat algorithm for generating exponentially- and normally-distributed pseudorandom numbers](https://doi.org/10.48550/arXiv.1403.6870)
/// * [Python implementation of the modified Ziggurat algorithm](https://pypi.org/project/fast_prng/)
/// * [Python implementation - License](https://opensource.org/license/MIT)
#[pyfunction(name = "rvs")]
#[pyo3(signature = (loc = 0.0, scale = 1.0, size = 1, random_state = None))]
pub fn rvs_py(py: Python<'_>, loc: f64, scale: f64, size: usize, random_state: Option<u64>) -> PMFResult<PySeries> {
    let result: Vec<f64> = rvs_detach(py, size, || rvs(loc, scale, size, random_state))?;
    return Ok(vec_to_pyseries("expon", result));
}

/// # Probability Density Function [pdf]
/// Computes the Probability Density Function (PDF) of the exponential distribution,
/// parameterized by location (`loc`) and scale (`scale`).
///
/// The exponential distribution is a continuous probability distribution commonly used to model
/// the time between events in a Poisson process, such as the lifetime of components or the
/// arrival time of customers. The PDF gives the relative likelihood of the random variable
/// taking a specific value `x`, given the distribution's location (`loc`) and scale (`scale`).
/// The density decays monotonically from its maximum at `x = loc`, at a rate governed by
/// `1/scale`.
///
/// ## Mathematical Definition
/// For an exponential distribution with location `loc` and scale `scale` (θ = 1/λ), the PDF is:
///
// tex: f(x\mid \mathrm{loc},\mathrm{scale})=\frac{1}{\mathrm{scale}}e^{-z},\quad z=\frac{x-\mathrm{loc}}{\mathrm{scale}}\ge 0
/// ![expon.pdf(x, loc, scale)](https://codeberg.org/esuriddick/rustylab/raw/branch/main/images/equations/9d7381c9ec483f94.svg)
///
/// ## Arguments
/// * `x` — Evaluation point of the PDF.
/// * `loc` — Location parameter to shift the distribution (default: 0).
/// * `scale` — Scale parameter (θ = 1/λ) that defines the mean of the distribution (default: 1).
///
/// ## Returns
/// The value of the PDF at `x` for an exponential distribution with location `loc` and scale
/// `scale`.
///
/// ## Examples
/// ```
/// >>> from rustylab.stats import expon
///
/// >>> expon.pdf(1.0)
/// 0.36787944117144233
///
/// >>> expon.pdf(2.0, 0.0, 3.0)
/// 0.17113903967753066
///
/// >>> expon.pdf(7.5, 2.5, 4.0)
/// 0.07162619921504752
/// ```
///
/// ## References
/// * [Exponential Distribution](https://en.wikipedia.org/wiki/Exponential_distribution)
/// * [Probability Density Function](https://en.wikipedia.org/wiki/Probability_density_function)
#[pyfunction(name = "pdf")]
#[pyo3(signature = (x, loc = Arg::Scalar(0.0), scale = Arg::Scalar(1.0)))]
#[pyo3(text_signature = "(x, loc=0.0, scale=1.0)")]
pub fn pdf_py(py: Python<'_>, x: Arg<f64>, loc: Arg<f64>, scale: Arg<f64>) -> PyResult<Py<PyAny>> {
    broadcast3(py, x, loc, scale, pdf)
}

/// # Cumulative Distribution Function [cdf]
/// Computes the Cumulative Distribution Function (CDF) of the exponential distribution,
/// parameterized by location (`loc`) and scale (`scale`).
///
/// The CDF gives the probability that a random variable drawn from the distribution is less
/// than or equal to a value `x`. For the exponential distribution it has a closed form, rising
/// monotonically from `0` at `x = loc` towards `1` as `x` grows, at a rate governed by `1/scale`.
///
/// ## Mathematical Definition
/// For an exponential distribution with location `loc` and scale `scale` (θ = 1/λ), the CDF is:
///
// tex: F(x\mid \mathrm{loc},\mathrm{scale})=1-e^{-z},\quad z=\frac{x-\mathrm{loc}}{\mathrm{scale}}\ge 0
/// ![expon.cdf(x, loc, scale)](https://codeberg.org/esuriddick/rustylab/raw/branch/main/images/equations/b011d1a336101364.svg)
///
/// ## Arguments
/// * `x` — Evaluation point of the CDF.
/// * `loc` — Location parameter to shift the distribution (default: 0).
/// * `scale` — Scale parameter (θ = 1/λ) that defines the mean of the distribution (default: 1).
///
/// ## Returns
/// The value of the CDF at `x` for an exponential distribution with location `loc` and scale
/// `scale`. Returns `0` for `x ≤ loc`.
///
/// ## Examples
/// ```
/// >>> from rustylab.stats import expon
///
/// >>> expon.cdf(1.0)
/// 0.6321205588285577
///
/// >>> expon.cdf(2.0, 0.0, 3.0)
/// 0.486582880967408
///
/// >>> expon.cdf(7.5, 2.5, 4.0)
/// 0.7134952031398099
/// ```
///
/// ## References
/// * [Exponential Distribution](https://en.wikipedia.org/wiki/Exponential_distribution)
/// * [Cumulative Distribution Function](https://en.wikipedia.org/wiki/Cumulative_distribution_function)
#[pyfunction(name = "cdf")]
#[pyo3(signature = (x, loc = Arg::Scalar(0.0), scale = Arg::Scalar(1.0)))]
#[pyo3(text_signature = "(x, loc=0.0, scale=1.0)")]
pub fn cdf_py(py: Python<'_>, x: Arg<f64>, loc: Arg<f64>, scale: Arg<f64>) -> PyResult<Py<PyAny>> {
    broadcast3(py, x, loc, scale, cdf)
}

/// # Survival Function [sf]
/// Computes the Survival Function (SF) of the exponential distribution,
/// parameterized by location (`loc`) and scale (`scale`).
///
/// The Survival Function gives the probability that a random variable drawn from the
/// distribution is **greater than** a value `x`. It is the complement of the CDF and, for
/// the exponential distribution, has a closed form that decays monotonically from `1` at
/// `x = loc` towards `0` as `x` grows, at a rate governed by `1/scale`.
///
/// ## Mathematical Definition
/// For an exponential distribution with location `loc` and scale `scale` (θ = 1/λ), the SF is:
///
// tex: S(x\mid \mathrm{loc},\mathrm{scale})=1-F(x\mid \mathrm{loc},\mathrm{scale})=e^{-z},\quad z=\frac{x-\mathrm{loc}}{\mathrm{scale}}\ge 0
/// ![expon.sf(x, loc, scale)](https://codeberg.org/esuriddick/rustylab/raw/branch/main/images/equations/f8c396c197b5bdcb.svg)
///
/// ## Arguments
/// * `x` — Evaluation point of the SF.
/// * `loc` — Location parameter to shift the distribution (default: 0).
/// * `scale` — Scale parameter (θ = 1/λ) that defines the mean of the distribution (default: 1).
///
/// ## Returns
/// The value of the SF at `x` for an exponential distribution with location `loc` and scale
/// `scale`. Returns `1` for `x ≤ loc`.
///
/// ## Examples
/// ```
/// >>> from rustylab.stats import expon
///
/// >>> expon.sf(1.0)
/// 0.36787944117144233
///
/// >>> expon.sf(2.0, 0.0, 3.0)
/// 0.513417119032592
///
/// >>> expon.sf(7.5, 2.5, 4.0)
/// 0.2865047968601901
/// ```
///
/// ## References
/// * [Exponential Distribution](https://en.wikipedia.org/wiki/Exponential_distribution)
/// * [Survival Function](https://en.wikipedia.org/wiki/Survival_function)
#[pyfunction(name = "sf")]
#[pyo3(signature = (x, loc = Arg::Scalar(0.0), scale = Arg::Scalar(1.0)))]
#[pyo3(text_signature = "(x, loc=0.0, scale=1.0)")]
pub fn sf_py(py: Python<'_>, x: Arg<f64>, loc: Arg<f64>, scale: Arg<f64>) -> PyResult<Py<PyAny>> {
    broadcast3(py, x, loc, scale, sf)
}

/// # Percent-Point Function [ppf]
/// Computes the Percent-Point Function (PPF), i.e. the inverse of the CDF (quantile function),
/// of the exponential distribution, parameterized by location (`loc`) and scale (`scale`).
///
/// The PPF returns the value `x` such that the probability of a random variable drawn from the
/// distribution being less than or equal to `x` equals `q`. For the exponential distribution the
/// inversion is closed form, rising monotonically from `loc` at `q = 0` towards `+∞` as `q`
/// approaches `1`, at a rate governed by `scale`.
///
/// ## Mathematical Definition
/// For an exponential distribution with location `loc` and scale `scale` (θ = 1/λ), the PPF is:
///
// tex: F^{-1}(q\mid \mathrm{loc},\mathrm{scale})=\mathrm{loc}-\mathrm{scale}\ln(1-q)
/// ![expon.ppf(q, loc, scale)](https://codeberg.org/esuriddick/rustylab/raw/branch/main/images/equations/141facbd7a83b9ec.svg)
///
/// ## Arguments
/// * `q` — Target cumulative probability.
/// * `loc` — Location parameter to shift the distribution (default: 0).
/// * `scale` — Scale parameter (θ = 1/λ) that defines the mean of the distribution (default: 1).
///
/// ## Returns
/// The value `x` such that `P(X ≤ x) = q` for an exponential distribution with location `loc` and
/// scale `scale`. Returns `loc` (the lower boundary of the support) for `q = 0` and `+∞` for `q = 1`.
///
/// ## Examples
/// ```
/// >>> from rustylab.stats import expon
///
/// >>> expon.ppf(0.5)
/// 0.6931471805599453
///
/// >>> expon.ppf(0.486582880967408, 0.0, 3.0)
/// 2.0
///
/// >>> expon.ppf(0.95, 2.5, 4.0)
/// 14.48292909421596
/// ```
///
/// ## References
/// * [Exponential Distribution](https://en.wikipedia.org/wiki/Exponential_distribution)
/// * [Quantile Function](https://en.wikipedia.org/wiki/Quantile_function)
#[pyfunction(name = "ppf")]
#[pyo3(signature = (q, loc = Arg::Scalar(0.0), scale = Arg::Scalar(1.0)))]
#[pyo3(text_signature = "(q, loc=0.0, scale=1.0)")]
pub fn ppf_py(py: Python<'_>, q: Arg<f64>, loc: Arg<f64>, scale: Arg<f64>) -> PyResult<Py<PyAny>> {
    broadcast3(py, q, loc, scale, ppf)
}

/// # Inverse Survival Function [isf]
/// Computes the Inverse Survival Function (ISF), i.e. the inverse of the Survival Function (SF),
/// of the exponential distribution, parameterized by location (`loc`) and scale (`scale`).
///
/// The ISF returns the value `x` such that the probability of a random variable drawn from the
/// distribution being **greater than** `x` equals `q`; equivalently `isf(q) = ppf(1 − q)`. For the
/// exponential distribution the inversion is closed form, decreasing monotonically from `+∞` as `q`
/// approaches `0` towards `loc` at `q = 1`, at a rate governed by `scale`.
///
/// ## Mathematical Definition
/// For an exponential distribution with location `loc` and scale `scale` (θ = 1/λ), the ISF is:
///
// tex: S^{-1}(q\mid \mathrm{loc},\mathrm{scale})=\mathrm{loc}-\mathrm{scale}\ln(q)
/// ![expon.isf(q, loc, scale)](https://codeberg.org/esuriddick/rustylab/raw/branch/main/images/equations/2e0844df7fa8f1e8.svg)
///
/// ## Arguments
/// * `q` — Target upper-tail (survival) probability.
/// * `loc` — Location parameter to shift the distribution (default: 0).
/// * `scale` — Scale parameter (θ = 1/λ) that defines the mean of the distribution (default: 1).
///
/// ## Returns
/// The value `x` such that `P(X > x) = q` for an exponential distribution with location `loc` and
/// scale `scale`. Returns `loc` (the lower boundary of the support) for `q = 1` and `+∞` for `q = 0`.
///
/// ## Examples
/// ```
/// >>> from rustylab.stats import expon
///
/// >>> expon.isf(0.5)
/// 0.6931471805599453
///
/// >>> expon.isf(0.513417119032592, 0.0, 3.0)
/// 2.0
///
/// >>> expon.isf(0.05, 2.5, 4.0)
/// 14.482929094215963
/// ```
///
/// ## References
/// * [Exponential Distribution](https://en.wikipedia.org/wiki/Exponential_distribution)
/// * [Survival Function](https://en.wikipedia.org/wiki/Survival_function)
#[pyfunction(name = "isf")]
#[pyo3(signature = (q, loc = Arg::Scalar(0.0), scale = Arg::Scalar(1.0)))]
#[pyo3(text_signature = "(q, loc=0.0, scale=1.0)")]
pub fn isf_py(py: Python<'_>, q: Arg<f64>, loc: Arg<f64>, scale: Arg<f64>) -> PyResult<Py<PyAny>> {
    broadcast3(py, q, loc, scale, isf)
}

/// # Median [median]
/// Computes the median of the exponential distribution,
/// parameterized by location (`loc`) and scale (`scale`).
///
/// The median of an exponential distribution is the `0.5`-quantile, which has the closed
/// form `loc + scale·ln(2)`. Unlike symmetric distributions, it does not coincide with the
/// mean: the exponential distribution is right-skewed, so the median always lies below the
/// mean `loc + scale`.
///
/// ## Mathematical Definition
/// For an exponential distribution with location `loc` and scale `scale` (θ = 1/λ), the median is:
///
// tex: m=\mathrm{loc}+\mathrm{scale}\,\ln(2)
/// ![expon.median(loc, scale)](https://codeberg.org/esuriddick/rustylab/raw/branch/main/images/equations/13bfb5e4e2b09b1f.svg)
///
/// ## Arguments
/// * `loc` — Location parameter to shift the distribution (default: 0).
/// * `scale` — Scale parameter (θ = 1/λ) that defines the mean of the distribution (default: 1).
///
/// ## Returns
/// The median of the exponential distribution with location `loc` and scale `scale`.
///
/// ## Examples
/// ```
/// >>> from rustylab.stats import expon
///
/// >>> expon.median(0.0, 1.0)
/// 0.6931471805599453
///
/// >>> expon.median(0.0, 3.0)
/// 2.0794415416798357
///
/// >>> expon.median(2.5, 4.0)
/// 5.272588722239782
/// ```
///
/// ## References
/// * [Exponential Distribution](https://en.wikipedia.org/wiki/Exponential_distribution)
/// * [Median](https://en.wikipedia.org/wiki/Median)
#[pyfunction(name = "median")]
#[pyo3(signature = (loc = Arg::Scalar(0.0), scale = Arg::Scalar(1.0)))]
#[pyo3(text_signature = "(loc=0.0, scale=1.0)")]
pub fn median_py(py: Python<'_>, loc: Arg<f64>, scale: Arg<f64>) -> PyResult<Py<PyAny>> {
    broadcast2(py, loc, scale, median)
}

/// # Mean [mean]
/// Computes the mean of the exponential distribution,
/// parameterized by location (`loc`) and scale (`scale`).
///
/// The mean of an exponential distribution is the sum of its location (`loc`) and its scale
/// (`scale`) parameters, since the standard exponential distribution has mean `1` and the
/// scale parameter is the reciprocal of the rate (θ = 1/λ).
///
/// ## Mathematical Definition
/// For an exponential distribution with location `loc` and scale `scale` (θ = 1/λ), the mean is:
///
// tex: \mathbb{E}[X]=\mathrm{loc}+\mathrm{scale}
/// ![expon.mean(loc, scale)](https://codeberg.org/esuriddick/rustylab/raw/branch/main/images/equations/74a9179bfa5cba3e.svg)
///
/// ## Arguments
/// * `loc` — Location parameter to shift the distribution (default: 0).
/// * `scale` — Scale parameter (θ = 1/λ) that defines the mean of the distribution (default: 1).
///
/// ## Returns
/// The mean of the exponential distribution with location `loc` and scale `scale`.
///
/// ## Examples
/// ```
/// >>> from rustylab.stats import expon
///
/// >>> expon.mean(0.0, 1.0)
/// 1.0
///
/// >>> expon.mean(0.0, 3.0)
/// 3.0
///
/// >>> expon.mean(2.5, 4.0)
/// 6.5
/// ```
///
/// ## References
/// * [Exponential Distribution](https://en.wikipedia.org/wiki/Exponential_distribution)
/// * [Expected Value](https://en.wikipedia.org/wiki/Expected_value)
#[pyfunction(name = "mean")]
#[pyo3(signature = (loc = Arg::Scalar(0.0), scale = Arg::Scalar(1.0)))]
#[pyo3(text_signature = "(loc=0.0, scale=1.0)")]
pub fn mean_py(py: Python<'_>, loc: Arg<f64>, scale: Arg<f64>) -> PyResult<Py<PyAny>> {
    broadcast2(py, loc, scale, mean)
}

/// # Variance [var]
/// Computes the variance of the exponential distribution,
/// parameterized by location (`loc`) and scale (`scale`).
///
/// The variance of an exponential distribution is the square of its scale (`scale`)
/// parameter and does not depend on the location (`loc`), which only shifts the support.
///
/// ## Mathematical Definition
/// For an exponential distribution with location `loc` and scale `scale` (θ = 1/λ), the variance is:
///
// tex: \sigma^2(X)=\mathrm{scale}^2
/// ![expon.var(loc, scale)](https://codeberg.org/esuriddick/rustylab/raw/branch/main/images/equations/0f7c886fd6ca1d0e.svg)
///
/// ## Arguments
/// * `loc` — Location parameter to shift the distribution (default: 0).
/// * `scale` — Scale parameter (θ = 1/λ) that defines the mean of the distribution (default: 1).
///
/// ## Returns
/// The variance of the exponential distribution with location `loc` and scale `scale`.
///
/// ## Examples
/// ```
/// >>> from rustylab.stats import expon
///
/// >>> expon.var(0.0, 1.0)
/// 1.0
///
/// >>> expon.var(0.0, 3.0)
/// 9.0
///
/// >>> expon.var(2.5, 4.0)
/// 16.0
/// ```
///
/// ## References
/// * [Exponential Distribution](https://en.wikipedia.org/wiki/Exponential_distribution)
/// * [Variance](https://en.wikipedia.org/wiki/Variance)
#[pyfunction(name = "var")]
#[pyo3(signature = (loc = Arg::Scalar(0.0), scale = Arg::Scalar(1.0)))]
#[pyo3(text_signature = "(loc=0.0, scale=1.0)")]
pub fn var_py(py: Python<'_>, loc: Arg<f64>, scale: Arg<f64>) -> PyResult<Py<PyAny>> {
    broadcast2(py, loc, scale, var)
}

/// # Standard Deviation [std]
/// Computes the standard deviation of the exponential distribution,
/// parameterized by location (`loc`) and scale (`scale`).
///
/// The standard deviation of an exponential distribution is equal to its scale (`scale`)
/// parameter and does not depend on the location (`loc`), which only shifts the support.
///
/// ## Mathematical Definition
/// For an exponential distribution with location `loc` and scale `scale` (θ = 1/λ), the
/// standard deviation is:
///
// tex: \sigma(X)=\mathrm{scale}
/// ![expon.std(loc, scale)](https://codeberg.org/esuriddick/rustylab/raw/branch/main/images/equations/6de96dd8c40d36ce.svg)
///
/// ## Arguments
/// * `loc` — Location parameter to shift the distribution (default: 0).
/// * `scale` — Scale parameter (θ = 1/λ) that defines the mean of the distribution (default: 1).
///
/// ## Returns
/// The standard deviation of the exponential distribution with location `loc` and scale `scale`.
///
/// ## Examples
/// ```
/// >>> from rustylab.stats import expon
///
/// >>> expon.std(0.0, 1.0)
/// 1.0
///
/// >>> expon.std(0.0, 3.0)
/// 3.0
///
/// >>> expon.std(2.5, 4.0)
/// 4.0
/// ```
///
/// ## References
/// * [Exponential Distribution](https://en.wikipedia.org/wiki/Exponential_distribution)
/// * [Standard Deviation](https://en.wikipedia.org/wiki/Standard_deviation)
#[pyfunction(name = "std")]
#[pyo3(signature = (loc = Arg::Scalar(0.0), scale = Arg::Scalar(1.0)))]
#[pyo3(text_signature = "(loc=0.0, scale=1.0)")]
pub fn std_py(py: Python<'_>, loc: Arg<f64>, scale: Arg<f64>) -> PyResult<Py<PyAny>> {
    broadcast2(py, loc, scale, std)
}

/// # Confidence Interval [interval]
/// Computes the confidence interval of the exponential distribution,
/// parameterized by location (`loc`) and scale (`scale`).
///
/// The interval is the central one: it leaves an equal probability mass `α/2` in each tail,
/// where `α = 1 − confidence`. Because the exponential distribution is right-skewed, the
/// resulting interval is **not** symmetric around the median.
///
/// ## Mathematical Definition
/// For an exponential distribution with location `loc` and scale `scale` (θ = 1/λ), the central
/// confidence interval at confidence level `confidence` is:
///
// tex: [L,U]=\left[F^{-1}\!\left(\tfrac{\alpha}{2}\mid \mathrm{loc},\mathrm{scale}\right),F^{-1}\!\left(1-\tfrac{\alpha}{2}\mid \mathrm{loc},\mathrm{scale}\right)\right],\quad\alpha=1-\mathrm{confidence}
/// ![expon.interval(confidence, loc, scale)](https://codeberg.org/esuriddick/rustylab/raw/branch/main/images/equations/3e49ff90015bffb5.svg)
///
/// Where `F⁻¹(q | loc, scale)` is the exponential distribution quantile function (PPF).
///
/// ## Arguments
/// * `confidence` — Desired confidence level in `[0, 1]`.
/// * `loc` — Location parameter to shift the distribution (default: 0).
/// * `scale` — Scale parameter (θ = 1/λ) that defines the mean of the distribution (default: 1).
///
/// ## Returns
/// A tuple `(L, U)` representing the lower and upper bounds of the central confidence interval
/// for the exponential distribution. Returns `(loc, +∞)` when `confidence = 1`.
///
/// ## Examples
/// ```
/// >>> from rustylab.stats import expon
///
/// >>> expon.interval(0.95, 0.0, 1.0)
/// (0.025317807984289897, 3.6888794541139354)
///
/// >>> expon.interval(0.99, 0.0, 3.0)
/// (0.01503762547063286, 15.894952099644108)
///
/// >>> expon.interval(0.9, 2.5, 4.0)
/// (2.705173177550202, 14.482929094215965)
/// ```
/// 
/// ## Expression
/// A struct column with fields `lower` and `upper`.
///
/// ## References
/// * [Exponential Distribution](https://en.wikipedia.org/wiki/Exponential_distribution)
/// * [Confidence Interval](https://en.wikipedia.org/wiki/Confidence_interval)
/// * [Quantile Function](https://en.wikipedia.org/wiki/Quantile_function)
#[pyfunction(name = "interval")]
#[pyo3(signature = (confidence, loc = Arg::Scalar(0.0), scale = Arg::Scalar(1.0)))]
#[pyo3(text_signature = "(confidence, loc=0.0, scale=1.0)")]
pub fn interval_py(py: Python<'_>, confidence: Arg<f64>, loc: Arg<f64>, scale: Arg<f64>) -> PyResult<Py<PyAny>> {
    broadcast3_pair(py, confidence, loc, scale, interval)
}

//-----------------------------------------------------------------------------#
// ---- REGISTER FUNCTION(S)
//-----------------------------------------------------------------------------#
pub fn register_py(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(rvs_py, m)?)?;
    m.add_function(wrap_pyfunction!(pdf_py, m)?)?;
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

#[polars_expr(output_type = Float64)]
fn stats_expon_rvs_expr(inputs: &[Series], kwargs: RvsKwargs) -> PolarsResult<Series> {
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
        move |loc: f64, scale: f64, index: u64| rvs_at(loc, scale, base_seed, index),
    )
}

#[polars_expr(output_type = Float64)]
fn stats_expon_pdf_expr(inputs: &[Series]) -> PolarsResult<Series> {
    broadcast3_series(inputs[0].name().as_str(), &inputs[0], &inputs[1], &inputs[2], pdf)
}

#[polars_expr(output_type = Float64)]
fn stats_expon_cdf_expr(inputs: &[Series]) -> PolarsResult<Series> {
    broadcast3_series(inputs[0].name().as_str(), &inputs[0], &inputs[1], &inputs[2], cdf)
}

#[polars_expr(output_type = Float64)]
fn stats_expon_sf_expr(inputs: &[Series]) -> PolarsResult<Series> {
    broadcast3_series(inputs[0].name().as_str(), &inputs[0], &inputs[1], &inputs[2], sf)
}

#[polars_expr(output_type = Float64)]
fn stats_expon_ppf_expr(inputs: &[Series]) -> PolarsResult<Series> {
    broadcast3_series(inputs[0].name().as_str(), &inputs[0], &inputs[1], &inputs[2], ppf)
}

#[polars_expr(output_type = Float64)]
fn stats_expon_isf_expr(inputs: &[Series]) -> PolarsResult<Series> {
    broadcast3_series(inputs[0].name().as_str(), &inputs[0], &inputs[1], &inputs[2], isf)
}

#[polars_expr(output_type = Float64)]
fn stats_expon_median_expr(inputs: &[Series]) -> PolarsResult<Series> {
    broadcast2_series(inputs[0].name().as_str(), &inputs[0], &inputs[1], median)
}

#[polars_expr(output_type = Float64)]
fn stats_expon_mean_expr(inputs: &[Series]) -> PolarsResult<Series> {
    broadcast2_series(inputs[0].name().as_str(), &inputs[0], &inputs[1], mean)
}

#[polars_expr(output_type = Float64)]
fn stats_expon_var_expr(inputs: &[Series]) -> PolarsResult<Series> {
    broadcast2_series(inputs[0].name().as_str(), &inputs[0], &inputs[1], var)
}

#[polars_expr(output_type = Float64)]
fn stats_expon_std_expr(inputs: &[Series]) -> PolarsResult<Series> {
    broadcast2_series(inputs[0].name().as_str(), &inputs[0], &inputs[1], std)
}

#[polars_expr(output_type = Float64)]
fn stats_expon_interval_low_expr(inputs: &[Series]) -> PolarsResult<Series> {
    broadcast3_series(
        inputs[0].name().as_str(), &inputs[0], &inputs[1], &inputs[2],
        |confidence: f64, loc: f64, scale: f64| {
            if confidence < 0.0 || confidence > 1.0 || !(confidence.is_finite()) {
                return Err(PMFError::value("Parameter 'confidence' must be within the interval [0; 1]."));
            }
            ppf((1.0 - confidence) / 2.0, loc, scale)
        },
    )
}

#[polars_expr(output_type = Float64)]
fn stats_expon_interval_high_expr(inputs: &[Series]) -> PolarsResult<Series> {
    broadcast3_series(
        inputs[0].name().as_str(), &inputs[0], &inputs[1], &inputs[2],
        |confidence: f64, loc: f64, scale: f64| {
            if confidence < 0.0 || confidence > 1.0 || !(confidence.is_finite()) {
                return Err(PMFError::value("Parameter 'confidence' must be within the interval [0; 1]."));
            }
            isf((1.0 - confidence) / 2.0, loc, scale)
        },
    )
}
