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
use serde::Deserialize;
use rayon::prelude::*;
use fastrand::Rng;
use core::f64::consts::FRAC_1_SQRT_2;
use crate::constants::{CHUNK_SIZE, ONE_OVER_SQRT_2PI, LN_SQRT_2PI};
use crate::utils::{vec_to_pyseries, splitmix64, two_prod, ziggurat_normal, norm_ppf_raw};
use crate::special::erfc::erfc;

//-----------------------------------------------------------------------------#
// ---- NORMAL DISTRIBUTION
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
        result = vec![0.0; size];
        result
            .par_chunks_mut(CHUNK_SIZE)
            .enumerate()
            .for_each(|(chunk_idx, chunk)| {
                let seed: u64 = splitmix64(base_seed.wrapping_add(chunk_idx as u64));
                let mut rng: Rng = Rng::with_seed(seed);
                for val in chunk.iter_mut() {
                    *val = loc + scale * ziggurat_normal(&mut rng);
                }
            });
    }

    // Output(s)
    return Ok(result);
}

/// One normal draw, keyed by `index` rather than by position in a stream.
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
    let result: f64 = loc + scale * ziggurat_normal(&mut rng);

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

    // Safeguard: true mathematical result is smaller than the smallest representable positive f64, so it underflows to zero
    let (h, l): (f64, f64) = two_prod(z, z);
    let exponent: f64 = -0.5 * h;
    let result: f64 = if exponent > -700.0 {
        let e: f64 = exponent.exp();
        let e_comp: f64 = (-e).mul_add(0.5 * l, e); // e·(1 − l/2) ≈ exp(-(h+l)/2)
        (ONE_OVER_SQRT_2PI / scale) * e_comp
    } else {
        ((-0.5_f64).mul_add(l, exponent) - scale.ln() - LN_SQRT_2PI).exp()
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
    let z: f64 = if scale == f64::INFINITY {
        0.0
    } else {
        (x - loc) / scale
    };
    let t: f64 = z * FRAC_1_SQRT_2;
    let result: f64 = if z < 0.0 {
        0.5 * erfc(-t)?
    } else {
        (-0.5_f64).mul_add(erfc(t)?, 1.0)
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
    let t: f64 = z * FRAC_1_SQRT_2;
    let result: f64 = if z < 0.0 {
        (-0.5_f64).mul_add(erfc(-t)?, 1.0)
    } else {
        0.5 * erfc(t)?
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
    let result: f64;

    // Edge cases
    if q == 0.5 {
        result = loc;
    }
    else if q == 0.0 {
        result = f64::NEG_INFINITY;
    }
    else if q == 1.0 {
        result = f64::INFINITY;
    }
    else if scale == f64::INFINITY {
        if q > 0.5 {
            result = f64::INFINITY;
        } else {
            result = f64::NEG_INFINITY;
        }
    }

    // Algorithm AS 241
    else {
        result = norm_ppf_raw(q).mul_add(scale, loc);
    }
   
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

    // Edge cases
    let result: f64 =
    if q == 0.5 {
        loc                 // Median; short-circuits the -0.0 that negating ppf(0.5) would yield
    }
    else if q == 0.0 {
        f64::INFINITY
    }
    else if q == 1.0 {
        f64::NEG_INFINITY
    }
    else if scale == f64::INFINITY {
        if q < 0.5 {
            f64::INFINITY
        } else {
            f64::NEG_INFINITY
        }
    }
    else {
        (-ppf(q, 0.0, 1.0)?).mul_add(scale, loc)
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
    let result: f64 = loc;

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
    let result: f64 = loc;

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
/// Generates random variates from the normal (Gaussian) distribution with mean `loc` and
/// standard deviation `scale`.
/// 
/// The normal distribution is a continuous probability distribution characterized by its
/// symmetric bell-shaped curve.
/// 
/// The returned values are sampled using the ziggurat algorithm, an efficient
/// rejection-sampling method for generating normally distributed random numbers.
/// 
/// ## Arguments
/// * `loc` — Mean (μ) of the distribution (default: 0).
/// * `scale` — Standard deviation (σ) of the distribution (default: 1).
/// * `size` — Number of random variates to generate (default: 1).
/// * `random_state` — Seed for reproducible sampling (default: None).
///
/// ## Returns
/// A Polars Series of length `size` containing independent normal random variates with mean `loc`
/// and standard deviation `scale`. If `scale` is 0, the output is a Polars Series of `loc` values.
/// 
/// ## Examples
/// ```
/// >>> from rustylab.stats import norm
/// 
/// >>> norm.rvs(0, 1, 5, 123).to_list()
/// [1.8626044811332674,
/// 0.9571388467500473,
/// 0.6405392791172208,
/// 0.08978668681853083,
/// -1.0720382755177271]
///
/// >>> norm.rvs(-10, 1, random_state = 123).to_list()
/// [-8.137395518866732]
///
/// >>> norm.rvs(0, 2, random_state = 123).to_list()
/// [3.7252089622665348]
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
/// ...     .with_columns(draw = expr.stats.norm.rvs("loc", random_state = 123))
/// ...     .collect())
/// ```
///
/// `norm.rvs` and `expr.stats.norm.rvs` do **not** produce the same values for the same
/// `random_state`, and cannot be made to. The function `norm.rvs` walks one sequential stream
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
/// df.with_columns(draw = expr.stats.norm.rvs("loc", random_state=404).over("site"))
/// ```
///
/// ```
/// ┌──────┬──────┬────────────┐
/// │ site ┆ loc  ┆  draw      │
/// ╞══════╪══════╪════════════╡
/// │ A    ┆  2   ┆  1.357147  │
/// │ A    ┆  2   ┆  2.887091  │
/// │ A    ┆  2   ┆  0.836713  │
/// │ A    ┆  2   ┆  2.735981  │
/// │ B    ┆  2   ┆  1.357147  │  ← site B is a carbon copy of site A
/// │ B    ┆  2   ┆  2.887091  │
/// │ B    ┆  2   ┆  0.836713  │
/// │ B    ┆  2   ┆  2.735981  │
/// └──────┴──────┴────────────┘
/// ```
///
/// `group_by().agg()` does the same thing — `A` and `B` both receive `[1.357147, 2.887091, 0.836713, 2.735981]`.
/// Two sites you meant to simulate independently are perfectly correlated, and nothing
/// errors.
///
/// In order to fix this, add a global row index before grouping and pass it as `index`:
///
/// ```python
/// df.with_row_index("row").with_columns(
///     draw = expr.stats.norm.rvs("loc", random_state=404, index="row").over("site")
/// )
/// ```
///
/// ```
/// ┌─────┬──────┬──────┬────────────┐
/// │ row ┆ site ┆ loc  ┆  draw      │
/// ╞═════╪══════╪══════╪════════════╡
/// │ 0   ┆ A    ┆  2   ┆  1.357147  │
/// │ 1   ┆ A    ┆  2   ┆  2.887091  │
/// │ 2   ┆ A    ┆  2   ┆  0.836713  │
/// │ 3   ┆ A    ┆  2   ┆  2.735981  │
/// │ 4   ┆ B    ┆  2   ┆  2.294413  │  ← independent now
/// │ 5   ┆ B    ┆  2   ┆  1.670794  │
/// │ 6   ┆ B    ┆  2   ┆  2.488133  │
/// │ 7   ┆ B    ┆  2   ┆  0.929031  │
/// └─────┴──────┴──────┴────────────┘
/// ```
///
/// And for `agg`, with `with_row_index` before the `group_by`:
///
/// ```python
/// df.with_row_index("row").group_by("site", maintain_order=True).agg(
///     draws = expr.stats.norm.rvs("loc", random_state=404, index="row")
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
/// slicing. It is *not* equal to `stats.norm.rvs` with the same `random_state`: the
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
/// * [Normal Distribution](https://en.wikipedia.org/wiki/Normal_distribution)
/// * [Ziggurat Algorithm](https://en.wikipedia.org/wiki/Ziggurat_algorithm)
/// * [The Ziggurat Method for Generating Random Variables](https://doi.org/10.18637/jss.v005.i08)
/// * [A modified ziggurat algorithm for generating exponentially- and normally-distributed pseudorandom numbers](https://doi.org/10.48550/arXiv.1403.6870)
/// * [Python implementation of the modified Ziggurat algorithm](https://pypi.org/project/fast_prng/)
/// * [Python implementation - License](https://opensource.org/license/MIT)
#[pyfunction(name = "rvs")]
#[pyo3(signature = (loc = 0.0, scale = 1.0, size = 1, random_state = None))]
pub fn rvs_py(py: Python<'_>, loc: f64, scale: f64, size: usize, random_state: Option<u64>) -> PMFResult<PySeries> {
    let result: Vec<f64> = rvs_detach(py, size, || rvs(loc, scale, size, random_state))?;
    return Ok(vec_to_pyseries("norm", result));
}

/// # Probability Density Function [pdf]
/// Computes the Probability Density Function (PDF) of the normal (Gaussian) distribution,
/// parameterized by location (`loc`) and scale (`scale`).
///
/// The normal distribution is a continuous probability distribution characterized by its
/// symmetric bell-shaped curve. The PDF gives the relative likelihood of the random variable
/// taking a specific value `x`, given the distribution's mean (`loc`) and standard deviation
/// (`scale`).
/// 
/// ## Mathematical Definition
/// For a normal distribution with mean `loc` and standard deviation `scale`, the PDF is:
///
// tex: f(x\mid \mathrm{loc},\mathrm{scale})=\frac{1}{\mathrm{scale}\sqrt{2\pi}}\exp\left(-\frac{1}{2}\left(\frac{x-\mathrm{loc}}{\mathrm{scale}}\right)^2\right)
/// ![norm.pdf(x, loc, scale)](https://codeberg.org/esuriddick/rustylab/raw/branch/main/images/equations/a5f7b142de7b31ba.svg)
/// 
/// ## Arguments
/// * `x` — Evaluation point of the PDF.
/// * `loc` — Mean (μ) of the distribution (default: 0).
/// * `scale` — Standard deviation (σ) of the distribution (default: 1).
/// 
/// ## Returns
/// The value of the PDF at `x` for a normal distribution with mean `loc` and standard
/// deviation `scale`.
/// 
/// ## Examples
/// ```
/// >>> from rustylab.stats import norm
///
/// >>> norm.pdf(0.0, 0.0, 1.0)
/// 0.3989422804014327
///
/// >>> norm.pdf(1.0, 0.0, 1.0)
/// 0.24197072451914337
///
/// >>> norm.pdf(0.0, 0.0, 0.5)
/// 0.7978845608028654
/// ```
/// 
/// ## References
/// * [Normal Distribution](https://en.wikipedia.org/wiki/Normal_distribution)
/// * [Probability Density Function](https://en.wikipedia.org/wiki/Probability_density_function)
#[pyfunction(name = "pdf")]
#[pyo3(signature = (x, loc = Arg::Scalar(0.0), scale = Arg::Scalar(1.0)))]
#[pyo3(text_signature = "(x, loc=0.0, scale=1.0)")]
pub fn pdf_py(py: Python<'_>, x: Arg<f64>, loc: Arg<f64>, scale: Arg<f64>) -> PyResult<Py<PyAny>> {
    broadcast3(py, x, loc, scale, pdf)
}

/// # Cumulative Distribution Function [cdf]
/// Computes the Cumulative Distribution Function (CDF) of the normal (Gaussian) distribution,
/// parameterized by location (`loc`) and scale (`scale`).
///
/// The CDF of a normal distribution gives the probability that a random variable drawn from
/// the distribution is less than or equal to a value `x`. The normal distribution is a continuous
/// probability distribution characterized by its symmetric bell-shaped curve.
///
/// ## Mathematical Definition
/// For a normal distribution with mean `loc` and standard deviation `scale`, the CDF is:
///
// tex: F(x\mid \mathrm{loc},\mathrm{scale})=\frac{1}{2}\text{erfc}\left(-\frac{x-\mathrm{loc}}{\mathrm{scale}\sqrt{2}}\right)
/// ![norm.cdf(x, loc, scale)](https://codeberg.org/esuriddick/rustylab/raw/branch/main/images/equations/cb26b54a395aa5e2.svg)
///
/// Where `erfc` is the complementary error function.
///
/// ## Arguments
/// * `x` — Evaluation point of the CDF.
/// * `loc` — Mean (μ) of the distribution (default: 0).
/// * `scale` — Standard deviation (σ) of the distribution (default: 1).
///
/// ## Returns
/// The value of the CDF at `x` for a normal distribution with mean `loc` and standard
/// deviation `scale`.
///
/// ## Examples
/// ```
/// >>> from rustylab.stats import norm
///
/// >>> norm.cdf(0)
/// 0.5
/// 
/// >>> norm.cdf(1)
/// 0.841344746068543
/// 
/// >>> norm.cdf(0, 0, 0.5)
/// 0.5
/// ```
///
/// ## References
/// * [Normal Distribution](https://en.wikipedia.org/wiki/Normal_distribution)
/// * [Cumulative Distribution Function](https://en.wikipedia.org/wiki/Cumulative_distribution_function)
/// * [Error Function](https://en.wikipedia.org/wiki/Error_function)
#[pyfunction(name = "cdf")]
#[pyo3(signature = (x, loc = Arg::Scalar(0.0), scale = Arg::Scalar(1.0)))]
#[pyo3(text_signature = "(x, loc=0.0, scale=1.0)")]
pub fn cdf_py(py: Python<'_>, x: Arg<f64>, loc: Arg<f64>, scale: Arg<f64>) -> PyResult<Py<PyAny>> {
    broadcast3(py, x, loc, scale, cdf)
}

/// # Survival Function [sf]
/// Computes the Survival Function (SF) of the normal (Gaussian) distribution,
/// parameterized by location (`loc`) and scale (`scale`).
///
/// The SF of a normal distribution gives the probability that a random variable drawn from
/// the distribution is greater than a value `x`. The normal distribution is a continuous
/// probability distribution characterized by its symmetric bell-shaped curve.
///
/// ## Mathematical Definition
/// For a normal distribution with mean `loc` and standard deviation `scale`, the SF is:
///
// tex: S(x\mid \mathrm{loc},\mathrm{scale})=\frac{1}{2}\text{erfc}\left(\frac{x-\mathrm{loc}}{\mathrm{scale}\sqrt{2}}\right)
/// ![norm.sf(x, loc, scale)](https://codeberg.org/esuriddick/rustylab/raw/branch/main/images/equations/67c11053f8b67954.svg)
///
/// Where `erfc` is the complementary error function.
///
/// ## Arguments
/// * `x` — Evaluation point of the SF.
/// * `loc` — Mean (μ) of the distribution (default: 0).
/// * `scale` — Standard deviation (σ) of the distribution (default: 1).
///
/// ## Returns
/// The value of the SF at `x` for a normal distribution with mean `loc` and standard
/// deviation `scale`.
///
/// ## Examples
/// ```
/// >>> from rustylab.stats import norm
///
/// >>> norm.sf(0)
/// 0.5
///
/// >>> norm.sf(1)
/// 0.158655253931457
///
/// >>> norm.sf(0, 0, 0.5)
/// 0.5
/// ```
///
/// ## References
/// * [Normal Distribution](https://en.wikipedia.org/wiki/Normal_distribution)
/// * [Survival Function](https://en.wikipedia.org/wiki/Survival_function)
/// * [Error Function](https://en.wikipedia.org/wiki/Error_function)
#[pyfunction(name = "sf")]
#[pyo3(signature = (x, loc = Arg::Scalar(0.0), scale = Arg::Scalar(1.0)))]
#[pyo3(text_signature = "(x, loc=0.0, scale=1.0)")]
pub fn sf_py(py: Python<'_>, x: Arg<f64>, loc: Arg<f64>, scale: Arg<f64>) -> PyResult<Py<PyAny>> {
    broadcast3(py, x, loc, scale, sf)
}

/// # Percent-Point Function [ppf]
/// Computes the Percent Point Function (PPF), also known as the quantile function, of the
/// normal (Gaussian) distribution, parameterized by location (`loc`) and scale (`scale`).
///
/// The PPF of a normal distribution gives the value `x` such that the probability of a random
/// variable drawn from the distribution being less than or equal to `x` is `q`. The normal
/// distribution is a continuous probability distribution characterized by its symmetric bell-shaped
/// curve.
///
/// ## Mathematical Definition
/// For a normal distribution with mean `loc` and standard deviation `scale`, the PPF is:
/// 
// tex: F^{-1}(q\mid \mathrm{loc},\mathrm{scale})=\inf\{x\in\mathbb{R}:P(X\leq x)\geq q\}
/// ![norm.ppf(q, loc, scale)](https://codeberg.org/esuriddick/rustylab/raw/branch/main/images/equations/606bfe5afbc4803f.svg)
///
/// ## Arguments
/// * `q` — Target cumulative probability.
/// * `loc` — Mean (μ) of the distribution (default: 0).
/// * `scale` — Standard deviation (σ) of the distribution (default: 1).
///
/// ## Returns
/// The value `x` such that `P(X ≤ x) = q` for a normal distribution with mean `loc` and
/// standard deviation `scale`. Returns `-∞` when `q = 0` and `+∞` when `q = 1`.
///
/// ## Examples
/// ```
/// >>> from rustylab.stats import norm
///
/// >>> norm.ppf(0.5)
/// 0.0
///
/// >>> norm.ppf(0.8413447460685429)
/// 1.0
///
/// >>> norm.ppf(0.5, 0, 0.5)
/// 0.0
/// ```
///
/// ## References
/// * [Normal Distribution](https://en.wikipedia.org/wiki/Normal_distribution)
/// * [Quantile Function](https://en.wikipedia.org/wiki/Quantile_function)
/// * [Algorithm AS 241: The Percentage Points of the Normal Distribution](https://doi.org/10.2307/2347330)
/// * [Fortran90 - ASA241](https://people.sc.fsu.edu/~jburkardt/f_src/asa241/asa241.f90)
/// * [Fortran90 - License](https://opensource.org/license/MIT)
/// * [Horner's method](https://en.wikipedia.org/wiki/Horner%27s_method)
/// * [Compensated Horner Scheme](https://doi.org/10.4230/DagSemProc.05391.3)
/// * [Halley's method](https://en.wikipedia.org/wiki/Halley%27s_method)
#[pyfunction(name = "ppf")]
#[pyo3(signature = (q, loc = Arg::Scalar(0.0), scale = Arg::Scalar(1.0)))]
#[pyo3(text_signature = "(q, loc=0.0, scale=1.0)")]
pub fn ppf_py(py: Python<'_>, q: Arg<f64>, loc: Arg<f64>, scale: Arg<f64>) -> PyResult<Py<PyAny>> {
    broadcast3(py, q, loc, scale, ppf)
}

/// # Inverse Survival Function [isf]
/// Computes the Inverse Survival Function (ISF), i.e. the inverse of the Survival
/// Function (SF), of the Normal distribution, parameterized by location (`loc`) and
/// scale (`scale`).
///
/// The ISF returns the value `x` such that the probability of a random variable being
/// **greater than** `x` equals `q`; equivalently `isf(q) = ppf(1 − q)`.
///
/// ## Mathematical Definition
/// For a Normal distribution with location `loc` and scale `scale`, the ISF is:
///
// tex: S^{-1}(q\mid \mathrm{loc},\mathrm{scale})=\mathrm{loc}-\mathrm{scale}\,\Phi^{-1}(q)=\mathrm{loc}+\mathrm{scale}\,\Phi^{-1}(1-q)
/// ![norm.isf(q, loc, scale)](https://codeberg.org/esuriddick/rustylab/raw/branch/main/images/equations/a64e193d9a7ffbe5.svg)
///
/// ## Arguments
/// * `q` — Target upper‑tail (survival) probability.
/// * `loc` — Mean (μ) of the distribution (default: 0).
/// * `scale` — Standard deviation (σ) of the distribution (default: 1).
///
/// ## Returns
/// The value `x` such that `P(X > x) = q` for a normal distribution with mean `loc` and
/// standard deviation `scale`. Returns `+∞` when `q = 0` and `-∞` when `q = 1`.
///
/// ## Examples
/// ```
/// >>> from rustylab.stats import norm
///
/// >>> norm.isf(0.975)
/// -1.9599639845400538
///
/// >>> norm.isf(0.025)
/// 1.959963984540054
///
/// >>> norm.isf(0.1, 5.0, 2.0)
/// 7.563103131089202
/// ```
///
/// ## References
/// * [Normal Distribution](https://en.wikipedia.org/wiki/Normal_distribution)
/// * [Survival Function](https://en.wikipedia.org/wiki/Survival_function)
#[pyfunction(name = "isf")]
#[pyo3(signature = (q, loc = Arg::Scalar(0.0), scale = Arg::Scalar(1.0)))]
#[pyo3(text_signature = "(q, loc=0.0, scale=1.0)")]
pub fn isf_py(py: Python<'_>, q: Arg<f64>, loc: Arg<f64>, scale: Arg<f64>) -> PyResult<Py<PyAny>> {
    broadcast3(py, q, loc, scale, isf)
}

/// # Median [median]
/// Computes the median of the normal (Gaussian) distribution,
/// parameterized by location (`loc`) and scale (`scale`).
///
/// The median of a normal distribution is equal to its mean (`loc`), as the normal
/// distribution is symmetric about its mean.
///
/// ## Mathematical Definition
/// For a normal distribution with mean `loc` and standard deviation `scale`,
/// the median is:
///
// tex: m=\mathrm{loc}
/// ![norm.median(loc, scale)](https://codeberg.org/esuriddick/rustylab/raw/branch/main/images/equations/89a2f1d038bdb43a.svg)
///
/// ## Arguments
/// * `loc` — Mean (μ) of the distribution (default: 0).
/// * `scale` — Standard deviation (σ) of the distribution (default: 1).
///
/// ## Returns
/// The median of the normal distribution with mean `loc` and standard deviation `scale`.
///
/// ## Examples
/// ```
/// >>> from rustylab.stats import norm
///
/// >>> norm.median(0.0, 1.0)
/// 0.0
/// 
/// >>> norm.median(2.0, 0.5)
/// 2.0
/// 
/// >>> norm.median(3.5, 1.2)
/// 3.5
/// ```
///
/// ## References
/// * [Normal Distribution](https://en.wikipedia.org/wiki/Normal_distribution)
/// * [Median](https://en.wikipedia.org/wiki/Median)
#[pyfunction(name = "median")]
#[pyo3(signature = (loc = Arg::Scalar(0.0), scale = Arg::Scalar(1.0)))]
#[pyo3(text_signature = "(loc=0.0, scale=1.0)")]
pub fn median_py(py: Python<'_>, loc: Arg<f64>, scale: Arg<f64>) -> PyResult<Py<PyAny>> {
    broadcast2(py, loc, scale, median)
}

/// # Mean [mean]
/// Computes the mean of the normal (Gaussian) distribution,
/// parameterized by location (`loc`) and scale (`scale`).
///
/// The mean of a normal distribution is equal to its location (`loc`) parameter.
///
/// ## Mathematical Definition
/// For a normal distribution with mean `loc` and standard deviation `scale`,
/// the mean is:
///
// tex: \mathbb{E}[X]=\mathrm{loc}
/// ![norm.mean(loc, scale)](https://codeberg.org/esuriddick/rustylab/raw/branch/main/images/equations/3ad6cabc707a18c8.svg)
///
/// ## Arguments
/// * `loc` — Mean (μ) of the distribution (default: 0).
/// * `scale` — Standard deviation (σ) of the distribution (default: 1).
///
/// ## Returns
/// The mean of the normal distribution with mean `loc` and standard deviation `scale`.
///
/// ## Examples
/// ```
/// >>> from rustylab.stats import norm
///
/// >>> norm.mean(0.0, 1.0)
/// 0.0
///
/// >>> norm.mean(2.0, 0.5)
/// 2.0
///
/// >>> norm.mean(3.5, 1.2)
/// 3.5
/// ```
///
/// ## References
/// * [Normal Distribution](https://en.wikipedia.org/wiki/Normal_distribution)
/// * [Expected Value](https://en.wikipedia.org/wiki/Expected_value)
#[pyfunction(name = "mean")]
#[pyo3(signature = (loc = Arg::Scalar(0.0), scale = Arg::Scalar(1.0)))]
#[pyo3(text_signature = "(loc=0.0, scale=1.0)")]
pub fn mean_py(py: Python<'_>, loc: Arg<f64>, scale: Arg<f64>) -> PyResult<Py<PyAny>> {
    broadcast2(py, loc, scale, mean)
}

/// # Variance [var]
/// Computes the variance of the normal (Gaussian) distribution,
/// parameterized by location (`loc`) and scale (`scale`).
///
/// The variance of a normal distribution is equal to the square of its scale (`scale`) parameter.
///
/// ## Mathematical Definition
/// For a normal distribution with mean `loc` and standard deviation `scale`,
/// the variance is:
///
// tex: \sigma^2(X)=\mathrm{scale}^2
/// ![norm.var(loc, scale)](https://codeberg.org/esuriddick/rustylab/raw/branch/main/images/equations/0f7c886fd6ca1d0e.svg)
///
/// ## Arguments
/// * `loc` — Mean (μ) of the distribution (default: 0).
/// * `scale` — Standard deviation (σ) of the distribution (default: 1).
///
/// ## Returns
/// The variance of the normal distribution with mean `loc` and standard deviation `scale`.
///
/// ## Examples
/// ```
/// >>> from rustylab.stats import norm
///
/// >>> norm.var(0.0, 1.0)
/// 1.0
///
/// >>> norm.var(2.0, 0.5)
/// 0.25
///
/// >>> norm.var(3.5, 1.2)
/// 1.44
/// ```
///
/// ## References
/// * [Normal Distribution](https://en.wikipedia.org/wiki/Normal_distribution)
/// * [Variance](https://en.wikipedia.org/wiki/Variance)
#[pyfunction(name = "var")]
#[pyo3(signature = (loc = Arg::Scalar(0.0), scale = Arg::Scalar(1.0)))]
#[pyo3(text_signature = "(loc=0.0, scale=1.0)")]
pub fn var_py(py: Python<'_>, loc: Arg<f64>, scale: Arg<f64>) -> PyResult<Py<PyAny>> {
    broadcast2(py, loc, scale, var)
}

/// # Standard Deviation [std]
/// Computes the standard deviation of the normal (Gaussian) distribution,
/// parameterized by location (`loc`) and scale (`scale`).
///
/// The standard deviation of a normal distribution is equal to its scale (`scale`) parameter.
///
/// ## Mathematical Definition
/// For a normal distribution with mean `loc` and standard deviation `scale`,
/// the standard deviation is:
///
// tex: \sigma(X)=\mathrm{scale}
/// ![norm.std(loc, scale)](https://codeberg.org/esuriddick/rustylab/raw/branch/main/images/equations/6de96dd8c40d36ce.svg)
///
/// ## Arguments
/// * `loc` — Mean (μ) of the distribution (default: 0).
/// * `scale` — Standard deviation (σ) of the distribution (default: 1).
///
/// ## Returns
/// The standard deviation of the normal distribution with mean `loc` and standard deviation `scale`.
///
/// ## Examples
/// ```
/// >>> from rustylab.stats import norm
///
/// >>> norm.std(0.0, 1.0)
/// 1.0
///
/// >>> norm.std(2.0, 0.5)
/// 0.5
///
/// >>> norm.std(3.5, 1.2)
/// 1.2
/// ```
///
/// ## References
/// * [Normal Distribution](https://en.wikipedia.org/wiki/Normal_distribution)
/// * [Standard Deviation](https://en.wikipedia.org/wiki/Standard_deviation)
#[pyfunction(name = "std")]
#[pyo3(signature = (loc = Arg::Scalar(0.0), scale = Arg::Scalar(1.0)))]
#[pyo3(text_signature = "(loc=0.0, scale=1.0)")]
pub fn std_py(py: Python<'_>, loc: Arg<f64>, scale: Arg<f64>) -> PyResult<Py<PyAny>> {
    broadcast2(py, loc, scale, std)
}

/// # Confidence Interval [interval]
/// Computes the confidence interval of the normal (Gaussian) distribution,
/// parameterized by location (`loc`) and scale (`scale`).
///
/// ## Mathematical Definition
/// For a normal distribution with mean `loc` and standard deviation `scale`, the central
/// confidence interval at confidence level `confidence` is:
///
// tex: [L,U]=\left[F^{-1}\!\left(\tfrac{\alpha}{2}\mid \mathrm{loc},\mathrm{scale}\right),F^{-1}\!\left(1-\tfrac{\alpha}{2}\mid \mathrm{loc},\mathrm{scale}\right)\right],\quad\alpha=1-\mathrm{confidence}
/// ![normal.interval(confidence, loc, scale)](https://codeberg.org/esuriddick/rustylab/raw/branch/main/images/equations/3e49ff90015bffb5.svg)
///
/// Where `F⁻¹(q | loc, scale)` is the normal distribution quantile function (PPF).
///
/// ## Arguments
/// * `confidence` — Desired confidence level in `[0, 1]`.
/// * `loc` — Mean (μ) of the distribution (default: 0).
/// * `scale` — Standard deviation (σ) of the distribution (default: 1).
///
/// ## Returns
/// A tuple `(L, U)` representing the lower and upper bounds of the
/// central confidence interval for the normal distribution.
///
/// ## Examples
/// ```
/// >>> from rustylab.stats import norm
///
/// norm.interval(0.95, 0.0, 1.0)
/// (-1.9599639845400538, 1.9599639845400538)
///
/// norm.interval(0.99, 5.0, 2.0)
/// (-0.15165860709779988, 10.1516586070978)
///
/// norm.interval(0.27, 3.0, 0.5)
/// (2.827437234264764, 3.172562765735236)
/// ```
/// 
/// ## Expression
/// A struct column with fields `lower` and `upper`.
///
/// ## References
/// * [Normal Distribution](https://en.wikipedia.org/wiki/Normal_distribution)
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
fn stats_norm_rvs_expr(inputs: &[Series], kwargs: RvsKwargs) -> PolarsResult<Series> {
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
fn stats_norm_pdf_expr(inputs: &[Series]) -> PolarsResult<Series> {
    broadcast3_series(inputs[0].name().as_str(), &inputs[0], &inputs[1], &inputs[2], pdf)
}

#[polars_expr(output_type = Float64)]
fn stats_norm_cdf_expr(inputs: &[Series]) -> PolarsResult<Series> {
    broadcast3_series(inputs[0].name().as_str(), &inputs[0], &inputs[1], &inputs[2], cdf)
}

#[polars_expr(output_type = Float64)]
fn stats_norm_sf_expr(inputs: &[Series]) -> PolarsResult<Series> {
    broadcast3_series(inputs[0].name().as_str(), &inputs[0], &inputs[1], &inputs[2], sf)
}

#[polars_expr(output_type = Float64)]
fn stats_norm_ppf_expr(inputs: &[Series]) -> PolarsResult<Series> {
    broadcast3_series(inputs[0].name().as_str(), &inputs[0], &inputs[1], &inputs[2], ppf)
}

#[polars_expr(output_type = Float64)]
fn stats_norm_isf_expr(inputs: &[Series]) -> PolarsResult<Series> {
    broadcast3_series(inputs[0].name().as_str(), &inputs[0], &inputs[1], &inputs[2], isf)
}

#[polars_expr(output_type = Float64)]
fn stats_norm_median_expr(inputs: &[Series]) -> PolarsResult<Series> {
    broadcast2_series(inputs[0].name().as_str(), &inputs[0], &inputs[1], median)
}

#[polars_expr(output_type = Float64)]
fn stats_norm_mean_expr(inputs: &[Series]) -> PolarsResult<Series> {
    broadcast2_series(inputs[0].name().as_str(), &inputs[0], &inputs[1], mean)
}

#[polars_expr(output_type = Float64)]
fn stats_norm_var_expr(inputs: &[Series]) -> PolarsResult<Series> {
    broadcast2_series(inputs[0].name().as_str(), &inputs[0], &inputs[1], var)
}

#[polars_expr(output_type = Float64)]
fn stats_norm_std_expr(inputs: &[Series]) -> PolarsResult<Series> {
    broadcast2_series(inputs[0].name().as_str(), &inputs[0], &inputs[1], std)
}

#[polars_expr(output_type = Float64)]
fn stats_norm_interval_low_expr(inputs: &[Series]) -> PolarsResult<Series> {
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
fn stats_norm_interval_high_expr(inputs: &[Series]) -> PolarsResult<Series> {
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
