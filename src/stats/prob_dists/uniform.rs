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
use crate::constants::{CHUNK_SIZE, ONE_OVER_SQRT_12};
use crate::utils::{vec_to_pyseries, splitmix64, two_sum, two_prod};

//-----------------------------------------------------------------------------#
// ---- CONTINUOUS UNIFORM DISTRIBUTION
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
                    // `rng.f64_inclusive()` is drawn from [0; 1], so the draw lands in [loc; loc + scale]
                    *val = rng.f64_inclusive().mul_add(scale, loc);
                }
            });
    };

    // Output(s)
    return Ok(result);
}

/// One uniform draw, keyed by `index` rather than by position in a stream.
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
    let result: f64 = rng.f64_inclusive().mul_add(scale, loc);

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
    // The support is closed at both ends, so the density is flat on [loc; loc + scale] and
    // zero outside it. The upper endpoint is taken as an exact pair, so pdf and sf agree about
    // where the support ends; near the boundary x − upper is Sterbenz-exact, which makes the
    // comparison against the residual exact too. An infinite `scale` (or a `loc + scale` that
    // overflows) makes `upper_err` NaN, so the comparison is false and the result is
    // `1 / scale` - 0 for an infinite scale, which is the correct limit.
    let (upper, upper_err): (f64, f64) = two_sum(loc, scale);
    let result: f64 = if x < loc || x - upper > upper_err {
        0.0
    } else {
        1.0 / scale
    };

    // Output(s)
    return Ok(result);
}

#[allow(clippy::manual_clamp)] // `clamp` keeps -0.0; these branches return +0.0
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
    // `x - loc` carries at most half an ulp of the numerator itself, so the plain ratio
    // is already correctly rounded - no double-double needed on this side.
    let z: f64 = (x - loc) / scale;

    let result: f64 = if z <= 0.0 {
        0.0
    } else if z >= 1.0 {
        1.0
    } else {
        z
    };

    // Output(s)
    return Ok(result);
}

#[allow(clippy::manual_clamp)] // `clamp` keeps -0.0; these branches return +0.0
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
    let (upper, upper_err): (f64, f64) = two_sum(loc, scale);

    let result: f64 = if !(upper.is_finite()) {
        // `loc + scale` left the f64 range, so the upper endpoint is effectively at
        // infinity and every finite x sits at the very bottom of the support.
        1.0
    } else {
        // Unlike the CDF, this numerator cancels hard: rounding `loc + scale` first and
        // only then subtracting a nearby x throws away every significant digit of the
        // difference. Carrying the residual of both sums keeps the upper tail exact.
        let (num, num_err): (f64, f64) = two_sum(upper, -x);
        let z: f64 = (num + (num_err + upper_err)) / scale;

        if z <= 0.0 {
            0.0
        } else if z >= 1.0 {
            1.0
        } else {
            z
        }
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
    } else if q == 1.0 {
        loc + scale
    } else {
        // A single fused multiply-add rounds `loc + q·scale` exactly once, which makes
        // the quantile correctly rounded across the whole support.
        q.mul_add(scale, loc)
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
    } else if q == 0.0 || !((loc + scale).is_finite()) {
        // `q == 0` is the upper boundary of the support; an out-of-range `loc + scale`
        // puts that boundary beyond f64, and every interior level maps onto it.
        loc + scale
    } else {
        // `loc + scale - q·scale` in double-double. Both the product and both sums are
        // error-free transformations, so the survival level is fed in directly instead
        // of through `1 - q`, which would flush every small q to the same answer.
        let (p, p_err): (f64, f64) = two_prod(q, scale);
        let (s, s_err): (f64, f64) = two_sum(loc, scale);
        let (d, d_err): (f64, f64) = two_sum(s, -p);
        d + (d_err + (s_err - p_err))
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
    let result: f64 = 0.5_f64.mul_add(scale, loc);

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
    let result: f64 = 0.5_f64.mul_add(scale, loc);

    // Output(s)
    return Ok(result);
}

pub fn var(_loc: f64, scale: f64) -> PMFResult<f64> {
    // Input(s)
    if scale <= 0.0 || scale.is_nan() {
        return Err(PMFError::value("Parameter 'scale' must be > 0 and not missing."));
    }

    // Engine
    // Divide before multiplying: same two roundings as scale²/12, but no spurious overflow
    // at ~1.3e154 - this overflows only where the variance itself does (~4.6e154).
    let result: f64 = scale * (scale / 12.0);

    // Output(s)
    return Ok(result);
}

pub fn std(_loc: f64, scale: f64) -> PMFResult<f64> {
    // Input(s)
    if scale <= 0.0 || scale.is_nan() {
        return Err(PMFError::value("Parameter 'scale' must be > 0 and not missing."));
    }

    // Engine
    // Scaling the reciprocal square root keeps a wide `scale` off the overflow that
    // `sqrt(scale² / 12)` would hit at around 1.3e154.
    let result: f64 = scale * ONE_OVER_SQRT_12;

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
/// Generates random variates from the continuous uniform distribution on the interval
/// `[loc, loc + scale]`.
///
/// The continuous uniform distribution spreads its probability evenly across a bounded
/// interval: every sub-interval of equal width is equally likely, so the density is flat
/// and the distribution is fully described by where it starts (`loc`) and how wide it is
/// (`scale`).
///
/// The returned values are sampled by scaling a raw `[0; 1]` draw, so the upper endpoint is
/// reachable in exact arithmetic.
///
/// ## Arguments
/// * `loc` — Lower bound of the support (default: 0).
/// * `scale` — Width of the support, so the upper bound is `loc + scale` (default: 1).
/// * `size` — Number of random variates to generate (default: 1).
/// * `random_state` — Seed for reproducible sampling (default: None).
///
/// ## Returns
/// A Polars Series of length `size` containing independent uniform random variates on
/// `[loc, loc + scale]`. If `scale` is 0, the output is a Polars Series of `loc` values.
///
/// ## Examples
/// ```
/// >>> from rustylab.stats import uniform
///
/// >>> uniform.rvs(0, 1, 5, 123).to_list()
/// [0.3894086463067822,
/// 0.44891834729437935,
/// 0.26909056452984315,
/// 0.032355214530845534,
/// 0.762437832486771]
///
/// >>> uniform.rvs(2.5, random_state = 123).to_list()
/// [2.8894086463067823]
///
/// >>> uniform.rvs(0, 2, random_state = 123).to_list()
/// [0.7788172926135644]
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
/// ...     .with_columns(draw = expr.stats.uniform.rvs("loc", random_state = 123))
/// ...     .collect())
/// ```
///
/// `uniform.rvs` and `expr.stats.uniform.rvs` do **not** produce the same values for the same
/// `random_state`, and cannot be made to. The function `uniform.rvs` walks one sequential stream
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
/// df.with_columns(draw = expr.stats.uniform.rvs("loc", random_state=404).over("site"))
/// ```
///
/// ```
/// ┌──────┬──────┬─────────────┐
/// │ site ┆ loc  ┆  draw       │
/// ╞══════╪══════╪═════════════╡
/// │ A    ┆  2   ┆  2.743405   │
/// │ A    ┆  2   ┆  2.249848   │
/// │ A    ┆  2   ┆  2.588712   │
/// │ A    ┆  2   ┆  2.329032   │
/// │ B    ┆  2   ┆  2.743405   │  ← site B is a carbon copy of site A
/// │ B    ┆  2   ┆  2.249848   │
/// │ B    ┆  2   ┆  2.588712   │
/// │ B    ┆  2   ┆  2.329032   │
/// └──────┴──────┴─────────────┘
/// ```
///
/// `group_by().agg()` does the same thing — `A` and `B` both receive `[2.743405, 2.249848, 2.588712, 2.329032]`.
/// Two sites you meant to simulate independently are perfectly correlated, and nothing
/// errors.
///
/// In order to fix this, add a global row index before grouping and pass it as `index`:
///
/// ```python
/// df.with_row_index("row").with_columns(
///     draw = expr.stats.uniform.rvs("loc", random_state=404, index="row").over("site")
/// )
/// ```
///
/// ```
/// ┌─────┬──────┬──────┬─────────────┐
/// │ row ┆ site ┆ loc  ┆  draw       │
/// ╞═════╪══════╪══════╪═════════════╡
/// │ 0   ┆ A    ┆  2   ┆  2.743405   │
/// │ 1   ┆ A    ┆  2   ┆  2.249848   │
/// │ 2   ┆ A    ┆  2   ┆  2.588712   │
/// │ 3   ┆ A    ┆  2   ┆  2.329032   │
/// │ 4   ┆ B    ┆  2   ┆  2.097627   │  ← independent now
/// │ 5   ┆ B    ┆  2   ┆  2.707062   │
/// │ 6   ┆ B    ┆  2   ┆  2.337141   │
/// │ 7   ┆ B    ┆  2   ┆  2.770594   │
/// └─────┴──────┴──────┴─────────────┘
/// ```
///
/// And for `agg`, with `with_row_index` before the `group_by`:
///
/// ```python
/// df.with_row_index("row").group_by("site", maintain_order=True).agg(
///     draws = expr.stats.uniform.rvs("loc", random_state=404, index="row")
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
/// slicing. It is *not* equal to `stats.uniform.rvs` with the same `random_state`: the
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
/// * [Continuous Uniform Distribution](https://en.wikipedia.org/wiki/Continuous_uniform_distribution)
#[pyfunction(name = "rvs")]
#[pyo3(signature = (loc = 0.0, scale = 1.0, size = 1, random_state = None))]
pub fn rvs_py(py: Python<'_>, loc: f64, scale: f64, size: usize, random_state: Option<u64>) -> PMFResult<PySeries> {
    let result: Vec<f64> = rvs_detach(py, size, || rvs(loc, scale, size, random_state))?;
    return Ok(vec_to_pyseries("uniform", result));
}

/// # Probability Density Function [pdf]
/// Computes the Probability Density Function (PDF) of the continuous uniform distribution,
/// parameterized by location (`loc`) and scale (`scale`).
///
/// The continuous uniform distribution spreads its probability evenly across the interval
/// `[loc, loc + scale]`. The density is therefore constant at `1 / scale` everywhere inside
/// the support and `0` outside it, which makes it the maximum-entropy distribution for a
/// variable known only to lie between two bounds.
///
/// ## Mathematical Definition
/// For a continuous uniform distribution with location `loc` and scale `scale`, the PDF is:
///
// tex: f(x\mid \mathrm{loc},\mathrm{scale})=\begin{cases}\dfrac{1}{\mathrm{scale}}, & \mathrm{loc}\leq x\leq\mathrm{loc}+\mathrm{scale}\\0, & \text{otherwise}\end{cases}
/// ![uniform.pdf(x, loc, scale)](https://codeberg.org/esuriddick/rustylab/raw/branch/main/images/equations/b2cb0b7d53d24fc5.svg)
///
/// ## Arguments
/// * `x` — Evaluation point of the PDF.
/// * `loc` — Lower bound of the support (default: 0).
/// * `scale` — Width of the support, so the upper bound is `loc + scale` (default: 1).
///
/// ## Returns
/// The value of the PDF at `x` for a continuous uniform distribution on `[loc, loc + scale]`.
/// Returns `0` for any `x` outside the support.
///
/// ## Examples
/// ```
/// >>> from rustylab.stats import uniform
///
/// >>> uniform.pdf(0.5)
/// 1.0
///
/// >>> uniform.pdf(2.0, 0.0, 3.0)
/// 0.3333333333333333
///
/// >>> uniform.pdf(5.5, 2.5, 4.0)
/// 0.25
/// ```
///
/// ## References
/// * [Continuous Uniform Distribution](https://en.wikipedia.org/wiki/Continuous_uniform_distribution)
/// * [Probability Density Function](https://en.wikipedia.org/wiki/Probability_density_function)
#[pyfunction(name = "pdf")]
#[pyo3(signature = (x, loc = Arg::Scalar(0.0), scale = Arg::Scalar(1.0)))]
#[pyo3(text_signature = "(x, loc=0.0, scale=1.0)")]
pub fn pdf_py(py: Python<'_>, x: Arg<f64>, loc: Arg<f64>, scale: Arg<f64>) -> PyResult<Py<PyAny>> {
    broadcast3(py, x, loc, scale, pdf)
}

/// # Cumulative Distribution Function [cdf]
/// Computes the Cumulative Distribution Function (CDF) of the continuous uniform distribution,
/// parameterized by location (`loc`) and scale (`scale`).
///
/// The CDF gives the probability that a random variable drawn from the distribution is less
/// than or equal to a value `x`. Because the density is flat, the CDF rises in a straight
/// line across the support:
///
/// * `0` for all `x < loc`
/// * `(x - loc) / scale` for `loc ≤ x ≤ loc + scale`
/// * `1` for all `x > loc + scale`
///
/// ## Mathematical Definition
/// For a continuous uniform distribution with location `loc` and scale `scale`, the CDF is:
///
// tex: F(x\mid \mathrm{loc},\mathrm{scale})=\begin{cases}0,&x<\mathrm{loc}\\\dfrac{x-\mathrm{loc}}{\mathrm{scale}},&\mathrm{loc}\leq x\leq \mathrm{loc}+\mathrm{scale}\\1,&x>\mathrm{loc}+\mathrm{scale}\end{cases}
/// ![uniform.cdf(x, loc, scale)](https://codeberg.org/esuriddick/rustylab/raw/branch/main/images/equations/85d7fc73812e4079.svg)
///
/// ## Arguments
/// * `x` — Evaluation point of the CDF.
/// * `loc` — Lower bound of the support (default: 0).
/// * `scale` — Width of the support, so the upper bound is `loc + scale` (default: 1).
///
/// ## Returns
/// The probability `P(X ≤ x)` for a continuous uniform random variable on `[loc, loc + scale]`.
/// Returns `0` for `x ≤ loc` and `1` for `x ≥ loc + scale`.
///
/// ## Examples
/// ```
/// >>> from rustylab.stats import uniform
///
/// >>> uniform.cdf(0.5)
/// 0.5
///
/// >>> uniform.cdf(2.0, 0.0, 3.0)
/// 0.6666666666666666
///
/// >>> uniform.cdf(5.5, 2.5, 4.0)
/// 0.75
/// ```
///
/// ## References
/// * [Continuous Uniform Distribution](https://en.wikipedia.org/wiki/Continuous_uniform_distribution)
/// * [Cumulative Distribution Function](https://en.wikipedia.org/wiki/Cumulative_distribution_function)
#[pyfunction(name = "cdf")]
#[pyo3(signature = (x, loc = Arg::Scalar(0.0), scale = Arg::Scalar(1.0)))]
#[pyo3(text_signature = "(x, loc=0.0, scale=1.0)")]
pub fn cdf_py(py: Python<'_>, x: Arg<f64>, loc: Arg<f64>, scale: Arg<f64>) -> PyResult<Py<PyAny>> {
    broadcast3(py, x, loc, scale, cdf)
}

/// # Survival Function [sf]
/// Computes the Survival Function (SF) of the continuous uniform distribution,
/// parameterized by location (`loc`) and scale (`scale`).
///
/// The Survival Function gives the probability that a random variable drawn from the
/// distribution is **greater than** a value `x`. It is the complement of the CDF and falls
/// in a straight line from `1` at `x = loc` to `0` at `x = loc + scale`.
///
/// ## Mathematical Definition
/// For a continuous uniform distribution with location `loc` and scale `scale`, the SF is:
///
// tex: S(x\mid \mathrm{loc},\mathrm{scale})=\begin{cases}1,&x<\mathrm{loc}\\\dfrac{\mathrm{loc}+\mathrm{scale}-x}{\mathrm{scale}},&\mathrm{loc}\leq x\leq \mathrm{loc}+\mathrm{scale}\\0,&x>\mathrm{loc}+\mathrm{scale}\end{cases}
/// ![uniform.sf(x, loc, scale)](https://codeberg.org/esuriddick/rustylab/raw/branch/main/images/equations/ff307caa75e5776f.svg)
///
/// ## Arguments
/// * `x` — Evaluation point of the SF.
/// * `loc` — Lower bound of the support (default: 0).
/// * `scale` — Width of the support, so the upper bound is `loc + scale` (default: 1).
///
/// ## Returns
/// The probability that a continuous uniform random variable on `[loc, loc + scale]` takes a
/// value **strictly greater** than `x`. Returns `1` for `x ≤ loc` and `0` for `x ≥ loc + scale`.
///
/// ## Examples
/// ```
/// >>> from rustylab.stats import uniform
///
/// >>> uniform.sf(0.5)
/// 0.5
///
/// >>> uniform.sf(2.0, 0.0, 3.0)
/// 0.3333333333333333
///
/// >>> uniform.sf(5.5, 2.5, 4.0)
/// 0.25
/// ```
///
/// ## References
/// * [Continuous Uniform Distribution](https://en.wikipedia.org/wiki/Continuous_uniform_distribution)
/// * [Survival Function](https://en.wikipedia.org/wiki/Survival_function)
#[pyfunction(name = "sf")]
#[pyo3(signature = (x, loc = Arg::Scalar(0.0), scale = Arg::Scalar(1.0)))]
#[pyo3(text_signature = "(x, loc=0.0, scale=1.0)")]
pub fn sf_py(py: Python<'_>, x: Arg<f64>, loc: Arg<f64>, scale: Arg<f64>) -> PyResult<Py<PyAny>> {
    broadcast3(py, x, loc, scale, sf)
}

/// # Percent-Point Function [ppf]
/// Computes the Percent‑Point Function (PPF), also known as the quantile function or inverse
/// Cumulative Distribution Function (CDF), of the continuous uniform distribution,
/// parameterized by location (`loc`) and scale (`scale`).
///
/// The PPF returns the value `x` such that the probability of a random variable drawn from the
/// distribution being less than or equal to `x` equals `q`. For the uniform distribution the
/// inversion is a straight line from `loc` at `q = 0` to `loc + scale` at `q = 1`.
///
/// ## Mathematical Definition
/// For a continuous uniform distribution with location `loc` and scale `scale`, the PPF is:
///
// tex: F^{-1}(q\mid \mathrm{loc},\mathrm{scale})=\mathrm{loc}+q\,\mathrm{scale}
/// ![uniform.ppf(q, loc, scale)](https://codeberg.org/esuriddick/rustylab/raw/branch/main/images/equations/51333cd4f6d7dcb3.svg)
///
/// ## Arguments
/// * `q` — Target cumulative probability.
/// * `loc` — Lower bound of the support (default: 0).
/// * `scale` — Width of the support, so the upper bound is `loc + scale` (default: 1).
///
/// ## Returns
/// The value `x` such that `P(X ≤ x) = q` for a continuous uniform distribution on
/// `[loc, loc + scale]`. Returns `loc` for `q = 0` and `loc + scale` for `q = 1`.
///
/// ## Examples
/// ```
/// >>> from rustylab.stats import uniform
///
/// >>> uniform.ppf(0.5)
/// 0.5
///
/// >>> uniform.ppf(0.6666666666666666, 0.0, 3.0)
/// 2.0
///
/// >>> uniform.ppf(0.75, 2.5, 4.0)
/// 5.5
/// ```
///
/// ## References
/// * [Continuous Uniform Distribution](https://en.wikipedia.org/wiki/Continuous_uniform_distribution)
/// * [Quantile Function](https://en.wikipedia.org/wiki/Quantile_function)
#[pyfunction(name = "ppf")]
#[pyo3(signature = (q, loc = Arg::Scalar(0.0), scale = Arg::Scalar(1.0)))]
#[pyo3(text_signature = "(q, loc=0.0, scale=1.0)")]
pub fn ppf_py(py: Python<'_>, q: Arg<f64>, loc: Arg<f64>, scale: Arg<f64>) -> PyResult<Py<PyAny>> {
    broadcast3(py, q, loc, scale, ppf)
}

/// # Inverse Survival Function [isf]
/// Computes the Inverse Survival Function (ISF), i.e. the inverse of the Survival Function (SF),
/// of the continuous uniform distribution, parameterized by location (`loc`) and scale (`scale`).
///
/// The ISF returns the value `x` such that the probability of a random variable drawn from the
/// distribution being **greater than** `x` equals `q`; equivalently `isf(q) = ppf(1 − q)`. It
/// falls in a straight line from `loc + scale` at `q = 0` to `loc` at `q = 1`.
///
/// ## Mathematical Definition
/// For a continuous uniform distribution with location `loc` and scale `scale`, the ISF is:
///
// tex: S^{-1}(q\mid \mathrm{loc},\mathrm{scale})=\mathrm{loc}+(1-q)\,\mathrm{scale}
/// ![uniform.isf(q, loc, scale)](https://codeberg.org/esuriddick/rustylab/raw/branch/main/images/equations/ba361b6e38939930.svg)
///
/// ## Arguments
/// * `q` — Target upper-tail (survival) probability.
/// * `loc` — Lower bound of the support (default: 0).
/// * `scale` — Width of the support, so the upper bound is `loc + scale` (default: 1).
///
/// ## Returns
/// The value `x` such that `P(X > x) = q` for a continuous uniform distribution on
/// `[loc, loc + scale]`. Returns `loc + scale` for `q = 0` and `loc` for `q = 1`.
///
/// ## Examples
/// ```
/// >>> from rustylab.stats import uniform
///
/// >>> uniform.isf(0.5)
/// 0.5
///
/// >>> uniform.isf(0.33333333333333337, 0.0, 3.0)
/// 2.0
///
/// >>> uniform.isf(0.25, 2.5, 4.0)
/// 5.5
/// ```
///
/// ## References
/// * [Continuous Uniform Distribution](https://en.wikipedia.org/wiki/Continuous_uniform_distribution)
/// * [Survival Function](https://en.wikipedia.org/wiki/Survival_function)
#[pyfunction(name = "isf")]
#[pyo3(signature = (q, loc = Arg::Scalar(0.0), scale = Arg::Scalar(1.0)))]
#[pyo3(text_signature = "(q, loc=0.0, scale=1.0)")]
pub fn isf_py(py: Python<'_>, q: Arg<f64>, loc: Arg<f64>, scale: Arg<f64>) -> PyResult<Py<PyAny>> {
    broadcast3(py, q, loc, scale, isf)
}

/// # Median [median]
/// Computes the median of the continuous uniform distribution,
/// parameterized by location (`loc`) and scale (`scale`).
///
/// The uniform distribution is symmetric about the centre of its support, so the median sits
/// exactly halfway between the two bounds and coincides with the mean.
///
/// ## Mathematical Definition
/// For a continuous uniform distribution with location `loc` and scale `scale`, the median is:
///
// tex: m=\mathrm{loc}+\frac{\mathrm{scale}}{2}
/// ![uniform.median(loc, scale)](https://codeberg.org/esuriddick/rustylab/raw/branch/main/images/equations/9f2a8434e969e842.svg)
///
/// ## Arguments
/// * `loc` — Lower bound of the support (default: 0).
/// * `scale` — Width of the support, so the upper bound is `loc + scale` (default: 1).
///
/// ## Returns
/// The median of the continuous uniform distribution on `[loc, loc + scale]`.
///
/// ## Examples
/// ```
/// >>> from rustylab.stats import uniform
///
/// >>> uniform.median(0.0, 1.0)
/// 0.5
///
/// >>> uniform.median(0.0, 3.0)
/// 1.5
///
/// >>> uniform.median(2.5, 4.0)
/// 4.5
/// ```
///
/// ## References
/// * [Continuous Uniform Distribution](https://en.wikipedia.org/wiki/Continuous_uniform_distribution)
/// * [Median](https://en.wikipedia.org/wiki/Median)
#[pyfunction(name = "median")]
#[pyo3(signature = (loc = Arg::Scalar(0.0), scale = Arg::Scalar(1.0)))]
#[pyo3(text_signature = "(loc=0.0, scale=1.0)")]
pub fn median_py(py: Python<'_>, loc: Arg<f64>, scale: Arg<f64>) -> PyResult<Py<PyAny>> {
    broadcast2(py, loc, scale, median)
}

/// # Mean [mean]
/// Computes the mean of the continuous uniform distribution,
/// parameterized by location (`loc`) and scale (`scale`).
///
/// Because the density is flat, the centre of mass of the uniform distribution is the
/// midpoint of its support, so the mean equals the median.
///
/// ## Mathematical Definition
/// For a continuous uniform distribution with location `loc` and scale `scale`, the mean is:
///
// tex: \mathbb{E}[X]=\mathrm{loc}+\frac{\mathrm{scale}}{2}
/// ![uniform.mean(loc, scale)](https://codeberg.org/esuriddick/rustylab/raw/branch/main/images/equations/36b1ec108491bbcd.svg)
///
/// ## Arguments
/// * `loc` — Lower bound of the support (default: 0).
/// * `scale` — Width of the support, so the upper bound is `loc + scale` (default: 1).
///
/// ## Returns
/// The expected value of the continuous uniform distribution on `[loc, loc + scale]`.
///
/// ## Examples
/// ```
/// >>> from rustylab.stats import uniform
///
/// >>> uniform.mean(0.0, 1.0)
/// 0.5
///
/// >>> uniform.mean(0.0, 3.0)
/// 1.5
///
/// >>> uniform.mean(2.5, 4.0)
/// 4.5
/// ```
///
/// ## References
/// * [Continuous Uniform Distribution](https://en.wikipedia.org/wiki/Continuous_uniform_distribution)
/// * [Expected Value](https://en.wikipedia.org/wiki/Expected_value)
#[pyfunction(name = "mean")]
#[pyo3(signature = (loc = Arg::Scalar(0.0), scale = Arg::Scalar(1.0)))]
#[pyo3(text_signature = "(loc=0.0, scale=1.0)")]
pub fn mean_py(py: Python<'_>, loc: Arg<f64>, scale: Arg<f64>) -> PyResult<Py<PyAny>> {
    broadcast2(py, loc, scale, mean)
}

/// # Variance [var]
/// Computes the variance of the continuous uniform distribution,
/// parameterized by location (`loc`) and scale (`scale`).
///
/// The variance of a uniform distribution depends only on the width of its support: it is
/// the squared width divided by twelve. The location (`loc`) only shifts the support, so it
/// leaves the spread untouched.
///
/// ## Mathematical Definition
/// For a continuous uniform distribution with location `loc` and scale `scale`, the variance is:
///
// tex: \sigma^2(X)=\frac{\mathrm{scale}^{2}}{12}
/// ![uniform.var(loc, scale)](https://codeberg.org/esuriddick/rustylab/raw/branch/main/images/equations/7c45e0a7731c78b5.svg)
///
/// ## Arguments
/// * `loc` — Lower bound of the support (default: 0). This parameter does not affect the variance.
/// * `scale` — Width of the support, so the upper bound is `loc + scale` (default: 1).
///
/// ## Returns
/// The variance of the continuous uniform distribution on `[loc, loc + scale]`. The result is
/// unaffected by `loc`.
///
/// ## Examples
/// ```
/// >>> from rustylab.stats import uniform
///
/// >>> uniform.var(0.0, 1.0)
/// 0.08333333333333333
///
/// >>> uniform.var(0.0, 3.0)
/// 0.75
///
/// >>> uniform.var(2.5, 4.0)
/// 1.3333333333333333
/// ```
///
/// ## References
/// * [Continuous Uniform Distribution](https://en.wikipedia.org/wiki/Continuous_uniform_distribution)
/// * [Variance](https://en.wikipedia.org/wiki/Variance)
#[pyfunction(name = "var")]
#[pyo3(signature = (loc = Arg::Scalar(0.0), scale = Arg::Scalar(1.0)))]
#[pyo3(text_signature = "(loc=0.0, scale=1.0)")]
pub fn var_py(py: Python<'_>, loc: Arg<f64>, scale: Arg<f64>) -> PyResult<Py<PyAny>> {
    broadcast2(py, loc, scale, var)
}

/// # Standard Deviation [std]
/// Computes the standard deviation of the continuous uniform distribution,
/// parameterized by location (`loc`) and scale (`scale`).
///
/// The standard deviation of a uniform distribution is the width of its support divided by
/// the square root of twelve. The location (`loc`) only shifts the support, so it leaves the
/// spread untouched.
///
/// ## Mathematical Definition
/// For a continuous uniform distribution with location `loc` and scale `scale`, the standard
/// deviation is:
///
// tex: \sigma(X)=\frac{\mathrm{scale}}{\sqrt{12}}
/// ![uniform.std(loc, scale)](https://codeberg.org/esuriddick/rustylab/raw/branch/main/images/equations/6bc9e0f1b6b7c102.svg)
///
/// ## Arguments
/// * `loc` — Lower bound of the support (default: 0). This parameter does not affect the standard deviation.
/// * `scale` — Width of the support, so the upper bound is `loc + scale` (default: 1).
///
/// ## Returns
/// The standard deviation of the continuous uniform distribution on `[loc, loc + scale]`. The
/// result is unaffected by `loc`.
///
/// ## Examples
/// ```
/// >>> from rustylab.stats import uniform
///
/// >>> uniform.std(0.0, 1.0)
/// 0.28867513459481287
///
/// >>> uniform.std(0.0, 3.0)
/// 0.8660254037844386
///
/// >>> uniform.std(2.5, 4.0)
/// 1.1547005383792515
/// ```
///
/// ## References
/// * [Continuous Uniform Distribution](https://en.wikipedia.org/wiki/Continuous_uniform_distribution)
/// * [Standard Deviation](https://en.wikipedia.org/wiki/Standard_deviation)
#[pyfunction(name = "std")]
#[pyo3(signature = (loc = Arg::Scalar(0.0), scale = Arg::Scalar(1.0)))]
#[pyo3(text_signature = "(loc=0.0, scale=1.0)")]
pub fn std_py(py: Python<'_>, loc: Arg<f64>, scale: Arg<f64>) -> PyResult<Py<PyAny>> {
    broadcast2(py, loc, scale, std)
}

/// # Confidence Interval [interval]
/// Computes the central confidence interval for a continuous uniform distribution.
///
/// The interval leaves an equal probability mass `α/2` in each tail, where `α = 1 − confidence`.
/// Because the uniform distribution is symmetric, the resulting interval is centred on the
/// median.
///
/// ## Mathematical Definition
/// For a continuous uniform distribution with location `loc` and scale `scale`, the central confidence interval is:
///
// tex: [L,U]=\left[F^{-1}\!\left(\tfrac{\alpha}{2}\mid \mathrm{loc},\mathrm{scale}\right),F^{-1}\!\left(1-\tfrac{\alpha}{2}\mid \mathrm{loc},\mathrm{scale}\right)\right],\quad\alpha=1-\mathrm{confidence}
/// ![uniform.interval(confidence, loc, scale)](https://codeberg.org/esuriddick/rustylab/raw/branch/main/images/equations/3e49ff90015bffb5.svg)
///
/// Where `F⁻¹(q | loc, scale)` is the continuous uniform distribution quantile function (PPF).
///
/// ## Arguments
/// * `confidence` — Desired confidence level in `[0, 1]`.
/// * `loc` — Lower bound of the support (default: 0).
/// * `scale` — Width of the support, so the upper bound is `loc + scale` (default: 1).
///
/// ## Returns
/// A tuple `(L, U)` representing the lower and upper bounds of the central confidence interval
/// for the continuous uniform distribution. Returns `(loc, loc + scale)` when `confidence = 1`.
///
/// ## Examples
/// ```
/// >>> from rustylab.stats import uniform
///
/// >>> uniform.interval(0.95, 0.0, 1.0)
/// (0.025000000000000022, 0.975)
///
/// >>> uniform.interval(0.99, 0.0, 3.0)
/// (0.015000000000000013, 2.985)
///
/// >>> uniform.interval(0.9, 2.5, 4.0)
/// (2.7, 6.3)
/// ```
/// 
/// ## Expression
/// A struct column with fields `lower` and `upper`.
///
/// ## References
/// * [Continuous Uniform Distribution](https://en.wikipedia.org/wiki/Continuous_uniform_distribution)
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
fn stats_uniform_rvs_expr(inputs: &[Series], kwargs: RvsKwargs) -> PolarsResult<Series> {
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
fn stats_uniform_pdf_expr(inputs: &[Series]) -> PolarsResult<Series> {
    broadcast3_series(inputs[0].name().as_str(), &inputs[0], &inputs[1], &inputs[2], pdf)
}

#[polars_expr(output_type = Float64)]
fn stats_uniform_cdf_expr(inputs: &[Series]) -> PolarsResult<Series> {
    broadcast3_series(inputs[0].name().as_str(), &inputs[0], &inputs[1], &inputs[2], cdf)
}

#[polars_expr(output_type = Float64)]
fn stats_uniform_sf_expr(inputs: &[Series]) -> PolarsResult<Series> {
    broadcast3_series(inputs[0].name().as_str(), &inputs[0], &inputs[1], &inputs[2], sf)
}

#[polars_expr(output_type = Float64)]
fn stats_uniform_ppf_expr(inputs: &[Series]) -> PolarsResult<Series> {
    broadcast3_series(inputs[0].name().as_str(), &inputs[0], &inputs[1], &inputs[2], ppf)
}

#[polars_expr(output_type = Float64)]
fn stats_uniform_isf_expr(inputs: &[Series]) -> PolarsResult<Series> {
    broadcast3_series(inputs[0].name().as_str(), &inputs[0], &inputs[1], &inputs[2], isf)
}

#[polars_expr(output_type = Float64)]
fn stats_uniform_median_expr(inputs: &[Series]) -> PolarsResult<Series> {
    broadcast2_series(inputs[0].name().as_str(), &inputs[0], &inputs[1], median)
}

#[polars_expr(output_type = Float64)]
fn stats_uniform_mean_expr(inputs: &[Series]) -> PolarsResult<Series> {
    broadcast2_series(inputs[0].name().as_str(), &inputs[0], &inputs[1], mean)
}

#[polars_expr(output_type = Float64)]
fn stats_uniform_var_expr(inputs: &[Series]) -> PolarsResult<Series> {
    broadcast2_series(inputs[0].name().as_str(), &inputs[0], &inputs[1], var)
}

#[polars_expr(output_type = Float64)]
fn stats_uniform_std_expr(inputs: &[Series]) -> PolarsResult<Series> {
    broadcast2_series(inputs[0].name().as_str(), &inputs[0], &inputs[1], std)
}

#[polars_expr(output_type = Float64)]
fn stats_uniform_interval_low_expr(inputs: &[Series]) -> PolarsResult<Series> {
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
fn stats_uniform_interval_high_expr(inputs: &[Series]) -> PolarsResult<Series> {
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
