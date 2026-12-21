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
use core::f64::consts::{PI, FRAC_1_PI};
use polars::prelude::*;
use serde::Deserialize;
use rayon::prelude::*;
use fastrand::Rng;
use crate::constants::CHUNK_SIZE;
use crate::utils::{vec_to_pyseries, splitmix64};

//-----------------------------------------------------------------------------#
// ---- CAUCHY DISTRIBUTION
//-----------------------------------------------------------------------------#

// RUST
//-----------------------------------------------------------------------------#
/// The standard Cauchy quantile `tan(π(p - ½))`, split by which side of the angle is small.
///
/// `tan` has derivative `1 + tan²`, so it is accurate exactly where its argument is
/// small and loses a digit per decade a hair from ±π/2. Each band therefore evaluates
/// the form whose argument stays inside [-π/4; π/4]:
///
/// * Central band `|p - ½| ≤ ¼`: `tan(π(p - ½))` directly. `p - 0.5` is exact
///   (Sterbenz, p ∈ [¼; 1]), so the quantile is correctly rounded next to the median —
///   the folded cotangent below hands `tan` an argument a hair from ±π/2 there, and
///   the ulp of that argument alone costs ~2.2e-16/(π|p - ½|) of the result: eight
///   digits at p = ½ ± 1e-8.
/// * Tails: `tan(π(p - ½)) = -cot(πp) = -1/tan(π·folded)` with `p` folded into
///   (-¼; ¼), so the small side of the angle is again the one evaluated. At
///   `p = 1e-300` this returns the correctly rounded `-3.183098861837907e299`; the
///   naive `tan(π(p - ½))` does not.
///
/// The reciprocal overflows to ±∞ for `p` below ~1e-308, which is the honest answer:
/// the true quantile there is larger than `f64::MAX`.
fn standard_quantile(p: f64) -> f64 {
    // Engine
    if (p - 0.5).abs() <= 0.25 {
        return (PI * (p - 0.5)).tan();
    }

    let folded: f64 = if p < 0.5 {
        p
    } else {
        p - 1.0
    };
    let result: f64 = -1.0 / (PI * folded).tan();

    // Output(s)
    return result;
}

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
                    // `rng.f64()` draws from [0; 1), and a draw of exactly 0 would land the
                    // fold on 0 and turn the reciprocal into an infinity. The smallest
                    // normal is the nearest draw that still has a representable quantile,
                    // so the sampler stays total for every seed.
                    let u: f64 = rng.f64().max(f64::MIN_POSITIVE);
                    *val = scale.mul_add(standard_quantile(u), loc);
                }
            });
    }

    // Output(s)
    return Ok(result);
}

/// One Cauchy draw, keyed by `index` rather than by position in a stream.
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
    let u: f64 = rng.f64().max(f64::MIN_POSITIVE);
    let result: f64 = scale.mul_add(standard_quantile(u), loc);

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
    // An infinite `scale` spreads the mass so thin that the density is zero everywhere,
    // which is the limit rather than a violation.
    //
    // Safeguard: `z * z` overflows past |z| ~ 1.34e154, long after the density has
    // settled onto its tail form 1/(π·scale·z²). Squaring the reciprocal instead keeps
    // the intermediate in range and lets the far tail decay into the subnormals rather
    // than snapping to zero.
    let result: f64 = if scale == f64::INFINITY {
        0.0
    } else {
        let z: f64 = (x - loc) / scale;
        if z.abs() > 1e154 {
            let inv: f64 = 1.0 / z;
            FRAC_1_PI * inv * inv / scale
        } else {
            FRAC_1_PI / z.mul_add(z, 1.0) / scale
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
    // `½ + atan(z)/π` loses the whole answer in the left tail, where `atan(z) → -π/2`
    // and the two halves cancel: at z = -1e10 the true 3.18e-11 survives with about
    // five digits. `atan2(1, -z)` is the same angle read from the other side of the
    // unit circle - it lands in (0; π), collapses to +0 as z → -∞ instead of to a
    // difference of two halves, and needs no branch either for the sign of `z` or for
    // `z = 0`, where IEEE fixes `atan2(1, ±0) = π/2` and the result is exactly ½.
    let result: f64 = {
        let z: f64 = if scale == f64::INFINITY {
            0.0
        } else {
            (x - loc) / scale
        };
        1.0_f64.atan2(-z) / PI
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
    // The mirror image of `cdf`: the survival function is the same angle measured from
    // the other end, so the small side is again the one read directly.
    let result: f64 = {
        let z: f64 = if scale == f64::INFINITY {
            0.0
        } else {
            (x - loc) / scale
        };
        1.0_f64.atan2(z) / PI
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

    // Closed form, through the cotangent - the same map `rvs` inverts
    else {
        result = standard_quantile(q).mul_add(scale, loc);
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
    // The tails decay like 1/x², so ∫|x|f(x)dx diverges and the first moment does not
    // exist. NaN is the same answer `t` gives for df ≤ 1 - which is this distribution.
    let result: f64 = f64::NAN;

    // Output(s)
    return Ok(result);
}

pub fn var(_loc: f64, scale: f64) -> PMFResult<f64> {
    // Input(s)
    if scale <= 0.0 || scale.is_nan() {
        return Err(PMFError::value("Parameter 'scale' must be > 0 and not missing."));
    }

    // Engine
    // There is no mean to take a second moment about, so the variance is undefined
    // rather than infinite.
    let result: f64 = f64::NAN;

    // Output(s)
    return Ok(result);
}

pub fn std(_loc: f64, scale: f64) -> PMFResult<f64> {
    // Input(s)
    if scale <= 0.0 || scale.is_nan() {
        return Err(PMFError::value("Parameter 'scale' must be > 0 and not missing."));
    }

    // Engine
    let result: f64 = f64::NAN;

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
/// Generates random variates from the Cauchy (Lorentz) distribution with location `loc`
/// and scale `scale`.
///
/// The Cauchy distribution is a continuous probability distribution whose density is
/// symmetric about `loc` but whose tails decay only like `1/x²`, so slowly that no moment
/// of any order exists. It is the ratio of two independent standard normals, and the
/// Student's t distribution with one degree of freedom.
///
/// The returned values are sampled by inverse transform: a uniform draw is folded into
/// the half-open interval around the median and passed through the cotangent, which is
/// what keeps the far tails - the part of a Cauchy sample that actually matters - correct
/// to the last bit.
///
/// ## Arguments
/// * `loc` — Location parameter (x₀) of the distribution (default: 0).
/// * `scale` — Scale parameter (γ) of the distribution (default: 1).
/// * `size` — Number of random variates to generate (default: 1).
/// * `random_state` — Seed for reproducible sampling (default: None).
///
/// ## Returns
/// A Polars Series of length `size` containing independent Cauchy random variates with
/// location `loc` and scale `scale`. If `scale` is 0, the output is a Polars Series of
/// `loc` values.
///
/// ## Examples
/// ```
/// >>> from rustylab.stats import cauchy
///
/// >>> cauchy.rvs(0, 1, 5, 123).to_list()
/// [-0.36212215203734077,
/// -0.16186968550871733,
/// -0.8867091704093625,
/// -9.804072258249866,
/// 1.081370128676041]
///
/// >>> cauchy.rvs(-10, 1, random_state = 123).to_list()
/// [-10.36212215203734]
///
/// >>> cauchy.rvs(0, 2, random_state = 123).to_list()
/// [-0.7242443040746815]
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
/// ...     .with_columns(draw = expr.stats.cauchy.rvs("loc", random_state = 123))
/// ...     .collect())
/// ```
///
/// `cauchy.rvs` and `expr.stats.cauchy.rvs` do **not** produce the same values for the same
/// `random_state`, and cannot be made to. The function `cauchy.rvs` walks one sequential stream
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
/// df.with_columns(draw = expr.stats.cauchy.rvs("loc", random_state=404).over("site"))
/// ```
///
/// ```
/// ┌──────┬──────┬────────────┐
/// │ site ┆ loc  ┆  draw      │
/// ╞══════╪══════╪════════════╡
/// │ A    ┆  2   ┆  2.9594    │
/// │ A    ┆  2   ┆  0.999045  │
/// │ A    ┆  2   ┆  2.286145  │
/// │ A    ┆  2   ┆  1.404491  │
/// │ B    ┆  2   ┆  2.9594    │  ← site B is a carbon copy of site A
/// │ B    ┆  2   ┆  0.999045  │
/// │ B    ┆  2   ┆  2.286145  │
/// │ B    ┆  2   ┆  1.404491  │
/// └──────┴──────┴────────────┘
/// ```
///
/// `group_by().agg()` does the same thing — `A` and `B` both receive `[2.9594, 0.999045, 2.286145, 1.404491]`.
/// Two sites you meant to simulate independently are perfectly correlated, and nothing
/// errors.
///
/// In order to fix this, add a global row index before grouping and pass it as `index`:
///
/// ```python
/// df.with_row_index("row").with_columns(
///     draw = expr.stats.cauchy.rvs("loc", random_state=404, index="row").over("site")
/// )
/// ```
///
/// ```
/// ┌─────┬──────┬──────┬────────────┐
/// │ row ┆ site ┆ loc  ┆  draw      │
/// ╞═════╪══════╪══════╪════════════╡
/// │ 0   ┆ A    ┆  2   ┆  2.9594    │
/// │ 1   ┆ A    ┆  2   ┆  0.999045  │
/// │ 2   ┆ A    ┆  2   ┆  2.286145  │
/// │ 3   ┆ A    ┆  2   ┆  1.404491  │
/// │ 4   ┆ B    ┆  2   ┆ -1.157574  │  ← independent now
/// │ 5   ┆ B    ┆  2   ┆  2.761     │
/// │ 6   ┆ B    ┆  2   ┆  1.438492  │
/// │ 7   ┆ B    ┆  2   ┆  3.13855   │
/// └─────┴──────┴──────┴────────────┘
/// ```
///
/// And for `agg`, with `with_row_index` before the `group_by`:
///
/// ```python
/// df.with_row_index("row").group_by("site", maintain_order=True).agg(
///     draws = expr.stats.cauchy.rvs("loc", random_state=404, index="row")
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
/// slicing. It is *not* equal to `stats.cauchy.rvs` with the same `random_state`: the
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
/// * [Cauchy Distribution](https://en.wikipedia.org/wiki/Cauchy_distribution)
/// * [Inverse Transform Sampling](https://en.wikipedia.org/wiki/Inverse_transform_sampling)
/// * [Trigonometric Identities](https://en.wikipedia.org/wiki/List_of_trigonometric_identities)
#[pyfunction(name = "rvs")]
#[pyo3(signature = (loc = 0.0, scale = 1.0, size = 1, random_state = None))]
pub fn rvs_py(py: Python<'_>, loc: f64, scale: f64, size: usize, random_state: Option<u64>) -> PMFResult<PySeries> {
    let result: Vec<f64> = rvs_detach(py, size, || rvs(loc, scale, size, random_state))?;
    return Ok(vec_to_pyseries("cauchy", result));
}

/// # Probability Density Function [pdf]
/// Computes the Probability Density Function (PDF) of the Cauchy (Lorentz) distribution,
/// parameterized by location (`loc`) and scale (`scale`).
///
/// The Cauchy distribution is a continuous probability distribution symmetric about `loc`,
/// with tails so heavy that no moment exists. The PDF gives the relative likelihood of the
/// random variable taking a specific value `x`, given the distribution's location (`loc`)
/// and scale (`scale`).
///
/// ## Mathematical Definition
/// For a Cauchy distribution with location `loc` and scale `scale`, the PDF is:
///
// tex: f(x\mid \mathrm{loc},\mathrm{scale})=\frac{1}{\pi\,\mathrm{scale}\left[1+\left(\frac{x-\mathrm{loc}}{\mathrm{scale}}\right)^2\right]}
/// ![cauchy.pdf(x, loc, scale)](https://codeberg.org/esuriddick/rustylab/raw/branch/main/images/equations/b0294c444bb1e57c.svg)
///
/// ## Arguments
/// * `x` — Evaluation point of the PDF.
/// * `loc` — Location parameter (x₀) of the distribution (default: 0).
/// * `scale` — Scale parameter (γ) of the distribution (default: 1).
///
/// ## Returns
/// The value of the PDF at `x` for a Cauchy distribution with location `loc` and scale
/// `scale`.
///
/// ## Examples
/// ```
/// >>> from rustylab.stats import cauchy
///
/// >>> cauchy.pdf(0.0)
/// 0.3183098861837907
///
/// >>> cauchy.pdf(1.0)
/// 0.15915494309189535
///
/// >>> cauchy.pdf(0.0, 0.0, 0.5)
/// 0.6366197723675814
/// ```
///
/// ## References
/// * [Cauchy Distribution](https://en.wikipedia.org/wiki/Cauchy_distribution)
/// * [Probability Density Function](https://en.wikipedia.org/wiki/Probability_density_function)
#[pyfunction(name = "pdf")]
#[pyo3(signature = (x, loc = Arg::Scalar(0.0), scale = Arg::Scalar(1.0)))]
#[pyo3(text_signature = "(x, loc=0.0, scale=1.0)")]
pub fn pdf_py(py: Python<'_>, x: Arg<f64>, loc: Arg<f64>, scale: Arg<f64>) -> PyResult<Py<PyAny>> {
    broadcast3(py, x, loc, scale, pdf)
}

/// # Cumulative Distribution Function [cdf]
/// Computes the Cumulative Distribution Function (CDF) of the Cauchy (Lorentz) distribution,
/// parameterized by location (`loc`) and scale (`scale`).
///
/// The CDF of a Cauchy distribution gives the probability that a random variable drawn from
/// the distribution is less than or equal to a value `x`. Because the tails decay only like
/// `1/x`, the CDF approaches 0 and 1 far more slowly than a normal one: it is still short of
/// its bounds by about 3.2e-11 ten billion scales away from `loc`.
///
/// ## Mathematical Definition
/// For a Cauchy distribution with location `loc` and scale `scale`, the CDF is:
///
// tex: F(x\mid \mathrm{loc},\mathrm{scale})=\frac{1}{2}+\frac{1}{\pi}\arctan\left(\frac{x-\mathrm{loc}}{\mathrm{scale}}\right)
/// ![cauchy.cdf(x, loc, scale)](https://codeberg.org/esuriddick/rustylab/raw/branch/main/images/equations/d6c6950f15b39a56.svg)
///
/// ## Arguments
/// * `x` — Evaluation point of the CDF.
/// * `loc` — Location parameter (x₀) of the distribution (default: 0).
/// * `scale` — Scale parameter (γ) of the distribution (default: 1).
///
/// ## Returns
/// The value of the CDF at `x` for a Cauchy distribution with location `loc` and scale
/// `scale`.
///
/// ## Examples
/// ```
/// >>> from rustylab.stats import cauchy
///
/// >>> cauchy.cdf(0)
/// 0.5
///
/// >>> cauchy.cdf(1)
/// 0.75
///
/// >>> cauchy.cdf(0, 0, 0.5)
/// 0.5
/// ```
///
/// ## References
/// * [Cauchy Distribution](https://en.wikipedia.org/wiki/Cauchy_distribution)
/// * [Cumulative Distribution Function](https://en.wikipedia.org/wiki/Cumulative_distribution_function)
/// * [atan2](https://en.wikipedia.org/wiki/Atan2)
#[pyfunction(name = "cdf")]
#[pyo3(signature = (x, loc = Arg::Scalar(0.0), scale = Arg::Scalar(1.0)))]
#[pyo3(text_signature = "(x, loc=0.0, scale=1.0)")]
pub fn cdf_py(py: Python<'_>, x: Arg<f64>, loc: Arg<f64>, scale: Arg<f64>) -> PyResult<Py<PyAny>> {
    broadcast3(py, x, loc, scale, cdf)
}

/// # Survival Function [sf]
/// Computes the Survival Function (SF) of the Cauchy (Lorentz) distribution,
/// parameterized by location (`loc`) and scale (`scale`).
///
/// The SF of a Cauchy distribution gives the probability that a random variable drawn from
/// the distribution is greater than a value `x`. It is evaluated from the small side rather
/// than as `1 - cdf(x)`, so the upper tail keeps its full relative accuracy.
///
/// ## Mathematical Definition
/// For a Cauchy distribution with location `loc` and scale `scale`, the SF is:
///
// tex: S(x\mid \mathrm{loc},\mathrm{scale})=\frac{1}{2}-\frac{1}{\pi}\arctan\left(\frac{x-\mathrm{loc}}{\mathrm{scale}}\right)
/// ![cauchy.sf(x, loc, scale)](https://codeberg.org/esuriddick/rustylab/raw/branch/main/images/equations/627c6625a8db2774.svg)
///
/// ## Arguments
/// * `x` — Evaluation point of the SF.
/// * `loc` — Location parameter (x₀) of the distribution (default: 0).
/// * `scale` — Scale parameter (γ) of the distribution (default: 1).
///
/// ## Returns
/// The value of the SF at `x` for a Cauchy distribution with location `loc` and scale
/// `scale`.
///
/// ## Examples
/// ```
/// >>> from rustylab.stats import cauchy
///
/// >>> cauchy.sf(0)
/// 0.5
///
/// >>> cauchy.sf(1)
/// 0.25
///
/// >>> cauchy.sf(0, 0, 0.5)
/// 0.5
/// ```
///
/// ## References
/// * [Cauchy Distribution](https://en.wikipedia.org/wiki/Cauchy_distribution)
/// * [Survival Function](https://en.wikipedia.org/wiki/Survival_function)
/// * [atan2](https://en.wikipedia.org/wiki/Atan2)
#[pyfunction(name = "sf")]
#[pyo3(signature = (x, loc = Arg::Scalar(0.0), scale = Arg::Scalar(1.0)))]
#[pyo3(text_signature = "(x, loc=0.0, scale=1.0)")]
pub fn sf_py(py: Python<'_>, x: Arg<f64>, loc: Arg<f64>, scale: Arg<f64>) -> PyResult<Py<PyAny>> {
    broadcast3(py, x, loc, scale, sf)
}

/// # Percent-Point Function [ppf]
/// Computes the Percent Point Function (PPF), also known as the quantile function, of the
/// Cauchy (Lorentz) distribution, parameterized by location (`loc`) and scale (`scale`).
///
/// The PPF of a Cauchy distribution gives the value `x` such that the probability of a random
/// variable drawn from the distribution being less than or equal to `x` is `q`. The quantiles
/// grow like `1/q` as `q` approaches 0, which is why the tangent is evaluated through its
/// reciprocal rather than next to ±π/2.
///
/// ## Mathematical Definition
/// For a Cauchy distribution with location `loc` and scale `scale`, the PPF is:
///
// tex: F^{-1}(q\mid \mathrm{loc},\mathrm{scale})=\mathrm{loc}+\mathrm{scale}\,\tan\left[\pi\left(q-\frac{1}{2}\right)\right]
/// ![cauchy.ppf(q, loc, scale)](https://codeberg.org/esuriddick/rustylab/raw/branch/main/images/equations/4497c99c947fa579.svg)
///
/// ## Arguments
/// * `q` — Target cumulative probability.
/// * `loc` — Location parameter (x₀) of the distribution (default: 0).
/// * `scale` — Scale parameter (γ) of the distribution (default: 1).
///
/// ## Returns
/// The value `x` such that `P(X ≤ x) = q` for a Cauchy distribution with location `loc` and
/// scale `scale`. Returns `-∞` when `q = 0` and `+∞` when `q = 1`.
///
/// ## Examples
/// ```
/// >>> from rustylab.stats import cauchy
///
/// >>> cauchy.ppf(0.5)
/// 0.0
///
/// >>> cauchy.ppf(0.75)
/// 0.9999999999999999
///
/// >>> cauchy.ppf(0.5, 0, 0.5)
/// 0.0
/// ```
///
/// ## References
/// * [Cauchy Distribution](https://en.wikipedia.org/wiki/Cauchy_distribution)
/// * [Quantile Function](https://en.wikipedia.org/wiki/Quantile_function)
/// * [Trigonometric Identities](https://en.wikipedia.org/wiki/List_of_trigonometric_identities)
#[pyfunction(name = "ppf")]
#[pyo3(signature = (q, loc = Arg::Scalar(0.0), scale = Arg::Scalar(1.0)))]
#[pyo3(text_signature = "(q, loc=0.0, scale=1.0)")]
pub fn ppf_py(py: Python<'_>, q: Arg<f64>, loc: Arg<f64>, scale: Arg<f64>) -> PyResult<Py<PyAny>> {
    broadcast3(py, q, loc, scale, ppf)
}

/// # Inverse Survival Function [isf]
/// Computes the Inverse Survival Function (ISF), i.e. the inverse of the Survival
/// Function (SF), of the Cauchy distribution, parameterized by location (`loc`) and
/// scale (`scale`).
///
/// The ISF returns the value `x` such that the probability of a random variable being
/// **greater than** `x` equals `q`; equivalently `isf(q) = ppf(1 − q)`.
///
/// ## Mathematical Definition
/// For a Cauchy distribution with location `loc` and scale `scale`, the ISF is:
///
// tex: S^{-1}(q\mid \mathrm{loc},\mathrm{scale})=\mathrm{loc}-\mathrm{scale}\,\tan\left[\pi\left(q-\frac{1}{2}\right)\right]
/// ![cauchy.isf(q, loc, scale)](https://codeberg.org/esuriddick/rustylab/raw/branch/main/images/equations/a5f5a85dc232e3e5.svg)
///
/// ## Arguments
/// * `q` — Target upper‑tail (survival) probability.
/// * `loc` — Location parameter (x₀) of the distribution (default: 0).
/// * `scale` — Scale parameter (γ) of the distribution (default: 1).
///
/// ## Returns
/// The value `x` such that `P(X > x) = q` for a Cauchy distribution with location `loc` and
/// scale `scale`. Returns `+∞` when `q = 0` and `-∞` when `q = 1`.
///
/// ## Examples
/// ```
/// >>> from rustylab.stats import cauchy
///
/// >>> cauchy.isf(0.75)
/// -0.9999999999999999
///
/// >>> cauchy.isf(0.25)
/// 0.9999999999999999
///
/// >>> cauchy.isf(0.1, 5.0, 2.0)
/// 11.155367074350508
/// ```
///
/// ## References
/// * [Cauchy Distribution](https://en.wikipedia.org/wiki/Cauchy_distribution)
/// * [Survival Function](https://en.wikipedia.org/wiki/Survival_function)
#[pyfunction(name = "isf")]
#[pyo3(signature = (q, loc = Arg::Scalar(0.0), scale = Arg::Scalar(1.0)))]
#[pyo3(text_signature = "(q, loc=0.0, scale=1.0)")]
pub fn isf_py(py: Python<'_>, q: Arg<f64>, loc: Arg<f64>, scale: Arg<f64>) -> PyResult<Py<PyAny>> {
    broadcast3(py, q, loc, scale, isf)
}

/// # Median [median]
/// Computes the median of the Cauchy (Lorentz) distribution,
/// parameterized by location (`loc`) and scale (`scale`).
///
/// The median of a Cauchy distribution is its location (`loc`) parameter, the distribution
/// being symmetric about it. It is also the only measure of centre the Cauchy has: the mean
/// does not exist.
///
/// ## Mathematical Definition
/// For a Cauchy distribution with location `loc` and scale `scale`, the median is:
///
// tex: m=\mathrm{loc}
/// ![cauchy.median(loc, scale)](https://codeberg.org/esuriddick/rustylab/raw/branch/main/images/equations/89a2f1d038bdb43a.svg)
///
/// ## Arguments
/// * `loc` — Location parameter (x₀) of the distribution (default: 0).
/// * `scale` — Scale parameter (γ) of the distribution (default: 1).
///
/// ## Returns
/// The median of the Cauchy distribution with location `loc` and scale `scale`.
///
/// ## Examples
/// ```
/// >>> from rustylab.stats import cauchy
///
/// >>> cauchy.median(0.0, 1.0)
/// 0.0
///
/// >>> cauchy.median(2.0, 0.5)
/// 2.0
///
/// >>> cauchy.median(3.5, 1.2)
/// 3.5
/// ```
///
/// ## References
/// * [Cauchy Distribution](https://en.wikipedia.org/wiki/Cauchy_distribution)
/// * [Median](https://en.wikipedia.org/wiki/Median)
#[pyfunction(name = "median")]
#[pyo3(signature = (loc = Arg::Scalar(0.0), scale = Arg::Scalar(1.0)))]
#[pyo3(text_signature = "(loc=0.0, scale=1.0)")]
pub fn median_py(py: Python<'_>, loc: Arg<f64>, scale: Arg<f64>) -> PyResult<Py<PyAny>> {
    broadcast2(py, loc, scale, median)
}

/// # Mean [mean]
/// Computes the mean of the Cauchy (Lorentz) distribution,
/// parameterized by location (`loc`) and scale (`scale`).
///
/// The Cauchy distribution has **no** mean. Its tails decay like `1/x²`, so the integral
/// defining the first moment diverges at both ends and no principal value is assigned; a
/// sample mean therefore does not converge as the sample grows, and is itself Cauchy with
/// the same scale. Use `median` instead.
///
/// ## Mathematical Definition
/// For a Cauchy distribution with location `loc` and scale `scale`, the mean is:
///
// tex: \mathbb{E}[X]\;\text{does not exist}
/// ![cauchy.mean(loc, scale)](https://codeberg.org/esuriddick/rustylab/raw/branch/main/images/equations/f44833d69fc26bee.svg)
///
/// ## Arguments
/// * `loc` — Location parameter (x₀) of the distribution (default: 0).
/// * `scale` — Scale parameter (γ) of the distribution (default: 1).
///
/// ## Returns
/// `NaN`, the mean of a Cauchy distribution being undefined for every `loc` and `scale`.
///
/// ## Examples
/// ```
/// >>> from rustylab.stats import cauchy
///
/// >>> cauchy.mean(0.0, 1.0)
/// nan
///
/// >>> cauchy.mean(2.0, 0.5)
/// nan
///
/// >>> cauchy.mean(3.5, 1.2)
/// nan
/// ```
///
/// ## References
/// * [Cauchy Distribution](https://en.wikipedia.org/wiki/Cauchy_distribution)
/// * [Expected Value](https://en.wikipedia.org/wiki/Expected_value)
#[pyfunction(name = "mean")]
#[pyo3(signature = (loc = Arg::Scalar(0.0), scale = Arg::Scalar(1.0)))]
#[pyo3(text_signature = "(loc=0.0, scale=1.0)")]
pub fn mean_py(py: Python<'_>, loc: Arg<f64>, scale: Arg<f64>) -> PyResult<Py<PyAny>> {
    broadcast2(py, loc, scale, mean)
}

/// # Variance [var]
/// Computes the variance of the Cauchy (Lorentz) distribution,
/// parameterized by location (`loc`) and scale (`scale`).
///
/// The Cauchy distribution has **no** variance. There is no mean to take a second moment
/// about, so the variance is undefined rather than infinite. The half-width at half-maximum
/// - the `scale` parameter itself - is the usual replacement measure of spread.
///
/// ## Mathematical Definition
/// For a Cauchy distribution with location `loc` and scale `scale`, the variance is:
///
// tex: \sigma^2(X)\;\text{does not exist}
/// ![cauchy.var(loc, scale)](https://codeberg.org/esuriddick/rustylab/raw/branch/main/images/equations/3e32b169590a3d77.svg)
///
/// ## Arguments
/// * `loc` — Location parameter (x₀) of the distribution (default: 0).
/// * `scale` — Scale parameter (γ) of the distribution (default: 1).
///
/// ## Returns
/// `NaN`, the variance of a Cauchy distribution being undefined for every `loc` and `scale`.
///
/// ## Examples
/// ```
/// >>> from rustylab.stats import cauchy
///
/// >>> cauchy.var(0.0, 1.0)
/// nan
///
/// >>> cauchy.var(2.0, 0.5)
/// nan
///
/// >>> cauchy.var(3.5, 1.2)
/// nan
/// ```
///
/// ## References
/// * [Cauchy Distribution](https://en.wikipedia.org/wiki/Cauchy_distribution)
/// * [Variance](https://en.wikipedia.org/wiki/Variance)
#[pyfunction(name = "var")]
#[pyo3(signature = (loc = Arg::Scalar(0.0), scale = Arg::Scalar(1.0)))]
#[pyo3(text_signature = "(loc=0.0, scale=1.0)")]
pub fn var_py(py: Python<'_>, loc: Arg<f64>, scale: Arg<f64>) -> PyResult<Py<PyAny>> {
    broadcast2(py, loc, scale, var)
}

/// # Standard Deviation [std]
/// Computes the standard deviation of the Cauchy (Lorentz) distribution,
/// parameterized by location (`loc`) and scale (`scale`).
///
/// The Cauchy distribution has **no** standard deviation, the variance it would be the
/// square root of being undefined. Use `scale`, the half-width at half-maximum, or an
/// interquantile range from `interval`.
///
/// ## Mathematical Definition
/// For a Cauchy distribution with location `loc` and scale `scale`, the standard deviation is:
///
// tex: \sigma(X)\;\text{does not exist}
/// ![cauchy.std(loc, scale)](https://codeberg.org/esuriddick/rustylab/raw/branch/main/images/equations/dffb9c1e44c3a391.svg)
///
/// ## Arguments
/// * `loc` — Location parameter (x₀) of the distribution (default: 0).
/// * `scale` — Scale parameter (γ) of the distribution (default: 1).
///
/// ## Returns
/// `NaN`, the standard deviation of a Cauchy distribution being undefined for every `loc`
/// and `scale`.
///
/// ## Examples
/// ```
/// >>> from rustylab.stats import cauchy
///
/// >>> cauchy.std(0.0, 1.0)
/// nan
///
/// >>> cauchy.std(2.0, 0.5)
/// nan
///
/// >>> cauchy.std(3.5, 1.2)
/// nan
/// ```
///
/// ## References
/// * [Cauchy Distribution](https://en.wikipedia.org/wiki/Cauchy_distribution)
/// * [Standard Deviation](https://en.wikipedia.org/wiki/Standard_deviation)
#[pyfunction(name = "std")]
#[pyo3(signature = (loc = Arg::Scalar(0.0), scale = Arg::Scalar(1.0)))]
#[pyo3(text_signature = "(loc=0.0, scale=1.0)")]
pub fn std_py(py: Python<'_>, loc: Arg<f64>, scale: Arg<f64>) -> PyResult<Py<PyAny>> {
    broadcast2(py, loc, scale, std)
}

/// # Confidence Interval [interval]
/// Computes the confidence interval of the Cauchy (Lorentz) distribution,
/// parameterized by location (`loc`) and scale (`scale`).
///
/// Because the Cauchy has no moments, this quantile interval is the only summary of spread
/// it admits - and it widens far faster with `confidence` than a normal one does: the 95%
/// interval is ±12.7 scales, against ±1.96 for a normal.
///
/// ## Mathematical Definition
/// For a Cauchy distribution with location `loc` and scale `scale`, the central
/// confidence interval at confidence level `confidence` is:
///
// tex: [L,U]=\left[F^{-1}\!\left(\tfrac{\alpha}{2}\mid \mathrm{loc},\mathrm{scale}\right),F^{-1}\!\left(1-\tfrac{\alpha}{2}\mid \mathrm{loc},\mathrm{scale}\right)\right],\quad\alpha=1-\mathrm{confidence}
/// ![cauchy.interval(confidence, loc, scale)](https://codeberg.org/esuriddick/rustylab/raw/branch/main/images/equations/3e49ff90015bffb5.svg)
///
/// Where `F⁻¹(q | loc, scale)` is the Cauchy distribution quantile function (PPF).
///
/// ## Arguments
/// * `confidence` — Desired confidence level in `[0, 1]`.
/// * `loc` — Location parameter (x₀) of the distribution (default: 0).
/// * `scale` — Scale parameter (γ) of the distribution (default: 1).
///
/// ## Returns
/// A tuple `(L, U)` representing the lower and upper bounds of the
/// central confidence interval for the Cauchy distribution.
///
/// ## Examples
/// ```
/// >>> from rustylab.stats import cauchy
///
/// cauchy.interval(0.95, 0.0, 1.0)
/// (-12.706204736174694, 12.706204736174694)
///
/// cauchy.interval(0.99, 5.0, 2.0)
/// (-122.31348232574305, 132.31348232574305)
///
/// cauchy.interval(0.27, 3.0, 0.5)
/// (2.7742413434565085, 3.2257586565434915)
/// ```
/// 
/// ## Expression
/// A struct column with fields `lower` and `upper`.
///
/// ## References
/// * [Cauchy Distribution](https://en.wikipedia.org/wiki/Cauchy_distribution)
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
fn stats_cauchy_rvs_expr(inputs: &[Series], kwargs: RvsKwargs) -> PolarsResult<Series> {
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
fn stats_cauchy_pdf_expr(inputs: &[Series]) -> PolarsResult<Series> {
    broadcast3_series(inputs[0].name().as_str(), &inputs[0], &inputs[1], &inputs[2], pdf)
}

#[polars_expr(output_type = Float64)]
fn stats_cauchy_cdf_expr(inputs: &[Series]) -> PolarsResult<Series> {
    broadcast3_series(inputs[0].name().as_str(), &inputs[0], &inputs[1], &inputs[2], cdf)
}

#[polars_expr(output_type = Float64)]
fn stats_cauchy_sf_expr(inputs: &[Series]) -> PolarsResult<Series> {
    broadcast3_series(inputs[0].name().as_str(), &inputs[0], &inputs[1], &inputs[2], sf)
}

#[polars_expr(output_type = Float64)]
fn stats_cauchy_ppf_expr(inputs: &[Series]) -> PolarsResult<Series> {
    broadcast3_series(inputs[0].name().as_str(), &inputs[0], &inputs[1], &inputs[2], ppf)
}

#[polars_expr(output_type = Float64)]
fn stats_cauchy_isf_expr(inputs: &[Series]) -> PolarsResult<Series> {
    broadcast3_series(inputs[0].name().as_str(), &inputs[0], &inputs[1], &inputs[2], isf)
}

#[polars_expr(output_type = Float64)]
fn stats_cauchy_median_expr(inputs: &[Series]) -> PolarsResult<Series> {
    broadcast2_series(inputs[0].name().as_str(), &inputs[0], &inputs[1], median)
}

#[polars_expr(output_type = Float64)]
fn stats_cauchy_mean_expr(inputs: &[Series]) -> PolarsResult<Series> {
    broadcast2_series(inputs[0].name().as_str(), &inputs[0], &inputs[1], mean)
}

#[polars_expr(output_type = Float64)]
fn stats_cauchy_var_expr(inputs: &[Series]) -> PolarsResult<Series> {
    broadcast2_series(inputs[0].name().as_str(), &inputs[0], &inputs[1], var)
}

#[polars_expr(output_type = Float64)]
fn stats_cauchy_std_expr(inputs: &[Series]) -> PolarsResult<Series> {
    broadcast2_series(inputs[0].name().as_str(), &inputs[0], &inputs[1], std)
}

#[polars_expr(output_type = Float64)]
fn stats_cauchy_interval_low_expr(inputs: &[Series]) -> PolarsResult<Series> {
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
fn stats_cauchy_interval_high_expr(inputs: &[Series]) -> PolarsResult<Series> {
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
