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
use serde::Deserialize;
use rayon::prelude::*;
use fastrand::Rng;
use crate::constants::CHUNK_SIZE;
use crate::special::{gammainc::gammainc, gammaincc::gammaincc, gammaincinv::gammaincinv, gammainccinv::gammainccinv};
use crate::utils::{vec_to_pyseries, splitmix64, marsaglia_tsang_gamma, rvs_gamma_at, log_prefactor_dd, lgamma_dd, dd_add, dd_neg, dd_ln};

//-----------------------------------------------------------------------------#
// ---- GAMMA DISTRIBUTION
//-----------------------------------------------------------------------------#

// RUST
//-----------------------------------------------------------------------------#
pub fn rvs(a: f64, loc: f64, scale: f64, size: usize, random_state: Option<u64>) -> PMFResult<Vec<f64>> {
    // Input(s)
    if a <= 0.0 || !(a.is_finite()) {
        return Err(PMFError::value("Parameter 'a' must be > 0 and finite."));
    }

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
        if a == 1.0 {
            result = vec![0.0_f64; size];
            result
            .par_chunks_mut(CHUNK_SIZE)
            .enumerate()
            .for_each(|(chunk_idx, chunk)| {
                let seed: u64 = splitmix64(base_seed.wrapping_add(chunk_idx as u64));
                let mut rng: Rng = Rng::with_seed(seed);
                for val in chunk.iter_mut() {
                    *val = {
                        let sample: f64 = -rng.f64().max(f64::MIN_POSITIVE).ln();
                        sample.mul_add(scale, loc)
                    }
                }
            });
        } else {
            result = vec![0.0_f64; size];
            result
            .par_chunks_mut(CHUNK_SIZE)
            .enumerate()
            .for_each(|(chunk_idx, chunk)| {
                let seed: u64 = splitmix64(base_seed.wrapping_add(chunk_idx as u64));
                let mut rng: Rng = Rng::with_seed(seed);
                for val in chunk.iter_mut() {
                    *val = {
                        let sample: f64 = if a < 1.0 {
                            let boosted: f64 = marsaglia_tsang_gamma(a + 1.0, &mut rng);
                            let u: f64 = rng.f64().max(f64::MIN_POSITIVE);
                            boosted * u.powf(1.0 / a)
                        } else {
                            marsaglia_tsang_gamma(a, &mut rng)
                        };
                        sample.mul_add(scale, loc)
                    }
                }
            });
        }
    }
    
    // Output(s)
    return Ok(result);
}

pub fn pdf(x: f64, a: f64, loc: f64, scale: f64) -> PMFResult<f64> {
    // Input(s)
    if !(x.is_finite()) {
        return Err(PMFError::value("Parameter 'x' must be a finite value."));
    }

    if a <= 0.0 || !(a.is_finite()) {
        return Err(PMFError::value("Parameter 'a' must be > 0 and finite."));
    }

    if !(loc.is_finite()) {
        return Err(PMFError::value("Parameter 'loc' must be a finite value."));
    }

    if scale <= 0.0 || scale.is_nan() {
        return Err(PMFError::value("Parameter 'scale' must be > 0 and not missing."));
    }

    // Engine
    let result: f64 = if scale == f64::INFINITY {
        0.0
    } else {
        let z: f64 = (x - loc) / scale;

        // Outside the support: f(x) = 0 for x < loc
        if z < 0.0 {
            0.0
        }

        // Lower boundary z = 0 (ln(z) is singular, handle in closed form)
        //   f(z) ∝ z^(a - 1)  ⇒  +∞ for a < 1, 1 for a = 1, 0 for a > 1
        else if z == 0.0 {
            if a < 1.0 {
                f64::INFINITY
            } else if a == 1.0 {
                1.0 / scale
            } else {
                0.0
            }
        }

        // Interior z > 0.
        // f(z) = exp(log_prefactor_dd(a, z)) / z
        // `log_prefactor_dd` keeps its residual on both branches, so the exponent is
        // never squeezed through a single f64 - which is what used to cap the density
        // at |ln f|·ε, 909 ulp at (a = 500, z = 50).
        else {
            let pref: (f64, f64) = log_prefactor_dd(a, z, lgamma_dd(a));
            let (hi, lo): (f64, f64) = dd_add(pref, dd_neg(dd_ln((z, 0.0))));

            let e: f64 = hi.exp();

            // Safeguard: true density underflows the smallest representable positive
            // f64, or overflows it
            if e > f64::MIN_POSITIVE && e.is_finite() {
                e.mul_add(lo, e) / scale // e·(1 + lo) = exp(hi + lo)
            } else {
                (hi + (lo - scale.ln())).exp()
            }
        }
    };

    // Output(s)
    return Ok(result);
}

pub fn cdf(x: f64, a: f64, loc: f64, scale: f64) -> PMFResult<f64> {
    // Input(s)
    if !(x.is_finite()) {
        return Err(PMFError::value("Parameter 'x' must be a finite value."));
    }

    if a <= 0.0 || !(a.is_finite()) {
        return Err(PMFError::value("Parameter 'a' must be > 0 and finite."));
    }

    if !(loc.is_finite()) {
        return Err(PMFError::value("Parameter 'loc' must be a finite value."));
    }

    if scale <= 0.0 || scale.is_nan() {
        return Err(PMFError::value("Parameter 'scale' must be > 0 and not missing."));
    }

    // Engine
    let z: f64 = (x - loc) / scale; // Standardised variable (scale == ∞ ⇒ z = 0)

    //   F(x) = P(a, z)  (regularised lower incomplete gamma)
    let result: f64 = if z <= 0.0 {
        0.0
    } else {
        gammainc(a, z, true)?
    };

    // Output(s)
    return Ok(result);
}

pub fn sf(x: f64, a: f64, loc: f64, scale: f64) -> PMFResult<f64> {
    // Input(s)
    if !(x.is_finite()) {
        return Err(PMFError::value("Parameter 'x' must be a finite value."));
    }

    if a <= 0.0 || !(a.is_finite()) {
        return Err(PMFError::value("Parameter 'a' must be > 0 and finite."));
    }

    if !(loc.is_finite()) {
        return Err(PMFError::value("Parameter 'loc' must be a finite value."));
    }

    if scale <= 0.0 || scale.is_nan() {
        return Err(PMFError::value("Parameter 'scale' must be > 0 and not missing."));
    }

    // Engine
    let z: f64 = (x - loc) / scale; // Standardised variable (scale == ∞ ⇒ z = 0)

    //   S(x) = Q(a, z)  (regularised upper incomplete gamma)
    let result: f64 = if z <= 0.0 {
        1.0
    } else {
        gammaincc(a, z, true)?
    };

    // Output(s)
    return Ok(result);
}

pub fn ppf(q: f64, a: f64, loc: f64, scale: f64) -> PMFResult<f64> {
    // Input(s)
    if !(q >= 0.0 && q <= 1.0) {
        return Err(PMFError::value("Parameter 'q' must be within the interval [0; 1]."));
    }

    if a <= 0.0 || !(a.is_finite()) {
        return Err(PMFError::value("Parameter 'a' must be > 0 and finite."));
    }

    if !(loc.is_finite()) {
        return Err(PMFError::value("Parameter 'loc' must be a finite value."));
    }

    if scale <= 0.0 || scale.is_nan() {
        return Err(PMFError::value("Parameter 'scale' must be > 0 and not missing."));
    }

    // Engine
    //   F(x) = P(a, z) = q  ⇒  z = P⁻¹(a, q)  ⇒  x = loc + scale·P⁻¹(a, q)
    let result: f64 = if q == 0.0 {
        loc            // Lower boundary of the support [loc, +∞)
    } else if q == 1.0 || scale == f64::INFINITY {
        f64::INFINITY
    } else {
        scale.mul_add(gammaincinv(a, q)?, loc)
    };

    // Output(s)
    return Ok(result);
}

pub fn isf(q: f64, a: f64, loc: f64, scale: f64) -> PMFResult<f64> {
    // Input(s)
    if !(q >= 0.0 && q <= 1.0) {
        return Err(PMFError::value("Parameter 'q' must be within the interval [0; 1]."));
    }

    if a <= 0.0 || !(a.is_finite()) {
        return Err(PMFError::value("Parameter 'a' must be > 0 and finite."));
    }

    if !(loc.is_finite()) {
        return Err(PMFError::value("Parameter 'loc' must be a finite value."));
    }

    if scale <= 0.0 || scale.is_nan() {
        return Err(PMFError::value("Parameter 'scale' must be > 0 and not missing."));
    }

    // Engine
    //   S(x) = Q(a, z) = q  ⇒  z = Q⁻¹(a, q)  ⇒  x = loc + scale·Q⁻¹(a, q)
    //   The upper-tail probability q is fed straight into the inverse complemented incomplete
    //   gamma, so no (1 − q) is ever formed and deep upper-tail quantiles keep full precision.
    let result: f64 = if q == 1.0 {
        loc            // Lower boundary of the support [loc, +∞): S(loc) = 1
    } else if q == 0.0 || scale == f64::INFINITY {
        f64::INFINITY
    } else {
        scale.mul_add(gammainccinv(a, q)?, loc)
    };

    // Output(s)
    return Ok(result);
}

pub fn median(a: f64, loc: f64, scale: f64) -> PMFResult<f64> {
    // Input(s)
    if a <= 0.0 || !(a.is_finite()) {
        return Err(PMFError::value("Parameter 'a' must be > 0 and finite."));
    }

    if !(loc.is_finite()) {
        return Err(PMFError::value("Parameter 'loc' must be a finite value."));
    }

    if scale <= 0.0 || scale.is_nan() {
        return Err(PMFError::value("Parameter 'scale' must be > 0 and not missing."));
    }

    // Engine
    let result: f64 = ppf(0.5, a, loc, scale)?;

    // Output(s)
    return Ok(result);
}

pub fn mean(a: f64, loc: f64, scale: f64) -> PMFResult<f64> {
    // Input(s)
    if a <= 0.0 || !(a.is_finite()) {
        return Err(PMFError::value("Parameter 'a' must be > 0 and finite."));
    }

    if !(loc.is_finite()) {
        return Err(PMFError::value("Parameter 'loc' must be a finite value."));
    }

    if scale <= 0.0 || scale.is_nan() {
        return Err(PMFError::value("Parameter 'scale' must be > 0 and not missing."));
    }

    // Engine
    //   E[X] = loc + scale·a  (the standard gamma has mean a)
    let result: f64 = a.mul_add(scale, loc);

    // Output(s)
    return Ok(result);
}

pub fn var(a: f64, _loc: f64, scale: f64) -> PMFResult<f64> {
    // Input(s)
    if a <= 0.0 || !(a.is_finite()) {
        return Err(PMFError::value("Parameter 'a' must be > 0 and finite."));
    }

    if scale <= 0.0 || scale.is_nan() {
        return Err(PMFError::value("Parameter 'scale' must be > 0 and not missing."));
    }

    // Engine
    let result: f64 = (a * scale) * scale;

    // Output(s)
    return Ok(result);
}

pub fn std(a: f64, _loc: f64, scale: f64) -> PMFResult<f64> {
    // Input(s)
    if a <= 0.0 || !(a.is_finite()) {
        return Err(PMFError::value("Parameter 'a' must be > 0 and finite."));
    }

    if scale <= 0.0 || scale.is_nan() {
        return Err(PMFError::value("Parameter 'scale' must be > 0 and not missing."));
    }

    // Engine
    let result: f64 = scale * a.sqrt();

    // Output(s)
    return Ok(result);
}

pub fn interval(confidence: f64, a: f64, loc: f64, scale: f64) -> PMFResult<(f64, f64)> {
    // Input(s)
    if confidence < 0.0 || confidence > 1.0 || !(confidence.is_finite()) {
        return Err(PMFError::value("Parameter 'confidence' must be within the interval [0; 1]."));
    }

    if a <= 0.0 || !(a.is_finite()) {
        return Err(PMFError::value("Parameter 'a' must be > 0 and finite."));
    }

    if !(loc.is_finite()) {
        return Err(PMFError::value("Parameter 'loc' must be a finite value."));
    }

    if scale <= 0.0 || scale.is_nan() {
        return Err(PMFError::value("Parameter 'scale' must be > 0 and not missing."));
    }

    // Engine
    let lower_q: f64 = (1.0 - confidence) / 2.0;
    let lower: f64 = ppf(lower_q, a, loc, scale)?;
    let upper: f64 = isf(lower_q, a, loc, scale)?;
    let result: (f64, f64) = (lower, upper);

    // Output(s)
    return Ok(result);
}

// PYTHON
//-----------------------------------------------------------------------------#
/// # Random Variates [rvs]
/// Generates random variates from the gamma distribution with shape parameter `a`,
/// shifted by `loc` and scaled by `scale`.
///
/// The gamma distribution is a continuous probability distribution that generalizes
/// the exponential and chi-squared distributions. It is widely used in Bayesian statistics,
/// survival analysis, and queuing theory. Gamma distributions are sometimes parameterized
/// with two variables (i.e., `α`, which is equal to `a`, and `β`, which is equal to `1 / scale`).
///
/// The returned values are sampled using the Marsaglia-Tsang algorithm, which efficiently
/// generates gamma variates by transforming normal random variables.
/// 
/// ## Arguments
/// * `a` — Shape parameter of the distribution.
/// * `loc` — Location parameter to shift the distribution (default: 0).
/// * `scale` — Scale parameter to stretch the distribution (default: 1).
/// * `size` — Number of random variates to generate (default: 1).
/// * `random_state` — Seed for reproducible sampling (default: None).
///
/// ## Returns
/// A Polars Series of length `size` containing independent gamma random variates with shape `a`,
/// shifted by `loc` and scaled by `scale`. If `scale` is 0, the output is a Polars Series of
/// `loc` values.
/// 
/// ## Examples
/// ```
/// >>> from rustylab.stats import gamma
/// 
/// >>> gamma.rvs(2.0, 0.0, 1.0, 5, 123).to_list()
/// [5.413095188277962,
/// 2.63790245775032,
/// 0.6304136917981381,
/// 1.8977294387504955,
/// 3.156351488722945]
///
/// >>> gamma.rvs(1.0, random_state = 123).to_list()
/// [0.9431259821128833]
///
/// >>> gamma.rvs(3.0, 0.0, 2.0, random_state = 123).to_list()
/// [14.02255661278178]
/// ```
///
/// ## Polars
/// Unlike every other function in this module, `a`, `loc` and `scale` are scalars here: `size`
/// already says how many variates to draw, so a Series-valued parameter would be a second,
/// conflicting way to spell the same thing. To draw one variate per row of a frame - each
/// with that row's own `a`, `loc` and `scale` - use the expression form, where the frame supplies
/// the length:
///
/// ```python
/// >>> import polars as pl
/// >>> from rustylab import expr
/// >>> (pl.LazyFrame({"a": [0.5, 1.0, 2.0, 10.0]})
/// ...     .with_columns(draw = expr.stats.gamma.rvs("a", random_state = 123))
/// ...     .collect())
/// ```
///
/// `gamma.rvs` and `expr.stats.gamma.rvs` do **not** produce the same values for the same
/// `random_state`, and cannot be made to. The function `gamma.rvs` walks one sequential stream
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
/// df = pl.DataFrame({"site": ["A"]*4 + ["B"]*4, "a": [2.0]*8})
/// df.with_columns(draw = expr.stats.gamma.rvs("a", random_state=404).over("site"))
/// ```
///
/// ```
/// ┌──────┬─────┬─────────────┐
/// │ site ┆ a   ┆ draw        │
/// ╞══════╪═════╪═════════════╡
/// │ A    ┆ 2.0 ┆  0.966878   │
/// │ A    ┆ 2.0 ┆  3.094233   │
/// │ A    ┆ 2.0 ┆  0.570787   │
/// │ A    ┆ 2.0 ┆  2.808807   │
/// │ B    ┆ 2.0 ┆  0.966878   │  ← site B is a carbon copy of site A
/// │ B    ┆ 2.0 ┆  3.094233   │
/// │ B    ┆ 2.0 ┆  0.570787   │
/// │ B    ┆ 2.0 ┆  2.808807   │
/// └──────┴─────┴─────────────┘
/// ```
///
/// `group_by().agg()` does the same thing — `A` and `B` both receive `[0.966878, 3.094233, 0.570787, 2.808807]`.
/// Two sites you meant to simulate independently are perfectly correlated, and nothing
/// errors.
///
/// In order to fix this, add a global row index before grouping and pass it as `index`:
///
/// ```python
/// df.with_row_index("row").with_columns(
///     draw = expr.stats.gamma.rvs("a", random_state=404, index="row").over("site")
/// )
/// ```
///
/// ```
/// ┌─────┬──────┬─────┬─────────────┐
/// │ row ┆ site ┆ a   ┆ draw        │
/// ╞═════╪══════╪═════╪═════════════╡
/// │ 0   ┆ A    ┆ 2.0 ┆  0.966878   │
/// │ 1   ┆ A    ┆ 2.0 ┆  3.094233   │
/// │ 2   ┆ A    ┆ 2.0 ┆  0.570787   │
/// │ 3   ┆ A    ┆ 2.0 ┆  2.808807   │
/// │ 4   ┆ B    ┆ 2.0 ┆  2.076377   │  ← independent now
/// │ 5   ┆ B    ┆ 2.0 ┆  1.276766   │
/// │ 6   ┆ B    ┆ 2.0 ┆  2.379605   │
/// │ 7   ┆ B    ┆ 2.0 ┆  0.631136   │
/// └─────┴──────┴─────┴─────────────┘
/// ```
///
/// And for `agg`, with `with_row_index` before the `group_by`:
///
/// ```python
/// df.with_row_index("row").group_by("site", maintain_order=True).agg(
///     draws = expr.stats.gamma.rvs("a", random_state=404, index="row")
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
/// slicing. It is *not* equal to `stats.gamma.rvs` with the same `random_state`: the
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
/// * [Gamma Distribution](https://en.wikipedia.org/wiki/Gamma_distribution)
/// * [A simple method for generating gamma variables](https://doi.org/10.1145/358407.358414)
#[pyfunction(name = "rvs")]
#[pyo3(signature = (a, loc = 0.0, scale = 1.0, size = 1, random_state = None))]
pub fn rvs_py(py: Python<'_>, a: f64, loc: f64, scale: f64, size: usize, random_state: Option<u64>) -> PMFResult<PySeries> {
    let result: Vec<f64> = rvs_detach(py, size, || rvs(a, loc, scale, size, random_state))?;
    return Ok(vec_to_pyseries("gamma", result));
}

/// # Probability Density Function [pdf]
/// Computes the Probability Density Function (PDF) of the gamma distribution,
/// parameterized by shape (`a`), location (`loc`), and scale (`scale`).
///
/// The gamma distribution is a continuous probability distribution with support on
/// `[loc, +∞)`. It generalizes the exponential distribution (`a = 1`) and the chi-squared
/// distribution (`a = df/2`, `scale = 2`), and is defined for any real `a > 0`.
///
/// ## Mathematical Definition
/// For a gamma distribution with shape `a`, location `loc`, and scale `scale`, the PDF is:
///
// tex: f(x\mid a,\mathrm{loc},\mathrm{scale})=\frac{1}{\mathrm{scale}\,\Gamma(a)}\,z^{a-1}e^{-z},\quad z=\frac{x-\mathrm{loc}}{\mathrm{scale}}\ge 0
/// ![gamma.pdf(x, a, loc, scale)](https://codeberg.org/esuriddick/rustylab/raw/branch/main/images/equations/561cdbcc684182ff.svg)
///
/// ## Arguments
/// * `x` — Evaluation point of the PDF.
/// * `a` — Shape parameter of the distribution.
/// * `loc` — Location parameter of the distribution (default: 0).
/// * `scale` — Scale parameter of the distribution (default: 1).
///
/// ## Returns
/// The value of the PDF at `x` for a gamma distribution with shape `a`, location `loc`, and
/// scale `scale`. Returns `0` for `x < loc`. At the lower boundary `x = loc` the density is
/// `+∞` for `a < 1`, `1/scale` for `a = 1`, and `0` for `a > 1`.
///
/// ## Examples
/// ```
/// >>> from rustylab.stats import gamma
///
/// >>> gamma.pdf(1.0, 2.0)
/// 0.36787944117144233
///
/// >>> gamma.pdf(3.0, 4.0)
/// 0.22404180765538773
///
/// >>> gamma.pdf(5.0, 3.0, 1.0, 2.0)
/// 0.1353352832366127
/// ```
///
/// ## References
/// * [Gamma Distribution](https://en.wikipedia.org/wiki/Gamma_distribution)
/// * [Probability Density Function](https://en.wikipedia.org/wiki/Probability_density_function)
/// * [Gamma Function](https://en.wikipedia.org/wiki/Gamma_function)
#[pyfunction(name = "pdf")]
#[pyo3(signature = (x, a, loc = Arg::Scalar(0.0), scale = Arg::Scalar(1.0)))]
#[pyo3(text_signature = "(x, a, loc=0.0, scale=1.0)")]
pub fn pdf_py(py: Python<'_>, x: Arg<f64>, a: Arg<f64>, loc: Arg<f64>, scale: Arg<f64>) -> PyResult<Py<PyAny>> {
    broadcast4(py, x, a, loc, scale, pdf)
}

/// # Cumulative Distribution Function [cdf]
/// Computes the Cumulative Distribution Function (CDF) of the gamma distribution,
/// parameterized by shape (`a`), location (`loc`), and scale (`scale`).
///
/// The CDF gives the probability that a random variable drawn from the distribution is less
/// than or equal to a value `x`. It is expressed through the regularized lower incomplete
/// gamma function.
///
/// ## Mathematical Definition
/// For a gamma distribution with shape `a`, location `loc`, and scale `scale`, the CDF is:
///
// tex: F(x\mid a,\mathrm{loc},\mathrm{scale})=\frac{\int_0^{z}t^{a-1}e^{-t}\,dt}{\Gamma(a)},\quad z=\frac{x-\mathrm{loc}}{\mathrm{scale}}
/// ![gamma.cdf(x, a, loc, scale)](https://codeberg.org/esuriddick/rustylab/raw/branch/main/images/equations/9e037cb3f9c47f00.svg)
///
/// ## Arguments
/// * `x` — Evaluation point of the CDF.
/// * `a` — Shape parameter of the distribution.
/// * `loc` — Location parameter of the distribution (default: 0).
/// * `scale` — Scale parameter of the distribution (default: 1).
///
/// ## Returns
/// The value of the CDF at `x` for a gamma distribution with shape `a`, location `loc`, and
/// scale `scale`. Returns `0` for `x ≤ loc`.
///
/// ## Examples
/// ```
/// >>> from rustylab.stats import gamma
///
/// >>> gamma.cdf(1.0, 2.0)
/// 0.26424111765711533
///
/// >>> gamma.cdf(3.0, 4.0)
/// 0.3527681112177687
///
/// >>> gamma.cdf(5.0, 3.0, 1.0, 2.0)
/// 0.3233235838169365
/// ```
///
/// ## References
/// * [Gamma Distribution](https://en.wikipedia.org/wiki/Gamma_distribution)
/// * [Cumulative Distribution Function](https://en.wikipedia.org/wiki/Cumulative_distribution_function)
/// * [Incomplete Gamma Function](https://en.wikipedia.org/wiki/Incomplete_gamma_function)
#[pyfunction(name = "cdf")]
#[pyo3(signature = (x, a, loc = Arg::Scalar(0.0), scale = Arg::Scalar(1.0)))]
#[pyo3(text_signature = "(x, a, loc=0.0, scale=1.0)")]
pub fn cdf_py(py: Python<'_>, x: Arg<f64>, a: Arg<f64>, loc: Arg<f64>, scale: Arg<f64>) -> PyResult<Py<PyAny>> {
    broadcast4(py, x, a, loc, scale, cdf)
}

/// # Survival Function [sf]
/// Computes the Survival Function (SF) of the gamma distribution, parameterized by shape
/// (`a`), location (`loc`), and scale (`scale`).
///
/// The Survival Function gives the probability that a random variable drawn from the
/// distribution is **greater than** a value `x`. It is the complement of the CDF and is
/// expressed through the regularized upper incomplete gamma function.
///
/// ## Mathematical Definition
/// For a gamma distribution with shape `a`, location `loc`, and scale `scale`, the SF is:
///
// tex: S(x\mid a,\mathrm{loc},\mathrm{scale})=1-F(x\mid a,\mathrm{loc},\mathrm{scale})=\frac{\int_{z}^{\infty}t^{a-1}e^{-t}\,dt}{\Gamma(a)},\quad z=\frac{x-\mathrm{loc}}{\mathrm{scale}}
/// ![gamma.sf(x, a, loc, scale)](https://codeberg.org/esuriddick/rustylab/raw/branch/main/images/equations/03575b85bd77f7ec.svg)
///
/// ## Arguments
/// * `x` — Evaluation point of the SF.
/// * `a` — Shape parameter of the distribution.
/// * `loc` — Location parameter of the distribution (default: 0).
/// * `scale` — Scale parameter of the distribution (default: 1).
///
/// ## Returns
/// The value of the SF at `x` for a gamma distribution with shape `a`, location `loc`, and
/// scale `scale`. Returns `1` for `x ≤ loc`.
///
/// ## Examples
/// ```
/// >>> from rustylab.stats import gamma
///
/// >>> gamma.sf(1.0, 2.0)
/// 0.7357588823428846
///
/// >>> gamma.sf(3.0, 4.0)
/// 0.6472318887822313
///
/// >>> gamma.sf(5.0, 3.0, 1.0, 2.0)
/// 0.6766764161830635
/// ```
///
/// ## References
/// * [Gamma Distribution](https://en.wikipedia.org/wiki/Gamma_distribution)
/// * [Survival Function](https://en.wikipedia.org/wiki/Survival_function)
/// * [Incomplete Gamma Function](https://en.wikipedia.org/wiki/Incomplete_gamma_function)
#[pyfunction(name = "sf")]
#[pyo3(signature = (x, a, loc = Arg::Scalar(0.0), scale = Arg::Scalar(1.0)))]
#[pyo3(text_signature = "(x, a, loc=0.0, scale=1.0)")]
pub fn sf_py(py: Python<'_>, x: Arg<f64>, a: Arg<f64>, loc: Arg<f64>, scale: Arg<f64>) -> PyResult<Py<PyAny>> {
    broadcast4(py, x, a, loc, scale, sf)
}

/// # Percent-Point Function [ppf]
/// Computes the Percent-Point Function (PPF), i.e. the inverse of the CDF (quantile function),
/// of the gamma distribution, parameterized by shape (`a`), location (`loc`), and scale
/// (`scale`).
///
/// The PPF returns the value `x` such that the probability of the distribution being less than
/// or equal to `x` equals `q`. It is obtained by inverting the regularized lower incomplete
/// gamma function with respect to its second argument.
///
/// ## Mathematical Definition
/// For a gamma distribution with shape `a`, location `loc`, and scale `scale`, the PPF is:
///
// tex: x=F^{-1}(q\mid a,\mathrm{loc},\mathrm{scale})=\mathrm{loc}+\mathrm{scale}\,P^{-1}(a,q)
/// ![gamma.ppf(q, a, loc, scale)](https://codeberg.org/esuriddick/rustylab/raw/branch/main/images/equations/2cbc5dc7f0b63f19.svg)
///
/// Where `P⁻¹` is the inverse of the regularized lower incomplete gamma function.
///
/// ## Arguments
/// * `q` — Target cumulative probability.
/// * `a` — Shape parameter of the distribution.
/// * `loc` — Location parameter of the distribution (default: 0).
/// * `scale` — Scale parameter of the distribution (default: 1).
///
/// ## Returns
/// The value `x` such that `P(X ≤ x) = q` for a gamma distribution with shape `a`, location `loc`, and scale
/// `scale`. Returns `loc` (the lower boundary of the support) for `q = 0` and `+∞` for
/// `q = 1`.
///
/// ## Examples
/// ```
/// >>> from rustylab.stats import gamma
///
/// >>> gamma.ppf(0.5, 2.0)
/// 1.6783469900166608
///
/// >>> gamma.ppf(0.95, 4.0)
/// 7.753656527932725
///
/// >>> gamma.ppf(0.5, 3.0, 1.0, 2.0)
/// 6.348120627447122
/// ```
///
/// ## References
/// * [Gamma Distribution](https://en.wikipedia.org/wiki/Gamma_distribution)
/// * [Incomplete Gamma Function](https://en.wikipedia.org/wiki/Incomplete_gamma_function)
/// * [Quantile Function](https://en.wikipedia.org/wiki/Quantile_function)
#[pyfunction(name = "ppf")]
#[pyo3(signature = (q, a, loc = Arg::Scalar(0.0), scale = Arg::Scalar(1.0)))]
#[pyo3(text_signature = "(q, a, loc=0.0, scale=1.0)")]
pub fn ppf_py(py: Python<'_>, q: Arg<f64>, a: Arg<f64>, loc: Arg<f64>, scale: Arg<f64>) -> PyResult<Py<PyAny>> {
    broadcast4(py, q, a, loc, scale, ppf)
}

/// # Inverse Survival Function [isf]
/// Computes the Inverse Survival Function (ISF) of the gamma distribution, parameterized by
/// shape (`a`), location (`loc`), and scale (`scale`).
///
/// The ISF returns the value `x` such that the probability of the distribution being **greater
/// than** `x` equals `q`; it is the inverse of the survival function and the quantile of the
/// upper tail. It is obtained by inverting the regularized upper incomplete gamma function with
/// respect to its second argument.
///
/// ## Mathematical Definition
/// For a gamma distribution with shape `a`, location `loc`, and scale `scale`, the ISF is:
///
// tex: x=S^{-1}(q\mid a,\mathrm{loc},\mathrm{scale})=\mathrm{loc}+\mathrm{scale}\,Q^{-1}(a,q)
/// ![gamma.isf(q, a, loc, scale)](https://codeberg.org/esuriddick/rustylab/raw/branch/main/images/equations/5c4a13ef62ea180b.svg)
///
/// Where `Q⁻¹` is the inverse of the regularized upper incomplete gamma function.
///
/// ## Arguments
/// * `q` — Target upper‑tail (survival) probability.
/// * `a` — Shape parameter of the distribution.
/// * `loc` — Location parameter of the distribution (default: 0).
/// * `scale` — Scale parameter of the distribution (default: 1).
///
/// ## Returns
/// The value `x` such that `P(X > x) = q` for a gamma distribution with shape `a`, location `loc`, and
/// scale `scale`. Returns `loc` (the lower boundary of the support) for `q = 1` and `+∞` for
/// `q = 0`.
///
/// ## Examples
/// ```
/// >>> from rustylab.stats import gamma
///
/// >>> gamma.isf(0.05, 4.0)
/// 7.753656527932727
///
/// >>> gamma.isf(1e-12, 3.0)
/// 34.05237419007569
///
/// >>> gamma.isf(0.5, 3.0, 1.0, 2.0)
/// 6.348120627447122
/// ```
///
/// ## References
/// * [Gamma Distribution](https://en.wikipedia.org/wiki/Gamma_distribution)
/// * [Survival Function](https://en.wikipedia.org/wiki/Survival_function)
/// * [Incomplete Gamma Function](https://en.wikipedia.org/wiki/Incomplete_gamma_function)
#[pyfunction(name = "isf")]
#[pyo3(signature = (q, a, loc = Arg::Scalar(0.0), scale = Arg::Scalar(1.0)))]
#[pyo3(text_signature = "(q, a, loc=0.0, scale=1.0)")]
pub fn isf_py(py: Python<'_>, q: Arg<f64>, a: Arg<f64>, loc: Arg<f64>, scale: Arg<f64>) -> PyResult<Py<PyAny>> {
    broadcast4(py, q, a, loc, scale, isf)
}

/// # Median [median]
/// Computes the median of the gamma distribution, parameterized by shape (`a`), location
/// (`loc`), and scale (`scale`).
///
/// The gamma distribution has no closed-form median. It is obtained as the `0.5`-quantile of
/// the distribution, i.e. the value `x` for which `F(x) = 0.5`, by inverting the regularized
/// lower incomplete gamma function.
///
/// ## Mathematical Definition
/// For a gamma distribution with shape `a`, location `loc`, and scale `scale`, the median is:
///
// tex: m=\mathrm{loc}+\mathrm{scale}\,P^{-1}\!\left(a,\tfrac{1}{2}\right)
/// ![gamma.median(a, loc, scale)](https://codeberg.org/esuriddick/rustylab/raw/branch/main/images/equations/c4dc65d5c4ea569f.svg)
///
/// Where `P⁻¹` is the inverse of the regularized lower incomplete gamma function.
///
/// ## Arguments
/// * `a` — Shape parameter of the distribution.
/// * `loc` — Location parameter of the distribution (default: 0).
/// * `scale` — Scale parameter of the distribution (default: 1).
///
/// ## Returns
/// The median of the gamma distribution with shape `a`, location `loc`, and scale `scale`.
///
/// ## Examples
/// ```
/// >>> from rustylab.stats import gamma
///
/// >>> gamma.median(2.0)
/// 1.6783469900166608
///
/// >>> gamma.median(4.0)
/// 3.672060748850897
///
/// >>> gamma.median(3.0, 1.0, 2.0)
/// 6.348120627447122
/// ```
///
/// ## References
/// * [Gamma Distribution](https://en.wikipedia.org/wiki/Gamma_distribution)
/// * [Median](https://en.wikipedia.org/wiki/Median)
/// * [Incomplete Gamma Function](https://en.wikipedia.org/wiki/Incomplete_gamma_function)
#[pyfunction(name = "median")]
#[pyo3(signature = (a, loc = Arg::Scalar(0.0), scale = Arg::Scalar(1.0)))]
#[pyo3(text_signature = "(a, loc=0.0, scale=1.0)")]
pub fn median_py(py: Python<'_>, a: Arg<f64>, loc: Arg<f64>, scale: Arg<f64>) -> PyResult<Py<PyAny>> {
    broadcast3(py, a, loc, scale, median)
}

/// # Mean [mean]
/// Computes the mean of the gamma distribution, parameterized by shape (`a`), location
/// (`loc`), and scale (`scale`).
///
/// The mean of the gamma distribution always exists for any `a > 0`.
///
/// ## Mathematical Definition
/// For a gamma distribution with shape `a`, location `loc`, and scale `scale`, the mean is:
///
// tex: \mathbb{E}[X]=\mathrm{loc}+\mathrm{scale}\,a
/// ![gamma.mean(a, loc, scale)](https://codeberg.org/esuriddick/rustylab/raw/branch/main/images/equations/446679b0fd10b383.svg)
///
/// ## Arguments
/// * `a` — Shape parameter of the distribution.
/// * `loc` — Location parameter of the distribution (default: 0).
/// * `scale` — Scale parameter of the distribution (default: 1).
///
/// ## Returns
/// The mean of the gamma distribution with shape `a`, location `loc`, and scale `scale`.
///
/// ## Examples
/// ```
/// >>> from rustylab.stats import gamma
///
/// >>> gamma.mean(2.0)
/// 2.0
///
/// >>> gamma.mean(4.0)
/// 4.0
///
/// >>> gamma.mean(3.0, 1.0, 2.0)
/// 7.0
/// ```
///
/// ## References
/// * [Gamma Distribution](https://en.wikipedia.org/wiki/Gamma_distribution)
/// * [Expected Value](https://en.wikipedia.org/wiki/Expected_value)
#[pyfunction(name = "mean")]
#[pyo3(signature = (a, loc = Arg::Scalar(0.0), scale = Arg::Scalar(1.0)))]
#[pyo3(text_signature = "(a, loc=0.0, scale=1.0)")]
pub fn mean_py(py: Python<'_>, a: Arg<f64>, loc: Arg<f64>, scale: Arg<f64>) -> PyResult<Py<PyAny>> {
    broadcast3(py, a, loc, scale, mean)
}

/// # Variance [var]
/// Computes the variance of the gamma distribution, parameterized by shape (`a`), location
/// (`loc`), and scale (`scale`).
///
/// The variance of the gamma distribution always exists and is finite for any `a > 0`.
/// The variance is independent of the location parameter `loc`.
///
/// ## Mathematical Definition
/// For a gamma distribution with shape `a` and scale `scale`, the variance is:
///
// tex: \sigma^2(X)=\mathrm{scale}^2\,a
/// ![gamma.var(a, loc, scale)](https://codeberg.org/esuriddick/rustylab/raw/branch/main/images/equations/528c4d865d3bfbb3.svg)
///
/// ## Arguments
/// * `a` — Shape parameter of the distribution.
/// * `loc` — Location parameter of the distribution (default: 0).
/// * `scale` — Scale parameter of the distribution (default: 1).
///
/// ## Returns
/// The variance of the gamma distribution with shape `a` and scale `scale`.
///
/// ## Examples
/// ```
/// >>> from rustylab.stats import gamma
///
/// >>> gamma.var(2.0)
/// 2.0
///
/// >>> gamma.var(4.0)
/// 4.0
///
/// >>> gamma.var(3.0, 1.0, 2.0)
/// 12.0
/// ```
///
/// ## References
/// * [Gamma Distribution](https://en.wikipedia.org/wiki/Gamma_distribution)
/// * [Variance](https://en.wikipedia.org/wiki/Variance)
#[pyfunction(name = "var")]
#[pyo3(signature = (a, loc = Arg::Scalar(0.0), scale = Arg::Scalar(1.0)))]
#[pyo3(text_signature = "(a, loc=0.0, scale=1.0)")]
pub fn var_py(py: Python<'_>, a: Arg<f64>, loc: Arg<f64>, scale: Arg<f64>) -> PyResult<Py<PyAny>> {
    broadcast3(py, a, loc, scale, var)
}

/// # Standard Deviation [std]
/// Computes the standard deviation of the gamma distribution, parameterized by shape (`a`),
/// location (`loc`), and scale (`scale`).
///
/// The standard deviation is the square root of the variance and always exists and is finite
/// for any `a > 0`. It is independent of the location parameter `loc`.
///
/// ## Mathematical Definition
/// For a gamma distribution with shape `a` and scale `scale`, the standard deviation is:
///
// tex: \sigma(X)=\mathrm{scale}\,\sqrt{a}
/// ![gamma.std(a, loc, scale)](https://codeberg.org/esuriddick/rustylab/raw/branch/main/images/equations/ac70c646197c6ee8.svg)
///
/// ## Arguments
/// * `a` — Shape parameter of the distribution.
/// * `loc` — Location parameter of the distribution (default: 0).
/// * `scale` — Scale parameter of the distribution (default: 1).
///
/// ## Returns
/// The standard deviation of the gamma distribution with shape `a` and scale `scale`.
///
/// ## Examples
/// ```
/// >>> from rustylab.stats import gamma
///
/// >>> gamma.std(2.0)
/// 1.4142135623730951
///
/// >>> gamma.std(4.0)
/// 2.0
///
/// >>> gamma.std(3.0, 1.0, 2.0)
/// 3.4641016151377544
/// ```
///
/// ## References
/// * [Gamma Distribution](https://en.wikipedia.org/wiki/Gamma_distribution)
/// * [Standard Deviation](https://en.wikipedia.org/wiki/Standard_deviation)
#[pyfunction(name = "std")]
#[pyo3(signature = (a, loc = Arg::Scalar(0.0), scale = Arg::Scalar(1.0)))]
#[pyo3(text_signature = "(a, loc=0.0, scale=1.0)")]
pub fn std_py(py: Python<'_>, a: Arg<f64>, loc: Arg<f64>, scale: Arg<f64>) -> PyResult<Py<PyAny>> {
    broadcast3(py, a, loc, scale, std)
}

/// # Confidence Interval [interval]
/// Computes the central confidence interval of the gamma distribution, parameterized by shape
/// (`a`), location (`loc`), and scale (`scale`).
///
/// The interval is symmetric in probability: it places equal tail mass `α/2 = (1 − confidence)/2`
/// below the lower bound and above the upper bound, so that the enclosed probability equals
/// `confidence`.
///
/// ## Mathematical Definition
/// For a gamma distribution with shape `a`, location `loc`, and scale `scale`, the central
/// confidence interval at confidence level `confidence` is:
///
// tex: [L,U]=\left[F^{-1}\!\left(\tfrac{\alpha}{2}\mid a,\mathrm{loc},\mathrm{scale}\right),F^{-1}\!\left(1-\tfrac{\alpha}{2}\mid a,\mathrm{loc},\mathrm{scale}\right)\right],\quad\alpha=1-\mathrm{confidence}
/// ![gamma.interval(confidence, a, loc, scale)](https://codeberg.org/esuriddick/rustylab/raw/branch/main/images/equations/209286e7ca53c2da.svg)
///
/// Where `F⁻¹(q | a, loc, scale)` is the gamma quantile function (PPF).
///
/// ## Arguments
/// * `confidence` — Desired confidence level in `[0, 1]`.
/// * `a` — Shape parameter of the distribution.
/// * `loc` — Location parameter of the distribution (default: 0).
/// * `scale` — Scale parameter of the distribution (default: 1).
///
/// ## Returns
/// A tuple `(L, U)` representing the lower and upper bounds of the central confidence interval
/// for the gamma distribution.
///
/// ## Examples
/// ```
/// >>> from rustylab.stats import gamma
///
/// >>> gamma.interval(0.95, 4.0)
/// (1.089865373626325, 8.767273069742325)
///
/// >>> gamma.interval(0.99, 10.0, 2.0, 1.0)
/// (5.716922131467118, 21.998423156469322)
///
/// >>> gamma.interval(0.90, 3.0, 0.0, 2.0)
/// (1.6353828943279065, 12.59158724374398)
/// ```
/// 
/// ## Expression
/// A struct column with fields `lower` and `upper`.
///
/// ## References
/// * [Gamma Distribution](https://en.wikipedia.org/wiki/Gamma_distribution)
/// * [Confidence Interval](https://en.wikipedia.org/wiki/Confidence_interval)
/// * [Quantile Function](https://en.wikipedia.org/wiki/Quantile_function)
#[pyfunction(name = "interval")]
#[pyo3(signature = (confidence, a, loc = Arg::Scalar(0.0), scale = Arg::Scalar(1.0)))]
#[pyo3(text_signature = "(confidence, a, loc=0.0, scale=1.0)")]
pub fn interval_py(py: Python<'_>, confidence: Arg<f64>, a: Arg<f64>, loc: Arg<f64>, scale: Arg<f64>) -> PyResult<Py<PyAny>> {
    broadcast4_pair(py, confidence, a, loc, scale, interval)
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
fn stats_gamma_rvs_expr(inputs: &[Series], kwargs: RvsKwargs) -> PolarsResult<Series> {
    // Drawn once per call, so an unseeded expression is still random even when Polars
    // calls the plugin once per streaming morsel. A seeded one keys off `inputs[3]`,
    // the row index, so the split does not matter.
    //
    // `rvs_gamma_at` is gamma's own index-keyed draw - no reparameterisation is needed
    // here, unlike `chi2`, which has to map `df -> df/2` first.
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
        move |a: f64, loc: f64, scale: f64, index: u64| rvs_gamma_at(a, loc, scale, base_seed, index),
    )
}

#[polars_expr(output_type = Float64)]
fn stats_gamma_pdf_expr(inputs: &[Series]) -> PolarsResult<Series> {
    broadcast4_series(inputs[0].name().as_str(), &inputs[0], &inputs[1], &inputs[2], &inputs[3], pdf)
}

#[polars_expr(output_type = Float64)]
fn stats_gamma_cdf_expr(inputs: &[Series]) -> PolarsResult<Series> {
    broadcast4_series(inputs[0].name().as_str(), &inputs[0], &inputs[1], &inputs[2], &inputs[3], cdf)
}

#[polars_expr(output_type = Float64)]
fn stats_gamma_sf_expr(inputs: &[Series]) -> PolarsResult<Series> {
    broadcast4_series(inputs[0].name().as_str(), &inputs[0], &inputs[1], &inputs[2], &inputs[3], sf)
}

#[polars_expr(output_type = Float64)]
fn stats_gamma_ppf_expr(inputs: &[Series]) -> PolarsResult<Series> {
    broadcast4_series(inputs[0].name().as_str(), &inputs[0], &inputs[1], &inputs[2], &inputs[3], ppf)
}

#[polars_expr(output_type = Float64)]
fn stats_gamma_isf_expr(inputs: &[Series]) -> PolarsResult<Series> {
    broadcast4_series(inputs[0].name().as_str(), &inputs[0], &inputs[1], &inputs[2], &inputs[3], isf)
}

#[polars_expr(output_type = Float64)]
fn stats_gamma_median_expr(inputs: &[Series]) -> PolarsResult<Series> {
    broadcast3_series(inputs[0].name().as_str(), &inputs[0], &inputs[1], &inputs[2], median)
}

#[polars_expr(output_type = Float64)]
fn stats_gamma_mean_expr(inputs: &[Series]) -> PolarsResult<Series> {
    broadcast3_series(inputs[0].name().as_str(), &inputs[0], &inputs[1], &inputs[2], mean)
}

#[polars_expr(output_type = Float64)]
fn stats_gamma_var_expr(inputs: &[Series]) -> PolarsResult<Series> {
    broadcast3_series(inputs[0].name().as_str(), &inputs[0], &inputs[1], &inputs[2], var)
}

#[polars_expr(output_type = Float64)]
fn stats_gamma_std_expr(inputs: &[Series]) -> PolarsResult<Series> {
    broadcast3_series(inputs[0].name().as_str(), &inputs[0], &inputs[1], &inputs[2], std)
}

#[polars_expr(output_type = Float64)]
fn stats_gamma_interval_low_expr(inputs: &[Series]) -> PolarsResult<Series> {
    broadcast4_series(
        inputs[0].name().as_str(), &inputs[0], &inputs[1], &inputs[2], &inputs[3],
        |confidence: f64, a: f64, loc: f64, scale: f64| {
            if confidence < 0.0 || confidence > 1.0 || !(confidence.is_finite()) {
                return Err(PMFError::value("Parameter 'confidence' must be within the interval [0; 1]."));
            }
            ppf((1.0 - confidence) / 2.0, a, loc, scale)
        },
    )
}

#[polars_expr(output_type = Float64)]
fn stats_gamma_interval_high_expr(inputs: &[Series]) -> PolarsResult<Series> {
    broadcast4_series(
        inputs[0].name().as_str(), &inputs[0], &inputs[1], &inputs[2], &inputs[3],
        |confidence: f64, a: f64, loc: f64, scale: f64| {
            if confidence < 0.0 || confidence > 1.0 || !(confidence.is_finite()) {
                return Err(PMFError::value("Parameter 'confidence' must be within the interval [0; 1]."));
            }
            isf((1.0 - confidence) / 2.0, a, loc, scale)
        },
    )
}
