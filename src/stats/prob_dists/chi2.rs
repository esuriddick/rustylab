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
use crate::special::{gammainc::gammainc, gammaincc::gammaincc, gammaincinv::gammaincinv, gammainccinv::gammainccinv};
use crate::utils::{vec_to_pyseries, rvs_gamma as gamma_rvs_func, rvs_gamma_at, log_prefactor_dd, lgamma_dd, dd_add, dd_neg, dd_ln};

//-----------------------------------------------------------------------------#
// ---- CHI-SQUARED DISTRIBUTION
//-----------------------------------------------------------------------------#

// RUST
//-----------------------------------------------------------------------------#
pub fn rvs(df: f64, loc: f64, scale: f64, size: usize, random_state: Option<u64>) -> PMFResult<Vec<f64>> {
    // Input(s)
    if df <= 0.0 || !(df.is_finite()) {
        return Err(PMFError::value("Parameter 'df' must be > 0 and finite."));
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
 
    // Edge Cases
    let result: Vec<f64> = if scale == 0.0 {
        vec![loc; size]
    }
    
    // Normal
    else {
        gamma_rvs_func(df / 2.0, loc, scale * 2.0, size, random_state)?
    };
    
    // Output(s)
    return Ok(result);
}

/// One chi-squared draw, keyed by `index` rather than by position in a stream.
///
/// Reparameterises to a gamma exactly as `rvs` does - X ~ χ²(k) is Gamma(k/2, 2) -
/// and delegates to the index-keyed `rvs_gamma_at`, so the value depends only on this
/// row's own `(df, loc, scale, base_seed, index)` and survives however Polars splits,
/// reorders or slices the column.
///
/// This is deliberately *not* the seeding `rvs` uses; seed reproducibility holds
/// *within* each form, never across them.
fn rvs_at(df: f64, loc: f64, scale: f64, base_seed: u64, index: u64) -> PMFResult<f64> {
    // Input(s)
    if df <= 0.0 || !(df.is_finite()) {
        return Err(PMFError::value("Parameter 'df' must be > 0 and finite."));
    }

    if !(loc.is_finite()) {
        return Err(PMFError::value("Parameter 'loc' must be a finite value."));
    }

    if scale < 0.0 || !(scale.is_finite()) {
        return Err(PMFError::value("Parameter 'scale' must be ≥ 0 and finite."));
    }

    // Engine
    let result: f64 = rvs_gamma_at(df / 2.0, loc, scale * 2.0, base_seed, index)?;

    // Output(s)
    return Ok(result);
}

pub fn pdf(x: f64, df: f64, loc: f64, scale: f64) -> PMFResult<f64> {
    // Input(s)
    if !(x.is_finite()) {
        return Err(PMFError::value("Parameter 'x' must be a finite value."));
    }
 
    if df <= 0.0 || !(df.is_finite()) {
        return Err(PMFError::value("Parameter 'df' must be > 0 and finite."));
    }
 
    if !(loc.is_finite()) {
        return Err(PMFError::value("Parameter 'loc' must be a finite value."));
    }
 
    if scale <= 0.0 || scale.is_nan() {
        return Err(PMFError::value("Parameter 'scale' must be > 0 and not missing."));
    }
 
    // Engine
    let a: f64 = df / 2.0; // Shape parameter k/2

    let result: f64 = if scale == f64::INFINITY {
        0.0
    } else {
        let z: f64 = (x - loc) / scale;

        // Outside the support: f(x) = 0 for x < loc
        if z < 0.0 {
            0.0
        }

        // Lower boundary z = 0 (ln(z) is singular, handle in closed form)
        //   f(z) ∝ z^(k/2 - 1)  ⇒  +∞ for k < 2, 1/2 for k = 2, 0 for k > 2
        else if z == 0.0 {
            if df < 2.0 {
                f64::INFINITY
            } else if df == 2.0 {
                0.5 / scale
            } else {
                0.0
            }
        }

        // Interior z > 0.
        // The χ²(k) density is ½·g(z/2; k/2) with g the Gamma(k/2, 1) density, so
        // f(z) = exp(log_prefactor_dd(a, z/2)) / z
        // and `- ln z` folds the ½ in exactly. `log_prefactor_dd` keeps its residual on
        // both of its branches, so the exponent is never squeezed through a single f64 -
        // which is what used to cap the density at |ln f|·ε, ~170 ulp at ln f ≈ -341.
        else {
            let u: f64 = 0.5 * z; // Exact - halving

            let pref: (f64, f64) = log_prefactor_dd(a, u, lgamma_dd(a));
            let (hi, lo): (f64, f64) = dd_add(pref, dd_neg(dd_ln((z, 0.0))));

            let e: f64 = hi.exp();

            // Safeguard: true density underflows the smallest representable positive
            // f64, or overflows it. Only there does the residual have to move into the
            // exponent, where it is worth less than an ulp of a subnormal anyway.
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

pub fn cdf(x: f64, df: f64, loc: f64, scale: f64) -> PMFResult<f64> {
    // Input(s)
    if !(x.is_finite()) {
        return Err(PMFError::value("Parameter 'x' must be a finite value."));
    }
 
    if df <= 0.0 || !(df.is_finite()) {
        return Err(PMFError::value("Parameter 'df' must be > 0 and finite."));
    }
 
    if !(loc.is_finite()) {
        return Err(PMFError::value("Parameter 'loc' must be a finite value."));
    }
 
    if scale <= 0.0 || scale.is_nan() {
        return Err(PMFError::value("Parameter 'scale' must be > 0 and not missing."));
    }
 
    // Engine
    let a: f64 = df / 2.0;          // Shape parameter k/2
    let z: f64 = (x - loc) / scale; // Standardised variable (scale == ∞ ⇒ z = 0)
 
    //   F(x) = P(k/2, z/2)  (regularised lower incomplete gamma)
    let result: f64 = if z <= 0.0 {
        0.0
    } else {
        gammainc(a, 0.5 * z, true)?
    };
 
    // Output(s)
    return Ok(result);
}

pub fn sf(x: f64, df: f64, loc: f64, scale: f64) -> PMFResult<f64> {
    // Input(s)
    if !(x.is_finite()) {
        return Err(PMFError::value("Parameter 'x' must be a finite value."));
    }
 
    if df <= 0.0 || !(df.is_finite()) {
        return Err(PMFError::value("Parameter 'df' must be > 0 and finite."));
    }
 
    if !(loc.is_finite()) {
        return Err(PMFError::value("Parameter 'loc' must be a finite value."));
    }
 
    if scale <= 0.0 || scale.is_nan() {
        return Err(PMFError::value("Parameter 'scale' must be > 0 and not missing."));
    }
 
    // Engine
    let a: f64 = df / 2.0;          // Shape parameter k/2
    let z: f64 = (x - loc) / scale; // Standardised variable (scale == ∞ ⇒ z = 0)
 
    //   S(x) = Q(k/2, z/2)  (regularised upper incomplete gamma)
    let result: f64 = if z <= 0.0 {
        1.0
    } else {
        gammaincc(a, 0.5 * z, true)?
    };
 
    // Output(s)
    return Ok(result);
}

pub fn ppf(q: f64, df: f64, loc: f64, scale: f64) -> PMFResult<f64> {
    // Input(s)
    if !(q >= 0.0 && q <= 1.0) {
        return Err(PMFError::value("Parameter 'q' must be within the interval [0; 1]."));
    }
 
    if df <= 0.0 || !(df.is_finite()) {
        return Err(PMFError::value("Parameter 'df' must be > 0 and finite."));
    }
 
    if !(loc.is_finite()) {
        return Err(PMFError::value("Parameter 'loc' must be a finite value."));
    }
 
    if scale <= 0.0 || scale.is_nan() {
        return Err(PMFError::value("Parameter 'scale' must be > 0 and not missing."));
    }
 
    // Engine
    let a: f64 = df / 2.0; // Shape parameter k/2
 
    //   F(x) = P(k/2, z/2) = q  ⇒  z/2 = P⁻¹(k/2, q)  ⇒  x = loc + 2·scale·P⁻¹(k/2, q)
    let result: f64 = if q == 0.0 {
        loc            // Lower boundary of the support [loc, +∞)
    } else if q == 1.0 || scale == f64::INFINITY {
        f64::INFINITY
    } else {
        (2.0 * scale).mul_add(gammaincinv(a, q)?, loc)
    };
 
    // Output(s)
    return Ok(result);
}

pub fn isf(q: f64, df: f64, loc: f64, scale: f64) -> PMFResult<f64> {
    // Input(s)
    if !(q >= 0.0 && q <= 1.0) {
        return Err(PMFError::value("Parameter 'q' must be within the interval [0; 1]."));
    }
 
    if df <= 0.0 || !(df.is_finite()) {
        return Err(PMFError::value("Parameter 'df' must be > 0 and finite."));
    }
 
    if !(loc.is_finite()) {
        return Err(PMFError::value("Parameter 'loc' must be a finite value."));
    }
 
    if scale <= 0.0 || scale.is_nan() {
        return Err(PMFError::value("Parameter 'scale' must be > 0 and not missing."));
    }
 
    // Engine
    let a: f64 = df / 2.0; // Shape parameter k/2
 
    //   S(x) = Q(k/2, z/2) = q  ⇒  z/2 = Q⁻¹(k/2, q)  ⇒  x = loc + 2·scale·Q⁻¹(k/2, q)
    //   The upper-tail probability q is fed straight into the inverse complemented incomplete
    //   gamma, so no (1 − q) is ever formed and deep upper-tail quantiles keep full precision.
    let result: f64 = if q == 1.0 {
        loc            // Lower boundary of the support [loc, +∞): S(loc) = 1
    } else if q == 0.0 || scale == f64::INFINITY {
        f64::INFINITY
    } else {
        (2.0 * scale).mul_add(gammainccinv(a, q)?, loc)
    };
 
    // Output(s)
    return Ok(result);
}

pub fn median(df: f64, loc: f64, scale: f64) -> PMFResult<f64> {
    // Input(s)
    if df <= 0.0 || !(df.is_finite()) {
        return Err(PMFError::value("Parameter 'df' must be > 0 and finite."));
    }
 
    if !(loc.is_finite()) {
        return Err(PMFError::value("Parameter 'loc' must be a finite value."));
    }
 
    if scale <= 0.0 || scale.is_nan() {
        return Err(PMFError::value("Parameter 'scale' must be > 0 and not missing."));
    }
 
    // Engine
    let result: f64 = ppf(0.5, df, loc, scale)?;
 
    // Output(s)
    return Ok(result);
}

pub fn mean(df: f64, loc: f64, scale: f64) -> PMFResult<f64> {
    // Input(s)
    if df <= 0.0 || !(df.is_finite()) {
        return Err(PMFError::value("Parameter 'df' must be > 0 and finite."));
    }
 
    if !(loc.is_finite()) {
        return Err(PMFError::value("Parameter 'loc' must be a finite value."));
    }
 
    if scale <= 0.0 || scale.is_nan() {
        return Err(PMFError::value("Parameter 'scale' must be > 0 and not missing."));
    }
 
    // Engine
    //   E[X] = loc + scale·k  (the standard chi-squared has mean k = df)
    let result: f64 = df.mul_add(scale, loc);
 
    // Output(s)
    return Ok(result);
}

pub fn var(df: f64, _loc: f64, scale: f64) -> PMFResult<f64> {
    // Input(s)
    if df <= 0.0 || !(df.is_finite()) {
        return Err(PMFError::value("Parameter 'df' must be > 0 and finite."));
    }
 
    if scale <= 0.0 || scale.is_nan() {
        return Err(PMFError::value("Parameter 'scale' must be > 0 and not missing."));
    }
 
    // Engine
    let result: f64 = ((2.0 * df) * scale) * scale;
 
    // Output(s)
    return Ok(result);
}

pub fn std(df: f64, _loc: f64, scale: f64) -> PMFResult<f64> {
    // Input(s)
    if df <= 0.0 || !(df.is_finite()) {
        return Err(PMFError::value("Parameter 'df' must be > 0 and finite."));
    }
 
    if scale <= 0.0 || scale.is_nan() {
        return Err(PMFError::value("Parameter 'scale' must be > 0 and not missing."));
    }
 
    // Engine
    let result: f64 = scale * (2.0 * df).sqrt();
 
    // Output(s)
    return Ok(result);
}

pub fn interval(confidence: f64, df: f64, loc: f64, scale: f64) -> PMFResult<(f64, f64)> {
    // Input(s)
    if confidence < 0.0 || confidence > 1.0 || !(confidence.is_finite()) {
        return Err(PMFError::value("Parameter 'confidence' must be within the interval [0; 1]."));
    }
 
    if df <= 0.0 || !(df.is_finite()) {
        return Err(PMFError::value("Parameter 'df' must be > 0 and finite."));
    }
 
    if !(loc.is_finite()) {
        return Err(PMFError::value("Parameter 'loc' must be a finite value."));
    }
 
    if scale <= 0.0 || scale.is_nan() {
        return Err(PMFError::value("Parameter 'scale' must be > 0 and not missing."));
    }
 
    // Engine
    let lower_q: f64 = (1.0 - confidence) / 2.0;
    let lower: f64 = ppf(lower_q, df, loc, scale)?;
    let upper: f64 = isf(lower_q, df, loc, scale)?;
    let result: (f64, f64) = (lower, upper);
 
    // Output(s)
    return Ok(result);
}

// PYTHON
//-----------------------------------------------------------------------------#
/// # Random Variates [rvs]
/// Generates random variates from the chi-squared distribution with `df` degrees of freedom,
/// shifted by `loc` and scaled by `scale`.
///
/// The chi-squared distribution is a continuous probability distribution commonly used in
/// hypothesis testing and confidence interval estimation. For integer `df` it arises as the
/// sum of squares of `df` independent standard normal random variables; more generally it is
/// defined for any real `df > 0` as the gamma distribution with shape `df/2` and scale `2`.
///
/// Sampling exploits this gamma equivalence directly: variates are drawn from a gamma
/// distribution with shape `df/2` and scale `2·scale`, then shifted by `loc`. This is exact
/// for any real `df > 0`, including non-integer values.
/// 
/// ## Arguments
/// * `df`  — Degrees of freedom (k) of the distribution.
/// * `loc` — Location parameter of the distribution (default: 0).
/// * `scale` — Scale parameter of the distribution (default: 1).
/// * `size` — Number of random variates to generate (default: 1).
/// * `random_state` — Seed for reproducible sampling (default: None).
///
/// ## Returns
/// A Polars Series of length `size` containing independent chi-squared random variates with `df`
/// degrees of freedom, shifted by `loc` and scaled by `scale`. If `scale` is 0, the output
/// is a Polars Series of `loc` values.
/// 
/// ## Examples
/// ```
/// >>> from rustylab.stats import chi2
/// 
/// >>> chi2.rvs(2, 0, 1, 5, 123).to_list()
/// [1.8862519642257667,
/// 1.6018285247113024,
/// 2.6254145698532843,
/// 6.86196015992685,
/// 0.5424686099786139]
///
/// >>> chi2.rvs(1, random_state = 123).to_list()
/// [0.6598725385759345]
///
/// >>> chi2.rvs(3, 0, 2, random_state = 123).to_list()
/// [18.22607323872389]
/// ```
///
/// ## Polars
/// Unlike every other function in this module, `df`, `loc` and `scale` are scalars here: `size`
/// already says how many variates to draw, so a Series-valued parameter would be a second,
/// conflicting way to spell the same thing. To draw one variate per row of a frame - each
/// with that row's own `df`, `loc` and `scale` - use the expression form, where the frame supplies
/// the length:
///
/// ```python
/// >>> import polars as pl
/// >>> from rustylab import expr
/// >>> (pl.LazyFrame({"df": [1, 2, 3, 10]})
/// ...     .with_columns(draw = expr.stats.chi2.rvs("df", random_state = 123))
/// ...     .collect())
/// ```
///
/// `chi2.rvs` and `expr.stats.chi2.rvs` do **not** produce the same values for the same
/// `random_state`, and cannot be made to. The function `chi2.rvs` walks one sequential stream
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
/// df = pl.DataFrame({"site": ["A"]*4 + ["B"]*4, "df": [2]*8})
/// df.with_columns(draw = expr.stats.chi2.rvs("df", random_state=404).over("site"))
/// ```
///
/// ```
/// ┌──────┬─────┬─────────────┐
/// │ site ┆ df  ┆ draw        │
/// ╞══════╪═════╪═════════════╡
/// │ A    ┆  2  ┆  0.593028   │
/// │ A    ┆  2  ┆  2.773804   │
/// │ A    ┆  2  ┆  1.059635   │
/// │ A    ┆  2  ┆  2.223198   │
/// │ B    ┆  2  ┆  0.593028   │  ← site B is a carbon copy of site A
/// │ B    ┆  2  ┆  2.773804   │
/// │ B    ┆  2  ┆  1.059635   │
/// │ B    ┆  2  ┆  2.223198   │
/// └──────┴─────┴─────────────┘
/// ```
///
/// `group_by().agg()` does the same thing — `A` and `B` both receive `[0.593028, 2.773804, 1.059635, 2.223198]`.
/// Two sites you meant to simulate independently are perfectly correlated, and nothing
/// errors.
///
/// In order to fix this, add a global row index before grouping and pass it as `index`:
///
/// ```python
/// df.with_row_index("row").with_columns(
///     draw = expr.stats.chi2.rvs("df", random_state=404, index="row").over("site")
/// )
/// ```
///
/// ```
/// ┌─────┬──────┬─────┬─────────────┐
/// │ row ┆ site ┆ df  ┆ draw        │
/// ╞═════╪══════╪═════╪═════════════╡
/// │ 0   ┆ A    ┆  2  ┆  0.593028   │
/// │ 1   ┆ A    ┆  2  ┆  2.773804   │
/// │ 2   ┆ A    ┆  2  ┆  1.059635   │
/// │ 3   ┆ A    ┆  2  ┆  2.223198   │
/// │ 4   ┆ B    ┆  2  ┆  4.653194   │  ← independent now
/// │ 5   ┆ B    ┆  2  ┆  0.693274   │
/// │ 6   ┆ B    ┆  2  ┆  2.174506   │
/// │ 7   ┆ B    ┆  2  ┆  0.521189   │
/// └─────┴──────┴─────┴─────────────┘
/// ```
///
/// And for `agg`, with `with_row_index` before the `group_by`:
///
/// ```python
/// df.with_row_index("row").group_by("site", maintain_order=True).agg(
///     draws = expr.stats.chi2.rvs("df", random_state=404, index="row")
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
/// slicing. It is *not* equal to `stats.chi2.rvs` with the same `random_state`: the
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
/// * [Chi-Squared Distribution](https://en.wikipedia.org/wiki/Chi-squared_distribution)
/// * [A simple method for generating gamma variables](https://doi.org/10.1145/358407.358414)
#[pyfunction(name = "rvs")]
#[pyo3(signature = (df, loc = 0.0, scale = 1.0, size = 1, random_state = None))]
pub fn rvs_py(py: Python<'_>, df: f64, loc: f64, scale: f64, size: usize, random_state: Option<u64>) -> PMFResult<PySeries> {
    let result: Vec<f64> = rvs_detach(py, size, || rvs(df, loc, scale, size, random_state))?;
    return Ok(vec_to_pyseries("chi2", result));
}

/// # Probability Density Function [pdf]
/// Computes the Probability Density Function (PDF) of the chi-squared distribution,
/// parameterized by degrees of freedom (`df`), location (`loc`), and scale (`scale`).
///
/// The chi-squared distribution is a continuous probability distribution with support on
/// `[loc, +∞)`. It is a special case of the gamma distribution with shape `df/2` and scale `2`,
/// and is defined for any real `df > 0`.
///
/// ## Mathematical Definition
/// For a chi-squared distribution with `df` degrees of freedom (k), location `loc`, and scale
/// `scale`, the PDF is:
///
// tex: f(x\mid k,\mathrm{loc},\mathrm{scale})=\frac{1}{\mathrm{scale}\,2^{k/2}\Gamma\!\left(\frac{k}{2}\right)}\,z^{\frac{k}{2}-1}e^{-z/2},\quad z=\frac{x-\mathrm{loc}}{\mathrm{scale}}\ge 0
/// ![chi2.pdf(x, df, loc, scale)](https://codeberg.org/esuriddick/rustylab/raw/branch/main/images/equations/a9a7a8231514d2c3.svg)
///
/// ## Arguments
/// * `x` — Evaluation point of the PDF.
/// * `df` — Degrees of freedom (k) of the distribution.
/// * `loc` — Location parameter of the distribution (default: 0).
/// * `scale` — Scale parameter of the distribution (default: 1).
///
/// ## Returns
/// The value of the PDF at `x` for a chi-squared distribution with `df` degrees of freedom,
/// location `loc`, and scale `scale`. Returns `0` for `x < loc`. At the lower boundary `x = loc`
/// the density is `+∞` for `df < 2`, `0.5/scale` for `df = 2`, and `0` for `df > 2`.
///
/// ## Examples
/// ```
/// >>> from rustylab.stats import chi2
///
/// >>> chi2.pdf(1.0, 2)
/// 0.3032653298563167
///
/// >>> chi2.pdf(3.0, 4)
/// 0.1673476201113224
///
/// >>> chi2.pdf(5.0, 3, 1.0, 2.0)
/// 0.10377687435514868
/// ```
///
/// ## References
/// * [Chi-Squared Distribution](https://en.wikipedia.org/wiki/Chi-squared_distribution)
/// * [Probability Density Function](https://en.wikipedia.org/wiki/Probability_density_function)
/// * [Incomplete Gamma Function](https://en.wikipedia.org/wiki/Incomplete_gamma_function)
#[pyfunction(name = "pdf")]
#[pyo3(signature = (x, df, loc = Arg::Scalar(0.0), scale = Arg::Scalar(1.0)))]
#[pyo3(text_signature = "(x, df, loc=0.0, scale=1.0)")]
pub fn pdf_py(py: Python<'_>, x: Arg<f64>, df: Arg<f64>, loc: Arg<f64>, scale: Arg<f64>) -> PyResult<Py<PyAny>> {
    broadcast4(py, x, df, loc, scale, pdf)
}

/// # Cumulative Distribution Function [cdf]
/// Computes the Cumulative Distribution Function (CDF) of the chi-squared distribution,
/// parameterized by degrees of freedom (`df`), location (`loc`), and scale (`scale`).
///
/// The CDF gives the probability that a random variable drawn from the distribution is less
/// than or equal to a value `x`. It is expressed through the regularized lower incomplete
/// gamma function.
///
/// ## Mathematical Definition
/// For a chi-squared distribution with `df` degrees of freedom (k), location `loc`, and scale
/// `scale`, the CDF is:
///
// tex: F(x\mid k,\mathrm{loc},\mathrm{scale})=\frac{\int_0^{z/2}t^{\frac{k}{2}-1}e^{-t}\,dt}{\Gamma\!\left(\frac{k}{2}\right)},\quad z=\frac{x-\mathrm{loc}}{\mathrm{scale}}
/// ![chi2.cdf(x, df, loc, scale)](https://codeberg.org/esuriddick/rustylab/raw/branch/main/images/equations/ee318b0cbc2f4e63.svg)
///
/// ## Arguments
/// * `x` — Evaluation point of the CDF.
/// * `df` — Degrees of freedom (k) of the distribution.
/// * `loc` — Location parameter of the distribution (default: 0).
/// * `scale` — Scale parameter of the distribution (default: 1).
///
/// ## Returns
/// The value of the CDF at `x` for a chi-squared distribution with `df` degrees of freedom,
/// location `loc`, and scale `scale`. Returns `0` for `x ≤ loc`.
///
/// ## Examples
/// ```
/// >>> from rustylab.stats import chi2
///
/// >>> chi2.cdf(2.0, 2)
/// 0.6321205588285577
///
/// >>> chi2.cdf(3.0, 4)
/// 0.4421745996289254
///
/// >>> chi2.cdf(5.0, 3, 1.0, 2.0)
/// 0.4275932955291201
/// ```
///
/// ## References
/// * [Chi-Squared Distribution](https://en.wikipedia.org/wiki/Chi-squared_distribution)
/// * [Cumulative Distribution Function](https://en.wikipedia.org/wiki/Cumulative_distribution_function)
/// * [Incomplete Gamma Function](https://en.wikipedia.org/wiki/Incomplete_gamma_function)
#[pyfunction(name = "cdf")]
#[pyo3(signature = (x, df, loc = Arg::Scalar(0.0), scale = Arg::Scalar(1.0)))]
#[pyo3(text_signature = "(x, df, loc=0.0, scale=1.0)")]
pub fn cdf_py(py: Python<'_>, x: Arg<f64>, df: Arg<f64>, loc: Arg<f64>, scale: Arg<f64>) -> PyResult<Py<PyAny>> {
    broadcast4(py, x, df, loc, scale, cdf)
}

/// # Survival Function [sf]
/// Computes the Survival Function (SF) of the chi-squared distribution,
/// parameterized by degrees of freedom (`df`), location (`loc`), and scale (`scale`).
///
/// The Survival Function gives the probability that a random variable drawn from the
/// distribution is **greater than** a value `x`. It is the complement of the CDF and is
/// expressed through the regularized upper incomplete gamma function.
///
/// ## Mathematical Definition
/// For a chi-squared distribution with `df` degrees of freedom (k), location `loc`, and scale
/// `scale`, the SF is:
///
// tex: S(x\mid k,\mathrm{loc},\mathrm{scale})=1-F(x\mid k,\mathrm{loc},\mathrm{scale})=\frac{\int_{z/2}^{\infty}t^{\frac{k}{2}-1}e^{-t}\,dt}{\Gamma\!\left(\frac{k}{2}\right)},\quad z=\frac{x-\mathrm{loc}}{\mathrm{scale}}
/// ![chi2.sf(x, df, loc, scale)](https://codeberg.org/esuriddick/rustylab/raw/branch/main/images/equations/e6bf96c727ed8f96.svg)
///
/// ## Arguments
/// * `x` — Evaluation point of the SF.
/// * `df` — Degrees of freedom (k) of the distribution.
/// * `loc` — Location parameter of the distribution (default: 0).
/// * `scale` — Scale parameter of the distribution (default: 1).
///
/// ## Returns
/// The value of the SF at `x` for a chi-squared distribution with `df` degrees of freedom,
/// location `loc`, and scale `scale`. Returns `1` for `x ≤ loc`.
///
/// ## Examples
/// ```
/// >>> from rustylab.stats import chi2
///
/// >>> chi2.sf(2.0, 2)
/// 0.36787944117144245
///
/// >>> chi2.sf(3.0, 4)
/// 0.5578254003710745
///
/// >>> chi2.sf(5.0, 3, 1.0, 2.0)
/// 0.5724067044708798
/// ```
///
/// ## References
/// * [Chi-Squared Distribution](https://en.wikipedia.org/wiki/Chi-squared_distribution)
/// * [Survival Function](https://en.wikipedia.org/wiki/Survival_function)
/// * [Incomplete Gamma Function](https://en.wikipedia.org/wiki/Incomplete_gamma_function)
#[pyfunction(name = "sf")]
#[pyo3(signature = (x, df, loc = Arg::Scalar(0.0), scale = Arg::Scalar(1.0)))]
#[pyo3(text_signature = "(x, df, loc=0.0, scale=1.0)")]
pub fn sf_py(py: Python<'_>, x: Arg<f64>, df: Arg<f64>, loc: Arg<f64>, scale: Arg<f64>) -> PyResult<Py<PyAny>> {
    broadcast4(py, x, df, loc, scale, sf)
}

/// # Percent-Point Function [ppf]
/// Computes the Percent-Point Function (PPF), i.e. the inverse of the CDF (quantile function),
/// of the chi-squared distribution, parameterized by degrees of freedom (`df`), location
/// (`loc`), and scale (`scale`).
///
/// The PPF returns the value `x` such that the probability of the distribution being less than
/// or equal to `x` equals `q`. It is obtained by inverting the regularized lower incomplete
/// gamma function with respect to its second argument.
///
/// ## Mathematical Definition
/// For a chi-squared distribution with `df` degrees of freedom (k), location `loc`, and scale
/// `scale`, the PPF is:
///
// tex: x=F^{-1}(q\mid k,\mathrm{loc},\mathrm{scale})=\mathrm{loc}+2\,\mathrm{scale}\,P^{-1}\!\left(\frac{k}{2},q\right)
/// ![chi2.ppf(q, df, loc, scale)](https://codeberg.org/esuriddick/rustylab/raw/branch/main/images/equations/f131ef8218220505.svg)
///
/// Where `P⁻¹` is the inverse of the regularized lower incomplete gamma function.
///
/// ## Arguments
/// * `q` — Lower-tail probability at which to evaluate the quantile, within `[0; 1]`.
/// * `df` — Degrees of freedom (k) of the distribution.
/// * `loc` — Location parameter of the distribution (default: 0).
/// * `scale` — Scale parameter of the distribution (default: 1).
///
/// ## Returns
/// The quantile `x` for a chi-squared distribution with `df` degrees of freedom, location `loc`,
/// and scale `scale`. Returns `loc` (the lower boundary of the support) for `q = 0` and `+∞`
/// for `q = 1`.
///
/// ## Examples
/// ```
/// >>> from rustylab.stats import chi2
///
/// >>> chi2.ppf(0.5, 2)
/// 1.3862943611198906
///
/// >>> chi2.ppf(0.95, 4)
/// 9.487729036781154
///
/// >>> chi2.ppf(0.5, 3, 1.0, 2.0)
/// 5.731947768750678
/// ```
///
/// ## References
/// * [Chi-Squared Distribution](https://en.wikipedia.org/wiki/Chi-squared_distribution)
/// * [Incomplete Gamma Function](https://en.wikipedia.org/wiki/Incomplete_gamma_function)
/// * [Quantile Function](https://en.wikipedia.org/wiki/Quantile_function)
#[pyfunction(name = "ppf")]
#[pyo3(signature = (q, df, loc = Arg::Scalar(0.0), scale = Arg::Scalar(1.0)))]
#[pyo3(text_signature = "(q, df, loc=0.0, scale=1.0)")]
pub fn ppf_py(py: Python<'_>, q: Arg<f64>, df: Arg<f64>, loc: Arg<f64>, scale: Arg<f64>) -> PyResult<Py<PyAny>> {
    broadcast4(py, q, df, loc, scale, ppf)
}

/// # Inverse Survival Function [isf]
/// Computes the Inverse Survival Function (ISF) of the chi-squared distribution, parameterized
/// by degrees of freedom (`df`), location (`loc`), and scale (`scale`).
///
/// The ISF returns the value `x` such that the probability of the distribution being **greater
/// than** `x` equals `q`; it is the inverse of the survival function and the quantile of the
/// upper tail. It is obtained by inverting the regularized upper incomplete gamma function with
/// respect to its second argument.
///
/// Unlike `ppf(1 − q)`, the ISF accepts the upper-tail probability `q` directly, so the
/// complement `1 − q` is never formed. Deep upper-tail quantiles (small `q`, e.g. critical
/// values for very small p-values) therefore retain full relative precision.
///
/// ## Mathematical Definition
/// For a chi-squared distribution with `df` degrees of freedom (k), location `loc`, and scale
/// `scale`, the ISF is:
///
// tex: x=S^{-1}(q\mid k,\mathrm{loc},\mathrm{scale})=\mathrm{loc}+2\,\mathrm{scale}\,Q^{-1}\!\left(\frac{k}{2},q\right)
/// ![chi2.isf(q, df, loc, scale)](https://codeberg.org/esuriddick/rustylab/raw/branch/main/images/equations/682dc01b99516dd9.svg)
///
/// Where `Q⁻¹` is the inverse of the regularized upper incomplete gamma function.
///
/// ## Arguments
/// * `q` — Upper-tail probability at which to evaluate the quantile, within `[0; 1]`.
/// * `df` — Degrees of freedom (k) of the distribution.
/// * `loc` — Location parameter of the distribution (default: 0).
/// * `scale` — Scale parameter of the distribution (default: 1).
///
/// ## Returns
/// The upper-tail quantile `x` for a chi-squared distribution with `df` degrees of freedom,
/// location `loc`, and scale `scale`. Returns `loc` (the lower boundary of the support) for
/// `q = 1` and `+∞` for `q = 0`.
///
/// ## Examples
/// ```
/// >>> from rustylab.stats import chi2
///
/// >>> chi2.isf(0.05, 4)
/// 9.487729036781156
///
/// >>> chi2.isf(1e-12, 3)
/// 58.919755683202155
///
/// >>> chi2.isf(0.5, 3, 1.0, 2.0)
/// 5.731947768750678
/// ```
///
/// ## References
/// * [Chi-Squared Distribution](https://en.wikipedia.org/wiki/Chi-squared_distribution)
/// * [Survival Function](https://en.wikipedia.org/wiki/Survival_function)
/// * [Incomplete Gamma Function](https://en.wikipedia.org/wiki/Incomplete_gamma_function)
#[pyfunction(name = "isf")]
#[pyo3(signature = (q, df, loc = Arg::Scalar(0.0), scale = Arg::Scalar(1.0)))]
#[pyo3(text_signature = "(q, df, loc=0.0, scale=1.0)")]
pub fn isf_py(py: Python<'_>, q: Arg<f64>, df: Arg<f64>, loc: Arg<f64>, scale: Arg<f64>) -> PyResult<Py<PyAny>> {
    broadcast4(py, q, df, loc, scale, isf)
}

/// # Median [median]
/// Computes the median of the chi-squared distribution, parameterized by degrees of freedom
/// (`df`), location (`loc`), and scale (`scale`).
///
/// The chi-squared distribution has no closed-form median. It is obtained as the `0.5`-quantile
/// of the distribution, i.e. the value `x` for which `F(x) = 0.5`, by inverting the regularized
/// lower incomplete gamma function.
///
/// ## Mathematical Definition
/// For a chi-squared distribution with `df` degrees of freedom (k), location `loc`, and scale
/// `scale`, the median is:
///
// tex: m=\mathrm{loc}+2\,\mathrm{scale}\,P^{-1}\!\left(\frac{k}{2},\tfrac{1}{2}\right)
/// ![chi2.median(df, loc, scale)](https://codeberg.org/esuriddick/rustylab/raw/branch/main/images/equations/e682306795501786.svg)
///
/// Where `P⁻¹` is the inverse of the regularized lower incomplete gamma function.
///
/// ## Arguments
/// * `df` — Degrees of freedom (k) of the distribution.
/// * `loc` — Location parameter of the distribution (default: 0).
/// * `scale` — Scale parameter of the distribution (default: 1).
///
/// ## Returns
/// The median of the chi-squared distribution with `df` degrees of freedom, location `loc`,
/// and scale `scale`.
///
/// ## Examples
/// ```
/// >>> from rustylab.stats import chi2
///
/// >>> chi2.median(2.0)
/// 1.3862943611198906
///
/// >>> chi2.median(4.0)
/// 3.3566939800333215
///
/// >>> chi2.median(3.0, 1.0, 2.0)
/// 5.731947768750678
/// ```
///
/// ## References
/// * [Chi-Squared Distribution](https://en.wikipedia.org/wiki/Chi-squared_distribution)
/// * [Median](https://en.wikipedia.org/wiki/Median)
/// * [Incomplete Gamma Function](https://en.wikipedia.org/wiki/Incomplete_gamma_function)
#[pyfunction(name = "median")]
#[pyo3(signature = (df, loc = Arg::Scalar(0.0), scale = Arg::Scalar(1.0)))]
#[pyo3(text_signature = "(df, loc=0.0, scale=1.0)")]
pub fn median_py(py: Python<'_>, df: Arg<f64>, loc: Arg<f64>, scale: Arg<f64>) -> PyResult<Py<PyAny>> {
    broadcast3(py, df, loc, scale, median)
}

/// # Mean [mean]
/// Computes the mean of the chi-squared distribution, parameterized by degrees of freedom
/// (`df`), location (`loc`), and scale (`scale`).
///
/// The mean of the chi-squared distribution always exists for any `df > 0`.
///
/// ## Mathematical Definition
/// For a chi-squared distribution with `df` degrees of freedom (k), location `loc`, and scale
/// `scale`, the mean is:
///
// tex: \mathbb{E}[X]=\mathrm{loc}+\mathrm{scale}\,k
/// ![chi2.mean(df, loc, scale)](https://codeberg.org/esuriddick/rustylab/raw/branch/main/images/equations/259251c9eab9c63b.svg)
///
/// ## Arguments
/// * `df` — Degrees of freedom (k) of the distribution.
/// * `loc` — Location parameter of the distribution (default: 0).
/// * `scale` — Scale parameter of the distribution (default: 1).
///
/// ## Returns
/// The mean of the chi-squared distribution with `df` degrees of freedom, location `loc`,
/// and scale `scale`.
///
/// ## Examples
/// ```
/// >>> from rustylab.stats import chi2
///
/// >>> chi2.mean(2.0)
/// 2.0
///
/// >>> chi2.mean(4.0)
/// 4.0
///
/// >>> chi2.mean(3.0, 1.0, 2.0)
/// 7.0
/// ```
///
/// ## References
/// * [Chi-Squared Distribution](https://en.wikipedia.org/wiki/Chi-squared_distribution)
/// * [Expected Value](https://en.wikipedia.org/wiki/Expected_value)
#[pyfunction(name = "mean")]
#[pyo3(signature = (df, loc = Arg::Scalar(0.0), scale = Arg::Scalar(1.0)))]
#[pyo3(text_signature = "(df, loc=0.0, scale=1.0)")]
pub fn mean_py(py: Python<'_>, df: Arg<f64>, loc: Arg<f64>, scale: Arg<f64>) -> PyResult<Py<PyAny>> {
    broadcast3(py, df, loc, scale, mean)
}

/// # Variance [var]
/// Computes the variance of the chi-squared distribution, parameterized by degrees of freedom
/// (`df`), location (`loc`), and scale (`scale`).
///
/// The variance of the chi-squared distribution always exists and is finite for any `df > 0`.
/// The variance is independent of the location parameter `loc`.
///
/// ## Mathematical Definition
/// For a chi-squared distribution with `df` degrees of freedom (k) and scale `scale`,
/// the variance is:
///
// tex: \sigma^2(X)=\mathrm{scale}^2\,2k
/// ![chi2.var(df, loc, scale)](https://codeberg.org/esuriddick/rustylab/raw/branch/main/images/equations/94eb8bafd79f14dc.svg)
///
/// ## Arguments
/// * `df` — Degrees of freedom (k) of the distribution.
/// * `loc` — Location parameter of the distribution (default: 0).
/// * `scale` — Scale parameter of the distribution (default: 1).
///
/// ## Returns
/// The variance of the chi-squared distribution with `df` degrees of freedom and scale `scale`.
///
/// ## Examples
/// ```
/// >>> from rustylab.stats import chi2
///
/// >>> chi2.var(2.0)
/// 4.0
///
/// >>> chi2.var(4.0)
/// 8.0
///
/// >>> chi2.var(3.0, 1.0, 2.0)
/// 24.0
/// ```
///
/// ## References
/// * [Chi-Squared Distribution](https://en.wikipedia.org/wiki/Chi-squared_distribution)
/// * [Variance](https://en.wikipedia.org/wiki/Variance)
#[pyfunction(name = "var")]
#[pyo3(signature = (df, loc = Arg::Scalar(0.0), scale = Arg::Scalar(1.0)))]
#[pyo3(text_signature = "(df, loc=0.0, scale=1.0)")]
pub fn var_py(py: Python<'_>, df: Arg<f64>, loc: Arg<f64>, scale: Arg<f64>) -> PyResult<Py<PyAny>> {
    broadcast3(py, df, loc, scale, var)
}

/// # Standard Deviation [std]
/// Computes the standard deviation of the chi-squared distribution, parameterized by degrees
/// of freedom (`df`), location (`loc`), and scale (`scale`).
///
/// The standard deviation is the square root of the variance and always exists and is finite
/// for any `df > 0`. It is independent of the location parameter `loc`.
///
/// ## Mathematical Definition
/// For a chi-squared distribution with `df` degrees of freedom (k) and scale `scale`,
/// the standard deviation is:
///
// tex: \sigma(X)=\mathrm{scale}\,\sqrt{2k}
/// ![chi2.std(df, loc, scale)](https://codeberg.org/esuriddick/rustylab/raw/branch/main/images/equations/4a5949f95801b60b.svg)
///
/// ## Arguments
/// * `df` — Degrees of freedom (k) of the distribution.
/// * `loc` — Location parameter of the distribution (default: 0).
/// * `scale` — Scale parameter of the distribution (default: 1).
///
/// ## Returns
/// The standard deviation of the chi-squared distribution with `df` degrees of freedom and
/// scale `scale`.
///
/// ## Examples
/// ```
/// >>> from rustylab.stats import chi2
///
/// >>> chi2.std(2.0)
/// 2.0
///
/// >>> chi2.std(4.0)
/// 2.8284271247461903
///
/// >>> chi2.std(3.0, 1.0, 2.0)
/// 4.898979485566356
/// ```
///
/// ## References
/// * [Chi-Squared Distribution](https://en.wikipedia.org/wiki/Chi-squared_distribution)
/// * [Standard Deviation](https://en.wikipedia.org/wiki/Standard_deviation)
#[pyfunction(name = "std")]
#[pyo3(signature = (df, loc = Arg::Scalar(0.0), scale = Arg::Scalar(1.0)))]
#[pyo3(text_signature = "(df, loc=0.0, scale=1.0)")]
pub fn std_py(py: Python<'_>, df: Arg<f64>, loc: Arg<f64>, scale: Arg<f64>) -> PyResult<Py<PyAny>> {
    broadcast3(py, df, loc, scale, std)
}

/// # Confidence Interval [interval]
/// Computes the central confidence interval of the chi-squared distribution, parameterized by
/// degrees of freedom (`df`), location (`loc`), and scale (`scale`).
///
/// The interval is symmetric in probability: it places equal tail mass `α/2 = (1 − confidence)/2`
/// below the lower bound and above the upper bound, so that the enclosed probability equals
/// `confidence`.
///
/// ## Mathematical Definition
/// For a chi-squared distribution with `df` degrees of freedom (k), location `loc`, and scale
/// `scale`, the central confidence interval at confidence level `confidence` is:
///
// tex: [L,U]=\left[F^{-1}\!\left(\tfrac{\alpha}{2}\mid k,\mathrm{loc},\mathrm{scale}\right),F^{-1}\!\left(1-\tfrac{\alpha}{2}\mid k,\mathrm{loc},\mathrm{scale}\right)\right],\quad\alpha=1-\mathrm{confidence}
/// ![chi2.interval(confidence, df, loc, scale)](https://codeberg.org/esuriddick/rustylab/raw/branch/main/images/equations/e34d0eeaea89a5a1.svg)
///
/// Where `F⁻¹(q | k, loc, scale)` is the chi-squared quantile function (PPF).
///
/// ## Arguments
/// * `confidence` — Desired confidence level in `[0, 1]`.
/// * `df` — Degrees of freedom (k) of the distribution.
/// * `loc` — Location parameter of the distribution (default: 0).
/// * `scale` — Scale parameter of the distribution (default: 1).
///
/// ## Returns
/// A tuple `(L, U)` representing the lower and upper bounds of the central confidence interval
/// for the chi-squared distribution.
///
/// ## Examples
/// ```
/// >>> from rustylab.stats import chi2
///
/// >>> chi2.interval(0.95, 4.0)
/// (0.48441855708793, 11.143286781877796)
///
/// >>> chi2.interval(0.99, 10.0, 2.0, 1.0)
/// (4.15585648130464, 27.18817957197117)
///
/// >>> chi2.interval(0.90, 3.0, 0.0, 2.0)
/// (0.7036926354985427, 15.62945580650236)
/// ```
/// 
/// ## Expression
/// A struct column with fields `lower` and `upper`.
///
/// ## References
/// * [Chi-Squared Distribution](https://en.wikipedia.org/wiki/Chi-squared_distribution)
/// * [Confidence Interval](https://en.wikipedia.org/wiki/Confidence_interval)
/// * [Quantile Function](https://en.wikipedia.org/wiki/Quantile_function)
#[pyfunction(name = "interval")]
#[pyo3(signature = (confidence, df, loc = Arg::Scalar(0.0), scale = Arg::Scalar(1.0)))]
#[pyo3(text_signature = "(confidence, df, loc=0.0, scale=1.0)")]
pub fn interval_py(py: Python<'_>, confidence: Arg<f64>, df: Arg<f64>, loc: Arg<f64>, scale: Arg<f64>) -> PyResult<Py<PyAny>> {
    broadcast4_pair(py, confidence, df, loc, scale, interval)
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
fn stats_chi2_rvs_expr(inputs: &[Series], kwargs: RvsKwargs) -> PolarsResult<Series> {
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
        move |df: f64, loc: f64, scale: f64, index: u64| rvs_at(df, loc, scale, base_seed, index),
    )
}

#[polars_expr(output_type = Float64)]
fn stats_chi2_pdf_expr(inputs: &[Series]) -> PolarsResult<Series> {
    broadcast4_series(inputs[0].name().as_str(), &inputs[0], &inputs[1], &inputs[2], &inputs[3], pdf)
}

#[polars_expr(output_type = Float64)]
fn stats_chi2_cdf_expr(inputs: &[Series]) -> PolarsResult<Series> {
    broadcast4_series(inputs[0].name().as_str(), &inputs[0], &inputs[1], &inputs[2], &inputs[3], cdf)
}

#[polars_expr(output_type = Float64)]
fn stats_chi2_sf_expr(inputs: &[Series]) -> PolarsResult<Series> {
    broadcast4_series(inputs[0].name().as_str(), &inputs[0], &inputs[1], &inputs[2], &inputs[3], sf)
}

#[polars_expr(output_type = Float64)]
fn stats_chi2_ppf_expr(inputs: &[Series]) -> PolarsResult<Series> {
    broadcast4_series(inputs[0].name().as_str(), &inputs[0], &inputs[1], &inputs[2], &inputs[3], ppf)
}

#[polars_expr(output_type = Float64)]
fn stats_chi2_isf_expr(inputs: &[Series]) -> PolarsResult<Series> {
    broadcast4_series(inputs[0].name().as_str(), &inputs[0], &inputs[1], &inputs[2], &inputs[3], isf)
}

#[polars_expr(output_type = Float64)]
fn stats_chi2_median_expr(inputs: &[Series]) -> PolarsResult<Series> {
    broadcast3_series(inputs[0].name().as_str(), &inputs[0], &inputs[1], &inputs[2], median)
}

#[polars_expr(output_type = Float64)]
fn stats_chi2_mean_expr(inputs: &[Series]) -> PolarsResult<Series> {
    broadcast3_series(inputs[0].name().as_str(), &inputs[0], &inputs[1], &inputs[2], mean)
}

#[polars_expr(output_type = Float64)]
fn stats_chi2_var_expr(inputs: &[Series]) -> PolarsResult<Series> {
    broadcast3_series(inputs[0].name().as_str(), &inputs[0], &inputs[1], &inputs[2], var)
}

#[polars_expr(output_type = Float64)]
fn stats_chi2_std_expr(inputs: &[Series]) -> PolarsResult<Series> {
    broadcast3_series(inputs[0].name().as_str(), &inputs[0], &inputs[1], &inputs[2], std)
}

#[polars_expr(output_type = Float64)]
fn stats_chi2_interval_low_expr(inputs: &[Series]) -> PolarsResult<Series> {
    broadcast4_series(
        inputs[0].name().as_str(), &inputs[0], &inputs[1], &inputs[2], &inputs[3],
        |confidence: f64, df: f64, loc: f64, scale: f64| {
            if confidence < 0.0 || confidence > 1.0 || !(confidence.is_finite()) {
                return Err(PMFError::value("Parameter 'confidence' must be within the interval [0; 1]."));
            }
            ppf((1.0 - confidence) / 2.0, df, loc, scale)
        },
    )
}

#[polars_expr(output_type = Float64)]
fn stats_chi2_interval_high_expr(inputs: &[Series]) -> PolarsResult<Series> {
    broadcast4_series(
        inputs[0].name().as_str(), &inputs[0], &inputs[1], &inputs[2], &inputs[3],
        |confidence: f64, df: f64, loc: f64, scale: f64| {
            if confidence < 0.0 || confidence > 1.0 || !(confidence.is_finite()) {
                return Err(PMFError::value("Parameter 'confidence' must be within the interval [0; 1]."));
            }
            isf((1.0 - confidence) / 2.0, df, loc, scale)
        },
    )
}
