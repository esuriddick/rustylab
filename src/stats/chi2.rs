//-----------------------------------------------------------------------------#
// ---- CRATES (PYTHON)
//-----------------------------------------------------------------------------#
use pyo3::prelude::*;
use pyo3_polars::PySeries;
use pyo3_polars::derive::polars_expr;
use crate::pyerr::{PMFError, PMFResult};
use crate::utils::{
    Arg, broadcast3, broadcast3_series, broadcast4, broadcast4_pair, broadcast4_series,
};

//-----------------------------------------------------------------------------#
// ---- CRATES (RUST)
//-----------------------------------------------------------------------------#
use core::f64::{INFINITY, MIN_POSITIVE, consts::LN_2};
use polars::prelude::*;
use serde::Deserialize;
use crate::special::{lgamma::lgamma, gammainc::gammainc, gammaincc::gammaincc, gammaincinv::gammaincinv, gammainccinv::gammainccinv};
use crate::utils::{vec_to_pyseries, rvs_gamma as gamma_rvs_func, rvs_gamma_at, log_prefactor, two_sum, two_prod};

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
 
    if size <= 0 {
        return Err(PMFError::value("Parameter 'size' must be greater than 0."));
    }
 
 
    // Engine
    let result: Vec<f64>;
 
    // Edge Cases
    if scale == 0.0 {
        result = vec![loc; size];
    }
    
    // Normal
    else {
        result = gamma_rvs_func(df / 2.0, loc, scale * 2.0, size, random_state)?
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

    let result: f64 = if scale == INFINITY {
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
                INFINITY
            } else if df == 2.0 {
                0.5 / scale
            } else {
                0.0
            }
        }

        // Interior z > 0.
        //
        // The χ²(k) density is ½·g(u; k/2) where g is the Gamma(k/2, 1) density and
        // u = z/2, so the exponent is the gamma one at u and the ½ is an exact halving.
        // ln f is carried as an unevaluated double-double (hi, lo): exp() of a *single*
        // double cannot beat a relative error of |ln f|·ε, which at ln f ≈ −700 is
        // already ~300 ulp, so the residual has to survive to the exponentiation.
        else {
            let lgamma_a: f64 = lgamma(a)?;
            let u: f64 = 0.5 * z; // Exact - halving is a power of two

            if a >= 32.0 && u >= 32.0 {
                // Both large: a·ln u and u cancel catastrophically, and only the
                // Stirling / log1pmx route inside `log_prefactor` is safe here. Its own
                // rounding dominates everything downstream, so there is no residual
                // worth carrying, and `− ln z` already folds the ½ in.
                let hi: f64 = log_prefactor(a, u, lgamma_a) - z.ln();
                let e: f64 = hi.exp();

                // Safeguard: true density underflows the smallest representable
                // positive f64, or overflows it
                if e > MIN_POSITIVE && e.is_finite() {
                    e / scale
                } else {
                    (hi - scale.ln()).exp()
                }
            } else {
                // `log_prefactor` would take its naive branch and produce a·ln u − u,
                // only for a logarithm to be subtracted straight back off it. Both
                // roundings then land at the magnitude of a·ln u − u instead of at the
                // magnitude of the answer. Accumulate the four terms directly and keep
                // every rounding error instead.
                let ln_u: f64 = u.ln();
                let (p, p_err): (f64, f64) = two_prod(a, ln_u);
                let (s1, s1_err): (f64, f64) = two_sum(p, -u);
                let (s2, s2_err): (f64, f64) = two_sum(s1, -lgamma_a);
                let (s3, s3_err): (f64, f64) = two_sum(s2, -ln_u);
                let hi: f64 = s3;
                let lo: f64 = ((p_err + s1_err) + s2_err) + s3_err;
                let e: f64 = hi.exp();

                // Safeguard: as above. Only on that path is `ln(scale)` needed, and the
                // ½ has to move into log space with it - halving an already-subnormal
                // result would cost a bit. The small terms are summed before `hi` so the
                // residual is not swallowed by ulp(hi); grouping them the other way
                // costs 5× here.
                if e > MIN_POSITIVE && e.is_finite() {
                    (0.5 * e.mul_add(lo, e)) / scale // e·(1 + lo) = exp(hi + lo)
                } else {
                    (hi + (lo - LN_2 - scale.ln())).exp()
                }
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
    } else if q == 1.0 || scale == INFINITY {
        INFINITY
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
    } else if q == 0.0 || scale == INFINITY {
        INFINITY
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
/// # rvs
/// /// Generates random variates from the chi-squared distribution with `df` degrees of freedom,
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
/// ## References
/// * [Chi-Squared Distribution](https://en.wikipedia.org/wiki/Chi-squared_distribution)
/// * [A simple method for generating gamma variables](https://doi.org/10.1145/358407.358414)
#[pyfunction(name = "rvs")]
#[pyo3(signature = (df, loc = 0.0, scale = 1.0, size = 1, random_state = None))]
pub fn rvs_py(df: f64, loc: f64, scale: f64, size: usize, random_state: Option<u64>) -> PMFResult<PySeries> {
    let result: Vec<f64> = rvs(df, loc, scale, size, random_state)?;
    return Ok(vec_to_pyseries("chi2", result));
}

/// # pdf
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
/// ![chi2.pdf(x, df, loc, scale)](https://latex.codecogs.com/svg.image?f%28x%5Cmid%20k%2Cloc%2Cscale%29%3D%5Cfrac%7B1%7D%7Bscale%5C%2C2%5E%7Bk%2F2%7D%5CGamma%5C%21%5Cleft%28%5Cfrac%7Bk%7D%7B2%7D%5Cright%29%7D%5C%2Cz%5E%7B%5Cfrac%7Bk%7D%7B2%7D-1%7De%5E%7B-z%2F2%7D%2C%5Cquad%20z%3D%5Cfrac%7Bx-loc%7D%7Bscale%7D%5Cge%200)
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
/// 0.16734762011132237
///
/// >>> chi2.pdf(5.0, 3, 1.0, 2.0)
/// 0.10377687435514854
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

/// # cdf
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
/// ![chi2.cdf(x, df, loc, scale)](https://latex.codecogs.com/svg.image?F(x%5Cmid%20k,loc,scale)=%5Cfrac%7B%5Cint_0%5E%7Bz/2%7Dt%5E%7B%5Cfrac%7Bk%7D%7B2%7D-1%7De%5E%7B-t%7D%5C,dt%7D%7B%5CGamma%5C!%5Cleft(%5Cfrac%7Bk%7D%7B2%7D%5Cright)%7D,%5Cquad%20z=%5Cfrac%7Bx-loc%7D%7Bscale%7D)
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
/// 0.4275932955291196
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

/// # sf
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
/// ![chi2.sf(x, df, loc, scale)](https://latex.codecogs.com/svg.image?S(x%5Cmid%20k,loc,scale)=1-F(x%5Cmid%20k,loc,scale)=%5Cfrac%7B%5Cint_%7Bz/2%7D%5E%7B%5Cinfty%7Dt%5E%7B%5Cfrac%7Bk%7D%7B2%7D-1%7De%5E%7B-t%7D%5C,dt%7D%7B%5CGamma%5C!%5Cleft(%5Cfrac%7Bk%7D%7B2%7D%5Cright)%7D,%5Cquad%20z=%5Cfrac%7Bx-loc%7D%7Bscale%7D)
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
/// 0.5724067044708795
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

/// # ppf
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
/// ![chi2.ppf(q, df, loc, scale)](https://latex.codecogs.com/svg.image?x=F%5E%7B-1%7D(q%5Cmid%20k,loc,scale)=loc+2%5C,scale%5C,P%5E%7B-1%7D%5C!%5Cleft(%5Cfrac%7Bk%7D%7B2%7D,q%5Cright))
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
/// 9.487729036781156
///
/// >>> chi2.ppf(0.5, 3, 1.0, 2.0)
/// 5.7319477687506835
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

/// # isf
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
/// ![chi2.isf(q, df, loc, scale)](https://latex.codecogs.com/svg.image?x=S%5E%7B-1%7D(q%5Cmid%20k,loc,scale)=loc+2%5C,scale%5C,Q%5E%7B-1%7D%5C!%5Cleft(%5Cfrac%7Bk%7D%7B2%7D,q%5Cright))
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
/// 9.487729036781158
///
/// >>> chi2.isf(1e-12, 3)
/// 58.91975568320215
///
/// >>> chi2.isf(0.5, 3, 1.0, 2.0)
/// 5.731947768750683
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

/// # median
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
/// ![chi2.median(df, loc, scale)](https://latex.codecogs.com/svg.image?m=loc+2%5C,scale%5C,P%5E%7B-1%7D%5C!%5Cleft(%5Cfrac%7Bk%7D%7B2%7D,%5Ctfrac%7B1%7D%7B2%7D%5Cright))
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
/// 3.356693980033321
///
/// >>> chi2.median(3.0, 1.0, 2.0)
/// 5.7319477687506835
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

/// # mean
/// Computes the mean of the chi-squared distribution, parameterized by degrees of freedom
/// (`df`), location (`loc`), and scale (`scale`).
///
/// The mean of the chi-squared distribution always exists for any `df > 0`.
///
/// ## Mathematical Definition
/// For a chi-squared distribution with `df` degrees of freedom (k), location `loc`, and scale
/// `scale`, the mean is:
///
/// ![chi2.mean(df, loc, scale)](https://latex.codecogs.com/svg.image?%5Cmathbb%7BE%7D%5BX%5D=loc+scale%5C,k)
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

/// # var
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
/// ![chi2.var(df, loc, scale)](https://latex.codecogs.com/svg.image?%5Csigma%5E2(X)=scale%5E2%5C,2k)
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

/// # std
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
/// ![chi2.std(df, loc, scale)](https://latex.codecogs.com/svg.image?%20%5Csigma(X)=scale%5C,%5Csqrt%7B2k%7D)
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

/// # interval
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
/// ![chi2.interval(confidence, df, loc, scale)](https://latex.codecogs.com/svg.image?%5BL,U%5D=%5Cleft%5BQ%5C!%5Cleft(%5Ctfrac%7B%5Calpha%7D%7B2%7D%5C,%5Cmiddle%7C%5C,k,loc,scale%5Cright),Q%5C!%5Cleft(1-%5Ctfrac%7B%5Calpha%7D%7B2%7D%5C,%5Cmiddle%7C%5C,k,loc,scale%5Cright)%5Cright%5D,%5Cquad%5Calpha=1-%5Ctext%7Bconfidence%7D)
///
/// Where `Q(q | k, loc, scale)` is the chi-squared quantile function (PPF).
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
/// (0.4844185570879301, 11.143286781877794)
///
/// >>> chi2.interval(0.99, 10.0, 2.0, 1.0)
/// (4.15585648130464, 27.18817957197117)
///
/// >>> chi2.interval(0.90, 3.0, 0.0, 2.0)
/// (0.7036926354985432, 15.629455806502355)
/// ```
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
