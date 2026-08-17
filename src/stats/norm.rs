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
use core::f64::{INFINITY, NEG_INFINITY, MIN_POSITIVE};
use polars::prelude::*;
use serde::Deserialize;
use rayon::prelude::*;
use fastrand::Rng;
use crate::constants::{CHUNK_SIZE, ONE_OVER_SQRT_2, ONE_OVER_SQRT_2PI, LN_SQRT_2PI};
use crate::utils::{vec_to_pyseries, splitmix64, two_sum, two_prod, ziggurat_normal};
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

    if size <= 0 {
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
    let z: f64 = if scale == INFINITY {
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
    let z: f64 = if scale == INFINITY {
        0.0
    } else {
        (x - loc) / scale
    };
    let t: f64 = z * ONE_OVER_SQRT_2;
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
    let t: f64 = z * ONE_OVER_SQRT_2;
    let result: f64 = if z < 0.0 {
        (-0.5_f64).mul_add(erfc(-t)?, 1.0)
    } else {
        0.5 * erfc(t)?
    };
    
    // Output(s)
    return Ok(result);
}

pub fn ppf(mut q: f64, loc: f64, scale: f64) -> PMFResult<f64> {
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
        result = NEG_INFINITY;
    }
    else if q == 1.0 {
        result = INFINITY;
    }
    else if scale == INFINITY {
        if q > 0.5 {
            result = INFINITY;
        } else {
            result = NEG_INFINITY;
        }
    }

    // Algorithm AS 241
    else {
        
        // Coefficients for q close to 0.5    
        const A: [f64; 8] = [
            3.3871328727963666080e+00,
            1.3314166789178437745e+02,
            1.9715909503065514427e+03,
            1.3731693765509461125e+04,
            4.5921953931549871457e+04,
            6.7265770927008700853e+04,
            3.3430575583588128105e+04,
            2.5090809287301226727e+03,
        ];

        const B: [f64; 8] = [
            1.0e+00,
            4.2313330701600911252e+01,
            6.8718700749205790830e+02,
            5.3941960214247511077e+03,
            2.1213794301586595867e+04,
            3.9307895800092710610e+04,
            2.8729085735721942674e+04,
            5.2264952788528545610e+03,
        ];

        // Coefficients for q not close to 0.0, 0.5 and 1.0
        const C: [f64; 8] = [
            1.42343711074968357734e+00,
            4.63033784615654529590e+00,
            5.76949722146069140550e+00,
            3.64784832476320460504e+00,
            1.27045825245236838258e+00,
            2.41780725177450611770e-01,
            2.27238449892691845833e-02,
            7.74545014278341407640e-04,
        ];

        const D: [f64; 8] = [
            1.0e+00,
            2.05319162663775882187e+00,
            1.67638483018380384940e+00,
            6.89767334985100004550e-01,
            1.48103976427480074590e-01,
            1.51986665636164571966e-02,
            5.47593808499534494600e-04,
            1.05075007164441684324e-09,
        ];

        // Coefficiens for q close to 0.0 or 1.0
        const E: [f64; 8] = [
            6.65790464350110377720e+00,
            5.46378491116411436990e+00,
            1.78482653991729133580e+00,
            2.96560571828504891230e-01,
            2.65321895265761230930e-02,
            1.24266094738807843860e-03,
            2.71155556874348757815e-05,
            2.01033439929228813265e-07,
        ];

        const F: [f64; 8] = [
            1.0e+00,
            5.99832206555887937690e-01,
            1.36929880922735805310e-01,
            1.48753612908506148525e-02,
            7.86869131145613259100e-04,
            1.84631831751005468180e-05,
            1.42151175831644588870e-07,
            2.04426310338993978564e-15,
        ];

        const CONST1: f64 = 0.180625e+00;
        const CONST2: f64 = 1.6e+00;
        const SPLIT1: f64 = 0.425e+00;
        const SPLIT2: f64 = 5.0e+00;

        // Algorithm
        let mut r: f64;
        let p: f64 = q;
        q -= 0.5;
        let z: f64 = if q.abs() <= SPLIT1 {
            // Central region
            let r: f64 = CONST1 - q * q;

            // Compensated Horner Scheme
            let mut chs_s: f64 = A[7];
            let mut chs_c: f64 = 0.0;
            for &coeff in &[A[6], A[5], A[4], A[3], A[2], A[1], A[0]] {
                let (p2, p_err) = two_prod(chs_s, r);
                let (s, s_err) = two_sum(p2, coeff);
                chs_s = s;
                let (c_prod, c_prod_err) = two_prod(chs_c, r);
                let (c_sum, c_sum_err) = two_sum(c_prod, p_err + s_err);
                chs_c = c_sum + (c_prod_err + c_sum_err);
            }
            let num: f64 = chs_s + chs_c;

            // Compensated Horner Scheme
            let mut chs_s: f64 = B[7];
            let mut chs_c: f64 = 0.0;
            for &coeff in &[B[6], B[5], B[4], B[3], B[2], B[1], B[0]] {
                let (p2, p_err) = two_prod(chs_s, r);
                let (s, s_err) = two_sum(p2, coeff);
                chs_s = s;
                let (c_prod, c_prod_err) = two_prod(chs_c, r);
                let (c_sum, c_sum_err) = two_sum(c_prod, p_err + s_err);
                chs_c = c_sum + (c_prod_err + c_sum_err);
            }
            let den: f64 = chs_s + chs_c;

            q * num / den

        } else {
            // Tail region
            r = if q < 0.0 {
                p.ln()
            } else {
                (-p).ln_1p()
            };
            r = (-r).sqrt();

            let result: f64 = if r <= SPLIT2 {
                r -= CONST2;

                // Compensated Horner Scheme
                let mut chs_s: f64 = C[7];
                let mut chs_c: f64 = 0.0;
                for &coeff in &[C[6], C[5], C[4], C[3], C[2], C[1], C[0]] {
                    let (p2, p_err) = two_prod(chs_s, r);
                    let (s, s_err) = two_sum(p2, coeff);
                    chs_s = s;
                    let (c_prod, c_prod_err) = two_prod(chs_c, r);
                    let (c_sum, c_sum_err) = two_sum(c_prod, p_err + s_err);
                    chs_c = c_sum + (c_prod_err + c_sum_err);
                }
                let num: f64 = chs_s + chs_c;

                // Compensated Horner Scheme
                let mut chs_s: f64 = D[7];
                let mut chs_c: f64 = 0.0;
                for &coeff in &[D[6], D[5], D[4], D[3], D[2], D[1], D[0]] {
                    let (p2, p_err) = two_prod(chs_s, r);
                    let (s, s_err) = two_sum(p2, coeff);
                    chs_s = s;
                    let (c_prod, c_prod_err) = two_prod(chs_c, r);
                    let (c_sum, c_sum_err) = two_sum(c_prod, p_err + s_err);
                    chs_c = c_sum + (c_prod_err + c_sum_err);
                }
                let den: f64 = chs_s + chs_c;

                num / den

            } else {
                r -= SPLIT2;

                // Compensated Horner Scheme
                let mut chs_s: f64 = E[7];
                let mut chs_c: f64 = 0.0;
                for &coeff in &[E[6], E[5], E[4], E[3], E[2], E[1], E[0]] {
                    let (p2, p_err) = two_prod(chs_s, r);
                    let (s, s_err) = two_sum(p2, coeff);
                    chs_s = s;
                    let (c_prod, c_prod_err) = two_prod(chs_c, r);
                    let (c_sum, c_sum_err) = two_sum(c_prod, p_err + s_err);
                    chs_c = c_sum + (c_prod_err + c_sum_err);
                }
                let num: f64 = chs_s + chs_c;

                // Compensated Horner Scheme
                let mut chs_s: f64 = F[7];
                let mut chs_c: f64 = 0.0;
                for &coeff in &[F[6], F[5], F[4], F[3], F[2], F[1], F[0]] {
                    let (p2, p_err) = two_prod(chs_s, r);
                    let (s, s_err) = two_sum(p2, coeff);
                    chs_s = s;
                    let (c_prod, c_prod_err) = two_prod(chs_c, r);
                    let (c_sum, c_sum_err) = two_sum(c_prod, p_err + s_err);
                    chs_c = c_sum + (c_prod_err + c_sum_err);
                }
                let den: f64 = chs_s + chs_c;

                num / den
            };

            let x: f64 = if q < 0.0 {
                -result
            } else {
                result
            };

            // Halley refinement
            let d: f64 = ONE_OVER_SQRT_2PI * (-0.5 * x * x).exp();
            if d >= MIN_POSITIVE && x.is_finite() {
                let g: f64 = if q < 0.0 {
                    0.5 * erfc(-x * ONE_OVER_SQRT_2)? - p
                } else {
                    (1.0 - p) - 0.5 * erfc(x * ONE_OVER_SQRT_2)?
                };
                let u: f64 = g / d;
                u.mul_add(-1.0 / (0.5f64.mul_add(x * u, 1.0)), x)  // x - u/(1 + x·u/2), Halley since φ'= -xφ
            } else {
                x
            }
        };
        result = z.mul_add(scale, loc);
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
        INFINITY
    }
    else if q == 1.0 {
        NEG_INFINITY
    }
    else if scale == INFINITY {
        if q < 0.5 {
            INFINITY
        } else {
            NEG_INFINITY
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
/// # rvs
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
/// ## References
/// * [Normal Distribution](https://en.wikipedia.org/wiki/Normal_distribution)
/// * [Ziggurat Algorithm](https://en.wikipedia.org/wiki/Ziggurat_algorithm)
/// * [The Ziggurat Method for Generating Random Variables](https://doi.org/10.18637/jss.v005.i08)
/// * [A modified ziggurat algorithm for generating exponentially- and normally-distributed pseudorandom numbers](https://doi.org/10.48550/arXiv.1403.6870)
/// * [Python implementation of the modified Ziggurat algorithm](https://pypi.org/project/fast_prng/)
/// * [Python implementation - Licence](https://opensource.org/license/MIT)
#[pyfunction(name = "rvs")]
#[pyo3(signature = (loc = 0.0, scale = 1.0, size = 1, random_state = None))]
pub fn rvs_py(py: Python<'_>, loc: f64, scale: f64, size: usize, random_state: Option<u64>) -> PMFResult<PySeries> {
    let result: Vec<f64> = rvs_detach(py, size, || rvs(loc, scale, size, random_state))?;
    return Ok(vec_to_pyseries("norm", result));
}

/// # pdf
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
/// ![norm.pdf(x, loc, scale)](https://latex.codecogs.com/svg.image?f%28x%7C%5Cmu%2C%5Csigma%29%3D%5Cfrac%7B1%7D%7B%5Csigma%5Csqrt%7B2%5Cpi%7D%7D%5Cexp%5Cleft%28-%5Cfrac%7B1%7D%7B2%7D%5Cleft%28%5Cfrac%7Bx-%5Cmu%7D%7B%5Csigma%7D%5Cright%29%5E2%5Cright%29)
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

/// # cdf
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
/// ![norm.cdf(x, loc, scale)](https://latex.codecogs.com/svg.image?F%28x%7C%5Cmu%2C%5Csigma%29%3D%5Cfrac%7B1%7D%7B2%7D%5Ctext%7Berfc%7D%5Cleft%28-%5Cfrac%7Bx-%5Cmu%7D%7B%5Csigma%5Csqrt%7B2%7D%7D%5Cright%29)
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

/// # sf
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
/// ![norm.sf(x, loc, scale)](https://latex.codecogs.com/svg.image?S%28x%7C%5Cmu%2C%5Csigma%29%3D%5Cfrac%7B1%7D%7B2%7D%5Ctext%7Berfc%7D%5Cleft%28%5Cfrac%7Bx-%5Cmu%7D%7B%5Csigma%5Csqrt%7B2%7D%7D%5Cright%29)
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

/// # ppf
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
/// ![norm.ppf(q, loc, scale)](https://latex.codecogs.com/svg.image?F%5E%7B-1%7D%28q%7C%5Cmu%2C%5Csigma%29%3D%5Cinf%5C%7Bk%5Cin%5Cmathbb%7BR%7D%3AP%28X%5Cleq%20k%29%5Cgeq%20q%5C%7D)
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
/// * [Fortran90 - Licence](https://opensource.org/license/MIT)
/// * [Horner's method](https://en.wikipedia.org/wiki/Horner%27s_method)
/// * [Compensated Horner Scheme](https://doi.org/10.4230/DagSemProc.05391.3)
/// * [Halley's method](https://en.wikipedia.org/wiki/Halley%27s_method)
#[pyfunction(name = "ppf")]
#[pyo3(signature = (q, loc = Arg::Scalar(0.0), scale = Arg::Scalar(1.0)))]
#[pyo3(text_signature = "(q, loc=0.0, scale=1.0)")]
pub fn ppf_py(py: Python<'_>, q: Arg<f64>, loc: Arg<f64>, scale: Arg<f64>) -> PyResult<Py<PyAny>> {
    broadcast3(py, q, loc, scale, ppf)
}

/// # isf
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
/// ![norm.isf(q, loc, scale)](https://latex.codecogs.com/svg.image?%20S%5E%7B-1%7D(q%7C%5Cmu,%5Csigma)=%5Cmu-%5Csigma%5C,%5CPhi%5E%7B-1%7D(q)=%5Cmu&plus;%5Csigma%5C,%5CPhi%5E%7B-1%7D(1-q))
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

/// # median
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
/// ![norm.median(loc, scale)](https://latex.codecogs.com/svg.image?m%3D%5Cmu)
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

/// # mean
/// Computes the mean of the normal (Gaussian) distribution,
/// parameterized by location (`loc`) and scale (`scale`).
///
/// The mean of a normal distribution is equal to its location (`loc`) parameter.
///
/// ## Mathematical Definition
/// For a normal distribution with mean `loc` and standard deviation `scale`,
/// the mean is:
///
/// ![norm.mean(loc, scale)](https://latex.codecogs.com/svg.image?%5Cmathbb%7BE%7D%5BX%5D%3D%5Cmu)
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

/// # var
/// Computes the variance of the normal (Gaussian) distribution,
/// parameterized by location (`loc`) and scale (`scale`).
///
/// The variance of a normal distribution is equal to the square of its scale (`scale`) parameter.
///
/// ## Mathematical Definition
/// For a normal distribution with mean `loc` and standard deviation `scale`,
/// the variance is:
///
/// ![norm.var(loc, scale)](https://latex.codecogs.com/svg.image?%5Csigma%5E2%28X%29%20%3D%20%5Csigma%5E2)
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

/// # std
/// Computes the standard deviation of the normal (Gaussian) distribution,
/// parameterized by location (`loc`) and scale (`scale`).
///
/// The standard deviation of a normal distribution is equal to its scale (`scale`) parameter.
///
/// ## Mathematical Definition
/// For a normal distribution with mean `loc` and standard deviation `scale`,
/// the standard deviation is:
///
/// ![norm.std(loc, scale)](https://latex.codecogs.com/svg.image?%5Csigma%28X%29%20%3D%20%5Csigma)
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

/// # interval
/// Computes the confidence interval of the normal (Gaussian) distribution,
/// parameterized by location (`loc`) and scale (`scale`).
///
/// ## Mathematical Definition
/// For a normal distribution with mean `loc` and standard deviation `scale`, the central
/// confidence interval at confidence level `confidence` is:
///
/// ![normal.interval(confidence, loc, scale)](https://latex.codecogs.com/svg.image?%5BL%2CU%5D%3D%5Cleft%5B%5Ctext%7BQ%7D%5Cleft%28%5Cfrac%7B%5Calpha%7D%7B2%7D%2Cloc%2Cscale%5Cright%29%2C%5Ctext%7BQ%7D%5Cleft%281-%5Cfrac%7B%5Calpha%7D%7B2%7D%2Cloc%2Cscale%5Cright%29%5Cright%5D%2C%5Cquad%5Calpha%3D1-%5Ctext%7Bconfidence%7D)
///
/// Where `Q(q, loc, scale)` is the normal distribution quantile function (PPF).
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
