//-----------------------------------------------------------------------------#
// ---- CRATES (PYTHON)
//-----------------------------------------------------------------------------#
use pyo3::prelude::*;
use pyo3_polars::PySeries;
use pyo3_polars::derive::polars_expr;
use crate::pyerr::{PMFError, PMFResult};
use crate::utils::{
    Arg, rvs_detach, broadcast4, broadcast4_series, broadcast5, broadcast5_pair, broadcast5_series
};

//-----------------------------------------------------------------------------#
// ---- CRATES (RUST)
//-----------------------------------------------------------------------------#
use polars::prelude::*;
use serde::Deserialize;
use rayon::prelude::*;
use fastrand::Rng;
use crate::constants::CHUNK_SIZE;
use crate::special::{lbeta::lbeta_dd, betainc::betainc, betaincc::betaincc, betaincinv::betaincinv, betainccinv::betainccinv};
use crate::utils::{vec_to_pyseries, splitmix64, marsaglia_tsang_gamma, two_sum, dd_add, dd_sub, dd_mul, dd_ln};

//-----------------------------------------------------------------------------#
// ---- BETA DISTRIBUTION
//-----------------------------------------------------------------------------#

// RUST
//-----------------------------------------------------------------------------#
/// `ln G` for one standard Gamma(`a`, 1) variate.
///
/// The beta sampler needs the *ratio* of two gamma variates, and for a shape well below
/// 1 the variate itself underflows to exactly 0 - the boosted form is
/// `marsaglia_tsang_gamma(a + 1) * U^(1/a)`, and `U^(1/a)` is subnormal long before `a`
/// reaches its smallest legal value. Two zeros make the ratio `0/0`. Working in logs
/// removes the underflow entirely: the exponent is a plain `f64` product, and the ratio
/// is recovered by a logistic, which is total on the whole real line.
///
/// The draws are taken in the same order, from the same generator, as the linear form
/// would take them, so the underlying stream is unchanged.
pub fn ln_gamma_std(a: f64, rng: &mut Rng) -> f64 {
    if a == 1.0 {
        // Gamma(1, 1) is Exp(1): G = -ln U, so ln G = ln(-ln U).
        (-rng.f64().max(f64::MIN_POSITIVE).ln()).ln()
    } else if a < 1.0 {
        // Boost: G_a = G_{a+1} * U^(1/a)  =>  ln G_a = ln G_{a+1} + (ln U)/a
        let boosted: f64 = marsaglia_tsang_gamma(a + 1.0, rng);
        let u: f64 = rng.f64().max(f64::MIN_POSITIVE);
        boosted.ln() + u.ln() / a
    } else {
        marsaglia_tsang_gamma(a, rng).ln()
    }
}

pub fn rvs(a: f64, b: f64, loc: f64, scale: f64, size: usize, random_state: Option<u64>) -> PMFResult<Vec<f64>> {
    // Input(s)
    if a <= 0.0 || !(a.is_finite()) {
        return Err(PMFError::value("Parameter 'a' must be > 0 and finite."));
    }

    if b <= 0.0 || !(b.is_finite()) {
        return Err(PMFError::value("Parameter 'b' must be > 0 and finite."));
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
        result = vec![0.0_f64; size];
        result
            .par_chunks_mut(CHUNK_SIZE)
            .enumerate()
            .for_each(|(chunk_idx, chunk)| {
                let seed: u64 = splitmix64(base_seed.wrapping_add(chunk_idx as u64));
                let mut rng: Rng = Rng::with_seed(seed);
                for val in chunk.iter_mut() {
                    *val = {
                        // X = G1 / (G1 + G2), with G1 ~ Gamma(a, 1) and G2 ~ Gamma(b, 1).
                        // In logs the ratio is a logistic of the difference, which is
                        // defined for every pair of exponents - including the ones whose
                        // linear variates would both have underflowed to 0.
                        //
                        // Branch on the sign so the exponential is never taken of a
                        // positive argument: `1/(1 + exp(l2 - l1))` overflows at a
                        // difference of 709.78 and clamps the whole subnormal band to a
                        // hard 0 (24% of the draws at a = 0.002, b = 1). `e/(1 + e)` with
                        // e = exp(l1 - l2) <= 1 reaches down to the smallest subnormal.
                        let l1: f64 = ln_gamma_std(a, &mut rng);
                        let l2: f64 = ln_gamma_std(b, &mut rng);
                        let d:  f64 = l1 - l2;
                        let z:  f64 = if d >= 0.0 {
                            1.0 / (1.0 + (-d).exp())
                        } else {
                            let e: f64 = d.exp();
                            e / (1.0 + e)
                        };
                        z.mul_add(scale, loc)
                    }
                }
            });
    }

    // Output(s)
    return Ok(result);
}

/// One beta draw, keyed by `index` rather than by position in a stream.
///
/// The value depends only on this row's own `(a, b, loc, scale, base_seed, index)`, so it
/// survives however Polars splits, reorders or slices the column - and it does split:
/// under the streaming engine an elementwise plugin is called once per morsel, out of
/// order. `splitmix64` is a bijection, so distinct indices give distinct, decorrelated
/// seeds.
///
/// The two gamma variates are drawn from the *same* generator, in the same order as
/// `rvs`, so the sampler itself is untouched - only the seeding differs. This is
/// deliberately *not* the seeding `rvs` uses, which walks one sequential stream per
/// `CHUNK_SIZE` chunk; the j-th variate of such a stream is unreachable without drawing
/// the j-1 before it, and the stream is only well defined when `a`, `b`, `loc` and
/// `scale` are constant down the whole column - which the expression form does not
/// require. Seed reproducibility therefore holds *within* each form, never across them.
fn rvs_at(a: f64, b: f64, loc: f64, scale: f64, base_seed: u64, index: u64) -> PMFResult<f64> {
    // Input(s)
    if a <= 0.0 || !(a.is_finite()) {
        return Err(PMFError::value("Parameter 'a' must be > 0 and finite."));
    }

    if b <= 0.0 || !(b.is_finite()) {
        return Err(PMFError::value("Parameter 'b' must be > 0 and finite."));
    }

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

    // X = G1 / (G1 + G2), with G1 ~ Gamma(a, 1) and G2 ~ Gamma(b, 1).
    // In logs the ratio is a logistic of the difference, which is
    // defined for every pair of exponents - including the ones whose
    // linear variates would both have underflowed to 0.
    //
    // Branch on the sign so the exponential is never taken of a
    // positive argument: `1/(1 + exp(l2 - l1))` overflows at a
    // difference of 709.78 and clamps the whole subnormal band to a
    // hard 0 (24% of the draws at a = 0.002, b = 1). `e/(1 + e)` with
    // e = exp(l1 - l2) <= 1 reaches down to the smallest subnormal.
    let l1: f64 = ln_gamma_std(a, &mut rng);
    let l2: f64 = ln_gamma_std(b, &mut rng);
    let d:  f64 = l1 - l2;
    let z:  f64 = if d >= 0.0 {
        1.0 / (1.0 + (-d).exp())
    } else {
        let e: f64 = d.exp();
        e / (1.0 + e)
    };
    let result: f64 = z.mul_add(scale, loc);

    // Output(s)
    return Ok(result);
}

pub fn pdf(x: f64, a: f64, b: f64, loc: f64, scale: f64) -> PMFResult<f64> {
    // Input(s)
    if !(x.is_finite()) {
        return Err(PMFError::value("Parameter 'x' must be a finite value."));
    }

    if a <= 0.0 || !(a.is_finite()) {
        return Err(PMFError::value("Parameter 'a' must be > 0 and finite."));
    }

    if b <= 0.0 || !(b.is_finite()) {
        return Err(PMFError::value("Parameter 'b' must be > 0 and finite."));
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
        // One standardised variable, with the complement recovered from it rather than
        // re-derived from the upper endpoint as `((loc + scale) - x) / scale`: that rounds
        // `loc + scale` at the magnitude of the endpoint and then cancels down to
        // `scale·(1 - z)`, so the absolute error is amplified by `1 / (scale·(1 - z))` -
        // 8.6e-14 relative on unlucky loc/scale pairs.
        //
        // The complement is never formed as a single f64 at all. The interior branch takes
        // it as `two_sum(1.0, -z)`, an error-free transformation, so the pair it returns is
        // the true `1 - z` to the last bit and not even the half ulp of 1 that `1.0 - z`
        // carries for z < 0.5 enters. The boundary tests below only need the sign and the
        // endpoints, which `z` alone decides.
        let z: f64 = (x - loc) / scale;

        // Outside the support: f(x) = 0 for x < loc and for x > loc + scale
        if z < 0.0 || z > 1.0 {
            0.0
        }

        // Lower boundary z = 0 (ln z is singular, handle in closed form)
        //   f(z) ∝ z^(a - 1)  ⇒  +∞ for a < 1, b/scale for a = 1 (B(1, b) = 1/b), 0 for a > 1
        else if z == 0.0 {
            if a < 1.0 {
                f64::INFINITY
            } else if a == 1.0 {
                b / scale
            } else {
                0.0
            }
        }

        // Upper boundary z = 1, the same argument on the mirrored shape
        //   f(z) ∝ (1 - z)^(b - 1)  ⇒  +∞ for b < 1, a/scale for b = 1, 0 for b > 1
        else if z == 1.0 {
            if b < 1.0 {
                f64::INFINITY
            } else if b == 1.0 {
                a / scale
            } else {
                0.0
            }
        }

        // Interior 0 < z < 1.
        else {
            //   ln f(z) = (a - 1)·ln z + (b - 1)·ln(1 - z) - ln B(a, b)
            //
            // Assembled as an unevaluated pair and exponentiated as `exp(hi)·(1 + lo)`, for
            // the reason `chi2::pdf`, `gamma::pdf` and `f::pdf` do the same: `exp` turns an
            // *absolute* error in the exponent into a *relative* error in the density, so an
            // exponent squeezed into one f64 caps the density at |ln f|·eps - 1.1e-13 at
            // a = 50, b = 30, z = 1e-6, where |ln f| = 624.
            //
            // The pair retires the Loader/saddle-point branch this function used to carry,
            // on two counts. It absorbs the O(a + b)·eps cancellation that branch existed to
            // dodge - at a = b = 1e4 the two shape terms are 8.0e3 and 6.0e3 against a result
            // of 95, which 106 bits of exponent take at 1.4e-28 - and it removes an error the
            // branch introduced on its own account: `cloader_bd0` is handed `n·z`, and
            // d(bd0)/d(mu) = 1 - x/mu amplifies that argument's rounding, which at a = b = 1e4,
            // z = 0.45 is 2e-13 - an order of magnitude past the 1.1e-14 the exponent's own
            // representation would have cost. Measured there: 1.25e-13 now, 7.5e-17 with the
            // pair. Nothing downstream of `cloader_bd0` could have reached that term, because
            // the helper returns a single f64.
            //
            // `two_sum(1.0, -z)` is an error-free transformation, so the pair it returns is
            // the true `1 - z` to the last bit - in *both* regimes, which is why no branch on
            // z is needed here and `f::pdf`, whose two variables come from separate divisions,
            // needs `log_pair_dd`. It is strictly better than the `(-z).ln_1p()` it replaces,
            // which was itself chosen over `w.ln()` because `w` carries half an ulp of 1 for
            // z < 0.5; neither spelling's compromise survives.
            //
            // The shape coefficients go through `two_sum` for the reason `lgamma_dd` forms
            // its factors that way: `a - 1.0` rounds once `a` passes 2^53, and below that the
            // residual is exactly 0, so the guard costs nothing where it is not needed.
            let ln_z: (f64, f64) = dd_ln((z, 0.0));
            let ln_w: (f64, f64) = dd_ln(two_sum(1.0, -z));

            let mut lf: (f64, f64) = dd_add(
                dd_mul(two_sum(a, -1.0), ln_z),
                dd_mul(two_sum(b, -1.0), ln_w),
            );
            lf = dd_sub(lf, lbeta_dd(a, b));

            let (hi, lo): (f64, f64) = lf;
            let e: f64 = hi.exp();

            // Safeguard: the true density underflows the smallest representable positive
            // f64, or overflows it. Folding `scale` into the exponent costs a rounding of
            // `ln scale`, so it is only paid where the alternative is a flat 0 or infinity.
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

pub fn cdf(x: f64, a: f64, b: f64, loc: f64, scale: f64) -> PMFResult<f64> {
    // Input(s)
    if !(x.is_finite()) {
        return Err(PMFError::value("Parameter 'x' must be a finite value."));
    }

    if a <= 0.0 || !(a.is_finite()) {
        return Err(PMFError::value("Parameter 'a' must be > 0 and finite."));
    }

    if b <= 0.0 || !(b.is_finite()) {
        return Err(PMFError::value("Parameter 'b' must be > 0 and finite."));
    }

    if !(loc.is_finite()) {
        return Err(PMFError::value("Parameter 'loc' must be a finite value."));
    }

    if scale <= 0.0 || scale.is_nan() {
        return Err(PMFError::value("Parameter 'scale' must be > 0 and not missing."));
    }

    // Engine
    let z: f64 = (x - loc) / scale; // Standardised variable (scale == ∞ ⇒ z = 0)

    //   F(x) = I_z(a, b)  (regularised incomplete beta)
    let result: f64 = if z <= 0.0 {
        0.0
    } else if z >= 1.0 {
        1.0
    } else {
        betainc(a, b, z, true)?
    };

    // Output(s)
    return Ok(result);
}

pub fn sf(x: f64, a: f64, b: f64, loc: f64, scale: f64) -> PMFResult<f64> {
    // Input(s)
    if !(x.is_finite()) {
        return Err(PMFError::value("Parameter 'x' must be a finite value."));
    }

    if a <= 0.0 || !(a.is_finite()) {
        return Err(PMFError::value("Parameter 'a' must be > 0 and finite."));
    }

    if b <= 0.0 || !(b.is_finite()) {
        return Err(PMFError::value("Parameter 'b' must be > 0 and finite."));
    }

    if !(loc.is_finite()) {
        return Err(PMFError::value("Parameter 'loc' must be a finite value."));
    }

    if scale <= 0.0 || scale.is_nan() {
        return Err(PMFError::value("Parameter 'scale' must be > 0 and not missing."));
    }

    // Engine
    let z: f64 = (x - loc) / scale; // Standardised variable (scale == ∞ ⇒ z = 0)

    //   S(x) = 1 - I_z(a, b) = I_{1-z}(b, a), which `betaincc` evaluates through the
    //   symmetry identity, so the complement is never formed in f64 and the upper tail
    //   keeps full relative precision.
    let result: f64 = if z <= 0.0 {
        1.0
    } else if z >= 1.0 {
        0.0
    } else {
        betaincc(a, b, z, true)?
    };

    // Output(s)
    return Ok(result);
}

pub fn ppf(q: f64, a: f64, b: f64, loc: f64, scale: f64) -> PMFResult<f64> {
    // Input(s)
    if !(q >= 0.0 && q <= 1.0) {
        return Err(PMFError::value("Parameter 'q' must be within the interval [0; 1]."));
    }

    if a <= 0.0 || !(a.is_finite()) {
        return Err(PMFError::value("Parameter 'a' must be > 0 and finite."));
    }

    if b <= 0.0 || !(b.is_finite()) {
        return Err(PMFError::value("Parameter 'b' must be > 0 and finite."));
    }

    if !(loc.is_finite()) {
        return Err(PMFError::value("Parameter 'loc' must be a finite value."));
    }

    if scale <= 0.0 || scale.is_nan() {
        return Err(PMFError::value("Parameter 'scale' must be > 0 and not missing."));
    }

    // Engine
    //   F(x) = I_z(a, b) = q  ⇒  z = I⁻¹_q(a, b)  ⇒  x = loc + scale·I⁻¹_q(a, b)
    //   `betaincinv` already returns exactly 0 for q = 0 and exactly 1 for q = 1, so both
    //   ends of the support fall out of the general branch; only `loc` is special-cased,
    //   to keep it exact when `scale` is infinite.
    let result: f64 = if q == 0.0 {
        loc            // Lower boundary of the support [loc, loc + scale]
    } else if scale == f64::INFINITY {
        f64::INFINITY
    } else {
        scale.mul_add(betaincinv(a, b, q)?, loc)
    };

    // Output(s)
    return Ok(result);
}

pub fn isf(q: f64, a: f64, b: f64, loc: f64, scale: f64) -> PMFResult<f64> {
    // Input(s)
    if !(q >= 0.0 && q <= 1.0) {
        return Err(PMFError::value("Parameter 'q' must be within the interval [0; 1]."));
    }

    if a <= 0.0 || !(a.is_finite()) {
        return Err(PMFError::value("Parameter 'a' must be > 0 and finite."));
    }

    if b <= 0.0 || !(b.is_finite()) {
        return Err(PMFError::value("Parameter 'b' must be > 0 and finite."));
    }

    if !(loc.is_finite()) {
        return Err(PMFError::value("Parameter 'loc' must be a finite value."));
    }

    if scale <= 0.0 || scale.is_nan() {
        return Err(PMFError::value("Parameter 'scale' must be > 0 and not missing."));
    }

    // Engine
    //   S(x) = 1 - I_z(a, b) = q  ⇒  z = (Iᶜ)⁻¹_q(a, b)  ⇒  x = loc + scale·(Iᶜ)⁻¹_q(a, b)
    //   The upper-tail probability q is fed straight into the inverse complemented
    //   incomplete beta, so no (1 − q) is ever formed and deep upper-tail quantiles keep
    //   full precision.
    let result: f64 = if q == 1.0 {
        loc            // Lower boundary of the support [loc, loc + scale]: S(loc) = 1
    } else if scale == f64::INFINITY {
        f64::INFINITY
    } else {
        scale.mul_add(betainccinv(a, b, q)?, loc)
    };

    // Output(s)
    return Ok(result);
}

pub fn median(a: f64, b: f64, loc: f64, scale: f64) -> PMFResult<f64> {
    // Input(s)
    if a <= 0.0 || !(a.is_finite()) {
        return Err(PMFError::value("Parameter 'a' must be > 0 and finite."));
    }

    if b <= 0.0 || !(b.is_finite()) {
        return Err(PMFError::value("Parameter 'b' must be > 0 and finite."));
    }

    if !(loc.is_finite()) {
        return Err(PMFError::value("Parameter 'loc' must be a finite value."));
    }

    if scale <= 0.0 || scale.is_nan() {
        return Err(PMFError::value("Parameter 'scale' must be > 0 and not missing."));
    }

    // Engine
    let result: f64 = ppf(0.5, a, b, loc, scale)?;

    // Output(s)
    return Ok(result);
}

pub fn mean(a: f64, b: f64, loc: f64, scale: f64) -> PMFResult<f64> {
    // Input(s)
    if a <= 0.0 || !(a.is_finite()) {
        return Err(PMFError::value("Parameter 'a' must be > 0 and finite."));
    }

    if b <= 0.0 || !(b.is_finite()) {
        return Err(PMFError::value("Parameter 'b' must be > 0 and finite."));
    }

    if !(loc.is_finite()) {
        return Err(PMFError::value("Parameter 'loc' must be a finite value."));
    }

    if scale <= 0.0 || scale.is_nan() {
        return Err(PMFError::value("Parameter 'scale' must be > 0 and not missing."));
    }

    // Engine
    //   E[X] = loc + scale·a/(a + b)  (the standard beta has mean a/(a + b))
    let result: f64 = (a / (a + b)).mul_add(scale, loc);

    // Output(s)
    return Ok(result);
}

pub fn var(a: f64, b: f64, _loc: f64, scale: f64) -> PMFResult<f64> {
    // Input(s)
    if a <= 0.0 || !(a.is_finite()) {
        return Err(PMFError::value("Parameter 'a' must be > 0 and finite."));
    }

    if b <= 0.0 || !(b.is_finite()) {
        return Err(PMFError::value("Parameter 'b' must be > 0 and finite."));
    }

    if scale <= 0.0 || scale.is_nan() {
        return Err(PMFError::value("Parameter 'scale' must be > 0 and not missing."));
    }

    // Engine
    //   σ² = scale²·ab/((a + b)²(a + b + 1)), grouped as (a/s)(b/s)/(s + 1) so that the
    //   product a·b never overflows for large shapes.
    let s: f64 = a + b;
    let result: f64 = (((a / s) * (b / s)) / (s + 1.0)) * scale * scale;

    // Output(s)
    return Ok(result);
}

pub fn std(a: f64, b: f64, _loc: f64, scale: f64) -> PMFResult<f64> {
    // Input(s)
    if a <= 0.0 || !(a.is_finite()) {
        return Err(PMFError::value("Parameter 'a' must be > 0 and finite."));
    }

    if b <= 0.0 || !(b.is_finite()) {
        return Err(PMFError::value("Parameter 'b' must be > 0 and finite."));
    }

    if scale <= 0.0 || scale.is_nan() {
        return Err(PMFError::value("Parameter 'scale' must be > 0 and not missing."));
    }

    // Engine
    let s: f64 = a + b;
    let result: f64 = scale * ((((a / s) * (b / s)) / (s + 1.0)).sqrt());

    // Output(s)
    return Ok(result);
}

pub fn interval(confidence: f64, a: f64, b: f64, loc: f64, scale: f64) -> PMFResult<(f64, f64)> {
    // Input(s)
    if confidence < 0.0 || confidence > 1.0 || !(confidence.is_finite()) {
        return Err(PMFError::value("Parameter 'confidence' must be within the interval [0; 1]."));
    }

    if a <= 0.0 || !(a.is_finite()) {
        return Err(PMFError::value("Parameter 'a' must be > 0 and finite."));
    }

    if b <= 0.0 || !(b.is_finite()) {
        return Err(PMFError::value("Parameter 'b' must be > 0 and finite."));
    }

    if !(loc.is_finite()) {
        return Err(PMFError::value("Parameter 'loc' must be a finite value."));
    }

    if scale <= 0.0 || scale.is_nan() {
        return Err(PMFError::value("Parameter 'scale' must be > 0 and not missing."));
    }

    // Engine
    let lower_q: f64 = (1.0 - confidence) / 2.0;
    let lower: f64 = ppf(lower_q, a, b, loc, scale)?;
    let upper: f64 = isf(lower_q, a, b, loc, scale)?;
    let result: (f64, f64) = (lower, upper);

    // Output(s)
    return Ok(result);
}

// PYTHON
//-----------------------------------------------------------------------------#
/// # Random Variates [rvs]
/// Generates random variates from the beta distribution with shape parameters `a` and
/// `b`, shifted by `loc` and scaled by `scale`.
///
/// The beta distribution is a continuous probability distribution supported on the
/// bounded interval `[loc, loc + scale]`. It is the conjugate prior of the Bernoulli,
/// binomial and geometric likelihoods, and is the standard model for a quantity that is
/// itself a proportion.
///
/// Sampling uses the gamma ratio `X = G1/(G1 + G2)` with `G1 ~ Gamma(a, 1)` and
/// `G2 ~ Gamma(b, 1)`, drawn by the Marsaglia-Tsang algorithm. This is exact for every
/// real `a, b > 0`. The ratio is formed in log space, because for a shape well below 1
/// both gamma variates underflow to 0 and the linear ratio would be `0/0`.
///
/// ## Arguments
/// * `a` — First shape parameter of the distribution.
/// * `b` — Second shape parameter of the distribution.
/// * `loc` — Location parameter of the distribution (default: 0).
/// * `scale` — Scale parameter of the distribution (default: 1).
/// * `size` — Number of random variates to generate (default: 1).
/// * `random_state` — Seed for reproducible sampling (default: None).
///
/// ## Returns
/// A Polars Series of length `size` containing independent beta random variates with
/// shape parameters `a` and `b`, shifted by `loc` and scaled by `scale`. If `scale` is 0,
/// the output is a Polars Series of `loc` values.
///
/// ## Examples
/// ```
/// >>> from rustylab.stats import beta
///
/// >>> beta.rvs(2, 3, 0, 1, 5, 123).to_list()
/// [0.5840325367620999,
/// 0.1757645166056008,
/// 0.4696766701180283,
/// 0.08247156062791616,
/// 0.7338493965590681]
///
/// >>> beta.rvs(0.5, 0.5, random_state = 123).to_list()
/// [0.9378493373220834]
///
/// >>> beta.rvs(2, 5, 1, 2, random_state = 123).to_list()
/// [1.9329099294702767]
/// ```
///
/// ## Polars
/// Unlike every other function in this module, `a`, `b`, `loc` and `scale` are scalars
/// here: `size` already says how many variates to draw, so a Series-valued parameter
/// would be a second, conflicting way to spell the same thing. To draw one variate per
/// row of a frame - each with that row's own `a`, `b`, `loc` and `scale` - use the
/// expression form, where the frame supplies the length:
///
/// ```python
/// >>> import polars as pl
/// >>> from rustylab import expr
/// >>> (pl.LazyFrame({"a": [1, 2, 3, 10], "b": [1, 5, 2, 2]})
/// ...     .with_columns(draw = expr.stats.beta.rvs("a", "b", random_state = 123))
/// ...     .collect())
/// ```
///
/// `beta.rvs` and `expr.stats.beta.rvs` do **not** produce the same values for the same
/// `random_state`, and cannot be made to. The function `beta.rvs` walks one sequential
/// stream per `CHUNK_SIZE` chunk, so the j-th variate is unreachable without first
/// drawing and discarding the `j % CHUNK_SIZE` before it; the expression keys each draw
/// off the row index instead, so that the result survives however Polars splits, reorders
/// or slices the column. Seed reproducibility holds *within* each form, never across them.
///
/// Inside `group_by(...).agg(...)` or `.over(...)` the row index restarts at 0 for each group, so every group silently receives the same draws — with or without a `random_state`. Pass a global identifier through the expression's `index` argument, for instance a column added by `with_row_index()` before grouping, to avoid it.
///
/// ```python
/// import polars as pl
/// from rustylab import expr
/// df = pl.DataFrame({"site": ["A"]*4 + ["B"]*4, "a": [2]*8, "b": [5]*8})
/// df.with_columns(draw = expr.stats.beta.rvs("a", "b", random_state=404).over("site"))
/// ```
///
/// ```
/// ┌──────┬─────┬─────┬──────────┐
/// │ site ┆  a  ┆  b  ┆ draw     │
/// ╞══════╪═════╪═════╪══════════╡
/// │ A    ┆  2  ┆  5  ┆ 0.220736 │
/// │ A    ┆  2  ┆  5  ┆ 0.287604 │
/// │ A    ┆  2  ┆  5  ┆ 0.115786 │
/// │ A    ┆  2  ┆  5  ┆ 0.349569 │
/// │ B    ┆  2  ┆  5  ┆ 0.220736 │  ← site B is a carbon copy of site A
/// │ B    ┆  2  ┆  5  ┆ 0.287604 │
/// │ B    ┆  2  ┆  5  ┆ 0.115786 │
/// │ B    ┆  2  ┆  5  ┆ 0.349569 │
/// └──────┴─────┴─────┴──────────┘
/// ```
///
/// `group_by().agg()` does the same thing — `A` and `B` both receive `[0.220736, 0.287604, 0.115786, 0.349569]`.
/// Two sites you meant to simulate independently are perfectly correlated, and nothing
/// errors.
///
/// In order to fix this, add a global row index before grouping and pass it as `index`:
///
/// ```python
/// df.with_row_index("row").with_columns(
///     draw = expr.stats.beta.rvs("a", "b", random_state=404, index="row").over("site")
/// )
/// ```
///
/// ```
/// ┌─────┬──────┬─────┬─────┬──────────┐
/// │ row ┆ site ┆  a  ┆  b  ┆ draw     │
/// ╞═════╪══════╪═════╪═════╪══════════╡
/// │ 0   ┆ A    ┆  2  ┆  5  ┆ 0.220736 │
/// │ 1   ┆ A    ┆  2  ┆  5  ┆ 0.287604 │
/// │ 2   ┆ A    ┆  2  ┆  5  ┆ 0.115786 │
/// │ 3   ┆ A    ┆  2  ┆  5  ┆ 0.349569 │
/// │ 4   ┆ B    ┆  2  ┆  5  ┆ 0.258304 │  ← independent now
/// │ 5   ┆ B    ┆  2  ┆  5  ┆ 0.234131 │
/// │ 6   ┆ B    ┆  2  ┆  5  ┆ 0.44188  │
/// │ 7   ┆ B    ┆  2  ┆  5  ┆ 0.104772 │
/// └─────┴──────┴─────┴─────┴──────────┘
/// ```
///
/// And for `agg`, with `with_row_index` before the `group_by`:
///
/// ```python
/// df.with_row_index("row").group_by("site", maintain_order=True).agg(
///     draws = expr.stats.beta.rvs("a", "b", random_state=404, index="row")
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
/// slicing. It is *not* equal to `stats.beta.rvs` with the same `random_state`: the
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
/// * [Beta Distribution](https://en.wikipedia.org/wiki/Beta_distribution)
/// * [A simple method for generating gamma variables](https://doi.org/10.1145/358407.358414)
#[pyfunction(name = "rvs")]
#[pyo3(signature = (a, b, loc = 0.0, scale = 1.0, size = 1, random_state = None))]
pub fn rvs_py(py: Python<'_>, a: f64, b: f64, loc: f64, scale: f64, size: usize, random_state: Option<u64>) -> PMFResult<PySeries> {
    let result: Vec<f64> = rvs_detach(py, size, || rvs(a, b, loc, scale, size, random_state))?;
    return Ok(vec_to_pyseries("beta", result));
}

/// # Probability Density Function [pdf]
/// Computes the Probability Density Function (PDF) of the beta distribution,
/// parameterized by the shapes (`a`, `b`), location (`loc`), and scale (`scale`).
///
/// The beta distribution is a continuous probability distribution with bounded support
/// `[loc, loc + scale]`, defined for any real `a > 0` and `b > 0`.
///
/// ## Mathematical Definition
/// For a beta distribution with shape parameters `a` and `b`, location `loc`, and scale
/// `scale`, the PDF is:
///
// tex: f(x\mid a,b,\mathrm{loc},\mathrm{scale})=\frac{z^{a-1}(1-z)^{b-1}}{\mathrm{scale}\,B(a,b)},\quad z=\frac{x-\mathrm{loc}}{\mathrm{scale}}\in[0,1]
/// ![beta.pdf(x, a, b, loc, scale)](https://codeberg.org/esuriddick/rustylab/raw/branch/main/images/equations/2743cf4292e4ddda.svg)
///
/// ## Arguments
/// * `x` — Evaluation point of the PDF.
/// * `a` — First shape parameter of the distribution.
/// * `b` — Second shape parameter of the distribution.
/// * `loc` — Location parameter of the distribution (default: 0).
/// * `scale` — Scale parameter of the distribution (default: 1).
///
/// ## Returns
/// The value of the PDF at `x` for a beta distribution with shapes `a` and `b`, location
/// `loc`, and scale `scale`. Returns `0` outside `[loc, loc + scale]`. At the lower
/// boundary `x = loc` the density is `+∞` for `a < 1`, `b/scale` for `a = 1`, and `0` for
/// `a > 1`; at the upper boundary `x = loc + scale` it is `+∞` for `b < 1`, `a/scale` for
/// `b = 1`, and `0` for `b > 1`.
///
/// ## Examples
/// ```
/// >>> from rustylab.stats import beta
///
/// >>> beta.pdf(0.5, 2, 3)
/// 1.5
///
/// >>> beta.pdf(0.25, 0.5, 0.5)
/// 0.7351051938957227
///
/// >>> beta.pdf(1.5, 2.0, 3.0, 1.0, 2.0)
/// 0.84375
/// ```
///
/// ## References
/// * [Beta Distribution](https://en.wikipedia.org/wiki/Beta_distribution)
/// * [Probability Density Function](https://en.wikipedia.org/wiki/Probability_density_function)
/// * [Beta Function](https://en.wikipedia.org/wiki/Beta_function)
#[pyfunction(name = "pdf")]
#[pyo3(signature = (x, a, b, loc = Arg::Scalar(0.0), scale = Arg::Scalar(1.0)))]
#[pyo3(text_signature = "(x, a, b, loc=0.0, scale=1.0)")]
pub fn pdf_py(py: Python<'_>, x: Arg<f64>, a: Arg<f64>, b: Arg<f64>, loc: Arg<f64>, scale: Arg<f64>) -> PyResult<Py<PyAny>> {
    broadcast5(py, x, a, b, loc, scale, pdf)
}

/// # Cumulative Distribution Function [cdf]
/// Computes the Cumulative Distribution Function (CDF) of the beta distribution,
/// parameterized by the shapes (`a`, `b`), location (`loc`), and scale (`scale`).
///
/// The CDF gives the probability that a random variable drawn from the distribution is
/// less than or equal to a value `x`. It is the regularized incomplete beta function.
///
/// ## Mathematical Definition
/// For a beta distribution with shape parameters `a` and `b`, location `loc`, and scale
/// `scale`, the CDF is:
///
// tex: F(x\mid a,b,\mathrm{loc},\mathrm{scale})=I_z(a,b)=\frac{\int_0^{z}t^{a-1}(1-t)^{b-1}\,dt}{B(a,b)},\quad z=\frac{x-\mathrm{loc}}{\mathrm{scale}}
/// ![beta.cdf(x, a, b, loc, scale)](https://codeberg.org/esuriddick/rustylab/raw/branch/main/images/equations/3175d175aa533339.svg)
///
/// ## Arguments
/// * `x` — Evaluation point of the CDF.
/// * `a` — First shape parameter of the distribution.
/// * `b` — Second shape parameter of the distribution.
/// * `loc` — Location parameter of the distribution (default: 0).
/// * `scale` — Scale parameter of the distribution (default: 1).
///
/// ## Returns
/// The value of the CDF at `x` for a beta distribution with shapes `a` and `b`, location
/// `loc`, and scale `scale`. Returns `0` for `x ≤ loc` and `1` for `x ≥ loc + scale`.
///
/// ## Examples
/// ```
/// >>> from rustylab.stats import beta
///
/// >>> beta.cdf(0.5, 2, 3)
/// 0.6875
///
/// >>> beta.cdf(0.25, 0.5, 0.5)
/// 0.33333333333333326
///
/// >>> beta.cdf(1.5, 2.0, 3.0, 1.0, 2.0)
/// 0.26171875000000006
/// ```
///
/// ## References
/// * [Beta Distribution](https://en.wikipedia.org/wiki/Beta_distribution)
/// * [Cumulative Distribution Function](https://en.wikipedia.org/wiki/Cumulative_distribution_function)
/// * [Incomplete Beta Function](https://en.wikipedia.org/wiki/Beta_function#Incomplete_beta_function)
#[pyfunction(name = "cdf")]
#[pyo3(signature = (x, a, b, loc = Arg::Scalar(0.0), scale = Arg::Scalar(1.0)))]
#[pyo3(text_signature = "(x, a, b, loc=0.0, scale=1.0)")]
pub fn cdf_py(py: Python<'_>, x: Arg<f64>, a: Arg<f64>, b: Arg<f64>, loc: Arg<f64>, scale: Arg<f64>) -> PyResult<Py<PyAny>> {
    broadcast5(py, x, a, b, loc, scale, cdf)
}

/// # Survival Function [sf]
/// Computes the Survival Function (SF) of the beta distribution, parameterized by the
/// shapes (`a`, `b`), location (`loc`), and scale (`scale`).
///
/// The Survival Function gives the probability that a random variable drawn from the
/// distribution is **greater than** a value `x`. It is evaluated through the symmetry
/// identity `1 − I_z(a, b) = I_{1−z}(b, a)`, so the complement is never formed in
/// floating point and the upper tail retains full relative precision.
///
/// ## Mathematical Definition
/// For a beta distribution with shape parameters `a` and `b`, location `loc`, and scale
/// `scale`, the SF is:
///
// tex: S(x\mid a,b,\mathrm{loc},\mathrm{scale})=1-I_z(a,b)=\frac{\int_{z}^{1}t^{a-1}(1-t)^{b-1}\,dt}{B(a,b)},\quad z=\frac{x-\mathrm{loc}}{\mathrm{scale}}
/// ![beta.sf(x, a, b, loc, scale)](https://codeberg.org/esuriddick/rustylab/raw/branch/main/images/equations/90a4eb89b73dc175.svg)
///
/// ## Arguments
/// * `x` — Evaluation point of the SF.
/// * `a` — First shape parameter of the distribution.
/// * `b` — Second shape parameter of the distribution.
/// * `loc` — Location parameter of the distribution (default: 0).
/// * `scale` — Scale parameter of the distribution (default: 1).
///
/// ## Returns
/// The value of the SF at `x` for a beta distribution with shapes `a` and `b`, location
/// `loc`, and scale `scale`. Returns `1` for `x ≤ loc` and `0` for `x ≥ loc + scale`.
///
/// ## Examples
/// ```
/// >>> from rustylab.stats import beta
///
/// >>> beta.sf(0.5, 2, 3)
/// 0.3125
///
/// >>> beta.sf(0.25, 0.5, 0.5)
/// 0.6666666666666667
///
/// >>> beta.sf(1.5, 2.0, 3.0, 1.0, 2.0)
/// 0.73828125
/// ```
///
/// ## References
/// * [Beta Distribution](https://en.wikipedia.org/wiki/Beta_distribution)
/// * [Survival Function](https://en.wikipedia.org/wiki/Survival_function)
/// * [Incomplete Beta Function](https://en.wikipedia.org/wiki/Beta_function#Incomplete_beta_function)
#[pyfunction(name = "sf")]
#[pyo3(signature = (x, a, b, loc = Arg::Scalar(0.0), scale = Arg::Scalar(1.0)))]
#[pyo3(text_signature = "(x, a, b, loc=0.0, scale=1.0)")]
pub fn sf_py(py: Python<'_>, x: Arg<f64>, a: Arg<f64>, b: Arg<f64>, loc: Arg<f64>, scale: Arg<f64>) -> PyResult<Py<PyAny>> {
    broadcast5(py, x, a, b, loc, scale, sf)
}

/// # Percent-Point Function [ppf]
/// Computes the Percent-Point Function (PPF), i.e. the inverse of the CDF (quantile
/// function), of the beta distribution, parameterized by the shapes (`a`, `b`), location
/// (`loc`), and scale (`scale`).
///
/// The PPF returns the value `x` such that the probability of the distribution being less
/// than or equal to `x` equals `q`. It is obtained by inverting the regularized
/// incomplete beta function with respect to its argument.
///
/// ## Mathematical Definition
/// For a beta distribution with shape parameters `a` and `b`, location `loc`, and scale
/// `scale`, the PPF is:
///
// tex: F^{-1}(q\mid a,b,\mathrm{loc},\mathrm{scale})=\mathrm{loc}+\mathrm{scale}\,I^{-1}_q(a,b)
/// ![beta.ppf(q, a, b, loc, scale)](https://codeberg.org/esuriddick/rustylab/raw/branch/main/images/equations/058a8a82bc54069f.svg)
///
/// Where `I⁻¹` is the inverse of the regularized incomplete beta function.
///
/// ## Arguments
/// * `q` — Target cumulative probability.
/// * `a` — First shape parameter of the distribution.
/// * `b` — Second shape parameter of the distribution.
/// * `loc` — Location parameter of the distribution (default: 0).
/// * `scale` — Scale parameter of the distribution (default: 1).
///
/// ## Returns
/// The quantile `x` for a beta distribution with shapes `a` and `b`, location `loc`, and
/// scale `scale`. Returns `loc` (the lower boundary of the support) for `q = 0` and
/// `loc + scale` (the upper boundary) for `q = 1`.
///
/// ## Examples
/// ```
/// >>> from rustylab.stats import beta
///
/// >>> beta.ppf(0.5, 2, 3)
/// 0.38572756813238956
///
/// >>> beta.ppf(0.95, 0.5, 0.5)
/// 0.9938441702975689
///
/// >>> beta.ppf(0.5, 2.0, 3.0, 1.0, 2.0)
/// 1.771455136264779
/// ```
///
/// ## References
/// * [Beta Distribution](https://en.wikipedia.org/wiki/Beta_distribution)
/// * [Incomplete Beta Function](https://en.wikipedia.org/wiki/Beta_function#Incomplete_beta_function)
/// * [Quantile Function](https://en.wikipedia.org/wiki/Quantile_function)
#[pyfunction(name = "ppf")]
#[pyo3(signature = (q, a, b, loc = Arg::Scalar(0.0), scale = Arg::Scalar(1.0)))]
#[pyo3(text_signature = "(q, a, b, loc=0.0, scale=1.0)")]
pub fn ppf_py(py: Python<'_>, q: Arg<f64>, a: Arg<f64>, b: Arg<f64>, loc: Arg<f64>, scale: Arg<f64>) -> PyResult<Py<PyAny>> {
    broadcast5(py, q, a, b, loc, scale, ppf)
}

/// # Inverse Survival Function [isf]
/// Computes the Inverse Survival Function (ISF) of the beta distribution, parameterized
/// by the shapes (`a`, `b`), location (`loc`), and scale (`scale`).
///
/// The ISF returns the value `x` such that the probability of the distribution being
/// **greater than** `x` equals `q`; it is the inverse of the survival function and the
/// quantile of the upper tail.
///
/// ## Mathematical Definition
/// For a beta distribution with shape parameters `a` and `b`, location `loc`, and scale
/// `scale`, the ISF is:
///
// tex: S^{-1}(q\mid a,b,\mathrm{loc},\mathrm{scale})=\mathrm{loc}+\mathrm{scale}\,\left(I^{\mathrm{c}}\right)^{-1}_q(a,b)
/// ![beta.isf(q, a, b, loc, scale)](https://codeberg.org/esuriddick/rustylab/raw/branch/main/images/equations/6ea0f4781e9c28cb.svg)
///
/// Where `(Iᶜ)⁻¹` is the inverse of the regularized complemented incomplete beta function.
///
/// ## Arguments
/// * `q` — Target upper‑tail (survival) probability.
/// * `a` — First shape parameter of the distribution.
/// * `b` — Second shape parameter of the distribution.
/// * `loc` — Location parameter of the distribution (default: 0).
/// * `scale` — Scale parameter of the distribution (default: 1).
///
/// ## Returns
/// The upper-tail quantile `x` for a beta distribution with shapes `a` and `b`, location
/// `loc`, and scale `scale`. Returns `loc` (the lower boundary of the support) for
/// `q = 1` and `loc + scale` (the upper boundary) for `q = 0`.
///
/// ## Examples
/// ```
/// >>> from rustylab.stats import beta
///
/// >>> beta.isf(0.05, 2, 3)
/// 0.7513953742698185
///
/// >>> beta.isf(1e-12, 2, 3)
/// 0.9999370029553327
///
/// >>> beta.isf(0.5, 2.0, 3.0, 1.0, 2.0)
/// 1.771455136264779
/// ```
///
/// ## References
/// * [Beta Distribution](https://en.wikipedia.org/wiki/Beta_distribution)
/// * [Survival Function](https://en.wikipedia.org/wiki/Survival_function)
/// * [Incomplete Beta Function](https://en.wikipedia.org/wiki/Beta_function#Incomplete_beta_function)
#[pyfunction(name = "isf")]
#[pyo3(signature = (q, a, b, loc = Arg::Scalar(0.0), scale = Arg::Scalar(1.0)))]
#[pyo3(text_signature = "(q, a, b, loc=0.0, scale=1.0)")]
pub fn isf_py(py: Python<'_>, q: Arg<f64>, a: Arg<f64>, b: Arg<f64>, loc: Arg<f64>, scale: Arg<f64>) -> PyResult<Py<PyAny>> {
    broadcast5(py, q, a, b, loc, scale, isf)
}

/// # Median [median]
/// Computes the median of the beta distribution, parameterized by the shapes (`a`, `b`),
/// location (`loc`), and scale (`scale`).
///
/// The beta distribution has no closed-form median in general. It is obtained as the
/// `0.5`-quantile of the distribution, i.e. the value `x` for which `F(x) = 0.5`, by
/// inverting the regularized incomplete beta function.
///
/// ## Mathematical Definition
/// For a beta distribution with shape parameters `a` and `b`, location `loc`, and scale
/// `scale`, the median is:
///
// tex: m=\mathrm{loc}+\mathrm{scale}\,I^{-1}_{1/2}(a,b)
/// ![beta.median(a, b, loc, scale)](https://codeberg.org/esuriddick/rustylab/raw/branch/main/images/equations/1c8c4b037e62ada5.svg)
///
/// Where `I⁻¹` is the inverse of the regularized incomplete beta function.
///
/// ## Arguments
/// * `a` — First shape parameter of the distribution.
/// * `b` — Second shape parameter of the distribution.
/// * `loc` — Location parameter of the distribution (default: 0).
/// * `scale` — Scale parameter of the distribution (default: 1).
///
/// ## Returns
/// The median of the beta distribution with shapes `a` and `b`, location `loc`, and scale
/// `scale`.
///
/// ## Examples
/// ```
/// >>> from rustylab.stats import beta
///
/// >>> beta.median(2.0, 3.0)
/// 0.38572756813238956
///
/// >>> beta.median(0.5, 0.5)
/// 0.5
///
/// >>> beta.median(2.0, 3.0, 1.0, 2.0)
/// 1.771455136264779
/// ```
///
/// ## References
/// * [Beta Distribution](https://en.wikipedia.org/wiki/Beta_distribution)
/// * [Median](https://en.wikipedia.org/wiki/Median)
/// * [Incomplete Beta Function](https://en.wikipedia.org/wiki/Beta_function#Incomplete_beta_function)
#[pyfunction(name = "median")]
#[pyo3(signature = (a, b, loc = Arg::Scalar(0.0), scale = Arg::Scalar(1.0)))]
#[pyo3(text_signature = "(a, b, loc=0.0, scale=1.0)")]
pub fn median_py(py: Python<'_>, a: Arg<f64>, b: Arg<f64>, loc: Arg<f64>, scale: Arg<f64>) -> PyResult<Py<PyAny>> {
    broadcast4(py, a, b, loc, scale, median)
}

/// # Mean [mean]
/// Computes the mean of the beta distribution, parameterized by the shapes (`a`, `b`),
/// location (`loc`), and scale (`scale`).
///
/// The mean of the beta distribution always exists for any `a > 0` and `b > 0`, because
/// the support is bounded.
///
/// ## Mathematical Definition
/// For a beta distribution with shape parameters `a` and `b`, location `loc`, and scale
/// `scale`, the mean is:
///
// tex: \mathbb{E}[X]=\mathrm{loc}+\mathrm{scale}\,\frac{a}{a+b}
/// ![beta.mean(a, b, loc, scale)](https://codeberg.org/esuriddick/rustylab/raw/branch/main/images/equations/596e418edb436ded.svg)
///
/// ## Arguments
/// * `a` — First shape parameter of the distribution.
/// * `b` — Second shape parameter of the distribution.
/// * `loc` — Location parameter of the distribution (default: 0).
/// * `scale` — Scale parameter of the distribution (default: 1).
///
/// ## Returns
/// The mean of the beta distribution with shapes `a` and `b`, location `loc`, and scale
/// `scale`.
///
/// ## Examples
/// ```
/// >>> from rustylab.stats import beta
///
/// >>> beta.mean(2.0, 3.0)
/// 0.4
///
/// >>> beta.mean(0.5, 0.5)
/// 0.5
///
/// >>> beta.mean(2.0, 3.0, 1.0, 2.0)
/// 1.8
/// ```
///
/// ## References
/// * [Beta Distribution](https://en.wikipedia.org/wiki/Beta_distribution)
/// * [Expected Value](https://en.wikipedia.org/wiki/Expected_value)
#[pyfunction(name = "mean")]
#[pyo3(signature = (a, b, loc = Arg::Scalar(0.0), scale = Arg::Scalar(1.0)))]
#[pyo3(text_signature = "(a, b, loc=0.0, scale=1.0)")]
pub fn mean_py(py: Python<'_>, a: Arg<f64>, b: Arg<f64>, loc: Arg<f64>, scale: Arg<f64>) -> PyResult<Py<PyAny>> {
    broadcast4(py, a, b, loc, scale, mean)
}

/// # Variance [var]
/// Computes the variance of the beta distribution, parameterized by the shapes (`a`,
/// `b`), location (`loc`), and scale (`scale`).
///
/// The variance of the beta distribution always exists and is finite for any `a > 0` and
/// `b > 0`. It is independent of the location parameter `loc`.
///
/// ## Mathematical Definition
/// For a beta distribution with shape parameters `a` and `b` and scale `scale`, the
/// variance is:
///
// tex: \sigma^2(X)=\mathrm{scale}^2\,\frac{ab}{(a+b)^2(a+b+1)}
/// ![beta.var(a, b, loc, scale)](https://codeberg.org/esuriddick/rustylab/raw/branch/main/images/equations/fa04beff7be93d28.svg)
///
/// ## Arguments
/// * `a` — First shape parameter of the distribution.
/// * `b` — Second shape parameter of the distribution.
/// * `loc` — Location parameter of the distribution (default: 0).
/// * `scale` — Scale parameter of the distribution (default: 1).
///
/// ## Returns
/// The variance of the beta distribution with shapes `a` and `b` and scale `scale`.
///
/// ## Examples
/// ```
/// >>> from rustylab.stats import beta
///
/// >>> beta.var(2.0, 3.0)
/// 0.04
///
/// >>> beta.var(0.5, 0.5)
/// 0.125
///
/// >>> beta.var(2.0, 3.0, 1.0, 2.0)
/// 0.16
/// ```
///
/// ## References
/// * [Beta Distribution](https://en.wikipedia.org/wiki/Beta_distribution)
/// * [Variance](https://en.wikipedia.org/wiki/Variance)
#[pyfunction(name = "var")]
#[pyo3(signature = (a, b, loc = Arg::Scalar(0.0), scale = Arg::Scalar(1.0)))]
#[pyo3(text_signature = "(a, b, loc=0.0, scale=1.0)")]
pub fn var_py(py: Python<'_>, a: Arg<f64>, b: Arg<f64>, loc: Arg<f64>, scale: Arg<f64>) -> PyResult<Py<PyAny>> {
    broadcast4(py, a, b, loc, scale, var)
}

/// # Standard Deviation [std]
/// Computes the standard deviation of the beta distribution, parameterized by the shapes
/// (`a`, `b`), location (`loc`), and scale (`scale`).
///
/// The standard deviation is the square root of the variance and always exists and is
/// finite for any `a > 0` and `b > 0`. It is independent of the location parameter `loc`.
///
/// ## Mathematical Definition
/// For a beta distribution with shape parameters `a` and `b` and scale `scale`, the
/// standard deviation is:
///
// tex: \sigma(X)=\mathrm{scale}\,\sqrt{\frac{ab}{(a+b)^2(a+b+1)}}
/// ![beta.std(a, b, loc, scale)](https://codeberg.org/esuriddick/rustylab/raw/branch/main/images/equations/ab0e07c7e6215407.svg)
///
/// ## Arguments
/// * `a` — First shape parameter of the distribution.
/// * `b` — Second shape parameter of the distribution.
/// * `loc` — Location parameter of the distribution (default: 0).
/// * `scale` — Scale parameter of the distribution (default: 1).
///
/// ## Returns
/// The standard deviation of the beta distribution with shapes `a` and `b` and scale
/// `scale`.
///
/// ## Examples
/// ```
/// >>> from rustylab.stats import beta
///
/// >>> beta.std(2.0, 3.0)
/// 0.2
///
/// >>> beta.std(0.5, 0.5)
/// 0.3535533905932738
///
/// >>> beta.std(2.0, 3.0, 1.0, 2.0)
/// 0.4
/// ```
///
/// ## References
/// * [Beta Distribution](https://en.wikipedia.org/wiki/Beta_distribution)
/// * [Standard Deviation](https://en.wikipedia.org/wiki/Standard_deviation)
#[pyfunction(name = "std")]
#[pyo3(signature = (a, b, loc = Arg::Scalar(0.0), scale = Arg::Scalar(1.0)))]
#[pyo3(text_signature = "(a, b, loc=0.0, scale=1.0)")]
pub fn std_py(py: Python<'_>, a: Arg<f64>, b: Arg<f64>, loc: Arg<f64>, scale: Arg<f64>) -> PyResult<Py<PyAny>> {
    broadcast4(py, a, b, loc, scale, std)
}

/// # Confidence Interval [interval]
/// Computes the central confidence interval of the beta distribution, parameterized by
/// the shapes (`a`, `b`), location (`loc`), and scale (`scale`).
///
/// The interval is symmetric in probability: it places equal tail mass
/// `α/2 = (1 − confidence)/2` below the lower bound and above the upper bound, so that
/// the enclosed probability equals `confidence`.
///
/// ## Mathematical Definition
/// For a beta distribution with shape parameters `a` and `b`, location `loc`, and scale
/// `scale`, the central confidence interval at confidence level `confidence` is:
///
// tex: [L,U]=\left[F^{-1}\!\left(\tfrac{\alpha}{2}\mid a,b,\mathrm{loc},\mathrm{scale}\right),F^{-1}\!\left(1-\tfrac{\alpha}{2}\mid a,b,\mathrm{loc},\mathrm{scale}\right)\right],\quad\alpha=1-\mathrm{confidence}
/// ![beta.interval(confidence, a, b, loc, scale)](https://codeberg.org/esuriddick/rustylab/raw/branch/main/images/equations/a6121cd62a613e08.svg)
///
/// Where `F⁻¹(q | a, b, loc, scale)` is the beta quantile function (PPF).
///
/// ## Arguments
/// * `confidence` — Desired confidence level in `[0, 1]`.
/// * `a` — First shape parameter of the distribution.
/// * `b` — Second shape parameter of the distribution.
/// * `loc` — Location parameter of the distribution (default: 0).
/// * `scale` — Scale parameter of the distribution (default: 1).
///
/// ## Returns
/// A tuple `(L, U)` representing the lower and upper bounds of the central confidence
/// interval for the beta distribution.
///
/// ## Examples
/// ```
/// >>> from rustylab.stats import beta
///
/// >>> beta.interval(0.95, 2.0, 3.0)
/// (0.067585986488543, 0.8058795503167566)
///
/// >>> beta.interval(0.99, 0.5, 0.5, 2.0, 1.0)
/// (2.00006168375917, 2.99993831624083)
///
/// >>> beta.interval(0.90, 2.0, 3.0, 0.0, 2.0)
/// (0.19522292577282865, 1.502790748539637)
/// ```
/// 
/// ## Expression
/// A struct column with fields `lower` and `upper`.
///
/// ## References
/// * [Beta Distribution](https://en.wikipedia.org/wiki/Beta_distribution)
/// * [Confidence Interval](https://en.wikipedia.org/wiki/Confidence_interval)
/// * [Quantile Function](https://en.wikipedia.org/wiki/Quantile_function)
#[pyfunction(name = "interval")]
#[pyo3(signature = (confidence, a, b, loc = Arg::Scalar(0.0), scale = Arg::Scalar(1.0)))]
#[pyo3(text_signature = "(confidence, a, b, loc=0.0, scale=1.0)")]
pub fn interval_py(py: Python<'_>, confidence: Arg<f64>, a: Arg<f64>, b: Arg<f64>, loc: Arg<f64>, scale: Arg<f64>) -> PyResult<Py<PyAny>> {
    broadcast5_pair(py, confidence, a, b, loc, scale, interval)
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
fn stats_beta_rvs_expr(inputs: &[Series], kwargs: RvsKwargs) -> PolarsResult<Series> {
    // Drawn once per call, so an unseeded expression is still random even when Polars
    // calls the plugin once per streaming morsel. A seeded one keys off `inputs[4]`,
    // the row index, so the split does not matter.
    let base_seed: u64 = kwargs
        .random_state
        .map(|s: i64| s as u64)
        .unwrap_or_else(|| fastrand::u64(..));
    broadcast5_series(
        inputs[0].name().as_str(),
        &inputs[0],
        &inputs[1],
        &inputs[2],
        &inputs[3],
        &inputs[4],
        move |a: f64, b: f64, loc: f64, scale: f64, index: u64| rvs_at(a, b, loc, scale, base_seed, index),
    )
}

#[polars_expr(output_type = Float64)]
fn stats_beta_pdf_expr(inputs: &[Series]) -> PolarsResult<Series> {
    broadcast5_series(inputs[0].name().as_str(), &inputs[0], &inputs[1], &inputs[2], &inputs[3], &inputs[4], pdf)
}

#[polars_expr(output_type = Float64)]
fn stats_beta_cdf_expr(inputs: &[Series]) -> PolarsResult<Series> {
    broadcast5_series(inputs[0].name().as_str(), &inputs[0], &inputs[1], &inputs[2], &inputs[3], &inputs[4], cdf)
}

#[polars_expr(output_type = Float64)]
fn stats_beta_sf_expr(inputs: &[Series]) -> PolarsResult<Series> {
    broadcast5_series(inputs[0].name().as_str(), &inputs[0], &inputs[1], &inputs[2], &inputs[3], &inputs[4], sf)
}

#[polars_expr(output_type = Float64)]
fn stats_beta_ppf_expr(inputs: &[Series]) -> PolarsResult<Series> {
    broadcast5_series(inputs[0].name().as_str(), &inputs[0], &inputs[1], &inputs[2], &inputs[3], &inputs[4], ppf)
}

#[polars_expr(output_type = Float64)]
fn stats_beta_isf_expr(inputs: &[Series]) -> PolarsResult<Series> {
    broadcast5_series(inputs[0].name().as_str(), &inputs[0], &inputs[1], &inputs[2], &inputs[3], &inputs[4], isf)
}

#[polars_expr(output_type = Float64)]
fn stats_beta_median_expr(inputs: &[Series]) -> PolarsResult<Series> {
    broadcast4_series(inputs[0].name().as_str(), &inputs[0], &inputs[1], &inputs[2], &inputs[3], median)
}

#[polars_expr(output_type = Float64)]
fn stats_beta_mean_expr(inputs: &[Series]) -> PolarsResult<Series> {
    broadcast4_series(inputs[0].name().as_str(), &inputs[0], &inputs[1], &inputs[2], &inputs[3], mean)
}

#[polars_expr(output_type = Float64)]
fn stats_beta_var_expr(inputs: &[Series]) -> PolarsResult<Series> {
    broadcast4_series(inputs[0].name().as_str(), &inputs[0], &inputs[1], &inputs[2], &inputs[3], var)
}

#[polars_expr(output_type = Float64)]
fn stats_beta_std_expr(inputs: &[Series]) -> PolarsResult<Series> {
    broadcast4_series(inputs[0].name().as_str(), &inputs[0], &inputs[1], &inputs[2], &inputs[3], std)
}

#[polars_expr(output_type = Float64)]
fn stats_beta_interval_low_expr(inputs: &[Series]) -> PolarsResult<Series> {
    broadcast5_series(
        inputs[0].name().as_str(), &inputs[0], &inputs[1], &inputs[2], &inputs[3], &inputs[4],
        |confidence: f64, a: f64, b: f64, loc: f64, scale: f64| {
            if confidence < 0.0 || confidence > 1.0 || !(confidence.is_finite()) {
                return Err(PMFError::value("Parameter 'confidence' must be within the interval [0; 1]."));
            }
            ppf((1.0 - confidence) / 2.0, a, b, loc, scale)
        },
    )
}

#[polars_expr(output_type = Float64)]
fn stats_beta_interval_high_expr(inputs: &[Series]) -> PolarsResult<Series> {
    broadcast5_series(
        inputs[0].name().as_str(), &inputs[0], &inputs[1], &inputs[2], &inputs[3], &inputs[4],
        |confidence: f64, a: f64, b: f64, loc: f64, scale: f64| {
            if confidence < 0.0 || confidence > 1.0 || !(confidence.is_finite()) {
                return Err(PMFError::value("Parameter 'confidence' must be within the interval [0; 1]."));
            }
            isf((1.0 - confidence) / 2.0, a, b, loc, scale)
        },
    )
}
