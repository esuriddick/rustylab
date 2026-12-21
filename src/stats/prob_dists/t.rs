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
use core::f64::consts::{FRAC_PI_2, LN_2};
use polars::prelude::*;
use serde::Deserialize;
use rayon::prelude::*;
use fastrand::Rng;
use crate::constants::CHUNK_SIZE;
use crate::optimize::newton::newton_full;
use crate::special::{betainc::betainc, betaincc::betaincc, betaincinv::betaincinv, betainccinv::betainccinv, lbeta::{lbeta, lbeta_dd}};
use crate::utils::{vec_to_pyseries, splitmix64, ziggurat_normal, marsaglia_tsang_gamma, two_sum, two_prod, dd_add, dd_sub, dd_mul, dd_neg, dd_div, dd_ln};

//-----------------------------------------------------------------------------#
// ---- STUDENT'S T DISTRIBUTION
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
                let half_df: f64 = df / 2.0;
                for val in chunk.iter_mut() {
                    *val = {
                        // Z ~ N(0, 1)
                        let z: f64 = ziggurat_normal(&mut rng);

                        // G ~ Gamma(df/2, scale = 1)
                        let g: f64 = if half_df < 1.0 {
                            let boosted: f64 = marsaglia_tsang_gamma(half_df + 1.0, &mut rng);
                            let u: f64 = rng.f64().max(f64::MIN_POSITIVE);
                            boosted * u.powf(1.0 / half_df)
                        } else {
                            marsaglia_tsang_gamma(half_df, &mut rng)
                        };

                        // V ~ Chi-squared(df) = 2 * Gamma(df/2, scale = 1)
                        let v: f64 = 2.0 * g;

                        // T = Z / sqrt(V / df)
                        let t: f64 = z / (v / df).sqrt();
                        scale.mul_add(t, loc)
                    };
                }
            });
    }

    // Output(s)
    return Ok(result);
}

/// One Student's t draw, keyed by `index` rather than by position in a stream.
///
/// The value depends only on this row's own `(df, loc, scale, base_seed, index)`, so it
/// survives however Polars splits, reorders or slices the column - and it does split:
/// under the streaming engine an elementwise plugin is called once per morsel, out of
/// order. `splitmix64` is a bijection, so distinct indices give distinct, decorrelated
/// seeds.
///
/// The normal and the gamma variate are drawn from the *same* generator, in the same
/// order as `rvs`, so the sampler itself is untouched - only the seeding differs. This is
/// deliberately *not* the seeding `rvs` uses, which walks one sequential stream per
/// `CHUNK_SIZE` chunk; the j-th variate of such a stream is unreachable without drawing
/// the j-1 before it, and the stream is only well defined when `df`, `loc` and `scale`
/// are constant down the whole column - which the expression form does not require. Seed
/// reproducibility therefore holds *within* each form, never across them.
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
    // Mirrors `rvs`: a degenerate scale is answered without touching the generator.
    if scale == 0.0 {
        return Ok(loc);
    }

    let mut rng: Rng = Rng::with_seed(splitmix64(base_seed ^ splitmix64(index)));
    let half_df: f64 = df / 2.0;

    // Z ~ N(0, 1)
    let z: f64 = ziggurat_normal(&mut rng);

    // G ~ Gamma(df/2, scale = 1)
    let g: f64 = if half_df < 1.0 {
        let boosted: f64 = marsaglia_tsang_gamma(half_df + 1.0, &mut rng);
        let u: f64 = rng.f64().max(f64::MIN_POSITIVE);
        boosted * u.powf(1.0 / half_df)
    } else {
        marsaglia_tsang_gamma(half_df, &mut rng)
    };

    // V ~ Chi-squared(df) = 2 * Gamma(df/2, scale = 1)
    let v: f64 = 2.0 * g;

    // T = Z / sqrt(V / df)
    let t: f64 = z / (v / df).sqrt();
    let result: f64 = scale.mul_add(t, loc);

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
    let result: f64 = if scale == f64::INFINITY {
        0.0
    } else {
        let t: f64 = (x - loc) / scale;

        //   ln f(t) = -((v + 1)/2)·ln(1 + t²/v) - ½·ln v - ln B(v/2, ½)
        //
        // Assembled as an unevaluated (hi, lo) pair and exponentiated as exp(hi)·(1 + lo),
        // for the reason `f::pdf` and `beta::pdf` do the same: exp turns an *absolute*
        // error in the exponent into a *relative* error in the density, so an exponent
        // squeezed into one f64 caps the density at |ln f|·eps - ~3.6e-14 at
        // (df = 1000, x = 30). `two_prod(t, t)` keeps t² exact, and the pair resolves
        // ln(1 + t²/v) without a separate small-t branch.
        let ln_term: (f64, f64) = {
            let tt: (f64, f64) = if t.abs() > 1e154 { (f64::INFINITY, 0.0) } else { two_prod(t, t) };

            // The test is on the *ratio*, not on `t` alone: `dd_div` forms q1 = inf and
            // then inf - inf, so an overflowing t²/v would poison both limbs with NaN
            // where the true density is a clean 0. `df` is only validated as > 0 and
            // finite, so df = 1e-300 with t = 1e154 reaches exactly that.
            if (tt.0 / df).is_finite() {
                let w: (f64, f64) = dd_div(tt, (df, 0.0));
                dd_ln(dd_add((1.0, 0.0), w))
            } else {
                // t², or t²/v, would overflow: ln(1 + t²/v) = 2·ln|t| - ln v to well
                // under an ulp there.
                dd_sub(dd_mul((2.0, 0.0), dd_ln((t.abs(), 0.0))), dd_ln((df, 0.0)))
            }
        };

        // (v + 1)/2: `two_sum` keeps v + 1 exact past 2^53, and halving is always exact.
        let half_np1: (f64, f64) = {
            let (s, e): (f64, f64) = two_sum(df, 1.0);
            (0.5 * s, 0.5 * e)
        };

        let ln_df: (f64, f64) = dd_ln((df, 0.0));
        let mut lf: (f64, f64) = dd_neg(dd_mul(half_np1, ln_term));
        lf = dd_sub(lf, (0.5 * ln_df.0, 0.5 * ln_df.1)); // Exact - halving
        lf = dd_sub(lf, lbeta_dd(df / 2.0, 0.5));

        let (hi, lo): (f64, f64) = lf;
        let e: f64 = hi.exp();

        // Safeguard: the true density underflows the smallest representable positive
        // f64, or overflows it. Folding `scale` into the exponent costs a rounding of
        // ln scale, so it is only paid where the alternative is a flat 0 or infinity.
        if e > f64::MIN_POSITIVE && e.is_finite() {
            e.mul_add(lo, e) / scale // e·(1 + lo) = exp(hi + lo)
        } else {
            (hi + (lo - scale.ln())).exp()
        }
    };

    // Output(s)
    return Ok(result);
}

/// `P(T > |z|)` for a standard t with `df` degrees of freedom - always the *smaller* of
/// the two tails, whichever side `z` falls on.
///
/// Both `cdf` and `sf` are built from this, because the small tail is the only part of
/// either that carries information at full relative precision: its complement sits within
/// an ulp of 1 and can never do better than absolute accuracy anyway. Forming the small
/// side as `½ - ½·I_u(½, ν/2)` - which is what the central branch of `cdf`/`sf` used to do -
/// subtracts two numbers that agree to every bit once the tail falls under ~1e-17, and
/// returns a flat 0 past that: at ν = 1000 the survival function was identically zero for
/// every z ≥ 8.5, against true values running from 3.4e-17 down to 1e-148 at z = 31.
///
/// The identity is the standard one and is exact for every z:
///
///   P(T > |z|) = ½·I_t(ν/2, ½),   t = ν/(ν + z²) = 1 - u,   u = z²/(ν + z²)
///
/// `betaincc` evaluates `I_t(ν/2, ½)` as `I^c_u(½, ν/2)` straight from `u`, so the near-1
/// argument is never constructed. Which of `u`, `t` is handed over is decided by which one
/// is ≤ ½ and therefore exact - the same `zz < df` split the two branches already used,
/// only now both of them come out as the tail rather than one of them as `½ - tail`.
fn upper_tail(z: f64, df: f64) -> PMFResult<f64> {
    let a:  f64 = df / 2.0;
    let az: f64 = z.abs();

    // z² overflows for |z| > 1.34e154, yet the tail there is still perfectly
    // representable - 3.2e-156 at ν = 1, z = 1e155. Below that cliff `t = ν/z²` is deep
    // inside the power-law regime, where
    //   I_t(ν/2, ½) = t^(ν/2) / ((ν/2)·B(ν/2, ½)) · (1 + O(t))
    // and the correction is under 1e-306. Same guard, same threshold, as `pdf`.
    if az > 1e154 {
        let ln_tail: f64 = a * (df.ln() - 2.0 * az.ln()) - LN_2 - a.ln() - lbeta(a, 0.5)?;
        return Ok(ln_tail.exp());
    }

    let zz: f64 = az * az;

    let result: f64 = if zz < df {
        // u = z²/(z² + ν) < ½ is the exactly-representable argument.
        0.5 * betaincc(0.5, a, zz / (zz + df), true)?
    } else {
        // t = ν/(z² + ν) ≤ ½ is now the exact one, and I_t(ν/2, ½) is already the tail.
        0.5 * betainc(a, 0.5, df / (zz + df), true)?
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
    //   F(z) = 1 - P(T > z) for z > 0, and F(z) = P(T > |z|) for z ≤ 0 by symmetry, so the
    //   small side is read straight off `upper_tail` and never assembled from a difference
    //   of two halves. The near-1 side is one subtraction from 1 - `tail` is at most ½, so
    //   that costs at most ulp(1)/2, which is all a result of that size can hold.
    let result: f64 = {
        let z:    f64 = if scale == f64::INFINITY { 0.0 } else { (x - loc) / scale };
        let tail: f64 = upper_tail(z, df)?;
        if z > 0.0 {
            1.0 - tail
        } else {
            tail
        }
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
    //   S(z) = P(T > z) is `upper_tail` itself for z > 0, and its complement for z ≤ 0 -
    //   the mirror of `cdf`. See `upper_tail` for why the tail is never built as ½ - g.
    let result: f64 =  {
        let z:    f64 = if scale == f64::INFINITY { 0.0 } else { (x - loc) / scale };
        let tail: f64 = upper_tail(z, df)?;
        if z > 0.0 {
            tail
        } else {
            1.0 - tail
        }
    };

    // Output(s)
    return Ok(result);
}

fn quantile_refinement(x: f64, df: f64, two_tail_p: f64) -> PMFResult<f64> {
    // Not needed / not safe near the centre, or non-finite seed
    if two_tail_p > 0.9 || !x.is_finite() {
        return Ok(x);
    }

    // Upper-tail probability at the root
    let target: f64 = 0.5 * two_tail_p;

    // g(x)   = SF(x) − target
    let g = |x: f64, _: &()| -> f64 { sf(x, df, 0.0, 1.0).unwrap_or(f64::NAN) - target };
    // g'(x)  = −pdf(x)
    let gp = |x: f64, _: &()| -> f64 { -pdf(x, df, 0.0, 1.0).unwrap_or(f64::NAN) };
    // g''(x) = −pdf'(x) = pdf(x)·(ν+1)·x / (ν + x²)
    let gpp = |x: f64, _: &()| -> f64 {
        pdf(x, df, 0.0, 1.0).unwrap_or(f64::NAN) * (df + 1.0) * x / (df + x * x)
    };
    
    let refined: f64 = newton_full(
        g,               // func
        x,               // x0  — the incomplete-beta seed
        Some(gp),        // fprime  → enables Newton…
        (),              // args
        0.0,             // tol   (moot at maxiter = 1)
        1,               // maxiter = 1 → exactly one step
        Some(gpp),       // fprime2 → …promotes to Halley
        None,            // x1  (secant seed, unused)
        0.0,             // rtol  (moot at maxiter = 1)
    ).root;

    // Polish must stay finite and positive; else keep x.
    if refined.is_finite() && refined > 0.0 {
        Ok(refined)
    } else {
        Ok(x)
    }
}

pub fn ppf(q: f64, df: f64, loc: f64, scale: f64) -> PMFResult<f64> {
    // Input(s)
    if q < 0.0 || q > 1.0 || !(q.is_finite()) {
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
            result = -f64::INFINITY;
        }
    }

    else {
        let sign: f64   = if q > 0.5 { 1.0 } else { -1.0 };
        let target: f64 = if q > 0.5 { 1.0 - q } else { q };  // tail probability in (0, 0.5)
        let p: f64      = 2.0 * target;                       // two-tail probability in (0, 1)

        // df = 1: exact closed form  t = cot(p·π/2) = tan((1 − p)·π/2)
        if (df - 1.0).abs() < f64::EPSILON {
            let t1: f64 = if p <= 0.5 {
                (p * FRAC_PI_2).tan().recip()
            } else {
                ((1.0 - p) * FRAC_PI_2).tan()
            };
            result = (sign * scale).mul_add(t1, loc);
        }

        // df = 2: exact closed form  t = sqrt[2 / (p·(2−p)) − 2] = sqrt[2·(1 − p)² / (p·(2 − p))]
        else if (df - 2.0).abs() < f64::EPSILON {
            let t2: f64 = (1.0 - p).abs() * (2.0 / (p * (2.0 - p))).sqrt();
            result = (sign * scale).mul_add(t2, loc);
        }

        // General case: invert the regularised incomplete beta function
        else {
            let a:     f64 = df / 2.0;
            let pstar: f64 = betainc(a, 0.5, 0.5, true)?;          // I_½(ν/2, 1/2)

            let x_std: f64 = if p <= pstar {
                // |x| ≥ √ν : t is the small variable.
                // Tail asymptotic  ln t ≈ (ln p + ln a + ln B(a, ½)) / a.  The linear-space
                // betaincinv saturates at the f64 underflow cliff; below it the true root is
                // unrepresentable, so recover x_std from the asymptotic directly — exp() then
                // yields +∞ exactly when the true quantile overflows f64 (the correct result).
                let ln_t: f64 = (p.ln() + a.ln() + lbeta(a, 0.5)?) / a;
                if ln_t < f64::MIN_POSITIVE.ln() {
                    (0.5 * (df.ln() - ln_t)).exp()
                } else {
                    let t: f64 = betaincinv(a, 0.5, p)?;
                    (df * (1.0 - t) / t).sqrt()
                }
            } else {
                // |x| < √ν : u = 1 − t is the small variable.  Feed p directly through the
                // complement inverse to avoid forming (1 − p) and losing digits near q = ½.
                let u: f64 = betainccinv(0.5, a, p)?;
                (df * u / (1.0 - u)).sqrt()
            };

            // Shave the residual ~3–4 ULP left by the incomplete-beta inversion
            // to < 1 ULP before the (possibly cancelling) affine map below.
            let x_std: f64 = quantile_refinement(x_std, df, p)?;

            result = if !x_std.is_finite() {
                sign * f64::INFINITY                 // true quantile overflows f64; ±∞ is correct
            } else {
                x_std.mul_add(sign * scale, loc)
            };
        }
    }

    // Output(s)
    return Ok(result);
}

pub fn isf(q: f64, df: f64, loc: f64, scale: f64) -> PMFResult<f64> {
    // Input(s)
    if q < 0.0 || q > 1.0 || !(q.is_finite()) {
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
    let result: f64;

    // Edge cases
    if q == 0.5 {
        result = loc;
    }
    else if q == 0.0 {
        result = f64::INFINITY;
    }
    else if q == 1.0 {
        result = f64::NEG_INFINITY;
    }
    else if scale == f64::INFINITY {
        if q < 0.5 {
            result = f64::INFINITY;
        } else {
            result = -f64::INFINITY;
        }
    }

    else {
        // Upper-tail convention: a small q lands in the right tail (x > loc), so q is used
        // directly as the tail probability — never forming (1 − q) — preserving full
        // precision for tiny survival probabilities where ppf(1 − q) would lose digits.
        let sign: f64   = if q < 0.5 { 1.0 } else { -1.0 };
        let target: f64 = if q < 0.5 { q } else { 1.0 - q };  // tail probability in (0, 0.5)
        let p: f64      = 2.0 * target;                       // two-tail probability in (0, 1)

        // df = 1: exact closed form  t = cot(p·π/2) = tan((1 − p)·π/2)
        if (df - 1.0).abs() < f64::EPSILON {
            let t1: f64 = if p <= 0.5 {
                (p * FRAC_PI_2).tan().recip()
            } else {
                ((1.0 - p) * FRAC_PI_2).tan()
            };
            result = (sign * scale).mul_add(t1, loc);
        }

        // df = 2: exact closed form  t = sqrt[2 / (p·(2−p)) − 2] = sqrt[2·(1 − p)² / (p·(2 − p))]
        else if (df - 2.0).abs() < f64::EPSILON {
            let t2: f64 = (1.0 - p).abs() * (2.0 / (p * (2.0 - p))).sqrt();
            result = (sign * scale).mul_add(t2, loc);
        }

        // General case: invert the regularised incomplete beta function
        else {
            let a:     f64 = df / 2.0;
            let pstar: f64 = betainc(a, 0.5, 0.5, true)?;          // I_½(ν/2, 1/2)

            let x_std: f64 = if p <= pstar {
                // |x| ≥ √ν : t is the small variable.
                // Tail asymptotic  ln t ≈ (ln p + ln a + ln B(a, ½)) / a.  Below the f64
                // underflow cliff the true root is unrepresentable, so recover x_std from the
                // asymptotic directly — exp() then yields +∞ exactly when the quantile overflows.
                let ln_t: f64 = (p.ln() + a.ln() + lbeta(a, 0.5)?) / a;
                if ln_t < f64::MIN_POSITIVE.ln() {
                    (0.5 * (df.ln() - ln_t)).exp()
                } else {
                    let t: f64 = betaincinv(a, 0.5, p)?;
                    (df * (1.0 - t) / t).sqrt()
                }
            } else {
                // |x| < √ν : u = 1 − t is the small variable.  Feed p directly through the
                // complement inverse to avoid forming (1 − p) and losing digits near q = ½.
                let u: f64 = betainccinv(0.5, a, p)?;
                (df * u / (1.0 - u)).sqrt()
            };

            // Shave the residual ~3–4 ULP left by the incomplete-beta inversion
            // to < 1 ULP before the (possibly cancelling) affine map below.
            let x_std: f64 = quantile_refinement(x_std, df, p)?;

            result = if !x_std.is_finite() {
                sign * f64::INFINITY                 // true quantile overflows f64; ±∞ is correct
            } else {
                x_std.mul_add(sign * scale, loc)
            };
        }
    }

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
    let result: f64 = loc;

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
    let result: f64 = if df > 1.0 {
        loc
    } else {
        f64::NAN
    };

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
    let result: f64 = if df > 2.0 {
        (scale * scale) * (df / (df - 2.0))
    } else if df > 1.0 {
        f64::INFINITY
    } else {
        f64::NAN
    };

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
    let result: f64 = if df > 2.0 {
        scale * (df / (df - 2.0)).sqrt()
    } else if df > 1.0 {
        f64::INFINITY
    } else {
        f64::NAN
    };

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
/// Generates random variates from the Student's t-distribution with degrees of freedom `df`,
/// shifted by `loc` and scaled by `scale`.
///
/// The Student's t-distribution is a continuous probability distribution that arises when
/// estimating the mean of a normally distributed population in situations where the sample
/// size is small and population standard deviation is unknown. It has heavier tails than
/// the normal distribution, meaning it is more prone to producing values that fall far
/// from its mean.
///
/// The implementation uses the relationship between the Student's t-distribution, normal
/// distribution, and gamma distribution: if Z is standard normal and G is gamma-distributed
/// with shape ν/2 and scale 2, then Z/√(G/ν) follows a t-distribution with ν degrees of freedom.
/// 
/// ## Arguments
/// * `df` — Degrees of freedom (ν) of the distribution.
/// * `loc` — Location parameter of the distribution (default: 0).
/// * `scale` — Scale parameter of the distribution (default: 1).
/// * `size` — Number of random variates to generate (default: 1).
/// * `random_state` — Seed for reproducible sampling (default: None).
///
/// ## Returns
/// A Polars Series of length `size` containing independent Student's t-distributed random variates.
/// If `scale` is 0, the output is a Polars Series of `loc` values.
/// 
/// ## Examples
/// ```
/// >>> from rustylab.stats import t
/// 
/// >>> t.rvs(10.0, 0.0, 1.0, 5, 123).to_list()
/// [1.5680702373131492,
/// 0.12189640391790495,
/// 0.16324109657746308,
/// 0.369290223368204,
/// -1.5298897002710081]
///
/// >>> t.rvs(5.0, -10.0, 1.0, 1, 123).to_list()
/// [-8.509290713506259]
///
/// >>> t.rvs(2, 0, 2, random_state = 123).to_list()
/// [2.7817783718359705]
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
/// ...     .with_columns(draw = expr.stats.t.rvs("df", random_state = 123))
/// ...     .collect())
/// ```
///
/// `t.rvs` and `expr.stats.t.rvs` do **not** produce the same values for the same
/// `random_state`, and cannot be made to. The function `t.rvs` walks one sequential stream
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
/// df = pl.DataFrame({"site": ["A"]*4 + ["B"]*4, "df": [10]*8})
/// df.with_columns(draw = expr.stats.t.rvs("df", random_state=404).over("site"))
/// ```
///
/// ```
/// ┌──────┬─────┬─────────────┐
/// │ site ┆ df  ┆ draw        │
/// ╞══════╪═════╪═════════════╡
/// │ A    ┆ 10  ┆  -0.677674  │
/// │ A    ┆ 10  ┆  1.016564   │
/// │ A    ┆ 10  ┆  -1.185349  │
/// │ A    ┆ 10  ┆  0.738919   │
/// │ B    ┆ 10  ┆  -0.677674  │  ← site B is a carbon copy of site A
/// │ B    ┆ 10  ┆  1.016564   │
/// │ B    ┆ 10  ┆  -1.185349  │
/// │ B    ┆ 10  ┆  0.738919   │
/// └──────┴─────┴─────────────┘
/// ```
///
/// `group_by().agg()` does the same thing — `A` and `B` both receive `[-0.677674, 1.016564, -1.185349, 0.738919]`.
/// Two sites you meant to simulate independently are perfectly correlated, and nothing
/// errors.
///
/// In order to fix this, add a global row index before grouping and pass it as `index`:
///
/// ```python
/// df.with_row_index("row").with_columns(
///     draw = expr.stats.t.rvs("df", random_state=404, index="row").over("site")
/// )
/// ```
///
/// ```
/// ┌─────┬──────┬─────┬─────────────┐
/// │ row ┆ site ┆ df  ┆ draw        │
/// ╞═════╪══════╪═════╪═════════════╡
/// │ 0   ┆ A    ┆ 10  ┆  -0.677674  │
/// │ 1   ┆ A    ┆ 10  ┆  1.016564   │
/// │ 2   ┆ A    ┆ 10  ┆  -1.185349  │
/// │ 3   ┆ A    ┆ 10  ┆  0.738919   │
/// │ 4   ┆ B    ┆ 10  ┆  0.287753   │  ← independent now
/// │ 5   ┆ B    ┆ 10  ┆  -0.456251  │
/// │ 6   ┆ B    ┆ 10  ┆  0.67775    │
/// │ 7   ┆ B    ┆ 10  ┆  -1.416797  │
/// └─────┴──────┴─────┴─────────────┘
/// ```
///
/// And for `agg`, with `with_row_index` before the `group_by`:
///
/// ```python
/// df.with_row_index("row").group_by("site", maintain_order=True).agg(
///     draws = expr.stats.t.rvs("df", random_state=404, index="row")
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
/// slicing. It is *not* equal to `stats.t.rvs` with the same `random_state`: the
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
/// * [Student's t Distribution](https://en.wikipedia.org/wiki/Student%27s_t-distribution)
#[pyfunction(name = "rvs")]
#[pyo3(signature = (df, loc = 0.0, scale = 1.0, size = 1, random_state = None))]
pub fn rvs_py(py: Python<'_>, df: f64, loc: f64, scale: f64, size: usize, random_state: Option<u64>) -> PMFResult<PySeries> {
    let result: Vec<f64> = rvs_detach(py, size, || rvs(df, loc, scale, size, random_state))?;
    return Ok(vec_to_pyseries("t", result));
}

/// # Probability Density Function [pdf]
/// Computes the Probability Density Function (PDF) of the Student's t-distribution
/// parameterized by degrees of freedom (`df`), location (`loc`), and scale (`scale`).
///
/// The Student's t-distribution is a continuous probability distribution that arises when
/// estimating the mean of a normally distributed population in situations where the sample size
/// is small and the population standard deviation is unknown. It is symmetric and bell-shaped,
/// like the normal distribution, but has heavier tails, meaning it is more prone to producing
/// values that fall far from its mean. As the degrees of freedom (`df`) increase, the t-distribution
/// approaches the normal distribution.
/// 
/// ## Mathematical Definition
/// For a Student's t-distribution with `df` degrees of freedom, location `loc`, and scale `scale`,
/// the PDF is:
///
// tex: f(x\mid \nu,\mathrm{loc},\mathrm{scale})=\frac{\Gamma\left(\frac{\nu+1}{2}\right)}{\mathrm{scale}\sqrt{\nu\pi}\Gamma\left(\frac{\nu}{2}\right)}\left(1+\frac{1}{\nu}\left(\frac{x-\mathrm{loc}}{\mathrm{scale}}\right)^2\right)^{-\frac{\nu+1}{2}}
/// ![t.pdf(x, df, loc, scale)](https://codeberg.org/esuriddick/rustylab/raw/branch/main/images/equations/b770cc7b6f7c0ccb.svg)
/// 
/// ## Arguments
/// * `x` — Evaluation point of the PDF.
/// * `df` — Degrees of freedom (ν) of the distribution.
/// * `loc` — Location parameter of the distribution (default: 0).
/// * `scale` — Scale parameter of the distribution (default: 1).
/// 
/// ## Returns
/// The value of the PDF at `x` for a Student's t-distribution with degrees of freedom `df`,
/// location `loc`, and scale `scale`.
/// 
/// ## Examples
/// ```
/// >>> from rustylab.stats import t
///
/// >>> t.pdf(0.0, 2.0)
/// 0.35355339059327373
///
/// >>> t.pdf(0.5, 7.0, 5.0, 10.0)
/// 0.03434868995251069
///
/// >>> t.pdf(-1.0, 20.3, -2.5, 7.5)
/// 0.05145146041556034
/// ```
/// 
/// ## References
/// * [Student's t-distribution](https://en.wikipedia.org/wiki/Student's_t-distribution)
/// * [Probability Density Function](https://en.wikipedia.org/wiki/Probability_density_function)
#[pyfunction(name = "pdf")]
#[pyo3(signature = (x, df, loc = Arg::Scalar(0.0), scale = Arg::Scalar(1.0)))]
#[pyo3(text_signature = "(x, df, loc=0.0, scale=1.0)")]
pub fn pdf_py(py: Python<'_>, x: Arg<f64>, df: Arg<f64>, loc: Arg<f64>, scale: Arg<f64>) -> PyResult<Py<PyAny>> {
    broadcast4(py, x, df, loc, scale, pdf)
}

/// # Cumulative Distribution Function [cdf]
/// Computes the Cumulative Distribution Function (CDF) of the Student's t-distribution,
/// parameterized by degrees of freedom (`df`).
///
/// The CDF of the Student's t-distribution gives the probability that a random variable drawn from
/// the distribution is less than or equal to a value `x`. The Student's t-distribution is a continuous
/// probability distribution characterized by its bell-shaped curve, which is symmetric but heavier-tailed
/// than the normal distribution, especially for small degrees of freedom.
///
/// 
/// ## Mathematical Definition
/// For a Student's t-distribution with `df` degrees of freedom, location `loc`, and scale `scale`, the CDF is:
///
// tex: F(x\mid \nu,\mathrm{loc},\mathrm{scale})=\int_{-\infty}^{\frac{x-\mathrm{loc}}{\mathrm{scale}}}\frac{\Gamma\left(\frac{\nu+1}{2}\right)}{\sqrt{\nu\pi}\Gamma\left(\frac{\nu}{2}\right)}\left(1+\frac{t^{2}}{\nu}\right)^{-\frac{\nu+1}{2}}dt
/// ![t.cdf(x, df, loc, scale)](https://codeberg.org/esuriddick/rustylab/raw/branch/main/images/equations/a8f83180a007ab92.svg)
/// 
/// ## Arguments
/// * `x` — Evaluation point of the CDF.
/// * `df` — Degrees of freedom (ν) of the distribution.
/// * `loc` — Location parameter of the distribution (default: 0).
/// * `scale` — Scale parameter of the distribution (default: 1).
/// 
/// ## Returns
/// The value of the CDF at `x` for a Student's t-distribution with `df` degrees of freedom,
/// location `loc`, and scale `scale`.
/// 
/// ## Examples
/// ```
/// >>> from rustylab.stats import t
///
/// >>> t.cdf(0.0, 2.0)
/// 0.5
///
/// >>> t.cdf(0.5, 7.0, 5.0, 10.0)
/// 0.33315776110271156
///
/// >>> t.cdf(-1.0, 20.3, -2.5, 7.5)
/// 0.5782647335171969
/// ```
/// 
/// ## References
/// * [Student's t-distribution](https://en.wikipedia.org/wiki/Student's_t-distribution)
/// * [Cumulative Distribution Function](https://en.wikipedia.org/wiki/Cumulative_distribution_function)
/// * [Incomplete Beta Function](https://en.wikipedia.org/wiki/Beta_function#Incomplete_beta_function)
#[pyfunction(name = "cdf")]
#[pyo3(signature = (x, df, loc = Arg::Scalar(0.0), scale = Arg::Scalar(1.0)))]
#[pyo3(text_signature = "(x, df, loc=0.0, scale=1.0)")]
pub fn cdf_py(py: Python<'_>, x: Arg<f64>, df: Arg<f64>, loc: Arg<f64>, scale: Arg<f64>) -> PyResult<Py<PyAny>> {
    broadcast4(py, x, df, loc, scale, cdf)
}

/// # Survival Function [sf]
/// Computes the Survival Function (SF) of the Student's t-distribution,
/// parameterized by degrees of freedom (`df`).
///
/// The Survival Function (SF) of the Student's t-distribution gives the probability that a random variable drawn from
/// the distribution is **greater than** a value `x`. The Student's t-distribution is a continuous
/// probability distribution characterized by its bell-shaped curve, which is symmetric but heavier-tailed
/// than the normal distribution, especially for small degrees of freedom.
/// 
/// ## Mathematical Definition
/// For a Student's t-distribution with `df` degrees of freedom, location `loc`, and scale `scale`, the SF is:
///
// tex: S(x\mid \nu,\mathrm{loc},\mathrm{scale})=1-F(x\mid \nu,\mathrm{loc},\mathrm{scale})=\int_{\frac{x-\mathrm{loc}}{\mathrm{scale}}}^{\infty}\frac{\Gamma\left(\frac{\nu+1}{2}\right)}{\sqrt{\nu\pi}\Gamma\left(\frac{\nu}{2}\right)}\left(1+\frac{t^{2}}{\nu}\right)^{-\frac{\nu+1}{2}}dt
/// ![t.sf(x, df, loc, scale)](https://codeberg.org/esuriddick/rustylab/raw/branch/main/images/equations/3312b1583c89cf21.svg)
/// 
/// ## Arguments
/// * `x` — Evaluation point of the SF.
/// * `df` — Degrees of freedom (ν) of the distribution.
/// * `loc` — Location parameter of the distribution (default: 0).
/// * `scale` — Scale parameter of the distribution (default: 1).
/// 
/// ## Returns
/// The value of the SF at `x` for a Student's t-distribution with `df` degrees of freedom,
/// location `loc`, and scale `scale`.
/// 
/// ## Examples
/// ```
/// >>> from rustylab.stats import t
///
/// >>> t.sf(0.0, 2.0)
/// 0.5
///
/// >>> t.sf(0.5, 7.0, 5.0, 10.0)
/// 0.6668422388972884
///
/// >>> t.sf(-1.0, 20.3, -2.5, 7.5)
/// 0.4217352664828031
/// ```
/// 
/// ## References
/// * [Student's t-distribution](https://en.wikipedia.org/wiki/Student's_t-distribution)
/// * [Survival Function](https://en.wikipedia.org/wiki/Survival_function)
/// * [Incomplete Beta Function](https://en.wikipedia.org/wiki/Beta_function#Incomplete_beta_function)
#[pyfunction(name = "sf")]
#[pyo3(signature = (x, df, loc = Arg::Scalar(0.0), scale = Arg::Scalar(1.0)))]
#[pyo3(text_signature = "(x, df, loc=0.0, scale=1.0)")]
pub fn sf_py(py: Python<'_>, x: Arg<f64>, df: Arg<f64>, loc: Arg<f64>, scale: Arg<f64>) -> PyResult<Py<PyAny>> {
    broadcast4(py, x, df, loc, scale, sf)
}

/// # Percent-Point Function [ppf]
/// Computes the Percent Point Function (PPF), also known as the quantile function, of the
/// Student's t-distribution, parameterized by degrees of freedom (`df`), location (`loc`), and scale (`scale`).
///
/// The PPF of a Student's t-distribution gives the value `x` such that the probability of a random
/// variable drawn from the distribution being less than or equal to `x` is `q`. The Student's t-distribution
/// is a continuous probability distribution characterized by its symmetric, bell-shaped curve, which
/// has heavier tails than the normal distribution. It is commonly used in hypothesis testing and
/// confidence interval estimation when the sample size is small.
/// 
/// ## Mathematical Definition
/// For a Student's t-distribution with `df` degrees of freedom, location `loc`, and scale `scale`, the PPF is:
///
// tex: F^{-1}(q\mid\nu,\mathrm{loc},\mathrm{scale})=\inf\{x\in\mathbb{R}:P(X\leq x)\geq q\}
/// ![t.ppf(q, df, loc, scale)](https://codeberg.org/esuriddick/rustylab/raw/branch/main/images/equations/e4858dbc0a57284c.svg)
/// 
/// ## Arguments
/// * `q` — Target cumulative probability.
/// * `df` — Degrees of freedom (ν) of the distribution.
/// * `loc` — Location parameter of the distribution (default: 0).
/// * `scale` — Scale parameter of the distribution (default: 1).
/// 
/// ## Returns
/// The value `x` such that `P(X ≤ x) = q` for a Student's t-distribution with degrees of freedom `df`,
/// location `loc`, and scale `scale`. Returns `-∞` when `q = 0` and `+∞` when `q = 1`.
/// 
/// ## Examples
/// ```
/// >>> from rustylab.stats import t
///
/// >>> t.ppf(0.5, 2.0)
/// 0.0
///
/// >>> t.ppf(0.3331577611027119, 7.0, 5.0, 10.0)
/// 0.5000000000000082
///
/// >>> t.ppf(0.578264733517196, 20.3, -2.5, 7.5)
/// -1.0000000000000182
/// ```
/// 
/// ## References
/// * [Student's t-distribution](https://en.wikipedia.org/wiki/Student's_t-distribution)
/// * [Incomplete Beta Function](https://en.wikipedia.org/wiki/Beta_function#Incomplete_beta_function)
/// * [Algorithm 396: Student's t-Quantiles](https://doi.org/10.1145/355598.355600)
/// * [Sterbenz's lemma](https://en.wikipedia.org/wiki/Sterbenz_lemma)
/// * [Halley's method](https://en.wikipedia.org/wiki/Halley%27s_method)
/// * [Newton–Raphson method](https://en.wikipedia.org/wiki/Newton%27s_method)
#[pyfunction(name = "ppf")]
#[pyo3(signature = (q, df, loc = Arg::Scalar(0.0), scale = Arg::Scalar(1.0)))]
#[pyo3(text_signature = "(q, df, loc=0.0, scale=1.0)")]
pub fn ppf_py(py: Python<'_>, q: Arg<f64>, df: Arg<f64>, loc: Arg<f64>, scale: Arg<f64>) -> PyResult<Py<PyAny>> {
    broadcast4(py, q, df, loc, scale, ppf)
}

/// # Inverse Survival Function [isf]
/// Computes the Inverse Survival Function (ISF) of the Student's t-distribution,
/// parameterized by degrees of freedom (`df`), location (`loc`), and scale (`scale`).
///
/// The ISF is the inverse of the survival function: it returns the value `x` such that the
/// probability of a random variable drawn from the distribution being **greater than** `x`
/// equals `q`; equivalently `isf(q) = ppf(1 − q)`. Because the upper-tail probability `q` is
/// consumed directly rather than as `1 − q`, the ISF keeps full precision for very small
/// survival probabilities, where evaluating `ppf(1 − q)` would lose significant digits.
///
/// ## Mathematical Definition
/// For a Student's t-distribution with `df` degrees of freedom, location `loc`, and scale `scale`,
/// the ISF is:
///
// tex: S^{-1}(q\mid\nu,\mathrm{loc},\mathrm{scale})=F^{-1}(1-q\mid\nu,\mathrm{loc},\mathrm{scale})=\sup\{x\in\mathbb{R}:P(X>x)\geq q\}
/// ![t.isf(q, df, loc, scale)](https://codeberg.org/esuriddick/rustylab/raw/branch/main/images/equations/61107b3a160b658f.svg)
///
/// ## Arguments
/// * `q` — Target upper-tail (survival) probability.
/// * `df` — Degrees of freedom (ν) of the distribution.
/// * `loc` — Location parameter of the distribution (default: 0).
/// * `scale` — Scale parameter of the distribution (default: 1).
///
/// ## Returns
/// The value `x` such that `P(X > x) = q` for a Student's t-distribution with degrees of freedom `df`,
/// location `loc`, and scale `scale`. Returns `+∞` when `q = 0` and `-∞` when `q = 1`.
///
/// ## Examples
/// ```
/// >>> from rustylab.stats import t
///
/// >>> t.isf(0.5, 2.0)
/// 0.0
///
/// >>> t.isf(0.6668422388972883, 7.0, 5.0, 10.0)
/// 0.5000000000000021
///
/// >>> t.isf(1e-12, 7.0)
/// 104.02182926264722
/// ```
///
/// ## References
/// * [Student's t-distribution](https://en.wikipedia.org/wiki/Student's_t-distribution)
/// * [Survival Function](https://en.wikipedia.org/wiki/Survival_function)
/// * [Incomplete Beta Function](https://en.wikipedia.org/wiki/Beta_function#Incomplete_beta_function)
/// * [Algorithm 396: Student's t-Quantiles](https://doi.org/10.1145/355598.355600)
/// * [Sterbenz's lemma](https://en.wikipedia.org/wiki/Sterbenz_lemma)
/// * [Halley's method](https://en.wikipedia.org/wiki/Halley%27s_method)
/// * [Newton–Raphson method](https://en.wikipedia.org/wiki/Newton%27s_method)
#[pyfunction(name = "isf")]
#[pyo3(signature = (q, df, loc = Arg::Scalar(0.0), scale = Arg::Scalar(1.0)))]
#[pyo3(text_signature = "(q, df, loc=0.0, scale=1.0)")]
pub fn isf_py(py: Python<'_>, q: Arg<f64>, df: Arg<f64>, loc: Arg<f64>, scale: Arg<f64>) -> PyResult<Py<PyAny>> {
    broadcast4(py, q, df, loc, scale, isf)
}

/// # Median [median]
/// Computes the median of the Student's t-distribution, parameterized by
/// degrees of freedom (`df`), location (`loc`), and scale (`scale`).
///
/// By symmetry about `loc`, the median of the Student's t-distribution equals its
/// location parameter for every `df > 0`, regardless of whether the mean exists.
///
/// ## Mathematical Definition
/// For a Student's t-distribution with `df` degrees of freedom, location `loc`, and scale `scale`,
/// the median is:
///
// tex: m=\mathrm{loc}
/// ![t.median(df, loc, scale)](https://codeberg.org/esuriddick/rustylab/raw/branch/main/images/equations/89a2f1d038bdb43a.svg)
///
/// ## Arguments
/// * `df` — Degrees of freedom (ν) of the distribution.
/// * `loc` — Location parameter of the distribution (default: 0).
/// * `scale` — Scale parameter of the distribution (default: 1).
///
/// ## Returns
/// The median of the Student's t-distribution.
///
/// ## Examples
/// ```
/// >>> from rustylab.stats import t
///
/// >>> t.median(5.0)
/// 0.0
///
/// >>> t.median(10.0, 2.0, 3.0)
/// 2.0
///
/// >>> t.median(2.5, -1.0, 0.5)
/// -1.0
/// ```
///
/// ## References
/// * [Student's t-distribution](https://en.wikipedia.org/wiki/Student's_t-distribution)
/// * [Median](https://en.wikipedia.org/wiki/Median)
#[pyfunction(name = "median")]
#[pyo3(signature = (df, loc = Arg::Scalar(0.0), scale = Arg::Scalar(1.0)))]
#[pyo3(text_signature = "(df, loc=0.0, scale=1.0)")]
pub fn median_py(py: Python<'_>, df: Arg<f64>, loc: Arg<f64>, scale: Arg<f64>) -> PyResult<Py<PyAny>> {
    broadcast3(py, df, loc, scale, median)
}

/// # Mean [mean]
/// Computes the mean of the Student's t-distribution, parameterized by
/// degrees of freedom (`df`), location (`loc`), and scale (`scale`).
///
/// The mean of the Student's t-distribution exists only when `df > 1`, in which case
/// it equals the location parameter `loc`. For `df ≤ 1` the defining integral does not
/// converge and the mean is undefined.
///
/// ## Mathematical Definition
/// For a Student's t-distribution with `df` degrees of freedom, location `loc`, and scale `scale`,
/// the mean is:
///
// tex: \mathbb{E}[X]=\mathrm{loc},\quad\nu>1
/// ![t.mean(df, loc, scale)](https://codeberg.org/esuriddick/rustylab/raw/branch/main/images/equations/e8d35587d6fe6a2b.svg)
///
/// ## Arguments
/// * `df` — Degrees of freedom (ν) of the distribution.
/// * `loc` — Location parameter of the distribution (default: 0).
/// * `scale` — Scale parameter of the distribution (default: 1).
///
/// ## Returns
/// The mean of the Student's t-distribution: `loc` when `df > 1`, otherwise `NaN` (undefined).
///
/// ## Examples
/// ```
/// >>> from rustylab.stats import t
///
/// >>> t.mean(5.0)
/// 0.0
///
/// >>> t.mean(10.0, 2.0, 3.0)
/// 2.0
///
/// >>> t.mean(0.5, 3.0)
/// nan
/// ```
///
/// ## References
/// * [Student's t-distribution](https://en.wikipedia.org/wiki/Student's_t-distribution)
/// * [Expected Value](https://en.wikipedia.org/wiki/Expected_value)
#[pyfunction(name = "mean")]
#[pyo3(signature = (df, loc = Arg::Scalar(0.0), scale = Arg::Scalar(1.0)))]
#[pyo3(text_signature = "(df, loc=0.0, scale=1.0)")]
pub fn mean_py(py: Python<'_>, df: Arg<f64>, loc: Arg<f64>, scale: Arg<f64>) -> PyResult<Py<PyAny>> {
    broadcast3(py, df, loc, scale, mean)
}

/// # Variance [var]
/// Computes the variance of the Student's t-distribution, parameterized by
/// degrees of freedom (`df`), location (`loc`), and scale (`scale`).
///
/// The variance depends on the degrees of freedom: it is finite only for `df > 2`,
/// infinite for `1 < df ≤ 2` (heavy tails), and undefined for `df ≤ 1`.
///
/// ## Mathematical Definition
/// For a Student's t-distribution with `df` degrees of freedom and scale `scale`,
/// the variance is:
///
// tex: \sigma^2(X)=\begin{cases}\mathrm{scale}^2\dfrac{\nu}{\nu-2}, & \nu>2\\[2mm]+\infty, & 1<\nu\leq2\\[2mm]\text{undefined}, & \nu\leq1\end{cases}
/// ![t.var(df, loc, scale)](https://codeberg.org/esuriddick/rustylab/raw/branch/main/images/equations/c4daf4af01e749c4.svg)
///
/// ## Arguments
/// * `df` — Degrees of freedom (ν) of the distribution.
/// * `loc` — Location parameter of the distribution (default: 0).
/// * `scale` — Scale parameter of the distribution (default: 1).
///
/// ## Returns
/// The variance of the Student's t-distribution: `scale² · ν/(ν−2)` when `df > 2`,
/// `+∞` when `1 < df ≤ 2`, and `NaN` (undefined) when `df ≤ 1`.
///
/// ## Examples
/// ```
/// >>> from rustylab.stats import t
///
/// >>> t.var(5.0)
/// 1.6666666666666667
///
/// >>> t.var(2.5, 3.0, 2.0)
/// 20.0
///
/// >>> t.var(1.5)
/// inf
/// ```
///
/// ## References
/// * [Student's t-distribution](https://en.wikipedia.org/wiki/Student's_t-distribution)
/// * [Variance](https://en.wikipedia.org/wiki/Variance)
#[pyfunction(name = "var")]
#[pyo3(signature = (df, loc = Arg::Scalar(0.0), scale = Arg::Scalar(1.0)))]
#[pyo3(text_signature = "(df, loc=0.0, scale=1.0)")]
pub fn var_py(py: Python<'_>, df: Arg<f64>, loc: Arg<f64>, scale: Arg<f64>) -> PyResult<Py<PyAny>> {
    broadcast3(py, df, loc, scale, var)
}

/// # Standard Deviation [std]
/// Computes the standard deviation of the Student's t-distribution, parameterized by
/// degrees of freedom (`df`), location (`loc`), and scale (`scale`).
///
/// The standard deviation is the square root of the variance, and follows the same
/// existence conditions: finite only for `df > 2`, infinite for `1 < df ≤ 2`, and
/// undefined for `df ≤ 1`.
///
/// ## Mathematical Definition
/// For a Student's t-distribution with `df` degrees of freedom and scale `scale`,
/// the standard deviation is:
///
// tex: \sigma(X)=\begin{cases}\mathrm{scale}\sqrt{\dfrac{\nu}{\nu-2}}, & \nu>2\\[2mm]+\infty, & 1<\nu\leq2\\[2mm]\text{undefined}, & \nu\leq1\end{cases}
/// ![t.std(df, loc, scale)](https://codeberg.org/esuriddick/rustylab/raw/branch/main/images/equations/30a9144704537f19.svg)
///
/// ## Arguments
/// * `df` — Degrees of freedom (ν) of the distribution.
/// * `loc` — Location parameter of the distribution (default: 0).
/// * `scale` — Scale parameter of the distribution (default: 1).
///
/// ## Returns
/// The standard deviation of the Student's t-distribution: `scale · √(ν/(ν−2))` when `df > 2`,
/// `+∞` when `1 < df ≤ 2`, and `NaN` (undefined) when `df ≤ 1`.
///
/// ## Examples
/// ```
/// >>> from rustylab.stats import t
///
/// >>> t.std(5.0)
/// 1.2909944487358056
///
/// >>> t.std(2.5, 3.0, 2.0)
/// 4.47213595499958
///
/// >>> t.std(1.5)
/// inf
/// ```
///
/// ## References
/// * [Student's t-distribution](https://en.wikipedia.org/wiki/Student's_t-distribution)
/// * [Standard Deviation](https://en.wikipedia.org/wiki/Standard_deviation)
#[pyfunction(name = "std")]
#[pyo3(signature = (df, loc = Arg::Scalar(0.0), scale = Arg::Scalar(1.0)))]
#[pyo3(text_signature = "(df, loc=0.0, scale=1.0)")]
pub fn std_py(py: Python<'_>, df: Arg<f64>, loc: Arg<f64>, scale: Arg<f64>) -> PyResult<Py<PyAny>> {
    broadcast3(py, df, loc, scale, std)
}

/// # Confidence Interval [interval]
/// Computes the central confidence interval of the Student's t-distribution, parameterized by
/// degrees of freedom (`df`), location (`loc`), and scale (`scale`).
///
/// ## Mathematical Definition
/// For a Student's t-distribution with `df` degrees of freedom, location `loc`, and scale `scale`,
/// the central confidence interval at confidence level `confidence` is:
///
// tex: [L,U]=\left[F^{-1}\!\left(\tfrac{\alpha}{2}\mid \nu,\mathrm{loc},\mathrm{scale}\right),F^{-1}\!\left(1-\tfrac{\alpha}{2}\mid \nu,\mathrm{loc},\mathrm{scale}\right)\right],\quad\alpha=1-\mathrm{confidence}
/// ![t.interval(confidence, df, loc, scale)](https://codeberg.org/esuriddick/rustylab/raw/branch/main/images/equations/0ccf45eb758bc2b8.svg)
///
/// Where `F⁻¹(q | ν, loc, scale)` is the Student's t-distribution quantile function (PPF).
///
/// ## Arguments
/// * `confidence` — Desired confidence level in `[0, 1]`.
/// * `df` — Degrees of freedom (ν) of the distribution.
/// * `loc` — Location parameter of the distribution (default: 0).
/// * `scale` — Scale parameter of the distribution (default: 1).
///
/// ## Returns
/// A tuple `(L, U)` representing the lower and upper bounds of the
/// central confidence interval for the Student's t-distribution.
///
/// ## Examples
/// ```
/// >>> from rustylab.stats import t
///
/// >>> t.interval(0.95, 10.0)
/// (-2.228138851986274, 2.228138851986274)
///
/// >>> t.interval(0.99, 5.0, 5.0, 2.0)
/// (-3.064285967110454, 13.064285967110454)
///
/// >>> t.interval(0.90, 3.0, 0.0, 2.0)
/// (-4.706726869603648, 4.706726869603648)
/// ```
/// 
/// ## Expression
/// A struct column with fields `lower` and `upper`.
///
/// ## References
/// * [Student's t-distribution](https://en.wikipedia.org/wiki/Student's_t-distribution)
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
fn stats_t_rvs_expr(inputs: &[Series], kwargs: RvsKwargs) -> PolarsResult<Series> {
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
fn stats_t_pdf_expr(inputs: &[Series]) -> PolarsResult<Series> {
    broadcast4_series(inputs[0].name().as_str(), &inputs[0], &inputs[1], &inputs[2], &inputs[3], pdf)
}

#[polars_expr(output_type = Float64)]
fn stats_t_cdf_expr(inputs: &[Series]) -> PolarsResult<Series> {
    broadcast4_series(inputs[0].name().as_str(), &inputs[0], &inputs[1], &inputs[2], &inputs[3], cdf)
}

#[polars_expr(output_type = Float64)]
fn stats_t_sf_expr(inputs: &[Series]) -> PolarsResult<Series> {
    broadcast4_series(inputs[0].name().as_str(), &inputs[0], &inputs[1], &inputs[2], &inputs[3], sf)
}

#[polars_expr(output_type = Float64)]
fn stats_t_ppf_expr(inputs: &[Series]) -> PolarsResult<Series> {
    broadcast4_series(inputs[0].name().as_str(), &inputs[0], &inputs[1], &inputs[2], &inputs[3], ppf)
}

#[polars_expr(output_type = Float64)]
fn stats_t_isf_expr(inputs: &[Series]) -> PolarsResult<Series> {
    broadcast4_series(inputs[0].name().as_str(), &inputs[0], &inputs[1], &inputs[2], &inputs[3], isf)
}

#[polars_expr(output_type = Float64)]
fn stats_t_median_expr(inputs: &[Series]) -> PolarsResult<Series> {
    broadcast3_series(inputs[0].name().as_str(), &inputs[0], &inputs[1], &inputs[2], median)
}

#[polars_expr(output_type = Float64)]
fn stats_t_mean_expr(inputs: &[Series]) -> PolarsResult<Series> {
    broadcast3_series(inputs[0].name().as_str(), &inputs[0], &inputs[1], &inputs[2], mean)
}

#[polars_expr(output_type = Float64)]
fn stats_t_var_expr(inputs: &[Series]) -> PolarsResult<Series> {
    broadcast3_series(inputs[0].name().as_str(), &inputs[0], &inputs[1], &inputs[2], var)
}

#[polars_expr(output_type = Float64)]
fn stats_t_std_expr(inputs: &[Series]) -> PolarsResult<Series> {
    broadcast3_series(inputs[0].name().as_str(), &inputs[0], &inputs[1], &inputs[2], std)
}

#[polars_expr(output_type = Float64)]
fn stats_t_interval_low_expr(inputs: &[Series]) -> PolarsResult<Series> {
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
fn stats_t_interval_high_expr(inputs: &[Series]) -> PolarsResult<Series> {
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
