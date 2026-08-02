//-----------------------------------------------------------------------------#
// ---- CRATES (PYTHON)
//-----------------------------------------------------------------------------#
use pyo3::prelude::*;
use polars::prelude::*;
use pyo3_polars::PySeries;
use crate::pyerr::{PMFError, PMFResult};

//-----------------------------------------------------------------------------#
// ---- CRATES (RUST)
//-----------------------------------------------------------------------------#
use core::f64::{INFINITY, NEG_INFINITY, EPSILON, NAN, consts::FRAC_PI_2};
use rayon::prelude::*;
use fastrand::Rng;
use crate::constants::CHUNK_SIZE;
use crate::optimize::newton::newton;
use crate::special::{betainc::betainc, betaincinv::betaincinv, betainccinv::betainccinv, lbeta::lbeta};
use crate::utils::{splitmix64, ziggurat_normal, marsaglia_tsang_gamma};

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
    let result: f64 = if scale == INFINITY {
        0.0
    } else {
        let t: f64 = (x - loc) / scale;
        let log_norm: f64 = df.ln().mul_add(-0.5, -lbeta(df / 2.0, 0.5)?);
        let log_term: f64 = if t.abs() > 1e154 {
            2.0 * t.abs().ln() - df.ln()
        } else {
            (t * t / df).ln_1p()
        };
        let mult: f64 = -((df + 1.0) / 2.0) * log_term;
        (log_norm + mult).exp() / scale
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
    let result: f64 = if scale == INFINITY {
        0.0
    } else {
        let z:  f64 = (x - loc) / scale;
        let a:  f64 = df / 2.0;
        let zz: f64 = z * z;
        // Feed the incomplete beta the argument that is ≤ ½ (far from 1) so it never
        // reconstructs 1 − arg from a rounded near-1 value (the source of the error).
        if zz < df {
            // Central region: u = z²/(z²+df) is the small, full-precision argument.
            let u: f64 = zz / (zz + df);
            let g: f64 = 0.5 * betainc(0.5, a, u, true)?; // ½·I_u(½, ν/2)
            if z > 0.0 { 0.5 + g } else { 0.5 - g }
        } else {
            // Tail region: t = df/(z²+df) is the small argument.
            let t: f64 = df / (zz + df);
            let f: f64 = 0.5 * betainc(a, 0.5, t, true)?;   // ½·I_t(ν/2, ½)
            if z > 0.0 { 1.0 - f } else { f }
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
    let result: f64 = if scale == INFINITY {
        0.0
    } else {
        let z:  f64 = (x - loc) / scale;
        let a:  f64 = df / 2.0;
        let zz: f64 = z * z;
        if zz < df {
            let u: f64 = zz / (zz + df);
            let g: f64 = 0.5 * betainc(0.5, a, u, true)?; // ½·I_u(½, ν/2)
            if z > 0.0 { 0.5 - g } else { 0.5 + g }
        } else {
            let t: f64 = df / (zz + df);
            let f: f64 = 0.5 * betainc(a, 0.5, t, true)?;   // ½·I_t(ν/2, ½)
            if z > 0.0 { f } else { 1.0 - f }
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
    let g = |x: f64, _: &()| -> f64 { sf(x, df, 0.0, 1.0).unwrap_or(NAN) - target };
    // g'(x)  = −pdf(x)
    let gp = |x: f64, _: &()| -> f64 { -pdf(x, df, 0.0, 1.0).unwrap_or(NAN) };
    // g''(x) = −pdf'(x) = pdf(x)·(ν+1)·x / (ν + x²)
    let gpp = |x: f64, _: &()| -> f64 {
        pdf(x, df, 0.0, 1.0).unwrap_or(NAN) * (df + 1.0) * x / (df + x * x)
    };
    
    let refined: f64 = newton(
        g,               // func
        x,               // x0  — the incomplete-beta seed
        Some(gp),        // fprime  → enables Newton…
        (),              // args
        0.0,             // tol   (moot at maxiter = 1)
        1,               // maxiter = 1 → exactly one step
        Some(gpp),       // fprime2 → …promotes to Halley
        None,            // x1  (secant seed, unused)
        0.0,             // rtol  (moot at maxiter = 1)
        false,           // disp = false → return last iterate instead of Err
    )?;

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
        result = NEG_INFINITY;
    }
    else if q == 1.0 {
        result = INFINITY;
    }
    else if scale == INFINITY {
        if q > 0.5 {
            result = INFINITY;
        } else {
            result = -INFINITY;
        }
    }

    else {
        let sign: f64   = if q > 0.5 { 1.0 } else { -1.0 };
        let target: f64 = if q > 0.5 { 1.0 - q } else { q };  // tail probability in (0, 0.5)
        let p: f64      = 2.0 * target;                       // two-tail probability in (0, 1)

        // df = 1: exact closed form  t = cot(p·π/2) = tan((1 − p)·π/2)
        if (df - 1.0).abs() < EPSILON {
            let t1: f64 = if p <= 0.5 {
                (p * FRAC_PI_2).tan().recip()
            } else {
                ((1.0 - p) * FRAC_PI_2).tan()
            };
            result = (sign * scale).mul_add(t1, loc);
        }

        // df = 2: exact closed form  t = sqrt[2 / (p·(2−p)) − 2] = sqrt[2·(1 − p)² / (p·(2 − p))]
        else if (df - 2.0).abs() < EPSILON {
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
                sign * INFINITY                 // true quantile overflows f64; ±∞ is correct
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
        result = INFINITY;
    }
    else if q == 1.0 {
        result = NEG_INFINITY;
    }
    else if scale == INFINITY {
        if q < 0.5 {
            result = INFINITY;
        } else {
            result = -INFINITY;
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
        if (df - 1.0).abs() < EPSILON {
            let t1: f64 = if p <= 0.5 {
                (p * FRAC_PI_2).tan().recip()
            } else {
                ((1.0 - p) * FRAC_PI_2).tan()
            };
            result = (sign * scale).mul_add(t1, loc);
        }

        // df = 2: exact closed form  t = sqrt[2 / (p·(2−p)) − 2] = sqrt[2·(1 − p)² / (p·(2 − p))]
        else if (df - 2.0).abs() < EPSILON {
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
                sign * INFINITY                 // true quantile overflows f64; ±∞ is correct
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
        NAN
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
        INFINITY
    } else {
        NAN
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
        INFINITY
    } else {
        NAN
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
    let upper_q: f64 = (1.0 + confidence) / 2.0;
    let lower: f64 = ppf(lower_q, df, loc, scale)?;
    let upper: f64 = ppf(upper_q, df, loc, scale)?;
    let result: (f64, f64) = (lower, upper);

    // Output(s)
    return Ok(result);
}

// PYTHON
//-----------------------------------------------------------------------------#
/// # rvs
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
/// ## References
/// * [Student's t Distribution](https://en.wikipedia.org/wiki/Student%27s_t-distribution)
#[pyfunction(name = "rvs")]
#[pyo3(signature = (df, loc = 0.0, scale = 1.0, size = 1, random_state = None))]
pub fn rvs_py(df: f64, loc: f64, scale: f64, size: usize, random_state: Option<u64>) -> PMFResult<PySeries> {
    let result: Vec<f64> = rvs(df, loc, scale, size, random_state)?;
    let s: Series = Float64Chunked::from_vec("t".into(), result).into_series();
    return Ok(PySeries(s));
}

/// # pdf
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
/// ![t.pdf(x, df, loc, scale)](https://latex.codecogs.com/svg.image?f(x%7C%5Cnu,loc,scale)=%5Cfrac%7B%5CGamma%5Cleft(%5Cfrac%7B%5Cnu&plus;1%7D%7B2%7D%5Cright)%7D%7Bscale%5Csqrt%7B%5Cnu%5Cpi%7D%5CGamma%5Cleft(%5Cfrac%7B%5Cnu%7D%7B2%7D%5Cright)%7D%5Cleft(1&plus;%5Cfrac%7B1%7D%7B%5Cnu%7D%5Cleft(%5Cfrac%7Bx-loc%7D%7Bscale%7D%5Cright)%5E2%5Cright)%5E%7B-%5Cfrac%7B%5Cnu&plus;1%7D%7B2%7D%7D)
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
/// 0.3535533905932742
///
/// >>> t.pdf(0.5, 7.0, 5.0, 10.0)
/// 0.03434868995251074
///
/// >>> t.pdf(-1.0, 20.3, -2.5, 7.5)
/// 0.051451460415562485
/// ```
/// 
/// ## References
/// * [Student's t-distribution](https://en.wikipedia.org/wiki/Student's_t-distribution)
/// * [Probability Density Function](https://en.wikipedia.org/wiki/Probability_density_function)
#[pyfunction(name = "pdf")]
#[pyo3(signature = (x, df, loc = 0.0, scale = 1.0))]
pub fn pdf_py(x: f64, df: f64, loc: f64, scale: f64) -> PMFResult<f64> {
    pdf(x, df, loc, scale)
}

/// # cdf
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
/// ![t.cdf(x, df, loc, scale)](https://latex.codecogs.com/svg.image?F(x%7C%5Cnu,loc,scale)=%5Cint_%7B-%5Cinfty%7D%5E%7B%5Cfrac%7Bx-loc%7D%7Bscale%7D%7D%5Cfrac%7B%5CGamma%5Cleft(%5Cfrac%7B%5Cnu&plus;1%7D%7B2%7D%5Cright)%7D%7B%5Csqrt%7B%5Cnu%5Cpi%7D%5CGamma%5Cleft(%5Cfrac%7B%5Cnu%7D%7B2%7D%5Cright)%7D%5Cleft(1&plus;%5Cfrac%7Bt%5E%7B2%7D%7D%7B%5Cnu%7D%5Cright)%5E%7B-%5Cfrac%7B%5Cnu&plus;1%7D%7B2%7D%7Ddt)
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
#[pyo3(signature = (x, df, loc = 0.0, scale = 1.0))]
pub fn cdf_py(x: f64, df: f64, loc: f64, scale: f64) -> PMFResult<f64> {
    cdf(x, df, loc, scale)
}

/// # sf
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
/// ![t.sf(x, df, loc, scale)](https://latex.codecogs.com/svg.image?S(x%7C%5Cnu,loc,scale)=1-F(x%7C%5Cnu,loc,scale)=%5Cint_%7B%5Cfrac%7Bx-loc%7D%7Bscale%7D%7D%5E%7B%5Cinfty%7D%5Cfrac%7B%5CGamma%5Cleft(%5Cfrac%7B%5Cnu&plus;1%7D%7B2%7D%5Cright)%7D%7B%5Csqrt%7B%5Cnu%5Cpi%7D%5CGamma%5Cleft(%5Cfrac%7B%5Cnu%7D%7B2%7D%5Cright)%7D%5Cleft(1&plus;%5Cfrac%7Bt%5E%7B2%7D%7D%7B%5Cnu%7D%5Cright)%5E%7B-%5Cfrac%7B%5Cnu&plus;1%7D%7B2%7D%7Ddt)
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
#[pyo3(signature = (x, df, loc = 0.0, scale = 1.0))]
pub fn sf_py(x: f64, df: f64, loc: f64, scale: f64) -> PMFResult<f64> {
    sf(x, df, loc, scale)
}

/// # ppf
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
/// ![t.ppf(q, df, loc, scale)](https://latex.codecogs.com/svg.image?F%5E%7B-1%7D(q%7C%5Cnu,loc,scale)=%5Cinf%5C%7Bk%5Cin%5Cmathbb%7BR%7D:P(X%5Cleq%20k)%5Cgeq%20q%5C%7D)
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
/// -1.000000000000018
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
#[pyo3(signature = (q, df, loc = 0.0, scale = 1.0))]
pub fn ppf_py(q: f64, df: f64, loc: f64, scale: f64) -> PMFResult<f64> {
    ppf(q, df, loc, scale)
}

/// # isf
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
/// ![t.isf(q, df, loc, scale)](https://latex.codecogs.com/svg.image?S%5E%7B-1%7D(q%7C%5Cnu,loc,scale)=F%5E%7B-1%7D(1-q%7C%5Cnu,loc,scale)=%5Csup%5C%7Bk%5Cin%5Cmathbb%7BR%7D:P(X%3Ek)%5Cgeq%20q%5C%7D)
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
#[pyo3(signature = (q, df, loc = 0.0, scale = 1.0))]
pub fn isf_py(q: f64, df: f64, loc: f64, scale: f64) -> PMFResult<f64> {
    isf(q, df, loc, scale)
}

/// # median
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
/// ![t.median(df, loc, scale)](https://latex.codecogs.com/svg.image?%20m=loc)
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
#[pyo3(signature = (df, loc = 0.0, scale = 1.0))]
pub fn median_py(df: f64, loc: f64, scale: f64) -> PMFResult<f64> {
    median(df, loc, scale)
}

/// # mean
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
/// ![t.mean(df, loc, scale)](https://latex.codecogs.com/svg.image?%5Cmathbb%7BE%7D%5BX%5D=loc,%5Cquad%5Cnu%3E1)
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
#[pyo3(signature = (df, loc = 0.0, scale = 1.0))]
pub fn mean_py(df: f64, loc: f64, scale: f64) -> PMFResult<f64> {
    mean(df, loc, scale)
}

/// # var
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
/// ![t.var(df, loc, scale)](https://latex.codecogs.com/svg.image?%5Csigma%5E2(X)=%5Cbegin%7Bcases%7Dscale%5E2%5Cdfrac%7B%5Cnu%7D%7B%5Cnu-2%7D&%5Cnu%3E2%5C%5C%5B2mm%5D&plus;%5Cinfty&1%3C%5Cnu%5Cleq2%5C%5C%5B2mm%5D%5Ctext%7Bundefined%7D&%5Cnu%5Cleq1%5Cend%7Bcases%7D)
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
#[pyo3(signature = (df, loc = 0.0, scale = 1.0))]
pub fn var_py(df: f64, loc: f64, scale: f64) -> PMFResult<f64> {
    var(df, loc, scale)
}

/// # std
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
/// ![t.std(df, loc, scale)](https://latex.codecogs.com/svg.image?%5Csigma(X)=%5Cbegin%7Bcases%7Dscale%5Csqrt%7B%5Cdfrac%7B%5Cnu%7D%7B%5Cnu-2%7D%7D&%5Cnu%3E2%5C%5C%5B2mm%5D&plus;%5Cinfty&1%3C%5Cnu%5Cleq2%5C%5C%5B2mm%5D%5Ctext%7Bundefined%7D&%5Cnu%5Cleq1%5Cend%7Bcases%7D)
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
#[pyo3(signature = (df, loc = 0.0, scale = 1.0))]
pub fn std_py(df: f64, loc: f64, scale: f64) -> PMFResult<f64> {
    std(df, loc, scale)
}

/// # interval
/// Computes the central confidence interval of the Student's t-distribution, parameterized by
/// degrees of freedom (`df`), location (`loc`), and scale (`scale`).
///
/// ## Mathematical Definition
/// For a Student's t-distribution with `df` degrees of freedom, location `loc`, and scale `scale`,
/// the central confidence interval at confidence level `confidence` is:
///
/// ![t.interval(confidence, df, loc, scale)](https://latex.codecogs.com/svg.image?%5BL,U%5D=%5Cleft%5BQ%5C!%5Cleft(%5Ctfrac%7B%5Calpha%7D%7B2%7D%5C,%5Cmiddle%7C%5C,%5Cnu,loc,scale%5Cright),Q%5C!%5Cleft(1-%5Ctfrac%7B%5Calpha%7D%7B2%7D%5C,%5Cmiddle%7C%5C,%5Cnu,loc,scale%5Cright)%5Cright%5D,%5Cquad%5Calpha=1-%5Ctext%7Bconfidence%7D)
///
/// Where `Q(q | ν, loc, scale)` is the Student's t-distribution quantile function (PPF).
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
/// (-4.706726869603648, 4.706726869603646)
/// ```
///
/// ## References
/// * [Student's t-distribution](https://en.wikipedia.org/wiki/Student's_t-distribution)
/// * [Confidence Interval](https://en.wikipedia.org/wiki/Confidence_interval)
/// * [Quantile Function](https://en.wikipedia.org/wiki/Quantile_function)
#[pyfunction(name = "interval")]
#[pyo3(signature = (confidence, df, loc = 0.0, scale = 1.0))]
pub fn interval_py(confidence: f64, df: f64, loc: f64, scale: f64) -> PMFResult<(f64, f64)> {
    interval(confidence, df, loc, scale)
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
