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
use crate::stats::prob_dists::beta::ln_gamma_std;
use crate::utils::{vec_to_pyseries, splitmix64, two_sum, dd_add, dd_sub, dd_mul, dd_ln};

//-----------------------------------------------------------------------------#
// ---- F DISTRIBUTION
//-----------------------------------------------------------------------------#

// RUST
//-----------------------------------------------------------------------------#
/// The pair `(u, v)` that a standardised F variate `y` maps onto, with `u + v = 1`.
///
///   u = dfn·y / (dfn·y + dfd),   v = dfd / (dfn·y + dfd)
///
/// `u` is exactly Beta(dfn/2, dfd/2) distributed, which is where every function in this
/// module gets its incomplete beta from, and `v` is the same statement read from the
/// other end. Both halves are formed by their *own* division rather than one of them as
/// `1 - other`: a number within an ulp of 1 has no significant digits left to complement,
/// and the whole reason for carrying both is that whichever one is small is then always
/// available at full relative precision. Every caller below branches on which of the two
/// is `<= ½` and hands that one over.
///
/// `dfn·y` overflows for `y` above ~1e308/dfn, where the true `v` is still perfectly
/// representable - 1e-160 at dfn = dfd = 1, y = 1e160 - so the overflow branch divides
/// through by `y` first and reads `u` off as the exact 1 it has already become.
fn standardise(y: f64, dfn: f64, dfd: f64) -> (f64, f64) {
    let t: f64 = dfn * y;

    if t.is_finite() {
        let d: f64 = t + dfd;
        (t / d, dfd / d)
    } else {
        (1.0, (dfd / dfn) / y)
    }
}

/// `(ln u, ln v)` for the pair from `standardise`, each as an unevaluated `(hi, lo)` pair
/// and each read off whichever of the two carries the information.
///
/// Same choice as the single-f64 spelling it replaces, for the same reason: once `v <= 1/2`
/// the value `u` has rounded towards 1 and its logarithm has thrown away every digit `v`
/// still holds - at v = 1e-17, `u.ln()` is a flat 0 against a true -1e-17, and that 0 is
/// then multiplied by the shape. The mirrored statement holds for `ln v`.
///
/// The complement is formed as `two_sum(1.0, -v)`, which is *exact*: the pair it returns is
/// the true `1 - v` to the last bit, so `dd_ln` sees a better argument than `ln_1p` could
/// have been handed, and the half-ulp of 1 never enters.
fn log_pair_dd(u: f64, v: f64) -> ((f64, f64), (f64, f64)) {
    let ln_u: (f64, f64) = if v <= 0.5 { dd_ln(two_sum(1.0, -v)) } else { dd_ln((u, 0.0)) };
    let ln_v: (f64, f64) = if u <= 0.5 { dd_ln(two_sum(1.0, -u)) } else { dd_ln((v, 0.0)) };

    return (ln_u, ln_v);
}

/// One standard F draw from an already-seeded generator.
///
/// X ~ F(dfn, dfd) is `(χ²(dfn)/dfn) / (χ²(dfd)/dfd)`, and χ²(k) is 2·Gamma(k/2, 1), so
/// the two factors of 2 cancel and the ratio is `(dfd/dfn)·G1/G2` with G1 ~ Gamma(a, 1),
/// G2 ~ Gamma(b, 1). Exact for every real `dfn, dfd > 0`, including non-integer ones.
///
/// The ratio is formed in log space for the same reason `beta::rvs` forms its own that
/// way: for a shape well below 1 the gamma variate itself underflows to exactly 0 - the
/// boosted form is `marsaglia_tsang_gamma(a + 1)·U^(1/a)` and `U^(1/a)` is subnormal long
/// before `a` reaches its smallest legal value - so the linear ratio would be `0/0`.
///
/// The two draws are taken from the same generator, in the same order, as `beta::rvs`
/// takes them.
fn standard_draw(a: f64, b: f64, c: f64, ln_c: f64, rng: &mut Rng) -> f64 {
    let l1: f64 = ln_gamma_std(a, rng);
    let l2: f64 = ln_gamma_std(b, rng);
    let d:  f64 = l1 - l2;
    let r:  f64 = d.exp();

    // The bare ratio has left the f64 range, yet `c·exp(d)` need not have: fold the
    // constant into the exponent, where it costs one rounding of `ln c`. The test is on the
    // *product* rather than on `r` alone - `r` is routinely finite and positive while `c·r`
    // is 0 or infinite - and it is only paid where the alternative is a flat 0 or infinity,
    // the same way `pdf` folds `scale`.
    let p: f64 = c * r;

    if p > 0.0 && p.is_finite() {
        p
    } else {
        (d + ln_c).exp()
    }
}

pub fn rvs(dfn: f64, dfd: f64, loc: f64, scale: f64, size: usize, random_state: Option<u64>) -> PMFResult<Vec<f64>> {
    // Input(s)
    if dfn <= 0.0 || !(dfn.is_finite()) {
        return Err(PMFError::value("Parameter 'dfn' must be > 0 and finite."));
    }

    if dfd <= 0.0 || !(dfd.is_finite()) {
        return Err(PMFError::value("Parameter 'dfd' must be > 0 and finite."));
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
        let a:      f64 = dfn / 2.0;  // Numerator shape
        let b:      f64 = dfd / 2.0;  // Denominator shape
        let c:      f64 = dfd / dfn;  // = b/a, the constant of the gamma ratio
        // `dfd.ln() - dfn.ln()`, not `c.ln()`: `c` itself overflows for widely separated
        // degrees of freedom, and an infinite `ln_c` poisons the very branch below that
        // exists to rescue a ratio which has left the f64 range.
        let ln_c: f64 = dfd.ln() - dfn.ln();

        let base_seed: u64 = random_state.unwrap_or_else(|| fastrand::u64(..));
        result = vec![0.0_f64; size];
        result
            .par_chunks_mut(CHUNK_SIZE)
            .enumerate()
            .for_each(|(chunk_idx, chunk)| {
                let seed: u64 = splitmix64(base_seed.wrapping_add(chunk_idx as u64));
                let mut rng: Rng = Rng::with_seed(seed);
                for val in chunk.iter_mut() {
                    *val = standard_draw(a, b, c, ln_c, &mut rng).mul_add(scale, loc);
                }
            });
    }

    // Output(s)
    return Ok(result);
}

/// One F draw, keyed by `index` rather than by position in a stream.
///
/// The value depends only on this row's own `(dfn, dfd, loc, scale, base_seed, index)`, so
/// it survives however Polars splits, reorders or slices the column - and it does split:
/// under the streaming engine an elementwise plugin is called once per morsel, out of
/// order. `splitmix64` is a bijection, so distinct indices give distinct, decorrelated
/// seeds.
///
/// The two gamma variates are drawn from the *same* generator, in the same order as
/// `rvs`, so the sampler itself is untouched - only the seeding differs. This is
/// deliberately *not* the seeding `rvs` uses, which walks one sequential stream per
/// `CHUNK_SIZE` chunk; the j-th variate of such a stream is unreachable without drawing
/// the j-1 before it, and the stream is only well defined when `dfn`, `dfd`, `loc` and
/// `scale` are constant down the whole column - which the expression form does not
/// require. Seed reproducibility therefore holds *within* each form, never across them.
fn rvs_at(dfn: f64, dfd: f64, loc: f64, scale: f64, base_seed: u64, index: u64) -> PMFResult<f64> {
    // Input(s)
    if dfn <= 0.0 || !(dfn.is_finite()) {
        return Err(PMFError::value("Parameter 'dfn' must be > 0 and finite."));
    }

    if dfd <= 0.0 || !(dfd.is_finite()) {
        return Err(PMFError::value("Parameter 'dfd' must be > 0 and finite."));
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

    let a:    f64 = dfn / 2.0;
    let b:    f64 = dfd / 2.0;
    let c:    f64 = dfd / dfn;
    // `dfd.ln() - dfn.ln()`, not `c.ln()`: `c` itself overflows for widely separated
    // degrees of freedom, and an infinite `ln_c` poisons the very branch below that
    // exists to rescue a ratio which has left the f64 range.
    let ln_c: f64 = dfd.ln() - dfn.ln();

    let mut rng: Rng = Rng::with_seed(splitmix64(base_seed ^ splitmix64(index)));
    let result: f64 = standard_draw(a, b, c, ln_c, &mut rng).mul_add(scale, loc);

    // Output(s)
    return Ok(result);
}

pub fn pdf(x: f64, dfn: f64, dfd: f64, loc: f64, scale: f64) -> PMFResult<f64> {
    // Input(s)
    if !(x.is_finite()) {
        return Err(PMFError::value("Parameter 'x' must be a finite value."));
    }

    if dfn <= 0.0 || !(dfn.is_finite()) {
        return Err(PMFError::value("Parameter 'dfn' must be > 0 and finite."));
    }

    if dfd <= 0.0 || !(dfd.is_finite()) {
        return Err(PMFError::value("Parameter 'dfd' must be > 0 and finite."));
    }

    if !(loc.is_finite()) {
        return Err(PMFError::value("Parameter 'loc' must be a finite value."));
    }

    if scale <= 0.0 || scale.is_nan() {
        return Err(PMFError::value("Parameter 'scale' must be > 0 and not missing."));
    }

    // Engine
    let a: f64 = dfn / 2.0; // Numerator shape
    let b: f64 = dfd / 2.0; // Denominator shape

    let result: f64 = if scale == f64::INFINITY {
        0.0
    } else {
        let y: f64 = (x - loc) / scale;

        // Outside the support: f(x) = 0 for x < loc
        if y < 0.0 {
            0.0
        }

        // Lower boundary y = 0 (ln y is singular, handle in closed form).
        //   u → (dfn/dfd)·y and v → 1, so f(y) → (dfn/dfd)^a·y^(a-1)/B(a, b)
        //   ⇒ +∞ for dfn < 2, 0 for dfn > 2, and for dfn = 2 the a = 1 case collapses:
        //     (dfn/dfd)/B(1, b) = (2/dfd)·b = 1, exactly, so the density is 1/scale.
        else if y == 0.0 {
            if dfn < 2.0 {
                f64::INFINITY
            } else if dfn == 2.0 {
                1.0 / scale
            } else {
                0.0
            }
        }

        // Interior y > 0.
        else {
            let (u, v):       (f64, f64) = standardise(y, dfn, dfd);
            let (ln_u, ln_v): ((f64, f64), (f64, f64)) = log_pair_dd(u, v);

            //   ln f(y) = a·ln u + b·ln v - ln y - ln B(a, b)
            //
            // Assembled as an unevaluated pair and exponentiated as `exp(hi)·(1 + lo)`, for
            // the reason `chi2::pdf` and `gamma::pdf` do the same: `exp` turns an *absolute*
            // error in the exponent into a *relative* error in the density, so an exponent
            // squeezed into one f64 caps the density at |ln f|·eps. That is 6.8e-14 at
            // dfn = dfd = 40, y = 1e14, where |ln f| = 649, and 1.1e-13 at dfn = 100,
            // dfd = 60, y = 1e8. The pair brings both to ~1e-16.
            //
            // The pair also retires the Loader/saddle-point branch this function used to
            // carry. That branch existed to dodge the O(a + b)·eps cancellation of the
            // direct form - at dfn = dfd = 2e4 the two shape terms are 1.4e4 apiece and the
            // result is 6 - and 106 bits of exponent dodge it unaided, at 1.4e-28. Folding
            // the extra limb into the Loader branch instead would not have worked:
            // `cloader_bd0` returns one f64 and is itself large (332 at a = b = 20,
            // u = 1e-8), so its own rounding would have reinstated the same floor.
            let mut lf: (f64, f64) = dd_add(dd_mul((a, 0.0), ln_u), dd_mul((b, 0.0), ln_v));
            lf = dd_sub(lf, dd_ln((y, 0.0)));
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

pub fn cdf(x: f64, dfn: f64, dfd: f64, loc: f64, scale: f64) -> PMFResult<f64> {
    // Input(s)
    if !(x.is_finite()) {
        return Err(PMFError::value("Parameter 'x' must be a finite value."));
    }

    if dfn <= 0.0 || !(dfn.is_finite()) {
        return Err(PMFError::value("Parameter 'dfn' must be > 0 and finite."));
    }

    if dfd <= 0.0 || !(dfd.is_finite()) {
        return Err(PMFError::value("Parameter 'dfd' must be > 0 and finite."));
    }

    if !(loc.is_finite()) {
        return Err(PMFError::value("Parameter 'loc' must be a finite value."));
    }

    if scale <= 0.0 || scale.is_nan() {
        return Err(PMFError::value("Parameter 'scale' must be > 0 and not missing."));
    }

    // Engine
    let a: f64 = dfn / 2.0;         // Numerator shape
    let b: f64 = dfd / 2.0;         // Denominator shape
    let y: f64 = (x - loc) / scale; // Standardised variable (scale == ∞ ⇒ y = 0)

    //   F(x) = I_u(a, b), read off whichever of u, v is the exactly-representable one.
    //   Past the crossover I_u(a, b) = 1 - I_v(b, a), and `betaincc` evaluates that
    //   complement internally from `v`, so the near-1 argument is never constructed here.
    //   The half that ends up near 1 can only ever be accurate to an ulp of 1 anyway; the
    //   half that carries information is always the one handed to `betainc`.
    let result: f64 = if y <= 0.0 {
        0.0
    } else {
        let (u, v): (f64, f64) = standardise(y, dfn, dfd);

        if u <= 0.5 {
            betainc(a, b, u, true)?
        } else {
            betaincc(b, a, v, true)?
        }
    };

    // Output(s)
    return Ok(result);
}

pub fn sf(x: f64, dfn: f64, dfd: f64, loc: f64, scale: f64) -> PMFResult<f64> {
    // Input(s)
    if !(x.is_finite()) {
        return Err(PMFError::value("Parameter 'x' must be a finite value."));
    }

    if dfn <= 0.0 || !(dfn.is_finite()) {
        return Err(PMFError::value("Parameter 'dfn' must be > 0 and finite."));
    }

    if dfd <= 0.0 || !(dfd.is_finite()) {
        return Err(PMFError::value("Parameter 'dfd' must be > 0 and finite."));
    }

    if !(loc.is_finite()) {
        return Err(PMFError::value("Parameter 'loc' must be a finite value."));
    }

    if scale <= 0.0 || scale.is_nan() {
        return Err(PMFError::value("Parameter 'scale' must be > 0 and not missing."));
    }

    // Engine
    let a: f64 = dfn / 2.0;         // Numerator shape
    let b: f64 = dfd / 2.0;         // Denominator shape
    let y: f64 = (x - loc) / scale; // Standardised variable (scale == ∞ ⇒ y = 0)

    //   S(x) = I_v(b, a), the exact mirror of `cdf`. The deep upper tail is where this
    //   earns its keep: `1 - cdf` there subtracts two numbers that agree to every bit and
    //   returns a flat 0, while `I_v(b, a)` with a small `v` keeps full relative precision
    //   all the way down to the f64 underflow cliff.
    let result: f64 = if y <= 0.0 {
        1.0
    } else {
        let (u, v): (f64, f64) = standardise(y, dfn, dfd);

        if v <= 0.5 {
            betainc(b, a, v, true)?
        } else {
            betaincc(a, b, u, true)?
        }
    };

    // Output(s)
    return Ok(result);
}

pub fn ppf(q: f64, dfn: f64, dfd: f64, loc: f64, scale: f64) -> PMFResult<f64> {
    // Input(s)
    if !(q >= 0.0 && q <= 1.0) {
        return Err(PMFError::value("Parameter 'q' must be within the interval [0; 1]."));
    }

    if dfn <= 0.0 || !(dfn.is_finite()) {
        return Err(PMFError::value("Parameter 'dfn' must be > 0 and finite."));
    }

    if dfd <= 0.0 || !(dfd.is_finite()) {
        return Err(PMFError::value("Parameter 'dfd' must be > 0 and finite."));
    }

    if !(loc.is_finite()) {
        return Err(PMFError::value("Parameter 'loc' must be a finite value."));
    }

    if scale <= 0.0 || scale.is_nan() {
        return Err(PMFError::value("Parameter 'scale' must be > 0 and not missing."));
    }

    // Engine
    let a: f64 = dfn / 2.0; // Numerator shape
    let b: f64 = dfd / 2.0; // Denominator shape

    //   F(x) = I_u(a, b) = q, and the quantile is recovered by undoing the standardising
    //   map, y = (dfd/dfn)·u/(1 - u). That map has condition number 1/(1 - u), so
    //   inverting for `u` past the median would amplify the incomplete-beta error without
    //   bound. Past the crossover the equation is inverted for v = 1 - u instead, turning
    //   the map into (dfd/dfn)·(1 - v)/v: the small variable is back in the denominator,
    //   and `1 - v` is *exact* by Sterbenz for v ≤ ½. Neither branch amplifies, which is
    //   why no Newton polish follows - unlike `t::ppf`, there is nothing left to shave.
    let result: f64 = if q == 0.0 {
        loc                       // Lower boundary of the support [loc, +∞)
    } else if q == 1.0 || scale == f64::INFINITY {
        f64::INFINITY
    } else {
        let pstar: f64 = betainc(a, b, 0.5, true)?;   // F at y = dfd/dfn, where u = v = ½

        let y: f64 = if q <= pstar {
            // u ≤ ½ is the small variable, and `1 - u` ∈ [½, 1] is exact.
            let u: f64 = betaincinv(a, b, q)?;
            (dfd / dfn) * (u / (1.0 - u))
        } else {
            // v ≤ ½ is the small variable. I_v(b, a) = 1 - q, and `betainccinv` takes the
            // complement of its own third argument, so passing `q` straight through means
            // (1 - q) is never formed and quantiles near 1 keep full precision.
            let v: f64 = betainccinv(b, a, q)?;
            (dfd / dfn) * ((1.0 - v) / v)
        };

        scale.mul_add(y, loc)
    };

    // Output(s)
    return Ok(result);
}

pub fn isf(q: f64, dfn: f64, dfd: f64, loc: f64, scale: f64) -> PMFResult<f64> {
    // Input(s)
    if !(q >= 0.0 && q <= 1.0) {
        return Err(PMFError::value("Parameter 'q' must be within the interval [0; 1]."));
    }

    if dfn <= 0.0 || !(dfn.is_finite()) {
        return Err(PMFError::value("Parameter 'dfn' must be > 0 and finite."));
    }

    if dfd <= 0.0 || !(dfd.is_finite()) {
        return Err(PMFError::value("Parameter 'dfd' must be > 0 and finite."));
    }

    if !(loc.is_finite()) {
        return Err(PMFError::value("Parameter 'loc' must be a finite value."));
    }

    if scale <= 0.0 || scale.is_nan() {
        return Err(PMFError::value("Parameter 'scale' must be > 0 and not missing."));
    }

    // Engine
    let a: f64 = dfn / 2.0; // Numerator shape
    let b: f64 = dfd / 2.0; // Denominator shape

    //   S(x) = I_v(b, a) = q, the mirror of `ppf`. The upper-tail probability is fed
    //   straight into the inverse, so no (1 - q) is ever formed and critical values for
    //   very small p-values - the reason an F table exists at all - keep full relative
    //   precision.
    let result: f64 = if q == 1.0 {
        loc                       // Lower boundary of the support [loc, +∞): S(loc) = 1
    } else if q == 0.0 || scale == f64::INFINITY {
        f64::INFINITY
    } else {
        let qstar: f64 = betaincc(a, b, 0.5, true)?;  // S at y = dfd/dfn, where u = v = ½

        let y: f64 = if q <= qstar {
            // Upper tail: v ≤ ½ is the small variable and I_v(b, a) = q inverts directly.
            let v: f64 = betaincinv(b, a, q)?;
            (dfd / dfn) * ((1.0 - v) / v)
        } else {
            // Lower half: u ≤ ½, with I_u(a, b) = 1 - q coming out of the complement
            // inverse, which again takes `q` untouched.
            let u: f64 = betainccinv(a, b, q)?;
            (dfd / dfn) * (u / (1.0 - u))
        };

        scale.mul_add(y, loc)
    };

    // Output(s)
    return Ok(result);
}

pub fn median(dfn: f64, dfd: f64, loc: f64, scale: f64) -> PMFResult<f64> {
    // Input(s)
    if dfn <= 0.0 || !(dfn.is_finite()) {
        return Err(PMFError::value("Parameter 'dfn' must be > 0 and finite."));
    }

    if dfd <= 0.0 || !(dfd.is_finite()) {
        return Err(PMFError::value("Parameter 'dfd' must be > 0 and finite."));
    }

    if !(loc.is_finite()) {
        return Err(PMFError::value("Parameter 'loc' must be a finite value."));
    }

    if scale <= 0.0 || scale.is_nan() {
        return Err(PMFError::value("Parameter 'scale' must be > 0 and not missing."));
    }

    // Engine
    let result: f64 = ppf(0.5, dfn, dfd, loc, scale)?;

    // Output(s)
    return Ok(result);
}

pub fn mean(dfn: f64, dfd: f64, loc: f64, scale: f64) -> PMFResult<f64> {
    // Input(s)
    if dfn <= 0.0 || !(dfn.is_finite()) {
        return Err(PMFError::value("Parameter 'dfn' must be > 0 and finite."));
    }

    if dfd <= 0.0 || !(dfd.is_finite()) {
        return Err(PMFError::value("Parameter 'dfd' must be > 0 and finite."));
    }

    if !(loc.is_finite()) {
        return Err(PMFError::value("Parameter 'loc' must be a finite value."));
    }

    if scale <= 0.0 || scale.is_nan() {
        return Err(PMFError::value("Parameter 'scale' must be > 0 and not missing."));
    }

    // Engine
    //   E[X] = loc + scale·dfd/(dfd - 2), and it does not depend on dfn at all.
    //
    //   For dfd ≤ 2 the integral diverges, and because the support is one-sided the
    //   divergence has a sign: the mean is +∞, an honest extended-real answer, not the
    //   NaN a symmetric distribution has to return. `t::mean` is NaN for exactly the
    //   opposite reason.
    let result: f64 = if dfd > 2.0 {
        (dfd / (dfd - 2.0)).mul_add(scale, loc)
    } else {
        f64::INFINITY
    };

    // Output(s)
    return Ok(result);
}

pub fn var(dfn: f64, dfd: f64, _loc: f64, scale: f64) -> PMFResult<f64> {
    // Input(s)
    if dfn <= 0.0 || !(dfn.is_finite()) {
        return Err(PMFError::value("Parameter 'dfn' must be > 0 and finite."));
    }

    if dfd <= 0.0 || !(dfd.is_finite()) {
        return Err(PMFError::value("Parameter 'dfd' must be > 0 and finite."));
    }

    if scale <= 0.0 || scale.is_nan() {
        return Err(PMFError::value("Parameter 'scale' must be > 0 and not missing."));
    }

    // Engine
    //   σ² = scale²·2·dfd²·(dfn + dfd - 2) / (dfn·(dfd - 2)²·(dfd - 4)) for dfd > 4, and
    //   +∞ below that - the fourth moment diverges the same one-sided way the first does.
    //
    //   Grouped as 2·r²·(dfn + dfd - 2)/(dfn·(dfd - 4)) with r = dfd/(dfd - 2), so the
    //   ratio of the two squares is taken before anything is multiplied and dfd ~ 1e160
    //   never forms dfd² at all.
    let result: f64 = if dfd > 4.0 {
        let r: f64 = dfd / (dfd - 2.0);
        (((2.0 * r) * r) * (((dfn + dfd - 2.0) / dfn) / (dfd - 4.0))) * scale * scale
    } else {
        f64::INFINITY
    };

    // Output(s)
    return Ok(result);
}

pub fn std(dfn: f64, dfd: f64, _loc: f64, scale: f64) -> PMFResult<f64> {
    // Input(s)
    if dfn <= 0.0 || !(dfn.is_finite()) {
        return Err(PMFError::value("Parameter 'dfn' must be > 0 and finite."));
    }

    if dfd <= 0.0 || !(dfd.is_finite()) {
        return Err(PMFError::value("Parameter 'dfd' must be > 0 and finite."));
    }

    if scale <= 0.0 || scale.is_nan() {
        return Err(PMFError::value("Parameter 'scale' must be > 0 and not missing."));
    }

    // Engine
    //   σ = scale·r·sqrt(2·(dfn + dfd - 2)/(dfn·(dfd - 4))), with r = dfd/(dfd - 2) pulled
    //   out of the root rather than squared inside it, for the same overflow reason `var`
    //   groups it that way.
    let result: f64 = if dfd > 4.0 {
        let r: f64 = dfd / (dfd - 2.0);
        scale * (r * (2.0 * (((dfn + dfd - 2.0) / dfn) / (dfd - 4.0))).sqrt())
    } else {
        f64::INFINITY
    };

    // Output(s)
    return Ok(result);
}

pub fn interval(confidence: f64, dfn: f64, dfd: f64, loc: f64, scale: f64) -> PMFResult<(f64, f64)> {
    // Input(s)
    if confidence < 0.0 || confidence > 1.0 || !(confidence.is_finite()) {
        return Err(PMFError::value("Parameter 'confidence' must be within the interval [0; 1]."));
    }

    if dfn <= 0.0 || !(dfn.is_finite()) {
        return Err(PMFError::value("Parameter 'dfn' must be > 0 and finite."));
    }

    if dfd <= 0.0 || !(dfd.is_finite()) {
        return Err(PMFError::value("Parameter 'dfd' must be > 0 and finite."));
    }

    if !(loc.is_finite()) {
        return Err(PMFError::value("Parameter 'loc' must be a finite value."));
    }

    if scale <= 0.0 || scale.is_nan() {
        return Err(PMFError::value("Parameter 'scale' must be > 0 and not missing."));
    }

    // Engine
    let lower_q: f64 = (1.0 - confidence) / 2.0;
    let lower: f64 = ppf(lower_q, dfn, dfd, loc, scale)?;
    let upper: f64 = isf(lower_q, dfn, dfd, loc, scale)?;
    let result: (f64, f64) = (lower, upper);

    // Output(s)
    return Ok(result);
}

// PYTHON
//-----------------------------------------------------------------------------#
/// # Random Variates [rvs]
/// Generates random variates from the F distribution with `dfn` numerator and `dfd`
/// denominator degrees of freedom, shifted by `loc` and scaled by `scale`.
///
/// The F distribution is the continuous distribution of the ratio of two independent
/// chi-squared variables, each divided by its own degrees of freedom. It is the null
/// distribution of every variance ratio - the ANOVA F statistic, the Chow test, the
/// nested-model Wald test - and is defined for any real `dfn > 0` and `dfd > 0`, not only
/// integer ones.
///
/// Sampling uses that definition directly. Because a chi-squared with `k` degrees of
/// freedom is `2·Gamma(k/2, 1)`, the two factors of 2 cancel and a variate is
/// `(dfd/dfn)·G1/G2` with `G1 ~ Gamma(dfn/2, 1)` and `G2 ~ Gamma(dfd/2, 1)`, drawn by the
/// Marsaglia-Tsang algorithm. The ratio is formed in log space, because for a shape well
/// below 1 both gamma variates underflow to 0 and the linear ratio would be `0/0`.
///
/// ## Arguments
/// * `dfn` — Degrees of freedom of the numerator (d₁).
/// * `dfd` — Degrees of freedom of the denominator (d₂).
/// * `loc` — Location parameter of the distribution (default: 0).
/// * `scale` — Scale parameter of the distribution (default: 1).
/// * `size` — Number of random variates to generate (default: 1).
/// * `random_state` — Seed for reproducible sampling (default: None).
///
/// ## Returns
/// A Polars Series of length `size` containing independent F random variates with `dfn`
/// and `dfd` degrees of freedom, shifted by `loc` and scaled by `scale`. If `scale` is 0,
/// the output is a Polars Series of `loc` values. A draw whose true value exceeds the f64
/// range comes back as `+∞`.
///
/// ## Examples
/// ```
/// >>> from rustylab.stats import f
///
/// >>> f.rvs(5, 2, 0, 1, 5, 123).to_list()
/// [1.8975658071905934,
/// 0.4536127392806251,
/// 0.6288726973710396,
/// 5.002901087613868,
/// 0.25709988275024237]
///
/// >>> f.rvs(10, 20, random_state = 123).to_list()
/// [1.6879990502896347]
///
/// >>> f.rvs(4, 6, 1, 2, random_state = 123).to_list()
/// [5.212102544386362]
/// ```
///
/// ## Polars
/// Unlike every other function in this module, `dfn`, `dfd`, `loc` and `scale` are scalars
/// here: `size` already says how many variates to draw, so a Series-valued parameter would
/// be a second, conflicting way to spell the same thing. To draw one variate per row of a
/// frame - each with that row's own `dfn`, `dfd`, `loc` and `scale` - use the expression
/// form, where the frame supplies the length:
///
/// ```python
/// >>> import polars as pl
/// >>> from rustylab import expr
/// >>> (pl.LazyFrame({"dfn": [1, 2, 5, 10], "dfd": [1, 5, 2, 20]})
/// ...     .with_columns(draw = expr.stats.f.rvs("dfn", "dfd", random_state = 123))
/// ...     .collect())
/// ```
///
/// `f.rvs` and `expr.stats.f.rvs` do **not** produce the same values for the same
/// `random_state`, and cannot be made to. The function `f.rvs` walks one sequential stream
/// per `CHUNK_SIZE` chunk, so the j-th variate is unreachable without first drawing and
/// discarding the `j % CHUNK_SIZE` before it; the expression keys each draw off the row
/// index instead, so that the result survives however Polars splits, reorders or slices
/// the column. Seed reproducibility holds *within* each form, never across them.
///
/// Inside `group_by(...).agg(...)` or `.over(...)` the row index restarts at 0 for each group, so every group silently receives the same draws — with or without a `random_state`. Pass a global identifier through the expression's `index` argument, for instance a column added by `with_row_index()` before grouping, to avoid it.
///
/// ```python
/// import polars as pl
/// from rustylab import expr
/// df = pl.DataFrame({"site": ["A"]*4 + ["B"]*4, "dfn": [5]*8, "dfd": [10]*8})
/// df.with_columns(draw = expr.stats.f.rvs("dfn", "dfd", random_state=404).over("site"))
/// ```
///
/// ```
/// ┌──────┬───────┬───────┬──────────┐
/// │ site ┆  dfn  ┆  dfd  ┆ draw     │
/// ╞══════╪═══════╪═══════╪══════════╡
/// │ A    ┆  5    ┆  10   ┆ 0.791873 │
/// │ A    ┆  5    ┆  10   ┆ 0.979147 │
/// │ A    ┆  5    ┆  10   ┆ 0.397268 │
/// │ A    ┆  5    ┆  10   ┆ 1.316659 │
/// │ B    ┆  5    ┆  10   ┆ 0.791873 │  ← site B is a carbon copy of site A
/// │ B    ┆  5    ┆  10   ┆ 0.979147 │
/// │ B    ┆  5    ┆  10   ┆ 0.397268 │
/// │ B    ┆  5    ┆  10   ┆ 1.316659 │
/// └──────┴───────┴───────┴──────────┘
/// ```
///
/// `group_by().agg()` does the same thing — `A` and `B` both receive `[0.791873, 0.979147,
/// 0.397268, 1.316659]`. Two sites you meant to simulate independently are perfectly
/// correlated, and nothing errors.
///
/// In order to fix this, add a global row index before grouping and pass it as `index`:
///
/// ```python
/// df.with_row_index("row").with_columns(
///     draw = expr.stats.f.rvs("dfn", "dfd", random_state=404, index="row").over("site")
/// )
/// ```
///
/// ```
/// ┌──────┬───────┬───────┬──────────┐
/// │ site ┆  dfn  ┆  dfd  ┆ draw     │
/// ╞══════╪═══════╪═══════╪══════════╡
/// │ A    ┆  5    ┆  10   ┆ 0.791873 │
/// │ A    ┆  5    ┆  10   ┆ 0.979147 │
/// │ A    ┆  5    ┆  10   ┆ 0.397268 │
/// │ A    ┆  5    ┆  10   ┆ 1.316659 │
/// │ B    ┆  5    ┆  10   ┆ 0.88209  │  ← independent now
/// │ B    ┆  5    ┆  10   ┆ 0.822383 │
/// │ B    ┆  5    ┆  10   ┆ 1.974683 │
/// │ B    ┆  5    ┆  10   ┆ 0.34923  │
/// └──────┴───────┴───────┴──────────┘
/// ```
/// 
/// And for `agg`, with `with_row_index` before the `group_by`:
///
/// ```python
/// df.with_row_index("row").group_by("site", maintain_order=True).agg(
///     draws = expr.stats.f.rvs("dfn", "dfd", random_state=404, index="row")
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
/// slicing. It is *not* equal to `stats.f.rvs` with the same `random_state`: the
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
/// * [F Distribution](https://en.wikipedia.org/wiki/F-distribution)
/// * [A simple method for generating gamma variables](https://doi.org/10.1145/358407.358414)
#[pyfunction(name = "rvs")]
#[pyo3(signature = (dfn, dfd, loc = 0.0, scale = 1.0, size = 1, random_state = None))]
pub fn rvs_py(py: Python<'_>, dfn: f64, dfd: f64, loc: f64, scale: f64, size: usize, random_state: Option<u64>) -> PMFResult<PySeries> {
    let result: Vec<f64> = rvs_detach(py, size, || rvs(dfn, dfd, loc, scale, size, random_state))?;
    return Ok(vec_to_pyseries("f", result));
}

/// # Probability Density Function [pdf]
/// Computes the Probability Density Function (PDF) of the F distribution, parameterized by
/// the numerator degrees of freedom (`dfn`), the denominator degrees of freedom (`dfd`),
/// location (`loc`), and scale (`scale`).
///
/// The F distribution is a continuous probability distribution with support on
/// `[loc, +∞)`, defined for any real `dfn > 0` and `dfd > 0`.
///
/// ## Mathematical Definition
/// For an F distribution with `dfn` (d₁) and `dfd` (d₂) degrees of freedom, location
/// `loc`, and scale `scale`, the PDF is:
///
// tex: f(x\mid d_1,d_2,\mathrm{loc},\mathrm{scale})=\frac{1}{\mathrm{scale}\,y\,B\!\left(\frac{d_1}{2},\frac{d_2}{2}\right)}\left(\frac{d_1y}{d_1y+d_2}\right)^{\frac{d_1}{2}}\left(\frac{d_2}{d_1y+d_2}\right)^{\frac{d_2}{2}},\quad y=\frac{x-\mathrm{loc}}{\mathrm{scale}}
/// ![f.pdf(x, dfn, dfd, loc, scale)](https://codeberg.org/esuriddick/rustylab/raw/branch/main/images/equations/2badc2da3c906343.svg)
///
/// ## Arguments
/// * `x` — Evaluation point of the PDF.
/// * `dfn` — Degrees of freedom of the numerator (d₁).
/// * `dfd` — Degrees of freedom of the denominator (d₂).
/// * `loc` — Location parameter of the distribution (default: 0).
/// * `scale` — Scale parameter of the distribution (default: 1).
///
/// ## Returns
/// The value of the PDF at `x` for an F distribution with `dfn` and `dfd` degrees of
/// freedom, location `loc`, and scale `scale`. Returns `0` for `x < loc`. At the lower
/// boundary `x = loc` the density is `+∞` for `dfn < 2`, `1/scale` for `dfn = 2`, and `0`
/// for `dfn > 2`.
///
/// ## Examples
/// ```
/// >>> from rustylab.stats import f
///
/// >>> f.pdf(1.0, 5, 2)
/// 0.3080008216940658
///
/// >>> f.pdf(2.0, 10, 20)
/// 0.152740478515625
///
/// >>> f.pdf(3.0, 4.0, 6.0, 1.0, 2.0)
/// 0.20736
/// ```
///
/// ## References
/// * [F Distribution](https://en.wikipedia.org/wiki/F-distribution)
/// * [Probability Density Function](https://en.wikipedia.org/wiki/Probability_density_function)
/// * [Beta Function](https://en.wikipedia.org/wiki/Beta_function)
#[pyfunction(name = "pdf")]
#[pyo3(signature = (x, dfn, dfd, loc = Arg::Scalar(0.0), scale = Arg::Scalar(1.0)))]
#[pyo3(text_signature = "(x, dfn, dfd, loc=0.0, scale=1.0)")]
pub fn pdf_py(py: Python<'_>, x: Arg<f64>, dfn: Arg<f64>, dfd: Arg<f64>, loc: Arg<f64>, scale: Arg<f64>) -> PyResult<Py<PyAny>> {
    broadcast5(py, x, dfn, dfd, loc, scale, pdf)
}

/// # Cumulative Distribution Function [cdf]
/// Computes the Cumulative Distribution Function (CDF) of the F distribution,
/// parameterized by the numerator degrees of freedom (`dfn`), the denominator degrees of
/// freedom (`dfd`), location (`loc`), and scale (`scale`).
///
/// The CDF gives the probability that a random variable drawn from the distribution is
/// less than or equal to a value `x`. It is the regularized incomplete beta function
/// evaluated at `u = d₁y/(d₁y + d₂)`, the Beta(d₁/2, d₂/2) variable the F variate maps
/// onto.
///
/// ## Mathematical Definition
/// For an F distribution with `dfn` (d₁) and `dfd` (d₂) degrees of freedom, location
/// `loc`, and scale `scale`, the CDF is:
///
// tex: F(x\mid d_1,d_2,\mathrm{loc},\mathrm{scale})=I_u\!\left(\frac{d_1}{2},\frac{d_2}{2}\right),\quad u=\frac{d_1y}{d_1y+d_2},\quad y=\frac{x-\mathrm{loc}}{\mathrm{scale}}
/// ![f.cdf(x, dfn, dfd, loc, scale)](https://codeberg.org/esuriddick/rustylab/raw/branch/main/images/equations/146ca7fa2d2a47ac.svg)
///
/// ## Arguments
/// * `x` — Evaluation point of the CDF.
/// * `dfn` — Degrees of freedom of the numerator (d₁).
/// * `dfd` — Degrees of freedom of the denominator (d₂).
/// * `loc` — Location parameter of the distribution (default: 0).
/// * `scale` — Scale parameter of the distribution (default: 1).
///
/// ## Returns
/// The value of the CDF at `x` for an F distribution with `dfn` and `dfd` degrees of
/// freedom, location `loc`, and scale `scale`. Returns `0` for `x ≤ loc`.
///
/// ## Examples
/// ```
/// >>> from rustylab.stats import f
///
/// >>> f.cdf(1.0, 5, 2)
/// 0.4312011503716914
///
/// >>> f.cdf(2.0, 10, 20)
/// 0.9102172851562499
///
/// >>> f.cdf(3.0, 4.0, 6.0, 1.0, 2.0)
/// 0.5248
/// ```
///
/// ## References
/// * [F Distribution](https://en.wikipedia.org/wiki/F-distribution)
/// * [Cumulative Distribution Function](https://en.wikipedia.org/wiki/Cumulative_distribution_function)
/// * [Incomplete Beta Function](https://en.wikipedia.org/wiki/Beta_function#Incomplete_beta_function)
#[pyfunction(name = "cdf")]
#[pyo3(signature = (x, dfn, dfd, loc = Arg::Scalar(0.0), scale = Arg::Scalar(1.0)))]
#[pyo3(text_signature = "(x, dfn, dfd, loc=0.0, scale=1.0)")]
pub fn cdf_py(py: Python<'_>, x: Arg<f64>, dfn: Arg<f64>, dfd: Arg<f64>, loc: Arg<f64>, scale: Arg<f64>) -> PyResult<Py<PyAny>> {
    broadcast5(py, x, dfn, dfd, loc, scale, cdf)
}

/// # Survival Function [sf]
/// Computes the Survival Function (SF) of the F distribution, parameterized by the
/// numerator degrees of freedom (`dfn`), the denominator degrees of freedom (`dfd`),
/// location (`loc`), and scale (`scale`).
///
/// The Survival Function gives the probability that a random variable drawn from the
/// distribution is **greater than** a value `x` - the p-value of an F test. It is
/// evaluated as `I_v(d₂/2, d₁/2)` with `v = d₂/(d₁y + d₂)`, so the complement of the CDF
/// is never formed in floating point and the upper tail retains full relative precision.
///
/// ## Mathematical Definition
/// For an F distribution with `dfn` (d₁) and `dfd` (d₂) degrees of freedom, location
/// `loc`, and scale `scale`, the SF is:
///
// tex: S(x\mid d_1,d_2,\mathrm{loc},\mathrm{scale})=1-F(x\mid d_1,d_2,\mathrm{loc},\mathrm{scale})=I_v\!\left(\frac{d_2}{2},\frac{d_1}{2}\right),\quad v=\frac{d_2}{d_1y+d_2}
/// ![f.sf(x, dfn, dfd, loc, scale)](https://codeberg.org/esuriddick/rustylab/raw/branch/main/images/equations/abe71278a3d3f535.svg)
///
/// ## Arguments
/// * `x` — Evaluation point of the SF.
/// * `dfn` — Degrees of freedom of the numerator (d₁).
/// * `dfd` — Degrees of freedom of the denominator (d₂).
/// * `loc` — Location parameter of the distribution (default: 0).
/// * `scale` — Scale parameter of the distribution (default: 1).
///
/// ## Returns
/// The value of the SF at `x` for an F distribution with `dfn` and `dfd` degrees of
/// freedom, location `loc`, and scale `scale`. Returns `1` for `x ≤ loc`.
///
/// ## Examples
/// ```
/// >>> from rustylab.stats import f
///
/// >>> f.sf(1.0, 5, 2)
/// 0.5687988496283086
///
/// >>> f.sf(2.0, 10, 20)
/// 0.0897827148437501
///
/// >>> f.sf(3.0, 4.0, 6.0, 1.0, 2.0)
/// 0.47519999999999996
/// ```
///
/// ## References
/// * [F Distribution](https://en.wikipedia.org/wiki/F-distribution)
/// * [Survival Function](https://en.wikipedia.org/wiki/Survival_function)
/// * [Incomplete Beta Function](https://en.wikipedia.org/wiki/Beta_function#Incomplete_beta_function)
#[pyfunction(name = "sf")]
#[pyo3(signature = (x, dfn, dfd, loc = Arg::Scalar(0.0), scale = Arg::Scalar(1.0)))]
#[pyo3(text_signature = "(x, dfn, dfd, loc=0.0, scale=1.0)")]
pub fn sf_py(py: Python<'_>, x: Arg<f64>, dfn: Arg<f64>, dfd: Arg<f64>, loc: Arg<f64>, scale: Arg<f64>) -> PyResult<Py<PyAny>> {
    broadcast5(py, x, dfn, dfd, loc, scale, sf)
}

/// # Percent-Point Function [ppf]
/// Computes the Percent-Point Function (PPF), i.e. the inverse of the CDF (quantile
/// function), of the F distribution, parameterized by the numerator degrees of freedom
/// (`dfn`), the denominator degrees of freedom (`dfd`), location (`loc`), and scale
/// (`scale`).
///
/// The PPF returns the value `x` such that the probability of the distribution being less
/// than or equal to `x` equals `q`. It inverts the regularized incomplete beta function
/// and then undoes the standardising map.
///
/// ## Mathematical Definition
/// For an F distribution with `dfn` (d₁) and `dfd` (d₂) degrees of freedom, location
/// `loc`, and scale `scale`, the PPF is:
///
// tex: F^{-1}(q\mid d_1,d_2,\mathrm{loc},\mathrm{scale})=\mathrm{loc}+\mathrm{scale}\,\frac{d_2}{d_1}\,\frac{u}{1-u},\quad u=I^{-1}_q\!\left(\frac{d_1}{2},\frac{d_2}{2}\right)
/// ![f.ppf(q, dfn, dfd, loc, scale)](https://codeberg.org/esuriddick/rustylab/raw/branch/main/images/equations/6b9003d34dd4704c.svg)
///
/// Where `I⁻¹` is the inverse of the regularized incomplete beta function. Above the
/// median the equation is inverted for `v = 1 − u` instead, because the map `u/(1 − u)`
/// amplifies error by `1/(1 − u)` while `(1 − v)/v` does not.
///
/// ## Arguments
/// * `q` — Target cumulative probability.
/// * `dfn` — Degrees of freedom of the numerator (d₁).
/// * `dfd` — Degrees of freedom of the denominator (d₂).
/// * `loc` — Location parameter of the distribution (default: 0).
/// * `scale` — Scale parameter of the distribution (default: 1).
///
/// ## Returns
/// The quantile `x` for an F distribution with `dfn` and `dfd` degrees of freedom,
/// location `loc`, and scale `scale`. Returns `loc` (the lower boundary of the support)
/// for `q = 0` and `+∞` for `q = 1`.
///
/// ## Examples
/// ```
/// >>> from rustylab.stats import f
///
/// >>> f.ppf(0.5, 5, 2)
/// 1.251925184050668
///
/// >>> f.ppf(0.95, 10, 20)
/// 2.347877566998313
///
/// >>> f.ppf(0.5, 4.0, 6.0, 1.0, 2.0)
/// 2.8838265309724456
/// ```
///
/// ## References
/// * [F Distribution](https://en.wikipedia.org/wiki/F-distribution)
/// * [Incomplete Beta Function](https://en.wikipedia.org/wiki/Beta_function#Incomplete_beta_function)
/// * [Quantile Function](https://en.wikipedia.org/wiki/Quantile_function)
#[pyfunction(name = "ppf")]
#[pyo3(signature = (q, dfn, dfd, loc = Arg::Scalar(0.0), scale = Arg::Scalar(1.0)))]
#[pyo3(text_signature = "(q, dfn, dfd, loc=0.0, scale=1.0)")]
pub fn ppf_py(py: Python<'_>, q: Arg<f64>, dfn: Arg<f64>, dfd: Arg<f64>, loc: Arg<f64>, scale: Arg<f64>) -> PyResult<Py<PyAny>> {
    broadcast5(py, q, dfn, dfd, loc, scale, ppf)
}

/// # Inverse Survival Function [isf]
/// Computes the Inverse Survival Function (ISF) of the F distribution, parameterized by
/// the numerator degrees of freedom (`dfn`), the denominator degrees of freedom (`dfd`),
/// location (`loc`), and scale (`scale`).
///
/// The ISF returns the value `x` such that the probability of the distribution being
/// **greater than** `x` equals `q`; it is the inverse of the survival function and the
/// quantile of the upper tail - the critical value of an F test at level `q`.
///
/// ## Mathematical Definition
/// For an F distribution with `dfn` (d₁) and `dfd` (d₂) degrees of freedom, location
/// `loc`, and scale `scale`, the ISF is:
///
// tex: S^{-1}(q\mid d_1,d_2,\mathrm{loc},\mathrm{scale})=\mathrm{loc}+\mathrm{scale}\,\frac{d_2}{d_1}\,\frac{1-v}{v},\quad v=I^{-1}_q\!\left(\frac{d_2}{2},\frac{d_1}{2}\right)
/// ![f.isf(q, dfn, dfd, loc, scale)](https://codeberg.org/esuriddick/rustylab/raw/branch/main/images/equations/3320bd9d20f05299.svg)
///
/// ## Arguments
/// * `q` — Target upper‑tail (survival) probability.
/// * `dfn` — Degrees of freedom of the numerator (d₁).
/// * `dfd` — Degrees of freedom of the denominator (d₂).
/// * `loc` — Location parameter of the distribution (default: 0).
/// * `scale` — Scale parameter of the distribution (default: 1).
///
/// ## Returns
/// The upper-tail quantile `x` for an F distribution with `dfn` and `dfd` degrees of
/// freedom, location `loc`, and scale `scale`. Returns `loc` (the lower boundary of the
/// support) for `q = 1` and `+∞` for `q = 0`.
///
/// ## Examples
/// ```
/// >>> from rustylab.stats import f
///
/// >>> f.isf(0.05, 10, 20)
/// 2.347877566998313
///
/// >>> f.isf(1e-12, 5, 5)
/// 124163.66879164989
///
/// >>> f.isf(0.5, 4.0, 6.0, 1.0, 2.0)
/// 2.8838265309724456
/// ```
///
/// ## References
/// * [F Distribution](https://en.wikipedia.org/wiki/F-distribution)
/// * [Survival Function](https://en.wikipedia.org/wiki/Survival_function)
/// * [Incomplete Beta Function](https://en.wikipedia.org/wiki/Beta_function#Incomplete_beta_function)
#[pyfunction(name = "isf")]
#[pyo3(signature = (q, dfn, dfd, loc = Arg::Scalar(0.0), scale = Arg::Scalar(1.0)))]
#[pyo3(text_signature = "(q, dfn, dfd, loc=0.0, scale=1.0)")]
pub fn isf_py(py: Python<'_>, q: Arg<f64>, dfn: Arg<f64>, dfd: Arg<f64>, loc: Arg<f64>, scale: Arg<f64>) -> PyResult<Py<PyAny>> {
    broadcast5(py, q, dfn, dfd, loc, scale, isf)
}

/// # Median [median]
/// Computes the median of the F distribution, parameterized by the numerator degrees of
/// freedom (`dfn`), the denominator degrees of freedom (`dfd`), location (`loc`), and
/// scale (`scale`).
///
/// The F distribution has no closed-form median. It is obtained as the `0.5`-quantile of
/// the distribution, i.e. the value `x` for which `F(x) = 0.5`.
///
/// ## Mathematical Definition
/// For an F distribution with `dfn` (d₁) and `dfd` (d₂) degrees of freedom, location
/// `loc`, and scale `scale`, the median is:
///
// tex: m=\mathrm{loc}+\mathrm{scale}\,\frac{d_2}{d_1}\,\frac{u}{1-u},\quad u=I^{-1}_{1/2}\!\left(\frac{d_1}{2},\frac{d_2}{2}\right)
/// ![f.median(dfn, dfd, loc, scale)](https://codeberg.org/esuriddick/rustylab/raw/branch/main/images/equations/94516365ed68f761.svg)
///
/// ## Arguments
/// * `dfn` — Degrees of freedom of the numerator (d₁).
/// * `dfd` — Degrees of freedom of the denominator (d₂).
/// * `loc` — Location parameter of the distribution (default: 0).
/// * `scale` — Scale parameter of the distribution (default: 1).
///
/// ## Returns
/// The median of the F distribution with `dfn` and `dfd` degrees of freedom, location
/// `loc`, and scale `scale`. Unlike the mean it exists for every `dfn, dfd > 0`.
///
/// ## Examples
/// ```
/// >>> from rustylab.stats import f
///
/// >>> f.median(5.0, 2.0)
/// 1.251925184050668
///
/// >>> f.median(10.0, 20.0)
/// 0.9662638885929162
///
/// >>> f.median(4.0, 6.0, 1.0, 2.0)
/// 2.8838265309724456
/// ```
///
/// ## References
/// * [F Distribution](https://en.wikipedia.org/wiki/F-distribution)
/// * [Median](https://en.wikipedia.org/wiki/Median)
/// * [Incomplete Beta Function](https://en.wikipedia.org/wiki/Beta_function#Incomplete_beta_function)
#[pyfunction(name = "median")]
#[pyo3(signature = (dfn, dfd, loc = Arg::Scalar(0.0), scale = Arg::Scalar(1.0)))]
#[pyo3(text_signature = "(dfn, dfd, loc=0.0, scale=1.0)")]
pub fn median_py(py: Python<'_>, dfn: Arg<f64>, dfd: Arg<f64>, loc: Arg<f64>, scale: Arg<f64>) -> PyResult<Py<PyAny>> {
    broadcast4(py, dfn, dfd, loc, scale, median)
}

/// # Mean [mean]
/// Computes the mean of the F distribution, parameterized by the numerator degrees of
/// freedom (`dfn`), the denominator degrees of freedom (`dfd`), location (`loc`), and
/// scale (`scale`).
///
/// The mean depends only on the denominator degrees of freedom, and exists as a finite
/// number only for `dfd > 2`. For `dfd ≤ 2` the integral diverges; because the support is
/// one-sided the divergence has a sign, so the mean is `+∞` rather than undefined.
///
/// ## Mathematical Definition
/// For an F distribution with `dfd` (d₂) denominator degrees of freedom, location `loc`,
/// and scale `scale`, the mean is:
///
// tex: \mathbb{E}[X]=\mathrm{loc}+\mathrm{scale}\,\frac{d_2}{d_2-2},\quad d_2>2
/// ![f.mean(dfn, dfd, loc, scale)](https://codeberg.org/esuriddick/rustylab/raw/branch/main/images/equations/776e16b95bd2ba68.svg)
///
/// ## Arguments
/// * `dfn` — Degrees of freedom of the numerator (d₁).
/// * `dfd` — Degrees of freedom of the denominator (d₂).
/// * `loc` — Location parameter of the distribution (default: 0).
/// * `scale` — Scale parameter of the distribution (default: 1).
///
/// ## Returns
/// The mean of the F distribution with `dfn` and `dfd` degrees of freedom, location `loc`,
/// and scale `scale`. Returns `+∞` for `dfd ≤ 2`.
///
/// ## Examples
/// ```
/// >>> from rustylab.stats import f
///
/// >>> f.mean(10.0, 20.0)
/// 1.1111111111111112
///
/// >>> f.mean(5.0, 2.0)
/// inf
///
/// >>> f.mean(4.0, 6.0, 1.0, 2.0)
/// 4.0
/// ```
///
/// ## References
/// * [F Distribution](https://en.wikipedia.org/wiki/F-distribution)
/// * [Expected Value](https://en.wikipedia.org/wiki/Expected_value)
#[pyfunction(name = "mean")]
#[pyo3(signature = (dfn, dfd, loc = Arg::Scalar(0.0), scale = Arg::Scalar(1.0)))]
#[pyo3(text_signature = "(dfn, dfd, loc=0.0, scale=1.0)")]
pub fn mean_py(py: Python<'_>, dfn: Arg<f64>, dfd: Arg<f64>, loc: Arg<f64>, scale: Arg<f64>) -> PyResult<Py<PyAny>> {
    broadcast4(py, dfn, dfd, loc, scale, mean)
}

/// # Variance [var]
/// Computes the variance of the F distribution, parameterized by the numerator degrees of
/// freedom (`dfn`), the denominator degrees of freedom (`dfd`), location (`loc`), and
/// scale (`scale`).
///
/// The variance is finite only for `dfd > 4`, and is `+∞` below that. It is independent of
/// the location parameter `loc`.
///
/// ## Mathematical Definition
/// For an F distribution with `dfn` (d₁) and `dfd` (d₂) degrees of freedom and scale
/// `scale`, the variance is:
///
// tex: \sigma^2(X)=\mathrm{scale}^2\,\frac{2d_2^2(d_1+d_2-2)}{d_1(d_2-2)^2(d_2-4)},\quad d_2>4
/// ![f.var(dfn, dfd, loc, scale)](https://codeberg.org/esuriddick/rustylab/raw/branch/main/images/equations/2e46b27691897131.svg)
///
/// ## Arguments
/// * `dfn` — Degrees of freedom of the numerator (d₁).
/// * `dfd` — Degrees of freedom of the denominator (d₂).
/// * `loc` — Location parameter of the distribution (default: 0).
/// * `scale` — Scale parameter of the distribution (default: 1).
///
/// ## Returns
/// The variance of the F distribution with `dfn` and `dfd` degrees of freedom and scale
/// `scale`. Returns `+∞` for `dfd ≤ 4`.
///
/// ## Examples
/// ```
/// >>> from rustylab.stats import f
///
/// >>> f.var(10.0, 20.0)
/// 0.4320987654320988
///
/// >>> f.var(5.0, 4.0)
/// inf
///
/// >>> f.var(4.0, 6.0, 1.0, 2.0)
/// 18.0
/// ```
///
/// ## References
/// * [F Distribution](https://en.wikipedia.org/wiki/F-distribution)
/// * [Variance](https://en.wikipedia.org/wiki/Variance)
#[pyfunction(name = "var")]
#[pyo3(signature = (dfn, dfd, loc = Arg::Scalar(0.0), scale = Arg::Scalar(1.0)))]
#[pyo3(text_signature = "(dfn, dfd, loc=0.0, scale=1.0)")]
pub fn var_py(py: Python<'_>, dfn: Arg<f64>, dfd: Arg<f64>, loc: Arg<f64>, scale: Arg<f64>) -> PyResult<Py<PyAny>> {
    broadcast4(py, dfn, dfd, loc, scale, var)
}

/// # Standard Deviation [std]
/// Computes the standard deviation of the F distribution, parameterized by the numerator
/// degrees of freedom (`dfn`), the denominator degrees of freedom (`dfd`), location
/// (`loc`), and scale (`scale`).
///
/// The standard deviation is the square root of the variance, so it is finite only for
/// `dfd > 4` and `+∞` below that. It is independent of the location parameter `loc`.
///
/// ## Mathematical Definition
/// For an F distribution with `dfn` (d₁) and `dfd` (d₂) degrees of freedom and scale
/// `scale`, the standard deviation is:
///
// tex: \sigma(X)=\mathrm{scale}\,\frac{d_2}{d_2-2}\sqrt{\frac{2(d_1+d_2-2)}{d_1(d_2-4)}},\quad d_2>4
/// ![f.std(dfn, dfd, loc, scale)](https://codeberg.org/esuriddick/rustylab/raw/branch/main/images/equations/abe5ab720b32e0f9.svg)
///
/// ## Arguments
/// * `dfn` — Degrees of freedom of the numerator (d₁).
/// * `dfd` — Degrees of freedom of the denominator (d₂).
/// * `loc` — Location parameter of the distribution (default: 0).
/// * `scale` — Scale parameter of the distribution (default: 1).
///
/// ## Returns
/// The standard deviation of the F distribution with `dfn` and `dfd` degrees of freedom
/// and scale `scale`. Returns `+∞` for `dfd ≤ 4`.
///
/// ## Examples
/// ```
/// >>> from rustylab.stats import f
///
/// >>> f.std(10.0, 20.0)
/// 0.6573421981221795
///
/// >>> f.std(5.0, 4.0)
/// inf
///
/// >>> f.std(4.0, 6.0, 1.0, 2.0)
/// 4.242640687119286
/// ```
///
/// ## References
/// * [F Distribution](https://en.wikipedia.org/wiki/F-distribution)
/// * [Standard Deviation](https://en.wikipedia.org/wiki/Standard_deviation)
#[pyfunction(name = "std")]
#[pyo3(signature = (dfn, dfd, loc = Arg::Scalar(0.0), scale = Arg::Scalar(1.0)))]
#[pyo3(text_signature = "(dfn, dfd, loc=0.0, scale=1.0)")]
pub fn std_py(py: Python<'_>, dfn: Arg<f64>, dfd: Arg<f64>, loc: Arg<f64>, scale: Arg<f64>) -> PyResult<Py<PyAny>> {
    broadcast4(py, dfn, dfd, loc, scale, std)
}

/// # Confidence Interval [interval]
/// Computes the central confidence interval of the F distribution, parameterized by the
/// numerator degrees of freedom (`dfn`), the denominator degrees of freedom (`dfd`),
/// location (`loc`), and scale (`scale`).
///
/// The interval is symmetric in probability: it places equal tail mass
/// `α/2 = (1 − confidence)/2` below the lower bound and above the upper bound, so that the
/// enclosed probability equals `confidence`. It is *not* symmetric about the median - the
/// F distribution is right-skewed.
///
/// ## Mathematical Definition
/// For an F distribution with `dfn` (d₁) and `dfd` (d₂) degrees of freedom, location
/// `loc`, and scale `scale`, the central confidence interval at confidence level
/// `confidence` is:
///
// tex: [L,U]=\left[F^{-1}\!\left(\tfrac{\alpha}{2}\mid d_1,d_2,\mathrm{loc},\mathrm{scale}\right),F^{-1}\!\left(1-\tfrac{\alpha}{2}\mid d_1,d_2,\mathrm{loc},\mathrm{scale}\right)\right],\quad\alpha=1-\mathrm{confidence}
/// ![f.interval(confidence, dfn, dfd, loc, scale)](https://codeberg.org/esuriddick/rustylab/raw/branch/main/images/equations/6cfbeec0817fc649.svg)
///
/// Where `F⁻¹(q | d₁, d₂, loc, scale)` is the F quantile function (PPF).
///
/// ## Arguments
/// * `confidence` — Desired confidence level in `[0, 1]`.
/// * `dfn` — Degrees of freedom of the numerator (d₁).
/// * `dfd` — Degrees of freedom of the denominator (d₂).
/// * `loc` — Location parameter of the distribution (default: 0).
/// * `scale` — Scale parameter of the distribution (default: 1).
///
/// ## Returns
/// A tuple `(L, U)` representing the lower and upper bounds of the central confidence
/// interval for the F distribution.
/// 
/// ## Examples
/// ```
/// >>> from rustylab.stats import f
///
/// >>> f.interval(0.95, 10.0, 20.0)
/// (0.2925222379839592, 2.773671375199082)
///
/// >>> f.interval(0.99, 5.0, 5.0, 2.0, 1.0)
/// (2.066936171954696, 16.939605459912222)
///
/// >>> f.interval(0.90, 4.0, 6.0, 0.0, 2.0)
/// (0.3245103152528003, 9.06735390055049)
/// ```
/// 
/// ## Expression
/// A struct column with fields `lower` and `upper`.
///
/// ## References
/// * [F Distribution](https://en.wikipedia.org/wiki/F-distribution)
/// * [Confidence Interval](https://en.wikipedia.org/wiki/Confidence_interval)
/// * [Quantile Function](https://en.wikipedia.org/wiki/Quantile_function)
#[pyfunction(name = "interval")]
#[pyo3(signature = (confidence, dfn, dfd, loc = Arg::Scalar(0.0), scale = Arg::Scalar(1.0)))]
#[pyo3(text_signature = "(confidence, dfn, dfd, loc=0.0, scale=1.0)")]
pub fn interval_py(py: Python<'_>, confidence: Arg<f64>, dfn: Arg<f64>, dfd: Arg<f64>, loc: Arg<f64>, scale: Arg<f64>) -> PyResult<Py<PyAny>> {
    broadcast5_pair(py, confidence, dfn, dfd, loc, scale, interval)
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
fn stats_f_rvs_expr(inputs: &[Series], kwargs: RvsKwargs) -> PolarsResult<Series> {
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
        move |dfn: f64, dfd: f64, loc: f64, scale: f64, index: u64| rvs_at(dfn, dfd, loc, scale, base_seed, index),
    )
}

#[polars_expr(output_type = Float64)]
fn stats_f_pdf_expr(inputs: &[Series]) -> PolarsResult<Series> {
    broadcast5_series(inputs[0].name().as_str(), &inputs[0], &inputs[1], &inputs[2], &inputs[3], &inputs[4], pdf)
}

#[polars_expr(output_type = Float64)]
fn stats_f_cdf_expr(inputs: &[Series]) -> PolarsResult<Series> {
    broadcast5_series(inputs[0].name().as_str(), &inputs[0], &inputs[1], &inputs[2], &inputs[3], &inputs[4], cdf)
}

#[polars_expr(output_type = Float64)]
fn stats_f_sf_expr(inputs: &[Series]) -> PolarsResult<Series> {
    broadcast5_series(inputs[0].name().as_str(), &inputs[0], &inputs[1], &inputs[2], &inputs[3], &inputs[4], sf)
}

#[polars_expr(output_type = Float64)]
fn stats_f_ppf_expr(inputs: &[Series]) -> PolarsResult<Series> {
    broadcast5_series(inputs[0].name().as_str(), &inputs[0], &inputs[1], &inputs[2], &inputs[3], &inputs[4], ppf)
}

#[polars_expr(output_type = Float64)]
fn stats_f_isf_expr(inputs: &[Series]) -> PolarsResult<Series> {
    broadcast5_series(inputs[0].name().as_str(), &inputs[0], &inputs[1], &inputs[2], &inputs[3], &inputs[4], isf)
}

#[polars_expr(output_type = Float64)]
fn stats_f_median_expr(inputs: &[Series]) -> PolarsResult<Series> {
    broadcast4_series(inputs[0].name().as_str(), &inputs[0], &inputs[1], &inputs[2], &inputs[3], median)
}

#[polars_expr(output_type = Float64)]
fn stats_f_mean_expr(inputs: &[Series]) -> PolarsResult<Series> {
    broadcast4_series(inputs[0].name().as_str(), &inputs[0], &inputs[1], &inputs[2], &inputs[3], mean)
}

#[polars_expr(output_type = Float64)]
fn stats_f_var_expr(inputs: &[Series]) -> PolarsResult<Series> {
    broadcast4_series(inputs[0].name().as_str(), &inputs[0], &inputs[1], &inputs[2], &inputs[3], var)
}

#[polars_expr(output_type = Float64)]
fn stats_f_std_expr(inputs: &[Series]) -> PolarsResult<Series> {
    broadcast4_series(inputs[0].name().as_str(), &inputs[0], &inputs[1], &inputs[2], &inputs[3], std)
}

#[polars_expr(output_type = Float64)]
fn stats_f_interval_low_expr(inputs: &[Series]) -> PolarsResult<Series> {
    broadcast5_series(
        inputs[0].name().as_str(), &inputs[0], &inputs[1], &inputs[2], &inputs[3], &inputs[4],
        |confidence: f64, dfn: f64, dfd: f64, loc: f64, scale: f64| {
            if confidence < 0.0 || confidence > 1.0 || !(confidence.is_finite()) {
                return Err(PMFError::value("Parameter 'confidence' must be within the interval [0; 1]."));
            }
            ppf((1.0 - confidence) / 2.0, dfn, dfd, loc, scale)
        },
    )
}

#[polars_expr(output_type = Float64)]
fn stats_f_interval_high_expr(inputs: &[Series]) -> PolarsResult<Series> {
    broadcast5_series(
        inputs[0].name().as_str(), &inputs[0], &inputs[1], &inputs[2], &inputs[3], &inputs[4],
        |confidence: f64, dfn: f64, dfd: f64, loc: f64, scale: f64| {
            if confidence < 0.0 || confidence > 1.0 || !(confidence.is_finite()) {
                return Err(PMFError::value("Parameter 'confidence' must be within the interval [0; 1]."));
            }
            isf((1.0 - confidence) / 2.0, dfn, dfd, loc, scale)
        },
    )
}
