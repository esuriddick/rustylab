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
use rayon::prelude::*;
use core::f64::consts::PI;
use fastrand::Rng;
use serde::Deserialize;
use crate::constants::{CHUNK_SIZE, ONE_OVER_SQRT_2PI, LN_2PI};
use crate::utils::{vec_to_pyseries, splitmix64, two_sum, two_prod, cloader_stirlerr, cloader_bd0};
use crate::special::{gammaincc::gammaincc, gammainc::gammainc};
use crate::stats::prob_dists::norm::ppf as norm_ppf;

//-----------------------------------------------------------------------------#
// ---- POISSON DISTRIBUTION
//-----------------------------------------------------------------------------#

// RUST
//-----------------------------------------------------------------------------#
/// Procedure F of Ahrens & Dieter (1982): the log-probability `px` and the scale
/// `py` for a candidate `k`, shared by Steps Q and H of Case A.
fn rvs_procedure_f(mu: f64, k: f64) -> (f64, f64) {
    const FACT: [f64; 10] = [1.0, 1.0, 2.0, 6.0, 24.0, 120.0, 720.0, 5040.0, 40320.0, 362880.0];
    const A: [f64; 8] = [
        -0.5,
        0.333_333_3,
        -0.250_006_8,
        0.200_011_8,
        -0.166_126_9,
        0.142_187_8,
        -0.138_479_4,
        0.125_006_0,
    ];

    if k < 10.0 {
        (-mu, mu.powf(k) / FACT[k as usize])
    } else {
        let mut delta: f64 = 0.083_333_333_333_333_33 / k;
        delta -= 4.8 * delta.powi(3);
        let v: f64 = (mu - k) / k;
        let px: f64 = if v.abs() > 0.25 {
            k.mul_add(v.ln_1p(), -(mu - k) - delta)
        } else {
            let mut chs_s: f64 = A[7];
            let mut chs_c: f64 = 0.0;
            for &coeff in &[A[6], A[5], A[4], A[3], A[2], A[1], A[0]] {
                let (p, p_err) = two_prod(chs_s, v);
                let (s, s_err) = two_sum(p, coeff);
                chs_s = s;
                let (c_prod, c_prod_err) = two_prod(chs_c, v);
                let (c_sum, c_sum_err) = two_sum(c_prod, p_err + s_err);
                chs_c = c_sum + (c_prod_err + c_sum_err);
            }
            (chs_s + chs_c).mul_add(k * v * v, -delta)
        };
        (px, ONE_OVER_SQRT_2PI / k.sqrt())
    }
}

/// One unshifted Poisson draw for `mu >= 10` - Case A of Ahrens & Dieter (1982):
/// a normal sample with immediate / squeeze / quotient acceptance, falling back to
/// a double-exponential hat.
///
/// The Step 0 constants are rebuilt on every call. `rvs` used to hoist them once
/// per rayon chunk, which it can no longer do now that `rvs_at` needs the same
/// sampler with a per-row `mu`; this mirrors `binom::rvs_btpe`, which has always
/// rebuilt its own Step 0 constants regardless.
fn rvs_case_a(mu: f64, rng: &mut Rng) -> i64 {
    // Step 0 - constants as functions of mu
    let s: f64     = mu.sqrt();
    let d: f64     = 6.0 * mu * mu;
    let l: f64     = (mu - 1.1484).floor();
    let omega: f64 = ONE_OVER_SQRT_2PI / s;
    let b1: f64    = 0.041_666_666_666_666_667 / mu;
    let b2: f64    = 0.3 * b1 * b1;
    let c3: f64    = 0.142_857_142_857_142_85 * b1 * b2;
    let c2: f64    = b2 - 15.0 * c3;
    let c1: f64    = b1 - 6.0 * b2 + 45.0 * c3;
    let c0: f64    = 1.0 - b1 + 3.0 * b2 - 15.0 * c3;
    let c: f64     = 0.1069 / mu;

    // Discrete normal probabilities (fx, fy) - shared by Steps Q and H.
    let normal_probs = |k: f64| -> (f64, f64) {
        let x: f64  = (k - mu + 0.5) / s;
        let xx: f64 = x * x;
        let fx: f64 = -0.5 * xx;
        let mut chs_s: f64 = c3;
        let mut chs_c: f64 = 0.0;
        for &coeff in &[c2, c1, c0] {
            let (p, p_err) = two_prod(chs_s, xx);
            let (sv, s_err) = two_sum(p, coeff);
            chs_s = sv;
            let (c_prod, c_prod_err) = two_prod(chs_c, xx);
            let (c_sum, c_sum_err) = two_sum(c_prod, p_err + s_err);
            chs_c = c_sum + (c_prod_err + c_sum_err);
        }
        (fx, omega * (chs_s + chs_c))
    };

    // Step N - Normal Sample
    let t: f64 = (-2.0 * rng.f64().ln()).sqrt() * (2.0 * PI * rng.f64()).cos();
    let g: f64 = s.mul_add(t, mu);
    let mut u: f64 = 0.0;

    if g >= 0.0 {
        let k: f64 = g.floor();

        // Step I - Immediate Acceptance
        if k >= l {
            return k as i64;
        }

        // Step S - Squeeze Acceptance
        u = rng.f64();
        if d * u >= (mu - k).powi(3) {
            return k as i64;
        }
    }

    if g >= 0.0 {
        let k: f64 = g.floor();
        let (px, py) = rvs_procedure_f(mu, k);
        let (fx, fy) = normal_probs(k);

        // Step Q - Quotient Acceptance
        if fy - u * fy <= py * (px - fx).exp() {
            return k as i64;
        }
    }

    // Step E - Double Exponential Sample
    loop {
        let e: f64 = -rng.f64().ln();
        let u: f64 = 2.0 * rng.f64() - 1.0;
        let t: f64 = 1.8 + e * u.signum();

        if t <= -0.6744 {
            continue;
        }

        let k: f64 = (s.mul_add(t, mu)).floor();
        let (px, py) = rvs_procedure_f(mu, k);
        let (fx, fy) = normal_probs(k);

        // Step H - Hat Acceptance
        if c * u.abs() <= py * (px + e).exp() - fy * (fx + e).exp() {
            return k as i64;
        }
    }
}

/// One unshifted Poisson draw for `mu < 10` - Case B: inversion by sequential
/// search, capped at 35 terms.
fn rvs_case_b(mu: f64, rng: &mut Rng) -> i64 {
    let p0: f64 = (-mu).exp();
    let mut p: f64 = p0;
    let mut q: f64 = p0;
    let u: f64 = rng.f64();

    if u <= p0 {
        return 0;
    }

    for i in 1..=35 {
        p *= mu / (i as f64);
        q += p;
        if u <= q {
            return i as i64;
        }
    }

    return 35;
}

pub fn rvs(mu: f64, loc: i64, size: usize, random_state: Option<u64>) -> PMFResult<Vec<i64>> {
    // Input(s)
    if mu < 0.0 || !(mu.is_finite()) {
        return Err(PMFError::value("Parameter 'mu' must be within the interval [0; +∞)."));
    }

    if size == 0 {
        return Err(PMFError::value("Parameter 'size' must be greater than 0."));
    }

    // Engine
    let mut result: Vec<i64>;

    if mu == 0.0 {
        result = vec![loc; size];
    }

    // Normal
    else {
        let base_seed: u64 = random_state.unwrap_or_else(|| fastrand::u64(..));
        let use_case_a: bool = mu >= 10.0;
        result = vec![0; size];
        result
            .par_chunks_mut(CHUNK_SIZE)
            .enumerate()
            .for_each(|(chunk_idx, chunk)| {
                let seed: u64 = splitmix64(base_seed.wrapping_add(chunk_idx as u64));
                let mut rng: Rng = Rng::with_seed(seed);
                for val in chunk.iter_mut() {
                    *val = if use_case_a {
                        rvs_case_a(mu, &mut rng) + loc
                    } else {
                        rvs_case_b(mu, &mut rng) + loc
                    };
                }
            });
    }

    // Output(s)
    return Ok(result);
}

/// One Poisson draw, keyed by `index` rather than by position in a stream.
///
/// The value depends only on this row's own `(mu, loc, base_seed, index)`, so it
/// survives however Polars decides to split, reorder or slice the column - and it does
/// split: under the streaming engine an elementwise plugin is called once per morsel,
/// out of order. `splitmix64` is a bijection, so distinct indices give distinct,
/// decorrelated seeds.
///
/// This is deliberately *not* the seeding `rvs` uses, which walks one sequential stream
/// per `CHUNK_SIZE` chunk. The two cannot be made to agree: both samplers reject, so
/// the j-th variate of a stream is unreachable without drawing the j-1 before it, and
/// the stream is only well defined when `mu` and `loc` are constant down the whole
/// column - which the expression form does not require. Seed reproducibility therefore
/// holds *within* each form, never across them.
fn rvs_at(mu: f64, loc: i64, base_seed: u64, index: u64) -> PMFResult<i64> {
    // Input(s)
    if mu < 0.0 || !(mu.is_finite()) {
        return Err(PMFError::value("Parameter 'mu' must be within the interval [0; +∞)."));
    }

    // Engine
    let mut rng: Rng = Rng::with_seed(splitmix64(base_seed ^ splitmix64(index)));

    // `mu == 0.0` needs no branch of its own, unlike in `rvs`: Case B's `p0` is then
    // exactly 1.0 and `rng.f64()` is drawn from [0; 1), so the first test always fires
    // and the draw is 0.
    let draw: i64 = if mu >= 10.0 {
        rvs_case_a(mu, &mut rng)
    } else {
        rvs_case_b(mu, &mut rng)
    };

    // Output(s)
    return Ok(draw + loc);
}

pub fn pmf(k: i64, mu: f64, loc: i64) -> PMFResult<f64> {
    // Input(s)
    if mu < 0.0 || !(mu.is_finite()) {
        return Err(PMFError::value("Parameter 'mu' must be within the interval [0; +∞)."));
    }

    // Engine
    let k_shifted: f64 = (k - loc) as f64;
    let result: f64 = match k_shifted {
        0.0 if mu == 0.0 => 1.0,
        
        _ if mu == 0.0 || k_shifted < 0.0 => 0.0,

        _ if k_shifted == 0.0 => (-mu).exp(),

        _ => {
            let lc: f64 = -cloader_stirlerr(k_shifted) - cloader_bd0(k_shifted, mu);
            let lf: f64 = LN_2PI + k_shifted.ln();
            (lc - 0.5 * lf).exp()
        }
    };

    // Output(s)
    return Ok(result);
}

pub fn cdf(k: i64, mu: f64, loc: i64) -> PMFResult<f64> {
    // Input(s)
    if mu < 0.0 || !(mu.is_finite()) {
        return Err(PMFError::value("Parameter 'mu' must be within the interval [0; +∞)."));
    }

    // Engine
    let k_shifted: f64 = (k - loc) as f64;
    let result: f64 = match k_shifted {      
        _ if k_shifted < 0.0 => 0.0,

        _ if mu == 0.0 => 1.0,

        _ => {
            gammaincc((k_shifted + 1.0).floor(), mu, true)?
        }
    };

    // Output(s)
    return Ok(result);
}

pub fn sf(k: i64, mu: f64, loc: i64) -> PMFResult<f64> {
    // Input(s)
    if mu < 0.0 || !(mu.is_finite()) {
        return Err(PMFError::value("Parameter 'mu' must be within the interval [0; +∞)."));
    }

    // Engine
    let k_shifted: f64 = (k - loc) as f64;
    let result: f64 = match k_shifted {      
        _ if k_shifted < 0.0 => 1.0,

        _ if mu == 0.0 => 0.0,

        _ => {
            gammainc((k_shifted + 1.0).floor(), mu, true)?
        }
    };

    // Output(s)
    return Ok(result);
}

#[allow(clippy::if_same_then_else)] // separate edge cases, kept as in the reference
pub fn ppf(q: f64, mu: f64, loc: i64) -> PMFResult<f64> {
    // Input(s)
    if q < 0.0 || q > 1.0 || !(q.is_finite()) {
        return Err(PMFError::value("Parameter 'q' must be within the interval [0; 1]."));
    }

    if mu < 0.0 || !(mu.is_finite()) {
        return Err(PMFError::value("Parameter 'mu' must be within the interval [0; +∞)."));
    }

    // Engine

    // Edge cases
    if mu == 0.0 {
        return Ok(loc as f64);
    }
    else if q == 0.0 {
        return Ok(loc as f64);
    }
    else if q == 1.0 {
        return Ok(f64::INFINITY);
    }

    // Normal Approximation Seed + Bracketed Binary Search on F(k)
    // 01. Initial Estimate via Normal Approximation
    let z: f64 = norm_ppf(q, 0.0, 1.0)?;
    let v: f64 = 1.0 - 1.0 / (9.0 * mu) + z * 1.0 / (9.0 * mu).sqrt();
    let seed: f64 = mu * v.powi(3);
    let k: i64 = if seed.is_finite() { (seed.floor() as i64).max(loc) } else { loc };

    // 02. Bracket the root by geometric expansion. F is non-decreasing, so the target is
    //     the smallest k with F(k) ≥ q. Every probe evaluates F exactly, never through a
    //     recurrence, so no cancellation can accumulate.
    let mut lo: i64;
    let mut hi: i64;
    if cdf(k, mu, loc)? < q {
        lo = k;
        let mut step: i64 = 1;
        loop {
            hi = lo.saturating_add(step);
            if cdf(hi, mu, loc)? >= q {
                break;
            }
            lo = hi;
            step = step.saturating_mul(2);
        }
    } else {
        hi = k;
        let mut step: i64 = 1;
        loop {
            lo = hi.saturating_sub(step).max(loc);
            if lo == loc || cdf(lo, mu, loc)? < q {
                break;
            }
            hi = lo;
            step = step.saturating_mul(2);
        }
    }

    // 03. Bisect for the smallest k in [lo; hi] such that F(k) ≥ q.
    while lo < hi {
        let mid: i64 = lo + (hi - lo) / 2;
        if cdf(mid, mu, loc)? < q {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    let result: f64 = lo as f64;
    
    // Output(s)
    return Ok(result);
}

#[allow(clippy::if_same_then_else)] // separate edge cases, kept as in the reference
pub fn isf(q: f64, mu: f64, loc: i64) -> PMFResult<f64> {
    // Input(s)
    if q < 0.0 || q > 1.0 || !(q.is_finite()) {
        return Err(PMFError::value("Parameter 'q' must be within the interval [0; 1]."));
    }

    if mu < 0.0 || !(mu.is_finite()) {
        return Err(PMFError::value("Parameter 'mu' must be within the interval [0; +∞)."));
    }

    // Engine

    // Edge cases
    if mu == 0.0 {
        return Ok(loc as f64);
    }
    else if q == 1.0 {
        return Ok(loc as f64);
    }
    else if q == 0.0 {
        return Ok(f64::INFINITY);
    }

    // Normal Approximation Seed + Bracketed Binary Search on S(k)
    // 01. Initial Estimate via Normal Approximation (upper tail: z = Φ⁻¹(1 − q) = −Φ⁻¹(q))
    let z: f64 = -norm_ppf(q, 0.0, 1.0)?;
    let v: f64 = 1.0 - 1.0 / (9.0 * mu) + z * 1.0 / (9.0 * mu).sqrt();
    let seed: f64 = mu * v.powi(3);
    let k: i64 = if seed.is_finite() { (seed.floor() as i64).max(loc) } else { loc };

    // 02. Bracket the root by geometric expansion. S is non-increasing, so the target is
    //     the smallest k with S(k) ≤ q. Every probe evaluates S exactly, never through a
    //     recurrence, so no cancellation can accumulate; q is still compared against S(k)
    //     directly, never forming 1 − q.
    let mut lo: i64;
    let mut hi: i64;
    if sf(k, mu, loc)? > q {
        lo = k;
        let mut step: i64 = 1;
        loop {
            hi = lo.saturating_add(step);
            if sf(hi, mu, loc)? <= q {
                break;
            }
            lo = hi;
            step = step.saturating_mul(2);
        }
    } else {
        hi = k;
        let mut step: i64 = 1;
        loop {
            lo = hi.saturating_sub(step).max(loc);
            if lo == loc || sf(lo, mu, loc)? > q {
                break;
            }
            hi = lo;
            step = step.saturating_mul(2);
        }
    }

    // 03. Bisect for the smallest k in [lo; hi] such that S(k) ≤ q.
    while lo < hi {
        let mid: i64 = lo + (hi - lo) / 2;
        if sf(mid, mu, loc)? > q {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    let result: f64 = lo as f64;

    // Output(s)
    return Ok(result);
}

pub fn median(mu: f64, loc: i64) -> PMFResult<i64> {
    // Input(s)
    if mu < 0.0 || !(mu.is_finite()) {
        return Err(PMFError::value("Parameter 'mu' must be within the interval [0; +∞)."));
    }

    // Engine
    let result: i64 = match mu {
        0.0 => loc,

        _ => {
            // Approximation (Choi, 1994), corrected against the CDF: the median is the smallest
            // k with F(k) >= 1/2. The formula alone is one too low for ln 2 < mu < 0.6954.
            let m: i64 = (mu + 1.0 / 3.0 - 0.02 / mu).floor() as i64;
            let m: i64 = if cdf(m, mu, 0)? < 0.5 {
                m + 1
            } else if m > 0 && cdf(m - 1, mu, 0)? >= 0.5 {
                m - 1
            } else {
                m
            };
            m + loc
        }
    };

    // Output(s)
    return Ok(result.max(loc));
}

pub fn mean(mu: f64, loc: i64) -> PMFResult<f64> {
    // Input(s)
    if mu < 0.0 || !(mu.is_finite()) {
        return Err(PMFError::value("Parameter 'mu' must be within the interval [0; +∞)."));
    }

    // Engine
    let result: f64 = mu + loc as f64;

    // Output(s)
    return Ok(result);
}

pub fn var(mu: f64, _loc: i64) -> PMFResult<f64> {
    // Input(s)
    if mu < 0.0 || !(mu.is_finite()) {
        return Err(PMFError::value("Parameter 'mu' must be within the interval [0; +∞)."));
    }

    // Engine
    let result: f64 = mu;

    // Output(s)
    return Ok(result);
}

pub fn std(mu: f64, _loc: i64) -> PMFResult<f64> {
    // Input(s)
    if mu < 0.0 || !(mu.is_finite()) {
        return Err(PMFError::value("Parameter 'mu' must be within the interval [0; +∞)."));
    }

    // Engine
    let result: f64 = mu.sqrt();

    // Output(s)
    return Ok(result);
}

pub fn interval(confidence: f64, mu: f64, loc: i64) -> PMFResult<(f64, f64)> {
    // Input(s)
    if confidence < 0.0 || confidence > 1.0 || !(confidence.is_finite()) {
        return Err(PMFError::value("Parameter 'confidence' must be within the interval [0; 1]."));
    }

    if mu < 0.0 || !(mu.is_finite()) {
        return Err(PMFError::value("Parameter 'mu' must be within the interval [0; +∞)."));
    }

    // Engine
    let alpha: f64 = 1.0 - confidence;
    let lower_q: f64 = alpha / 2.0;
    let lower: f64 = ppf(lower_q, mu, loc)?.floor();
    let upper: f64 = isf(lower_q, mu, loc)?.ceil();
    let result: (f64, f64) = (lower, upper);
    
    // Output(s)
    return Ok(result);
}

// PYTHON
//-----------------------------------------------------------------------------#
/// # Random Variates [rvs]
/// Generates random variates from the Poisson distribution, optionally shifted
/// by a location parameter `loc`.
/// 
/// The Poisson distribution models the number of events occurring in a fixed
/// interval when events happen independently at a constant average rate `mu`.
/// The optional `loc` parameter shifts the support so that returned values lie in:
/// 
/// ```text
/// { loc, loc + 1, loc + 2, ... }
/// ```
/// 
/// ## Arguments
/// * `mu` — Mean (rate) parameter of the distribution.
/// * `loc` — Location shift applied to the support of the distribution (default: 0).
/// * `size` — Number of random variates to generate (default: 1).
/// * `random_state` — Seed for reproducible sampling (default: None).
///
/// ## Returns
/// A Polars Series of length `size` containing independent Poisson(`mu`) random variates,
/// each shifted by `loc`.
/// 
/// ## Examples
/// ```
/// >>> from rustylab.stats import poisson
/// 
/// >>> poisson.rvs(3.5, 0, 5, 123).to_list()
/// [3, 3, 2, 1, 5]
///
/// >>> poisson.rvs(0, 10, 3).to_list()
/// [10, 10, 10]
///
/// >>> poisson.rvs(25, 0, 3, 123).to_list()
/// [18, 26, 30]
/// ```
///
/// ## Polars
/// Unlike every other function in this module, `mu` and `loc` are scalars here: `size`
/// already says how many variates to draw, so a Series-valued parameter would be a second,
/// conflicting way to spell the same thing. To draw one variate per row of a frame - each
/// with that row's own `mu` and `loc` - use the expression form, where the frame supplies
/// the length:
///
/// ```python
/// >>> import polars as pl
/// >>> from rustylab import expr
/// >>> (pl.LazyFrame({"mu": [0.5, 1.5, 3.0, 10.0]})
/// ...     .with_columns(draw = expr.stats.poisson.rvs("mu", random_state = 123))
/// ...     .collect())
/// ```
///
/// `poisson.rvs` and `expr.stats.poisson.rvs` do **not** produce the same values for the same
/// `random_state`, and cannot be made to. The function `poisson.rvs` walks one sequential stream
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
/// df = pl.DataFrame({"site": ["A"]*4 + ["B"]*4, "mu": [3.0]*8})
/// df.with_columns(draw = expr.stats.poisson.rvs("mu", random_state=404).over("site"))
/// ```
///
/// ```
/// ┌──────┬─────┬──────┐
/// │ site ┆ mu  ┆ draw │
/// ╞══════╪═════╪══════╡
/// │ A    ┆ 3.0 ┆ 4    │
/// │ A    ┆ 3.0 ┆ 2    │
/// │ A    ┆ 3.0 ┆ 3    │
/// │ A    ┆ 3.0 ┆ 2    │
/// │ B    ┆ 3.0 ┆ 4    │  ← site B is a carbon copy of site A
/// │ B    ┆ 3.0 ┆ 2    │
/// │ B    ┆ 3.0 ┆ 3    │
/// │ B    ┆ 3.0 ┆ 2    │
/// └──────┴─────┴──────┘
/// ```
///
/// `group_by().agg()` does the same thing — `A` and `B` both receive `[4, 2, 3, 2]`.
/// Two sites you meant to simulate independently are perfectly correlated, and nothing
/// errors.
///
/// In order to fix this, add a global row index before grouping and pass it as `index`:
///
/// ```python
/// df.with_row_index("row").with_columns(
///     draw = expr.stats.poisson.rvs("mu", random_state=404, index="row").over("site")
/// )
/// ```
///
/// ```
/// ┌─────┬──────┬─────┬──────┐
/// │ row ┆ site ┆ mu  ┆ draw │
/// ╞═════╪══════╪═════╪══════╡
/// │ 0   ┆ A    ┆ 3.0 ┆ 4    │
/// │ 1   ┆ A    ┆ 3.0 ┆ 2    │
/// │ 2   ┆ A    ┆ 3.0 ┆ 3    │
/// │ 3   ┆ A    ┆ 3.0 ┆ 2    │
/// │ 4   ┆ B    ┆ 3.0 ┆ 1    │  ← independent now
/// │ 5   ┆ B    ┆ 3.0 ┆ 4    │
/// │ 6   ┆ B    ┆ 3.0 ┆ 2    │
/// │ 7   ┆ B    ┆ 3.0 ┆ 4    │
/// └─────┴──────┴─────┴──────┘
/// ```
///
/// And for `agg`, with `with_row_index` before the `group_by`:
///
/// ```python
/// df.with_row_index("row").group_by("site", maintain_order=True).agg(
///     draws = expr.stats.poisson.rvs("mu", random_state=404, index="row")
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
/// slicing. It is *not* equal to `stats.poisson.rvs` with the same `random_state`: the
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
/// * [Poisson Distribution](https://en.wikipedia.org/wiki/Poisson_distribution)
/// * [Computer Generation of Poisson Deviates from Modified Normal Distributions](https://doi.org/10.1145/355993.355997)
/// * [Box-Muller Transform](https://en.wikipedia.org/wiki/Box%E2%80%93Muller_transform)
/// * [Exponential Distribution](https://en.wikipedia.org/wiki/Exponential_distribution)
/// * [Horner's method](https://en.wikipedia.org/wiki/Horner%27s_method)
/// * [Compensated Horner Scheme](https://doi.org/10.4230/DagSemProc.05391.3)
#[pyfunction(name = "rvs")]
#[pyo3(signature = (mu, loc = 0, size = 1, random_state = None))]
pub fn rvs_py(py: Python<'_>, mu: f64, loc: i64, size: usize, random_state: Option<u64>) -> PMFResult<PySeries> {
    let result: Vec<i64> = rvs_detach(py, size, || rvs(mu, loc, size, random_state))?;
    return Ok(vec_to_pyseries("poisson", result));
}

/// # Probability Mass Function [pmf]
/// Computes the Probability Mass Function (PMF) of the Poisson distribution,
/// optionally shifted by a location parameter `loc`.
///
/// The Poisson distribution models the number of events occurring in a fixed
/// interval when events happen independently at a constant average rate `mu`.
/// The PMF is the probability that the random variable is equal to `k`, after
/// shifting by `loc`.
/// 
/// ## Mathematical Definition
/// For a Poisson(`μ`) distribution with location shift `loc`, the PMF is:
/// 
// tex: f(k\mid\mu,\mathrm{loc})=\begin{cases}1, & k-\mathrm{loc}=0\text{ and }\mu=0\\\dfrac{\mu^{\,k-\mathrm{loc}}e^{-\mu}}{(k-\mathrm{loc})!}, & k-\mathrm{loc}\ge 0\\0, & \text{otherwise}\end{cases}
/// ![poisson.pmf(k, μ, loc)](https://codeberg.org/esuriddick/rustylab/raw/branch/main/images/equations/45307edc4895d2bc.svg)
/// 
/// ## Arguments
/// * `k` — Evaluation point of the PMF.
/// * `mu` — Mean (rate) parameter of the distribution.
/// * `loc` — Location shift applied to the support of the distribution (default: 0). When non-zero, the PMF is evaluated at `k - loc`.
///
/// ## Returns
/// The probability of observing `k` events (after applying the location shift),
/// given a Poisson process with mean `μ`.
/// 
/// ## Examples
/// ```
/// >>> from rustylab.stats import poisson
/// 
/// >>> poisson.pmf(3, 2, 0)
/// 0.1804470443154836
///
/// >>> poisson.pmf(5, 4, 1)
/// 0.19536681481316456
///
/// >>> poisson.pmf(0, 0, 0)
/// 1.0
/// ```
///
/// ## References
/// * [Poisson Distribution](https://en.wikipedia.org/wiki/Poisson_distribution)
/// * [Probability Mass Function](https://en.wikipedia.org/wiki/Probability_mass_function)
/// * [Fast and Accurate Computation of Binomial Probabilities](https://www.r-project.org/doc/reports/CLoader-dbinom-2002.pdf)
#[pyfunction(name = "pmf")]
#[pyo3(signature = (k, mu, loc = Arg::Scalar(0)))]
#[pyo3(text_signature = "(k, mu, loc=0)")]
pub fn pmf_py(py: Python<'_>, k: Arg<i64>, mu: Arg<f64>, loc: Arg<i64>) -> PyResult<Py<PyAny>> {
    broadcast3(py, k, mu, loc, pmf)
}

/// # Cumulative Distribution Function [cdf]
/// Computes the Cumulative Distribution Function (CDF) of the Poisson distribution,
/// optionally shifted by a location parameter `loc`.
///
/// The Poisson distribution models the number of events occurring in a fixed
/// interval when events happen independently at a constant average rate `mu`.
/// The CDF is the probability that the random variable is less than or equal to
/// `k`, after shifting by `loc`.
///
/// ## Mathematical Definition
/// For a Poisson(`μ`) distribution with location shift `loc`, the CDF is:
///
// tex: F(k\mid \mu,\mathrm{loc})=\sum_{i=0}^{\lfloor k-\mathrm{loc}\rfloor}\frac{e^{-\mu}\mu^i}{i!}
/// ![poisson.cdf(k, mu, loc)](https://codeberg.org/esuriddick/rustylab/raw/branch/main/images/equations/ce3f0e9a0921b94e.svg)
/// 
/// ## Arguments
/// * `k` — Evaluation point of the CDF.
/// * `mu` — Mean (rate) parameter of the distribution.
/// * `loc` — Location shift applied to the support of the distribution (default: 0).
/// When non-zero, the CDF is evaluated at `k - loc`.
/// 
/// ## Returns
/// The probability `P(X ≤ k)` for a Poisson random variable with mean `μ`,
/// optionally shifted by `loc`.
/// 
/// ## Examples
/// ```
/// >>> from rustylab.stats import poisson
/// 
/// >>> poisson.cdf(0, 1, 0)
/// 0.36787944117144245
///
/// >>> poisson.cdf(-1, 1, 0)
/// 0.0
///
/// >>> poisson.cdf(2, 1, 1)
/// 0.7357588823428846
/// ```
/// 
/// ## References
/// * [Poisson Distribution](https://en.wikipedia.org/wiki/Poisson_distribution)
/// * [Cumulative Distribution Function](https://en.wikipedia.org/wiki/Cumulative_distribution_function)
/// * [Incomplete Gamma Function](https://en.wikipedia.org/wiki/Incomplete_gamma_function)
#[pyfunction(name = "cdf")]
#[pyo3(signature = (k, mu, loc = Arg::Scalar(0)))]
#[pyo3(text_signature = "(k, mu, loc=0)")]
pub fn cdf_py(py: Python<'_>, k: Arg<i64>, mu: Arg<f64>, loc: Arg<i64>) -> PyResult<Py<PyAny>> {
    broadcast3(py, k, mu, loc, cdf)
}

/// # Survival Function [sf]
/// Computes the Survival Function (SF) of the Poisson distribution,
/// optionally shifted by a location parameter `loc`.
///
/// The Poisson distribution models the number of events occurring in a fixed
/// interval when events happen independently at a constant average rate `mu`.
/// The SF is the probability that the random variable is greater than `k`,
/// after shifting by `loc`.
///
/// ## Mathematical Definition
/// For a Poisson(`μ`) distribution with location shift `loc`, the SF is:
///
// tex: S(k\mid \mu,\mathrm{loc})=1-\sum\limits_{i=0}^{\lfloor k-\mathrm{loc}\rfloor}\frac{e^{-\mu}\mu^i}{i!}
/// ![poisson.sf(k, mu, loc)](https://codeberg.org/esuriddick/rustylab/raw/branch/main/images/equations/94432fddaeed7ece.svg)
///
/// ## Arguments
/// * `k` — Evaluation point of the SF.
/// * `mu` — Mean (rate) parameter of the distribution.
/// * `loc` — Location shift applied to the support of the distribution (default: 0).
/// When non-zero, the SF is evaluated at `k - loc`.
///
/// ## Returns
/// The probability `P(X > k)` for a Poisson random variable with mean `μ`,
/// optionally shifted by `loc`.
///
/// ## Examples
/// ```
/// >>> from rustylab.stats import poisson
///
/// >>> poisson.sf(0, 1, 0)
/// 0.6321205588285577
///
/// >>> poisson.sf(-1, 1, 0)
/// 1.0
///
/// >>> poisson.sf(2, 1, 1)
/// 0.26424111765711533
/// ```
///
/// ## References
/// * [Poisson Distribution](https://en.wikipedia.org/wiki/Poisson_distribution)
/// * [Survival Function](https://en.wikipedia.org/wiki/Survival_function)
/// * [Incomplete Gamma Function](https://en.wikipedia.org/wiki/Incomplete_gamma_function)
#[pyfunction(name = "sf")]
#[pyo3(signature = (k, mu, loc = Arg::Scalar(0)))]
#[pyo3(text_signature = "(k, mu, loc=0)")]
pub fn sf_py(py: Python<'_>, k: Arg<i64>, mu: Arg<f64>, loc: Arg<i64>) -> PyResult<Py<PyAny>> {
    broadcast3(py, k, mu, loc, sf)
}

/// # Percent-Point Function [ppf]
/// Computes the Percentile-Point Function (PPF) of the Poisson distribution,
/// optionally shifted by a location parameter `loc`.
///
/// The Poisson distribution models the number of events occurring in a fixed
/// interval when events happen independently at a constant average rate `mu`.
/// The PPF is the inverse of the cumulative distribution function (CDF).
/// For a given probability `q`, it returns the smallest integer `k` such that
/// the probability of a Poisson random variable being less than or equal to `k`
/// is at least `q`.
///
/// ## Mathematical Definition
/// For a Poisson(`μ`) distribution with location shift `loc`, the PPF is:
///
// tex: F^{-1}(q\mid\mu,\mathrm{loc})=\min\{k\in\{\mathrm{loc},\mathrm{loc}+1,\mathrm{loc}+2,\ldots\}:P(X\le k)\ge q\}
/// ![poisson.ppf(q, mu, loc)](https://codeberg.org/esuriddick/rustylab/raw/branch/main/images/equations/247fcfa0d0aa2e2c.svg)
///
/// ## Arguments
/// * `q` — Target cumulative probability.
/// * `mu` — Mean (rate) parameter of the distribution.
/// * `loc` — Location shift applied to the support of the distribution (default: 0).
///
/// ## Returns
/// The smallest value `k` such that `P(X <= k) >= q` for a Poisson random
/// variable with mean `μ`, optionally shifted by `loc`. Returns `loc` when
/// `q == 0.0` and `+∞` when `q == 1.0`.
///
/// ## Examples
/// ```
/// >>> from rustylab.stats import poisson
///
/// >>> poisson.ppf(0.5, 1, 0)
/// 1.0
///
/// >>> poisson.ppf(0.0, 1, 0)
/// 0.0
///
/// >>> poisson.ppf(0.5, 1, 2)
/// 3.0
/// ```
///
/// ## References
/// * [Poisson Distribution](https://en.wikipedia.org/wiki/Poisson_distribution)
/// * [Quantile Function](https://en.wikipedia.org/wiki/Quantile_function)
/// * [Exponential search](https://en.wikipedia.org/wiki/Exponential_search)
/// * [Bisection method](https://en.wikipedia.org/wiki/Bisection_method)
/// * [The Distribution of Chi-square](https://doi.org/10.1073/pnas.17.12.684)
/// * [Some Suggestions for Teaching About Normal Approximations to Poisson and Binomial Distribution Functions](https://doi.org/10.1198/tast.2009.08147)
#[pyfunction(name = "ppf")]
#[pyo3(signature = (q, mu, loc = Arg::Scalar(0)))]
#[pyo3(text_signature = "(q, mu, loc=0)")]
pub fn ppf_py(py: Python<'_>, q: Arg<f64>, mu: Arg<f64>, loc: Arg<i64>) -> PyResult<Py<PyAny>> {
    broadcast3(py, q, mu, loc, ppf)
}

/// # Inverse Survival Function [isf]
/// Computes the Inverse Survival Function (ISF), i.e. the inverse of the Survival
/// Function (SF), of the Poisson distribution, optionally shifted by a location
/// parameter `loc`.
///
/// The ISF returns the smallest integer `k + loc` whose survival probability does not
/// exceed `q`; equivalently `isf(q) = ppf(1 − q)`.
///
/// ## Mathematical Definition
/// For a Poisson(`mu`) distribution with location shift `loc`, the ISF is:
///
// tex: S^{-1}(q\mid \mu,\mathrm{loc})=\min\{k\ge \mathrm{loc}:P(X>k)\le q\}
/// ![poisson.isf(q, mu, loc)](https://codeberg.org/esuriddick/rustylab/raw/branch/main/images/equations/650d9a0848a5a7ab.svg)
///
/// ## Arguments
/// * `q` — Target upper‑tail (survival) probability.
/// * `mu` — Mean (rate) parameter of the distribution.
/// * `loc` — Location shift applied to the support of the distribution (default: 0).
///
/// ## Returns
/// The smallest integer `k + loc` such that the Poisson SF evaluated at `k + loc`
/// is less than or equal to `q`. Returns `+∞` when `q = 0`.
///
/// ## Examples
/// ```
/// >>> from rustylab.stats import poisson
///
/// >>> poisson.isf(0.5, 3.0)
/// 3.0
///
/// >>> poisson.isf(0.1, 10.0)
/// 14.0
///
/// >>> poisson.isf(0.01, 10.0, 5)
/// 23.0
/// ```
///
/// ## References
/// * [Poisson Distribution](https://en.wikipedia.org/wiki/Poisson_distribution)
/// * [Survival Function](https://en.wikipedia.org/wiki/Survival_function)
/// * [Exponential search](https://en.wikipedia.org/wiki/Exponential_search)
/// * [Bisection method](https://en.wikipedia.org/wiki/Bisection_method)
/// * [The Distribution of Chi-square](https://doi.org/10.1073/pnas.17.12.684)
/// * [Some Suggestions for Teaching About Normal Approximations to Poisson and Binomial Distribution Functions](https://doi.org/10.1198/tast.2009.08147)
#[pyfunction(name = "isf")]
#[pyo3(signature = (q, mu, loc = Arg::Scalar(0)))]
#[pyo3(text_signature = "(q, mu, loc=0)")]
pub fn isf_py(py: Python<'_>, q: Arg<f64>, mu: Arg<f64>, loc: Arg<i64>) -> PyResult<Py<PyAny>> {
    broadcast3(py, q, mu, loc, isf)
}

/// # Median [median]
/// Computes the median of a Poisson distribution with rate parameter `mu`,
/// optionally shifted by a location parameter `loc`.
///
/// For a Poisson distribution with rate parameter `mu` and location shift `loc`,
/// the median is the smallest integer `k` such that the cumulative distribution
/// function (CDF) at `k` is at least 0.5, shifted by `loc`. It starts from the
/// approximation `⌊mu + 1/3 − 0.02/mu⌋` (Choi, 1994) and checks it against the CDF,
/// moving it by one where the approximation misses, so the result is exact.
/// For `mu = 0`, the distribution is degenerate, and the median is simply `loc`.
///
/// ## Mathematical Definition
/// For a Poisson distribution with rate parameter `mu` and location shift `loc`,
/// the median is:
///
// tex: m=\min\{k\in\{\mathrm{loc},\mathrm{loc}+1,\mathrm{loc}+2,\ldots\}:P(X\le k)\ge 1/2\}
/// ![poisson.median(mu, loc)](https://codeberg.org/esuriddick/rustylab/raw/branch/main/images/equations/b2a5c9cb01da13f2.svg)
///
/// ## Arguments
/// * `mu` — Mean (rate) parameter of the distribution.
/// * `loc` — Location shift applied to the support of the distribution (default: 0).
///
/// ## Returns
/// The smallest integer `m + loc` such that the cumulative distribution function of a Poisson
/// distribution with mean `mu` evaluated at `m + loc` is greater than or equal to `0.5`.
///
/// ## Examples
/// ```
/// >>> from rustylab.stats import poisson
/// 
/// >>> poisson.median(1)
/// 1
/// 
/// >>> poisson.median(2)
/// 2
/// 
/// >>> poisson.median(0, 5)
/// 5
/// ```
///
/// ## References
/// * [Poisson Distribution](https://en.wikipedia.org/wiki/Poisson_distribution)
/// * [Median](https://en.wikipedia.org/wiki/Median)
#[pyfunction(name = "median")]
#[pyo3(signature = (mu, loc = Arg::Scalar(0)))]
#[pyo3(text_signature = "(mu, loc=0)")]
pub fn median_py(py: Python<'_>, mu: Arg<f64>, loc: Arg<i64>) -> PyResult<Py<PyAny>> {
    broadcast2(py, mu, loc, median)
}

/// # Mean [mean]
/// Computes the mean of a Poisson distribution with rate parameter `mu`,
/// optionally shifted by a location parameter `loc`.
///
/// For a Poisson distribution with rate parameter `mu` and location shift `loc`,
/// the mean is the rate parameter `mu` shifted by the location offset `loc`.
///
/// ## Mathematical Definition
/// For a Poisson distribution with rate parameter `mu` and location shift `loc`,
/// the mean is:
///
// tex: \mathbb{E}[X]=\mu+\mathrm{loc}
/// ![poisson.mean(mu, loc)](https://codeberg.org/esuriddick/rustylab/raw/branch/main/images/equations/39dbe9dc4a851259.svg)
///
/// ## Arguments
/// * `mu` — Mean (rate) parameter of the distribution.
/// * `loc` — Location shift applied to the support of the distribution (default: 0).
///
/// ## Returns
/// The mean of the Poisson distribution, shifted by the location offset `loc`.
///
/// ## Examples
/// ```
/// >>> from rustylab.stats import poisson
/// 
/// >>> poisson.mean(1.0, 0)
/// 1.0
///
/// >>> poisson.mean(2.5, 3)
/// 5.5
///
/// >>> poisson.mean(0.0, 5)
/// 5.0
/// ```
///
/// ## References
/// * [Poisson Distribution](https://en.wikipedia.org/wiki/Poisson_distribution)
/// * [Expected Value](https://en.wikipedia.org/wiki/Expected_value)
#[pyfunction(name = "mean")]
#[pyo3(signature = (mu, loc = Arg::Scalar(0)))]
#[pyo3(text_signature = "(mu, loc=0)")]
pub fn mean_py(py: Python<'_>, mu: Arg<f64>, loc: Arg<i64>) -> PyResult<Py<PyAny>> {
    broadcast2(py, mu, loc, mean)
}

/// # Variance [var]
/// Computes the variance of a Poisson distribution with rate parameter `mu`.
///
/// For a Poisson distribution with rate parameter `mu`, the variance is equal to the rate parameter.
///
/// ## Mathematical Definition
/// For a Poisson distribution with rate parameter `mu`, the variance is:
///
// tex: \sigma^2(X) = \mu
/// ![poisson.var(mu)](https://codeberg.org/esuriddick/rustylab/raw/branch/main/images/equations/bf92adbd77173cb9.svg)
///
/// ## Arguments
/// * `mu` — Mean (rate) parameter of the distribution.
/// * `loc` — Location shift applied to the support of the distribution (default: 0).
///           This parameter does not affect the variance.
///
/// ## Returns
/// The variance of the Poisson distribution.
/// The result is unaffected by the location shift `loc`.
///
/// ## Examples
/// ```
/// >>> from rustylab.stats import poisson
/// 
/// >>> poisson.var(1.0, 0)
/// 1.0
///
/// >>> poisson.var(2.5, 3)
/// 2.5
///
/// >>> poisson.var(0.0, 5)
/// 0.0
/// ```
///
/// ## References
/// * [Poisson Distribution](https://en.wikipedia.org/wiki/Poisson_distribution)
/// * [Variance](https://en.wikipedia.org/wiki/Variance)
#[pyfunction(name = "var")]
#[pyo3(signature = (mu, loc = Arg::Scalar(0)))]
#[pyo3(text_signature = "(mu, loc=0)")]
pub fn var_py(py: Python<'_>, mu: Arg<f64>, loc: Arg<i64>) -> PyResult<Py<PyAny>> {
    broadcast2(py, mu, loc, var)
}

/// # Standard Deviation [std]
/// Computes the standard deviation of a Poisson distribution with rate parameter `mu`.
///
/// For a Poisson distribution with rate parameter `mu`, the standard deviation is equal to the square
/// root of the rate parameter.
///
/// ## Mathematical Definition
/// For a Poisson distribution with rate parameter `mu`, the standard deviation is:
///
// tex: \sigma(X) = \sqrt{\mu}
/// ![poisson.std(mu)](https://codeberg.org/esuriddick/rustylab/raw/branch/main/images/equations/d05f63c23a9e63e4.svg)
///
/// ## Arguments
/// * `mu` — Mean (rate) parameter of the distribution.
/// * `loc` — Location shift applied to the support of the distribution (default: 0).
///           This parameter does not affect the variance.
///
/// ## Returns
/// The standard deviation of the Poisson distribution.
/// The result is unaffected by the location shift `loc`.
///
/// ## Examples
/// ```
/// >>> from rustylab.stats import poisson
/// 
/// >>> poisson.std(1.0, 0)
/// 1.0
///
/// >>> poisson.std(2.5, 3)
/// 1.5811388300841898
///
/// >>> poisson.std(0.0, 5)
/// 0.0
/// ```
///
/// ## References
/// * [Poisson Distribution](https://en.wikipedia.org/wiki/Poisson_distribution)
/// * [Standard Deviation](https://en.wikipedia.org/wiki/Standard_deviation)
#[pyfunction(name = "std")]
#[pyo3(signature = (mu, loc = Arg::Scalar(0)))]
#[pyo3(text_signature = "(mu, loc=0)")]
pub fn std_py(py: Python<'_>, mu: Arg<f64>, loc: Arg<i64>) -> PyResult<Py<PyAny>> {
    broadcast2(py, mu, loc, std)
}

/// # Confidence Interval [interval]
/// Computes the confidence interval for a Poisson distribution with rate parameter `mu`,
/// optionally shifted by a location parameter `loc`.
///
/// For a Poisson distribution with rate parameter `mu` and location shift `loc`, this function
/// calculates the lower and upper bounds of the confidence interval at the specified confidence level.
///
/// ## Mathematical Definition
/// For a Poisson distribution with rate parameter `mu` and location shift `loc`, the central
/// confidence interval at confidence level `confidence` is:
///
// tex: [L,U]=\left[F^{-1}\!\left(\tfrac{\alpha}{2}\mid \mu,\mathrm{loc}\right),F^{-1}\!\left(1-\tfrac{\alpha}{2}\mid \mu,\mathrm{loc}\right)\right],\quad\alpha=1-\mathrm{confidence}
/// ![poisson.interval(confidence, mu, loc)](https://codeberg.org/esuriddick/rustylab/raw/branch/main/images/equations/4ff93b284280da47.svg)
/// 
/// Where `F⁻¹(q | μ, loc)` is the Poisson distribution quantile function (PPF).
///
/// ## Arguments
/// * `confidence` — Desired confidence level in `[0, 1]`.
/// * `mu` — Mean (rate) parameter of the distribution.
/// * `loc` — Location shift applied to the support of the distribution (default: 0).
///
/// ## Returns
/// A tuple `(L, U)` representing the lower and upper bounds of the
/// central confidence interval for the shifted Poisson distribution.
///
/// ## Examples
/// ```
/// >>> from rustylab.stats import poisson
/// 
/// poisson.interval(0.95, 5.0)
/// (1.0, 10.0)
///
/// poisson.interval(0.99, 2.0, 1)
/// (1.0, 7.0)
/// 
/// poisson.interval(0.27, 6.0)
/// (5.0, 7.0)
/// ```
/// 
/// ## Expression
/// A struct column with fields `lower` and `upper`.
///
/// ## References
/// * [Poisson Distribution](https://en.wikipedia.org/wiki/Poisson_distribution)
/// * [Confidence Interval](https://en.wikipedia.org/wiki/Confidence_interval)
/// * [Quantile Function](https://en.wikipedia.org/wiki/Quantile_function)
#[pyfunction(name = "interval")]
#[pyo3(signature = (confidence, mu, loc = Arg::Scalar(0)))]
#[pyo3(text_signature = "(confidence, mu, loc=0)")]
pub fn interval_py(py: Python<'_>, confidence: Arg<f64>, mu: Arg<f64>, loc: Arg<i64>) -> PyResult<Py<PyAny>> {
    broadcast3_pair(py, confidence, mu, loc, interval)
}

//-----------------------------------------------------------------------------#
// ---- REGISTER FUNCTION(S)
//-----------------------------------------------------------------------------#
pub fn register_py(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(rvs_py, m)?)?;
    m.add_function(wrap_pyfunction!(pmf_py, m)?)?;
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

#[polars_expr(output_type = Int64)]
fn stats_poisson_rvs_expr(inputs: &[Series], kwargs: RvsKwargs) -> PolarsResult<Series> {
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
        move |mu: f64, loc: i64, index: u64| rvs_at(mu, loc, base_seed, index),
    )
}

#[polars_expr(output_type = Float64)]
fn stats_poisson_pmf_expr(inputs: &[Series]) -> PolarsResult<Series> {
    broadcast3_series(inputs[0].name().as_str(), &inputs[0], &inputs[1], &inputs[2], pmf)
}

#[polars_expr(output_type = Float64)]
fn stats_poisson_cdf_expr(inputs: &[Series]) -> PolarsResult<Series> {
    broadcast3_series(inputs[0].name().as_str(), &inputs[0], &inputs[1], &inputs[2], cdf)
}

#[polars_expr(output_type = Float64)]
fn stats_poisson_sf_expr(inputs: &[Series]) -> PolarsResult<Series> {
    broadcast3_series(inputs[0].name().as_str(), &inputs[0], &inputs[1], &inputs[2], sf)
}

#[polars_expr(output_type = Float64)]
fn stats_poisson_ppf_expr(inputs: &[Series]) -> PolarsResult<Series> {
    broadcast3_series(inputs[0].name().as_str(), &inputs[0], &inputs[1], &inputs[2], ppf)
}

#[polars_expr(output_type = Float64)]
fn stats_poisson_isf_expr(inputs: &[Series]) -> PolarsResult<Series> {
    broadcast3_series(inputs[0].name().as_str(), &inputs[0], &inputs[1], &inputs[2], isf)
}

#[polars_expr(output_type = Int64)]
fn stats_poisson_median_expr(inputs: &[Series]) -> PolarsResult<Series> {
    broadcast2_series(inputs[0].name().as_str(), &inputs[0], &inputs[1], median)
}

#[polars_expr(output_type = Float64)]
fn stats_poisson_mean_expr(inputs: &[Series]) -> PolarsResult<Series> {
    broadcast2_series(inputs[0].name().as_str(), &inputs[0], &inputs[1], mean)
}

#[polars_expr(output_type = Float64)]
fn stats_poisson_var_expr(inputs: &[Series]) -> PolarsResult<Series> {
    broadcast2_series(inputs[0].name().as_str(), &inputs[0], &inputs[1], var)
}

#[polars_expr(output_type = Float64)]
fn stats_poisson_std_expr(inputs: &[Series]) -> PolarsResult<Series> {
    broadcast2_series(inputs[0].name().as_str(), &inputs[0], &inputs[1], std)
}

#[polars_expr(output_type = Float64)]
fn stats_poisson_interval_low_expr(inputs: &[Series]) -> PolarsResult<Series> {
    broadcast3_series(
        inputs[0].name().as_str(), &inputs[0], &inputs[1], &inputs[2],
        |confidence: f64, mu: f64, loc: i64| {
            // Kept explicitly: `ppf` only rejects q outside [0; 1], and
            // (1 - confidence) / 2 stays in range for confidence down to -1.
            if confidence < 0.0 || confidence > 1.0 || !(confidence.is_finite()) {
                return Err(PMFError::value("Parameter 'confidence' must be within the interval [0; 1]."));
            }
            // `.floor()` mirrors `interval`, which rounds the pair outwards.
            Ok(ppf((1.0 - confidence) / 2.0, mu, loc)?.floor())
        },
    )
}

#[polars_expr(output_type = Float64)]
fn stats_poisson_interval_high_expr(inputs: &[Series]) -> PolarsResult<Series> {
    broadcast3_series(
        inputs[0].name().as_str(), &inputs[0], &inputs[1], &inputs[2],
        |confidence: f64, mu: f64, loc: i64| {
            if confidence < 0.0 || confidence > 1.0 || !(confidence.is_finite()) {
                return Err(PMFError::value("Parameter 'confidence' must be within the interval [0; 1]."));
            }
            // `.ceil()` mirrors `interval`; `INFINITY.ceil()` is `INFINITY`.
            Ok(isf((1.0 - confidence) / 2.0, mu, loc)?.ceil())
        },
    )
}
