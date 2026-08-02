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
use rayon::prelude::*;
use core::f64::{INFINITY, consts::PI};
use fastrand::Rng;
use crate::constants::{CHUNK_SIZE, ONE_OVER_SQRT_2PI, LN_2PI};
use crate::utils::{splitmix64, two_sum, two_prod, cloader_stirlerr, cloader_bd0};
use crate::special::{gammaincc::gammaincc, gammainc::gammainc};
use crate::stats::norm::ppf as norm_ppf;

//-----------------------------------------------------------------------------#
// ---- POISSON DISTRIBUTION
//-----------------------------------------------------------------------------#

// RUST
//-----------------------------------------------------------------------------#
pub fn rvs(mu: f64, loc: i64, size: usize, random_state: Option<u64>) -> PMFResult<Vec<i64>> {
    // Input(s)
    if mu < 0.0 || !(mu.is_finite()) {
        return Err(PMFError::value("Parameter 'mu' must be within the interval [0; +∞)."));
    }

    if size <= 0 {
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
        result = vec![0; size];

        // Constants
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

        // Algorithm
        result
            .par_chunks_mut(CHUNK_SIZE)
            .enumerate()
            .for_each(|(chunk_idx, chunk)| {
                let seed: u64 = splitmix64(base_seed.wrapping_add(chunk_idx as u64));
                let mut rng: Rng = Rng::with_seed(seed);
                
                // Pre-compute Case A constants once per chunk (only used if mu >= 10)
                let (s, d, l, omega, _b1, _b2, c3, c2, c1, c0, c) = if mu >= 10.0 {
                    let s: f64    = mu.sqrt();
                    let d: f64    = 6.0 * mu * mu;
                    let l: f64    = (mu - 1.1484).floor();
                    let omega: f64 = ONE_OVER_SQRT_2PI / s;
                    let b1: f64   = 0.041_666_666_666_666_667 / mu;
                    let b2: f64   = 0.3 * b1 * b1;
                    let c3: f64   = 0.142_857_142_857_142_85 * b1 * b2;
                    let c2: f64   = b2 - 15.0 * c3;
                    let c1: f64   = b1 - 6.0 * b2 + 45.0 * c3;
                    let c0: f64   = 1.0 - b1 + 3.0 * b2 - 15.0 * c3;
                    let c: f64    = 0.1069 / mu;
                    (s, d, l, omega, b1, b2, c3, c2, c1, c0, c)
                } else {
                    (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
                };

                // Procedure F — extracted to avoid duplication in Steps Q and H
                let procedure_f = |k: f64| -> (f64, f64) {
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
                };

                for val in chunk.iter_mut() {
                    // Case A: mu >= 10
                    if mu >= 10.0 {
                        // Step N - Normal Sample
                        let t: f64 = (-2.0 * rng.f64().ln()).sqrt() * (2.0 * PI * rng.f64()).cos();
                        let g: f64 = s.mul_add(t, mu);
                        let mut u: f64 = 0.0;

                        if g >= 0.0 {
                            let k: f64 = g.floor();

                            // Step I - Immediate Acceptance
                            if k >= l {
                                *val = k as i64 + loc;
                                continue;
                            }

                            // Step S - Squeeze Acceptance
                            u = rng.f64();
                            if d * u >= (mu - k).powi(3) {
                                *val = k as i64 + loc;
                                continue;
                            }
                        }

                        if g >= 0.0 {
                            let k: f64 = g.floor();
                            let (px, py) = procedure_f(k);

                            // Discrete normal probabilities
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
                            let fy: f64 = omega * (chs_s + chs_c);

                            // Step Q - Quotient Acceptance
                            if fy - u * fy <= py * (px - fx).exp() {
                                *val = k as i64 + loc;
                                continue;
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
                            let (px, py) = procedure_f(k);

                            // Discrete normal probabilities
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
                            let fy: f64 = omega * (chs_s + chs_c);

                            // Step H - Hat Acceptance
                            if c * u.abs() <= py * (px + e).exp() - fy * (fx + e).exp() {
                                *val = k as i64 + loc;
                                break;
                            }
                        }
                    }

                    // Case B: mu < 10
                    else {
                        let p0: f64 = (-mu).exp();
                        let mut p: f64 = p0;
                        let mut q: f64 = p0;
                        let u: f64 = rng.f64();

                        if u <= p0 {
                            *val = loc;
                            continue;
                        }

                        let mut pushed: bool = false;
                        for i in 1..=35 {
                            p *= mu / (i as f64);
                            q += p;
                            if u <= q {
                                *val = i as i64 + loc;
                                pushed = true;
                                break;
                            }
                        }
                        if !pushed {
                            *val = 35_i64 + loc;
                        }
                    }
                }
            });
    }

    // Output(s)
    return Ok(result);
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

pub fn ppf(q: f64, mu: f64, loc: i64) -> PMFResult<f64> {
    // Input(s)
    if q < 0.0 || q > 1.0 || !(q.is_finite()) {
        return Err(PMFError::value("Parameter 'q' must be within the interval [0; 1]."));
    }

    if mu < 0.0 || !(mu.is_finite()) {
        return Err(PMFError::value("Parameter 'mu' must be within the interval [0; +∞)."));
    }

    // Engine
    let result: f64;

    // Edge cases
    if mu == 0.0 {
        return Ok(loc as f64);
    }
    else if q == 0.0 {
        return Ok(loc as f64);
    }
    else if q == 1.0 {
        return Ok(INFINITY);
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
    result = lo as f64;
    
    // Output(s)
    return Ok(result);
}

pub fn isf(q: f64, mu: f64, loc: i64) -> PMFResult<f64> {
    // Input(s)
    if q < 0.0 || q > 1.0 || !(q.is_finite()) {
        return Err(PMFError::value("Parameter 'q' must be within the interval [0; 1]."));
    }

    if mu < 0.0 || !(mu.is_finite()) {
        return Err(PMFError::value("Parameter 'mu' must be within the interval [0; +∞)."));
    }

    // Engine
    let result: f64;

    // Edge cases
    if mu == 0.0 {
        return Ok(loc as f64);
    }
    else if q == 1.0 {
        return Ok(loc as f64);
    }
    else if q == 0.0 {
        return Ok(INFINITY);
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
    result = lo as f64;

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

        _ => (mu + 1.0 / 3.0 - 0.02 / mu + loc as f64).floor() as i64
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
/// # rvs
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
/// ## References
/// * [Poisson Distribution](https://en.wikipedia.org/wiki/Poisson_distribution)
/// * [Computer Generation of Poisson Deviates from Modified Normal Distributions](https://doi.org/10.1145/355993.355997)
/// * [Box-Muller Transform](https://en.wikipedia.org/wiki/Box%E2%80%93Muller_transform)
/// * [Exponential Distribution](https://en.wikipedia.org/wiki/Exponential_distribution)
/// * [Horner's method](https://en.wikipedia.org/wiki/Horner%27s_method)
/// * [Compensated Horner Scheme](https://doi.org/10.4230/DagSemProc.05391.3)
#[pyfunction(name = "rvs")]
#[pyo3(signature = (mu, loc = 0, size = 1, random_state = None))]
pub fn rvs_py(mu: f64, loc: i64, size: usize, random_state: Option<u64>) -> PMFResult<PySeries> {
    let result: Vec<i64> = rvs(mu, loc, size, random_state)?;
    let s: Series = Int64Chunked::from_vec("poisson".into(), result).into_series();
    return Ok(PySeries(s));
}

/// # pmf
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
/// ![poisson.pmf(k, μ, loc)](https://latex.codecogs.com/svg.image?f(k%7C%5Cmu,loc)=%5Cleft%5C%7B%5Cbegin%7Bmatrix%7D1,&%5Ctext%7Bif%7D%5C;k-%5Ctext%7Bloc%7D=0%5C;%5Ctext%7Band%7D%5C;%5Cmu=0,%5C%5C%5Cdfrac%7B%5Cmu%5E%7B%5C,k-%5Ctext%7Bloc%7D%7De%5E%7B-%5Cmu%7D%7D%7B(k-%5Ctext%7Bloc%7D)!%7D,&%5Ctext%7Bif%7D%5C;k-%5Ctext%7Bloc%7D%5Cge%200,%5C%5C0,&%5Ctext%7Botherwise%7D%5Cend%7Bmatrix%7D%5Cright.)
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
#[pyo3(signature = (k, mu, loc = 0))]
pub fn pmf_py(k: i64, mu: f64, loc: i64) -> PMFResult<f64> {
    pmf(k, mu, loc)
}

/// # cdf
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
/// ![poisson.cdf(k, mu, loc)](https://latex.codecogs.com/svg.image?%20F(k%7C%5Cmu,loc)=%5Csum_%7Bi=0%7D%5E%7B%5Clfloor%20k-%5Ctext%7Bloc%7D%5Crfloor%7D%5Cfrac%7Be%5E%7B-%5Cmu%7D%5Cmu%5Ei%7D%7Bi!%7D)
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
#[pyo3(signature = (k, mu, loc = 0))]
pub fn cdf_py(k: i64, mu: f64, loc: i64) -> PMFResult<f64> {
    cdf(k, mu, loc)
}

/// # sf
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
/// ![poisson.sf(k, mu, loc)](https://latex.codecogs.com/svg.image?S(k%7C%5Cmu,loc)=1-%5Csum%5Climits_%7Bi=0%7D%5E%7B%5Clfloor%20k-%5Ctext%7Bloc%7D%5Crfloor%7D%5Cfrac%7Be%5E%7B-%5Cmu%7D%5Cmu%5Ei%7D%7Bi!%7D)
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
#[pyo3(signature = (k, mu, loc = 0))]
pub fn sf_py(k: i64, mu: f64, loc: i64) -> PMFResult<f64> {
    sf(k, mu, loc)
}

/// # ppf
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
/// ![poisson.ppf(q, mu, loc)](https://latex.codecogs.com/svg.image?F%5E%7B-1%7D(q%7C%5Cmu,loc)=%5Cmin%7Bk%5Cin%5C%7B%5C,loc,%5C;loc&plus;1,%5C;loc&plus;2,%5C;%5Cldots%5C,%5C%7D%7D:P(X%5Cle%20k)%5Cge%20q)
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
#[pyo3(signature = (q, mu, loc = 0))]
pub fn ppf_py(q: f64, mu: f64, loc: i64) -> PMFResult<f64> {
    ppf(q, mu, loc)
}

/// # isf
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
/// ![poisson.isf(q, mu, loc)](https://latex.codecogs.com/svg.image?%20S%5E%7B-1%7D(q%7C%5Cmu,loc)=%5Cmin%5C%7Bk%5Cge%20loc:P(X%3Ek)%5Cle%20q%5C%7D)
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
#[pyo3(signature = (q, mu, loc = 0))]
pub fn isf_py(q: f64, mu: f64, loc: i64) -> PMFResult<f64> {
    isf(q, mu, loc)
}

/// # median
/// Computes the median of a Poisson distribution with rate parameter `mu`,
/// optionally shifted by a location parameter `loc`.
///
/// For a Poisson distribution with rate parameter `mu` and location shift `loc`,
/// the median is the smallest integer `k` such that the cumulative distribution
/// function (CDF) at `k` is at least 0.5, shifted by `loc`. The formula used
/// is an approximation for the median of a Poisson distribution, valid for `mu > 0`.
/// For `mu = 0`, the distribution is degenerate, and the median is simply `loc`.
///
/// ## Mathematical Definition
/// For a Poisson distribution with rate parameter `mu` and location shift `loc`,
/// the median is:
///
/// ![poisson.median(mu, loc)](https://latex.codecogs.com/svg.image?m=%5Cleft%5Clfloor%5Cmu&plus;%5Cfrac%7B1%7D%7B3%7D-%5Cfrac%7B0.02%7D%7B%5Cmu%7D&plus;loc%5Cright%5Crfloor)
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
#[pyo3(signature = (mu, loc = 0))]
pub fn median_py(mu: f64, loc: i64) -> PMFResult<i64> {
    median(mu, loc)
}

/// # mean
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
/// ![poisson.mean(mu, loc)](https://latex.codecogs.com/svg.image?%5Cmathbb%7BE%7D%5BX%5D=%5Cmu&plus;loc)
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
#[pyo3(signature = (mu, loc = 0))]
pub fn mean_py(mu: f64, loc: i64) -> PMFResult<f64> {
    mean(mu, loc)
}

/// # var
/// Computes the variance of a Poisson distribution with rate parameter `mu`.
///
/// For a Poisson distribution with rate parameter `mu`, the variance is equal to the rate parameter.
///
/// ## Mathematical Definition
/// For a Poisson distribution with rate parameter `mu`, the variance is:
///
/// ![poisson.var(mu)](https://latex.codecogs.com/svg.image?%5Csigma%5E2%28X%29%20%3D%20%5Cmu)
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
#[pyo3(signature = (mu, loc = 0))]
pub fn var_py(mu: f64, loc: i64) -> PMFResult<f64> {
    var(mu, loc)
}

/// # std
/// Computes the standard deviation of a Poisson distribution with rate parameter `mu`.
///
/// For a Poisson distribution with rate parameter `mu`, the standard deviation is equal to the square
/// root of the rate parameter.
///
/// ## Mathematical Definition
/// For a Poisson distribution with rate parameter `mu`, the standard deviation is:
///
/// ![poisson.std(mu)](https://latex.codecogs.com/svg.image?%5Csigma%28X%29%20%3D%20%5Csqrt%7B%5Cmu%7D)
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
#[pyo3(signature = (mu, loc = 0))]
pub fn std_py(mu: f64, loc: i64) -> PMFResult<f64> {
    std(mu, loc)
}

/// # interval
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
/// ![poisson.interval(confidence, mu, loc)](https://latex.codecogs.com/svg.image?%5BL,U%5D=%5Cleft%5BQ%5Cleft(%5Cfrac%7B%5Calpha%7D%7B2%7D,%5Cmu,loc%5Cright),Q%5Cleft(1-%5Cfrac%7B%5Calpha%7D%7B2%7D,%5Cmu,loc%5Cright)%5Cright%5D,%5Cquad%5Calpha=1-confidence)
/// 
/// Where `Q(q, mu, loc)` is the Poisson distribution quantile function (PPF).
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
/// ## References
/// * [Poisson Distribution](https://en.wikipedia.org/wiki/Poisson_distribution)
/// * [Confidence Interval](https://en.wikipedia.org/wiki/Confidence_interval)
/// * [Quantile Function](https://en.wikipedia.org/wiki/Quantile_function)
#[pyfunction(name = "interval")]
#[pyo3(signature = (confidence, mu, loc = 0))]
pub fn interval_py(confidence: f64, mu: f64, loc: i64) -> PMFResult<(f64, f64)> {
    interval(confidence, mu, loc)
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
