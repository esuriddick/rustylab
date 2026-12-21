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
use rayon::prelude::*;
use fastrand::Rng;
use serde::Deserialize;
use crate::constants::{CHUNK_SIZE, LN_2PI};
use crate::utils::{vec_to_pyseries, splitmix64, cloader_stirlerr, cloader_bd0, betainc_engine, two_sum, two_prod};

//-----------------------------------------------------------------------------#
// ---- BINOMIAL DISTRIBUTION
//-----------------------------------------------------------------------------#

// RUST
//-----------------------------------------------------------------------------#
#[allow(clippy::neg_cmp_op_on_partial_ord)] // `!(a > b)` sends NaN down this branch on purpose
fn rvs_inverse_transformation(n: u64, p: f64, rng: &mut Rng) -> u64 {
    // Edge Cases
    if n == 0 || p == 0.0 {
        return 0;
    }
    if p == 1.0 {
        return n;
    }

    // Step 0: Use symmetry to reduce expected iterations
    let flip: bool = p > 0.5;
    let p: f64 = if flip { 1.0 - p } else { p };

    // Step 1: Set variables
    let q: f64 = 1.0 - p;
    let s: f64 = p / q;
    let a: f64 = (n as f64 + 1.0) * s;
    // (1 − p)^n. `n as i32` wraps above i32::MAX (3e9 → −1294967296: r > 1, every draw 0), so
    // take the log there. Below it `powi` stays, which keeps every existing seeded stream.
    let mut r: f64 = if n <= i32::MAX as u64 {
        q.powi(n as i32)
    } else {
        ((n as f64) * (-p).ln_1p()).exp()
    };

    // Step 2: Draw uniform
    let mut u: f64 = rng.f64();
    let mut x: u64 = 0u64;

    // Steps 3 and 4: Inverse transform loop
    if u <= r {
        return if flip { n - x } else { x };
    }

    loop {
        u -= r;
        x += 1;
        r *= a / (x as f64) - s;

        // The mass ran out before u did - rounding in the running `u -= r`, or the zero factor
        // at x = n + 1. Return the last point that still had mass, never one past n: without
        // this the loop spins forever, and `n - x` would underflow.
        if !(r > 0.0) {
            let k: u64 = (x - 1).min(n);
            return if flip { n - k } else { k };
        }
        if u <= r {
            return if flip { n - x } else { x };
        }
    }
}

#[allow(clippy::neg_cmp_op_on_partial_ord)] // `!(a > b)` sends NaN down this branch on purpose
fn rvs_btpe_step5(n: u64, r: f64, q: f64, m: f64, x_m: f64, y: i64, v: f64) -> bool {
    let k: f64 = (y as f64 - m).abs();

    // Step 5.1: Recursive evaluation of f(y) starting from mode
    if k <= 20.0 || k >= (n as f64 * q * r) / 2.0 - 1.0 {
        let s: f64 = r / q;
        let a: f64 = s * (n as f64 + 1.0);
        let mut f: f64 = 1.0;
        if m < y as f64 {
            let mut i: f64 = m;
            while i < y as f64 {
                i += 1.0;
                f *= a / i - s;
            };
        } else if m > y as f64 {
            let mut i: f64 = y as f64;
            while i < m {
                i += 1.0;
                f /= a / i - s;
            };
        }

        return !(v > f);
    } else {
        // Step 5.2: Squeezing
        let rho: f64 = (k  / (n as f64 * q * r)) * ((k * (k / 3.0  + 0.625) + 1.0 / 6.0) / (n as f64 * q * r) + 0.5);
        let t: f64 = -(k * k) / (2.0 * (n as f64 * q * r));
        let a: f64 = v.ln();
        if a < t - rho {
            return true;
        } else if a > t + rho {
            return false;
        } else {
            // Step 5.3: Final Acceptance/ Rejection Test
            let x1: f64 = y as f64 + 1.0;
            let f1: f64 = m + 1.0;
            let z: f64 = n as f64 + 1.0 - m;
            let w: f64 = n as f64 - y as f64 + 1.0;
            let x2: f64 = x1 * x1;
            let f2: f64 = f1 * f1;
            let z2: f64 = z * z;
            let w2: f64 = w * w;

            return !(a > x_m * (f1 / x1).ln() + (n  as f64 - m + 0.5) * (z / w).ln()
            + (y as f64 - m) * ((w * r) / (x1 * q)).ln()
            + (13860.0 - (462.0 - (132.0 - (99.0 - 140.0 / f2) / f2) / f2) / f2) / f1 / 166320.0
            + (13860.0 - (462.0 - (132.0 - (99.0 - 140.0 / z2) / z2) / z2) / z2) / z / 166320.0
            + (13860.0 - (462.0 - (132.0 - (99.0 - 140.0 / x2) / x2) / x2) / x2) / x1 / 166320.0
            + (13860.0 - (462.0 - (132.0 - (99.0 - 140.0 / w2) / w2) / w2) / w2) / w / 166320.0);
        }
    }
}

fn rvs_btpe(n: u64, p: f64, rng: &mut Rng) -> u64 {

    // Edge Cases
    if n == 0 || p == 0.0 {
        return 0;
    }
    if p == 1.0 {
        return n;
    }

    // Step 0: Set-up constants as functions of n and p
    let r: f64 = p.min(1.0 - p);
    let q: f64 = 1.0 - r;
    let nr: f64 = n as f64 * r;
    let f_m: f64 = nr + r;
    let m: f64 = f_m.floor();
    let p1: f64 = (2.195 * ((nr * q).sqrt()) - 4.6 * q).floor() + 0.5;
    let x_m: f64 = m + 0.5;
    let x_l: f64 = x_m - p1;
    let x_r: f64 = x_m + p1;
    let c: f64 = 0.134 + 20.5 / (15.3 + m);
    let a: f64 = (f_m - x_l) / (f_m - x_l * r);
    let lambda_l: f64 = a * (1.0 + a / 2.0);
    let a: f64 = (x_r - f_m) / (x_r * q);
    let lambda_r: f64 = a * (1.0 + a / 2.0);
    let p2: f64 = p1 * (1.0 + 2.0 * c);
    let p3: f64 = p2 + c / lambda_l;
    let p4: f64 = p3 + c / lambda_r;

    loop {
        // Step 1a: Generate u ~ U(0, p4) for selecting the region
        let u: f64 = rng.f64() * p4;
        let mut v: f64 = rng.f64();
        let mut y: i64;
        // Step 1b: Triangular region
        if u <= p1 {
            y = (x_m - p1 * v + u).floor() as i64;

            // Go to Step 6
            if p > 0.5 {
                y = n as i64 - y;
            }
            return y as u64;
        }

        // Step 2: Parallelogram region
        else if u <= p2 {
            let x: f64 = x_l + (u - p1) / c;
            v = v * c + 1.0 - (m - x + 0.5).abs() / p1;
            if v <= 1.0 {
                y = x.floor() as i64;
                
                // Go to Step 5
                if rvs_btpe_step5(n, r, q, m, x_m, y, v) {

                    // Go to Step 6
                    if p > 0.5 {
                        y = n as i64 - y;
                    }
                    return y as u64;
                    
                } else {
                    continue;
                }
            }
            
            else {
                continue;
            }
        }

        // Step 3: Left exponential tail
        else if u <= p3 {
            y = (x_l + v.ln() / lambda_l).floor() as i64;
            if y < 0 {
                continue;
            } else {
                v *= (u - p2) * lambda_l;

                // Go to Step 5
                if rvs_btpe_step5(n, r, q, m, x_m, y, v) {

                    // Go to Step 6
                    if p > 0.5 {
                        y = n as i64 - y;
                        
                    }
                    return y as u64;

                } else {
                    continue;
                }
            }
        }

        // Step 4: Right exponential tail
        else {
            y = (x_r - v.ln() / lambda_r).floor() as i64;
            if y > n as i64 {
                continue;
            } else {
                v *= (u - p3) * lambda_r;

                // Go to Step 5
                if rvs_btpe_step5(n, r, q, m, x_m, y, v) {

                    // Go to Step 6
                    if p > 0.5 {
                        y = n as i64 - y;
                    }
                    return y as u64;

                } else {
                    continue;
                }
            }
        }
    }
}

pub fn rvs(n: u64, p: f64, loc: i64, size: usize, random_state: Option<u64>) -> PMFResult<Vec<i64>> {
    // Input(s)
    if p < 0.0 || p > 1.0 || !(p.is_finite()) {
        return Err(PMFError::value("Parameter 'p' must be within the interval [0; 1]."));
    }

    if size == 0 {
        return Err(PMFError::value("Parameter 'size' must be greater than 0."));
    }

    // Engine
    let base_seed: u64 = random_state.unwrap_or_else(|| fastrand::u64(..));
    let use_btpe: bool = p.min(1.0 - p) >= 10.0 / n as f64;
    let mut result: Vec<i64> = vec![0; size];
    result
            .par_chunks_mut(CHUNK_SIZE)
            .enumerate()
            .for_each(|(chunk_idx, chunk)| {
                let seed: u64 = splitmix64(base_seed.wrapping_add(chunk_idx as u64));
                let mut rng: Rng = Rng::with_seed(seed);
                for val in chunk.iter_mut() {
                    *val = {
                        if use_btpe {
                            rvs_btpe(n, p, &mut rng) as i64 + loc
                        } else {
                            rvs_inverse_transformation(n, p, &mut rng) as i64 + loc
                        }
                    }
                }
            });

    // Output(s)
    return Ok(result);
}

/// One Binomial draw, keyed by `index` rather than by position in a stream.
///
/// The value depends only on this row's own `(n, p, loc, base_seed, index)`, so it
/// survives however Polars decides to split, reorder or slice the column - and it does
/// split: under the streaming engine an elementwise plugin is called once per morsel,
/// out of order. `splitmix64` is a bijection, so distinct indices give distinct,
/// decorrelated seeds.
///
/// This is deliberately *not* the seeding `rvs` uses, which walks one sequential stream
/// per `CHUNK_SIZE` chunk. The two cannot be made to agree: both samplers reject, so
/// the j-th variate of a stream is unreachable without drawing the j-1 before it.
fn rvs_at(n: u64, p: f64, loc: i64, base_seed: u64, index: u64) -> PMFResult<i64> {
    // Input(s)
    if p < 0.0 || p > 1.0 || !(p.is_finite()) {
        return Err(PMFError::value("Parameter 'p' must be within the interval [0; 1]."));
    }

    // Engine
    let mut rng: Rng = Rng::with_seed(splitmix64(base_seed ^ splitmix64(index)));

    // Chosen per row here, not hoisted as in `rvs`, because n and p vary per row. The
    // test is two flops next to a rejection sampler, and `rvs_btpe` rebuilds its Step 0
    // constants on every call regardless. `10.0 / 0.0` is `inf`, so `n == 0` takes the
    // inverse-transform branch, which returns 0.
    let draw: u64 = if p.min(1.0 - p) >= 10.0 / n as f64 {
        rvs_btpe(n, p, &mut rng)
    } else {
        rvs_inverse_transformation(n, p, &mut rng)
    };

    // Output(s)
    return Ok(draw as i64 + loc);
}

/// Largest n for which every binomial coefficient C(n, k) is exactly
/// representable in f64 (C(56, 28) ≈ 7.6e15 < 2^53).
const EXACT_COEFF_N_MAX: u64 = 56;

pub fn pmf(k: i64, n: u64, p: f64, loc: i64) -> PMFResult<f64> {
    // Input(s)
    if k > loc + n as i64 {
        return Err(PMFError::value("Parameter 'k' must be ≤ 'loc + n'."));
    }
    if k < loc && loc > 0 && k > 0 {
        return Err(PMFError::value("Parameter 'k' must be ≥ 'loc'."));
    }

    if p < 0.0 || p > 1.0 || !(p.is_finite()) {
        return Err(PMFError::value("Parameter 'p' must be within the interval [0; 1]."));
    }

    // Engine
    let k_shifted: i64 = k - loc;

    let result: f64 = if k_shifted < 0 {
        0.0
    } else if p == 0.0 {
        if k_shifted == 0 { 1.0 } else { 0.0 }
    } else if p == 1.0 {
        if k_shifted == n as i64 { 1.0 } else { 0.0 }
    } else if n <= EXACT_COEFF_N_MAX {
        // C(n,k) exactly, via the integer recurrence (use the symmetric
        // side to halve the loop; intermediate products stay within u64).
        let m: u64 = if (k_shifted as u64) > n / 2 {
            n - k_shifted as u64
        } else {
            k_shifted as u64
        };
        let mut c: u64 = 1;
        for j in 0..m {
            c = c * (n - j) / (j + 1);
        }
 
        // q = 1 - p held as an exact double-double (qh + ql == 1 - p).
        let (qh, ql): (f64, f64) = two_sum(1.0, -p);
 
        // two_prod-compensated product (Ogita-Rump-Oishi): C(n,k) · p^k · q^(n-k).
        let mut prod: f64 = c as f64;
        let mut e:    f64 = 0.0;

        for _ in 0..k_shifted {
            // Error-free transformation: t + r == prod · p
            let (t, r): (f64, f64) = two_prod(prod, p);

            // Compensation: propagate the running error through the factor,
            // then absorb this step's rounding error
            e = e * p + r;
            prod = t;
        }

        for _ in 0..(n as i64 - k_shifted) {
            // Error-free transformation: t + r == prod · qh
            let (t, r): (f64, f64) = two_prod(prod, qh);

            // Compensation: `prod · ql` accounts for the low part of the
            // double-double q = qh + ql (== 1 - p exactly)
            e = e * qh + (r + prod * ql);
            prod = t;
        }

        prod + e
    } else if k_shifted == 0 {
        (n as f64 * (-p).ln_1p()).exp()   // (1 - p)^n
    } else if k_shifted == n as i64 {
        (n as f64 * p.ln()).exp()         // p^n
    } else {
        let q:  f64 = 1.0 - p;
        let lc: f64 = cloader_stirlerr(n as f64) - cloader_stirlerr(k_shifted as f64) - cloader_stirlerr(n as f64 - k_shifted as f64)
                    - cloader_bd0(k_shifted as f64, (n as f64) * p) - cloader_bd0(n as f64 - k_shifted as f64, (n as f64) * q);
        let lf: f64 = LN_2PI + (k_shifted as f64).ln() + (-(k_shifted as f64) / (n as f64)).ln_1p();
        (lc - 0.5 * lf).exp()
    };

    // Output(s)
    return Ok(result);
}

/// Number of PMF terms below which the tail is summed directly instead of
/// evaluated through bratio. In this regime TOMS708 computes the LARGE tail
/// and derives the small one as 1 - w1, capping relative accuracy at ~1e-12;
/// direct summation of the few terms is roughly an order of magnitude better.
/// Beyond ~60 terms the two approaches converge, so 50 captures the worst
/// region (verified empirically on an (n, p, k) grid vs 40-digit reference).
const TAIL_SUM_CUTOFF: i64 = 50;

/// Sums pmf(i, n, p) for i in [from; to] according to a
/// two-level compensated summation (first-level Kahan-Babuška-Neumaier,
/// second-level iterative Kahan-Babuška).
fn tail_sum(from: i64, to: i64, n: u64, p: f64) -> PMFResult<f64> {
    let mut sum: f64 = 0.0;
    let mut cs:  f64 = 0.0;
    let mut ccs: f64 = 0.0;
 
    for i in from..=to {
        let term: f64 = pmf(i, n, p, 0)?;
 
        // First-level compensation (Kahan-Babuška-Neumaier)
        let mut t: f64 = sum + term;
        let c: f64 = if sum.abs() >= term.abs() {
            (sum - t) + term
        } else {
            (term - t) + sum
        };
        sum = t;
 
        // Second-level compensation (iterative Kahan-Babuška)
        t = cs + c;
        let cc: f64 = if cs.abs() >= c.abs() {
            (cs - t) + c
        } else {
            (c - t) + cs
        };
        cs = t;
        ccs += cc;
    }
 
    // Clamp: accumulated pmf error may push the sum a few ulps above 1.
    return Ok(((sum + cs) + ccs).min(1.0));
}

pub fn cdf(k: i64, n: u64, p: f64, loc: i64) -> PMFResult<f64> {
    // Input(s)
    if k > loc + n as i64 {
        return Err(PMFError::value("Parameter 'k' must be ≤ 'loc + n'."));
    }
    if k < loc && loc > 0 && k > 0 {
        return Err(PMFError::value("Parameter 'k' must be ≥ 'loc'."));
    }

    if p < 0.0 || p > 1.0 || !(p.is_finite()) {
        return Err(PMFError::value("Parameter 'p' must be within the interval [0; 1]."));
    }

    // Engine
    let k_shifted: i64 = k - loc;
   
    let result: f64 = match k_shifted {
        _ if k_shifted >= n as i64 => 1.0,

        _ if k_shifted < 0 => 0.0,

        _ if k_shifted < TAIL_SUM_CUTOFF => {
            tail_sum(0, k_shifted, n, p)?
        },

        _ => betainc_engine(
            (n as i64 - k_shifted) as f64
            ,(k_shifted + 1) as f64
            ,1.0 - p
            ,p
            ,true
        )?
    };

    // Output(s)
    return Ok(result);
}

pub fn sf(k: i64, n: u64, p: f64, loc: i64) -> PMFResult<f64> {
    // Input(s)
    if k > loc + n as i64 {
        return Err(PMFError::value("Parameter 'k' must be ≤ 'loc + n'."));
    }
    if k < loc && loc > 0 && k > 0 {
        return Err(PMFError::value("Parameter 'k' must be ≥ 'loc'."));
    }

    if p < 0.0 || p > 1.0 || !(p.is_finite()) {
        return Err(PMFError::value("Parameter 'p' must be within the interval [0; 1]."));
    }

    // Engine
    let k_shifted: i64 = k - loc;
    
    let result: f64 = match k_shifted {
        _ if k_shifted >= n as i64 => 0.0,

        _ if k_shifted < 0 => 1.0,

        _ if (n as i64 - k_shifted) <= TAIL_SUM_CUTOFF => {
            tail_sum(k_shifted + 1, n as i64, n, p)?
        },

        _ => betainc_engine(
            (k_shifted + 1) as f64
            ,(n as i64 - k_shifted) as f64
            ,p
            ,1.0 - p
            ,true
        )?
    };

    // Output(s)
    return Ok(result);
}

pub fn ppf(q: f64, n: u64, p: f64, loc: i64) -> PMFResult<i64> {
    // Input(s)
    if q < 0.0 || q > 1.0 || !(q.is_finite()) {
        return Err(PMFError::value("Parameter 'q' must be within the interval [0; 1]."));
    }

    if p < 0.0 || p > 1.0 || !(p.is_finite()) {
        return Err(PMFError::value("Parameter 'p' must be within the interval [0; 1]."));
    }

    // Engine
    // Edge Cases
    if q == 0.0 {
        return Ok(loc);
    }
    else if q == 1.0 {
        return Ok(loc + n as i64);
    }
    if p == 0.0 {
        return Ok(loc)
    }
    else if p == 1.0 {
        return Ok(loc + n as i64);
    }

    // Binary Search
    let mut left: i64 = 0;
    let mut right: i64 = n as i64;
    while left < right {
        let mid: i64 = left + (right - left) / 2;
        let cur_cdf: f64 = cdf(mid, n, p, 0)?;
        if cur_cdf < q {
            left = mid + 1
        } else {
            right = mid
        }
    }
    let result: i64 = left + loc;

    // Output(s)
    return Ok(result);
}

pub fn isf(q: f64, n: u64, p: f64, loc: i64) -> PMFResult<i64> {
    // Input(s)
    if q < 0.0 || q > 1.0 || !(q.is_finite()) {
        return Err(PMFError::value("Parameter 'q' must be within the interval [0; 1]."));
    }

    if p < 0.0 || p > 1.0 || !(p.is_finite()) {
        return Err(PMFError::value("Parameter 'p' must be within the interval [0; 1]."));
    }

    // Engine
    // Edge Cases
    if q == 1.0 {
        return Ok(loc);
    }
    else if q == 0.0 {
        return Ok(loc + n as i64);
    }
    if p == 0.0 {
        return Ok(loc);
    }
    else if p == 1.0 {
        return Ok(loc + n as i64);
    }

    // Binary Search
    let mut left: i64 = 0;
    let mut right: i64 = n as i64;
    while left < right {
        let mid: i64 = left + (right - left) / 2;
        let cur_sf: f64 = sf(mid, n, p, 0)?;
        if cur_sf > q {
            left = mid + 1
        } else {
            right = mid
        }
    }
    let result: i64 = left + loc;

    // Output(s)
    return Ok(result);
}

pub fn median(n: u64, p: f64, loc: i64) -> PMFResult<i64> {
    // Input(s)
    if p < 0.0 || p > 1.0 || !(p.is_finite()) {
        return Err(PMFError::value("Parameter 'p' must be within the interval [0; 1]."));
    }

    // Engine
    let result: i64;

    // Case 01: Edge cases
    if p == 0.0 || p == 1.0 {
        result = (n as f64 * p) as i64 + loc;
    }

    // Case 02: Distribution is symmetric
    else if p == 0.5 {
        result = ((n as f64) / 2.0).floor() as i64 + loc;
    }

    // Case 03: Exact computation
    else {
        result = ppf(0.5, n, p, loc)?;
    }

    // Output(s)
    return Ok(result);
}

pub fn mean(n: u64, p: f64, loc: i64) -> PMFResult<f64> {
    // Input(s)
    if p < 0.0 || p > 1.0 || !(p.is_finite()) {
        return Err(PMFError::value("Parameter 'p' must be within the interval [0; 1]."));
    }

    // Engine
    let result: f64 = (n as f64) * p + (loc as f64);
    
    // Output(s)
    return Ok(result);
}

pub fn var(n: u64, p: f64, _loc: i64) -> PMFResult<f64> {
    // Input(s)
    if p < 0.0 || p > 1.0 || !(p.is_finite()) {
        return Err(PMFError::value("Parameter 'p' must be within the interval [0; 1]."));
    }

    // Engine
    let result: f64 = (n as f64) * p * (1.0 - p);
    
    // Output(s)
    return Ok(result);
}

pub fn std(n: u64, p: f64, _loc: i64) -> PMFResult<f64> {
    // Input(s)
    if p < 0.0 || p > 1.0 || !(p.is_finite()) {
        return Err(PMFError::value("Parameter 'p' must be within the interval [0; 1]."));
    }

    // Engine
    let result: f64 = ((n as f64) * p * (1.0 - p)).sqrt();
    
    // Output(s)
    return Ok(result);
}

pub fn interval(confidence: f64, n: u64, p: f64, loc: i64) -> PMFResult<(i64, i64)> {
    // Input(s)
    if confidence < 0.0 || confidence > 1.0 || !(confidence.is_finite()) {
        return Err(PMFError::value("Parameter 'confidence' must be within the interval [0; 1]."));
    }

    if p < 0.0 || p > 1.0 || !(p.is_finite()) {
        return Err(PMFError::value("Parameter 'p' must be within the interval [0; 1]."));
    }

    // Engine
    let alpha: f64 = 1.0 - confidence;
    let lower_q: f64 = alpha / 2.0;
    let lower: i64 = ppf(lower_q, n, p, loc)?;
    let upper: i64 = isf(lower_q, n, p, loc)?;
    let result: (i64, i64) = (lower, upper);
    
    // Output(s)
    return Ok(result);
}

// PYTHON
//-----------------------------------------------------------------------------#
/// # Random Variates [rvs]
/// Generates random variates from the Binomial distribution, optionally shifted
/// by a location parameter `loc`.
/// 
/// This function implements two exact sampling algorithms:
/// - **BTPE (Binomial, Triangle, Parallelogram, Exponential)** for efficient
///   generation when `n * min(p, 1 - p) ≥ 10`.
/// - **Inverse Transformation** for small means, where it is faster and more
///   numerically stable.
/// 
/// The Binomial distribution models the number of successes in `n` independent
/// Bernoulli trials with success probability `p`. The optional `loc` parameter
/// shifts the support so that returned values lie in:
/// 
/// ```text
/// { loc, loc + 1, ..., loc + n }
/// ```
/// 
/// ## Arguments
/// * `n` — Total number of independent trials.
/// * `p` — Probability of success in a single trial.
/// * `loc` — Location shift applied to the support of the distribution (default: 0).
/// * `size` — Number of random variates to generate (default: 1).
/// * `random_state` — Seed for reproducible sampling (default: None).
///
/// ## Returns
/// A Polars Series of length `size` containing independent Binomial(`n`, `p`) random variates, each
/// shifted by `loc`.
/// 
/// ## Examples
/// ```
/// >>> from rustylab.stats import binom
/// 
/// >>> binom.rvs(20, 0.1, 0, 3, 123).to_list()
/// [1, 2, 1]
///
/// >>> binom.rvs(20, 0, 0, 1).to_list()
/// [0]
///
/// >>> binom.rvs(500, 0.5, 0, 3, 123).to_list()
/// [253, 259, 245]
/// ```
///
/// ## Polars
/// Unlike every other function in this module, `n`, `p` and `loc` are scalars here: `size`
/// already says how many variates to draw, so a Series-valued parameter would be a second,
/// conflicting way to spell the same thing. To draw one variate per row of a frame - each
/// with that row's own `n`, `p` and `loc` - use the expression form, where the frame supplies
/// the length:
///
/// ```python
/// >>> import polars as pl
/// >>> from rustylab import expr
/// >>> (pl.LazyFrame({"n": [20, 50], "p": [0.1, 0.5]})
/// ...     .with_columns(draw = expr.stats.binom.rvs("n", "p", random_state = 123))
/// ...     .collect())
/// ```
///
/// `binom.rvs` and `expr.stats.binom.rvs` do **not** produce the same values for the same
/// `random_state`, and cannot be made to. The function `binom.rvs` walks one sequential stream
/// per `CHUNK_SIZE` chunk; the expression keys each draw off the row index instead, so that the
/// result survives however Polars splits, reorders or slices the column. Both samplers reject, so
/// the j-th variate of a stream is unreachable without first drawing the j-1 before it. Seed
/// reproducibility holds *within* each form, never across them.
///
/// Inside `group_by(...).agg(...)` or `.over(...)` the row index restarts at 0 for each group, so every group silently receives the same draws — with or without a `random_state`. Pass a global identifier through the expression's `index` argument, for instance a column added by `with_row_index()` before grouping, to avoid it.
///
/// ```python
/// import polars as pl
/// from rustylab import expr
/// df = pl.DataFrame({"site": ["A"]*4 + ["B"]*4, "n": [20]*8, "p": [0.3]*8})
/// df.with_columns(draw = expr.stats.binom.rvs("n", "p", random_state=42).over("site"))
/// ```
///
/// ```
/// ┌──────┬─────┬─────┬──────┐
/// │ site ┆ n   ┆ p   ┆ draw │
/// ╞══════╪═════╪═════╪══════╡
/// │ A    ┆ 20  ┆ 0.3 ┆ 7    │
/// │ A    ┆ 20  ┆ 0.3 ┆ 8    │
/// │ A    ┆ 20  ┆ 0.3 ┆ 7    │
/// │ A    ┆ 20  ┆ 0.3 ┆ 6    │
/// │ B    ┆ 20  ┆ 0.3 ┆ 7    │  ← site B is a carbon copy of site A
/// │ B    ┆ 20  ┆ 0.3 ┆ 8    │
/// │ B    ┆ 20  ┆ 0.3 ┆ 7    │
/// │ B    ┆ 20  ┆ 0.3 ┆ 6    │
/// └──────┴─────┴─────┴──────┘
/// ```
///
/// `group_by().agg()` does the same thing — `A` and `B` both receive `[7, 8, 7, 6]`.
/// Two sites you meant to simulate independently are perfectly correlated, and nothing
/// errors.
///
/// In order to fix this, add a global row index before grouping and pass it as `index`:
///
/// ```python
/// df.with_row_index("row").with_columns(
///     draw = expr.stats.binom.rvs("n", "p", random_state=42, index="row").over("site")
/// )
/// ```
///
/// ```
/// ┌─────┬──────┬─────┬─────┬──────┐
/// │ row ┆ site ┆ n   ┆ p   ┆ draw │
/// ╞═════╪══════╪═════╪═════╪══════╡
/// │ 0   ┆ A    ┆ 20  ┆ 0.3 ┆ 7    │
/// │ 1   ┆ A    ┆ 20  ┆ 0.3 ┆ 8    │
/// │ 2   ┆ A    ┆ 20  ┆ 0.3 ┆ 7    │
/// │ 3   ┆ A    ┆ 20  ┆ 0.3 ┆ 6    │
/// │ 4   ┆ B    ┆ 20  ┆ 0.3 ┆ 8    │  ← independent now
/// │ 5   ┆ B    ┆ 20  ┆ 0.3 ┆ 6    │
/// │ 6   ┆ B    ┆ 20  ┆ 0.3 ┆ 9    │
/// │ 7   ┆ B    ┆ 20  ┆ 0.3 ┆ 4    │
/// └─────┴──────┴─────┴─────┴──────┘
/// ```
///
/// And for `agg`, with `with_row_index` before the `group_by`:
///
/// ```python
/// df.with_row_index("row").group_by("site", maintain_order=True).agg(
///     draws = expr.stats.binom.rvs("n", "p", random_state=42, index="row")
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
/// slicing. It is *not* equal to `stats.binom.rvs` with the same `random_state`: the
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
/// * [Binomial Distribution](https://en.wikipedia.org/wiki/Binomial_distribution)
/// * [Binomial random variate generation](https://doi.org/10.1145/42372.42381)
/// * [On the Average Runtime of an Open Source Binomial Random Variate Generation Algorithm](https://doi.org/10.48550/arXiv.2403.11018)
#[pyfunction(name = "rvs")]
#[pyo3(signature = (n, p, loc = 0, size = 1, random_state = None))]
pub fn rvs_py(py: Python<'_>, n: u64, p: f64, loc: i64, size: usize, random_state: Option<u64>) -> PMFResult<PySeries> {
    let result: Vec<i64> = rvs_detach(py, size, || rvs(n, p, loc, size, random_state))?;
    return Ok(vec_to_pyseries("binom", result));
}

/// # Probability Mass Function [pmf]
/// Computes the Probability Mass Function (PMF) of the Binomial distribution,
/// optionally shifted by a location parameter `loc`.
///
/// The Binomial PMF gives the probability of observing exactly `k` successes in `n`
/// independent Bernoulli trials, each with success probability `p`. The optional `loc`
/// parameter shifts the support of the distribution so that the random variable takes
/// values in `{loc, loc+1, ..., loc+n}`.
///
/// ## Mathematical Definition
/// For a Binomial(`n`, `p`) distribution with location shift `loc`, the PMF is:
/// 
// tex: f(k\mid n,p,\mathrm{loc})=\binom{n}{k-\mathrm{loc}}p^{\,k-\mathrm{loc}}(1-p)^{\,n-(k-\mathrm{loc})},\quad k=\mathrm{loc},\,\mathrm{loc}+1,\,\ldots,\,\mathrm{loc}+n
/// ![binom.pmf(k, n, p, loc)](https://codeberg.org/esuriddick/rustylab/raw/branch/main/images/equations/14fa59a969890865.svg)
///
/// ## Arguments
/// * `k` — Number of successes.
/// * `n` — Total number of independent trials.
/// * `p` — Probability of success in a single trial.
/// * `loc` — Location shift applied to the support of the distribution (default: 0).
/// When non‑zero, the PMF is evaluated at `k - loc`.
///
/// ## Returns
/// The probability of observing exactly `k` (shifted) successes in `n` trials, given the
/// probability of success in a single trial `p`.
/// 
/// ## Examples
/// ```
/// >>> from rustylab.stats import binom
/// 
/// >>> binom.pmf(3, 20, 0.1)
/// 0.1901198713761989
///
/// >>> binom.pmf(0, 20, 0)
/// 1.0
///
/// >>> binom.pmf(300, 500, 0.5)
/// 1.544255011223464e-06
/// ```
///
/// ## References
/// * [Binomial Distribution](https://en.wikipedia.org/wiki/Binomial_distribution)
/// * [Probability Mass Function](https://en.wikipedia.org/wiki/Probability_mass_function)
/// * [Accurate Sum and Dot Product](https://doi.org/10.1137/030601818)
/// * [Fast and Accurate Computation of Binomial Probabilities](https://www.r-project.org/doc/reports/CLoader-dbinom-2002.pdf)
#[pyfunction(name = "pmf")]
#[pyo3(signature = (k, n, p, loc = Arg::Scalar(0)))]
#[pyo3(text_signature = "(k, n, p, loc=0)")]
pub fn pmf_py(py: Python<'_>, k: Arg<i64>, n: Arg<u64>, p: Arg<f64>, loc: Arg<i64>) -> PyResult<Py<PyAny>> {
    broadcast4(py, k, n, p, loc, pmf)
}

/// # Cumulative Distribution Function [cdf]
/// Computes the Cumulative Distribution Function (CDF) of the Binomial distribution,
/// optionally shifted by a location parameter `loc`.
///
/// The Binomial CDF gives the probability of observing **at most** `k` successes in `n`
/// independent Bernoulli trials, each with success probability `p`. The optional `loc`
/// parameter shifts the support of the distribution so that the random variable takes
/// values in `{loc, loc+1, ..., loc+n}`.
///
/// ## Mathematical Definition
/// For a Binomial(`n`, `p`) distribution with location shift `loc`, the CDF is:
/// 
// tex: F(k\mid n,p,\mathrm{loc})=\sum_{i=0}^{k-\mathrm{loc}}\binom{n}{i}p^{i}(1-p)^{n-i},\quad k=\mathrm{loc},\mathrm{loc}+1,\ldots,\mathrm{loc}+n
/// ![binom.cdf(k, n, p, loc)](https://codeberg.org/esuriddick/rustylab/raw/branch/main/images/equations/18c1701879bf5e57.svg)
///
/// Equivalently, using the regularized incomplete beta function:
/// 
// tex: F(k\mid n,p,\mathrm{loc})=I_{1-p}(n-(k-\mathrm{loc}),\,k-\mathrm{loc}+1)
/// ![binom.cdf(k, n, p, loc)](https://codeberg.org/esuriddick/rustylab/raw/branch/main/images/equations/6d0ef19fb968f1a6.svg)
/// 
/// ## Arguments
/// * `k` — Upper bound on the number of observed successes.
/// * `n` — Total number of independent trials.
/// * `p` — Probability of success in a single trial.
/// * `loc` — Location shift applied to the support of the distribution (default: 0).
/// When non‑zero, the CDF is evaluated at `k - loc`.
///
/// ## Returns
/// The probability of observing **at most** `k` (shifted) successes in `n` trials, given
/// the probability of success in a single trial `p`.
/// 
/// ## Examples
/// ```
/// >>> from rustylab.stats import binom
/// 
/// >>> binom.cdf(3, 20, 0.1)
/// 0.8670466765656649
///
/// >>> binom.cdf(0, 20, 0)
/// 1.0
///
/// >>> binom.cdf(300, 500, 0.5)
/// 0.9999970742217401
/// ```
///
/// ## References
/// * [Binomial Distribution](https://en.wikipedia.org/wiki/Binomial_distribution)
/// * [Cumulative Distribution Function](https://en.wikipedia.org/wiki/Cumulative_distribution_function)
/// * [Improved Kahan–Babuška algorithm](https://en.wikipedia.org/wiki/Kahan_summation_algorithm#Precision)
#[pyfunction(name = "cdf")]
#[pyo3(signature = (k, n, p, loc = Arg::Scalar(0)))]
#[pyo3(text_signature = "(k, n, p, loc=0)")]
pub fn cdf_py(py: Python<'_>, k: Arg<i64>, n: Arg<u64>, p: Arg<f64>, loc: Arg<i64>) -> PyResult<Py<PyAny>> {
    broadcast4(py, k, n, p, loc, cdf)
}

/// # Survival Function [sf]
/// Computes the Survival Function (SF) of the Binomial distribution,
/// optionally shifted by a location parameter `loc`.
///
/// The Binomial SF gives the probability of observing **more than**
/// `k` successes in `n` independent Bernoulli trials, each with success probability `p`.
/// The optional `loc` parameter shifts the support of the distribution so that the
/// random variable takes values in `{loc, loc+1, ..., loc+n}`.
///
/// ## Mathematical Definition
/// For a Binomial(`n`, `p`) distribution with location shift `loc`, the survival
/// function is:
/// 
// tex: S(k\mid n,p,\mathrm{loc})=\sum_{i=k-\mathrm{loc}+1}^{n}\binom{n}{i}p^{i}(1-p)^{n-i},\quad k=\mathrm{loc},\mathrm{loc}+1,\ldots,\mathrm{loc}+n
/// ![binom.sf(k, n, p, loc)](https://codeberg.org/esuriddick/rustylab/raw/branch/main/images/equations/c3eef4af52d7e35a.svg)
///
/// Equivalently, using the regularized incomplete beta function:
/// 
// tex: S(k\mid n,p,\mathrm{loc})=I_{p}(k-\mathrm{loc}+1,\;n-(k-\mathrm{loc}))
/// ![binom.sf(k, n, p, loc)](https://codeberg.org/esuriddick/rustylab/raw/branch/main/images/equations/18107d59069fca67.svg)
/// 
/// ## Arguments
/// * `k` — Number of successes that the outcome must exceed.
/// * `n` — Total number of independent trials.
/// * `p` — Probability of success in a single trial.
/// * `loc` — Location shift applied to the support of the distribution (default: 0).
/// When non‑zero, the SF is evaluated at `k - loc`.
///
/// ## Returns
/// The probability of observing **more than** `k` (shifted) successes in `n` trials,
/// given the probability of success in a single trial `p`.
/// 
/// ## Examples
/// ```
/// >>> from rustylab.stats import binom
/// 
/// >>> binom.sf(3, 20, 0.1)
/// 0.1329533234343351
///
/// >>> binom.sf(0, 20, 0)
/// 0.0
///
/// >>> binom.sf(300, 500, 0.5)
/// 2.9257782599031383e-06
/// ```
///
/// ## References
/// * [Binomial Distribution](https://en.wikipedia.org/wiki/Binomial_distribution)
/// * [Survival Function](https://en.wikipedia.org/wiki/Survival_function)
/// * [Improved Kahan–Babuška algorithm](https://en.wikipedia.org/wiki/Kahan_summation_algorithm#Precision)
#[pyfunction(name = "sf")]
#[pyo3(signature = (k, n, p, loc = Arg::Scalar(0)))]
#[pyo3(text_signature = "(k, n, p, loc=0)")]
pub fn sf_py(py: Python<'_>, k: Arg<i64>, n: Arg<u64>, p: Arg<f64>, loc: Arg<i64>) -> PyResult<Py<PyAny>> {
    broadcast4(py, k, n, p, loc, sf)
}

/// # Percent-Point Function [ppf]
/// Computes the Percent‑Point Function (PPF), also known as the quantile
/// function or inverse Cumulative Distribution Function (CDF), of the Binomial distribution,
/// optionally shifted by a location parameter `loc`.
/// 
/// The optional `loc` parameter shifts the support of the distribution so that
/// the random variable takes values in `{loc, loc+1, ..., loc+n}`. The returned
/// quantile is therefore `k + loc`, where `k` is the unshifted binomial
/// quantile in `[0, n]`.
///
/// ## Mathematical Definition
/// For a Binomial(`n`, `p`) distribution with location shift `loc`, the PPF is:
/// 
// tex: F^{-1}(q\mid n,p,\mathrm{loc})=\min\{k\in\{\mathrm{loc},\mathrm{loc}+1,\ldots,\mathrm{loc}+n\}:P(X\le k)\ge q\}
/// ![binom.ppf(q, n, p, loc)](https://codeberg.org/esuriddick/rustylab/raw/branch/main/images/equations/6945e20e1629f21a.svg)
///
/// ## Arguments
/// * `q` — Target cumulative probability.
/// * `n` — Total number of independent trials.
/// * `p` — Probability of success in a single trial.
/// * `loc` — Location shift applied to the support of the distribution (default: 0).
/// The returned quantile is `loc + k`, where `k` is the unshifted quantile.
///
/// ## Returns
/// The smallest integer `k + loc` such that the Binomial CDF evaluated at
/// `k + loc` is greater than or equal to `q`.
/// 
/// ## Examples
/// ```
/// >>> from rustylab.stats import binom
/// 
/// >>> binom.ppf(0.86704667656566, 20, 0.1)
/// 3
///
/// >>> binom.ppf(0.75, 20, 0.75)
/// 16
///
/// >>> binom.ppf(0.8125, 5, 0.5)
/// 3
/// ```
///
/// ## References
/// * [Binomial Distribution](https://en.wikipedia.org/wiki/Binomial_distribution)
/// * [Quantile Function](https://en.wikipedia.org/wiki/Quantile_function)
#[pyfunction(name = "ppf")]
#[pyo3(signature = (q, n, p, loc = Arg::Scalar(0)))]
#[pyo3(text_signature = "(q, n, p, loc=0)")]
pub fn ppf_py(py: Python<'_>, q: Arg<f64>, n: Arg<u64>, p: Arg<f64>, loc: Arg<i64>) -> PyResult<Py<PyAny>> {
    broadcast4(py, q, n, p, loc, ppf)
}

/// # Inverse Survival Function [isf]
/// Computes the Inverse Survival Function (ISF), i.e. the inverse of the Survival
/// Function (SF), of the Binomial distribution, optionally shifted by a location
/// parameter `loc`.
///
/// The optional `loc` parameter shifts the support of the distribution so that
/// the random variable takes values in `{loc, loc+1, ..., loc+n}`. The returned
/// quantile is therefore `k + loc`, where `k` is the unshifted binomial
/// quantile in `[0, n]`.
///
/// ## Mathematical Definition
/// For a Binomial(`n`, `p`) distribution with location shift `loc`, the ISF is:
///
// tex: S^{-1}(q\mid n,p,\mathrm{loc})=\min\{k\in\{\mathrm{loc},\mathrm{loc}+1,\ldots,\mathrm{loc}+n\}:P(X>k)\le q\}
/// ![binom.isf(q, n, p, loc)](https://codeberg.org/esuriddick/rustylab/raw/branch/main/images/equations/e669f6b3a9d1b7b6.svg)
///
/// ## Arguments
/// * `q` — Target upper‑tail (survival) probability.
/// * `n` — Total number of independent trials.
/// * `p` — Probability of success in a single trial.
/// * `loc` — Location shift applied to the support of the distribution (default: 0).
/// The returned quantile is `loc + k`, where `k` is the unshifted quantile.
///
/// ## Returns
/// The smallest integer `k + loc` such that the Binomial SF evaluated at `k + loc`
/// is less than or equal to `q`.
///
/// ## Examples
/// ```
/// >>> from rustylab.stats import binom
///
/// >>> binom.isf(0.25, 20, 0.75)
/// 16
///
/// >>> binom.isf(0.1875, 5, 0.5)
/// 3
///
/// >>> binom.isf(0.13295332343433997, 20, 0.1)
/// 3
/// ```
///
/// ## References
/// * [Binomial Distribution](https://en.wikipedia.org/wiki/Binomial_distribution)
/// * [Survival Function](https://en.wikipedia.org/wiki/Survival_function)
#[pyfunction(name = "isf")]
#[pyo3(signature = (q, n, p, loc = Arg::Scalar(0)))]
#[pyo3(text_signature = "(q, n, p, loc=0)")]
pub fn isf_py(py: Python<'_>, q: Arg<f64>, n: Arg<u64>, p: Arg<f64>, loc: Arg<i64>) -> PyResult<Py<PyAny>> {
    broadcast4(py, q, n, p, loc, isf)
}

/// # Median [median]
/// Computes the median of the Binomial distribution, optionally shifted by a location
/// parameter `loc`.
///
/// The median of a discrete distribution is defined as the smallest integer `m` such
/// that the cumulative distribution function (CDF) satisfies `P(X ≤ m) ≥ 0.5`.
///
/// The optional `loc` parameter shifts the support of the distribution so that the random
/// variable takes values in `{loc, loc+1, ..., loc+n}`. The returned median is therefore
/// `m + loc`, where `m` is the unshifted median in `[0, n]`.
///
/// ## Mathematical Definition
/// For a Binomial(`n`, `p`) distribution with location shift `loc`, the median is:
///
// tex: m=\min\left\{k\in\{\mathrm{loc},\ldots,\mathrm{loc}+n\}:P(X\le k)\ge 1/2\right\}
/// ![binom.median(n, p, loc)](https://codeberg.org/esuriddick/rustylab/raw/branch/main/images/equations/1c364ea3d8250c70.svg)
///
/// Special cases handled explicitly:
/// * If `p = 0.5`, the median is `floor(n/2) + loc`.
/// * If `p = 0` or `p = 1`, the median is `(n * p) + loc`.
/// * Otherwise, the median is computed exactly via the Binomial PPF at `q = 0.5`.
///
/// ## Arguments
/// * `n` — Total number of independent trials.
/// * `p` — Probability of success in a single trial.
/// * `loc` — Location shift applied to the support of the distribution (default: 0).
///
/// ## Returns
/// The smallest integer `m + loc` such that the Binomial CDF evaluated at `m + loc` is greater
/// than or equal to `0.5`.
///
/// ## Examples
/// ```
/// >>> from rustylab.stats import binom
///
/// >>> binom.median(20, 0.5)
/// 10
///
/// >>> binom.median(20, 0.75)
/// 15
///
/// >>> binom.median(20, 0.725)
/// 15
/// ```
///
/// ## References
/// * [Binomial Distribution](https://en.wikipedia.org/wiki/Binomial_distribution)
/// * [Median](https://en.wikipedia.org/wiki/Median)
#[pyfunction(name = "median")]
#[pyo3(signature = (n, p, loc = Arg::Scalar(0)))]
#[pyo3(text_signature = "(n, p, loc=0)")]
pub fn median_py(py: Python<'_>, n: Arg<u64>, p: Arg<f64>, loc: Arg<i64>) -> PyResult<Py<PyAny>> {
    broadcast3(py, n, p, loc, median)
}

/// # Mean [mean]
/// Computes the mean of the Binomial distribution, optionally shifted by a location
/// parameter `loc`.
///
/// For a Binomial(`n`, `p`) distribution, the mean (expected value) is given by the
/// well‑known closed‑form expression `n * p`. Because the distribution is defined on
/// `{0, 1, ..., n}`, applying a location shift `loc` moves the support to
/// `{loc, loc+1, ..., loc+n}`, and therefore the mean becomes `n * p + loc`.
///
/// ## Mathematical Definition
/// For a Binomial(`n`, `p`) distribution with location shift `loc`, the mean is:
///
// tex: \mathbb{E}[X]=np+\mathrm{loc}
/// ![binom.mean(n, p, loc)](https://codeberg.org/esuriddick/rustylab/raw/branch/main/images/equations/51363e7fb684b116.svg)
///
/// ## Arguments
/// * `n` — Total number of independent trials.
/// * `p` — Probability of success in a single trial.
/// * `loc` — Location shift applied to the support of the distribution (default: 0).
///
/// ## Returns
/// The expected value of the Binomial(`n`, `p`) distribution with the specified location shift `loc`.
///
/// ## Examples
/// ```
/// >>> from rustylab.stats import binom
///
/// >>> binom.mean(20, 0.5)
/// 10.0
///
/// >>> binom.mean(20, 0.75)
/// 15.0
///
/// >>> binom.mean(20, 0.75, loc = 3)
/// 18.0
/// ```
///
/// ## References
/// * [Binomial Distribution](https://en.wikipedia.org/wiki/Binomial_distribution)
/// * [Expected Value](https://en.wikipedia.org/wiki/Expected_value)
#[pyfunction(name = "mean")]
#[pyo3(signature = (n, p, loc = Arg::Scalar(0)))]
#[pyo3(text_signature = "(n, p, loc=0)")]
pub fn mean_py(py: Python<'_>, n: Arg<u64>, p: Arg<f64>, loc: Arg<i64>) -> PyResult<Py<PyAny>> {
    broadcast3(py, n, p, loc, mean)
}

/// # Variance [var]
/// Computes the variance of the Binomial distribution.
///
/// For a Binomial(`n`, `p`) distribution, the variance is given by the classical
/// closed‑form expression `n * p * (1 - p)`. Because a location shift `loc` simply
/// translates the support of the distribution without altering its spread, the
/// variance is **independent** of `loc`.
///
/// ## Mathematical Definition
/// For a Binomial(`n`, `p`) distribution with location shift `loc`, the variance is:
///
// tex: \sigma^2(X)=np(1-p)
/// ![binom.var(n, p, loc)](https://codeberg.org/esuriddick/rustylab/raw/branch/main/images/equations/dd32d5e6128d390a.svg)
///
/// ## Arguments
/// * `n` — Total number of independent trials.
/// * `p` — Probability of success in a single trial.
/// * `loc` — Location shift applied to the support of the distribution (default: 0).
///           This parameter does not affect the variance.
///
/// ## Returns
/// The variance of the Binomial(`n`, `p`) distribution. The result is unaffected by
/// the location shift `loc`.
///
/// ## Examples
/// ```
/// >>> from rustylab.stats import binom
///
/// >>> binom.var(20, 0.5)
/// 5.0
///
/// >>> binom.var(20, 0.75)
/// 3.75
///
/// >>> binom.var(20, 0.75, loc = 3)
/// 3.75
/// ```
///
/// ## References
/// * [Binomial Distribution](https://en.wikipedia.org/wiki/Binomial_distribution)
/// * [Variance](https://en.wikipedia.org/wiki/Variance)
#[pyfunction(name = "var")]
#[pyo3(signature = (n, p, loc = Arg::Scalar(0)))]
#[pyo3(text_signature = "(n, p, loc=0)")]
pub fn var_py(py: Python<'_>, n: Arg<u64>, p: Arg<f64>, loc: Arg<i64>) -> PyResult<Py<PyAny>> {
    broadcast3(py, n, p, loc, var)
}

/// # Standard Deviation [std]
/// Computes the standard deviation of the Binomial distribution.
///
/// For a Binomial(`n`, `p`) distribution, the standard deviation is given by the classical
/// closed‑form expression `√(n * p * (1 - p))`. Because a location shift `loc` simply
/// translates the support of the distribution without altering its spread, the
/// standard deviation is **independent** of `loc`.
///
/// ## Mathematical Definition
/// For a Binomial(`n`, `p`) distribution with location shift `loc`, the standard deviation is:
///
// tex: \sigma(X)=\sqrt{np(1-p)}
/// ![binom.std(n, p, loc)](https://codeberg.org/esuriddick/rustylab/raw/branch/main/images/equations/c76c7f205e706abc.svg)
///
/// ## Arguments
/// * `n` — Total number of independent trials.
/// * `p` — Probability of success in a single trial.
/// * `loc` — Location shift applied to the support of the distribution (default: 0).
///           This parameter does not affect the standard deviation.
///
/// ## Returns
/// The standard deviation of the Binomial(`n`, `p`) distribution. The result is unaffected by
/// the location shift `loc`.
///
/// ## Examples
/// ```
/// >>> from rustylab.stats import binom
///
/// >>> binom.std(100, 0.5)
/// 5.0
///
/// >>> binom.std(100, 0.75)
/// 4.330127018922194
///
/// >>> binom.std(100, 0.75, loc = 3)
/// 4.330127018922194
/// ```
///
/// ## References
/// * [Binomial Distribution](https://en.wikipedia.org/wiki/Binomial_distribution)
/// * [Standard Deviation](https://en.wikipedia.org/wiki/Standard_deviation)
#[pyfunction(name = "std")]
#[pyo3(signature = (n, p, loc = Arg::Scalar(0)))]
#[pyo3(text_signature = "(n, p, loc=0)")]
pub fn std_py(py: Python<'_>, n: Arg<u64>, p: Arg<f64>, loc: Arg<i64>) -> PyResult<Py<PyAny>> {
    broadcast3(py, n, p, loc, std)
}

/// # Confidence Interval [interval]
/// Computes the central confidence interval for the Binomial distribution.
///
/// Given a confidence level `confidence`, total number of trials `n`,
/// probability of success `p`, and an optional location shift `loc`,
/// this function returns the smallest integer interval `[L, U]` such that:
/// 
// tex: P(L\leq X\leq U)\geq\mathrm{confidence}
/// ![Confidence interval](https://codeberg.org/esuriddick/rustylab/raw/branch/main/images/equations/24eb196517a53257.svg)
/// 
/// ## Mathematical Definition
/// 
/// For a Binomial(`n`, `p`) distribution with location shift `loc`, the central confidence interval is:
/// 
// tex: [L,U]=\left[F^{-1}\!\left(\tfrac{\alpha}{2}\mid n,p,\mathrm{loc}\right),F^{-1}\!\left(1-\tfrac{\alpha}{2}\mid n,p,\mathrm{loc}\right)\right],\quad\alpha=1-\mathrm{confidence}
/// ![binom.interval(confidence, n, p, loc)](https://codeberg.org/esuriddick/rustylab/raw/branch/main/images/equations/c08f323264e3d03d.svg)
/// 
/// Where `F⁻¹(q | n, p, loc)` is the binomial quantile function (PPF).
/// 
/// ## Arguments
/// * `confidence` — Desired confidence level in `[0, 1]`.
/// * `n` — Total number of independent trials.
/// * `p` — Probability of success in a single trial.
/// * `loc` — Location shift applied to the support of the distribution
///   (default: 0).
/// 
/// ## Returns
/// A tuple `(L, U)` representing the lower and upper bounds of the
/// central confidence interval for the Binomial(`n`, `p`) distribution with the specified
/// location shift `loc`.
/// 
/// ## Examples
/// ```
/// >>> from rustylab.stats import binom
///
/// >>> binom.interval(0.95, 20, 0.1)
/// (0, 5)
///
/// >>> binom.interval(0.90, 20, 0.75)
/// (12, 18)
///
/// >>> binom.interval(0.80, 5, 0.5)
/// (1, 4)
/// ```
/// 
/// ## Expression
/// A struct column with fields `lower` and `upper`.
///
/// ## References
/// * [Binomial Distribution](https://en.wikipedia.org/wiki/Binomial_distribution)
/// * [Confidence Interval](https://en.wikipedia.org/wiki/Confidence_interval)
/// * [Quantile Function](https://en.wikipedia.org/wiki/Quantile_function)
#[pyfunction(name = "interval")]
#[pyo3(signature = (confidence, n, p, loc = Arg::Scalar(0)))]
#[pyo3(text_signature = "(confidence, n, p, loc=0)")]
pub fn interval_py(py: Python<'_>, confidence: Arg<f64>, n: Arg<u64>, p: Arg<f64>, loc: Arg<i64>) -> PyResult<Py<PyAny>> {
    broadcast4_pair(py, confidence, n, p, loc, interval)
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
fn stats_binom_rvs_expr(inputs: &[Series], kwargs: RvsKwargs) -> PolarsResult<Series> {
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
        move |n: u64, p: f64, loc: i64, index: u64| rvs_at(n, p, loc, base_seed, index),
    )
}

#[polars_expr(output_type = Float64)]
fn stats_binom_pmf_expr(inputs: &[Series]) -> PolarsResult<Series> {
    broadcast4_series(inputs[0].name().as_str(), &inputs[0], &inputs[1], &inputs[2], &inputs[3], pmf)
}

#[polars_expr(output_type = Float64)]
fn stats_binom_cdf_expr(inputs: &[Series]) -> PolarsResult<Series> {
    broadcast4_series(inputs[0].name().as_str(), &inputs[0], &inputs[1], &inputs[2], &inputs[3], cdf)
}

#[polars_expr(output_type = Float64)]
fn stats_binom_sf_expr(inputs: &[Series]) -> PolarsResult<Series> {
    broadcast4_series(inputs[0].name().as_str(), &inputs[0], &inputs[1], &inputs[2], &inputs[3], sf)
}

#[polars_expr(output_type = Int64)]
fn stats_binom_ppf_expr(inputs: &[Series]) -> PolarsResult<Series> {
    broadcast4_series(inputs[0].name().as_str(), &inputs[0], &inputs[1], &inputs[2], &inputs[3], ppf)
}

#[polars_expr(output_type = Int64)]
fn stats_binom_isf_expr(inputs: &[Series]) -> PolarsResult<Series> {
    broadcast4_series(inputs[0].name().as_str(), &inputs[0], &inputs[1], &inputs[2], &inputs[3], isf)
}

#[polars_expr(output_type = Int64)]
fn stats_binom_median_expr(inputs: &[Series]) -> PolarsResult<Series> {
    broadcast3_series(inputs[0].name().as_str(), &inputs[0], &inputs[1], &inputs[2], median)
}

#[polars_expr(output_type = Float64)]
fn stats_binom_mean_expr(inputs: &[Series]) -> PolarsResult<Series> {
    broadcast3_series(inputs[0].name().as_str(), &inputs[0], &inputs[1], &inputs[2], mean)
}

#[polars_expr(output_type = Float64)]
fn stats_binom_var_expr(inputs: &[Series]) -> PolarsResult<Series> {
    broadcast3_series(inputs[0].name().as_str(), &inputs[0], &inputs[1], &inputs[2], var)
}

#[polars_expr(output_type = Float64)]
fn stats_binom_std_expr(inputs: &[Series]) -> PolarsResult<Series> {
    broadcast3_series(inputs[0].name().as_str(), &inputs[0], &inputs[1], &inputs[2], std)
}

#[polars_expr(output_type = Int64)]
fn stats_binom_interval_low_expr(inputs: &[Series]) -> PolarsResult<Series> {
    broadcast4_series(
        inputs[0].name().as_str(), &inputs[0], &inputs[1], &inputs[2], &inputs[3],
        |confidence: f64, n: u64, p: f64, loc: i64| {
            // Kept explicitly: `ppf` only rejects q outside [0; 1], and
            // (1 - confidence) / 2 stays in range for confidence down to -1.
            if confidence < 0.0 || confidence > 1.0 || !(confidence.is_finite()) {
                return Err(PMFError::value("Parameter 'confidence' must be within the interval [0; 1]."));
            }
            ppf((1.0 - confidence) / 2.0, n, p, loc)
        },
    )
}

#[polars_expr(output_type = Int64)]
fn stats_binom_interval_high_expr(inputs: &[Series]) -> PolarsResult<Series> {
    broadcast4_series(
        inputs[0].name().as_str(), &inputs[0], &inputs[1], &inputs[2], &inputs[3],
        |confidence: f64, n: u64, p: f64, loc: i64| {
            // Kept explicitly: `isf` only rejects q outside [0; 1], and
            // (1 - confidence) / 2 stays in range for confidence down to -1.
            if confidence < 0.0 || confidence > 1.0 || !(confidence.is_finite()) {
                return Err(PMFError::value("Parameter 'confidence' must be within the interval [0; 1]."));
            }
            isf((1.0 - confidence) / 2.0, n, p, loc)
        },
    )
}
