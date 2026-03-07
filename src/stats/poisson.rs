//-----------------------------------------------------------------------------#
// ---- CRATES (PYTHON)
//-----------------------------------------------------------------------------#
use pyo3::prelude::*;
use crate::pyerr::{PMFError, PMFResult};

//-----------------------------------------------------------------------------#
// ---- CRATES (RUST)
//-----------------------------------------------------------------------------#
use core::f64::consts::PI;
use fastrand::Rng;
use crate::constants::ONE_OVER_SQRT_2PI;
use crate::utils::smart_round;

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

    // Engine
    let mut result: Vec<i64> = Vec::with_capacity(size);

    if mu == 0.0 {
        for _ in 0..size {
            result.push(loc)
        }
    }

    else {
        // Define generator
        let mut rng: Rng = Rng::new();
        if let Some(seed) = random_state {
            rng.seed(seed);
        }

        // Table I (coefficients a_i)
        let a0: f64 = -0.499_999_99;
        let a1: f64 = 0.333_333_28;
        let a2: f64 = -0.250_006_78;
        let a3: f64 = 0.200_011_78;
        let a4: f64 = -0.166_126_94;
        let a5: f64 = 0.142_187_83;
        let a6: f64 = -0.138_479_44;
        let a7: f64 = 0.125_005_96;

        // Table of k!, where k = {0, 1, ..., 9}
        pub const FACT: &[f64] = &[
            1.0,
            1.0,
            2.0,
            6.0,
            24.0,
            120.0,
            720.0,
            5040.0,
            40320.0,
            362880.0,
        ];
        let mut k: f64;

        for _ in 0..size {
            // Case A: mu ≥ 10
            if mu >= 10.0 {
                let s: f64 = mu.sqrt();
                let d: f64 = 6.0 * mu * mu;
                let l: f64 = (mu - 1.1484).floor();

                // Step N - Normal Sample
                //Box-Muller Transform
                let t: f64 = (-2.0 * rng.f64().ln()).sqrt() * (2.0 * PI * rng.f64()).cos();
                let g: f64 = mu + s * t;
                let mut u: f64 = 0.0; // Initialized
                if g >= 0.0 {
                    k = g.floor();

                    // Step I - Immediate Acceptance
                    if k >= l {
                        result.push(k as i64 + loc);
                        continue
                    }

                    // Step S - Squeeze Acceptance
                    u = rng.f64();
                    if d * u >= (mu - k).powi(3) {
                        result.push(k as i64 + loc);
                        continue
                    }
                }

                // Step P - Preparations for Q and H
                let omega: f64 = ONE_OVER_SQRT_2PI / s;
                let b1: f64 = 0.041666666666666667 / mu; // (1/24) = 0.041666666666666667
                let b2: f64 = 0.3 * b1 * b1;
                let c3: f64 = (1.0/7.0) * b1 * b2;
                let c2: f64 = b2 - 15.0 * c3;
                let c1: f64 = b1 - 6.0 * b2 + 45.0 * c3;
                let c0: f64 = 1.0 - b1 + 3.0 * b2 - 15.0 * c3;
                let c: f64 = 0.1069 / mu;

                if g >= 0.0 {
                    k = g.floor();

                    // Step F
                    // 01 - Poisson Probabilities
                    let px: f64; // Initialized
                    let py: f64; // Initialized
                    if k < 10.0 {
                        px = -mu;
                        py = mu.powi(k as i32) / FACT[k as usize];
                    } else {
                        let mut delta: f64 = 1.0 / (12.0 * k);
                        delta = delta - 4.8 * delta.powi(3);
                        let v: f64 = (mu - k) / k;

                        if v.abs() > 0.25 {
                            px = k * v.ln_1p() - (mu - k) - delta;
                        } else {
                            // Horner evaluation
                            let mut summation: f64 = a7 * v;
                            summation = (summation + a6) * v;
                            summation = (summation + a5) * v;
                            summation = (summation + a4) * v;
                            summation = (summation + a3) * v;
                            summation = (summation + a2) * v;
                            summation = (summation + a1) * v;
                            summation += a0;
                            px = k * v * v * summation - delta;
                        }
                        py = ONE_OVER_SQRT_2PI / k.sqrt();                        
                    }

                    // 02 - Discrete normal probabilities
                    let x: f64 = (k - mu + 0.5) / s;
                    let xx: f64 = x * x;
                    let fx: f64 = -0.5 * xx;
                    // Horner evaluation
                    let mut summation: f64 = c3 * xx;
                    summation = (summation + c2) * xx;
                    summation = (summation + c1) * xx;
                    summation += c0;
                    let fy: f64 = omega * summation;

                    // Step Q - Quotient acceptance
                    if fy - u * fy <= py * (px - fx).exp() {
                        result.push(k as i64 + loc);
                        continue
                    }
                }

                // Step E - Double exponential sample
                loop {
                    let e: f64 = -rng.f64().ln(); // Standardized exponential distribution has lambda = 1
                    let u: f64 = 2.0 * rng.f64() - 1.0;
                    let t: f64 = 1.8 + e.abs() * u.signum();

                    if t <= -0.6744 {
                        continue
                    }

                    let k: f64 = (mu + s * t).floor();

                    // Step F
                    // 01 - Poisson Probabilities
                    let px: f64; // Initialized
                    let py: f64; // Initialized
                    if k < 10.0 {
                        px = -mu;
                        py = mu.powi(k as i32) / FACT[k as usize];
                    } else {
                        let mut delta: f64 = 1.0 / (12.0 * k);
                        delta = delta - 4.8 * delta.powi(3);
                        let v: f64 = (mu - k) / k;

                        if v.abs() > 0.25 {
                            px = k * v.ln_1p() - (mu - k) - delta;
                        } else {
                            // Horner evaluation
                            let mut summation: f64 = a7 * v;
                            summation = (summation + a6) * v;
                            summation = (summation + a5) * v;
                            summation = (summation + a4) * v;
                            summation = (summation + a3) * v;
                            summation = (summation + a2) * v;
                            summation = (summation + a1) * v;
                            summation += a0;
                            px = k * v * v * summation - delta;
                        }
                        py = ONE_OVER_SQRT_2PI / k.sqrt();                        
                    }

                    // 02 - Discrete normal probabilities
                    let x: f64 = (k - mu + 0.5) / s;
                    let xx: f64 = x * x;
                    let fx: f64 = -0.5 * xx;
                    // Horner evaluation
                    let mut summation: f64 = c3 * xx;
                    summation = (summation + c2) * xx;
                    summation = (summation + c1) * xx;
                    summation += c0;
                    let fy: f64 = omega * summation;

                    // Step H - Hat acceptance
                    if c * u.abs() > py * (px + e).exp() - fy * (fx + e).exp() {
                        continue
                    } else {
                        result.push(k as i64 + loc);
                        break
                    }
                }
            }

            // Case B: mu < 10
            else {
                let mut p: f64 = (-mu).exp();
                let mut q: f64 = p;
                let p0: f64 = p;

                'outer: loop {
                    // Step U - Uniform Sample
                    k = 0.0;
                    let u: f64 = rng.f64();
                    if u <= p0 {
                        result.push(k as i64 + loc);
                        break
                    }

                    // Step C - Creation of new pK and comparison with U
                    for i in 1..=35 {
                        p = p * mu / (i as f64);
                        q += p;
                        if u <= q {
                            k = i as f64;
                            result.push(k as i64 + loc);
                            break 'outer;
                        }
                    }                
                }
            }
        }
    }

    // Output(s)
    return Ok(result);
}

// PYTHON
//-----------------------------------------------------------------------------#
/// # rvs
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
/// * `size` — Number of random variates to generate.
/// * `random_state` — Seed for reproducible sampling.
///
/// ## Returns
/// A vector of length `size` containing independent Binomial(`n`, `p`) random variates, each
/// shifted by `loc`.
/// 
/// ## Examples
/// ```
/// >>> from rustylab.stats import binom
/// 
/// >>> binom.rvs(20, 0.1, 0, 3, 123)
/// [3, 1, 3]
///
/// >>> binom.rvs(20, 0, 0, 1)
/// [0]
///
/// >>> binom.rvs(500, 0.5, 0, 3, 123)
/// [249, 257, 233]
/// ```
///
/// ## References
/// * [Poisson Distribution](https://en.wikipedia.org/wiki/Poisson_distribution)
/// * [Computer Generation of Poisson Deviates from Modified Normal Distributions](https://doi.org/10.1145/355993.355997)
/// * [Box-Muller Transform](https://en.wikipedia.org/wiki/Box%E2%80%93Muller_transform)
/// * [Horner's method](https://en.wikipedia.org/wiki/Horner%27s_method)
/// * [Exponential Distribution](https://en.wikipedia.org/wiki/Exponential_distribution)
#[pyfunction(name = "rvs")]
#[pyo3(signature = (mu, loc = 0, size = 1, random_state = None))]
pub fn rvs_py(mu: f64, loc: i64, size: usize, random_state: Option<u64>) -> PMFResult<Vec<i64>> {
    rvs(mu, loc, size, random_state)
}

//-----------------------------------------------------------------------------#
// ---- REGISTER FUNCTION(S)
//-----------------------------------------------------------------------------#
pub fn register_py(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(rvs_py, m)?)?;
    Ok(())
}