//-----------------------------------------------------------------------------#
// ---- CRATES (RUST)
//-----------------------------------------------------------------------------#
use core::f64::{EPSILON, MIN_EXP};
use core::f64::consts::LN_2;
use crate::pyerr::{PMFError, PMFResult};
use crate::constants::{LN_2PI, EULER_MASCHERONI};
use crate::special::beta::beta;
use crate::special::betainc::bratio;
use crate::special::lbeta::lbeta;
use crate::special::lgamma::lgamma;

//-----------------------------------------------------------------------------#
// ---- ERROR-FREE TRANSFORMATION FUNCTIONS
//-----------------------------------------------------------------------------#
pub fn two_sum(a: f64, b: f64) -> (f64, f64) {
    let s: f64 = a + b;
    let err: f64 = (a - (s - b)) + (b - (s - a));
    (s, err)
}

pub fn two_prod(a: f64, b: f64) -> (f64, f64) {
    let p: f64 = a * b;
    let err: f64 = f64::mul_add(a, b, -p);
    (p, err)
}

//-----------------------------------------------------------------------------#
// ---- SEED DERIVATION HASH FUNCTIONS
//-----------------------------------------------------------------------------#
pub fn splitmix64(mut x: u64) -> u64 {
    // Stage 1: Weyl sequence — spreads sequential inputs across u64 space
    // Constant is floor(2^64 / φ), where φ is the golden ratio
    x = x.wrapping_add(0x9e3779b97f4a7c15);

    // Stage 2 & 3: xorshift-multiply rounds — full avalanche mixing
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d049bb133111eb);
    x ^ (x >> 31)
}

//-----------------------------------------------------------------------------#
// ---- INCOMPLETE BETA HELPER FUNCTIONS
//-----------------------------------------------------------------------------#
pub fn betainc_engine(a: f64, b: f64, x: f64, y: f64, regularized: bool) -> PMFResult<f64> {
    // Engine
    let result: f64 = if x == 0.0 {
        0.0
    } else if y == 0.0 {            // x == 1
        1.0
    } else if a == b && x == 0.5 {
        0.5
    } else {
        // TOMS708 engine: w = I_x(a,b),  w1 = 1 - I_x(a,b) = I_y(b,a).
        let mut w:    f64 = 0.0;
        let mut w1:   f64 = 0.0;
        let mut ierr: i32 = 0;

        bratio(a, b, x, y, &mut w, &mut w1, &mut ierr, false);

        if ierr != 0 && ierr != 11 && ierr != 14 {
            return Err(PMFError::value(&format!("bratio() error code {}", ierr)));
        }

        w
    };

    // Output(s)
    if regularized {
        Ok(result)
    } else {
        let ln_beta: f64 = lbeta(a, b)?;
        if ln_beta < MIN_EXP as f64 * LN_2 {
            // B(a,b) would underflow; compute exp(ln(result) + ln_beta) instead.
            Ok((result.ln() + ln_beta).exp())
        } else {
            Ok(result * beta(a, b)?)
        }
    }
}

//-----------------------------------------------------------------------------#
// ---- INCOMPLETE GAMMA HELPER FUNCTIONS
//-----------------------------------------------------------------------------#
/// ζ(2)..ζ(22), used in the small-argument series for `ln Γ(1 + a)`
const ZETA_2_TO_22: [f64; 21] = [
    1.6449340668482264365, // ζ(2)
    1.2020569031595942854, // ζ(3)
    1.0823232337111381915, // ζ(4)
    1.0369277551433699263, // ζ(5)
    1.0173430619844491397, // ζ(6)
    1.0083492773819228268, // ζ(7)
    1.0040773561979443394, // ζ(8)
    1.0020083928260822144, // ζ(9)
    1.0009945751278180853, // ζ(10)
    1.0004941886041194646, // ζ(11)
    1.0002460865533080483, // ζ(12)
    1.0001227133475784891, // ζ(13)
    1.0000612481350587048, // ζ(14)
    1.0000305882363070205, // ζ(15)
    1.0000152822594086519, // ζ(16)
    1.0000076371976378998, // ζ(17)
    1.0000038172932649998, // ζ(18)
    1.0000019082127165539, // ζ(19)
    1.0000009539620338728, // ζ(20)
    1.0000004769329867878, // ζ(21)
    1.0000002384505027277, // ζ(22)
];


// Computes `ln Γ(1 + a)` accurately. For small `|a|` the value is ≈ -γ·a, a
// tiny number that a direct `lgamma(1 + a)` cannot deliver to full *relative*
// accuracy; the series `-γ a + Σ_{k≥2} (-1)^k ζ(k)/k · a^k` does.
pub fn lgam1p(a: f64) -> PMFResult<f64> {
    if a.abs() <= 0.25 {
        let mut acc: f64 = -EULER_MASCHERONI * a;
        let mut ak: f64 = a * a; // a^k starting at k = 2
        let mut k: usize = 2;
        for &z in ZETA_2_TO_22.iter() {
            let sign: f64 = if k % 2 == 0 { 1.0 } else { -1.0 };
            acc += sign * z / (k as f64) * ak;
            ak *= a;
            k += 1;
        }
        Ok(acc)
    } else {
        lgamma(1.0 + a)
    }
}

// Computes `ln(1 + t) - t` accurately, even for small `|t|` where `ln(1 + t) ≈ t`
// and the naive subtraction would lose all significant digits.
pub fn log1pmx(t: f64) -> f64 {
    if t.abs() < 1e-2 {
        // Series:  -t²/2 + t³/3 - t⁴/4 + ...  (well-conditioned for small t)
        let mut term: f64 = -t * t * 0.5; // k = 2 term
        let mut acc: f64 = term;
        let mut k: u32 = 2;
        loop {
            // term_{k+1} = term_k * (-t) * k / (k + 1)
            term *= -t * (k as f64) / (k as f64 + 1.0);
            acc += term;
            if term.abs() <= EPSILON * acc.abs() {
                break;
            }
            k += 1;
        }
        acc
    } else {
        t.ln_1p() - t
    }
}

// Computes `ln( x^s · e^(-x) / Γ(s) ) = s·ln(x) - x - lnΓ(s)` without
// catastrophic cancellation when `s` and `x` are both large and close.
pub fn log_prefactor(s: f64, x: f64, lgamma_s: f64) -> f64 {
    // For moderate sizes of s and x, the direct form is fine.
    if s < 64.0 || x < 64.0 {
        s.mul_add(x.ln(), -x) - lgamma_s
    } else {
        // s·ln(x) - x - lnΓ(s)
        //   = s·ln(x/s) + (s - x) + [s·ln(s) - lnΓ(s) - s]
        //   = s·log1pmx((x - s)/s) + stirling_corr
        let t: f64 = (x - s) / s;
        let inv_s: f64 = 1.0 / s;
        let inv_s2: f64 = inv_s * inv_s;
 
        // stirling_corr = -½(ln2π - ln s) - 1/(12s) + 1/(360 s³) - 1/(1260 s⁵) + 1/(1680 s⁷)
        let stirling_corr: f64 = -0.5 * (LN_2PI - s.ln())
            - inv_s / 12.0
            + inv_s * inv_s2 / 360.0
            - inv_s * inv_s2 * inv_s2 / 1260.0
            + inv_s * inv_s2 * inv_s2 * inv_s2 / 1680.0;
 
        s.mul_add(log1pmx(t), stirling_corr)
    }
}

// Regularized upper incomplete gamma `Q(s, x)` via DLMF 8.7.3, computed
// directly (no `1 - P`). 
pub fn igamc_series(s: f64, x: f64, lgamma_s: f64) -> PMFResult<f64> {
    let logx: f64 = x.ln();
 
    // 1 - x^s/Γ(1+s), via expm1 so the (small) exponent doesn't cancel.
    let term1: f64 = -(s.mul_add(logx, -lgam1p(s)?)).exp_m1();
 
    // Σ_{n≥1} (-x)^n / (n!·(s+n))
    let mut fac: f64 = 1.0; // (-x)^n / n!
    let mut sum: f64 = 0.0;
    let mut n: u64 = 1;
    loop {
        fac *= -x / n as f64;
        let t: f64 = fac / (s + n as f64);
        sum += t;
        if t.abs() <= EPSILON * sum.abs() || n > 400 {
            break;
        }
        n += 1;
    }
 
    // prefactor x^s/Γ(s) = exp(s·ln x − lnΓ(s))
    let pref: f64 = s.mul_add(logx, -lgamma_s).exp();
    Ok(term1 - pref * sum)
}