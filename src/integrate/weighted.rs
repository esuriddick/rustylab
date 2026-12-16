//-----------------------------------------------------------------------------#
// ---- CRATES (RUST)
//-----------------------------------------------------------------------------#
use std::f64::consts::{LN_2, PI};
use std::sync::OnceLock;
use crate::constants::QAWO_THETA_MAX;
use crate::integrate::adaptive::{extrapolating, plain, Adaptive, Tolerance};
use crate::integrate::epsilon::Epsilon;
use crate::integrate::qk::{kronrod, Panel};
use crate::integrate::rules::gk15;

//-----------------------------------------------------------------------------#
// ---- MODIFIED CLENSHAW-CURTIS PANELS
//-----------------------------------------------------------------------------#
// A weight `w` that oscillates or is singular defeats a polynomial rule, but
// the smooth factor `f` does not. So `f` is interpolated by a Chebyshev series
// at the 25 points `cos(jπ/24)`, and the series is integrated against `w`
// term by term, through the modified moments `∫ T_k(t) w(t) dt`, which are
// known in closed form or by recurrence. The degree-12 interpolant on every
// other point gives a second estimate, and the difference between the two is
// the error estimate. On subintervals where `w` is tame, a 15-point
// Gauss-Kronrod rule on the product `f·w` is cheaper and is used instead.

// RUST
//-----------------------------------------------------------------------------#
/// Points of the 25-point Chebyshev rule on `[-1, 1]`.
const CC_POINTS: usize = 25;

/// `cos(mπ/24)` for any `m ≥ 0`, with the cosine's symmetries holding bit for
/// bit: `cos((24 - m)π/24) = -cos(mπ/24)`, `cos((48 - m)π/24) = cos(mπ/24)`
/// and `cos(π/2) = 0`. Rounding each entry on its own breaks them by an ulp,
/// which leaves rounding noise in the Chebyshev terms a symmetric integrand
/// lacks. Past `π/4` the value comes from the sine of the complement, which is
/// better conditioned there.
fn cos_24th(m: usize) -> f64 {
    let m: usize = m % 48;
    let m: usize = if m > 24 { 48 - m } else { m };
    let (m, sign): (usize, f64) = if m > 12 { (24 - m, -1.0) } else { (m, 1.0) };
    let v: f64 = match m {
        12 => 0.0,
        0..=6 => (m as f64 * PI / 24.0).cos(),
        _ => ((12 - m) as f64 * PI / 24.0).sin(),
    };
    sign * v
}

/// `cos(jkπ/24)` for `j, k = 0..24`: the nodes are its column `k = 1`.
fn cos_table() -> &'static [[f64; CC_POINTS]; CC_POINTS] {
    static TABLE: OnceLock<[[f64; CC_POINTS]; CC_POINTS]> = OnceLock::new();
    TABLE.get_or_init(|| std::array::from_fn(|j: usize| std::array::from_fn(|k: usize| cos_24th(j * k))))
}

/// The node `cos(jπ/24)`.
fn cc_node(j: usize) -> f64 {
    cos_table()[j][1]
}

/// Chebyshev coefficients of the interpolants through all 25 samples (degree
/// 24) and through the 13 samples of even index (degree 12). Each interpolant
/// is `Σ'' c_k T_k`, with its first and last terms halved.
///
/// The samples are folded about the middle node first, since
/// `cos((24 - j)kπ/24) = (-1)^k cos(jkπ/24)`: even `k` sees `f_j + f_{24-j}`,
/// odd `k` sees `f_j - f_{24-j}`. That halves the work, and an even or odd
/// integrand gets exactly zero for the terms it lacks instead of rounding
/// noise, which would otherwise inflate the degree-24/degree-12 error estimate.
fn cheb_coeffs(fv: &[f64; CC_POINTS]) -> ([f64; 25], [f64; 13]) {
    let cos: &[[f64; CC_POINTS]; CC_POINTS] = cos_table();
    let mut sym: [f64; 12] = [0.0; 12];
    let mut asym: [f64; 12] = [0.0; 12];
    for j in 0..12 {
        sym[j] = fv[j] + fv[24 - j];
        asym[j] = fv[j] - fv[24 - j];
    }
    // `step` 1 sums over every node, `step` 2 over the even-index ones only
    let fold = |k: usize, step: usize| -> f64 {
        let half: &[f64; 12] = if k.is_multiple_of(2) { &sym } else { &asym };
        let mut s: f64 = 0.5 * half[0];
        for j in (step..12).step_by(step) {
            s += half[j] * cos[j][k];
        }
        // The middle node: cos(kπ/2) is exactly zero for odd k
        if k.is_multiple_of(2) {
            s += fv[12] * cos[12][k];
        }
        s
    };
    let a: [f64; 25] = std::array::from_fn(|k: usize| fold(k, 1) / 12.0);
    let b: [f64; 13] = std::array::from_fn(|k: usize| fold(k, 2) / 6.0);
    (a, b)
}

/// `Σ'' c_k M_k`: the interpolant `Σ'' c_k T_k` integrated against a weight
/// whose moments are `M_k`.
fn cheb_dot(c: &[f64], moments: &[f64]) -> f64 {
    let last: usize = c.len() - 1;
    let mut s: f64 = 0.5 * (c[0] * moments[0] + c[last] * moments[last]);
    for k in 1..last {
        s += c[k] * moments[k];
    }
    s
}

/// `∫ T_k` over `[-1, 1]`, the moments of the unit weight.
fn plain_moment(k: usize) -> f64 {
    if k % 2 == 1 { 0.0 } else { 2.0 / (1.0 - (k * k) as f64) }
}

/// `∫ |f|` over `[-1, 1]`, from the interpolant through `|f|`.
fn abs_integral(fv: &[f64; CC_POINTS]) -> f64 {
    let abs: [f64; CC_POINTS] = fv.map(f64::abs);
    let (a, _): ([f64; 25], [f64; 13]) = cheb_coeffs(&abs);
    let moments: Vec<f64> = (0..25).map(plain_moment).collect();
    cheb_dot(&a, &moments).abs()
}

/// The two Clenshaw-Curtis estimates (degree 24 and degree 12) of the
/// interpolant through `fv` integrated against the weight with moments `m`.
fn cc_pair(fv: &[f64; CC_POINTS], m: &[f64; 25]) -> (f64, f64) {
    let (a, b): ([f64; 25], [f64; 13]) = cheb_coeffs(fv);
    (cheb_dot(&a, m), cheb_dot(&b, &m[..13]))
}

//-----------------------------------------------------------------------------#
// ---- OSCILLATORY WEIGHTS: cos(ωx) AND sin(ωx)
//-----------------------------------------------------------------------------#
// On `[c - h, c + h]` with `x = c + h·t`, `cos(ωx)` and `sin(ωx)` split into
// `cos(θt)` and `sin(θt)` with `θ = ωh`, times constants. The moments
// `∫ T_k(t) cos(θt) dt` (even k) and `∫ T_k(t) sin(θt) dt` (odd k) follow from
// the Jacobi-Anger expansion `e^{iθt} = Σ ε_n iⁿ J_n(θ) T_n(t)` and the closed
// form of `∫ T_k T_n`; the Bessel values come from Miller's backward
// recurrence, normalised by `J_0 + 2 Σ J_{2m} = 1`. They depend on `θ` alone,
// so all subintervals at one bisection depth share them.

// RUST
//-----------------------------------------------------------------------------#
/// `cos(ωx)` or `sin(ωx)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Trig {
    Cos,
    Sin,
}

impl Trig {
    fn eval(self, x: f64) -> f64 {
        match self {
            Trig::Cos => x.cos(),
            Trig::Sin => x.sin(),
        }
    }
}

/// `J_0(θ), ..., J_nmax(θ)` for `θ > 0`, by Miller's algorithm: the downward
/// recurrence `J_{k-1} = (2k/θ) J_k - J_{k+1}`, started far enough above both
/// `nmax` and `θ` that the arbitrary start has died out, and normalised at the
/// end.
fn bessel_j(theta: f64, nmax: usize) -> Vec<f64> {
    let base: usize = nmax.max(theta.ceil() as usize);
    let mut top: usize = base + 20 + (40.0 * base as f64).sqrt() as usize;
    top += top % 2;
    let mut j: Vec<f64> = vec![0.0; top + 2];
    j[top] = 1.0;
    for k in (1..=top).rev() {
        j[k - 1] = 2.0 * k as f64 / theta * j[k] - j[k + 1];
        if j[k - 1].abs() > 1e200 {
            for v in &mut j[k - 1..] {
                *v *= 1e-200;
            }
        }
    }
    let norm: f64 = j[0] + 2.0 * j.iter().skip(2).step_by(2).sum::<f64>();
    j.truncate(nmax + 1);
    for v in &mut j {
        *v /= norm;
    }
    j
}

/// `∫ T_k T_n` over `[-1, 1]` for `k + n` even.
fn cheb_product(k: usize, n: usize) -> f64 {
    let s: f64 = (k + n) as f64;
    let d: f64 = k as f64 - n as f64;
    1.0 / (1.0 - s * s) + 1.0 / (1.0 - d * d)
}

/// Moments for `θ = ωh`, packed as `chebmo` holds them: entry `k` is
/// `∫ T_k cos(θt)` for even `k` and `∫ T_k sin(θt)` for odd `k`.
pub fn trig_moments(theta: f64) -> [f64; 25] {
    let nmax: usize = theta.ceil() as usize + 30 + (6.0 * theta.cbrt()) as usize;
    let j: Vec<f64> = bessel_j(theta, nmax);
    let mut m: [f64; 25] = [0.0; 25];
    for (k, mk) in m.iter_mut().enumerate() {
        let mut s: f64 = 0.0;
        if k % 2 == 0 {
            s += j[0] * cheb_product(k, 0);
            for n in (2..=nmax).step_by(2) {
                let sign: f64 = if (n / 2) % 2 == 0 { 1.0 } else { -1.0 };
                s += 2.0 * sign * j[n] * cheb_product(k, n);
            }
        } else {
            for n in (1..=nmax).step_by(2) {
                let sign: f64 = if ((n - 1) / 2) % 2 == 0 { 1.0 } else { -1.0 };
                s += 2.0 * sign * j[n] * cheb_product(k, n);
            }
        }
        *mk = s;
    }
    m
}

/// Moments per bisection depth, filled as depths are first reached. Only the
/// first `maxp1` depths are kept; deeper ones are recomputed when needed.
#[derive(Debug, Clone)]
pub struct MomentCache {
    pub levels: Vec<Option<[f64; 25]>>,
}

impl MomentCache {
    pub fn new(maxp1: usize) -> Self {
        Self { levels: vec![None; maxp1] }
    }

    /// Seed the cache with `momcom` depths of moments from an earlier run.
    pub fn preload(&mut self, rows: &[[f64; 25]]) {
        for (slot, row) in self.levels.iter_mut().zip(rows) {
            *slot = Some(*row);
        }
    }

    fn get(&mut self, level: u32, theta: f64) -> [f64; 25] {
        match self.levels.get_mut(level as usize) {
            Some(Some(m)) => *m,
            Some(slot) => *slot.insert(trig_moments(theta)),
            None => trig_moments(theta),
        }
    }

    /// Depths with moments.
    pub fn momcom(&self) -> usize {
        self.levels.iter().take_while(|m: &&Option<[f64; 25]>| m.is_some()).count()
    }
}

/// `∫ f(x) trig(ωx)` over `[lo, hi]`, for `ω ≥ 0`.
fn trig_panel<F>(f: &mut F, lo: f64, hi: f64, level: u32, omega: f64, trig: Trig, cache: &mut MomentCache) -> Panel
where
    F: FnMut(f64) -> f64,
{
    let half: f64 = 0.5 * (hi - lo);
    let center: f64 = 0.5 * (hi + lo);
    let theta: f64 = omega * half;
    if theta <= 2.0 || theta > QAWO_THETA_MAX {
        return kronrod(gk15(), &mut |x: f64| f(x) * trig.eval(omega * x), lo, hi);
    }
    let m: [f64; 25] = cache.get(level, theta);
    let mut fv: [f64; CC_POINTS] = [0.0; CC_POINTS];
    for (j, v) in fv.iter_mut().enumerate() {
        *v = f(center + half * cc_node(j));
    }
    // Split each estimate into its cosine (even k) and sine (odd k) parts
    let (a, b): ([f64; 25], [f64; 13]) = cheb_coeffs(&fv);
    let even = |c: &[f64]| -> f64 {
        let last: usize = c.len() - 1;
        (0..=last).step_by(2).map(|k: usize| {
            let w: f64 = if k == 0 || k == last { 0.5 } else { 1.0 };
            w * c[k] * m[k]
        }).sum()
    };
    let odd = |c: &[f64]| -> f64 { (1..c.len()).step_by(2).map(|k: usize| c[k] * m[k]).sum() };
    let (ic25, is25, ic13, is13): (f64, f64, f64, f64) = (even(&a), odd(&a), even(&b), odd(&b));
    let (sn, cs): (f64, f64) = (omega * center).sin_cos();
    // The cosine and sine parts' errors are added in absolute value, as in
    // QUADPACK's qc25f: combined with signs, they can cancel and report a
    // panel as converged when neither part is
    let (estc, ests): (f64, f64) = ((ic25 - ic13).abs(), (is25 - is13).abs());
    let (result, abserr): (f64, f64) = match trig {
        Trig::Cos => (half * (cs * ic25 - sn * is25), half.abs() * (cs.abs() * estc + sn.abs() * ests)),
        Trig::Sin => (half * (sn * ic25 + cs * is25), half.abs() * (sn.abs() * estc + cs.abs() * ests)),
    };
    let resabs: f64 = half.abs() * abs_integral(&fv);
    Panel { result, abserr, resabs, resasc: resabs }
}

/// `∫ f(x) trig(ωx)` over a finite `[a, b]`, `ω ≥ 0`, with extrapolation.
/// `cache` holds the moments by depth and is left filled for the caller.
#[allow(clippy::too_many_arguments)]
pub fn qawo<F>(
    f: &mut F, a: f64, b: f64, omega: f64, trig: Trig, tol: &Tolerance,
    cache: &mut MomentCache, abort: &dyn Fn() -> bool,
) -> Adaptive
where
    F: FnMut(f64) -> f64,
{
    extrapolating(
        |lo: f64, hi: f64, level: u32| trig_panel(f, lo, hi, level, omega, trig, cache),
        &[a, b], tol, abort,
    )
}

/// What `qawf` returns: the estimate, the status code, and the result, error
/// and status of each cycle.
#[derive(Debug, Clone)]
pub struct Fourier {
    pub result: f64,
    pub abserr: f64,
    pub ier: i32,
    pub rslst: Vec<f64>,
    pub erlst: Vec<f64>,
    pub ierlst: Vec<i32>,
}

/// `∫ f(x) trig(ωx)` over `[a, ∞)`, `ω > 0`: the sum of the integrals over
/// consecutive cycles of `(2⌊ω⌋ + 1)·π/ω`, an odd number of half-periods, so
/// that the contributions alternate in sign, accelerated by the epsilon
/// algorithm. Cycle `k` is integrated to `epsabs·(1 - p)·p^k` with `p = 0.9`,
/// so the tolerances sum to `epsabs`. Status codes: 0 success, 1 `limlst`
/// cycles used, 4 the extrapolation did not converge, 7 some cycle failed (see
/// `ierlst`).
#[allow(clippy::too_many_arguments)]
pub fn qawf<F>(
    f: &mut F, a: f64, omega: f64, trig: Trig, epsabs: f64, limlst: usize,
    limit: usize, maxp1: usize, abort: &dyn Fn() -> bool,
) -> Fourier
where
    F: FnMut(f64) -> f64,
{
    const P: f64 = 0.9;
    let cycle: f64 = (2.0 * omega.floor() + 1.0) * PI / omega;
    let mut cache: MomentCache = MomentCache::new(maxp1);
    let mut table: Epsilon = Epsilon::new();
    let mut out: Fourier = Fourier {
        result: 0.0, abserr: f64::MAX, ier: 0, rslst: vec![], erlst: vec![], ierlst: vec![],
    };
    let mut eps: f64 = epsabs * (1.0 - P);
    let (mut psum, mut errsum, mut correc, mut drl): (f64, f64, f64, f64) = (0.0, 0.0, 0.0, 0.0);
    let mut ktmin: usize = 0;
    let mut finished: bool = false;
    let mut bad_cycle: bool = false;
    for k in 0..limlst {
        let lo: f64 = a + k as f64 * cycle;
        let tol: Tolerance = Tolerance { epsabs: eps, epsrel: 0.0, limit };
        let run: Adaptive = qawo(f, lo, lo + cycle, omega, trig, &tol, &mut cache, abort);
        if abort() {
            out.result = f64::NAN;
            out.abserr = f64::NAN;
            return out;
        }
        out.rslst.push(run.result);
        out.erlst.push(run.abserr);
        out.ierlst.push(run.ier);
        bad_cycle |= run.ier != 0;
        psum += run.result;
        errsum += run.abserr;
        drl = 50.0 * run.result.abs();
        correc = correc.max(run.abserr);

        // The partial sum alone is accurate enough
        if k >= 5 && errsum + drl <= epsabs {
            out.result = psum;
            out.abserr = errsum + drl;
            finished = true;
            break;
        }
        let (reseps, abseps): (f64, f64) = table.push(psum);
        if k >= 1 {
            ktmin += 1;
            if ktmin >= 15 && out.abserr <= 1e-3 * (errsum + drl) {
                out.ier = 4;
                finished = true;
                break;
            }
            if abseps <= out.abserr || k == 2 {
                out.abserr = abseps;
                out.result = reseps;
                ktmin = 0;
                if out.abserr + 10.0 * correc <= epsabs
                    || (out.abserr <= epsabs && 10.0 * correc >= epsabs)
                {
                    finished = true;
                    break;
                }
            }
        }
        eps *= P;
    }
    if !finished {
        out.ier = 1;
    }
    if out.abserr == f64::MAX {
        out.result = psum;
        out.abserr = errsum + drl;
    } else {
        out.abserr += 10.0 * correc;
        if out.ier != 0 && errsum + drl <= out.abserr {
            // The plain partial sum is the better estimate
            out.result = psum;
            out.abserr = errsum + drl;
        }
    }
    if out.ier == 0 && bad_cycle {
        out.ier = 7;
    }
    out
}

//-----------------------------------------------------------------------------#
// ---- ALGEBRAIC-LOGARITHMIC END-POINT WEIGHTS
//-----------------------------------------------------------------------------#
// `w(x) = (x - a)^α (b - x)^β v(x)`, with `v` one of `1`, `log(x - a)`,
// `log(b - x)` or their product. On a subinterval `[a, a + 2h]` touching `a`,
// `x - a = h(1 + t)`, so the singular factor becomes `h^α (1 + t)^α` (and
// `log(x - a) = log h + log(1 + t)`), while `(b - x)^β` and its logarithm are
// smooth there and join `f`. The moments `R_k = ∫ (1 + t)^α T_k` satisfy
// `(α + k + 2) R_{k+1} = 2α R_k + (k - α - 2) R_{k-1}` (integrate
// `(1 + t)^{α+1} (1 - t) T_k'` by parts and use `(1 - t²) T_k' =
// k (T_{k-1} - T_{k+1})/2`), and their α-derivatives `G_k = ∫ (1 + t)^α
// log(1 + t) T_k` follow by differentiating that recurrence. A subinterval
// touching `b` is the mirror image with `β`. Interior subintervals use the
// 15-point Kronrod rule on `f·w`.

// RUST
//-----------------------------------------------------------------------------#
/// Which logarithms the algebraic weight carries.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Alg {
    Plain,
    LogA,
    LogB,
    LogAB,
}

impl Alg {
    fn log_a(self) -> bool {
        matches!(self, Alg::LogA | Alg::LogAB)
    }

    fn log_b(self) -> bool {
        matches!(self, Alg::LogB | Alg::LogAB)
    }
}

/// `R_k = ∫ (1 + t)^α T_k` and `G_k = ∫ (1 + t)^α log(1 + t) T_k`,
/// `k = 0..24`, for `α > -1`.
pub fn alg_moments(alpha: f64) -> ([f64; 25], [f64; 25]) {
    let mut r: [f64; 25] = [0.0; 25];
    let mut g: [f64; 25] = [0.0; 25];
    r[0] = (alpha + 1.0).exp2() / (alpha + 1.0);
    r[1] = alpha * r[0] / (alpha + 2.0);
    g[0] = r[0] * (LN_2 - 1.0 / (alpha + 1.0));
    g[1] = (r[0] + alpha * g[0] - r[1]) / (alpha + 2.0);
    for k in 1..24 {
        let kf: f64 = k as f64;
        let den: f64 = alpha + kf + 2.0;
        r[k + 1] = (2.0 * alpha * r[k] + (kf - alpha - 2.0) * r[k - 1]) / den;
        g[k + 1] = (2.0 * alpha * g[k] + 2.0 * r[k] + (kf - alpha - 2.0) * g[k - 1] - r[k - 1] - r[k + 1]) / den;
    }
    (r, g)
}

/// `∫ f(x) (x - a)^α (b - x)^β v(x)` over a finite `[a, b]`, `α, β > -1`.
#[allow(clippy::too_many_arguments)]
pub fn qaws<F>(
    f: &mut F, a: f64, b: f64, alpha: f64, beta: f64, kind: Alg, tol: &Tolerance,
    abort: &dyn Fn() -> bool,
) -> Adaptive
where
    F: FnMut(f64) -> f64,
{
    let (ra, ga): ([f64; 25], [f64; 25]) = alg_moments(alpha);
    let (rb, gb): ([f64; 25], [f64; 25]) = alg_moments(beta);
    let weight_a = |x: f64| -> f64 {
        let d: f64 = x - a;
        d.powf(alpha) * if kind.log_a() { d.ln() } else { 1.0 }
    };
    let weight_b = |x: f64| -> f64 {
        let d: f64 = b - x;
        d.powf(beta) * if kind.log_b() { d.ln() } else { 1.0 }
    };
    // One end-point panel: `x(t) = end ± h(1 + t)`, singular factor of power
    // `power` (with its logarithm when `log`), smooth factor `smooth`
    let end_panel = |f: &mut F, end: f64, dir: f64, half: f64, power: f64, log: bool,
                     r: &[f64; 25], g: &[f64; 25], smooth: &dyn Fn(f64) -> f64| -> Panel {
        let mut fv: [f64; CC_POINTS] = [0.0; CC_POINTS];
        for (j, v) in fv.iter_mut().enumerate() {
            let x: f64 = end + dir * half * (1.0 + cc_node(j));
            *v = f(x) * smooth(x);
        }
        let scale: f64 = half.powf(power + 1.0);
        let (r25, r13): (f64, f64) = cc_pair(&fv, r);
        let (est25, est13): (f64, f64) = if log {
            let (g25, g13): (f64, f64) = cc_pair(&fv, g);
            let lh: f64 = half.ln();
            (scale * (lh * r25 + g25), scale * (lh * r13 + g13))
        } else {
            (scale * r25, scale * r13)
        };
        let abs: [f64; CC_POINTS] = fv.map(f64::abs);
        let (abs25, _): (f64, f64) = cc_pair(&abs, r);
        let resabs: f64 = (scale * abs25).abs();
        Panel { result: est25, abserr: (est25 - est13).abs(), resabs, resasc: resabs }
    };
    let panel = |lo: f64, hi: f64, _level: u32| -> Panel {
        let half: f64 = 0.5 * (hi - lo);
        if lo == a {
            end_panel(f, a, 1.0, half, alpha, kind.log_a(), &ra, &ga, &weight_b)
        } else if hi == b {
            end_panel(f, b, -1.0, half, beta, kind.log_b(), &rb, &gb, &weight_a)
        } else {
            kronrod(gk15(), &mut |x: f64| f(x) * weight_a(x) * weight_b(x), lo, hi)
        }
    };
    let mid: f64 = 0.5 * (a + b);
    plain(panel, |lo: f64, hi: f64| 0.5 * (lo + hi), |lo: f64, hi: f64| lo != a && hi != b, &[a, mid, b], tol, abort)
}

//-----------------------------------------------------------------------------#
// ---- CAUCHY PRINCIPAL VALUE: 1/(x - c)
//-----------------------------------------------------------------------------#
// On `[m - h, m + h]` with `x = m + h·t` and `c = m + h·τ`,
// `dx/(x - c) = dt/(t - τ)`. The principal-value moments `V_k = ⨍ T_k/(t - τ)`
// satisfy `V_0 = log|(1 - τ)/(1 + τ)|`, `V_1 = 2 + τ V_0` and, from
// `T_{k+1} = 2t T_k - T_{k-1}` with `t = (t - τ) + τ`,
// `V_{k+1} = 2τ V_k - V_{k-1} + 2 ∫ T_k`. Subintervals well away from `c`
// use the 15-point Kronrod rule on `f(x)/(x - c)`.

// RUST
//-----------------------------------------------------------------------------#
/// `V_0, ..., V_24` for `τ ≠ ±1`.
fn cauchy_moments(tau: f64) -> [f64; 25] {
    let mut v: [f64; 25] = [0.0; 25];
    // log|(1 - τ)/(1 + τ)| = -2 atanh(τ), or -2 atanh(1/τ) for |τ| > 1: full
    // relative accuracy even for τ near 0, where the quotient is near 1
    v[0] = -2.0 * if tau.abs() < 1.0 { tau.atanh() } else { tau.recip().atanh() };
    v[1] = 2.0 + tau * v[0];
    for k in 1..24 {
        v[k + 1] = 2.0 * tau * v[k] - v[k - 1] + 2.0 * plain_moment(k);
    }
    v
}

/// `⨍ f(x)/(x - c)` over a finite `[a, b]`, `c ∉ {a, b}`.
pub fn qawc<F>(f: &mut F, a: f64, b: f64, c: f64, tol: &Tolerance, abort: &dyn Fn() -> bool) -> Adaptive
where
    F: FnMut(f64) -> f64,
{
    let panel = |lo: f64, hi: f64, _level: u32| -> Panel {
        let half: f64 = 0.5 * (hi - lo);
        let center: f64 = 0.5 * (hi + lo);
        let tau: f64 = (c - center) / half;
        if tau.abs() >= 1.1 {
            return kronrod(gk15(), &mut |x: f64| f(x) / (x - c), lo, hi);
        }
        let mut fv: [f64; CC_POINTS] = [0.0; CC_POINTS];
        for (j, v) in fv.iter_mut().enumerate() {
            *v = f(center + half * cc_node(j));
        }
        let (r25, r13): (f64, f64) = cc_pair(&fv, &cauchy_moments(tau));
        let resabs: f64 = r25.abs();
        Panel { result: r25, abserr: (r25 - r13).abs(), resabs, resasc: resabs }
    };
    // Cut as QUADPACK's qawc does: when `c` lies inside, move the cut to the
    // middle of the part beyond `c`, so `c` ends up well inside one half. A cut
    // at or next to `c` leaves it at the edge of both halves, whose moments then
    // carry large, opposite log|1 ∓ τ| terms that cancel in the sum
    let split = |lo: f64, hi: f64| -> f64 {
        let mid: f64 = 0.5 * (lo + hi);
        if c > lo && c <= mid {
            0.5 * (c + hi)
        } else if c > mid && c < hi {
            0.5 * (lo + c)
        } else {
            mid
        }
    };
    plain(panel, split, |lo: f64, hi: f64| ((c - 0.5 * (lo + hi)) / (0.5 * (hi - lo))).abs() >= 1.1, &[a, b], tol, abort)
}
