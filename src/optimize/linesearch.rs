//-----------------------------------------------------------------------------#
// ---- CRATES (RUST)
//-----------------------------------------------------------------------------#
use crate::optimize::linalg::dot;
use crate::optimize::objective::ScalarFunction;

//-----------------------------------------------------------------------------#
// ---- WOLFE LINE SEARCHES
//-----------------------------------------------------------------------------#
// Every gradient method here picks a direction and then asks this module how far
// to go along it. Two searches, tried in that order:
//
//   1. `dcsrch`, the Moré-Thuente search of MINPACK-2: it keeps an interval
//      known to contain a point satisfying the strong Wolfe conditions and
//      shrinks it with safeguarded cubic and secant steps. Cheap and almost
//      always enough.
//   2. `scalar_search_wolfe2`, the bracket-and-zoom of Nocedal and Wright
//      (Algorithms 3.5 and 3.6), used only when the first one gives up.
//
// If both fail the caller gets `LineSearchError`, which the minimizers report as
// "Desired error not necessarily achieved due to precision loss" - the honest
// reading, since a failed search usually means rounding, not a bad direction.

// RUST
//-----------------------------------------------------------------------------#
/// The restriction of the objective to the search line: `phi(a) = f(x + a·p)`
/// and `phi'(a) = ∇f(x + a·p)·p`. Both searches see the problem only through
/// this, which is what lets them be shared between BFGS, CG and later methods.
pub trait Phi {
    fn phi(&mut self, alpha: f64) -> f64;
    fn derphi(&mut self, alpha: f64) -> f64;
}

/// No step satisfied the Wolfe conditions.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LineSearchError;

/// Allowance for rounding in `f`, relative to `|phi(0)|`, within which the
/// Moré-Thuente search switches to the approximate Wolfe test: a few ulps,
/// enough to cover the final rounding of both `phi(0)` and `phi(stp)`.
const F_NOISE: f64 = 4.0 * f64::EPSILON;

/// An extra test a step must pass, beyond the Wolfe conditions. CG needs one:
/// Polak-Ribière+ directions are not guaranteed to descend, so the step is
/// rejected unless it does. It receives the line-search state so that it can
/// read the gradient already computed there instead of paying for it again.
pub type ExtraCondition<'a, P> = Option<&'a mut dyn FnMut(&mut P, f64, f64) -> bool>;

/// NaN-preserving clamp. `f64::max` and `f64::clamp` would quietly drop a NaN,
/// and `dcsrch` relies on one surviving: a non-finite step is how it signals
/// that the search has broken down.
fn clip(x: f64, lo: f64, hi: f64) -> f64 {
    if x.is_nan() {
        x
    } else {
        x.max(lo).min(hi)
    }
}

/// `-1`, `0` or `1`, with NumPy's convention that `sign(0) = 0`.
fn sign(x: f64) -> f64 {
    if x > 0.0 {
        1.0
    } else if x < 0.0 {
        -1.0
    } else {
        x // 0.0, -0.0 or NaN
    }
}

//-----------------------------------------------------------------------------#
// ---- MORE-THUENTE (MINPACK-2 dcsrch / dcstep)
//-----------------------------------------------------------------------------#
/// One safeguarded step of the Moré-Thuente search, updating the interval
/// `[stx, sty]` that brackets an acceptable point. A direct translation of
/// MINPACK-2's `dcstep`; the four cases are the ones in Moré and Thuente (1994),
/// <https://doi.org/10.1145/192115.192132>.
#[allow(clippy::too_many_arguments)]
fn dcstep(
    mut stx: f64, mut fx: f64, mut dx: f64, mut sty: f64, mut fy: f64, mut dy: f64,
    stp: f64, fp: f64, dp: f64, mut brackt: bool, stpmin: f64, stpmax: f64,
) -> (f64, f64, f64, f64, f64, f64, f64, bool) {
    let sgnd: f64 = sign(dp) * sign(dx);
    let stpf: f64;

    if fp > fx {
        // A higher function value: the minimum is bracketed. Take the cubic
        // step if it is closer to `stx` than the quadratic one, else split them.
        let theta: f64 = 3.0 * (fx - fp) / (stp - stx) + dx + dp;
        let s: f64 = theta.abs().max(dx.abs()).max(dp.abs());
        let mut gamma: f64 = s * ((theta / s).powi(2) - (dx / s) * (dp / s)).sqrt();
        if stp < stx {
            gamma = -gamma;
        }
        let p: f64 = (gamma - dx) + theta;
        let q: f64 = ((gamma - dx) + gamma) + dp;
        let r: f64 = p / q;
        let stpc: f64 = stx + r * (stp - stx);
        let stpq: f64 = stx + ((dx / ((fx - fp) / (stp - stx) + dx)) / 2.0) * (stp - stx);
        stpf = if (stpc - stx).abs() <= (stpq - stx).abs() {
            stpc
        } else {
            stpc + (stpq - stpc) / 2.0
        };
        brackt = true;
    } else if sgnd < 0.0 {
        // Lower value, derivatives of opposite sign: also bracketed. Take the
        // cubic step if it is farther from `stp` than the secant step.
        let theta: f64 = 3.0 * (fx - fp) / (stp - stx) + dx + dp;
        let s: f64 = theta.abs().max(dx.abs()).max(dp.abs());
        let mut gamma: f64 = s * ((theta / s).powi(2) - (dx / s) * (dp / s)).sqrt();
        if stp > stx {
            gamma = -gamma;
        }
        let p: f64 = (gamma - dp) + theta;
        let q: f64 = ((gamma - dp) + gamma) + dx;
        let r: f64 = p / q;
        let stpc: f64 = stp + r * (stx - stp);
        let stpq: f64 = stp + (dp / (dp - dx)) * (stx - stp);
        stpf = if (stpc - stp).abs() > (stpq - stp).abs() { stpc } else { stpq };
        brackt = true;
    } else if dp.abs() < dx.abs() {
        // Lower value, same sign, derivative shrinking. The cubic step is only
        // used where the cubic actually turns; otherwise fall back to secant.
        let theta: f64 = 3.0 * (fx - fp) / (stp - stx) + dx + dp;
        let s: f64 = theta.abs().max(dx.abs()).max(dp.abs());
        let mut gamma: f64 = s * (0.0_f64).max((theta / s).powi(2) - (dx / s) * (dp / s)).sqrt();
        if stp > stx {
            gamma = -gamma;
        }
        let p: f64 = (gamma - dp) + theta;
        let q: f64 = (gamma + (dx - dp)) + gamma;
        let r: f64 = p / q;
        let stpc: f64 = if r < 0.0 && gamma != 0.0 {
            stp + r * (stx - stp)
        } else if stp > stx {
            stpmax
        } else {
            stpmin
        };
        let stpq: f64 = stp + (dp / (dp - dx)) * (stx - stp);

        if brackt {
            // Bracketed: prefer whichever step stays closer to `stp`, then keep
            // it inside the interval.
            let mut f: f64 = if (stpc - stp).abs() < (stpq - stp).abs() { stpc } else { stpq };
            f = if stp > stx {
                (stp + 0.66 * (sty - stp)).min(f)
            } else {
                (stp + 0.66 * (sty - stp)).max(f)
            };
            stpf = f;
        } else {
            let f: f64 = if (stpc - stp).abs() > (stpq - stp).abs() { stpc } else { stpq };
            stpf = clip(f, stpmin, stpmax);
        }
    } else {
        // Lower value, same sign, derivative not shrinking: go to the far end
        // unless the minimum is bracketed.
        if brackt {
            let theta: f64 = 3.0 * (fp - fy) / (sty - stp) + dy + dp;
            let s: f64 = theta.abs().max(dy.abs()).max(dp.abs());
            let mut gamma: f64 = s * (0.0_f64).max((theta / s).powi(2) - (dy / s) * (dp / s)).sqrt();
            if stp > sty {
                gamma = -gamma;
            }
            let p: f64 = (gamma - dp) + theta;
            let q: f64 = ((gamma - dp) + gamma) + dy;
            let r: f64 = p / q;
            stpf = stp + r * (sty - stp);
        } else if stp > stx {
            stpf = stpmax;
        } else {
            stpf = stpmin;
        }
    }

    // Move whichever endpoint the new point replaces.
    if fp > fx {
        sty = stp;
        fy = fp;
        dy = dp;
    } else {
        if sgnd < 0.0 {
            sty = stx;
            fy = fx;
            dy = dx;
        }
        stx = stp;
        fx = fp;
        dx = dp;
    }

    (stx, fx, dx, sty, fy, dy, stpf, brackt)
}

/// What `dcsrch` wants next.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Task {
    /// Evaluate `phi` and `phi'` at the current step and come back.
    Fg,
    Converged,
    /// Cannot do better: the caller keeps the best point found, but the step
    /// only satisfies sufficient decrease.
    Warning,
    Error,
}

/// State of the Moré-Thuente search kept between calls: the bracketing
/// interval, its function values and slopes, and which stage the search is in,
/// so that `dcsrch` can be driven one evaluation at a time.
struct Dcsrch {
    ftol: f64,
    gtol: f64,
    xtol: f64,
    stpmin: f64,
    stpmax: f64,
    brackt: bool,
    stage: u8,
    finit: f64,
    ginit: f64,
    gtest: f64,
    width: f64,
    width1: f64,
    stx: f64,
    fx: f64,
    gx: f64,
    sty: f64,
    fy: f64,
    gy: f64,
    stmin: f64,
    stmax: f64,
}

impl Dcsrch {
    fn new(ftol: f64, gtol: f64, xtol: f64, stpmin: f64, stpmax: f64) -> Self {
        Self {
            ftol, gtol, xtol, stpmin, stpmax,
            brackt: false, stage: 1, finit: 0.0, ginit: 0.0, gtest: 0.0,
            width: 0.0, width1: 0.0, stx: 0.0, fx: 0.0, gx: 0.0, sty: 0.0,
            fy: 0.0, gy: 0.0, stmin: 0.0, stmax: 0.0,
        }
    }

    /// One pass of the state machine: given the values at `stp`, either accept
    /// it, give up, or return the next step to try.
    fn iterate(&mut self, mut stp: f64, f: f64, g: f64, task: Task, first: bool) -> (f64, Task) {
        const P5: f64 = 0.5;
        const P66: f64 = 0.66;
        const XTRAPL: f64 = 1.1;
        const XTRAPU: f64 = 4.0;

        if first {
            if stp < self.stpmin || stp > self.stpmax || g >= 0.0
                || self.ftol < 0.0 || self.gtol < 0.0 || self.xtol < 0.0
                || self.stpmin < 0.0 || self.stpmax < self.stpmin
            {
                return (stp, Task::Error);
            }
            self.brackt = false;
            self.stage = 1;
            self.finit = f;
            self.ginit = g;
            self.gtest = self.ftol * self.ginit;
            self.width = self.stpmax - self.stpmin;
            self.width1 = self.width / P5;
            // Function values are kept relative to `finit` from here on.
            self.stx = 0.0;
            self.fx = 0.0;
            self.gx = self.ginit;
            self.sty = 0.0;
            self.fy = 0.0;
            self.gy = self.ginit;
            self.stmin = 0.0;
            self.stmax = stp + XTRAPU * stp;
            return (stp, Task::Fg);
        }
        let _ = task;

        // Every value is measured from `finit`. `f - finit` is exact whenever the
        // two are within a factor of two - always, near convergence - so the tests
        // below see the decrease itself. Written as `f <= finit + stp·gtest`, the
        // right side rounds to `finit` once `stp·gtest` drops under half an ulp of
        // it. `dcstep` only compares and differences these values, so nothing else
        // changes.
        let mut f: f64 = f - self.finit;
        // Approximate Wolfe (Hager and Zhang, 2005): inside the rounding of `f`
        // the measured change carries no information, so it is replaced by the
        // trapezoid estimate from the slopes, stp·(phi'(0) + phi'(stp))/2 -
        // exact for a quadratic. Every test below then runs on the estimate:
        // sufficient decrease becomes phi'(stp) <= (2·ftol - 1)·phi'(0), Hager
        // and Zhang's approximate Armijo condition, and the bracketing follows
        // the slope instead of shrinking towards zero on rounding noise.
        if f.abs() <= F_NOISE * self.finit.abs() {
            f = 0.5 * stp * (self.ginit + g);
        }

        // Once a point with `psi <= 0` and a non-negative derivative turns up,
        // the search is bracketing a minimizer of `f` itself, not of `psi`.
        let ftest: f64 = stp * self.gtest;
        if self.stage == 1 && f <= ftest && g >= 0.0 {
            self.stage = 2;
        }

        let mut task: Task = Task::Fg;
        if self.brackt && (stp <= self.stmin || stp >= self.stmax) {
            task = Task::Warning; // rounding errors prevent progress
        }
        if self.brackt && self.stmax - self.stmin <= self.xtol * self.stmax {
            task = Task::Warning; // interval smaller than xtol
        }
        if stp == self.stpmax && f <= ftest && g <= self.gtest {
            task = Task::Warning; // pinned at the upper bound
        }
        if stp == self.stpmin && (f > ftest || g >= self.gtest) {
            task = Task::Warning; // pinned at the lower bound
        }
        if f <= ftest && g.abs() <= self.gtol * -self.ginit {
            task = Task::Converged;
        }

        if matches!(task, Task::Warning | Task::Converged) {
            return (stp, task);
        }

        // In stage 1, with a lower value but not enough decrease, step on the
        // modified function `psi` instead of `f`.
        if self.stage == 1 && f <= self.fx && f > ftest {
            let fm: f64 = f - stp * self.gtest;
            let fxm: f64 = self.fx - self.stx * self.gtest;
            let fym: f64 = self.fy - self.sty * self.gtest;
            let gm: f64 = g - self.gtest;
            let gxm: f64 = self.gx - self.gtest;
            let gym: f64 = self.gy - self.gtest;

            let (stx, fxm, gxm, sty, fym, gym, new_stp, brackt) = dcstep(
                self.stx, fxm, gxm, self.sty, fym, gym, stp, fm, gm,
                self.brackt, self.stmin, self.stmax,
            );
            self.stx = stx;
            self.sty = sty;
            self.brackt = brackt;
            stp = new_stp;

            self.fx = fxm + self.stx * self.gtest;
            self.fy = fym + self.sty * self.gtest;
            self.gx = gxm + self.gtest;
            self.gy = gym + self.gtest;
        } else {
            let (stx, fx, gx, sty, fy, gy, new_stp, brackt) = dcstep(
                self.stx, self.fx, self.gx, self.sty, self.fy, self.gy, stp, f, g,
                self.brackt, self.stmin, self.stmax,
            );
            self.stx = stx;
            self.fx = fx;
            self.gx = gx;
            self.sty = sty;
            self.fy = fy;
            self.gy = gy;
            self.brackt = brackt;
            stp = new_stp;
        }

        // Force a bisection when the interval stops shrinking fast enough.
        if self.brackt {
            if (self.sty - self.stx).abs() >= P66 * self.width1 {
                stp = self.stx + P5 * (self.sty - self.stx);
            }
            self.width1 = self.width;
            self.width = (self.sty - self.stx).abs();
        }

        if self.brackt {
            self.stmin = self.stx.min(self.sty);
            self.stmax = self.stx.max(self.sty);
        } else {
            self.stmin = stp + XTRAPL * (stp - self.stx);
            self.stmax = stp + XTRAPU * (stp - self.stx);
        }

        stp = clip(stp, self.stpmin, self.stpmax);

        // Out of room: fall back to the best point seen.
        if (self.brackt && (stp <= self.stmin || stp >= self.stmax))
            || (self.brackt && self.stmax - self.stmin <= self.xtol * self.stmax)
        {
            stp = self.stx;
        }

        (stp, Task::Fg)
    }
}

/// Strong-Wolfe step by Moré-Thuente search. Returns the step (or `None` when
/// the search failed), `phi` at that step, and `phi(0)`.
#[allow(clippy::too_many_arguments)]
pub fn scalar_search_wolfe1<P: Phi>(
    p: &mut P, phi0: f64, old_phi0: Option<f64>, derphi0: f64,
    c1: f64, c2: f64, amax: f64, amin: f64, xtol: f64,
) -> (Option<f64>, f64, f64) {
    // First trial step: the one that would minimise a quadratic through the
    // last two function values, capped at 1.
    let mut alpha1: f64 = match old_phi0 {
        Some(old) if derphi0 != 0.0 => {
            // A previous decrease of exactly zero - `f` flat to its last bit, as
            // it is near the optimum of an objective with a large constant part -
            // would make the first trial step zero, and the search would fail
            // without evaluating anything. Only a positive guess is usable.
            let a: f64 = (1.0_f64).min(1.01 * 2.0 * (phi0 - old) / derphi0);
            if a > 0.0 { a } else { 1.0 }
        }
        _ => 1.0,
    };

    let mut search: Dcsrch = Dcsrch::new(c1, c2, xtol, amin, amax);
    let mut phi1: f64 = phi0;
    let mut derphi1: f64 = derphi0;
    let mut task: Task = Task::Fg;

    for i in 0..100 {
        let (stp, next) = search.iterate(alpha1, phi1, derphi1, task, i == 0);
        task = next;
        if !stp.is_finite() {
            return (None, phi1, phi0);
        }
        match task {
            Task::Fg => {
                alpha1 = stp;
                phi1 = p.phi(stp);
                derphi1 = p.derphi(stp);
            }
            Task::Converged => return (Some(stp), phi1, phi0),
            Task::Warning | Task::Error => return (None, phi1, phi0),
        }
    }
    (None, phi1, phi0) // out of iterations
}

//-----------------------------------------------------------------------------#
// ---- BRACKET AND ZOOM (Nocedal-Wright 3.5 / 3.6)
//-----------------------------------------------------------------------------#
/// Minimizer of the cubic through `(a, fa)`, `(b, fb)` and `(c, fc)` with slope
/// `fpa` at `a`; `None` when the arithmetic degenerates.
fn cubicmin(a: f64, fa: f64, fpa: f64, b: f64, fb: f64, c: f64, fc: f64) -> Option<f64> {
    let cc: f64 = fpa;
    let db: f64 = b - a;
    let dc: f64 = c - a;
    let denom: f64 = (db * dc).powi(2) * (db - dc);
    let d1: f64 = fb - fa - cc * db;
    let d2: f64 = fc - fa - cc * dc;
    let aa: f64 = (dc.powi(2) * d1 - db.powi(2) * d2) / denom;
    let bb: f64 = (-dc.powi(3) * d1 + db.powi(3) * d2) / denom;
    let radical: f64 = bb * bb - 3.0 * aa * cc;
    let root: f64 = radical.sqrt();
    // The same root two ways, (-bb + √R)/(3aa) = -cc/(bb + √R): the first cancels
    // when bb > 0, and so does the second when bb < 0. Taking whichever adds terms of
    // one sign keeps every digit, and the second form also stays finite as aa → 0,
    // where the cubic degenerates to the quadratic and its minimiser to -cc/(2bb).
    let t: f64 = if bb >= 0.0 { -cc / (bb + root) } else { (root - bb) / (3.0 * aa) };
    let xmin: f64 = a + t;
    xmin.is_finite().then_some(xmin)
}

/// Minimizer of the quadratic through `(a, fa)` and `(b, fb)` with slope `fpa`
/// at `a`; `None` when the arithmetic degenerates.
fn quadmin(a: f64, fa: f64, fpa: f64, b: f64, fb: f64) -> Option<f64> {
    let d: f64 = fa;
    let c: f64 = fpa;
    let db: f64 = b - a;
    let bb: f64 = (fb - d - c * db) / (db * db);
    let xmin: f64 = a - c / (2.0 * bb);
    xmin.is_finite().then_some(xmin)
}

/// Shrink a bracket known to contain an acceptable step until one is found.
#[allow(clippy::too_many_arguments)]
fn zoom<P: Phi>(
    p: &mut P, mut a_lo: f64, mut a_hi: f64, mut phi_lo: f64, mut phi_hi: f64,
    mut derphi_lo: f64, phi0: f64, derphi0: f64, c1: f64, c2: f64,
    extra: &mut ExtraCondition<'_, P>,
) -> (Option<f64>, Option<f64>, Option<f64>) {
    const DELTA1: f64 = 0.2; // how close to an endpoint the cubic may land
    const DELTA2: f64 = 0.1; // ... and the quadratic
    let mut phi_rec: f64 = phi0;
    let mut a_rec: f64 = 0.0;
    let mut i: i32 = 0;

    loop {
        let dalpha: f64 = a_hi - a_lo;
        let (a, b) = if dalpha < 0.0 { (a_hi, a_lo) } else { (a_lo, a_hi) };
        // The safeguards are distances, so they come from the width: `dalpha`
        // is negative whenever `a_hi < a_lo`, and would otherwise widen the
        // window past the bracket instead of narrowing it inside.
        let width: f64 = dalpha.abs();

        // Cubic first, then quadratic, then bisection - each accepted only if
        // it lands well inside the bracket.
        let cchk: f64 = DELTA1 * width;
        let mut a_j: Option<f64> = if i > 0 {
            cubicmin(a_lo, phi_lo, derphi_lo, a_hi, phi_hi, a_rec, phi_rec)
        } else {
            None
        };
        if i == 0 || a_j.is_none_or(|v: f64| v > b - cchk || v < a + cchk) {
            let qchk: f64 = DELTA2 * width;
            a_j = quadmin(a_lo, phi_lo, derphi_lo, a_hi, phi_hi);
            if a_j.is_none_or(|v: f64| v > b - qchk || v < a + qchk) {
                a_j = Some(a_lo + 0.5 * dalpha);
            }
        }
        let a_j: f64 = a_j.expect("bisection always yields a step");

        let phi_aj: f64 = p.phi(a_j);
        // As in `dcsrch`: the decrease itself, not `phi0 + c1·a·phi'(0)`, whose
        // right side rounds back to `phi0` once the decrease is under half an ulp.
        if phi_aj - phi0 > c1 * a_j * derphi0 || phi_aj >= phi_lo {
            phi_rec = phi_hi;
            a_rec = a_hi;
            a_hi = a_j;
            phi_hi = phi_aj;
        } else {
            let derphi_aj: f64 = p.derphi(a_j);
            let ok: bool = derphi_aj.abs() <= -c2 * derphi0
                && match extra {
                    Some(cond) => cond(p, a_j, phi_aj),
                    None => true,
                };
            if ok {
                return (Some(a_j), Some(phi_aj), Some(derphi_aj));
            }
            if derphi_aj * (a_hi - a_lo) >= 0.0 {
                phi_rec = phi_hi;
                a_rec = a_hi;
                a_hi = a_lo;
                phi_hi = phi_lo;
            } else {
                phi_rec = phi_lo;
                a_rec = a_lo;
            }
            a_lo = a_j;
            phi_lo = phi_aj;
            derphi_lo = derphi_aj;
        }
        i += 1;
        if i > 10 {
            return (None, None, None); // no conforming step in the bracket
        }
    }
}

/// Strong-Wolfe step by bracketing then zooming. Returns the step, `phi` and
/// `phi'` there, and `phi(0)`.
#[allow(clippy::too_many_arguments)]
#[allow(clippy::neg_cmp_op_on_partial_ord)] // `!(a > b)` sends NaN down this branch on purpose
pub fn scalar_search_wolfe2<P: Phi>(
    p: &mut P, phi0: f64, old_phi0: Option<f64>, derphi0: f64,
    c1: f64, c2: f64, amax: Option<f64>, mut extra: ExtraCondition<'_, P>, maxiter: usize,
) -> (Option<f64>, f64, f64, Option<f64>) {
    let mut alpha0: f64 = 0.0;
    let mut alpha1: f64 = match old_phi0 {
        Some(old) if derphi0 != 0.0 => (1.0_f64).min(1.01 * 2.0 * (phi0 - old) / derphi0),
        _ => 1.0,
    };
    if !(alpha1 > 0.0) {
        alpha1 = 1.0; // zero or NaN as well as negative: see `scalar_search_wolfe1`
    }
    if let Some(m) = amax {
        alpha1 = alpha1.min(m);
    }

    let mut phi_a1: f64 = p.phi(alpha1);
    let mut phi_a0: f64 = phi0;
    let mut derphi_a0: f64 = derphi0;

    for i in 0..maxiter {
        if alpha1 == 0.0 || amax.is_some_and(|m| alpha0 > m) {
            // The step has collapsed below what the arithmetic can represent,
            // or the cap has been passed: nothing left to try.
            return (None, phi0, old_phi0.unwrap_or(phi0), None);
        }

        if phi_a1 - phi0 > c1 * alpha1 * derphi0 || (phi_a1 >= phi_a0 && i > 0) {
            let (a, v, d) = zoom(p, alpha0, alpha1, phi_a0, phi_a1, derphi_a0,
                                 phi0, derphi0, c1, c2, &mut extra);
            return (a, v.unwrap_or(phi_a1), phi0, d);
        }

        let derphi_a1: f64 = p.derphi(alpha1);
        if derphi_a1.abs() <= -c2 * derphi0
            && match &mut extra {
                Some(cond) => cond(p, alpha1, phi_a1),
                None => true,
            }
        {
            return (Some(alpha1), phi_a1, phi0, Some(derphi_a1));
        }

        if derphi_a1 >= 0.0 {
            let (a, v, d) = zoom(p, alpha1, alpha0, phi_a1, phi_a0, derphi_a1,
                                 phi0, derphi0, c1, c2, &mut extra);
            return (a, v.unwrap_or(phi_a1), phi0, d);
        }

        // Nothing decided yet: double the step and look further out.
        let mut alpha2: f64 = 2.0 * alpha1;
        if let Some(m) = amax {
            alpha2 = alpha2.min(m);
        }
        alpha0 = alpha1;
        alpha1 = alpha2;
        phi_a0 = phi_a1;
        phi_a1 = p.phi(alpha1);
        derphi_a0 = derphi_a1;
    }
    (Some(alpha1), phi_a1, phi0, None) // out of iterations: step is unverified
}

//-----------------------------------------------------------------------------#
// ---- THE SEARCH THE MINIMIZERS CALL
//-----------------------------------------------------------------------------#
/// `phi` and `phi'` for a real problem: the objective restricted to the ray
/// `xk + a·pk`. It keeps the last gradient it computed, so a caller that needs
/// `∇f` at the accepted step - which every quasi-Newton method does - gets it
/// without paying for another evaluation.
pub struct LinePhi<'a, F, G> {
    sf: &'a mut ScalarFunction<F, G>,
    xk: &'a [f64],
    pk: &'a [f64],
    x: Vec<f64>,
    gval: Vec<f64>,
    gval_alpha: Option<f64>,
}

impl<'a, F, G> LinePhi<'a, F, G>
where
    F: FnMut(&[f64]) -> f64,
    G: FnMut(&[f64], &mut Vec<f64>),
{
    pub fn new(sf: &'a mut ScalarFunction<F, G>, xk: &'a [f64], pk: &'a [f64], gfk: &[f64]) -> Self {
        Self {
            sf, xk, pk,
            x: Vec::with_capacity(xk.len()),
            gval: gfk.to_vec(),
            gval_alpha: None,
        }
    }

    /// `xk + alpha·pk`, into the scratch buffer.
    fn point(&mut self, alpha: f64) {
        let Self { xk, pk, x, .. } = self;
        x.clear();
        x.extend(xk.iter().zip(pk.iter()).map(|(a, b)| a + alpha * b));
    }

    /// Make sure `gval` holds the gradient at `alpha`, evaluating only if the
    /// cached one is from somewhere else.
    fn ensure_grad(&mut self, alpha: f64) {
        if self.gval_alpha != Some(alpha) {
            self.derphi(alpha);
        }
    }
}

impl<F, G> Phi for LinePhi<'_, F, G>
where
    F: FnMut(&[f64]) -> f64,
    G: FnMut(&[f64], &mut Vec<f64>),
{
    fn phi(&mut self, alpha: f64) -> f64 {
        self.point(alpha);
        let Self { sf, x, .. } = self;
        sf.fun(x)
    }

    fn derphi(&mut self, alpha: f64) -> f64 {
        self.point(alpha);
        let Self { sf, x, gval, pk, gval_alpha, .. } = self;
        gval.clear();
        gval.extend_from_slice(sf.grad(x));
        *gval_alpha = Some(alpha);
        dot(gval, pk)
    }
}

/// An accepted step.
#[derive(Debug, Clone)]
pub struct Step {
    pub alpha: f64,
    /// `f` at the new point.
    pub fval: f64,
    /// `f` at the old point, which the next search takes as its `old_old_fval`.
    pub old_fval: f64,
    /// `∇f` at the new point, when the search ended up computing it.
    pub gval: Option<Vec<f64>>,
}

/// Moré-Thuente first, bracket-and-zoom as the fallback, and an error if
/// neither finds a step. `extra` is an additional acceptance test, given
/// `(alpha, x_new, f_new, grad_new)`.
///
/// `amin`/`amax` bound the first search; `amax2` caps the second one, and is
/// separate because the two searches do not have to agree: the quasi-Newton
/// methods hand both an effectively unlimited range, while Newton-CG leaves
/// the fallback uncapped and keeps the tighter default on the first.
#[allow(clippy::too_many_arguments)]
pub fn line_search_wolfe12<F, G, C>(
    sf: &mut ScalarFunction<F, G>, xk: &[f64], pk: &[f64], gfk: &[f64],
    old_fval: f64, old_old_fval: Option<f64>,
    c1: f64, c2: f64, amin: f64, amax: f64, amax2: Option<f64>, extra: Option<&mut C>,
) -> Result<Step, LineSearchError>
where
    F: FnMut(&[f64]) -> f64,
    G: FnMut(&[f64], &mut Vec<f64>),
    C: FnMut(f64, &[f64], f64, &[f64]) -> bool,
{
    let derphi0: f64 = dot(gfk, pk);
    let mut extra: Option<&mut C> = extra;

    // 1. Moré-Thuente.
    {
        let mut p: LinePhi<'_, F, G> = LinePhi::new(sf, xk, pk, gfk);
        let (alpha, fval, phi0) =
            scalar_search_wolfe1(&mut p, old_fval, old_old_fval, derphi0, c1, c2, amax, amin, 1e-14);
        if let Some(alpha) = alpha {
            let accepted: bool = match extra.as_deref_mut() {
                Some(cond) => {
                    p.point(alpha);
                    let LinePhi { x, gval, .. } = &p;
                    cond(alpha, x, fval, gval)
                }
                None => true,
            };
            if accepted {
                return Ok(Step { alpha, fval, old_fval: phi0, gval: Some(p.gval) });
            }
        }
    }

    // 2. Bracket and zoom, with the same extra test threaded through.
    let mut p: LinePhi<'_, F, G> = LinePhi::new(sf, xk, pk, gfk);
    let (alpha, fval, phi0, derphi_star) = {
        let mut wrapped = extra.map(|cond| {
            move |p: &mut LinePhi<'_, F, G>, alpha: f64, phi: f64| {
                p.ensure_grad(alpha);
                p.point(alpha);
                let LinePhi { x, gval, .. } = &*p;
                cond(alpha, x, phi, gval)
            }
        });
        let condition: ExtraCondition<'_, LinePhi<'_, F, G>> = match wrapped.as_mut() {
            Some(c) => Some(c),
            None => None,
        };
        scalar_search_wolfe2(&mut p, old_fval, old_old_fval, derphi0, c1, c2, amax2, condition, 10)
    };

    match alpha {
        // A step with no verified derivative leaves the caller to recompute the
        // gradient, rather than trusting one the search never confirmed.
        Some(alpha) => Ok(Step {
            alpha,
            fval,
            old_fval: phi0,
            gval: derphi_star.map(|_| p.gval),
        }),
        None => Err(LineSearchError),
    }
}

//-----------------------------------------------------------------------------#
// ---- STEP-AT-A-TIME MORE-THUENTE SEARCH
//-----------------------------------------------------------------------------#
/// What the search wants next.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum StepOutcome {
    /// Evaluate `phi` and `phi'` at this step and call `next` again with them.
    Evaluate(f64),
    /// This step satisfies the Wolfe conditions, or is the best that rounding
    /// allows; either way the caller should accept it.
    Done(f64),
    /// The search cannot proceed - a non-descending direction, or a bad input.
    Failed,
}

/// `dcsrch` driven one evaluation at a time, for callers that need to do their
/// own bookkeeping between evaluations: L-BFGS-B caps how many evaluations a
/// single line search may spend, and has to rebuild `x` and the gradient at
/// each trial step to compute the directional derivative.
///
/// `scalar_search_wolfe1` is the same search with the loop already written; use
/// that unless the loop itself needs to be yours.
pub struct StepSearch {
    search: Dcsrch,
    started: bool,
}

impl StepSearch {
    /// Tolerances are the caller's: L-BFGS-B uses `ftol = 1e-3`, `gtol = 0.9`
    /// and `xtol = 0.1`, which are looser than the quasi-Newton defaults
    /// because it expects to take many cheap steps rather than a few careful
    /// ones.
    pub fn new(ftol: f64, gtol: f64, xtol: f64, stpmin: f64, stpmax: f64) -> Self {
        Self { search: Dcsrch::new(ftol, gtol, xtol, stpmin, stpmax), started: false }
    }

    /// Feed in the values at the step last returned - on the first call, the
    /// trial step together with `phi(0)` and `phi'(0)`.
    pub fn next(&mut self, stp: f64, phi: f64, derphi: f64) -> StepOutcome {
        let first: bool = !self.started;
        self.started = true;
        let (next, task) = self.search.iterate(stp, phi, derphi, Task::Fg, first);
        if !next.is_finite() {
            return StepOutcome::Failed;
        }
        match task {
            Task::Fg => StepOutcome::Evaluate(next),
            // A warning means no better step exists, so the caller keeps this
            // one: it still satisfies sufficient decrease.
            Task::Converged | Task::Warning => StepOutcome::Done(next),
            Task::Error => StepOutcome::Failed,
        }
    }
}
