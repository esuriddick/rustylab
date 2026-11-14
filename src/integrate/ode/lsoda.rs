//-----------------------------------------------------------------------------#
// ---- CRATES (RUST)
//-----------------------------------------------------------------------------#
use std::sync::Arc;
use crate::pyerr::PMFResult;
use crate::integrate::ode::common::{initial_step, min_step, Core, Jac, Tol, TOO_SMALL};
use crate::integrate::ode::dense::{Interp, Nordsieck};
use crate::integrate::ode::scalar::{rms, Lu, Mat, Scalar};
use crate::integrate::ode::system::System;

//-----------------------------------------------------------------------------#
// ---- ADAMS/BDF WITH AUTOMATIC METHOD SWITCHING
//-----------------------------------------------------------------------------#
// Petzold's LSODA scheme (1983) on the Nordsieck-form multistep methods
// Hindmarsh describes for LSODE (Radhakrishnan & Hindmarsh, 1993):
//
// * The solution is carried as the Nordsieck vector `z_j = h^j y^(j)/j!`,
//   `j = 0..q`. A step predicts `z ← P z` (`P` the Pascal matrix), solves
//   `y = y⁰ + l_0 (h f(t, y) - z_1⁰)` for the new value, and corrects
//   `z ← z⁰ + l·Δ`, `Δ = (y - y⁰)/l_0`. The vector `l` picks the method:
//   `l(x) = ∫_{-1}^x Π_{i=1}^{q-1}(u + i) du / (q-1)!` for Adams-Moulton of
//   order `q` (up to 12), `l(x) = Π_{i=1}^q (x + i) / (q! Σ 1/i)` for BDF of
//   order `q` (up to 5) - each being the correction polynomial that keeps the
//   method's interpolation conditions on the past steps.
// * Nonstiff (Adams), the corrector is iterated functionally, at least twice
//   (PECE); stiff (BDF), by Newton in `I - h l_0 J`, with `J` kept for up to
//   20 steps or until the iteration fails. At most three iterations; the
//   iteration has converged when its estimated remaining error is a small
//   fraction of what the error test allows.
// * The local error is `C/(C* - C)·(y - y⁰)` by Milne's device, `C` and `C*`
//   the corrector's and the predictor's error constants (for Adams the
//   Adams-Moulton and Adams-Bashforth constants of order `q`; for BDF
//   `-l_0/(q+1)` and 1), and must not exceed 1 in the error norm.
// * After `q + 1` steps of one size and order, the steps orders `q - 1`,
//   `q` and `q + 1` would allow are estimated - from `z_q`, from the error,
//   and from the change in the correction between the last two steps - and
//   the largest is taken, biased toward keeping the order.
// * Method switching: while Adams runs, the functional iteration's rate
//   estimates the problem's Lipschitz constant `L`, and the Adams step is
//   held to its stability limit on the negative real axis over `L`; when
//   BDF could take a step more than five times as large, the run switches to
//   it. While BDF runs, `L` is the weighted norm of `J`, and the run returns
//   to Adams once Adams could take a step at least as large. A switch is
//   considered only twenty steps after the last.
//
// All constants are derived from the multistep theory: the error constants
// from the Adams-Bashforth/Adams-Moulton integrals, and the stability limits
// as half the smaller of each Adams-Moulton formula's real stability
// interval and `1/l_0`, beyond which functional iteration diverges.

// RUST
//-----------------------------------------------------------------------------#
const ADAMS_MAX_ORDER: usize = 12;
const BDF_MAX_ORDER: usize = 5;
const MAXCOR: usize = 3;
/// Corrector failures in a row before the run gives up.
const MAX_CONV_FAILS: usize = 10;
/// Steps between Jacobian updates while BDF runs.
const JAC_AGE: usize = 20;
/// Steps after a switch before the next may be considered.
const SWITCH_AGE: usize = 20;
/// How much larger the BDF step must be to switch to it.
const SWITCH_RATIO: f64 = 5.0;
/// Half the real stability interval of Adams-Moulton of order `q` with
/// functional iteration, `min(interval, 1/l_0)`, for `q = 1..12`.
const ADAMS_STAB: [f64; ADAMS_MAX_ORDER + 1] = [
    0.0, 0.5, 1.0, 1.2, 4.0 / 3.0, 0.918, 0.592, 0.384, 0.246, 0.1545, 0.095, 0.057, 0.0335,
];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Meth {
    Adams,
    Bdf,
}

impl Meth {
    fn max_order(self) -> usize {
        match self {
            Meth::Adams => ADAMS_MAX_ORDER,
            Meth::Bdf => BDF_MAX_ORDER,
        }
    }
}

/// `Π (x + r_i)` as coefficients, constant term first.
fn poly_from_roots(shifts: impl Iterator<Item = f64>) -> Vec<f64> {
    let mut p: Vec<f64> = vec![1.0];
    for r in shifts {
        let mut next: Vec<f64> = vec![0.0; p.len() + 1];
        for (k, &c) in p.iter().enumerate() {
            next[k] += r * c;
            next[k + 1] += c;
        }
        p = next;
    }
    p
}

/// `∫_a^b p(x) dx`.
fn integral(p: &[f64], a: f64, b: f64) -> f64 {
    p.iter().enumerate().map(|(k, &c): (usize, &f64)| c * (b.powi(k as i32 + 1) - a.powi(k as i32 + 1)) / (k as f64 + 1.0)).sum()
}

fn factorial(k: usize) -> f64 {
    (1..=k).map(|i: usize| i as f64).product()
}

/// One method's coefficients at one order.
#[derive(Debug, Clone)]
struct Coeffs {
    /// The correction vector, `l_1 = 1`.
    l: Vec<f64>,
    /// `|C|`, the corrector's error constant.
    c: f64,
    /// `C* - C`: the correction `y - y⁰` per `h^(q+1) y^(q+1)`.
    gap: f64,
}

impl Coeffs {
    fn new(meth: Meth, q: usize) -> Self {
        match meth {
            Meth::Adams => {
                // Λ(x) = Π_{i=1}^{q-1} (x + i); l(x) = ∫_{-1}^x Λ / (q-1)!
                let lam: Vec<f64> = poly_from_roots((1..q).map(|i: usize| i as f64));
                let norm: f64 = factorial(q - 1);
                let mut l: Vec<f64> = vec![0.0; q + 1];
                l[0] = -integral(&lam, 0.0, -1.0) / norm;
                for (k, &a) in lam.iter().enumerate() {
                    l[k + 1] = a / (k as f64 + 1.0) / norm;
                }
                // The Adams-Bashforth and Adams-Moulton error constants of
                // order q: (-1)^q ∫ binom(-s, q) ds over [0, 1] and [-1, 0]
                // binom(-s, q) = (-1)^q s(s+1)...(s+q-1)/q!, so the signs
                // cancel: both are integrals of s(s+1)...(s+q-1)/q!
                let b: Vec<f64> = poly_from_roots((0..q).map(|i: usize| i as f64));
                let star: f64 = integral(&b, 0.0, 1.0) / factorial(q);
                let moulton: f64 = integral(&b, -1.0, 0.0) / factorial(q);
                Self { l, c: moulton.abs(), gap: star - moulton }
            }
            Meth::Bdf => {
                let p: Vec<f64> = poly_from_roots((1..=q).map(|i: usize| i as f64));
                let lead: f64 = p[1];
                let l: Vec<f64> = p.iter().map(|c: &f64| c / lead).collect();
                let c: f64 = l[0] / (q as f64 + 1.0);
                Self { l, c, gap: 1.0 + c }
            }
        }
    }

    /// The local error per unit of correction.
    fn err_const(&self) -> f64 {
        self.c / self.gap
    }
}

/// LSODA's state.
pub struct Lsoda<S> {
    t: f64,
    y: Vec<S>,
    t_bound: f64,
    direction: f64,
    tol: Tol,
    max_step: f64,
    min_step: f64,
    /// The signed step size `z` is scaled to.
    h: f64,
    z: Vec<Vec<S>>,
    meth: Meth,
    coeffs: Vec<Coeffs>,
    /// Steps left before the next order/step selection.
    ialth: usize,
    /// The correction of the step before the selection, for the order-raise
    /// estimate.
    acor_prev: Option<Vec<S>>,
    /// The largest step growth allowed at the next selection.
    rh_max: f64,
    crate_: f64,
    /// The Lipschitz estimate the switching test uses.
    lipschitz: f64,
    since_switch: usize,
    jac: Jac<S>,
    j: Option<Mat<S>>,
    jac_age: usize,
    jac_current: bool,
    /// `I - c·J` factored, with its `c`.
    lu: Option<(f64, Lu<S>)>,
    nlu: usize,
    last: Option<Arc<Nordsieck<S>>>,
}

impl<S: Scalar> Lsoda<S> {
    #[allow(clippy::too_many_arguments)]
    pub fn boxed(
        sys: &mut dyn System<S>, t0: f64, y0: Vec<S>, t_bound: f64, tol: Tol, max_step: f64, min_step: f64,
        first: Option<f64>, jac: Jac<S>,
    ) -> PMFResult<Box<dyn Core<S>>> {
        let direction: f64 = if t_bound >= t0 { 1.0 } else { -1.0 };
        let f0: Vec<S> = sys.rhs(t0, &y0)?;
        let span: f64 = (t_bound - t0).abs();
        let h_abs: f64 = match first {
            Some(h) => h,
            None => initial_step(sys, t0, &y0, &f0, t_bound, direction, 1, &tol)?,
        }
        .min(max_step)
        .max(min_step)
        .min(span.max(f64::MIN_POSITIVE));
        let h: f64 = direction * h_abs;
        let z: Vec<Vec<S>> = vec![y0.clone(), f0.iter().map(|v: &S| v.scale(h)).collect()];
        let coeffs: Vec<Coeffs> = (0..=ADAMS_MAX_ORDER).map(|q: usize| Coeffs::new(Meth::Adams, q.max(1))).collect();
        Ok(Box::new(Self {
            t: t0, y: y0, t_bound, direction, tol, max_step, min_step, h, z, meth: Meth::Adams, coeffs, ialth: 2,
            acor_prev: None, rh_max: 1e4, crate_: 0.7, lipschitz: 0.0, since_switch: 0, jac, j: None, jac_age: 0,
            jac_current: false, lu: None, nlu: 0, last: None,
        }))
    }

    fn q(&self) -> usize {
        self.z.len() - 1
    }

    fn set_method(&mut self, meth: Meth) {
        self.meth = meth;
        self.coeffs = (0..=meth.max_order()).map(|q: usize| Coeffs::new(meth, q.max(1))).collect();
    }

    /// Rescale `z` to the step `rh·h`.
    fn rescale(&mut self, rh: f64) {
        let mut r: f64 = 1.0;
        for zj in self.z.iter_mut().skip(1) {
            r *= rh;
            for v in zj.iter_mut() {
                *v = v.scale(r);
            }
        }
        self.h *= rh;
    }

    /// The weighted norm of `J`, an upper bound on `|λ|`.
    fn jac_norm(&self, ewt: &[f64]) -> f64 {
        let Some(j) = &self.j else {
            return 0.0;
        };
        (0..j.n)
            .map(|i: usize| (0..j.n).map(|k: usize| j.get(i, k).abs() * ewt[k]).sum::<f64>() / ewt[i])
            .fold(0.0, f64::max)
    }

    /// The step factor for an error `dsm` of a method of order `k`, with the
    /// bias `bias`.
    fn rh_for(dsm: f64, k: usize, bias: f64) -> f64 {
        1.0 / (bias * dsm.powf(1.0 / (k as f64 + 1.0)) + bias * 1e-6)
    }

    /// The corrector from `z` (already predicted): converged, `y`, the
    /// correction `y - y⁰`, and whether the failure warrants a new Jacobian.
    fn correct(&mut self, sys: &mut dyn System<S>, t_new: f64, ewt: &[f64]) -> PMFResult<Option<(Vec<S>, Vec<S>)>> {
        let q: usize = self.q();
        let n: usize = self.y.len();
        let l0: f64 = self.coeffs[q].l[0];
        let ec: f64 = self.coeffs[q].err_const();
        let conit: f64 = 0.5 / (q as f64 + 2.0);
        let y0: Vec<S> = self.z[0].clone();
        let z1: Vec<S> = self.z[1].clone();
        let h: f64 = self.h;
        let mut y: Vec<S> = y0.clone();
        let mut del_prev: f64 = 0.0;
        // Adams always corrects twice (PECE): the second evaluation makes the
        // corrector's error much smaller than the first alone would, and its
        // rate gives the Lipschitz estimate the switching test needs
        let min_iter: usize = if self.meth == Meth::Adams { 2 } else { 1 };
        let mut lip: f64 = 0.0;
        if self.meth == Meth::Bdf {
            let c: f64 = h * l0;
            if self.lu.as_ref().is_none_or(|(lc, _)| *lc != c) {
                let j: &Mat<S> = self.j.as_ref().expect("a Jacobian");
                self.lu = Some((c, Lu::new(j.shifted(S::ONE, c))));
                self.nlu += 1;
            }
        }
        for m in 0..MAXCOR {
            let f: Vec<S> = sys.rhs(t_new, &y)?;
            if f.iter().any(|v: &S| !v.finite()) {
                return Ok(None);
            }
            let step: Vec<S> = match self.meth {
                Meth::Adams => (0..n).map(|i: usize| y0[i] + (f[i].scale(h) - z1[i]).scale(l0) - y[i]).collect(),
                Meth::Bdf => {
                    let mut r: Vec<S> = (0..n).map(|i: usize| (f[i].scale(h) - z1[i]).scale(l0) - (y[i] - y0[i])).collect();
                    self.lu.as_ref().expect("factored").1.solve(&mut r);
                    r
                }
            };
            let del: f64 = rms(&step, ewt);
            for i in 0..n {
                y[i] = y[i] + step[i];
            }
            if !del.is_finite() {
                return Ok(None);
            }
            if m > 0 {
                let rate: f64 = del / del_prev;
                self.crate_ = (0.2 * self.crate_).max(rate);
                if self.meth == Meth::Adams && rate.is_finite() && h != 0.0 {
                    lip = lip.max(rate / (h.abs() * l0));
                    self.lipschitz = lip;
                }
            }
            // The iteration's remaining error, as a share of what the error
            // test allows
            let dcon: f64 = del * (1.5 * self.crate_).min(1.0) * ec / conit;
            if (dcon <= 1.0 || del == 0.0) && m + 1 >= min_iter {
                let acor: Vec<S> = (0..n).map(|i: usize| y[i] - y0[i]).collect();
                return Ok(Some((y, acor)));
            }
            if m > 0 && del > 2.0 * del_prev {
                return Ok(None);
            }
            del_prev = del;
        }
        Ok(None)
    }
}

impl<S: Scalar> Core<S> for Lsoda<S> {
    fn t(&self) -> f64 {
        self.t
    }

    fn y(&self) -> &[S] {
        &self.y
    }

    fn h_abs(&self) -> f64 {
        self.h.abs()
    }

    fn nlu(&self) -> usize {
        self.nlu
    }

    fn step(&mut self, sys: &mut dyn System<S>) -> PMFResult<Result<(), String>> {
        let t: f64 = self.t;
        let smallest: f64 = min_step(t, self.direction).max(self.min_step);
        let ewt: Vec<f64> = self.tol.scale(&self.y);
        let mut conv_fails: usize = 0;
        let mut err_fails: usize = 0;
        // Hold the step to `max_step` and to the end of the interval
        if self.h.abs() > self.max_step {
            self.rescale(self.max_step / self.h.abs());
            self.ialth = self.q() + 1;
            self.acor_prev = None;
        }
        let remaining: f64 = self.t_bound - t;
        let (t_new, y_new, acor) = loop {
            // Never past the end; the last step may be shorter than any other
            if self.direction * (self.h - remaining) > 0.0 {
                self.rescale(remaining / self.h);
                // `h·(remaining/h)` misses `remaining` by an ulp about one
                // time in ten, and the step would then end an ulp short of
                // `t_bound` (leaving a step too small to take) or past it
                self.h = remaining;
                self.ialth = self.q() + 1;
                self.acor_prev = None;
            }
            let last: bool = self.h == remaining;
            if self.h.abs() < smallest && !last {
                return Ok(Err(TOO_SMALL.into()));
            }
            let t_new: f64 = if last { self.t_bound } else { t + self.h };
            // A Jacobian for BDF, when there is none or it is old
            if self.meth == Meth::Bdf && (self.j.is_none() || self.jac_age >= JAC_AGE) && !self.jac_current {
                let y_now: Vec<S> = self.y.clone();
                // LSODA factors dense matrices: a sparse Jacobian is expanded
                self.j = Some(self.jac.eval(sys, t, &y_now, None, &self.tol.atol)?.into_dense());
                self.jac_current = true;
                self.jac_age = 0;
                self.lu = None;
                self.crate_ = 0.7;
            }
            let saved: Vec<Vec<S>> = self.z.clone();
            // Predict
            let q: usize = self.q();
            for k in 0..q {
                for j in (k..q).rev() {
                    let (lo, hi) = self.z.split_at_mut(j + 1);
                    for (a, b) in lo[j].iter_mut().zip(&hi[0]) {
                        *a = *a + *b;
                    }
                }
            }
            let corrected = self.correct(sys, t_new, &ewt)?;
            let Some((y_new, acor)) = corrected else {
                self.z = saved;
                conv_fails += 1;
                if conv_fails >= MAX_CONV_FAILS {
                    return Ok(Err("The corrector failed to converge repeatedly.".into()));
                }
                if self.meth == Meth::Bdf && !self.jac_current {
                    self.j = None;
                    continue;
                }
                self.rescale(0.25);
                self.ialth = self.q() + 1;
                self.rh_max = 1.0;
                continue;
            };
            let q: usize = self.q();
            let dsm: f64 = self.coeffs[q].err_const() * rms(&acor, &ewt);
            if dsm <= 1.0 {
                break (t_new, y_new, acor);
            }
            // Error test failed: restore, and shrink the step (and maybe the order)
            self.z = saved;
            err_fails += 1;
            self.rh_max = 1.0;
            if err_fails >= 3 {
                // Start over at order 1 from a fresh derivative
                let f: Vec<S> = sys.rhs(t, &self.y.clone())?;
                self.z.truncate(2);
                self.z[1] = f.iter().map(|v: &S| v.scale(self.h)).collect();
                self.rescale(0.1);
                self.ialth = 2;
                self.acor_prev = None;
                continue;
            }
            let rhsm: f64 = Self::rh_for(dsm, q, 1.2);
            let rhdn: f64 = if q > 1 {
                let c: f64 = self.coeffs[q - 1].c;
                Self::rh_for(c * factorial(q) * rms(&self.z[q], &ewt), q - 1, 1.3)
            } else {
                0.0
            };
            let rh: f64 = if rhdn > rhsm {
                self.z.pop();
                rhdn
            } else {
                rhsm
            };
            self.rescale(rh.clamp(0.1, 0.9));
            self.ialth = self.q() + 1;
            self.acor_prev = None;
        };

        // Accepted: correct the history
        let q: usize = self.q();
        let l0: f64 = self.coeffs[q].l[0];
        for (j, zj) in self.z.iter_mut().enumerate() {
            let lj: f64 = self.coeffs[q].l[j];
            for (v, a) in zj.iter_mut().zip(&acor) {
                *v = *v + a.scale(lj / l0);
            }
        }
        self.z[0] = y_new.clone();
        self.t = t_new;
        self.y = y_new;
        self.last = Some(Arc::new(Nordsieck { t: t_new, h: self.h, z: self.z.clone() }));
        self.jac_current = false;
        self.jac_age += 1;
        self.since_switch += 1;

        self.ialth = self.ialth.saturating_sub(1);
        if self.ialth == 1 {
            self.acor_prev = Some(acor);
            return Ok(Ok(()));
        }
        if self.ialth > 1 {
            return Ok(Ok(()));
        }

        // Order and step selection
        let ewt: Vec<f64> = self.tol.scale(&self.y);
        let cq: Coeffs = self.coeffs[q].clone();
        let dsm: f64 = cq.err_const() * rms(&acor, &ewt);
        let rhsm: f64 = Self::rh_for(dsm, q, 1.2);
        let rhdn: f64 = if q > 1 {
            Self::rh_for(self.coeffs[q - 1].c * factorial(q) * rms(&self.z[q], &ewt), q - 1, 1.3)
        } else {
            0.0
        };
        let rhup: f64 = match &self.acor_prev {
            Some(prev) if q < self.meth.max_order() => {
                let diff: Vec<S> = acor.iter().zip(prev).map(|(a, b): (&S, &S)| *a - *b).collect();
                Self::rh_for(self.coeffs[q + 1].c * rms(&diff, &ewt) / cq.gap, q + 1, 1.4)
            }
            _ => 0.0,
        };
        let (mut rh, mut new_q): (f64, usize) = if rhsm >= rhdn && rhsm >= rhup {
            (rhsm, q)
        } else if rhdn >= rhup {
            (rhdn, q - 1)
        } else {
            (rhup, q + 1)
        };

        // Method switching
        if self.since_switch >= SWITCH_AGE {
            // The other family's step, from the same derivative estimate
            let hy: f64 = rms(&acor, &ewt) / cq.gap;
            match self.meth {
                Meth::Adams => {
                    let qb: usize = q.min(BDF_MAX_ORDER);
                    let cb: Coeffs = Coeffs::new(Meth::Bdf, qb);
                    let dsm_b: f64 = if qb == q { cb.c * hy } else { cb.c * factorial(qb + 1) * rms(&self.z[qb + 1], &ewt) };
                    let rh_b: f64 = Self::rh_for(dsm_b, qb, 1.2);
                    let stab: f64 = if self.lipschitz > 0.0 {
                        ADAMS_STAB[new_q] / (self.lipschitz * self.h.abs())
                    } else {
                        f64::INFINITY
                    };
                    let rh_a: f64 = rh.min(stab);
                    if rh_b > SWITCH_RATIO * rh_a {
                        self.z.truncate(qb + 1);
                        self.set_method(Meth::Bdf);
                        self.j = None;
                        self.lu = None;
                        self.since_switch = 0;
                        rh = rh_b;
                        new_q = qb;
                    }
                }
                Meth::Bdf => {
                    let ca: Coeffs = Coeffs::new(Meth::Adams, q);
                    let rh_a: f64 = Self::rh_for(ca.c * hy, q, 1.2);
                    let lip: f64 = self.jac_norm(&ewt);
                    let stab: f64 = if lip > 0.0 { ADAMS_STAB[q] / (lip * self.h.abs()) } else { f64::INFINITY };
                    let rh_a: f64 = rh_a.min(stab);
                    if rh_a >= rh {
                        self.set_method(Meth::Adams);
                        self.since_switch = 0;
                        self.lipschitz = 0.0;
                        self.crate_ = 0.7;
                        rh = rh_a;
                        new_q = q;
                    }
                }
            }
        } else if self.meth == Meth::Adams && self.lipschitz > 0.0 {
            // Adams steps stay within their stability limit
            rh = rh.min((ADAMS_STAB[new_q] / (self.lipschitz * self.h.abs())).max(0.1));
        }

        if new_q == q && rh < 1.1 {
            self.ialth = 3;
            self.rh_max = 10.0;
            return Ok(Ok(()));
        }
        // Raise the order with a new column estimated from the correction
        if new_q > q {
            let scale: f64 = 1.0 / (cq.gap * factorial(q + 1));
            self.z.push(acor.iter().map(|a: &S| a.scale(scale)).collect());
        } else if new_q < q {
            self.z.truncate(new_q + 1);
        }
        let rh: f64 = rh.min(self.rh_max).min(self.max_step / self.h.abs());
        self.rescale(rh);
        self.ialth = new_q + 1;
        self.rh_max = 10.0;
        self.acor_prev = None;
        self.lu = None;
        Ok(Ok(()))
    }

    fn dense(&mut self, _sys: &mut dyn System<S>) -> PMFResult<Arc<dyn Interp<S>>> {
        let last: Arc<Nordsieck<S>> = self.last.clone().expect("a step was taken");
        Ok(last)
    }
}
