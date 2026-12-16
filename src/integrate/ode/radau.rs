// The coefficients keep every digit they were published or derived with, so
// they can be checked against their sources; the compiler rounds them.
#![allow(clippy::excessive_precision)]

//-----------------------------------------------------------------------------#
// ---- CRATES (RUST)
//-----------------------------------------------------------------------------#
use std::sync::Arc;
use crate::constants::{ODE_FACTOR_PAR_MIN_NNZ, ODE_SOLVE_PAR_MIN_NNZ};
use crate::pyerr::PMFResult;
use crate::integrate::ode::common::{initial_step, min_step, Core, Jac, Tol, MAX_FACTOR, MIN_FACTOR, TOO_SMALL};
use crate::integrate::ode::dense::{Interp, Poly};
use crate::integrate::ode::scalar::{rms, rms_many, Scalar};
use crate::integrate::ode::sparse::{Factor, JacMat};
use crate::integrate::ode::system::System;
use crate::utils::{in_pool, Complex64};

//-----------------------------------------------------------------------------#
// ---- RADAU IIA OF ORDER 5
//-----------------------------------------------------------------------------#
// The three-stage collocation method at the Radau points, implemented as
// Hairer & Wanner describe in *Solving ODEs II*, Sec. IV.8:
//
// * the stage increments `Z` solve `Z = h (A ⊗ I) F(Z)` by simplified Newton;
//   with `A⁻¹ = T Λ T⁻¹`, `Λ` holding the real eigenvalue `γ` and the pair
//   `α ± iβ`, the iteration decouples into one real system in `γ/h·I - J`
//   and one complex system in `(α + iβ)/h·I - J` (two, conjugate to each
//   other, for a complex problem);
// * convergence is measured on the increments of `Z` in the error norm, so
//   it does not depend on how `T`'s eigenvectors are scaled; the iteration
//   is abandoned as soon as its rate predicts it cannot meet the tolerance
//   within the allowed iterations;
// * the error estimate is the embedded order-3 formula through `f(t, y)`,
//   filtered through `(I - hγ₀J)⁻¹`, `γ₀ = 1/γ`; on a first or rejected step
//   it is filtered once more through `f(t, y + err)`, which tames it for
//   very stiff components;
// * the step-size controller is Gustafsson's predictive one, and a step
//   whose size would change by less than 20 % keeps it, so the LU factors
//   can be reused; the Jacobian is recomputed only when Newton converged
//   slowly;
// * the dense output is the collocation polynomial, which also gives the
//   next step's starting values.
//
// Constants derived in 40-digit arithmetic from the collocation conditions.

// RUST
//-----------------------------------------------------------------------------#
const C: [f64; 3] = [0.15505102572168219018, 0.64494897427831780982, 1.0];
const GAMMA: f64 = 3.6378342527444957322;
const ALPHA: f64 = 2.6810828736277521339;
const BETA: f64 = 3.0504301992474105694;
const T: [[f64; 3]; 3] = [
    [9.4438762488975241487e-2, -1.4125529502095420843e-1, -3.0029194105147424492e-2],
    [2.5021312296533331138e-1, 2.04129352293799932e-1, 3.829421127572619378e-1],
    [1.0, 1.0, 0.0],
];
const TI: [[f64; 3]; 3] = [
    [4.1787185915519047273, 3.2768282076106238708e-1, 5.2337644549944954804e-1],
    [-4.1787185915519047273, -3.2768282076106238708e-1, 4.7662355450055045196e-1],
    [-5.0287263494578687595e-1, 2.5719269498556054292, -5.9603920482822492497e-1],
];
/// The error estimate's weights on `Z`: `(b̂ - b) A⁻¹`.
const E: [f64; 3] = [-2.7623054547485993983, 3.7993559825272887787e-1, -9.1629609865225789249e-2];
/// The collocation polynomial's coefficients, `q_k = Σ_i P[k][i] Z_i`.
const P: [[f64; 3]; 3] = [
    [1.0048809399827415562e+1, -1.3821427331607488958, 1.0 / 3.0],
    [-2.5629591447076639387e+1, 1.0296258113743306053e+1, -8.0 / 3.0],
    [1.5580782047249223824e+1, -8.9141153805825571577, 10.0 / 3.0],
];
const NEWTON_MAXITER: usize = 6;

/// `Σ_i m[k][i] x_i` for `k = 0..3`.
fn mix<S: Scalar>(m: &[[f64; 3]; 3], x: &[Vec<S>; 3]) -> [Vec<S>; 3] {
    std::array::from_fn(|k: usize| {
        (0..x[0].len()).map(|j: usize| (0..3).fold(S::ZERO, |acc: S, i: usize| acc + x[i][j].scale(m[k][i]))).collect()
    })
}

/// The factorizations of the complex block: one for a real problem, whose
/// second block is the conjugate of the first, two for a complex one.
enum ComplexLu {
    Real(Factor<Complex64>),
    Complex(Factor<Complex64>, Factor<Complex64>),
}

impl ComplexLu {
    /// The block `[[α, -β], [β, α]]/h - J` solved for `(r2, r3)`; with `par`,
    /// a complex problem's two solves run side by side (already in the pool).
    fn solve<S: Scalar>(&self, r2: &[S], r3: &[S], par: bool) -> (Vec<S>, Vec<S>) {
        let i: Complex64 = Complex64::new(0.0, 1.0);
        match self {
            ComplexLu::Real(lu) => {
                let mut u: Vec<Complex64> = r2.iter().zip(r3).map(|(a, b): (&S, &S)| Complex64::new(a.to_c().re, b.to_c().re)).collect();
                lu.solve(&mut u);
                (u.iter().map(|z: &Complex64| S::re(z.re)).collect(), u.iter().map(|z: &Complex64| S::re(z.im)).collect())
            }
            ComplexLu::Complex(plus, minus) => {
                let mut up: Vec<Complex64> = r2.iter().zip(r3).map(|(a, b): (&S, &S)| a.to_c() + i * b.to_c()).collect();
                let mut um: Vec<Complex64> = r2.iter().zip(r3).map(|(a, b): (&S, &S)| a.to_c() - i * b.to_c()).collect();
                if par {
                    rayon::join(|| plus.solve(&mut up), || minus.solve(&mut um));
                } else {
                    plus.solve(&mut up);
                    minus.solve(&mut um);
                }
                let half: Complex64 = Complex64::new(0.5, 0.0);
                let w2: Vec<S> = up.iter().zip(&um).map(|(p, m): (&Complex64, &Complex64)| S::from_c((*p + *m) * half)).collect();
                // (u+ - u-)/(2i) = -i (u+ - u-)/2
                let w3: Vec<S> = up.iter().zip(&um).map(|(p, m): (&Complex64, &Complex64)| S::from_c((*p - *m) * Complex64::new(0.0, -0.5))).collect();
                (w2, w3)
            }
        }
    }
}

/// Radau IIA's state.
pub struct Radau<S> {
    t: f64,
    y: Vec<S>,
    f: Vec<S>,
    t_bound: f64,
    direction: f64,
    tol: Tol,
    max_step: f64,
    h_abs: f64,
    /// The previous accepted step and its error norm, for the predictive
    /// controller.
    h_abs_old: Option<f64>,
    err_old: Option<f64>,
    newton_tol: f64,
    jac: Jac<S>,
    j: JacMat<S>,
    current_jac: bool,
    /// The factorizations, and the step size they were made for.
    lu: Option<(f64, Factor<S>, ComplexLu)>,
    nlu: usize,
    /// The last step's collocation polynomial.
    sol: Option<Arc<Poly<S>>>,
    /// Whether a step has been accepted yet.
    started: bool,
}

impl<S: Scalar> Radau<S> {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        sys: &mut dyn System<S>, t0: f64, y0: Vec<S>, t_bound: f64, tol: Tol, max_step: f64, first: Option<f64>,
        mut jac: Jac<S>,
    ) -> PMFResult<Self> {
        let direction: f64 = if t_bound >= t0 { 1.0 } else { -1.0 };
        let f0: Vec<S> = sys.rhs(t0, &y0)?;
        let h_abs: f64 = match first {
            Some(h) => h,
            None => initial_step(sys, t0, &y0, &f0, t_bound, direction, 3, &tol)?,
        };
        let rtol: f64 = tol.rtol_min();
        let newton_tol: f64 = (10.0 * f64::EPSILON / rtol).max(0.03f64.min(rtol.sqrt()));
        let j: JacMat<S> = jac.eval(sys, t0, &y0, Some(&f0), &tol.atol)?;
        Ok(Self {
            t: t0, y: y0, f: f0, t_bound, direction, tol, max_step, h_abs, h_abs_old: None, err_old: None,
            newton_tol, jac, j, current_jac: true, lu: None, nlu: 0, sol: None, started: false,
        })
    }

    /// Factors the real and complex iteration matrices for step `h`. They are
    /// independent: a large Jacobian has them made side by side on the crate
    /// pool, each exactly as it would be alone.
    fn factor(&mut self, h: f64) {
        let j: &JacMat<S> = &self.j;
        let real = || -> Factor<S> { Factor::new(j.shifted(S::re(GAMMA / h), 1.0)) };
        let plus = || -> Factor<Complex64> { Factor::new(j.shifted(Complex64::new(ALPHA / h, BETA / h), 1.0)) };
        let minus = || -> Factor<Complex64> { Factor::new(j.shifted(Complex64::new(ALPHA / h, -BETA / h), 1.0)) };
        let par: bool = j.stored() >= ODE_FACTOR_PAR_MIN_NNZ;
        let (real, cplx): (Factor<S>, ComplexLu) = if S::COMPLEX {
            let (r, (p, m)) = if par {
                in_pool(|| rayon::join(real, || rayon::join(plus, minus)))
            } else {
                (real(), (plus(), minus()))
            };
            self.nlu += 3;
            (r, ComplexLu::Complex(p, m))
        } else {
            let (r, p) = if par { in_pool(|| rayon::join(real, plus)) } else { (real(), plus()) };
            self.nlu += 2;
            (r, ComplexLu::Real(p))
        };
        self.lu = Some((h, real, cplx));
    }

    /// Simplified Newton on the collocation system from the starting values
    /// `z`: whether it converged, the iterations, `Z`, and the last rate.
    #[allow(clippy::type_complexity)]
    fn newton(
        &self, sys: &mut dyn System<S>, h: f64, mut z: [Vec<S>; 3], scale: &[f64],
    ) -> PMFResult<(bool, usize, [Vec<S>; 3], Option<f64>)> {
        let (_, real, cplx) = self.lu.as_ref().expect("factored");
        let n: usize = self.y.len();
        let mut w: [Vec<S>; 3] = mix(&TI, &z);
        let mut norm_old: Option<f64> = None;
        let mut rate: Option<f64> = None;
        let scale3: Vec<f64> = scale.to_vec();
        let par: bool = self.j.stored() >= ODE_SOLVE_PAR_MIN_NNZ;
        for k in 0..NEWTON_MAXITER {
            let mut f: [Vec<S>; 3] = [vec![], vec![], vec![]];
            for i in 0..3 {
                let yi: Vec<S> = (0..n).map(|j: usize| self.y[j] + z[i][j]).collect();
                f[i] = sys.rhs(self.t + C[i] * h, &yi)?;
            }
            if f.iter().any(|fi: &Vec<S>| fi.iter().any(|v: &S| !v.finite())) {
                return Ok((false, k + 1, z, rate));
            }
            let tf: [Vec<S>; 3] = mix(&TI, &f);
            let r1: Vec<S> = (0..n).map(|j: usize| tf[0][j] - w[0][j].scale(GAMMA / h)).collect();
            let r2: Vec<S> = (0..n).map(|j: usize| tf[1][j] - (w[1][j].scale(ALPHA) - w[2][j].scale(BETA)).scale(1.0 / h)).collect();
            let r3: Vec<S> = (0..n).map(|j: usize| tf[2][j] - (w[1][j].scale(BETA) + w[2][j].scale(ALPHA)).scale(1.0 / h)).collect();
            let mut dw0: Vec<S> = r1;
            // The real and complex solves are independent; each is the same
            // run side by side as one after the other
            let (dw1, dw2): (Vec<S>, Vec<S>) = if par {
                in_pool(|| rayon::join(|| real.solve(&mut dw0), || cplx.solve(&r2, &r3, true)).1)
            } else {
                real.solve(&mut dw0);
                cplx.solve(&r2, &r3, false)
            };
            let dw: [Vec<S>; 3] = [dw0, dw1, dw2];
            let dz: [Vec<S>; 3] = mix(&T, &dw);
            let norm: f64 = rms_many(&dz, &scale3);
            if let Some(old) = norm_old {
                rate = Some(norm / old);
            }
            if let Some(r) = rate
                && (r >= 1.0 || r.powi((NEWTON_MAXITER - k) as i32) / (1.0 - r) * norm > self.newton_tol)
            {
                return Ok((false, k + 1, z, rate));
            }
            if !norm.is_finite() {
                return Ok((false, k + 1, z, rate));
            }
            for i in 0..3 {
                for j in 0..n {
                    w[i][j] = w[i][j] + dw[i][j];
                }
            }
            z = mix(&T, &w);
            if norm == 0.0 || rate.is_some_and(|r: f64| r / (1.0 - r) * norm < self.newton_tol) {
                return Ok((true, k + 1, z, rate));
            }
            norm_old = Some(norm);
        }
        Ok((false, NEWTON_MAXITER, z, rate))
    }

    /// The filtered error estimate, `(γ/h·I - J)⁻¹ (f + γ/h Σ e_i Z_i)`.
    fn error(&self, h: f64, f: &[S], z: &[Vec<S>; 3]) -> Vec<S> {
        let (_, real, _) = self.lu.as_ref().expect("factored");
        let mut e: Vec<S> = (0..f.len())
            .map(|j: usize| f[j] + (z[0][j].scale(E[0]) + z[1][j].scale(E[1]) + z[2][j].scale(E[2])).scale(GAMMA / h))
            .collect();
        real.solve(&mut e);
        e
    }
}

/// Gustafsson's predictive step factor (before the safety factor).
fn predict(h_abs: f64, h_abs_old: Option<f64>, err: f64, err_old: Option<f64>) -> f64 {
    if err == 0.0 {
        return MAX_FACTOR;
    }
    let multiplier: f64 = match (h_abs_old, err_old) {
        (Some(ho), Some(eo)) => h_abs / ho * (eo / err).powf(0.25),
        _ => 1.0,
    };
    multiplier.min(1.0) * err.powf(-0.25)
}

impl<S: Scalar> Core<S> for Radau<S> {
    fn t(&self) -> f64 {
        self.t
    }

    fn y(&self) -> &[S] {
        &self.y
    }

    fn h_abs(&self) -> f64 {
        self.h_abs
    }

    fn nlu(&self) -> usize {
        self.nlu
    }

    fn step(&mut self, sys: &mut dyn System<S>) -> PMFResult<Result<(), String>> {
        let t: f64 = self.t;
        let n: usize = self.y.len();
        let smallest: f64 = min_step(t, self.direction);
        let mut h_abs: f64 = self.h_abs;
        if h_abs > self.max_step {
            h_abs = self.max_step;
            self.h_abs_old = None;
            self.err_old = None;
        } else if h_abs < smallest {
            h_abs = smallest;
            self.h_abs_old = None;
            self.err_old = None;
        }
        let mut rejected: bool = false;
        let (t_new, h, y_new, z, err, n_iter, rate) = loop {
            if h_abs < smallest {
                return Ok(Err(TOO_SMALL.into()));
            }
            let mut t_new: f64 = t + self.direction * h_abs;
            if self.direction * (t_new - self.t_bound) > 0.0 {
                t_new = self.t_bound;
            }
            let h: f64 = t_new - t;
            h_abs = h.abs();
            let z0: [Vec<S>; 3] = match &self.sol {
                None => [vec![S::ZERO; n], vec![S::ZERO; n], vec![S::ZERO; n]],
                Some(sol) => std::array::from_fn(|i: usize| {
                    let mut v: Vec<S> = vec![S::ZERO; n];
                    sol.eval(t + C[i] * h, &mut v);
                    (0..n).map(|j: usize| v[j] - self.y[j]).collect()
                }),
            };
            let scale: Vec<f64> = self.tol.scale(&self.y);
            let (converged, n_iter, z, rate) = loop {
                if self.lu.as_ref().is_none_or(|(hl, _, _)| *hl != h) {
                    self.factor(h);
                }
                let (converged, n_iter, z, rate) = self.newton(sys, h, z0.clone(), &scale)?;
                if converged || self.current_jac {
                    break (converged, n_iter, z, rate);
                }
                let f: Vec<S> = self.f.clone();
                self.j = self.jac.eval(sys, t, &self.y.clone(), Some(&f), &self.tol.atol)?;
                self.current_jac = true;
                self.lu = None;
            };
            if !converged {
                h_abs *= 0.5;
                self.lu = None;
                rejected = true;
                continue;
            }
            let y_new: Vec<S> = (0..n).map(|j: usize| self.y[j] + z[2][j]).collect();
            let scale: Vec<f64> = self.tol.scale2(&self.y, &y_new);
            let mut e: Vec<S> = self.error(h, &self.f, &z);
            let mut err: f64 = rms(&e, &scale);
            if err > 1.0 && (rejected || !self.started) {
                let ye: Vec<S> = (0..n).map(|j: usize| self.y[j] + e[j]).collect();
                let fe: Vec<S> = sys.rhs(t, &ye)?;
                e = self.error(h, &fe, &z);
                err = rms(&e, &scale);
            }
            if err > 1.0 || err.is_nan() {
                let safety: f64 = 0.9 * (2 * NEWTON_MAXITER + 1) as f64 / (2 * NEWTON_MAXITER + n_iter) as f64;
                let factor: f64 = predict(h_abs, self.h_abs_old, err, self.err_old);
                h_abs *= if factor.is_nan() { MIN_FACTOR } else { MIN_FACTOR.max(safety * factor) };
                self.lu = None;
                rejected = true;
                continue;
            }
            break (t_new, h, y_new, z, err, n_iter, rate);
        };

        // Accepted
        let recompute_jac: bool = !self.jac.is_constant() && n_iter > 2 && rate.is_some_and(|r: f64| r > 1e-3);
        let safety: f64 = 0.9 * (2 * NEWTON_MAXITER + 1) as f64 / (2 * NEWTON_MAXITER + n_iter) as f64;
        let mut factor: f64 = MAX_FACTOR.min(safety * predict(h_abs, self.h_abs_old, err, self.err_old));
        if !recompute_jac && factor < 1.2 {
            factor = 1.0;
        } else {
            self.lu = None;
        }
        let f_new: Vec<S> = sys.rhs(t_new, &y_new)?;
        if recompute_jac {
            self.j = self.jac.eval(sys, t_new, &y_new, Some(&f_new), &self.tol.atol)?;
            self.current_jac = true;
        } else if !self.jac.is_constant() {
            self.current_jac = false;
        }
        self.h_abs_old = Some(h_abs);
        self.err_old = Some(err);
        self.h_abs = h_abs * factor;
        let q: Vec<Vec<S>> = mix(&P, &z).into_iter().collect();
        self.sol = Some(Arc::new(Poly { t_old: t, h, y_old: self.y.clone(), q }));
        self.t = t_new;
        self.y = y_new;
        self.f = f_new;
        self.started = true;
        Ok(Ok(()))
    }

    fn dense(&mut self, _sys: &mut dyn System<S>) -> PMFResult<Arc<dyn Interp<S>>> {
        let sol: Arc<Poly<S>> = self.sol.clone().expect("a step was taken");
        Ok(sol)
    }
}
