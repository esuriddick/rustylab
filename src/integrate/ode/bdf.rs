//-----------------------------------------------------------------------------#
// ---- CRATES (RUST)
//-----------------------------------------------------------------------------#
use std::sync::Arc;
use crate::pyerr::PMFResult;
use crate::integrate::ode::common::{initial_step, min_step, Core, Jac, Tol, MAX_FACTOR, MIN_FACTOR, TOO_SMALL};
use crate::integrate::ode::dense::{Backward, Interp};
use crate::integrate::ode::scalar::{rms, Scalar};
use crate::integrate::ode::sparse::{Factor, JacMat};
use crate::integrate::ode::system::System;

//-----------------------------------------------------------------------------#
// ---- VARIABLE-ORDER NDF/BDF
//-----------------------------------------------------------------------------#
// The numerical differentiation formulas of orders 1 to 5 in backward-
// difference form, after Shampine & Reichelt, *The MATLAB ODE Suite* (1997):
//
// * the solution is kept as backward differences `D_0 .. D_k` on a grid of
//   constant step `h`; a change of step re-samples the interpolating
//   polynomial on the new grid, which is a linear map of the differences;
// * the order-`k` formula `(1 - κ_k) γ_k (y_{n+1} - y⁰) + Σ_{m=1..k} γ_m ∇^m
//   y_n = h f(t_{n+1}, y_{n+1})`, `γ_m = Σ_{j=1..m} 1/j`, is solved for the
//   correction `d = y_{n+1} - y⁰` from the predictor `y⁰ = Σ D_j` by
//   simplified Newton in `I - h/α_k·J`; its error is `(κ_k γ_k + 1/(k+1)) d`;
// * `κ` makes the formulas the NDFs, which allow larger steps than the BDFs
//   at orders 1 to 4 for the same accuracy, with a small loss of stability;
// * after `k + 1` steps of one size, the steps orders `k - 1` and `k + 1`
//   would allow are estimated from the differences, and the order with the
//   largest step is taken.
//
// The Jacobian is kept until a Newton iteration fails with it.

// RUST
//-----------------------------------------------------------------------------#
const MAX_ORDER: usize = 5;
const NEWTON_MAXITER: usize = 4;
const KAPPA: [f64; MAX_ORDER + 1] = [0.0, -0.1850, -1.0 / 9.0, -0.0823, -0.0415, 0.0];
/// `γ_k = Σ_{j=1..k} 1/j`.
const GAMMA: [f64; MAX_ORDER + 1] = [0.0, 1.0, 3.0 / 2.0, 11.0 / 6.0, 25.0 / 12.0, 137.0 / 60.0];

fn alpha(k: usize) -> f64 {
    (1.0 - KAPPA[k]) * GAMMA[k]
}

/// The error constant of order `k`.
fn error_const(k: usize) -> f64 {
    KAPPA[k] * GAMMA[k] + 1.0 / (k as f64 + 1.0)
}

/// Re-sample the differences `d[0..=order]` on a grid whose step is `factor`
/// times the old one: the interpolating polynomial `Σ D_m C_m(s)`,
/// `C_m(s) = s(s+1)...(s+m-1)/m!`, is evaluated at `s = -j·factor` and
/// differenced again.
fn change_d<S: Scalar>(d: &mut [Vec<S>], order: usize, factor: f64) {
    let k: usize = order + 1;
    // c[j][m] = C_m(-j·factor)
    let c: Vec<Vec<f64>> = (0..k)
        .map(|j: usize| {
            let s: f64 = -(j as f64) * factor;
            let mut out: Vec<f64> = vec![1.0; k];
            for m in 1..k {
                out[m] = out[m - 1] * (s + (m - 1) as f64) / m as f64;
            }
            out
        })
        .collect();
    // The new m-th difference is Σ_j (-1)^j binom(m, j) p(-j·factor)
    let mut binom: Vec<Vec<f64>> = vec![vec![0.0; k]; k];
    for (m, row) in binom.iter_mut().enumerate() {
        row[0] = 1.0;
        for j in 1..=m {
            row[j] = row[j - 1] * (m - j + 1) as f64 / j as f64;
        }
    }
    let n: usize = d[0].len();
    let old: Vec<Vec<S>> = d[..k].to_vec();
    for m in 0..k {
        // The m-th difference of a polynomial of degree below m is zero, and
        // that of C_m (leading coefficient 1/m!) on a grid of spacing
        // `factor` is factor^m: exact values where the alternating sum would
        // leave rounding noise, which the small high differences would feel
        let mut row: Vec<f64> = vec![0.0; k];
        row[m] = factor.powi(m as i32);
        for j in 0..=m {
            let sign: f64 = if j % 2 == 0 { 1.0 } else { -1.0 };
            for l in m + 1..k {
                row[l] += sign * binom[m][j] * c[j][l];
            }
        }
        d[m] = (0..n).map(|i: usize| (m..k).fold(S::ZERO, |acc: S, l: usize| acc + old[l][i].scale(row[l]))).collect();
    }
}

/// The variable-order method's state.
pub struct Bdf<S> {
    t: f64,
    y: Vec<S>,
    t_bound: f64,
    direction: f64,
    tol: Tol,
    max_step: f64,
    h_abs: f64,
    newton_tol: f64,
    jac: Jac<S>,
    j: JacMat<S>,
    /// `I - c·J` factored, with its `c`.
    lu: Option<(f64, Factor<S>)>,
    nlu: usize,
    d: Vec<Vec<S>>,
    order: usize,
    n_equal_steps: usize,
    /// The last step's interpolant.
    last: Option<Arc<Backward<S>>>,
}

impl<S: Scalar> Bdf<S> {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        sys: &mut dyn System<S>, t0: f64, y0: Vec<S>, t_bound: f64, tol: Tol, max_step: f64, first: Option<f64>,
        mut jac: Jac<S>,
    ) -> PMFResult<Self> {
        let direction: f64 = if t_bound >= t0 { 1.0 } else { -1.0 };
        let n: usize = y0.len();
        let f0: Vec<S> = sys.rhs(t0, &y0)?;
        let h_abs: f64 = match first {
            Some(h) => h,
            None => initial_step(sys, t0, &y0, &f0, t_bound, direction, 1, &tol)?,
        };
        let rtol: f64 = tol.rtol_min();
        let newton_tol: f64 = (10.0 * f64::EPSILON / rtol).max(0.03f64.min(rtol.sqrt()));
        let j: JacMat<S> = jac.eval(sys, t0, &y0, Some(&f0), &tol.atol)?;
        let mut d: Vec<Vec<S>> = vec![vec![S::ZERO; n]; MAX_ORDER + 3];
        d[0] = y0.clone();
        d[1] = f0.iter().map(|v: &S| v.scale(h_abs * direction)).collect();
        Ok(Self {
            t: t0, y: y0, t_bound, direction, tol, max_step, h_abs, newton_tol, jac, j, lu: None, nlu: 0, d,
            order: 1, n_equal_steps: 0, last: None,
        })
    }

    /// Simplified Newton for the correction `d`: whether it converged, the
    /// iterations, `y_{n+1}` and `d`.
    #[allow(clippy::too_many_arguments)]
    fn newton(
        &self, sys: &mut dyn System<S>, t_new: f64, y_predict: &[S], c: f64, psi: &[S], scale: &[f64],
    ) -> PMFResult<(bool, usize, Vec<S>, Vec<S>)> {
        let (_, lu) = self.lu.as_ref().expect("factored");
        let n: usize = y_predict.len();
        let mut d: Vec<S> = vec![S::ZERO; n];
        let mut y: Vec<S> = y_predict.to_vec();
        let mut norm_old: Option<f64> = None;
        for k in 0..NEWTON_MAXITER {
            let f: Vec<S> = sys.rhs(t_new, &y)?;
            if f.iter().any(|v: &S| !v.finite()) {
                return Ok((false, k + 1, y, d));
            }
            let mut dy: Vec<S> = (0..n).map(|i: usize| f[i].scale(c) - psi[i] - d[i]).collect();
            lu.solve(&mut dy);
            let norm: f64 = rms(&dy, scale);
            let rate: Option<f64> = norm_old.map(|o: f64| norm / o);
            if let Some(r) = rate
                && (r >= 1.0 || r.powi((NEWTON_MAXITER - k) as i32) / (1.0 - r) * norm > self.newton_tol)
            {
                return Ok((false, k + 1, y, d));
            }
            if !norm.is_finite() {
                return Ok((false, k + 1, y, d));
            }
            for i in 0..n {
                y[i] = y[i] + dy[i];
                d[i] = d[i] + dy[i];
            }
            if norm == 0.0 || rate.is_some_and(|r: f64| r / (1.0 - r) * norm < self.newton_tol) {
                return Ok((true, k + 1, y, d));
            }
            norm_old = Some(norm);
        }
        Ok((false, NEWTON_MAXITER, y, d))
    }

    fn rescale(&mut self, factor: f64) {
        change_d(&mut self.d, self.order, factor);
        self.n_equal_steps = 0;
        self.lu = None;
    }
}

impl<S: Scalar> Core<S> for Bdf<S> {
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
        if self.h_abs > self.max_step {
            let factor: f64 = self.max_step / self.h_abs;
            self.rescale(factor);
            self.h_abs = self.max_step;
        } else if self.h_abs < smallest {
            let factor: f64 = smallest / self.h_abs;
            self.rescale(factor);
            self.h_abs = smallest;
        }
        let mut current_jac: bool = false;
        let (t_new, y_new, d, n_iter, err, scale) = loop {
            let order: usize = self.order;
            if self.h_abs < smallest {
                return Ok(Err(TOO_SMALL.into()));
            }
            let mut t_new: f64 = t + self.direction * self.h_abs;
            if self.direction * (t_new - self.t_bound) > 0.0 {
                t_new = self.t_bound;
                let factor: f64 = (t_new - t).abs() / self.h_abs;
                self.rescale(factor);
            }
            let h: f64 = t_new - t;
            self.h_abs = h.abs();
            // The smallest differences first, so they are not each rounded
            // against `D_0`
            let y_predict: Vec<S> = (0..n).map(|i: usize| (0..=order).rev().fold(S::ZERO, |acc: S, j: usize| acc + self.d[j][i])).collect();
            let scale: Vec<f64> = self.tol.scale(&y_predict);
            let a: f64 = alpha(order);
            let psi: Vec<S> = (0..n)
                .map(|i: usize| (1..=order).rev().fold(S::ZERO, |acc: S, j: usize| acc + self.d[j][i].scale(GAMMA[j])).scale(1.0 / a))
                .collect();
            let c: f64 = h / a;
            let (converged, n_iter, y_new, d) = loop {
                if self.lu.as_ref().is_none_or(|(lc, _)| *lc != c) {
                    self.lu = Some((c, Factor::new(self.j.shifted(S::ONE, c))));
                    self.nlu += 1;
                }
                let out = self.newton(sys, t_new, &y_predict, c, &psi, &scale)?;
                if out.0 || current_jac {
                    break out;
                }
                self.j = self.jac.eval(sys, t_new, &y_predict, None, &self.tol.atol)?;
                self.lu = None;
                current_jac = true;
            };
            if !converged {
                self.rescale(0.5);
                self.h_abs *= 0.5;
                continue;
            }
            let scale: Vec<f64> = self.tol.scale(&y_new);
            let ec: f64 = error_const(order);
            let err_vec: Vec<S> = d.iter().map(|v: &S| v.scale(ec)).collect();
            let err: f64 = rms(&err_vec, &scale);
            if err > 1.0 || err.is_nan() {
                let safety: f64 = 0.9 * (2 * NEWTON_MAXITER + 1) as f64 / (2 * NEWTON_MAXITER + n_iter) as f64;
                let factor: f64 = if err.is_nan() { MIN_FACTOR } else { MIN_FACTOR.max(safety * err.powf(-1.0 / (order as f64 + 1.0))) };
                self.rescale(factor);
                self.h_abs *= factor;
                continue;
            }
            break (t_new, y_new, d, n_iter, err, scale);
        };

        // Accepted: update the differences
        let order: usize = self.order;
        self.n_equal_steps += 1;
        self.t = t_new;
        self.y = y_new;
        self.d[order + 2] = (0..n).map(|i: usize| d[i] - self.d[order + 1][i]).collect();
        self.d[order + 1] = d;
        for m in (0..=order).rev() {
            let next: Vec<S> = self.d[m + 1].clone();
            for (a, b) in self.d[m].iter_mut().zip(&next) {
                *a = *a + *b;
            }
        }
        self.last = Some(Arc::new(Backward { t: t_new, h: self.direction * self.h_abs, d: self.d[..=order].to_vec() }));
        if self.n_equal_steps < order + 1 {
            return Ok(Ok(()));
        }

        // Pick the order with the largest step
        let err_m: f64 = if order > 1 {
            let ec: f64 = error_const(order - 1);
            rms(&self.d[order].iter().map(|v: &S| v.scale(ec)).collect::<Vec<S>>(), &scale)
        } else {
            f64::INFINITY
        };
        let err_p: f64 = if order < MAX_ORDER {
            let ec: f64 = error_const(order + 1);
            rms(&self.d[order + 2].iter().map(|v: &S| v.scale(ec)).collect::<Vec<S>>(), &scale)
        } else {
            f64::INFINITY
        };
        let k: f64 = order as f64;
        let factors: [f64; 3] = [err_m.powf(-1.0 / k), err.powf(-1.0 / (k + 1.0)), err_p.powf(-1.0 / (k + 2.0))];
        // The first largest: ties keep the lower order
        let best: usize = (0..3).fold(0, |b: usize, i: usize| if factors[i] > factors[b] { i } else { b });
        self.order = order + best - 1;
        let safety: f64 = 0.9 * (2 * NEWTON_MAXITER + 1) as f64 / (2 * NEWTON_MAXITER + n_iter) as f64;
        let factor: f64 = MAX_FACTOR.min(safety * factors[best]);
        self.rescale(factor);
        self.h_abs *= factor;
        Ok(Ok(()))
    }

    fn dense(&mut self, _sys: &mut dyn System<S>) -> PMFResult<Arc<dyn Interp<S>>> {
        let last: Arc<Backward<S>> = self.last.clone().expect("a step was taken");
        Ok(last)
    }
}
