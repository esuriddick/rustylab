//-----------------------------------------------------------------------------#
// ---- CRATES (RUST)
//-----------------------------------------------------------------------------#
use crate::optimize::linalg::{dot, norm2, sub, vecnorm};
use crate::optimize::linesearch::{line_search_wolfe12, LineSearchError};
use crate::optimize::objective::ScalarFunction;
use crate::optimize::results::{status_message, OptimizeResult};

//-----------------------------------------------------------------------------#
// ---- NONLINEAR CONJUGATE GRADIENT (POLAK-RIBIERE+)
//-----------------------------------------------------------------------------#
// Keeps no matrix at all: the next direction is the current steepest descent
// plus a multiple of the previous direction, so memory is O(n) and the method
// stays usable where BFGS's dense inverse Hessian will not fit.
//
// The `+` in Polak-Ribière+ is the `max(0, ...)` on beta, which restarts the
// method along `-∇f` whenever the formula turns negative. Even so the direction
// is not guaranteed to descend, so each step must pass an explicit descent test
// on top of the Wolfe conditions (Gilbert and Nocedal, 1992).

// RUST
//-----------------------------------------------------------------------------#
/// Options, with the defaults `minimize` applies when the caller gives none.
#[derive(Debug, Clone)]
pub struct CgOptions {
    pub gtol: f64,
    pub norm: f64,
    pub maxiter: Option<usize>,
    pub c1: f64,
    pub c2: f64,
    pub return_all: bool,
}

impl Default for CgOptions {
    fn default() -> Self {
        Self { gtol: 1e-5, norm: f64::INFINITY, maxiter: None, c1: 1e-4, c2: 0.4, return_all: false }
    }
}

/// How much descent a step must provide to be accepted: `pᵀg <= -0.01·gᵀg`.
const SIGMA_3: f64 = 0.01;

/// Minimize `sf` from `x0` with the Polak-Ribière+ conjugate gradient method
/// (Polak and Ribière, 1969; Gilbert and Nocedal, 1992).
///
/// `callback` is called after each iteration with the current point and value;
/// returning `true` stops the run with status 99. `allvecs` is filled only when
/// `opts.return_all` is set.
pub fn minimize_cg<F, G, C>(
    sf: &mut ScalarFunction<F, G>, x0: &[f64], opts: &CgOptions, mut callback: C,
) -> OptimizeResult
where
    F: FnMut(&[f64]) -> f64,
    G: FnMut(&[f64], &mut Vec<f64>),
    C: FnMut(&[f64], f64) -> bool,
{
    let n: usize = x0.len();
    let maxiter: usize = opts.maxiter.unwrap_or(200 * n);

    let mut xk: Vec<f64> = x0.to_vec();
    let mut old_fval: f64 = sf.fun(&xk);
    let mut gfk: Vec<f64> = sf.grad(&xk).to_vec();
    let mut old_old_fval: Option<f64> = Some(old_fval + norm2(&gfk) / 2.0);

    let mut allvecs: Option<Vec<Vec<f64>>> = opts.return_all.then(|| vec![xk.clone()]);
    let mut pk: Vec<f64> = gfk.iter().map(|g: &f64| -g).collect();
    let mut gnorm: f64 = vecnorm(&gfk, opts.norm);
    let mut k: usize = 0usize;
    let mut warnflag: i32 = 0;
    let mut halted: bool = false;

    while gnorm > opts.gtol && k < maxiter {
        let deltak: f64 = dot(&gfk, &gfk);

        // The descent test doubles as the place where the next direction is
        // built, since it already has the gradient at the trial point; the
        // result is cached so that an accepted step costs nothing more.
        let mut cached: Option<(f64, Vec<f64>, Vec<f64>, Vec<f64>, f64)> = None;
        let step: super::linesearch::Step = {
            let (xk_ref, pk_ref, gfk_ref) = (&xk, &pk, &gfk);
            let cached: &mut Option<(f64, Vec<f64>, Vec<f64>, Vec<f64>, f64)> = &mut cached;
            let mut descent = |alpha: f64, xkp1: &[f64], _fp1: f64, gfkp1: &[f64]| -> bool {
                let beta_k: f64 = (0.0_f64).max(dot(&sub(gfkp1, gfk_ref), gfkp1) / deltak);
                let pkp1: Vec<f64> =
                    gfkp1.iter().zip(pk_ref).map(|(g, p)| -g + beta_k * p).collect();
                let gnorm1: f64 = vecnorm(gfkp1, opts.norm);
                let accept: bool = gnorm1 <= opts.gtol
                    || dot(&pkp1, gfkp1) <= -SIGMA_3 * dot(gfkp1, gfkp1);
                *cached = Some((alpha, xkp1.to_vec(), pkp1, gfkp1.to_vec(), gnorm1));
                accept
            };
            match line_search_wolfe12(
                sf, xk_ref, pk_ref, gfk_ref, old_fval, old_old_fval,
                opts.c1, opts.c2, 1e-100, 1e100, Some(1e100), Some(&mut descent),
            ) {
                Ok(step) => step,
                Err(LineSearchError) => {
                    warnflag = 2; // no step improved on the current point
                    break;
                }
            }
        };
        old_fval = step.fval;
        old_old_fval = Some(step.old_fval);

        // Reuse the direction the descent test already built, unless the step
        // that was accepted is a different one.
        match cached.take().filter(|(alpha, ..)| *alpha == step.alpha) {
            Some((_, x, p, g, gn)) => {
                xk = x;
                pk = p;
                gfk = g;
                gnorm = gn;
            }
            None => {
                xk.iter_mut().zip(&pk).for_each(|(x, p)| *x += step.alpha * p);
                let gfkp1: Vec<f64> = match step.gval {
                    Some(g) => g,
                    None => sf.grad(&xk).to_vec(),
                };
                let beta_k: f64 = (0.0_f64).max(dot(&sub(&gfkp1, &gfk), &gfkp1) / deltak);
                pk = gfkp1.iter().zip(&pk).map(|(g, p)| -g + beta_k * p).collect();
                gnorm = vecnorm(&gfkp1, opts.norm);
                gfk = gfkp1;
            }
        }

        if let Some(all) = allvecs.as_mut() {
            all.push(xk.clone());
        }
        k += 1;
        if callback(&xk, old_fval) {
            halted = true;
            break;
        }
    }

    let fval: f64 = old_fval;
    let (status, message) = if halted {
        (99, status_message::CALLBACK)
    } else if warnflag == 2 {
        (2, status_message::PR_LOSS)
    } else if k >= maxiter {
        (1, status_message::MAXITER)
    } else if gnorm.is_nan() || fval.is_nan() || xk.iter().any(|v| v.is_nan()) {
        (3, status_message::NAN)
    } else {
        (0, status_message::SUCCESS)
    };

    let mut res: OptimizeResult = OptimizeResult::new(xk, fval, k, sf.nfev, status, message);
    res.jac = Some(gfk);
    res.njev = Some(sf.ngev);
    res.allvecs = allvecs;
    res
}
