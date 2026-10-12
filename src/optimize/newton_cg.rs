//-----------------------------------------------------------------------------#
// ---- CRATES (PYTHON)
//-----------------------------------------------------------------------------#
use crate::pyerr::PMFResult;

//-----------------------------------------------------------------------------#
// ---- CRATES (RUST)
//-----------------------------------------------------------------------------#
use core::f64::EPSILON;
use crate::optimize::linalg::{axpy, dot, norm2, Mat};
use crate::optimize::linesearch::{line_search_wolfe12, LineSearchError};
use crate::optimize::objective::ScalarFunction;
use crate::optimize::results::{status_message, OptimizeResult};

//-----------------------------------------------------------------------------#
// ---- TRUNCATED NEWTON (NEWTON-CG)
//-----------------------------------------------------------------------------#
// Newton's method without ever forming or inverting a Hessian. Each outer step
// solves `∇²f(x)·p = -∇f(x)` approximately, by running conjugate gradients on
// that system and stopping early - the "truncation" - once the residual is
// small next to the gradient, or as soon as CG meets a direction of negative
// curvature, which is where the quadratic model stops being trustworthy.
//
// The Hessian enters only through products `∇²f·p`, supplied in one of three
// ways, cheapest first: a `hessp` callable, a dense `hess` (formed once per
// outer iteration), or a difference of gradients when neither is given. The
// last needs no second derivatives at all, which is why `jac` is required but
// `hess` is not.

// RUST
//-----------------------------------------------------------------------------#
/// A dense Hessian at `x`, written into the matrix.
pub type HessFn<'a> = &'a mut dyn FnMut(&[f64], &mut Mat);

/// A Hessian-vector product `∇²f(x)·p`, written into the vector.
pub type HessProdFn<'a> = &'a mut dyn FnMut(&[f64], &[f64], &mut Vec<f64>);

/// Options, with the defaults `minimize` applies when the caller gives none.
#[derive(Debug, Clone)]
pub struct NewtonCgOptions {
    /// Average relative error in `x` that counts as converged. The test is on
    /// the 1-norm of the update against `n · xtol`.
    pub xtol: f64,
    pub maxiter: Option<usize>,
    /// Step for the difference-of-gradients Hessian product, used only when
    /// neither `hess` nor `hessp` is given.
    pub eps: Option<Vec<f64>>,
    /// Wolfe parameters for the line search.
    pub c1: f64,
    pub c2: f64,
    pub return_all: bool,
}

impl Default for NewtonCgOptions {
    fn default() -> Self {
        Self {
            xtol: 1e-5,
            maxiter: None,
            eps: None,
            c1: 1e-4,
            c2: 0.9,
            return_all: false,
        }
    }
}

/// `∇²f(x)·p` by a forward difference of gradients along `p`, from `g0 = ∇f(x)`.
///
/// With no `eps` from the caller the step is `h = √ε·(1 + ‖x‖)/‖p‖`
/// (Nocedal and Wright, 2006, §8.1), so the probe moves `x` by a relative
/// `√ε` whatever the length of the CG direction - which shrinks by orders of
/// magnitude as CG converges. A fixed step moves it by `ε·‖p‖` instead: too far
/// while `p` is long, and into pure cancellation once it is short. A caller's
/// `eps` is used as given, elementwise.
///
/// `g0` is passed in rather than asked of `sf`: the probe moves `sf`'s one-point
/// cache off `x`, so asking again would cost a second gradient on every CG step
/// after the first.
fn approx_hess_prod<F, G>(
    sf: &mut ScalarFunction<F, G>, x: &[f64], g0: &[f64], p: &[f64], eps: Option<&[f64]>,
    probe: &mut Vec<f64>, out: &mut Vec<f64>,
) where
    F: FnMut(&[f64]) -> f64,
    G: FnMut(&[f64], &mut Vec<f64>),
{
    probe.clear();
    out.clear();
    match eps {
        Some(eps) => {
            probe.extend(x.iter().zip(p).zip(eps).map(|((xi, pi), e)| xi + e * pi));
            let g2: &[f64] = sf.grad(probe);
            out.extend(g2.iter().zip(g0).zip(eps).map(|((g, g0), e)| (g - g0) / e));
        }
        None => {
            let mut h: f64 = core::f64::EPSILON.sqrt() * (1.0 + norm2(x)) / norm2(p);
            if !h.is_finite() || h == 0.0 {
                h = core::f64::EPSILON.sqrt();
            }
            probe.extend(x.iter().zip(p).map(|(xi, pi)| xi + h * pi));
            let g2: &[f64] = sf.grad(probe);
            out.extend(g2.iter().zip(g0).map(|(g, g0)| (g - g0) / h));
        }
    }
}

/// Minimize `sf` from `x0` with a truncated Newton method (Nash, 1984; Nocedal
/// and Wright, 2006, Algorithm 7.1).
///
/// `hess` is evaluated once per outer iteration. `hessp` is evaluated once per
/// CG iteration, and only when `hess` is absent; with neither, the products are
/// estimated by differencing gradients. `callback` is called after each
/// iteration with the current point and value; returning `true` stops the run
/// with status 99. `allvecs` is filled only when `opts.return_all` is set.
///
/// Returns `Err` only when a dense Hessian would be too large to allocate, with
/// a message naming a method that does not form one.
pub fn minimize_newton_cg<F, G, C>(
    sf: &mut ScalarFunction<F, G>, x0: &[f64], mut hess: Option<HessFn<'_>>,
    mut hessp: Option<HessProdFn<'_>>, opts: &NewtonCgOptions, mut callback: C,
) -> PMFResult<OptimizeResult>
where
    F: FnMut(&[f64]) -> f64,
    G: FnMut(&[f64], &mut Vec<f64>),
    C: FnMut(&[f64], f64) -> bool,
{
    let n: usize = x0.len();
    let maxiter: usize = opts.maxiter.unwrap_or(200 * n);
    let cg_maxiter: usize = 20 * n;
    // The convergence test is on the whole update, so the per-coordinate
    // tolerance is scaled by the number of coordinates.
    let xtol: f64 = n as f64 * opts.xtol;

    let mut a: Option<Mat> = match hess {
        Some(_) => Some(Mat::try_zeros(n)?),
        None => None,
    };
    let mut xk: Vec<f64> = x0.to_vec();
    let mut old_fval: f64 = sf.fun(&xk);
    let mut old_old_fval: Option<f64> = None;
    let mut gfk: Vec<f64> = vec![0.0; n];
    let mut allvecs: Option<Vec<Vec<f64>>> = opts.return_all.then(|| vec![xk.clone()]);

    let mut k: usize = 0usize;
    let mut hcalls: usize = 0usize;
    let mut update_l1norm: f64 = f64::MAX;
    let mut probe: Vec<f64> = Vec::with_capacity(n);
    let mut ap: Vec<f64> = Vec::with_capacity(n);

    let finish = |xk: Vec<f64>, gfk: Vec<f64>, fval: f64, k: usize, hcalls: usize,
                  nfev: usize, ngev: usize, allvecs: Option<Vec<Vec<f64>>>,
                  status: i32, message: &str| {
        let mut res: OptimizeResult = OptimizeResult::new(xk, fval, k, nfev, status, message);
        res.jac = Some(gfk);
        res.njev = Some(ngev);
        res.nhev = Some(hcalls);
        res.allvecs = allvecs;
        res
    };

    while update_l1norm > xtol {
        if k >= maxiter {
            return Ok(finish(xk, gfk, old_fval, k, hcalls, sf.nfev, sf.ngev, allvecs,
                             1, &format!("Warning: {}", status_message::MAXITER)));
        }

        // Right-hand side of the Newton system, and how accurately to solve it:
        // loosely when far from a solution, tightly when close (Eisenstat and
        // Walker's inexact Newton condition).
        gfk = sf.grad(&xk).to_vec();
        let b: Vec<f64> = gfk.iter().map(|g: &f64| -g).collect();
        let maggrad: f64 = b.iter().map(|v: &f64| v.abs()).sum();
        let eta: f64 = (0.5_f64).min(maggrad.sqrt());
        let termcond: f64 = eta * maggrad;

        if let (Some(h), Some(mat)) = (hess.as_mut(), a.as_mut()) {
            h(&xk, mat);
            hcalls += 1;
        }

        // Conjugate gradients on `∇²f·p = -∇f`, started from `p = 0`.
        let mut xsupi: Vec<f64> = vec![0.0; n];
        let mut ri: Vec<f64> = b.iter().map(|v| -v).collect();
        let mut psupi: Vec<f64> = ri.iter().map(|v| -v).collect();
        let mut dri0: f64 = dot(&ri, &ri);
        let mut i: usize = 0usize;
        let mut truncated = false;

        for _ in 0..cg_maxiter {
            if ri.iter().map(|v| v.abs()).sum::<f64>() <= termcond {
                truncated = true;
                break;
            }
            match (a.as_ref(), hessp.as_mut()) {
                (Some(mat), _) => mat.matvec_into(&psupi, &mut ap),
                (None, Some(hp)) => {
                    hp(&xk, &psupi, &mut ap);
                    hcalls += 1;
                }
                (None, None) => approx_hess_prod(sf, &xk, &gfk, &psupi, opts.eps.as_deref(), &mut probe, &mut ap),
            }

            let curv: f64 = dot(&psupi, &ap);
            // "Flat" is judged against the size of the product itself: by
            // Cauchy-Schwarz |pᵀAp| <= ‖p‖·‖Ap‖, so a curvature that small a fraction
            // of that bound is rounding in `Ap`. An absolute 3ε truncates every step
            // of a well-posed but small-scaled problem instead: on f = 1e-8·x² from
            // x = 1, curv = 8e-24 and the run stops at x0 reporting success.
            let flat: f64 = 3.0 * EPSILON * norm2(&psupi) * norm2(&ap);
            if (0.0..=flat).contains(&curv) {
                // Flat along this direction: the model says nothing useful.
                truncated = true;
                break;
            } else if curv < 0.0 {
                // Negative curvature. Past the first CG step the partial
                // solution is already a descent direction, so keep it; on the
                // first one there is nothing to keep, so go downhill instead.
                if i == 0 {
                    xsupi = b.iter().map(|v| dri0 / -curv * v).collect();
                }
                truncated = true;
                break;
            }

            let alphai: f64 = dri0 / curv;
            axpy(alphai, &psupi, &mut xsupi);
            axpy(alphai, &ap, &mut ri);
            let dri1: f64 = dot(&ri, &ri);
            let betai: f64 = dri1 / dri0;
            psupi.iter_mut().zip(&ri).for_each(|(p, r)| *p = -r + betai * *p);
            i += 1;
            dri0 = dri1;
        }
        if !truncated {
            return Ok(finish(xk, gfk, old_fval, k, hcalls, sf.nfev, sf.ngev, allvecs, 3,
                             "Warning: CG iterations didn't converge. The Hessian is not \
                              positive definite."));
        }

        let pk: Vec<f64> = xsupi;

        let step: super::linesearch::Step = match line_search_wolfe12::<F, G, fn(f64, &[f64], f64, &[f64]) -> bool>(
            sf, &xk, &pk, &gfk, old_fval, old_old_fval,
            opts.c1, opts.c2, 1e-8, 50.0, None, None,
        ) {
            Ok(step) => step,
            Err(LineSearchError) => {
                return Ok(finish(xk, gfk, old_fval, k, hcalls, sf.nfev, sf.ngev, allvecs, 2,
                                 &format!("Warning: {}", status_message::PR_LOSS)));
            }
        };
        old_fval = step.fval;
        old_old_fval = Some(step.old_fval);

        // The search usually ends holding the gradient at the accepted point;
        // keep it, so a run that stops here reports `jac` at the `x` it returns
        // rather than at the one before. Free: no evaluation is spent.
        if let Some(g) = step.gval {
            gfk = g;
        }

        let update: Vec<f64> = pk.iter().map(|p| step.alpha * p).collect();
        xk.iter_mut().zip(&update).for_each(|(x, u)| *x += u);
        if let Some(all) = allvecs.as_mut() {
            all.push(xk.clone());
        }
        k += 1;
        if callback(&xk, old_fval) {
            return Ok(finish(xk, gfk, old_fval, k, hcalls, sf.nfev, sf.ngev, allvecs,
                             99, status_message::CALLBACK));
        }
        update_l1norm = update.iter().map(|v| v.abs()).sum();
    }

    let (status, message) = if old_fval.is_nan() || update_l1norm.is_nan() {
        (3, status_message::NAN)
    } else {
        (0, status_message::SUCCESS)
    };
    Ok(finish(xk, gfk, old_fval, k, hcalls, sf.nfev, sf.ngev, allvecs, status, message))
}
