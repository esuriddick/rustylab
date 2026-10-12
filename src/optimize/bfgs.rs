//-----------------------------------------------------------------------------#
// ---- CRATES (PYTHON)
//-----------------------------------------------------------------------------#
use crate::pyerr::PMFResult;

//-----------------------------------------------------------------------------#
// ---- CRATES (RUST)
//-----------------------------------------------------------------------------#
use core::f64::EPSILON;
use crate::optimize::linalg::{dot, norm2, vecnorm, Mat};
use crate::optimize::linesearch::{line_search_wolfe12, LineSearchError};
use crate::optimize::objective::ScalarFunction;
use crate::optimize::results::{status_message, HessInv, OptimizeResult};

//-----------------------------------------------------------------------------#
// ---- BROYDEN-FLETCHER-GOLDFARB-SHANNO (BFGS)
//-----------------------------------------------------------------------------#
// Quasi-Newton minimization: each step goes along `-H·∇f`, where `H` is a dense
// approximation to the inverse Hessian built from the steps and gradient
// differences seen so far. `H` costs O(n²) memory, which is why anything beyond
// a few thousand variables belongs in L-BFGS-B instead - `Mat::try_identity`
// refuses to start rather than ask for a matrix that cannot fit.

// RUST
//-----------------------------------------------------------------------------#
/// Options, with the defaults `minimize` applies when the caller gives none.
#[derive(Debug, Clone)]
pub struct BfgsOptions {
    /// Stop once `‖∇f‖` in the `norm` below drops to this.
    pub gtol: f64,
    /// Order of the norm used for `gtol`; `inf` is the max-norm default.
    pub norm: f64,
    pub maxiter: Option<usize>,
    /// Relative tolerance on `x`: stop when a step is this small next to `‖x‖`.
    pub xrtol: f64,
    /// Wolfe parameters for the line search.
    pub c1: f64,
    pub c2: f64,
    /// Starting inverse Hessian; the identity when absent.
    pub hess_inv0: Option<Mat>,
    pub return_all: bool,
}

impl Default for BfgsOptions {
    fn default() -> Self {
        Self {
            gtol: 1e-5,
            norm: f64::INFINITY,
            maxiter: None,
            xrtol: 0.0,
            c1: 1e-4,
            c2: 0.9,
            hess_inv0: None,
            return_all: false,
        }
    }
}

/// Minimize `sf` from `x0` with the BFGS quasi-Newton method (Nocedal and
/// Wright, 2006, Algorithm 6.1).
///
/// `callback` is called after each iteration with the current point and value;
/// returning `true` stops the run with status 99. `allvecs` is filled only when
/// `opts.return_all` is set.
///
/// Returns `Err` only when the inverse Hessian would be too large to allocate,
/// with a message naming a method that does not form one.
pub fn minimize_bfgs<F, G, C>(
    sf: &mut ScalarFunction<F, G>, x0: &[f64], opts: &BfgsOptions, mut callback: C,
) -> PMFResult<OptimizeResult>
where
    F: FnMut(&[f64]) -> f64,
    G: FnMut(&[f64], &mut Vec<f64>),
    C: FnMut(&[f64], f64) -> bool,
{
    let n: usize = x0.len();
    let maxiter: usize = opts.maxiter.unwrap_or(200 * n);
    let mut hk: Mat = match &opts.hess_inv0 {
        Some(h) => h.clone(),
        None => Mat::try_identity(n)?,
    };

    let mut xk: Vec<f64> = x0.to_vec();
    let mut old_fval: f64 = sf.fun(&xk);
    let mut gfk: Vec<f64> = sf.grad(&xk).to_vec();

    // A first step of about 1 unit: pretend the previous iteration decreased
    // `f` by half the gradient norm, which is what sets the initial trial step.
    let mut old_old_fval: Option<f64> = Some(old_fval + norm2(&gfk) / 2.0);

    let mut allvecs: Option<Vec<Vec<f64>>> = opts.return_all.then(|| vec![xk.clone()]);
    let mut gnorm: f64 = vecnorm(&gfk, opts.norm);
    let mut k: usize = 0usize;
    let mut warnflag: i32 = 0;
    let mut halted: bool = false;
    let mut pk: Vec<f64> = vec![0.0; n];
    let mut hy: Vec<f64> = Vec::with_capacity(n);

    while gnorm > opts.gtol && k < maxiter {
        // Quasi-Newton direction.
        hk.matvec_into(&gfk, &mut pk);
        pk.iter_mut().for_each(|v: &mut f64| *v = -*v);

        let step: super::linesearch::Step = match line_search_wolfe12::<F, G, fn(f64, &[f64], f64, &[f64]) -> bool>(
            sf, &xk, &pk, &gfk, old_fval, old_old_fval, opts.c1, opts.c2, 1e-100, 1e100,
            Some(1e100), None,
        ) {
            Ok(step) => step,
            Err(LineSearchError) => {
                warnflag = 2; // no step improved on the current point
                break;
            }
        };
        old_fval = step.fval;
        old_old_fval = Some(step.old_fval);

        // The step actually taken, `x_{k+1} - x_k`, rather than `alpha·p`: the
        // two differ by the rounding of the addition - near convergence a sizeable
        // fraction of a step that is small next to `x` - and `yk` is measured
        // between the rounded points. The new point is formed exactly as
        // `LinePhi::point` formed it, so the cached `f` and `g` still match.
        let mut sk: Vec<f64> = Vec::with_capacity(n);
        for (x, p) in xk.iter_mut().zip(&pk) {
            let x_new: f64 = *x + step.alpha * p;
            sk.push(x_new - *x);
            *x = x_new;
        }
        if let Some(all) = allvecs.as_mut() {
            all.push(xk.clone());
        }

        let gfkp1: Vec<f64> = match step.gval {
            Some(g) => g,
            None => sf.grad(&xk).to_vec(),
        };
        let yk: Vec<f64> = gfkp1.iter().zip(&gfk).map(|(a, b)| a - b).collect();
        let gs_old: f64 = dot(&gfk, &sk);
        gfk = gfkp1;
        k += 1;

        if callback(&xk, old_fval) {
            halted = true;
            break;
        }

        gnorm = vecnorm(&gfk, opts.norm);
        if gnorm <= opts.gtol {
            break;
        }

        // A step too small to matter next to `x` itself: further progress is
        // rounding, not optimization.
        if norm2(&sk) <= opts.xrtol * (opts.xrtol + norm2(&xk)) {
            break;
        }

        if !old_fval.is_finite() {
            warnflag = 2; // an infinite value: either the true minimum, or a broken objective
            break;
        }

        // Curvature. The Wolfe conditions make `yᵀs` positive, but the fallback
        // search can return a step it never verified, and rounding can do the
        // rest. An update with `yᵀs <= ε·(-gᵀs)` would cost `H` its positive
        // definiteness - and every later direction its descent - so it is
        // skipped: the same test L-BFGS-B applies to the same pair.
        let rhok_inv: f64 = dot(&yk, &sk);
        if rhok_inv > EPSILON * -gs_old {
            hk.bfgs_update(&sk, &yk, 1.0 / rhok_inv, &mut hy);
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
    res.hess_inv = Some(HessInv::Dense(hk));
    res.njev = Some(sf.ngev);
    res.allvecs = allvecs;
    Ok(res)
}
