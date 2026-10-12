//-----------------------------------------------------------------------------#
// ---- CRATES (PYTHON)
//-----------------------------------------------------------------------------#
use crate::pyerr::PMFResult;

//-----------------------------------------------------------------------------#
// ---- CRATES (RUST)
//-----------------------------------------------------------------------------#
use crate::optimize::brent::{brent_bounded, brent_minimize};
use crate::optimize::linalg::Mat;
use crate::optimize::objective::Bounds;
use crate::optimize::results::{status_message, OptimizeResult};

//-----------------------------------------------------------------------------#
// ---- POWELL'S DIRECTION-SET METHOD
//-----------------------------------------------------------------------------#
// Derivative-free, but unlike Nelder-Mead it works by line minimizations: one
// sweep minimizes along each of `n` directions in turn, and then the net
// movement of that sweep replaces whichever direction gained the most. Over
// several sweeps the set turns into directions that are conjugate for a
// quadratic, which is what makes it converge faster than a simplex on smooth
// problems.
//
// Bounds are handled by shortening each line search to the segment that stays
// inside the box, not by clipping points afterwards - so, unlike bounded
// Nelder-Mead, the search never evaluates outside the bounds.

// RUST
//-----------------------------------------------------------------------------#
/// Options, with the defaults `minimize` applies when the caller gives none.
#[derive(Debug, Clone)]
pub struct PowellOptions {
    /// Relative tolerance on `x` accepted by each line search.
    pub xtol: f64,
    /// Relative tolerance on `f` between sweeps.
    pub ftol: f64,
    /// `None` means "unset"; both unset gives `1000n` each, one set leaves the
    /// other unlimited.
    pub maxiter: Option<usize>,
    pub maxfev: Option<usize>,
    /// Starting direction set, one direction per row; the identity when absent.
    pub direc: Option<Mat>,
    pub return_all: bool,
}

impl Default for PowellOptions {
    fn default() -> Self {
        Self {
            xtol: 1e-4,
            ftol: 1e-4,
            maxiter: None,
            maxfev: None,
            direc: None,
            return_all: false,
        }
    }
}

/// The objective plus its call budget; `None` once `maxfev` is spent, which
/// unwinds whatever search is running.
struct Budget<F> {
    f: F,
    nfev: usize,
    maxfev: usize,
}

impl<F: FnMut(&[f64]) -> f64> Budget<F> {
    fn call(&mut self, x: &[f64]) -> Option<f64> {
        if self.nfev >= self.maxfev {
            return None;
        }
        self.nfev += 1;
        Some((self.f)(x))
    }
}

/// How far along `x + l·d` one may travel and stay inside the box: the range of
/// `l` for which every coordinate is within its bounds. `(0, 0)` when `x` is
/// already outside and this direction cannot get back in.
fn line_for_search(x: &[f64], d: &[f64], b: &Bounds) -> (f64, f64) {
    let mut lmin: f64 = f64::NEG_INFINITY;
    let mut lmax: f64 = f64::INFINITY;
    for i in 0..x.len() {
        if d[i] == 0.0 {
            continue; // this coordinate never moves, so it bounds nothing
        }
        let low: f64 = (b.lb[i] - x[i]) / d[i];
        let high: f64 = (b.ub[i] - x[i]) / d[i];
        // Moving backwards along a coordinate swaps which bound is which.
        let (lo, hi) = if d[i] > 0.0 { (low, high) } else { (high, low) };
        lmin = lmin.max(lo);
        lmax = lmax.min(hi);
    }
    if lmax >= lmin { (lmin, lmax) } else { (0.0, 0.0) }
}

/// One line minimization of `f(x + a·d)`, returning the value found, the new
/// point, and the step actually taken (`a·d`).
///
/// A direction that is entirely zero is left alone. Without bounds this is
/// plain Brent; with them, the segment inside the box is minimized directly
/// when it is finite, and a half-infinite segment is mapped onto a finite one
/// through `tan`, so that the far end stays reachable.
fn linesearch_powell<F>(
    ev: &mut Budget<F>, p: &[f64], xi: &[f64], tol: f64, bounds: Option<&Bounds>, fval: f64,
) -> Option<(f64, Vec<f64>, Vec<f64>)>
where
    F: FnMut(&[f64]) -> f64,
{
    if xi.iter().all(|v: &f64| *v == 0.0) {
        return Some((fval, p.to_vec(), xi.to_vec()));
    }

    let point = |alpha: f64| -> Vec<f64> {
        p.iter().zip(xi).map(|(pi, di)| pi + alpha * di).collect()
    };

    let (alpha_min, fret) = match bounds {
        None => {
            let mut along = |alpha: f64| ev.call(&point(alpha));
            brent_minimize(&mut along, tol, 500)?
        }
        Some(b) => {
            let (lo, hi) = line_for_search(p, xi, b);
            if lo == f64::NEG_INFINITY && hi == f64::INFINITY {
                let mut along = |alpha: f64| ev.call(&point(alpha));
                brent_minimize(&mut along, tol, 500)?
            } else if lo.is_finite() && hi.is_finite() {
                let mut along = |alpha: f64| ev.call(&point(alpha));
                brent_bounded(&mut along, lo, hi, tol / 100.0, 500)?
            } else {
                // Bounded on one side only: `tan` carries (-pi/2, pi/2) onto the
                // whole line, so the infinite end becomes a finite endpoint.
                let mut along = |theta: f64| ev.call(&point(theta.tan()));
                let (theta, fret) =
                    brent_bounded(&mut along, lo.atan(), hi.atan(), tol / 100.0, 500)?;
                (theta.tan(), fret)
            }
        }
    };

    let step: Vec<f64> = xi.iter().map(|d| alpha_min * d).collect();
    let newp: Vec<f64> = p.iter().zip(&step).map(|(pi, s)| pi + s).collect();
    Some((fret, newp, step))
}

/// Minimize `f` from `x0` without derivatives, by minimizing along a set of
/// directions that is updated as the search proceeds (Powell, 1964), each line
/// minimization done by Brent's method (Brent, 1973).
///
/// With `bounds`, every line search is shortened to stay inside the box.
/// `callback` is called after each sweep with the current point and value;
/// returning `true` stops the run with status 99. `allvecs` is filled only when
/// `opts.return_all` is set.
///
/// Returns `Err` only when the direction set would be too large to allocate.
pub fn minimize_powell<F, C>(
    f: F, x0: &[f64], bounds: Option<&Bounds>, opts: &PowellOptions, mut callback: C,
) -> PMFResult<OptimizeResult>
where
    F: FnMut(&[f64]) -> f64,
    C: FnMut(&[f64], f64) -> bool,
{
    let n: usize = x0.len();
    let (maxiter, maxfev) = match (opts.maxiter, opts.maxfev) {
        (None, None) => (1000 * n, 1000 * n),
        (None, Some(fe)) => (usize::MAX, fe),
        (Some(it), None) => (it, usize::MAX),
        (Some(it), Some(fe)) => (it, fe),
    };
    let mut direc: Mat = match &opts.direc {
        Some(d) => d.clone(),
        None => Mat::try_identity(n)?,
    };

    let mut ev: Budget<F> = Budget { f, nfev: 0, maxfev };
    let mut x: Vec<f64> = x0.to_vec();
    let mut allvecs: Option<Vec<Vec<f64>>> = opts.return_all.then(|| vec![x.clone()]);
    let Some(mut fval) = ev.call(&x) else {
        // A budget of zero: nothing has been evaluated, so there is nothing to
        // report but the starting point.
        let mut res: OptimizeResult = OptimizeResult::new(x, f64::NAN, 0, ev.nfev, 1, status_message::MAXFEV);
        res.direc = Some(direc);
        res.allvecs = allvecs;
        return Ok(res);
    };
    let mut x1: Vec<f64> = x.clone();
    let mut iter: usize = 0usize;
    let mut halted: bool = false;

    'outer: loop {
        let fx: f64 = fval;
        let mut bigind: usize = 0usize;
        let mut delta: f64 = 0.0;

        // One sweep: minimize along each direction in turn, remembering which
        // one helped most.
        for i in 0..n {
            let direc1: Vec<f64> = direc.row(i).to_vec();
            let fx2: f64 = fval;
            let Some((f_new, x_new, _)) =
                linesearch_powell(&mut ev, &x, &direc1, opts.xtol * 100.0, bounds, fval)
            else {
                break 'outer;
            };
            fval = f_new;
            x = x_new;
            if (fx2 - fval) > delta {
                delta = fx2 - fval;
                bigind = i;
            }
        }

        iter += 1;
        if let Some(all) = allvecs.as_mut() {
            all.push(x.clone());
        }
        if callback(&x, fval) {
            halted = true;
            break;
        }

        // Converged once a whole sweep barely moves the value.
        let bnd: f64 = opts.ftol * (fx.abs() + fval.abs()) + 1e-20;
        if 2.0 * (fx - fval) <= bnd || ev.nfev >= maxfev || iter >= maxiter
            || (fx.is_nan() && fval.is_nan())
        {
            break;
        }

        // The net movement of the sweep is the promising new direction. Try a
        // point extrapolated one full sweep further along it.
        let mut direc1: Vec<f64> = x.iter().zip(&x1).map(|(xi, x1i)| xi - x1i).collect();
        x1 = x.clone();
        let lmax: f64 = match bounds {
            None => 1.0,
            Some(b) => line_for_search(&x, &direc1, b).1,
        };
        let x2: Vec<f64> = x.iter().zip(&direc1).map(|(xi, d)| xi + lmax.min(1.0) * d).collect();
        let Some(fx2) = ev.call(&x2) else { break };

        if fx > fx2 {
            // Powell's test for whether the new direction is worth keeping:
            // it must not be dominated by the decrease already obtained along
            // the direction it would replace.
            let mut t: f64 = 2.0 * (fx + fx2 - 2.0 * fval);
            let temp: f64 = fx - fval - delta;
            t *= temp * temp;
            let temp: f64 = fx - fx2;
            t -= delta * temp * temp;
            if t < 0.0 {
                let Some((f_new, x_new, step)) =
                    linesearch_powell(&mut ev, &x, &direc1, opts.xtol * 100.0, bounds, fval)
                else {
                    break;
                };
                fval = f_new;
                x = x_new;
                direc1 = step;
                if direc1.iter().any(|v| *v != 0.0) {
                    // Drop the direction that gained most - it is now well
                    // represented by the new one - and append the new one.
                    let last = direc.row(n - 1).to_vec();
                    direc.row_mut(bigind).copy_from_slice(&last);
                    direc.row_mut(n - 1).copy_from_slice(&direc1);
                }
            }
        }
    }

    let outside: bool = bounds.is_some_and(|b| {
        x.iter().enumerate().any(|(i, &v)| v < b.lb[i] || v > b.ub[i])
    });
    let (status, message) = if halted {
        (99, status_message::CALLBACK)
    } else if outside {
        // More urgent than any budget: the answer is not even feasible.
        (4, status_message::OUT_OF_BOUNDS)
    } else if ev.nfev >= maxfev {
        (1, status_message::MAXFEV)
    } else if iter >= maxiter {
        (2, status_message::MAXITER)
    } else if fval.is_nan() || x.iter().any(|v| v.is_nan()) {
        (3, status_message::NAN)
    } else {
        (0, status_message::SUCCESS)
    };

    let mut res: OptimizeResult = OptimizeResult::new(x, fval, iter, ev.nfev, status, message);
    res.direc = Some(direc);
    res.allvecs = allvecs;
    Ok(res)
}
