//-----------------------------------------------------------------------------#
// ---- CRATES (RUST)
//-----------------------------------------------------------------------------#
use crate::optimize::objective::Bounds;
use crate::optimize::results::{status_message, OptimizeResult};

//-----------------------------------------------------------------------------#
// ---- NELDER-MEAD SIMPLEX METHOD
//-----------------------------------------------------------------------------#
// Derivative-free minimization of `f: R^n → R` by the downhill simplex of
// Nelder and Mead (1965), with the dimension-adaptive coefficients of Gao and
// Han (2012) behind `adaptive`, and box constraints applied by clipping every
// vertex - which is what makes the bounded variant approximate rather than
// exact, since a clipped simplex can collapse onto a face.
//
// Pure Rust: no Python types appear here, so `crate::stats` can minimize a
// closure directly. Everything that needs the interpreter - parsing options,
// warnings, `disp` output - lives in `crate::optimize::minimize`.

// RUST
//-----------------------------------------------------------------------------#
/// Simplex contraction and expansion coefficients.
struct Coeffs {
    rho: f64,
    chi: f64,
    psi: f64,
    sigma: f64,
}

impl Coeffs {
    /// Fixed coefficients, or Gao-Han's dimension-adaptive ones, which keep the
    /// simplex from collapsing prematurely in high dimension.
    fn new(n: usize, adaptive: bool) -> Self {
        if adaptive {
            let dim = n as f64;
            Self { rho: 1.0, chi: 1.0 + 2.0 / dim, psi: 0.75 - 1.0 / (2.0 * dim), sigma: 1.0 - 1.0 / dim }
        } else {
            Self { rho: 1.0, chi: 2.0, psi: 0.5, sigma: 0.5 }
        }
    }
}

/// Options, with the defaults `minimize` applies when the caller gives none.
#[derive(Debug, Clone)]
pub struct NelderMeadOptions {
    /// `None` means "unset"; the pair is resolved as follows:
    /// both unset gives `200n` each, one set leaves the other unlimited.
    pub maxiter: Option<usize>,
    pub maxfev: Option<usize>,
    pub xatol: f64,
    pub fatol: f64,
    pub adaptive: bool,
    /// `(n+1)×n` starting simplex; overrides the one built from `x0`.
    pub initial_simplex: Option<Vec<Vec<f64>>>,
    /// Keep the best vertex of every iteration, returned as `allvecs`.
    pub return_all: bool,
}

impl Default for NelderMeadOptions {
    fn default() -> Self {
        Self {
            maxiter: None,
            maxfev: None,
            xatol: 1e-4,
            fatol: 1e-4,
            adaptive: false,
            initial_simplex: None,
            return_all: false,
        }
    }
}

/// The objective plus its call budget. `call` yields `None` once `maxfev` is
/// spent, which unwinds the current iteration wherever it happens to be - the
/// same control flow as an exception - and it matters because a half-finished
/// iteration still has its simplex re-sorted afterwards.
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

/// Clip `x` into the box, in place.
fn clip(x: &mut [f64], bounds: Option<&Bounds>) {
    if let Some(b) = bounds {
        for (i, xi) in x.iter_mut().enumerate() {
            *xi = xi.max(b.lb[i]).min(b.ub[i]);
        }
    }
}

/// Order the simplex by function value, smallest first, NaN last (NumPy's
/// `argsort` convention). The sort is stable, so vertices that tie keep their
/// relative order.
fn sort_simplex(sim: &mut Vec<Vec<f64>>, fsim: &mut Vec<f64>) {
    let mut idx: Vec<usize> = (0..fsim.len()).collect();
    idx.sort_by(|&a, &b| match (fsim[a].is_nan(), fsim[b].is_nan()) {
        (true, true) => core::cmp::Ordering::Equal,
        (true, false) => core::cmp::Ordering::Greater,
        (false, true) => core::cmp::Ordering::Less,
        (false, false) => fsim[a].partial_cmp(&fsim[b]).unwrap(),
    });
    *sim = idx.iter().map(|&i| core::mem::take(&mut sim[i])).collect();
    *fsim = idx.iter().map(|&i| fsim[i]).collect();
}

/// What one pass of the simplex loop did.
enum Step {
    /// Both tolerances met before any work: stop, reporting success.
    Converged,
    /// A full iteration happened.
    Done,
    /// The evaluation budget ran out part-way through.
    Exhausted,
}

/// One Nelder-Mead iteration: reflect, then expand, contract or shrink.
fn step<F: FnMut(&[f64]) -> f64>(
    ev: &mut Budget<F>, sim: &mut [Vec<f64>], fsim: &mut [f64],
    bounds: Option<&Bounds>, c: &Coeffs, xatol: f64, fatol: f64,
) -> Step {
    let n: usize = sim[0].len();

    // Converged once the simplex is small in both x and f.
    let dx: f64 = sim[1..].iter().flat_map(|v: &Vec<f64>| v.iter().zip(&sim[0]).map(|(a, b)| (a - b).abs()))
        .fold(0.0_f64, f64::max);
    let df: f64 = fsim[1..].iter().map(|f: &f64| (fsim[0] - f).abs()).fold(0.0_f64, f64::max);
    if dx <= xatol && df <= fatol {
        return Step::Converged;
    }

    // Centroid of every vertex but the worst.
    let mut xbar: Vec<f64> = vec![0.0; n];
    for v in sim[..n].iter() {
        for (b, vi) in xbar.iter_mut().zip(v) {
            *b += vi;
        }
    }
    xbar.iter_mut().for_each(|b: &mut f64| *b /= n as f64);

    // The worst vertex, copied: every trial point below is measured from where
    // it was at the start of the iteration, even after `sim[n]` is replaced.
    let worst: Vec<f64> = sim[n].clone();

    // A point on the line through the worst vertex and the centroid.
    let along = |t: f64| -> Vec<f64> {
        let mut p: Vec<f64> = xbar.iter().zip(&worst).map(|(b, w)| (1.0 + t) * b - t * w).collect();
        clip(&mut p, bounds);
        p
    };

    let xr: Vec<f64> = along(c.rho);
    let Some(fxr) = ev.call(&xr) else { return Step::Exhausted };
    let mut shrink: bool = false;

    if fxr < fsim[0] {
        // Better than the best: try stretching further out.
        let xe: Vec<f64> = along(c.rho * c.chi);
        let Some(fxe) = ev.call(&xe) else { return Step::Exhausted };
        if fxe < fxr {
            sim[n] = xe;
            fsim[n] = fxe;
        } else {
            sim[n] = xr;
            fsim[n] = fxr;
        }
    } else if fxr < fsim[n - 1] {
        // Middling: keep the reflection.
        sim[n] = xr;
        fsim[n] = fxr;
    } else if fxr < fsim[n] {
        // Outside contraction.
        let xc = along(c.psi * c.rho);
        let Some(fxc) = ev.call(&xc) else { return Step::Exhausted };
        if fxc <= fxr {
            sim[n] = xc;
            fsim[n] = fxc;
        } else {
            shrink = true;
        }
    } else {
        // Inside contraction: between the centroid and the worst vertex.
        let mut xcc: Vec<f64> = xbar.iter().zip(&worst).map(|(b, w)| (1.0 - c.psi) * b + c.psi * w).collect();
        clip(&mut xcc, bounds);
        let Some(fxcc) = ev.call(&xcc) else { return Step::Exhausted };
        if fxcc < fsim[n] {
            sim[n] = xcc;
            fsim[n] = fxcc;
        } else {
            shrink = true;
        }
    }

    // Nothing worked: pull every vertex towards the best one.
    if shrink {
        let (best, rest) = sim.split_at_mut(1);
        for (j, v) in rest.iter_mut().enumerate() {
            for (vi, bi) in v.iter_mut().zip(&best[0]) {
                *vi = bi + c.sigma * (*vi - bi);
            }
            clip(v, bounds);
            match ev.call(v) {
                Some(value) => fsim[j + 1] = value,
                None => return Step::Exhausted,
            }
        }
    }
    Step::Done
}

/// Build the starting simplex: `x0`, then `x0` with one coordinate stretched by
/// 5% - or set to 0.00025 where it was zero and there is nothing to stretch.
fn initial_simplex(x0: &[f64], bounds: Option<&Bounds>) -> Vec<Vec<f64>> {
    const NONZDELT: f64 = 0.05;
    const ZDELT: f64 = 0.00025;
    let n: usize = x0.len();
    let mut sim: Vec<Vec<f64>> = Vec::with_capacity(n + 1);
    sim.push(x0.to_vec());
    for k in 0..n {
        let mut y: Vec<f64> = x0.to_vec();
        y[k] = if y[k] != 0.0 { (1.0 + NONZDELT) * y[k] } else { ZDELT };
        sim.push(y);
    }
    // With `x0` near an upper bound the stretched vertices can all sit above it,
    // and clipping alone would flatten the simplex onto that face. Reflecting
    // back into the interior first keeps it non-degenerate.
    if let Some(b) = bounds {
        for v in sim.iter_mut() {
            for (i, vi) in v.iter_mut().enumerate() {
                if *vi > b.ub[i] {
                    *vi = 2.0 * b.ub[i] - *vi;
                }
            }
            clip(v, Some(b));
        }
    }
    sim
}

/// Minimize `f` from `x0` without derivatives, by the Nelder-Mead simplex
/// method (Nelder and Mead, 1965; Lagarias et al., 1998), with the adaptive
/// coefficients of Gao and Han (2012) when `opts.adaptive` is set.
///
/// `x0` is ignored, apart from its length, when `opts.initial_simplex` is
/// given. `bounds` are applied by clipping every vertex. `callback` is called
/// after each iteration with the best vertex and its value; returning `true`
/// stops the run with status 99. `allvecs` is filled only when
/// `opts.return_all` is set.
pub fn minimize_neldermead<F, C>(
    f: F, x0: &[f64], bounds: Option<&Bounds>, opts: &NelderMeadOptions, mut callback: C,
) -> OptimizeResult
where
    F: FnMut(&[f64]) -> f64,
    C: FnMut(&[f64], f64) -> bool,
{
    // Start inside the box, as every later vertex will be.
    let mut x0: Vec<f64> = x0.to_vec();
    clip(&mut x0, bounds);

    let mut sim: Vec<Vec<f64>> = match &opts.initial_simplex {
        Some(s) => s.clone(),
        None => initial_simplex(&x0, bounds),
    };
    let n: usize = sim[0].len();

    // Unset budgets become 200n, but only when *both* are unset; setting one
    // alone leaves the other unlimited.
    let (maxiter, maxfev) = match (opts.maxiter, opts.maxfev) {
        (None, None) => (200 * n, 200 * n),
        (None, Some(fe)) => (usize::MAX, fe),
        (Some(it), None) => (it, usize::MAX),
        (Some(it), Some(fe)) => (it, fe),
    };

    // Recorded before the first evaluation, so this entry is the starting
    // vertex itself rather than whichever vertex sorts to the front.
    let mut allvecs: Option<Vec<Vec<f64>>> = opts.return_all.then(|| vec![sim[0].clone()]);

    let mut ev: Budget<F> = Budget { f, nfev: 0, maxfev };
    let mut fsim: Vec<f64> = vec![f64::INFINITY; n + 1];
    for k in 0..=n {
        let vertex: Vec<f64> = sim[k].clone();
        match ev.call(&vertex) {
            Some(v) => fsim[k] = v,
            None => break, // the rest stay +inf and sort to the back
        }
    }
    sort_simplex(&mut sim, &mut fsim);

    let coeffs: Coeffs = Coeffs::new(n, opts.adaptive);
    let mut iterations: usize = 1usize;
    let mut halted: bool = false;

    while ev.nfev < maxfev && iterations < maxiter {
        match step(&mut ev, &mut sim, &mut fsim, bounds, &coeffs, opts.xatol, opts.fatol) {
            Step::Converged => break,
            Step::Done => iterations += 1,
            Step::Exhausted => {} // budget gone: tidy up, then the loop ends
        }
        sort_simplex(&mut sim, &mut fsim);
        if let Some(all) = allvecs.as_mut() {
            all.push(sim[0].clone());
        }
        if callback(&sim[0], fsim[0]) {
            halted = true;
            break;
        }
    }

    let x: Vec<f64> = sim[0].clone();
    let fval: f64 = fsim.iter().copied().fold(f64::INFINITY, f64::min);
    let (status, message) = if halted {
        (99, status_message::CALLBACK)
    } else if ev.nfev >= maxfev {
        (1, status_message::MAXFEV)
    } else if iterations >= maxiter {
        (2, status_message::MAXITER)
    } else {
        (0, status_message::SUCCESS)
    };

    let mut res: OptimizeResult = OptimizeResult::new(x, fval, iterations, ev.nfev, status, message);
    res.final_simplex = Some((sim, fsim));
    res.allvecs = allvecs;
    res
}
