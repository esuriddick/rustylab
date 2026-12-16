//-----------------------------------------------------------------------------#
// ---- CRATES (PYTHON)
//-----------------------------------------------------------------------------#
use pyo3::prelude::*;
use crate::pyerr::{PMFError, PMFResult};
use crate::optimize::pycall::{AnyPoints, ElementCtx, Points, PyNumber, ScalarCtx};
use crate::optimize::rootfind::{fmt_g, nan_error};

//-----------------------------------------------------------------------------#
// ---- CRATES (RUST)
//-----------------------------------------------------------------------------#
use rayon::prelude::*;
use crate::optimize::newton::NewtonScalar;
use crate::optimize::results::RootFlag;
use crate::utils::{broadcast_grain, in_pool};

// RUST
//-----------------------------------------------------------------------------#
/// How an iteration moves on from `p0`. `Del2` evaluates `p1 = g(p0)` and
/// `p2 = g(p1)` and extrapolates from the three with Aitken's Δ² (Steffensen's
/// method); `Iteration` takes `p1` itself.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FixedPointMethod {
    Del2,
    Iteration,
}

impl FixedPointMethod {
    pub fn parse(name: &str) -> PMFResult<Self> {
        match name {
            "del2" => Ok(FixedPointMethod::Del2),
            "iteration" => Ok(FixedPointMethod::Iteration),
            other => Err(PMFError::value(format!(
                "method must be 'del2' or 'iteration', not '{other}'"
            ))),
        }
    }
}

/// What a single run ends with: the last iterate, and why it stopped there.
#[derive(Debug, Clone, Copy)]
pub struct FixedPointRun<T> {
    pub point: T,
    pub flag: RootFlag,
}

/// Aitken's Δ² extrapolation of `p0, p1, p2`, with `d0 = p1 - p0` and
/// `d1 = p2 - p1` the first differences and `d = d1 - d0` the second. It is
/// exact for a `g` that is affine, which is why it converges quadratically
/// where plain iteration is linear, and why it lands even on a repelling fixed
/// point that plain iteration runs away from. The correction is taken from
/// whichever end is nearer the limit (`p2` when the steps shrink, `p0` when
/// they grow), which keeps it, and the rounding it carries, smallest; it is
/// formed as `d·(d/D)` rather than `d²/D`, so that neither overflows nor
/// underflows before the quotient does. A zero `d` puts the three points in
/// arithmetic progression, with nothing to extrapolate from: `p2` is taken as is.
fn del2<T: NewtonScalar>(p0: T, p1: T, p2: T) -> T {
    let d0: T = p1 - p0;
    let d1: T = p2 - p1;
    let d: T = d1 - d0;
    if d == T::ZERO {
        return p2;
    }
    if d1.modulus() <= d0.modulus() {
        p2 - d1 * (d1 / d)
    } else {
        p0 - d0 * (d0 / d)
    }
}

/// The stopping test: the relative change from `p0` to `p` (or `|p|` itself
/// when `p0` is zero) below `xtol`. A NaN never passes.
fn converged<T: NewtonScalar>(p0: T, p: T, xtol: f64) -> bool {
    let change: f64 = if p0 == T::ZERO { p.modulus() } else { (p - p0).modulus() / p0.modulus() };
    change < xtol
}

/// Move `p0` on to `p`, and whether that ends the run.
fn accept<T: NewtonScalar>(p0: &mut T, p: T, xtol: f64) -> Option<RootFlag> {
    let done: bool = converged(*p0, p, xtol);
    *p0 = p;
    done.then_some(RootFlag::Converged)
}

/// `Iteration`'s move to `g1 = g(x)` for every element still running.
/// Returns whether any element still runs.
fn pass_iteration<T: NewtonScalar>(xs: &mut [T], stops: &mut [Option<RootFlag>], g1s: &[T], xtol: f64) -> bool {
    let mut running: bool = false;
    for ((x, s), &g1) in xs.iter_mut().zip(stops.iter_mut()).zip(g1s) {
        if s.is_none() {
            *s = if g1.is_nan() { Some(RootFlag::ValueError) } else { accept(x, g1, xtol) };
            running |= s.is_none();
        }
    }
    running
}

/// `Del2`'s first half: a NaN in `g(x)` stops an element before `g` is
/// evaluated again, and every stopped element goes into the second round at
/// its last point. Returns whether any element still runs.
fn pass_del2_mid<T: NewtonScalar>(xs: &[T], stops: &mut [Option<RootFlag>], g1s: &mut [T]) -> bool {
    let mut running: bool = false;
    for ((&x, s), g1) in xs.iter().zip(stops.iter_mut()).zip(g1s.iter_mut()) {
        if s.is_none() && g1.is_nan() {
            *s = Some(RootFlag::ValueError);
        }
        if s.is_some() {
            *g1 = x;
        } else {
            running = true;
        }
    }
    running
}

/// `Del2`'s second half: Aitken's move from `x`, `g1 = g(x)` and `g2 = g(g1)`
/// for every element still running. Returns whether any element still runs.
fn pass_del2_end<T: NewtonScalar>(
    xs: &mut [T], stops: &mut [Option<RootFlag>], g1s: &[T], g2s: &[T], xtol: f64,
) -> bool {
    let mut running: bool = false;
    for (((x, s), &g1), &g2) in xs.iter_mut().zip(stops.iter_mut()).zip(g1s).zip(g2s) {
        if s.is_none() {
            *s = if g2.is_nan() {
                *x = g1;
                Some(RootFlag::ValueError)
            } else {
                accept(x, del2(*x, g1, g2), xtol)
            };
            running |= s.is_none();
        }
    }
    running
}

/// Iterate `p ← g(p)` from `x0`, accelerated or not according to `method`,
/// over `f64` or `Complex64`, until the change between two iterates passes
/// `converged` or `maxiter` iterations are spent. A NaN from `func` stops the
/// run at the point it was evaluated at, flagged `ValueError`. The steps are
/// shared with `fixed_point_elementwise`; this drives a single run by calling
/// the closure directly, with no allocation.
pub fn fixed_point_full<T, F, Args>(
    func: F, x0: T, args: Args, xtol: f64, maxiter: usize, method: FixedPointMethod,
) -> FixedPointRun<T>
where
    T: NewtonScalar,
    F: Fn(T, &Args) -> T,
{
    let report = |point: T, flag: RootFlag| -> FixedPointRun<T> { FixedPointRun { point, flag } };
    let mut p0: T = x0;

    for _ in 0..maxiter {
        let p1: T = func(p0, &args);
        if p1.is_nan() {
            return report(p0, RootFlag::ValueError);
        }
        let p: T = match method {
            FixedPointMethod::Iteration => p1,
            FixedPointMethod::Del2 => {
                let p2: T = func(p1, &args);
                if p2.is_nan() {
                    return report(p1, RootFlag::ValueError);
                }
                del2(p0, p1, p2)
            }
        };
        if let Some(flag) = accept(&mut p0, p, xtol) {
            return report(p0, flag);
        }
    }
    report(p0, RootFlag::ConvergenceError)
}

/// What an array run ends with: each element's last iterate, and why it
/// stopped there.
pub struct FixedPointRuns<T> {
    pub points: Vec<T>,
    pub flags: Vec<RootFlag>,
}

/// `fixed_point_full` over many starting points at once, one independent run
/// per element. `eval(at, out)` evaluates `func` at every point in `at` into
/// `out`, one call covering every element: one per iteration for `Iteration`,
/// two for `Del2`. Elements that have stopped are passed at their last point,
/// and their values are ignored. Each element ends exactly as
/// `fixed_point_full` from its own start would. Past `T::PAR_MIN_ELEMS` the
/// work between two calls of `eval` runs on the crate pool, with the GIL
/// released; elements are independent, so no split is observable.
pub fn fixed_point_elementwise<T, E>(
    py: Python<'_>, mut eval: E, x0: &[T], xtol: f64, maxiter: usize, method: FixedPointMethod,
) -> FixedPointRuns<T>
where
    T: NewtonScalar,
    E: FnMut(&[T], &mut [T]),
{
    let n: usize = x0.len();
    let parallel: bool = n >= T::PAR_MIN_ELEMS;
    let mut xs: Vec<T> = x0.to_vec();
    let mut g1s: Vec<T> = vec![T::ZERO; n];
    let mut g2s: Vec<T> = if method == FixedPointMethod::Del2 { vec![T::ZERO; n] } else { Vec::new() };
    let mut stops: Vec<Option<RootFlag>> = vec![None; n];

    // `reduce`, not `any`: `any` would stop stepping chunks once one is known
    // to still run
    let either = |a: bool, b: bool| -> bool { a || b };

    let mut running: bool = n > 0;
    let mut iters: usize = 0;
    while running && iters < maxiter {
        iters += 1;
        eval(&xs, &mut g1s);
        running = match method {
            FixedPointMethod::Iteration if parallel => py.detach(|| in_pool(|| {
                let grain: usize = broadcast_grain(n);
                xs.par_chunks_mut(grain).zip(stops.par_chunks_mut(grain)).zip(g1s.par_chunks(grain))
                    .map(|((x, s), g1)| pass_iteration(x, s, g1, xtol))
                    .reduce(|| false, either)
            })),
            FixedPointMethod::Iteration => pass_iteration(&mut xs, &mut stops, &g1s, xtol),
            FixedPointMethod::Del2 => {
                let any_left: bool = if parallel {
                    py.detach(|| in_pool(|| {
                        let grain: usize = broadcast_grain(n);
                        xs.par_chunks(grain).zip(stops.par_chunks_mut(grain)).zip(g1s.par_chunks_mut(grain))
                            .map(|((x, s), g1)| pass_del2_mid(x, s, g1))
                            .reduce(|| false, either)
                    }))
                } else {
                    pass_del2_mid(&xs, &mut stops, &mut g1s)
                };
                if !any_left {
                    break;
                }
                eval(&g1s, &mut g2s);
                if parallel {
                    py.detach(|| in_pool(|| {
                        let grain: usize = broadcast_grain(n);
                        xs.par_chunks_mut(grain).zip(stops.par_chunks_mut(grain))
                            .zip(g1s.par_chunks(grain)).zip(g2s.par_chunks(grain))
                            .map(|(((x, s), g1), g2)| pass_del2_end(x, s, g1, g2, xtol))
                            .reduce(|| false, either)
                    }))
                } else {
                    pass_del2_end(&mut xs, &mut stops, &g1s, &g2s, xtol)
                }
            }
        };
    }

    // Whatever still runs has spent its budget
    let flags: Vec<RootFlag> = stops.into_iter()
        .map(|s: Option<RootFlag>| s.unwrap_or(RootFlag::ConvergenceError))
        .collect();
    FixedPointRuns { points: xs, flags }
}

// PYTHON
//-----------------------------------------------------------------------------#
/// The `RuntimeError` a run that spent its budget becomes.
/// `value` is the last iterate, a number or an array, written by `str`.
fn not_converged(maxiter: usize, value: &Bound<'_, PyAny>) -> PMFError {
    match value.str() {
        Ok(v) => PMFError::runtime(format!(
            "Failed to converge after {maxiter} iterations, value is {v}"
        )),
        Err(e) => e.into(),
    }
}

/// One Python call to `fixed_point`: the callable and the settings, gathered
/// so that the real and the complex runs share one body.
struct FixedPointCall<'a, 'py> {
    py: Python<'py>,
    func: &'a Bound<'py, PyAny>,
    args: Option<&'a Bound<'py, PyAny>>,
    xtol: f64,
    maxiter: usize,
    method: FixedPointMethod,
}

impl<'a, 'py> FixedPointCall<'a, 'py> {
    fn solve<T: NewtonScalar + PyNumber>(&self, x0: Points<T>) -> PMFResult<Py<PyAny>> {
        match x0.shape {
            None => self.scalar(x0.values[0]),
            Some(shape) => self.elementwise(&x0.values, shape),
        }
    }

    fn scalar<T: NewtonScalar + PyNumber>(&self, x0: T) -> PMFResult<Py<PyAny>> {
        let ctx: ScalarCtx<'py> = ScalarCtx::new(self.py, self.args)?;
        let run: FixedPointRun<T> = {
            let ctx: &ScalarCtx<'py> = &ctx;
            let func_rust = |x: T, _: &()| -> T { ctx.scalar(self.func, x) };
            fixed_point_full(func_rust, x0, (), self.xtol, self.maxiter, self.method)
        };

        // A callback's own exception first: the NaN it left behind is not `func`'s
        if let Some(err) = ctx.take_err() {
            return Err(err);
        }
        let point: Bound<'py, PyAny> = run.point.to_py(self.py);
        match run.flag {
            RootFlag::Converged => Ok(point.unbind()),
            RootFlag::ValueError => Err(nan_error(&point)),
            RootFlag::ConvergenceError => Err(not_converged(self.maxiter, &point)),
        }
    }

    /// A callback's exception first, then a NaN at any element as in the
    /// scalar case, then an error if any element did not converge.
    fn elementwise<T: NewtonScalar + PyNumber>(&self, x0: &[T], shape: Vec<usize>) -> PMFResult<Py<PyAny>> {
        let ctx: ElementCtx<'py> = ElementCtx::new(self.py, self.args, shape)?;
        let runs: FixedPointRuns<T> = {
            let ctx: &ElementCtx<'py> = &ctx;
            let eval = |x: &[T], out: &mut [T]| ctx.values_into(self.func, x, out);
            fixed_point_elementwise(self.py, eval, x0, self.xtol, self.maxiter, self.method)
        };
        if let Some(err) = ctx.take_err() {
            return Err(err);
        }
        if let Some(i) = runs.flags.iter().position(|&f: &RootFlag| f == RootFlag::ValueError) {
            return Err(nan_error(&runs.points[i].to_py(self.py)));
        }
        let points: Bound<'py, PyAny> = ctx.array(&runs.points)?;
        if runs.flags.iter().any(|&f: &RootFlag| f != RootFlag::Converged) {
            return Err(not_converged(self.maxiter, &points));
        }
        Ok(points.unbind())
    }
}

/// # Fixed-Point Iteration [fixed_point]
/// Finds a fixed point of a scalar function, a point `x` where
/// `func(x, *args) == x`, by iterating `x ← func(x)` from `x0`, by default
/// accelerated with Aitken's Δ² process (Steffensen's method).
///
/// - `method = 'del2'`: each iteration evaluates `p1 = func(p0)` and
///   `p2 = func(p1)`, then moves to Aitken's extrapolate
///   `p2 - (p2 - p1)**2 / ((p2 - p1) - (p1 - p0))` (the same point written from
///   `p0` when the steps grow), or to `p2` where that denominator is zero.
///   Convergence is quadratic near a fixed point where the slope of `func` is
///   not `1`, and the run can land even on a repelling fixed point that plain
///   iteration runs away from.
/// - `method = 'iteration'`: each iteration moves to `func(p0)`. Convergence is
///   linear, at the rate of `|func'|` at the fixed point, which must be below `1`.
///
/// The run stops once the relative change between two iterates,
/// `|p - p0| / |p0|` (`|p|` when `p0` is zero), is below `xtol`.
///
/// A complex `x0` runs the same iteration in the complex plane, with `|x|` the
/// modulus. An array `x0` is solved elementwise: each element is a problem of
/// its own, ending exactly as a scalar start from it would, while `func` is
/// called with an array of every element's current point in `x0`'s shape (a
/// flat list without NumPy), once per iteration for `'iteration'` and twice
/// for `'del2'`. A callback written with NumPy therefore broadcasts against
/// arrays in `args`. Elements that have stopped are passed at their last
/// point, and what is returned for them is ignored.
///
/// ## Arguments
/// * `func` — The function whose fixed point is sought: `func(x, *args)`.
/// * `x0` — Initial guess: a real or complex number, or an array of them.
/// * `args` — Extra arguments passed to `func`. Accepts a scalar, tuple, or
///            list (default: `None`).
/// * `xtol` — Relative tolerance on the change between two iterates; must be
///            positive (default: `1e-12`).
/// * `maxiter` — Maximum number of iterations; must be at least `1`
///               (default: `500`).
/// * `method` — `'del2'` for Steffensen's method with Aitken's Δ², or
///              `'iteration'` for plain fixed-point iteration
///              (default: `'del2'`).
///
/// ## Returns
/// The fixed point as `float` (`complex` for a complex start), or, for an
/// array `x0`, an array of fixed points of its shape (a flat list without
/// NumPy). Raises `RuntimeError` when the run does not converge within
/// `maxiter` iterations (for an array `x0`, when any element does not), with
/// the last iterate in the message. Raises `TypeError` for an `x0` that is not
/// a number or an array of numbers, and `ValueError` for `xtol <= 0`,
/// `maxiter < 1`, an unknown `method`, a callback that returns complex values
/// from a real start or an array of the wrong shape, or if `func` returns NaN.
///
/// ## Notes
/// The stopping test is relative, so a fixed point at `0` is only reached
/// through an iterate that is exactly `0`: plain iteration of `x / 2` never
/// converges, while `'del2'` extrapolates onto `0` in one step.
/// In an array run, each element stops as soon as it converges, independently
/// of the others. A NaN from `func` raises at once rather than after `maxiter`
/// iterations.
///
/// ## Examples
/// ```
/// >>> import math
/// >>> from rustylab.optimize import fixed_point
///
/// >>> fixed_point(math.cos, 1.0)
/// 0.7390851332151607
/// >>> round(fixed_point(math.cos, 1.0, method="iteration"), 6)   # 70 calls instead of 10
/// 0.739085
///
/// >>> fixed_point(lambda x: 2 * x + 1, 0.0)                      # a repelling fixed point
/// -1.0
/// >>> fixed_point(lambda x: 2 * x + 1, 0.0, method="iteration", maxiter=5)
/// Traceback (most recent call last):
///     ...
/// RuntimeError: Failed to converge after 5 iterations, value is 31.0
///
/// >>> import numpy as np
/// >>> a = np.array([2.0, 6.0, 12.0])
/// >>> points = fixed_point(lambda x, a: np.sqrt(x + a), np.zeros(3), args=(a,))
/// >>> np.allclose(points, [2.0, 3.0, 4.0])
/// True
/// ```
///
/// ## References
/// * [On Bernoulli's Numerical Solution of Algebraic Equations](https://doi.org/10.1017/S0370164600022070)
/// * [Remarks on Iteration](https://doi.org/10.1080/03461238.1933.10419209)
/// * [Fixed-point iteration](https://en.wikipedia.org/wiki/Fixed-point_iteration)
/// * [Aitken's delta-squared process](https://en.wikipedia.org/wiki/Aitken%27s_delta-squared_process)
/// * [Steffensen's method](https://en.wikipedia.org/wiki/Steffensen%27s_method)
#[pyfunction(name = "fixed_point")]
#[pyo3(signature = (
    func,
    x0,
    args = None,
    xtol = 1e-12,
    maxiter = 500,
    method = "del2"
))]
pub fn fixed_point_py<'py>(
    py: Python<'py>,
    func: Bound<'py, PyAny>,
    x0: Bound<'py, PyAny>,
    args: Option<Bound<'py, PyAny>>,
    xtol: f64,
    maxiter: i64,
    method: &str,
) -> PMFResult<Py<PyAny>> {
    // The relative test is strict, so a non-positive (or NaN) `xtol` could
    // never be met
    if xtol.is_nan() || xtol <= 0.0 {
        return Err(PMFError::value(format!("xtol too small ({} <= 0)", fmt_g(xtol))));
    }
    if maxiter < 1 {
        return Err(PMFError::value("maxiter must be greater than 0"));
    }
    let method: FixedPointMethod = FixedPointMethod::parse(method)?;

    let call: FixedPointCall<'_, 'py> = FixedPointCall {
        py, func: &func, args: args.as_ref(), xtol, maxiter: maxiter as usize, method,
    };
    match AnyPoints::parse(py, &x0)? {
        AnyPoints::Real(x0) => call.solve(x0),
        AnyPoints::Complex(x0) => call.solve(x0),
    }
}
