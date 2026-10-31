//-----------------------------------------------------------------------------#
// ---- CRATES (PYTHON)
//-----------------------------------------------------------------------------#
use pyo3::prelude::*;
use crate::pyerr::{PMFError, PMFResult};
use crate::optimize::pycall::ScalarCtx;
use crate::optimize::results::{RootMethod, RootResults};
use crate::optimize::rootfind::{finish_py, fmt_g};

// RUST
//-----------------------------------------------------------------------------#
/// How far the point a step lands on may still be from the root, as a
/// multiple of the step. Near a simple root the steps shrink quadratically
/// and the step itself bounds the error: `1`. Near a repeated root they
/// shrink linearly, by a ratio `ρ` (about `(m - 1)/m` for Newton at a root of
/// multiplicity `m`), and `ρ/(1 - ρ)` steps' worth of error is still to go:
/// twice the step for a triple root. Read off two consecutive steps in the
/// same direction, the shape linear convergence takes; never below `1`, so
/// the stopping test can only get stricter.
fn remaining_error_factor(step: f64, prev_step: f64) -> f64 {
    if prev_step == 0.0 || step.is_sign_negative() != prev_step.is_sign_negative() {
        return 1.0;
    }
    let ratio: f64 = step.abs() / prev_step.abs();
    if ratio < 1.0 { (ratio / (1.0 - ratio)).max(1.0) } else { 1.0 }
}

pub fn newton_full<F, FP, FPP, Args>(
    func: F, x0: f64, fprime: Option<FP>, args: Args,
    tol: f64, maxiter: usize, fprime2: Option<FPP>,
    x1: Option<f64>, rtol: f64,
) -> RootResults
where
    F:   Fn(f64, &Args) -> f64,
    FP:  Fn(f64, &Args) -> f64,
    FPP: Fn(f64, &Args) -> f64,
{
    // Setup
    let mut x: f64 = x0;
    let mut funcalls: usize = 0;

    // 1. Halley's method
    if let (Some(fp), Some(fpp)) = (&fprime, &fprime2) {
        let mut iters: usize = 0usize;
        let mut prev_delta: f64 = 0.0;
        loop {
            // Iterations Check — `iters` has not been spent yet, so the budget
            // that was actually consumed is `maxiter`.
            iters += 1;
            if iters > maxiter {
                return RootResults::failure(x, maxiter, funcalls, RootMethod::Halley);
            }

            // `x` is an exact root: stop before paying for the derivatives.
            // This iteration took no step, so it is not counted.
            let f_x: f64 = func(x, &args); funcalls += 1;
            if f_x == 0.0 {
                return RootResults::success(x, iters - 1, funcalls, RootMethod::Halley);
            }
            // NaN: nothing to step from, so stop here rather than iterate on it
            if f_x.is_nan() {
                return RootResults::value_error(x, iters - 1, funcalls, RootMethod::Halley);
            }

            // Setup
            let f1: f64  = fp(x, &args);   funcalls += 1;
            let f2: f64  = fpp(x, &args);  funcalls += 1;

            // No further increment possible
            if f1 == 0.0 || !f1.is_finite() {
                return RootResults::failure(x, iters, funcalls, RootMethod::Halley);
            }

            // Halley's step is the Newton step divided by `1 - adj`, where
            // `adj = f·f''/(2·f'²)` is built from ratios: the product `f·f''`
            // overflows long before the step does. The correction is applied
            // only while `|adj| < 1`; beyond that it would reverse the step
            // (`adj > 1`) or blow it up (`adj → 1`), and the plain Newton step is
            // the safer move. A NaN `f''` falls back the same way.
            let newton_step: f64 = f_x / f1;
            let adj: f64 = 0.5 * newton_step * (f2 / f1);
            let delta: f64 = if adj.abs() < 1.0 { newton_step / (1.0 - adj) } else { newton_step };
            if !delta.is_finite() {
                return RootResults::failure(x, iters, funcalls, RootMethod::Halley);
            }

            // Result assessment — on the error the step leaves behind, which
            // near a repeated root is a multiple of the step itself
            if delta.abs() * remaining_error_factor(delta, prev_delta) < tol + rtol * x.abs() {
                return RootResults::success(x - delta, iters, funcalls, RootMethod::Halley);
            }

            // Carry state to the next iteration
            prev_delta = delta;
            x -= delta;
        }
    }

    // 2. Newton–Raphson
    if let Some(fp) = &fprime {
        let mut iters: usize = 0usize;
        let mut prev_delta: f64 = 0.0;
        loop {
            // Iterations Check
            iters += 1;
            if iters > maxiter {
                return RootResults::failure(x, maxiter, funcalls, RootMethod::Newton);
            }

            // `x` is an exact root: stop before paying for the derivative.
            // This iteration took no step, so it is not counted.
            let f_x: f64 = func(x, &args); funcalls += 1;
            if f_x == 0.0 {
                return RootResults::success(x, iters - 1, funcalls, RootMethod::Newton);
            }
            // NaN: nothing to step from, so stop here rather than iterate on it
            if f_x.is_nan() {
                return RootResults::value_error(x, iters - 1, funcalls, RootMethod::Newton);
            }

            // Setup
            let f1: f64  = fp(x, &args);   funcalls += 1;

            // No further increment possible — an infinite derivative included,
            // whose zero step would otherwise read as convergence
            let delta: f64 = f_x / f1;
            if f1 == 0.0 || !f1.is_finite() || !delta.is_finite() {
                return RootResults::failure(x, iters, funcalls, RootMethod::Newton);
            }

            // Result assessment — on the error the step leaves behind, which
            // near a repeated root is a multiple of the step itself
            if delta.abs() * remaining_error_factor(delta, prev_delta) < tol + rtol * x.abs() {
                return RootResults::success(x - delta, iters, funcalls, RootMethod::Newton);
            }

            // Carry state to the next iteration
            prev_delta = delta;
            x -= delta;
        }
    }

    // 3. Secant method — only here do we need the second point / f_prev. The
    // default second point steps away from `x0` both relatively and
    // absolutely: a purely relative step vanishes for a tiny `x0`, and the two
    // values of `f` are then identical.
    let mut x_prev: f64 = x1.filter(|&x1: &f64| x1 != x0).unwrap_or_else(|| {
        let p: f64 = x0 * (1.0 + 1e-4);
        p + if p >= 0.0 { 1e-4 } else { -1e-4 }
    });
    let mut f_prev: f64 = func(x_prev, &args); funcalls += 1;
    if f_prev.is_nan() {
        return RootResults::value_error(x_prev, 0, funcalls, RootMethod::Secant);
    }
    // The second point is an exact root: nothing to iterate on. Caught here,
    // before `f_x - f_prev` can vanish because `f(x0)` happens to be zero too.
    if f_prev == 0.0 {
        return RootResults::success(x_prev, 0, funcalls, RootMethod::Secant);
    }
    // An infinite `f_prev` turns every step into `x·(f_x / ∞) = 0`, which the
    // step test would read as convergence at `x0`.
    if f_prev.is_infinite() {
        return RootResults::failure(x, 0, funcalls, RootMethod::Secant);
    }
    let mut iters: usize = 0usize;
    let mut prev_step: f64 = 0.0;
    loop {
        // Iterations Check
        iters += 1;
        if iters > maxiter {
            return RootResults::failure(x, maxiter, funcalls, RootMethod::Secant);
        }

        // Setup
        let f_x: f64 = func(x, &args); funcalls += 1;
        if f_x.is_nan() {
            return RootResults::value_error(x, iters - 1, funcalls, RootMethod::Secant);
        }
        let denom: f64 = f_x - f_prev;

        // No further increment possible
        if denom == 0.0 {
            return RootResults::failure(x, iters, funcalls, RootMethod::Secant);
        }

        // Result assessment — the ratio of `f` values is formed first, so the
        // step neither overflows for huge `f` nor underflows for tiny `f`. The
        // test is on the error the step leaves behind, which near a repeated
        // root is a multiple of the step itself.
        let x_new: f64 = x - (x - x_prev) * (f_x / denom);
        if !x_new.is_finite() {
            return RootResults::failure(x, iters, funcalls, RootMethod::Secant);
        }
        let step: f64 = x_new - x;
        if step.abs() * remaining_error_factor(step, prev_step) < tol + rtol * x.abs() {
            return RootResults::success(x_new, iters, funcalls, RootMethod::Secant);
        }

        // Carry state to the next iteration
        x_prev = x;
        f_prev = f_x;
        x = x_new;
        prev_step = step;
    }
}

/// Validate what a Python caller passed, and resolve `maxiter` to a count.
/// Kept out of `newton_full`, which Rust callers may drive outside these
/// limits on purpose: `stats::prob_dists::t` takes exactly one Halley step by passing
/// `tol = 0` and `maxiter = 1`. `maxiter` arrives signed, so that a negative
/// value gets this message rather than an `OverflowError`.
pub fn check_inputs(tol: f64, maxiter: i64, x0: f64, x1: Option<f64>, secant: bool) -> PMFResult<usize> {
    // A non-positive `tol` could only be met by a step of exactly zero
    if tol <= 0.0 {
        return Err(PMFError::value(format!("tol too small ({} <= 0)", fmt_g(tol))));
    }
    if maxiter < 1 {
        return Err(PMFError::value("maxiter must be greater than 0"));
    }
    // A second guess equal to the first gives the secant method no slope
    if secant && x1 == Some(x0) {
        return Err(PMFError::value("x1 and x0 must be different"));
    }
    Ok(maxiter as usize)
}

// PYTHON
//-----------------------------------------------------------------------------#
/// # Newton-Raphson Method [newton]
/// Finds a root of a scalar function using Newton-Raphson, Halley's, or the
/// Secant method, depending on which derivatives are supplied.
///
/// - If `fprime` and `fprime2` are both provided: **Halley's method**.
/// - If only `fprime` is provided: **Newton-Raphson**.
/// - If neither is provided: **Secant method**.
///
/// The run stops once the step, scaled by an estimate of the error still to
/// go, is below `tol + rtol * |x|`. Near a simple root that estimate is the
/// step itself; near a repeated root, where convergence slows to linear, it
/// is a multiple of the step read off the last two, so the root returned is
/// within the tolerance rather than a few times outside it. That holds while
/// `f` is computed accurately near the root: where rounding noise dominates
/// it (`x**3 - 3*x**2 + 3*x - 1` around `1`, say), the steps carry no
/// information and a run can report convergence far outside the tolerance.
///  
/// ## Arguments
/// * `func` — The function whose root is sought: `f(x, *args) -> f64`.
/// * `x0` — Initial guess.
/// * `fprime` — First derivative of `func` (optional).
/// * `args` — Extra arguments passed to `func`, `fprime`, and `fprime2`.
///            Accepts a scalar, tuple, or list (default: `None`).
/// * `tol` — Absolute tolerance for convergence; must be positive
///           (default: `1e-12`).
/// * `maxiter` — Maximum number of iterations; must be at least `1`
///               (default: `100`).
/// * `fprime2` — Second derivative of `func`, enables Halley's method (optional).
/// * `x1` — Second initial guess for the Secant method; must differ from `x0`
///          (optional).
/// * `rtol` — Relative tolerance for convergence (default: `8.881784197001252e-16`).
/// * `full_output` — If `True`, returns `(root, RootResults)` instead of just
///                   the root (default: `False`). Pair it with `disp = False`:
///                   with `disp = True` a non-converged run still raises, so
///                   the result object is never reached.
/// * `disp` — If `True`, raises `RuntimeError` on failure to converge (default: `True`).
/// 
/// ## Returns
/// The root of `func` as `f64`, or `(root, RootResults)` when
/// `full_output = True`. `RootResults` exposes `root`, `iterations`,
/// `function_calls`, `converged`, `flag` and `method`. When `func` is exactly
/// zero at an iterate, Newton and Halley stop there without evaluating the
/// derivatives. Raises `ValueError` for `tol <= 0`, `maxiter < 1`, for the
/// Secant method `x1 == x0`, or if `func` returns NaN.
/// 
/// ## Examples
/// ```
/// >>> from rustylab.optimize import newton
/// 
/// >>> def f(x):
/// ...     return (x**3 - 1)
/// 
/// >>> newton(f, 1.5)
/// 1.0
/// 
/// >>> newton(f, 1.5, fprime=lambda x: 3 * x**2)
/// 1.0
///
/// >>> newton(f, 1.5, fprime=lambda x: 3 * x**2, fprime2=lambda x: 6 * x)
/// 1.0
/// 
/// >>> root, info = newton(f, 1.5, maxiter=2, full_output=True, disp=False)
/// >>> info.converged
/// False
/// >>> info.flag
/// 'convergence error'
/// >>> info.method
/// 'secant'
/// ```
/// 
/// ## References
/// * [Historical Development of the Newton–Raphson Method](https://doi.org/10.1137/1037125)
/// * [On the Geometry of Halley's Method](https://doi.org/10.2307/2975033)
/// * [An Introduction to Numerical Analysis, Chapter 1](https://doi.org/10.1017/CBO9780511801181)
/// * [Newton–Raphson method](https://en.wikipedia.org/wiki/Newton%27s_method)
/// * [Halley's method](https://en.wikipedia.org/wiki/Halley%27s_method)
/// * [Secant method](https://en.wikipedia.org/wiki/Secant_method)
#[pyfunction(name = "newton")]
#[pyo3(signature = (
    func,
    x0,
    fprime = None,
    args = None,
    tol = 1e-12,
    maxiter = 100,
    fprime2 = None,
    x1 = None,
    rtol = 8.881784197001252e-16,
    full_output = false,
    disp = true
))]
pub fn newton_py<'py>(
    py: Python<'py>,
    func: Bound<'py, PyAny>,
    x0: f64,
    fprime: Option<Bound<'py, PyAny>>,
    args: Option<Bound<'py, PyAny>>,
    tol: f64,
    maxiter: i64,
    fprime2: Option<Bound<'py, PyAny>>,
    x1: Option<f64>,
    rtol: f64,
    full_output: bool,
    disp: bool,
) -> PMFResult<Py<PyAny>> {
    let maxiter: usize = check_inputs(tol, maxiter, x0, x1, fprime.is_none())?;
    let ctx: ScalarCtx<'py> = ScalarCtx::new(py, args.as_ref())?;

    // The callbacks go over as plain closures; the first exception any of them
    // raises is stored in `ctx`, and `finish_py` re-raises it with its own
    // type intact.
    let result: RootResults = {
        let ctx: &ScalarCtx<'py> = &ctx;
        let func_rust    = |x: f64, _: &()| -> f64 { ctx.scalar(&func, x) };
        let fprime_rust  = fprime.as_ref().map( |fp: &Bound<'py, PyAny>|  move |x: f64, _: &()| -> f64 { ctx.scalar(fp, x) });
        let fprime2_rust = fprime2.as_ref().map(|fpp: &Bound<'py, PyAny>| move |x: f64, _: &()| -> f64 { ctx.scalar(fpp, x) });
        newton_full(func_rust, x0, fprime_rust, (), tol, maxiter, fprime2_rust, x1, rtol)
    };

    finish_py(py, &ctx, result, full_output, disp)
}