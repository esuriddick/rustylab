//-----------------------------------------------------------------------------#
// ---- CRATES (PYTHON)
//-----------------------------------------------------------------------------#
use pyo3::prelude::*;
use crate::pyerr::{PMFError, PMFResult};
use crate::optimize::pycall::ScalarCtx;
use crate::optimize::results::{RootMethod, RootResults};
use crate::optimize::rootfind::{finish_py, fmt_g};

//-----------------------------------------------------------------------------#
// ---- CRATES (RUST)
//-----------------------------------------------------------------------------#
use core::f64::EPSILON;

// RUST
//-----------------------------------------------------------------------------#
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

            // Setup
            let f1: f64  = fp(x, &args);   funcalls += 1;
            let f2: f64  = fpp(x, &args);  funcalls += 1;

            // No further increment possible
            if f1 == 0.0 {
                return RootResults::failure(x, iters, funcalls, RootMethod::Halley);
            }

            // Guard against a (near-)zero denominator
            let denom: f64 = f1 - 0.5 * f_x * f2 / f1;
            if denom == 0.0 || denom.abs() <= EPSILON * f1.abs() {
                return RootResults::failure(x, iters, funcalls, RootMethod::Halley);
            }

            // Result assessment
            let delta: f64 = f_x / denom;
            if delta.abs() < tol + rtol * x.abs() {
                return RootResults::success(x - delta, iters, funcalls, RootMethod::Halley);
            }

            // Carry state to the next iteration
            x -= delta;
        }
    }

    // 2. Newton–Raphson
    if let Some(fp) = &fprime {
        let mut iters: usize = 0usize;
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

            // Setup
            let f1: f64  = fp(x, &args);   funcalls += 1;

            // No further increment possible
            if f1 == 0.0 {
                return RootResults::failure(x, iters, funcalls, RootMethod::Newton);
            }

            // Result assessment
            let delta: f64 = f_x / f1;
            if delta.abs() < tol + rtol * x.abs() {
                return RootResults::success(x - delta, iters, funcalls, RootMethod::Newton);
            }

            // Carry state to the next iteration
            x -= delta;
        }
    }

    // 3. Secant method — only here do we need the second point / f_prev
    let mut x_prev: f64 = x1.unwrap_or(x0 * (1.0 + 1e-4));
    if x_prev == x0 {
        x_prev = if x0 >= 0.0 {
            1e-4
        } else {
            -1e-4
        };
    }
    let mut f_prev: f64 = func(x_prev, &args); funcalls += 1;
    let mut iters: usize = 0usize;
    loop {
        // Iterations Check
        iters += 1;
        if iters > maxiter {
            return RootResults::failure(x, maxiter, funcalls, RootMethod::Secant);
        }

        // Setup
        let f_x: f64 = func(x, &args); funcalls += 1;
        let denom: f64 = f_x - f_prev;

        // No further increment possible
        if denom == 0.0 {
            return RootResults::failure(x, iters, funcalls, RootMethod::Secant);
        }

        // Result assessment
        let x_new: f64 = x - f_x * (x - x_prev) / denom;
        if (x_new - x).abs() < tol + rtol * x.abs() {
            return RootResults::success(x_new, iters, funcalls, RootMethod::Secant);
        }

        // Carry state to the next iteration
        x_prev = x;
        f_prev = f_x;
        x = x_new;
    }
}

/// Validate what a Python caller passed, and resolve `maxiter` to a count.
/// Kept out of `newton_full`, which Rust callers may drive outside these
/// limits on purpose: `stats::t` takes exactly one Halley step by passing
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
/// derivatives. Raises `ValueError` for `tol <= 0`, `maxiter < 1`, or, for
/// the Secant method, `x1 == x0`.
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