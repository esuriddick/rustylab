//-----------------------------------------------------------------------------#
// ---- CRATES (PYTHON)
//-----------------------------------------------------------------------------#
use pyo3::prelude::*;
use pyo3::types::PyTuple;
use pyo3::PyAny;
use crate::pyerr::{PMFError, PMFResult};
use crate::optimize::results::{RootMethod, RootResults};

//-----------------------------------------------------------------------------#
// ---- CRATES (RUST)
//-----------------------------------------------------------------------------#
use core::{f64::EPSILON, cell::Cell};
use std::rc::Rc;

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

            // Setup
            let f_x: f64 = func(x, &args); funcalls += 1;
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

            // Setup
            let f_x: f64 = func(x, &args); funcalls += 1;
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
/// * `tol` — Absolute tolerance for convergence (default: `1e-12`).
/// * `maxiter` — Maximum number of iterations (default: `100`).
/// * `fprime2` — Second derivative of `func`, enables Halley's method (optional).
/// * `x1` — Second initial guess for the Secant method (optional).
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
/// `function_calls`, `converged`, `flag` and `method`.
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
pub fn newton_py(
    py: Python<'_>,
    func: Py<PyAny>,
    x0: f64,
    fprime: Option<Py<PyAny>>,
    args: Option<Py<PyAny>>,
    tol: f64,
    maxiter: usize,
    fprime2: Option<Py<PyAny>>,
    x1: Option<f64>,
    rtol: f64,
    full_output: bool,
    disp: bool,
) -> PMFResult<Py<PyAny>> {
 
    // Normalize args
    let args_vec: Vec<Py<PyAny>> = match &args {
        None => vec![],
        Some(a) => {
            let bound: &Bound<'_, PyAny> = a.bind(py);
            match bound.try_iter() {
                Ok(seq) => seq.map(|item: Result<Bound<'_, PyAny>, PyErr>| item.map(Bound::unbind)).collect::<PyResult<_>>()?,
                Err(_) => vec![a.clone_ref(py)],
            }
        }
    };
 
    // Shared error slot: if any Python call fails, we store the error here
    // and return a dummy value; after newton returns we check and propagate it.
    // The exception itself is kept, not its text, so a user's `ZeroDivisionError`
    // surfaces as a `ZeroDivisionError`.
    let py_err: Rc<Cell<Option<PMFError>>> = Rc::new(Cell::new(None));
 
    // Fast flag to short-circuit callbacks once a Python error has occurred, so
    // we don't keep re-entering the interpreter with NaN for the remaining
    // iterations (up to ~2*maxiter wasted calls otherwise).
    let py_failed: Rc<Cell<bool>> = Rc::new(Cell::new(false));
 
    // Helper: call a Python callable with (x, *args_vec)
    let call_py = {
        let py_err: Rc<Cell<Option<PMFError>>>    = Rc::clone(&py_err);
        let py_failed: Rc<Cell<bool>> = Rc::clone(&py_failed);
        Rc::new(move |callable: &Py<PyAny>, x: f64| -> f64 {
            // A previous callback already failed — do not call Python again.
            if py_failed.get() {
                return f64::NAN;
            }
 
            let result: Result<f64, PMFError> = (|| -> PMFResult<f64> {
                let mut items: Vec<Py<PyAny>> = Vec::with_capacity(1 + args_vec.len());
                items.push(x.into_pyobject(py)?.into_any().unbind());
                items.extend(args_vec.iter().map(|a: &Py<PyAny>| a.clone_ref(py)));
                let full_args: Bound<'_, PyTuple> = PyTuple::new(py, items)?;
                let fx: Py<PyAny> = callable.call1(py, full_args)?;
                fx.extract::<f64>(py).map_err(|_| PMFError::value(
                    "The user-provided function must return a scalar value."
                ))
            })();
 
            match result {
                Ok(v)  => v,
                Err(e) => {
                    // Store the first error and stop further Python calls.
                    py_err.set(Some(e));
                    py_failed.set(true);
                    f64::NAN
                }
            }
        })
    };
 
    let call_py_fp  = Rc::clone(&call_py);
    let call_py_fpp = Rc::clone(&call_py);
    let py_err_check: Rc<Cell<Option<PMFError>>> = Rc::clone(&py_err);
 
    let func_rust    = move |x: f64, _: &()| -> f64 { call_py(&func, x) };
    let fprime_rust  = fprime.map( |fp: Py<PyAny>|  move |x: f64, _: &()| -> f64 { call_py_fp(&fp,   x) });
    let fprime2_rust = fprime2.map(|fpp: Py<PyAny>| move |x: f64, _: &()| -> f64 { call_py_fpp(&fpp, x) });
 
    let result: RootResults = newton_full(
        func_rust,
        x0,
        fprime_rust,
        (),
        tol,
        maxiter,
        fprime2_rust,
        x1,
        rtol,
    );
 
    // Propagate the first Python error, if any occurred during the iterations.
    // This precedes the convergence check: a run that aborted because a callback
    // raised has not "failed to converge", it has failed outright, and the
    // callback's own message is the useful one.
    if let Some(err) = py_err_check.take() {
        return Err(err);
    }

    // `disp` outranks `full_output`: asking for diagnostics does not
    // suppress the exception.
    if disp && !result.is_converged() {
        return Err(PMFError::convergence(
            "Convergence not achieved", Some(result.iterations), Some(result.root)
        ));
    }

    if full_output {
        let root: f64 = result.root;
        return Ok((root, result).into_pyobject(py)?.into_any().unbind());
    }
    Ok(result.root.into_pyobject(py)?.into_any().unbind())
}