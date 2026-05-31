//-----------------------------------------------------------------------------#
// ---- CRATES (PYTHON)
//-----------------------------------------------------------------------------#
use pyo3::prelude::*;
use pyo3::types::PyTuple;
use pyo3::PyAny;
use crate::pyerr::{PMFError, PMFResult};

//-----------------------------------------------------------------------------#
// ---- NEWTON-RAPHSON, HALLEY'S AND SECANT METHODS
//-----------------------------------------------------------------------------#
use core::f64::EPSILON;
use core::cell::Cell;
use std::rc::Rc;

// RUST
//-----------------------------------------------------------------------------#
pub fn newton<F, FP, FPP, Args>(
    func: F,
    x0: f64,
    fprime: Option<FP>,
    args: Args,
    tol: f64,
    maxiter: usize,
    fprime2: Option<FPP>,
    x1: Option<f64>,
    rtol: f64,
    disp: bool
) -> PMFResult<f64>
where
    F:   Fn(f64, &Args) -> f64,
    FP:  Fn(f64, &Args) -> f64,
    FPP: Fn(f64, &Args) -> f64,
{
    // Engine
    let result: f64;
    let mut x: f64 = x0;
    let mut x_prev: f64 = x1.unwrap_or(x0 * (1.0 + 1e-4));
    let mut f_prev: f64 = func(x_prev, &args);
    
    // Iterations
    let mut iters: usize = 0usize;
    loop {
        // Update iterations counter
        iters += 1;

        // Check whether we have surpassed the loop maximum number of iterations
        if iters > maxiter {
            if disp == true {
                return Err(PMFError::convergence("Convergence not achieved", Some(iters), Some(x)));
            } else {
                break result = x;
            }
        }

        // Define function
        let f_x: f64 = func(x, &args);

        // -------------------------
        // 1. Halley's method
        // -------------------------
        if let (Some(fp), Some(fpp)) = (&fprime, &fprime2) {
            // Calculate first and second derivative
            let f1: f64 = fp(x, &args);
            let f2: f64 = fpp(x, &args);

            // Check whether no further increment is possible
            if f1 == 0.0 {
                if disp == true {
                    return Err(PMFError::convergence("Convergence not achieved", Some(iters), Some(x)));
                } else {
                    break result = x;
                }
            }

            // Calculate update of the guess and check whether denom is not 0
            let denom: f64 = f1 - 0.5 * f_x * f2 / f1;
            if denom == 0.0 || denom.abs() <= EPSILON * f1.abs(){
                if disp == true {
                    return Err(PMFError::convergence("Convergence not achieved", Some(iters), Some(x)));
                } else {
                    break result = x;
                }
            }
            let delta: f64 = f_x / denom;

            // Check whether update is no longer relevant
            if f_x.abs() < tol || delta.abs() < tol + rtol * x.abs() {
                break result = x - delta;
            }

            // Update guess
            x -= delta;
            continue;
        }

        // -------------------------
        // 2. Newton–Raphson
        // -------------------------
        if let Some(fp) = &fprime {
            // Calculate first derivative
            let f1: f64 = fp(x, &args);

            // Check whether no further increment is possible
            if f1 == 0.0 {
                if disp == true {
                    return Err(PMFError::convergence("Convergence not achieved", Some(iters), Some(x)));
                } else {
                    break result = x;
                }
            }

            // Calculate update of the guess
            let delta: f64 = f_x / f1;

            // Check whether update is no longer relevant
            if f_x.abs() < tol || delta.abs() < tol + rtol * x.abs() {
                break result = x - delta;
            }

            // Update guess
            x -= delta;
            continue;
        }

        // -------------------------
        // 3. Secant method
        // -------------------------
        // Calculate update of the guess
        let denom: f64 = f_x - f_prev;

        // Check whether no further increment is possible
        if denom == 0.0 {
            if disp == true {
                return Err(PMFError::convergence("Convergence not achieved", Some(iters), Some(x)));
            } else {
                break result = x;
            }
        }

        // Update guess
        let x_new: f64 = x - f_x * (x - x_prev) / denom;

        // Check whether any further update is required
        if (x_new - x).abs() < tol + rtol * x.abs() {
            break result = x_new;
        }

        // Updates values for following iterations
        x_prev = x;
        f_prev = f_x;
        x = x_new;
    }

    // Output(s)
    return Ok(result);
}

// PYTHON
//-----------------------------------------------------------------------------#
/// # newton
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
///               Accepts a scalar, tuple, or list (default: `None`).
/// * `tol` — Absolute tolerance for convergence (default: `1e-12`).
/// * `maxiter` — Maximum number of iterations (default: `100`).
/// * `fprime2` — Second derivative of `func`, enables Halley's method (optional).
/// * `x1` — Second initial guess for the Secant method (optional).
/// * `rtol` — Relative tolerance for convergence (default: `0.0`).
/// * `disp` — If `True`, raises `RuntimeError` on failure to converge (default: `True`).
/// 
/// ## Returns
/// The root of `func` as `f64`.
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
    rtol = 0.0,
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
    disp: bool,
) -> PMFResult<f64> {

    // Normalize args
    let args_vec: Vec<Py<PyAny>> = match &args {
        None => vec![],
        Some(a) => {
            let bound = a.bind(py);
            if let Ok(seq) = bound.try_iter() {
                seq.map(|item| item.unwrap().unbind()).collect()
            } else {
                vec![a.clone_ref(py)]
            }
        }
    };

    // Shared error slot: if any Python call fails, we store the error here
    // and return a dummy value; after newton returns we check and propagate it
    let py_err: Rc<Cell<Option<PMFError>>> = Rc::new(Cell::new(None));

    // Helper: call a Python callable with (x, *args_vec)
    let call_py = {
        let py_err = Rc::clone(&py_err);
        Rc::new(move |callable: &Py<PyAny>, x: f64| -> f64 {
            let result = (|| -> PyResult<f64> {
                let mut items: Vec<Py<PyAny>> = Vec::with_capacity(1 + args_vec.len());
                items.push(x.into_pyobject(py)?.into_any().unbind());
                items.extend(args_vec.iter().map(|a| a.clone_ref(py)));
                let full_args = PyTuple::new(py, items)?;
                callable.call1(py, full_args)?.extract::<f64>(py)
            })();

            match result {
                Ok(v)  => v,
                Err(e) => {
                    // Store the error and return a dummy — newton will be aborted
                    // on the next iteration check, or we catch it after the call
                    py_err.set(Some(PMFError::runtime(&e.to_string())));
                    f64::NAN
                }
            }
        })
    };

    let call_py_fp  = Rc::clone(&call_py);
    let call_py_fpp = Rc::clone(&call_py);
    let py_err_check = Rc::clone(&py_err);

    let func_rust    = move |x: f64, _: &()| -> f64 { call_py(&func, x) };
    let fprime_rust  = fprime.map( |fp|  move |x: f64, _: &()| -> f64 { call_py_fp(&fp,   x) });
    let fprime2_rust = fprime2.map(|fpp| move |x: f64, _: &()| -> f64 { call_py_fpp(&fpp, x) });

    let result = newton(
        func_rust,
        x0,
        fprime_rust,
        (),
        tol,
        maxiter,
        fprime2_rust,
        x1,
        rtol,
        disp,
    );

    // Check whether a Python error was stored during the newton iterations
    if let Some(err) = py_err_check.take() {
        return Err(err);
    }

    result
}