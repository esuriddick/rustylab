//-----------------------------------------------------------------------------#
// ---- CRATES (PYTHON)
//-----------------------------------------------------------------------------#
use pyo3::prelude::*;
use crate::pyerr::PMFResult;
use crate::optimize::pycall::ScalarCtx;
use crate::optimize::rootfind::{check_maxiter, finish_py};

//-----------------------------------------------------------------------------#
// ---- CRATES (RUST)
//-----------------------------------------------------------------------------#
use crate::constants::ROOT_RTOL_MIN;
use crate::optimize::results::{RootMethod, RootResults};
use crate::optimize::rootfind::{bracket_start, check_tols, BracketStart};

// RUST
//-----------------------------------------------------------------------------#
pub fn bisect_full<F, Args>(
    func: F, a: f64, b: f64, args: Args, xtol: f64, rtol: f64, maxiter: usize,
) -> PMFResult<RootResults>
where
    F: Fn(f64, &Args) -> f64,
{
    check_tols(xtol, rtol, ROOT_RTOL_MIN)?;
    let fa: f64 = match bracket_start(&func, a, b, &args, RootMethod::Bisect)? {
        BracketStart::Search { fa, .. } => fa,
        BracketStart::Done(result) => return Ok(result),
    };

    // Setup — `xa` is the end where `f` has the sign of `f(a)`, and `dm` the
    // signed distance from it to the other end. Only the sign of `f(xa)` is
    // ever needed, and it never changes, so `fa` is not updated as `xa` moves.
    let mut xa: f64 = a;
    let mut dm: f64 = b - a;
    let mut funcalls: usize = 2;

    for iters in 1..=maxiter {
        // Halve the bracket and evaluate at its midpoint
        dm *= 0.5;
        let xm: f64 = xa + dm;
        let fm: f64 = func(xm, &args); funcalls += 1;
        if fm.is_nan() {
            return Ok(RootResults::value_error(xm, iters, funcalls, RootMethod::Bisect));
        }

        // Keep the half where the sign changes
        if fm.is_sign_negative() == fa.is_sign_negative() {
            xa = xm;
        }

        // Result assessment
        if fm == 0.0 || dm.abs() < xtol + rtol * xm.abs() {
            return Ok(RootResults::success(xm, iters, funcalls, RootMethod::Bisect));
        }
    }

    // Budget spent: report the end of the bracket on the side of `f(a)`.
    Ok(RootResults::failure(xa, maxiter, funcalls, RootMethod::Bisect))
}

// PYTHON
//-----------------------------------------------------------------------------#
/// # Bisection Method [bisect]
/// Finds a root of a scalar function inside a bracketing interval by
/// repeated halving.
///
/// ## Description
/// `f(a)` and `f(b)` must have opposite signs. Each iteration evaluates `f` at
/// the midpoint and keeps the half across which the sign still changes, so
/// the bracket halves every step and, for a continuous `f`, always contains a
/// root. It stops when half the bracket width falls below
/// `xtol + rtol * |x|`, or when `f` is exactly zero at the midpoint.
///
/// Convergence is linear — about one bit per iteration — but guaranteed:
/// slow, but it cannot be led astray by the shape of `f`.
///
/// ## Arguments
/// * `f` — The function whose root is sought: `f(x, *args) -> float`.
/// * `a` — One end of the bracketing interval.
/// * `b` — The other end; `f(b)` must have the opposite sign to `f(a)`.
/// * `args` — Extra arguments passed to `f`. Accepts a scalar, tuple, or list
///            (default: `None`).
/// * `xtol` — Absolute tolerance; must be positive (default: `2e-12`).
/// * `rtol` — Relative tolerance; must be at least `4 * eps`
///            (default: `8.881784197001252e-16`).
/// * `maxiter` — Maximum number of iterations; must be non-negative
///               (default: `100`).
/// * `full_output` — If `True`, returns `(root, RootResults)` instead of just
///                   the root (default: `False`). Pair it with `disp = False`:
///                   with `disp = True` a non-converged run still raises, so
///                   the result object is never reached.
/// * `disp` — If `True`, raises `RuntimeError` on failure to converge
///            (default: `True`).
///
/// ## Returns
/// The root of `f` as `float`, or `(root, RootResults)` when
/// `full_output = True`. Raises `ValueError` if `f(a)` and `f(b)` have the same
/// sign, or if `f` returns NaN.
///
/// ## Examples
/// ```
/// >>> from rustylab.optimize import bisect
///
/// >>> def f(x):
/// ...     return x**2 - 1
///
/// >>> bisect(f, 0, 2)
/// 1.0
/// >>> bisect(f, -2, 0)
/// -1.0
///
/// >>> root, info = bisect(lambda x: x**3 - 2, 0, 2, full_output=True)
/// >>> round(root, 10)
/// 1.2599210499
/// >>> info.converged, info.method
/// (True, 'bisect')
///
/// >>> bisect(f, 2, 3)
/// Traceback (most recent call last):
///     ...
/// ValueError: f(a) and f(b) must have different signs
/// ```
///
/// ## References
/// * [An Introduction to Numerical Analysis, Chapter 1](https://doi.org/10.1017/CBO9780511801181)
/// * [Bisection method](https://en.wikipedia.org/wiki/Bisection_method)
/// * [Intermediate value theorem](https://en.wikipedia.org/wiki/Intermediate_value_theorem)
#[pyfunction(name = "bisect")]
#[pyo3(signature = (
    f,
    a,
    b,
    args = None,
    xtol = 2e-12,
    rtol = 8.881784197001252e-16,
    maxiter = 100,
    full_output = false,
    disp = true
))]
#[allow(clippy::too_many_arguments)]
pub fn bisect_py<'py>(
    py: Python<'py>,
    f: Bound<'py, PyAny>,
    a: f64,
    b: f64,
    args: Option<Bound<'py, PyAny>>,
    xtol: f64,
    rtol: f64,
    maxiter: i64,
    full_output: bool,
    disp: bool,
) -> PMFResult<Py<PyAny>> {
    let maxiter: usize = check_maxiter(maxiter)?;
    let ctx: ScalarCtx<'py> = ScalarCtx::new(py, args.as_ref())?;

    // A callback that raises returns NaN to the solver, which stops at once;
    // `finish_py` then re-raises the original exception.
    let result: RootResults = {
        let ctx: &ScalarCtx<'py> = &ctx;
        bisect_full(|x: f64, _: &()| -> f64 { ctx.scalar(&f, x) }, a, b, (), xtol, rtol, maxiter)?
    };

    finish_py(py, &ctx, result, full_output, disp)
}
