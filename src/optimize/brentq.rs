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
use crate::optimize::rootfind::{bracket_secant, bracket_start, check_tols, BracketStart};

// RUST
//-----------------------------------------------------------------------------#
/// The fast step taken once the bracket holds three distinct points.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Extrapolation {
    /// Inverse quadratic interpolation (`brentq`).
    InverseQuadratic,
    /// Hyperbolic extrapolation (`brenth`).
    Hyperbolic,
}

/// The shared core. Three points are tracked:
///
/// * `xcur` — the best estimate so far, the point with the smallest `|f|`;
/// * `xblk` — the contrapoint, where `f` has the opposite sign to `f(xcur)`, so
///   that `[xcur, xblk]` always brackets the root;
/// * `xpre` — the previous estimate, which feeds the interpolation.
///
/// `scur` and `spre` are the last two steps taken. A fast step is accepted
/// only if it is less than half the step before last, and well inside the
/// bracket; otherwise the iteration bisects.
#[allow(clippy::too_many_arguments)]
fn brent_root<F, Args>(
    func: F, a: f64, b: f64, args: Args, xtol: f64, rtol: f64, maxiter: usize,
    extrapolation: Extrapolation, method: RootMethod,
) -> PMFResult<RootResults>
where
    F: Fn(f64, &Args) -> f64,
{
    check_tols(xtol, rtol, ROOT_RTOL_MIN)?;
    let (mut fpre, mut fcur): (f64, f64) = match bracket_start(&func, a, b, &args, method)? {
        BracketStart::Search { fa, fb } => (fa, fb),
        BracketStart::Done(result) => return Ok(result),
    };

    // Setup — the contrapoint and the step history are filled in by the first
    // iteration, since `f(a)` and `f(b)` differ in sign.
    let (mut xpre, mut xcur): (f64, f64) = (a, b);
    let (mut xblk, mut fblk): (f64, f64) = (0.0, 0.0);
    let (mut spre, mut scur): (f64, f64) = (0.0, 0.0);
    let mut funcalls: usize = 2;

    for iters in 1..=maxiter {
        // The sign changed between the last two estimates: the previous one
        // becomes the contrapoint, and the step history restarts.
        if fpre != 0.0 && fcur != 0.0 && fpre.is_sign_negative() != fcur.is_sign_negative() {
            xblk = xpre; fblk = fpre;
            spre = xcur - xpre; scur = spre;
        }

        // Keep the end with the smaller residual as the estimate
        if fblk.abs() < fcur.abs() {
            xpre = xcur; xcur = xblk; xblk = xpre;
            fpre = fcur; fcur = fblk; fblk = fpre;
        }

        // Result assessment — the tolerance on the bracket is `2·delta`. The
        // ends are halved before subtracting, so a bracket wider than
        // `f64::MAX` does not overflow into an infinite bisection step.
        let delta: f64 = (xtol + rtol * xcur.abs()) / 2.0;
        let sbis: f64 = 0.5 * xblk - 0.5 * xcur;
        if fcur == 0.0 {
            return Ok(RootResults::success(xcur, iters, funcalls, method));
        }
        if sbis.abs() < delta {
            // The secant point of the final bracket rather than its better
            // end: the same guarantee, no extra call, and for a smooth `f`
            // accurate well past the tolerance. Runs that close the bracket
            // with a minimal `delta` step otherwise leave `xcur` up to a whole
            // tolerance from the root.
            let root: f64 = bracket_secant(xcur, xblk, fcur, fblk);
            return Ok(RootResults::success(root, iters, funcalls, method));
        }

        // Choose the step: a fast one if the last steps were making progress
        // and the residual is shrinking, bisection otherwise. Fast steps are
        // built from ratios of function values, never their products: those
        // overflow or underflow once `|f|` strays far from 1 (around `1e±150`),
        // and the step then silently degrades to bisection.
        if spre.abs() > delta && fcur.abs() < fpre.abs() {
            let stry: f64 = if xpre == xblk {
                // Only two distinct points: secant
                -(xcur - xpre) * (fcur / (fcur - fpre))
            } else {
                // Three distinct points: extrapolate through all of them
                match extrapolation {
                    Extrapolation::InverseQuadratic => {
                        // Lagrange form of the inverse quadratic, as an offset from `xcur`
                        (xpre - xcur) * (fcur / (fpre - fcur)) * (fblk / (fpre - fblk))
                            + (xblk - xcur) * (fcur / (fblk - fcur)) * (fpre / (fblk - fpre))
                    }
                    Extrapolation::Hyperbolic => {
                        let (rpre, rblk): (f64, f64) = (fcur / fpre, fcur / fblk);
                        (rblk - rpre) / ((1.0 - rpre) / (xpre - xcur) - (1.0 - rblk) / (xblk - xcur))
                    }
                }
            };
            if 2.0 * stry.abs() < spre.abs().min(3.0 * sbis.abs() - delta) {
                // Good short step
                spre = scur;
                scur = stry;
            } else {
                spre = sbis;
                scur = sbis;
            }
        } else {
            spre = sbis;
            scur = sbis;
        }

        // Take the step, never shorter than the tolerance, so that a run
        // converging from one side still closes the bracket.
        xpre = xcur; fpre = fcur;
        xcur += if scur.abs() > delta { scur } else if sbis > 0.0 { delta } else { -delta };
        fcur = func(xcur, &args); funcalls += 1;
        if fcur.is_nan() {
            return Ok(RootResults::value_error(xcur, iters, funcalls, method));
        }
    }

    // Budget spent. An exact zero from the last step is a root all the same;
    // otherwise report the secant point of the bracket reached, the best
    // estimate it holds, at no extra call. That bracket pairs `xcur` with
    // `xpre` if the last step crossed the root and with `xblk` if not, as the
    // next iteration would have set it up (with no iterations, `[b, a]`).
    if fcur == 0.0 {
        return Ok(RootResults::success(xcur, maxiter, funcalls, method));
    }
    let (xoth, foth): (f64, f64) = if fcur.is_sign_negative() != fpre.is_sign_negative() {
        (xpre, fpre)
    } else {
        (xblk, fblk)
    };
    Ok(RootResults::failure(bracket_secant(xcur, xoth, fcur, foth), maxiter, funcalls, method))
}

pub fn brentq_full<F, Args>(
    func: F, a: f64, b: f64, args: Args, xtol: f64, rtol: f64, maxiter: usize,
) -> PMFResult<RootResults>
where
    F: Fn(f64, &Args) -> f64,
{
    brent_root(func, a, b, args, xtol, rtol, maxiter, Extrapolation::InverseQuadratic, RootMethod::Brentq)
}

pub fn brenth_full<F, Args>(
    func: F, a: f64, b: f64, args: Args, xtol: f64, rtol: f64, maxiter: usize,
) -> PMFResult<RootResults>
where
    F: Fn(f64, &Args) -> f64,
{
    brent_root(func, a, b, args, xtol, rtol, maxiter, Extrapolation::Hyperbolic, RootMethod::Brenth)
}

// PYTHON
//-----------------------------------------------------------------------------#
/// # Brent's Method [brentq]
/// Finds a root of a scalar function inside a bracketing interval by
/// combining bisection with secant and inverse quadratic steps.
///
/// ## Description
/// `f(a)` and `f(b)` must have opposite signs. The method keeps a bracket
/// around the root and, at each iteration, tries a fast step: a secant step
/// when only two points are known, an inverse quadratic interpolation through
/// the last three otherwise. The fast step is accepted only when it stays well
/// inside the bracket and shrinks faster than bisection would; if not, the
/// iteration bisects instead. That safeguard keeps the worst case within a
/// small multiple of bisection, while on smooth functions convergence near
/// the root is superlinear.
///
/// It stops when half the bracket is narrower than `(xtol + rtol * |x|) / 2`,
/// or when `f` is exactly zero at the current estimate. On a tolerance stop it
/// returns the secant point between the two ends of the final bracket: no
/// extra evaluation, the same guarantee, and for a smooth `f` a root accurate
/// well beyond the tolerance. If `maxiter` runs out first, the secant point of
/// the bracket reached is reported, the best estimate it holds. Of the
/// bracketing methods, this is the usual first choice.
///
/// Near a repeated root (`(x - 1)**3`, say) the fast steps converge only
/// linearly and from one side, so the bracket does not close and the default
/// `maxiter` can run out before the tolerance is met. `toms748`, `ridder` and
/// `bisect` keep shrinking the bracket, and converge there.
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
/// >>> from rustylab.optimize import brentq
///
/// >>> def f(x):
/// ...     return x**2 - 1
///
/// >>> brentq(f, 0, 2)
/// 1.0
/// >>> brentq(f, -2, 0)
/// -1.0
///
/// >>> root, info = brentq(lambda x: x**3 - 2, 0, 2, full_output=True)
/// >>> round(root, 10)
/// 1.2599210499
/// >>> info.converged, info.method
/// (True, 'brentq')
///
/// >>> brentq(f, 2, 3)
/// Traceback (most recent call last):
///     ...
/// ValueError: f(a) and f(b) must have different signs
/// ```
///
/// ## References
/// * [An Algorithm with Guaranteed Convergence for Finding a Zero of a Function](https://doi.org/10.1093/comjnl/14.4.422)
/// * [Algorithms for Minimization without Derivatives](https://maths-people.anu.edu.au/~brent/pub/pub011.html)
/// * [Brent's method](https://en.wikipedia.org/wiki/Brent%27s_method)
#[pyfunction(name = "brentq")]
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
pub fn brentq_py<'py>(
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
        brentq_full(|x: f64, _: &()| -> f64 { ctx.scalar(&f, x) }, a, b, (), xtol, rtol, maxiter)?
    };

    finish_py(py, &ctx, result, full_output, disp)
}

/// # Brent's Method with Hyperbolic Extrapolation [brenth]
/// Finds a root of a scalar function inside a bracketing interval by
/// combining bisection with secant and hyperbolic steps.
///
/// ## Description
/// The same safeguarded scheme as `brentq`, with one difference: when three
/// points are known, the fast step comes from a hyperbola through them rather
/// than from an inverse quadratic. The guarantee is the same — a bracket that
/// always contains a root, and a worst case bounded by a small multiple of
/// bisection — and on most smooth functions the two take a similar number of
/// evaluations; which one is faster depends on `f`.
///
/// It stops when half the bracket is narrower than `(xtol + rtol * |x|) / 2`,
/// or when `f` is exactly zero at the current estimate. On a tolerance stop it
/// returns the secant point between the two ends of the final bracket: no
/// extra evaluation, the same guarantee, and for a smooth `f` a root accurate
/// well beyond the tolerance. If `maxiter` runs out first, the secant point of
/// the bracket reached is reported, the best estimate it holds.
///
/// Near a repeated root (`(x - 1)**3`, say) the fast steps converge only
/// linearly and from one side, so the bracket does not close and the default
/// `maxiter` can run out before the tolerance is met. `toms748`, `ridder` and
/// `bisect` keep shrinking the bracket, and converge there.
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
/// >>> from rustylab.optimize import brenth
///
/// >>> def f(x):
/// ...     return x**2 - 1
///
/// >>> brenth(f, 0, 2)
/// 1.0
/// >>> brenth(f, -2, 0)
/// -1.0
///
/// >>> root, info = brenth(lambda x: x**3 - 2, 0, 2, full_output=True)
/// >>> round(root, 10)
/// 1.2599210499
/// >>> info.converged, info.method
/// (True, 'brenth')
///
/// >>> brenth(f, 2, 3)
/// Traceback (most recent call last):
///     ...
/// ValueError: f(a) and f(b) must have different signs
/// ```
///
/// ## References
/// * [Two Efficient Algorithms with Guaranteed Convergence for Finding a Zero of a Function](https://doi.org/10.1145/355656.355659)
/// * [An Algorithm with Guaranteed Convergence for Finding a Zero of a Function](https://doi.org/10.1093/comjnl/14.4.422)
/// * [Brent's method](https://en.wikipedia.org/wiki/Brent%27s_method)
#[pyfunction(name = "brenth")]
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
pub fn brenth_py<'py>(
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
        brenth_full(|x: f64, _: &()| -> f64 { ctx.scalar(&f, x) }, a, b, (), xtol, rtol, maxiter)?
    };

    finish_py(py, &ctx, result, full_output, disp)
}
