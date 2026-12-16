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
/// `+1` for a positive value, `-1` otherwise — zero included, which is what
/// keeps the step formula below well defined when `dn` is exactly zero.
fn sign(x: f64) -> f64 {
    if x > 0.0 { 1.0 } else { -1.0 }
}

pub fn ridder_full<F, Args>(
    func: F, a: f64, b: f64, args: Args, xtol: f64, rtol: f64, maxiter: usize,
) -> PMFResult<RootResults>
where
    F: Fn(f64, &Args) -> f64,
{
    check_tols(xtol, rtol, ROOT_RTOL_MIN)?;
    let (mut fa, mut fb): (f64, f64) = match bracket_start(&func, a, b, &args, RootMethod::Ridder)? {
        BracketStart::Search { fa, fb } => (fa, fb),
        BracketStart::Done(result) => return Ok(result),
    };

    // Setup — before the first iterate exists, the tolerance is measured at
    // the end nearer zero.
    let (mut xa, mut xb): (f64, f64) = (a, b);
    let mut tol: f64 = xtol + rtol * a.abs().min(b.abs());
    let mut funcalls: usize = 2;

    for iters in 1..=maxiter {
        // Midpoint — the ends are halved before subtracting, so a bracket
        // wider than `f64::MAX` does not overflow
        let dm: f64 = 0.5 * xb - 0.5 * xa;
        let xm: f64 = xa + dm;
        let fm: f64 = func(xm, &args); funcalls += 1;
        if fm.is_nan() {
            return Ok(RootResults::value_error(xm, iters, funcalls, RootMethod::Ridder));
        }
        if fm == 0.0 {
            return Ok(RootResults::success(xm, iters, funcalls, RootMethod::Ridder));
        }

        // Ridders' step: scaling `f` by an exponential puts the three points
        // on a straight line, whose root is `xm + dn`. The step is capped so
        // that `xn` stays at least half a tolerance inside the bracket, and at
        // zero when the first bracket is already narrower than the tolerance
        // (otherwise `xn` would land outside it). The radicand is positive,
        // since `fa` and `fb` always differ in sign. Once `fm²` or `fa·fb`
        // leaves the normal range (`|f|` beyond about `1e±154`) it is formed as
        // `hypot(fm, √|fa|·√|fb|)`, which can neither overflow nor underflow.
        let radicand: f64 = fm * fm - fa * fb;
        let dn: f64 = if radicand.is_normal() {
            sign(fb - fa) * dm * (fm / radicand.sqrt())
        } else {
            sign(fb - fa) * dm * (fm / fm.hypot(fa.abs().sqrt() * fb.abs().sqrt()))
        };
        let xn: f64 = xm - sign(dn) * dn.abs().min((dm.abs() - 0.5 * tol).max(0.0));
        // `xn` lands on `xm` itself when the step is capped to zero or is below
        // half an ulp of `xm`: `f` is already known there.
        let f_n: f64 = if xn == xm {
            fm
        } else {
            let f_n: f64 = func(xn, &args); funcalls += 1;
            if f_n.is_nan() {
                return Ok(RootResults::value_error(xn, iters, funcalls, RootMethod::Ridder));
            }
            f_n
        };

        // Keep the tightest pair of points across which the sign changes:
        // `xm` and `xn` if they straddle the root, otherwise `xn` and
        // whichever old end it pairs with.
        if f_n.is_sign_negative() != fm.is_sign_negative() {
            xa = xn; fa = f_n;
            xb = xm; fb = fm;
        } else if f_n.is_sign_negative() != fa.is_sign_negative() {
            xb = xn; fb = f_n;
        } else {
            xa = xn; fa = f_n;
        }

        // Result assessment — on `|xn|`: a signed `xn` would make the
        // tolerance negative for roots below `-xtol / rtol` (about -2250 with
        // the defaults), and the bracket test could then never pass.
        tol = xtol + rtol * xn.abs();
        if f_n == 0.0 {
            return Ok(RootResults::success(xn, iters, funcalls, RootMethod::Ridder));
        }
        if (xb - xa).abs() < tol {
            // The secant point of the final bracket rather than `xn`: the
            // same guarantee, no extra call, and for a smooth `f` accurate
            // well past the tolerance.
            let root: f64 = bracket_secant(xa, xb, fa, fb);
            return Ok(RootResults::success(root, iters, funcalls, RootMethod::Ridder));
        }
    }

    // Budget spent: report the secant point of the bracket reached, the best
    // estimate it holds — no extra call, and inside the bracket like `xn`.
    Ok(RootResults::failure(bracket_secant(xa, xb, fa, fb), maxiter, funcalls, RootMethod::Ridder))
}

// PYTHON
//-----------------------------------------------------------------------------#
/// # Ridders' Method [ridder]
/// Finds a root of a scalar function inside a bracketing interval by
/// exponential interpolation.
///
/// ## Description
/// `f(a)` and `f(b)` must have opposite signs. Each iteration evaluates `f` at
/// the midpoint `xm` of the bracket, then rescales `f` by the exponential that
/// puts `(a, f(a))`, `(xm, f(xm))` and `(b, f(b))` on a straight line, and
/// evaluates `f` again at that line's root. The bracket is then narrowed to
/// the closest pair of points across which the sign still changes, so a root
/// is never lost.
///
/// Each iteration costs at most two evaluations and roughly doubles the
/// number of correct digits, which makes it far faster than bisection on
/// smooth functions while keeping its guarantee. It stops when the bracket
/// is narrower than `xtol + rtol * |x|`, or when `f` is exactly zero at a
/// point it evaluates. On a tolerance stop it returns the secant point
/// between the two ends of the final bracket: no extra evaluation, the same
/// guarantee, and for a smooth `f` a root accurate well beyond the
/// tolerance. If `maxiter` runs out first, the secant point of the bracket
/// reached is reported, the best estimate it holds.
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
/// >>> from rustylab.optimize import ridder
///
/// >>> def f(x):
/// ...     return x**2 - 1
///
/// >>> ridder(f, 0, 2)
/// 1.0
/// >>> ridder(f, -2, 0)
/// -1.0
///
/// >>> root, info = ridder(lambda x: x**3 - 2, 0, 2, full_output=True)
/// >>> round(root, 10)
/// 1.2599210499
/// >>> info.converged, info.method
/// (True, 'ridder')
/// >>> info.iterations < 10       # bisection needs 41 for the same bracket
/// True
///
/// >>> ridder(f, 2, 3)
/// Traceback (most recent call last):
///     ...
/// ValueError: f(a) and f(b) must have different signs
/// ```
///
/// ## References
/// * [A New Algorithm for Computing a Single Root of a Real Continuous Function](https://doi.org/10.1109/TCS.1979.1084580)
/// * [Ridders' method](https://en.wikipedia.org/wiki/Ridders%27_method)
#[pyfunction(name = "ridder")]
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
pub fn ridder_py<'py>(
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
        ridder_full(|x: f64, _: &()| -> f64 { ctx.scalar(&f, x) }, a, b, (), xtol, rtol, maxiter)?
    };

    finish_py(py, &ctx, result, full_output, disp)
}
