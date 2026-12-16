//-----------------------------------------------------------------------------#
// ---- CRATES (PYTHON)
//-----------------------------------------------------------------------------#
use pyo3::prelude::*;
use crate::pyerr::{PMFError, PMFResult};
use crate::optimize::pycall::ScalarCtx;

//-----------------------------------------------------------------------------#
// ---- CRATES (RUST)
//-----------------------------------------------------------------------------#
use crate::optimize::results::{RootFlag, RootMethod, RootResults};

//-----------------------------------------------------------------------------#
// ---- SHARED PIECES OF THE SCALAR ROOT FINDERS
//-----------------------------------------------------------------------------#
// What every standalone root finder does the same way, kept in one place so
// that `newton`, `bisect`, `ridder`, `brentq`, `brenth` and `toms748` raise,
// warn and return identically.

// RUST
//-----------------------------------------------------------------------------#
/// `x` the way `printf`'s `%g` writes it: six significant digits, scientific
/// below `1e-4` or from `1e6` up, trailing zeros dropped. Used for tolerances
/// in error messages, where `2e-12` reads better than `0.000000000002`.
pub fn fmt_g(x: f64) -> String {
    if !x.is_finite() {
        return (if x.is_nan() { "nan" } else if x > 0.0 { "inf" } else { "-inf" }).to_owned();
    }
    let trim = |s: String| -> String {
        if s.contains('.') { s.trim_end_matches('0').trim_end_matches('.').to_owned() } else { s }
    };
    // The exponent is read after rounding to six digits, so 999_999.7 becomes
    // `1e+06` rather than `1000000`.
    let sci: String = format!("{x:.5e}");
    let (mantissa, exp) = sci.split_once('e').expect("`{:e}` always has an exponent");
    let exp: i32 = exp.parse().expect("`{:e}` exponent is an integer");
    if exp < -4 || exp >= 6 {
        let sign: char = if exp < 0 { '-' } else { '+' };
        format!("{}e{sign}{:02}", trim(mantissa.to_owned()), exp.abs())
    } else {
        trim(format!("{x:.*}", (5 - exp) as usize))
    }
}

/// `x` the way Python's `repr` writes it: the shortest digits that round-trip,
/// `2.0` rather than `2`, `1e-05` rather than `1e-5`, and `nan`/`inf`. For
/// messages that quote the caller's own numbers back to them.
pub fn fmt_repr(x: f64) -> String {
    if x.is_nan() {
        return "nan".to_owned();
    }
    if x.is_infinite() {
        return (if x > 0.0 { "inf" } else { "-inf" }).to_owned();
    }
    // `{:?}` already picks the shortest round-trip digits and switches to
    // scientific notation at the same thresholds; only the exponent differs.
    let debug: String = format!("{x:?}");
    match debug.split_once('e') {
        Some((mantissa, exp)) => {
            let exp: i32 = exp.parse().expect("`{:?}` exponent is an integer");
            let sign: char = if exp < 0 { '-' } else { '+' };
            format!("{mantissa}e{sign}{:02}", exp.abs())
        }
        None => debug,
    }
}

/// Reject tolerances the stopping test cannot honour: `xtol` must be positive
/// and `rtol` at least `rtol_min`.
pub fn check_tols(xtol: f64, rtol: f64, rtol_min: f64) -> PMFResult<()> {
    if xtol <= 0.0 {
        return Err(PMFError::value(format!("xtol too small ({} <= 0)", fmt_g(xtol))));
    }
    if rtol < rtol_min {
        return Err(PMFError::value(format!(
            "rtol too small ({} < {})", fmt_g(rtol), fmt_g(rtol_min)
        )));
    }
    Ok(())
}

/// How a bracketing run starts, once `f(a)` and `f(b)` are known.
pub enum BracketStart {
    /// Neither end is a root and the signs differ: iterate from here.
    Search { fa: f64, fb: f64 },
    /// Already over before the first iteration: an end is an exact root, or
    /// `func` returned NaN there.
    Done(RootResults),
}

/// Evaluate both ends of `[a, b]` (2 calls) and decide whether there is
/// anything to iterate on. NaN is checked as soon as each value arrives,
/// before the signs are compared, since a NaN has no sign to compare. The
/// signs are compared directly rather than through `f(a)·f(b) > 0`, which
/// underflows to `0` for two tiny values of the same sign and would let a
/// bracket with no sign change through.
pub fn bracket_start<F, Args>(
    func: &F, a: f64, b: f64, args: &Args, method: RootMethod,
) -> PMFResult<BracketStart>
where
    F: Fn(f64, &Args) -> f64,
{
    let fa: f64 = func(a, args);
    if fa.is_nan() {
        return Ok(BracketStart::Done(RootResults::value_error(a, 0, 1, method)));
    }
    let fb: f64 = func(b, args);
    if fb.is_nan() {
        return Ok(BracketStart::Done(RootResults::value_error(b, 0, 2, method)));
    }
    if fa == 0.0 {
        return Ok(BracketStart::Done(RootResults::success(a, 0, 2, method)));
    }
    if fb == 0.0 {
        return Ok(BracketStart::Done(RootResults::success(b, 0, 2, method)));
    }
    if fa.is_sign_negative() == fb.is_sign_negative() {
        return Err(PMFError::value("f(a) and f(b) must have different signs"));
    }
    Ok(BracketStart::Search { fa, fb })
}

/// The secant point between the ends of a converged bracket `[x0, x1]`, across
/// which `f` changes sign, taken from the end with the smaller residual. It
/// costs no evaluation and stays inside the bracket, so the error bound the
/// stopping test guarantees still holds; for a smooth `f` it is far tighter,
/// since `f` is all but linear across a bracket that narrow, and the point
/// lands within the rounding noise of `f` rather than within the tolerance.
pub fn bracket_secant(x0: f64, x1: f64, f0: f64, f1: f64) -> f64 {
    // What every caller guarantees: both values are non-zero, not NaN, and of
    // opposite signs. Otherwise `r` below can reach `1` and the step is
    // unbounded.
    debug_assert!(
        f0 != 0.0 && f1 != 0.0 && !f0.is_nan() && !f1.is_nan()
            && f0.is_sign_negative() != f1.is_sign_negative(),
        "bracket_secant: f0 = {f0} and f1 = {f1} do not bracket a sign change"
    );
    let (x0, x1, f0, f1): (f64, f64, f64, f64) =
        if f0.abs() <= f1.abs() { (x0, x1, f0, f1) } else { (x1, x0, f1, f0) };
    // An infinite residual says nothing about where in the bracket the sign
    // changes: the midpoint then halves the worst-case error.
    if f1.is_infinite() {
        return x0.midpoint(x1);
    }
    // `r = f0/f1` lies in `[-1, 0]` (it underflows to `-0` when `f0` is
    // negligible next to `f1`, and the point is then `x0` itself), so the step,
    // `r/(1 - r)` of the bracket, is at most half of it, and neither quotient
    // can overflow. The ends are halved before subtracting, so a bracket wider
    // than `f64::MAX` does not overflow either.
    let r: f64 = f0 / f1;
    x0 - (0.5 * x1 - 0.5 * x0) * (2.0 * (r / (1.0 - r)))
}

// PYTHON
//-----------------------------------------------------------------------------#
/// `maxiter` as a count. Taken from Python as a signed integer so that a
/// negative value gets a `ValueError` that says so, rather than the
/// `OverflowError` an unsigned conversion would raise.
pub fn check_maxiter(maxiter: i64) -> PMFResult<usize> {
    usize::try_from(maxiter).map_err(|_| PMFError::value("maxiter must be >= 0"))
}

/// The `ValueError` a NaN from `func` becomes. `x` goes through Python's
/// `repr`, so it reads as the caller would print it.
pub fn nan_error(x: &Bound<'_, PyAny>) -> PMFError {
    match x.repr() {
        Ok(x) => PMFError::value(format!(
            "The function value at x={x} is NaN; solver cannot continue."
        )),
        Err(e) => e.into(),
    }
}

/// The tail of every standalone root finder: re-raise the first callback
/// exception, turn a NaN stop into a `ValueError`, apply `disp`, then shape
/// the return value as the root alone or as `(root, RootResults)`.
pub fn finish_py(
    py: Python<'_>, ctx: &ScalarCtx<'_>, result: RootResults, full_output: bool, disp: bool,
) -> PMFResult<Py<PyAny>> {
    // This precedes the convergence check: a run that aborted because a
    // callback raised has not "failed to converge", it has failed outright,
    // and the callback's own exception is the useful one.
    if let Some(err) = ctx.take_err() {
        return Err(err);
    }

    // A NaN is an error whatever `disp` and `full_output` say: the run did not
    // fail to converge, it was given nothing it could converge on.
    if result.flag == RootFlag::ValueError {
        return Err(nan_error(&result.root_object(py)));
    }

    // `disp` outranks `full_output`: asking for diagnostics does not
    // suppress the exception. A complex root has no place in the message's
    // `f64`, so it is left out.
    if disp && !result.is_converged() {
        return Err(PMFError::convergence(
            "Convergence not achieved",
            Some(result.iterations),
            result.root_imag.is_none().then_some(result.root),
        ));
    }

    let root: Bound<'_, PyAny> = result.root_object(py);
    if full_output {
        return Ok((root, result).into_pyobject(py)?.into_any().unbind());
    }
    Ok(root.unbind())
}