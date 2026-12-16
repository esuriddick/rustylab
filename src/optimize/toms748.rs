//-----------------------------------------------------------------------------#
// ---- CRATES (PYTHON)
//-----------------------------------------------------------------------------#
use pyo3::prelude::*;
use crate::pyerr::{PMFError, PMFResult, PMFWarning};
use crate::optimize::pycall::ScalarCtx;
use crate::optimize::rootfind::finish_py;

//-----------------------------------------------------------------------------#
// ---- CRATES (RUST)
//-----------------------------------------------------------------------------#
use crate::optimize::results::{RootMethod, RootResults};
use crate::optimize::rootfind::{bracket_secant, check_tols, fmt_repr};

// RUST
//-----------------------------------------------------------------------------#
/// Largest `k` accepted; anything above is clamped to it. Each extra step adds
/// evaluations faster than it adds order, so `k = 1` or `2` is the useful range.
pub const K_MAX: usize = 100;

/// An iteration whose bracket shrank by less than this factor ends in a
/// bisection, which is what guarantees the bracket shrinks geometrically.
const MU: f64 = 0.5;

/// Why a run stopped before reaching a verdict of its own.
enum Halt {
    /// `f` returned NaN: a result, flagged `value error`.
    Nan(RootResults),
    /// `f` returned an infinite value, or the inputs were invalid.
    Error(PMFError),
}

/// `x > 0 && y > 0` or `x < 0 && y < 0`: false for a zero or a NaN.
fn same_sign(x: f64, y: f64) -> bool {
    (x > 0.0 && y > 0.0) || (x < 0.0 && y < 0.0)
}

/// `|a - b| <= atol + rtol·|b|`.
fn isclose(a: f64, b: f64, rtol: f64, atol: f64) -> bool {
    (a - b).abs() <= atol + rtol * b.abs()
}

/// The binary exponent `e` with `x = m·2^e` and `0.5 <= |m| < 1`, for a
/// finite, non-zero `x`.
fn frexp_exponent(x: f64) -> i32 {
    let biased: i32 = ((x.to_bits() >> 52) & 0x7ff) as i32;
    if biased == 0 {
        // Subnormal: scale into the normal range first
        return frexp_exponent(x * 2f64.powi(54)) - 54;
    }
    biased - 1022
}

/// Whether four function values are usable for inverse cubic interpolation:
/// all non-zero, all finite, and no two within `32·ε` of each other relative to
/// the largest of them — roughly the noise floor of `f`. Relative, so that the
/// test reads the same for `f` and `s·f`: with an absolute `32·ε`, a function
/// scaled by `1e-20` never passes and every step falls back to Newton on a
/// quadratic.
fn well_separated(fs: [f64; 4]) -> bool {
    if fs.iter().any(|&f| f == 0.0 || !f.is_finite()) {
        return false;
    }
    let scale: f64 = fs.iter().fold(0.0_f64, |m: f64, &f: &f64| m.max(f.abs()));
    let atol: f64 = 32.0 * f64::EPSILON * scale;
    (0..4).all(|i| (i + 1..4).all(|j| !isclose(fs[i], fs[j], 0.0, atol)))
}

/// The secant step through two points, in whichever of its equivalent forms
/// divides by the larger value. NaN when the two values are equal.
fn secant(a: f64, b: f64, fa: f64, fb: f64) -> f64 {
    if fa == fb {
        return f64::NAN;
    }
    if fb.abs() > fa.abs() {
        (-fa / fb * b + a) / (1.0 - fa / fb)
    } else {
        (-fb / fa * a + b) / (1.0 - fb / fa)
    }
}

/// Inverse cubic interpolation: the `x` at which the cubic through the four
/// points `(f_i, x_i)` — `x` as a function of `f` — takes `f = 0`, evaluated
/// by Neville's algorithm.
fn inverse_cubic_zero(xs: [f64; 4], fs: [f64; 4]) -> f64 {
    let mut q: [[f64; 4]; 4] = [[0.0; 4]; 4];
    let mut d: [[f64; 4]; 4] = [[0.0; 4]; 4];
    for i in 0..4 {
        q[i][0] = xs[i];
        d[i][0] = xs[i];
    }
    for k in 1..4 {
        for i in k..4 {
            let alpha: f64 = d[i][k - 1] - q[i - 1][k - 1];
            let diff: f64 = fs[i - k] - fs[i];
            q[i][k] = fs[i] / diff * alpha;
            d[i][k] = fs[i - k] / diff * alpha;
        }
    }
    // The corrections are small next to `q[3][0]` near a root, so they are
    // summed first.
    ((q[3][1] + q[3][2]) + q[3][3]) + q[3][0]
}

/// `k` Newton steps on the quadratic through `(a, fa)`, `(b, fb)`, `(d, fd)`,
/// starting from the end where the quadratic is convex towards the root. If
/// a step leaves `(a, b)`, the last point inside is kept, or the midpoint if
/// there is none.
fn newton_quadratic(a: f64, b: f64, fa: f64, fb: f64, d: f64, fd: f64, k: usize) -> f64 {
    // Divided differences: `f[a, b]` and `f[a, b, d]`
    let b1: f64 = (fb - fa) / (b - a);
    let a2: f64 = ((fd - fb) / (d - b) - b1) / (d - a);
    let p = |x: f64| -> f64 { (a2 * (x - b) + b1) * (x - a) + fa };

    if a2 == 0.0 {
        // `p` is a line: its root lies inside `(a, b)` in exact arithmetic,
        // but rounding can put it on or just past an end.
        let r: f64 = a - fa / b1;
        return if a < r && r < b { r } else { a.midpoint(b) };
    }
    let mut r: f64 = if same_sign(a2, fa) { a } else { b };
    for _ in 0..k {
        let r1: f64 = r - p(r) / (b1 + a2 * (2.0 * r - a - b));
        if !(a < r1 && r1 < b) {
            if a < r && r < b {
                return r;
            }
            return a.midpoint(b);
        }
        r = r1;
    }
    r
}

/// Validate the inputs in the order a caller would fix them, and resolve `k`
/// and `maxiter` to counts. Shared with the Python wrapper, which takes both
/// as signed integers so that a negative one gets a message rather than an
/// `OverflowError`.
pub fn check_inputs(
    a: f64, b: f64, k: i64, xtol: f64, rtol: f64, maxiter: i64,
) -> PMFResult<(usize, usize)> {
    // `rtol` may go down to `ε` here, not `4·ε`: the stopping test is on the
    // bracket itself, which this method keeps shrinking to the last ulp.
    check_tols(xtol, rtol, f64::EPSILON)?;
    if maxiter < 1 {
        return Err(PMFError::value("maxiter must be greater than 0"));
    }
    if !a.is_finite() {
        return Err(PMFError::value(format!("a is not finite {}", fmt_repr(a))));
    }
    if !b.is_finite() {
        return Err(PMFError::value(format!("b is not finite {}", fmt_repr(b))));
    }
    if a >= b {
        return Err(PMFError::value(format!(
            "a and b are not an interval [{}, {}]", fmt_repr(a), fmt_repr(b)
        )));
    }
    if k < 1 {
        return Err(PMFError::value(format!("k too small ({k} < 1)")));
    }
    Ok((k as usize, maxiter as usize))
}

/// The bracket `[a, b]` with `f(a)` and `f(b)` of opposite signs, and the
/// bookkeeping every evaluation updates.
struct Solver<'f, F, Args> {
    func: &'f F,
    args: &'f Args,
    ab: [f64; 2],
    fab: [f64; 2],
    funcalls: usize,
    iterations: usize,
}

impl<F, Args> Solver<'_, F, Args>
where
    F: Fn(f64, &Args) -> f64,
{
    /// Evaluate `f`, counting the call. NaN stops the run with a result; an
    /// infinite value is an error, since interpolating through it is
    /// meaningless.
    fn call(&mut self, x: f64) -> Result<f64, Halt> {
        let fx: f64 = (self.func)(x, self.args);
        self.funcalls += 1;
        if fx.is_nan() {
            return Err(Halt::Nan(RootResults::value_error(
                x, self.iterations, self.funcalls, RootMethod::Toms748,
            )));
        }
        if fx.is_infinite() {
            return Err(Halt::Error(PMFError::value(format!(
                "Invalid function value: f({x:.6}) -> {fx}"
            ))));
        }
        Ok(fx)
    }

    fn success(&self, x: f64) -> RootResults {
        RootResults::success(x, self.iterations, self.funcalls, RootMethod::Toms748)
    }

    fn midpoint(&self) -> f64 {
        self.ab[0].midpoint(self.ab[1])
    }

    /// Half the bracket width, with the ends halved before subtracting so that
    /// a bracket wider than `f64::MAX` stays finite.
    fn half_width(&self) -> f64 {
        0.5 * self.ab[1] - 0.5 * self.ab[0]
    }

    /// Replace the end of the bracket on the same side of the root as `c`,
    /// and return the point it displaced.
    fn update_bracket(&mut self, c: f64, fc: f64) -> (f64, f64) {
        let idx: usize = if same_sign(self.fab[0], fc) { 0 } else { 1 };
        let dropped: (f64, f64) = (self.ab[idx], self.fab[idx]);
        self.ab[idx] = c;
        self.fab[idx] = fc;
        dropped
    }
}

#[allow(clippy::too_many_arguments)]
#[allow(clippy::neg_cmp_op_on_partial_ord)] // `!(a <= b)` sends NaN down this branch on purpose
fn solve<F, Args>(
    func: &F, a: f64, b: f64, args: &Args, k: usize, xtol: f64, rtol: f64, maxiter: usize,
) -> Result<RootResults, Halt>
where
    F: Fn(f64, &Args) -> f64,
{
    let k: usize = k.min(K_MAX);
    let mut s: Solver<'_, F, Args> = Solver {
        func, args, ab: [a, b], fab: [f64::NAN; 2], funcalls: 0, iterations: 0,
    };

    // The ends: an exact root at `a` is returned before `b` is evaluated.
    let fa: f64 = s.call(a)?;
    if fa == 0.0 {
        return Ok(s.success(a));
    }
    let fb: f64 = s.call(b)?;
    if fb == 0.0 {
        return Ok(s.success(b));
    }
    if same_sign(fa, fb) {
        return Err(Halt::Error(PMFError::value("f(a) and f(b) must have different signs")));
    }
    s.fab = [fa, fb];

    // The first step has only two points to go on: secant, or bisection if
    // the secant leaves the bracket.
    let mut c: f64 = secant(a, b, fa, fb);
    if !(a < c && c < b) {
        c = s.midpoint();
    }
    let fc: f64 = s.call(c)?;
    if fc == 0.0 {
        return Ok(s.success(c));
    }

    // `d` is the point the last update discarded and `e` the one before it;
    // they feed the interpolation. `e` starts as NaN, which reads as "not
    // available" to `well_separated`.
    let (mut d, mut fd): (f64, f64) = s.update_bracket(c, fc);
    let (mut e, mut fe): (f64, f64) = (f64::NAN, f64::NAN);
    s.iterations += 1;

    loop {
        s.iterations += 1;
        let half: f64 = s.half_width();

        // `k` interpolation steps. Each computes a fresh point: inverse cubic
        // through the four latest values when they are well separated and the
        // result lands inside the bracket, Newton steps on a quadratic
        // otherwise.
        for nsteps in 2..k + 2 {
            let [lo, hi] = s.ab;
            let [flo, fhi] = s.fab;
            let mut c: Option<f64> = None;
            if well_separated([flo, fhi, fd, fe]) {
                let c0: f64 = inverse_cubic_zero([lo, hi, d, e], [flo, fhi, fd, fe]);
                if lo < c0 && c0 < hi {
                    c = Some(c0);
                }
            }
            let c: f64 = c.unwrap_or_else(|| newton_quadratic(lo, hi, flo, fhi, d, fd, nsteps));
            let fc: f64 = s.call(c)?;
            if fc == 0.0 {
                return Ok(s.success(c));
            }
            (e, fe) = (d, fd);
            (d, fd) = s.update_bracket(c, fc);
        }

        // A double-length secant step from the end with the smaller residual
        let uix: usize = if s.fab[0].abs() < s.fab[1].abs() { 0 } else { 1 };
        let (u, fu): (f64, f64) = (s.ab[uix], s.fab[uix]);
        let slope: f64 = (s.fab[1] - s.fab[0]) / (s.ab[1] - s.ab[0]);
        let mut c: f64 = u - 2.0 * fu / slope;
        // Written as `!(… <= …)` so that a NaN or infinite `c` bisects too
        if !((c - u).abs() <= s.half_width()) {
            c = s.midpoint();
        } else if isclose(c, u, f64::EPSILON, 0.0) {
            // The step barely moved: the residuals at the two ends differ
            // enormously, or the root sits right at `u`. Nudge towards the
            // other end — a fixed fraction of the bracket in the first case,
            // about one tolerance in the second.
            if frexp_exponent(s.fab[uix]) < frexp_exponent(s.fab[1 - uix]) - 50 {
                c = (31.0 * s.ab[uix] + s.ab[1 - uix]) / 32.0;
            } else {
                let mm: f64 = if uix == 0 { 1.0 } else { -1.0 };
                c = u + (mm * c.abs() * rtol + mm * xtol);
            }
            if !(s.ab[0] < c && c < s.ab[1]) {
                c = s.midpoint();
            }
        }
        let fc: f64 = s.call(c)?;
        if fc == 0.0 {
            return Ok(s.success(c));
        }
        (e, fe) = (d, fd);
        (d, fd) = s.update_bracket(c, fc);

        // The bracket did not at least halve this iteration: bisect
        if s.half_width() > MU * half {
            (e, fe) = (d, fd);
            let z: f64 = s.midpoint();
            let fz: f64 = s.call(z)?;
            if fz == 0.0 {
                return Ok(s.success(z));
            }
            (d, fd) = s.update_bracket(z, fz);
        }

        // Result assessment, on the bracket itself — the secant point of the
        // final bracket rather than its midpoint: no extra call, and for a
        // smooth `f` accurate well past the tolerance. The worst case is now
        // the whole bracket rather than half of it, which this test still
        // bounds by the tolerance.
        if isclose(s.ab[0], s.ab[1], rtol, xtol) {
            return Ok(s.success(bracket_secant(s.ab[0], s.ab[1], s.fab[0], s.fab[1])));
        }
        if s.iterations >= maxiter {
            return Ok(RootResults::failure(
                s.midpoint(), s.iterations, s.funcalls, RootMethod::Toms748,
            ));
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub fn toms748_full<F, Args>(
    func: F, a: f64, b: f64, args: Args, k: usize, xtol: f64, rtol: f64, maxiter: usize,
) -> PMFResult<RootResults>
where
    F: Fn(f64, &Args) -> f64,
{
    check_inputs(a, b, k as i64, xtol, rtol, maxiter as i64)?;
    match solve(&func, a, b, &args, k, xtol, rtol, maxiter) {
        Ok(result) | Err(Halt::Nan(result)) => Ok(result),
        Err(Halt::Error(e)) => Err(e),
    }
}

/// Say so when `k` is above `K_MAX`, which the solver lowers to it. Shared by
/// `toms748` and `root_scalar`.
pub fn warn_if_clamped(py: Python<'_>, k: usize) -> PMFResult<()> {
    if k > K_MAX {
        PMFWarning::runtime(format!(
            "toms748: k={k} is above the maximum of {K_MAX}; using k={K_MAX}."
        )).emit(py)?;
    }
    Ok(())
}

// PYTHON
//-----------------------------------------------------------------------------#
/// # Algorithm 748 [toms748]
/// Finds a root of a scalar function inside a bracketing interval by inverse
/// cubic interpolation and Newton-quadratic steps, shrinking the bracket on
/// every iteration.
///
/// ## Description
/// `a < b` must be finite, and `f(a)` and `f(b)` must have opposite signs.
/// Each iteration takes `k` interpolation steps — inverse cubic through the
/// four latest points when their function values are well separated, Newton
/// steps on a quadratic otherwise — then a double-length secant step from the
/// end with the smaller residual, and bisects if the bracket has not at least
/// halved. Every new point replaces the end of the bracket on its side of the
/// root.
///
/// Unlike `brentq`, which may only shrink the bracket near the end, this
/// method tightens it on every iteration, so the bracket it returns is as
/// informative as the root. For a smooth `f`, `k = 1` reaches order about 2.7
/// with roughly 2 evaluations per iteration, and `k = 2` order about 4.6 with
/// roughly 3; larger `k` rarely helps.
///
/// The run stops once `|a - b| <= xtol + rtol * |b|` for the current bracket,
/// and returns the secant point between its two ends (no extra evaluation,
/// and for a smooth `f` accurate well beyond the tolerance), or as soon as
/// `f` is exactly zero at a point it evaluates. Because the test is on the
/// bracket rather than on a step, the default `xtol = 2e-12` only guarantees
/// that much for roots near zero; pass a smaller `xtol` (down to `5e-324`)
/// when the guarantee matters.
///
/// ## Arguments
/// * `f` — The function whose root is sought: `f(x, *args) -> float`.
/// * `a` — Lower end of the bracketing interval; must be finite.
/// * `b` — Upper end; must be finite, greater than `a`, and `f(b)` must have
///         the opposite sign to `f(a)`.
/// * `args` — Extra arguments passed to `f`. Accepts a scalar, tuple, or list
///            (default: `None`).
/// * `k` — Interpolation steps per iteration; must be at least `1`, and values
///         above `100` are lowered to `100` with a `RuntimeWarning`
///         (default: `1`).
/// * `xtol` — Absolute tolerance; must be positive (default: `2e-12`).
/// * `rtol` — Relative tolerance; must be at least `eps`
///            (default: `8.881784197001252e-16`).
/// * `maxiter` — Maximum number of iterations; must be at least `1`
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
/// sign, or if `f` returns NaN or an infinite value.
///
/// ## Examples
/// ```
/// >>> from rustylab.optimize import toms748
///
/// >>> def f(x):
/// ...     return x**3 - 1
///
/// >>> root, info = toms748(f, 0, 2, full_output=True)
/// >>> root
/// 1.0
/// >>> info.converged, info.method
/// (True, 'toms748')
///
/// >>> round(toms748(lambda x: x**3 - 2, 0, 2), 10)
/// 1.2599210499
///
/// >>> toms748(f, 2, 0)
/// Traceback (most recent call last):
///     ...
/// ValueError: a and b are not an interval [2.0, 0.0]
/// ```
///
/// ## References
/// * [Algorithm 748: Enclosing Zeros of Continuous Functions](https://doi.org/10.1145/210089.210111)
/// * [On Enclosing Simple Roots of Nonlinear Equations](https://doi.org/10.1090/S0025-5718-1993-1192965-2)
#[pyfunction(name = "toms748")]
#[pyo3(signature = (
    f,
    a,
    b,
    args = None,
    k = 1,
    xtol = 2e-12,
    rtol = 8.881784197001252e-16,
    maxiter = 100,
    full_output = false,
    disp = true
))]
#[allow(clippy::too_many_arguments)]
pub fn toms748_py<'py>(
    py: Python<'py>,
    f: Bound<'py, PyAny>,
    a: f64,
    b: f64,
    args: Option<Bound<'py, PyAny>>,
    k: i64,
    xtol: f64,
    rtol: f64,
    maxiter: i64,
    full_output: bool,
    disp: bool,
) -> PMFResult<Py<PyAny>> {
    let (k, maxiter) = check_inputs(a, b, k, xtol, rtol, maxiter)?;
    warn_if_clamped(py, k)?;
    let ctx: ScalarCtx<'py> = ScalarCtx::new(py, args.as_ref())?;

    // A callback that raises returns NaN to the solver, which stops at once;
    // `finish_py` then re-raises the original exception.
    let result: RootResults = {
        let ctx: &ScalarCtx<'py> = &ctx;
        toms748_full(|x: f64, _: &()| -> f64 { ctx.scalar(&f, x) }, a, b, (), k, xtol, rtol, maxiter)?
    };

    finish_py(py, &ctx, result, full_output, disp)
}
