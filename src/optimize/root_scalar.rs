//-----------------------------------------------------------------------------#
// ---- CRATES (PYTHON)
//-----------------------------------------------------------------------------#
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyString};
use crate::pyerr::{PMFError, PMFResult};
use crate::optimize::pycall::{opt, AnyPoints, Points, PyNumber, ScalarCtx};
use crate::optimize::rootfind::check_maxiter;
use crate::optimize::toms748::{check_inputs, warn_if_clamped};

//-----------------------------------------------------------------------------#
// ---- CRATES (RUST)
//-----------------------------------------------------------------------------#
use core::cell::{Cell, RefCell};
use core::f64::EPSILON;
use crate::constants::{NEWTON_TOL, ROOT_MAXITER, ROOT_RTOL_MIN, ROOT_XTOL};
use crate::optimize::bisect::bisect_full;
use crate::optimize::brentq::{brenth_full, brentq_full};
use crate::optimize::newton::{check_inputs as check_newton_inputs, newton_full, NewtonScalar};
use crate::optimize::results::RootResults;
use crate::optimize::ridder::ridder_full;
use crate::optimize::toms748::toms748_full;
use crate::utils::Complex64;

// RUST
//-----------------------------------------------------------------------------#
/// Every method `root_scalar` can dispatch to.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Method {
    Bisect,
    Brentq,
    Brenth,
    Ridder,
    Toms748,
    Newton,
    Secant,
    Halley,
}

impl Method {
    fn parse(name: &str) -> Option<Self> {
        Some(match name.to_lowercase().as_str() {
            "bisect" => Method::Bisect,
            "brentq" => Method::Brentq,
            "brenth" => Method::Brenth,
            "ridder" => Method::Ridder,
            "toms748" => Method::Toms748,
            "newton" => Method::Newton,
            "secant" => Method::Secant,
            "halley" => Method::Halley,
            _ => return None,
        })
    }

    fn name(self) -> &'static str {
        match self {
            Method::Bisect => "bisect",
            Method::Brentq => "brentq",
            Method::Brenth => "brenth",
            Method::Ridder => "ridder",
            Method::Toms748 => "toms748",
            Method::Newton => "newton",
            Method::Secant => "secant",
            Method::Halley => "halley",
        }
    }

    /// The methods that need a bracket rather than a starting point.
    fn is_bracketing(self) -> bool {
        matches!(self, Method::Bisect | Method::Brentq | Method::Brenth | Method::Ridder | Method::Toms748)
    }

    /// The keys `options` may hold for this method. The Newton family also
    /// takes `tol`, its own name for `xtol`. Every method accepts `disp` and
    /// `full_output`, as SciPy's does, and ignores them: `root_scalar` always
    /// reports a failed run in its result rather than raising.
    fn known_options(self) -> &'static [&'static str] {
        match self {
            Method::Toms748 => &["xtol", "rtol", "maxiter", "k", "disp", "full_output"],
            Method::Newton | Method::Secant | Method::Halley => {
                &["xtol", "tol", "rtol", "maxiter", "disp", "full_output"]
            }
            _ => &["xtol", "rtol", "maxiter", "disp", "full_output"],
        }
    }
}

/// A derivative argument, resolved: absent, a callable, or `True` - the
/// derivative comes back from `f` itself, alongside its value.
enum Deriv<'py> {
    Absent,
    Callable(Bound<'py, PyAny>),
    FromF,
}

impl<'py> Deriv<'py> {
    /// A callable is used as is; anything else is read by its truth value.
    fn parse(d: Option<Bound<'py, PyAny>>) -> PyResult<Self> {
        Ok(match d {
            None => Deriv::Absent,
            Some(d) if d.is_none() => Deriv::Absent,
            Some(d) if d.is_callable() => Deriv::Callable(d),
            Some(d) => if d.is_truthy()? { Deriv::FromF } else { Deriv::Absent },
        })
    }

    fn is_present(&self) -> bool {
        !matches!(self, Deriv::Absent)
    }
}

/// `f` when it returns its value and derivatives together. The last call is
/// cached, so asking for `f`, `f'` and `f''` at the same `x` costs one Python
/// call between them, and `calls` counts the Python calls actually made.
struct Memo<'a, 'py, T> {
    ctx: &'a ScalarCtx<'py>,
    f: &'a Bound<'py, PyAny>,
    /// How many values to read: 2 for `(f, f')`, 3 for `(f, f', f'')`.
    n: usize,
    x: Cell<Option<T>>,
    vals: RefCell<[T; 3]>,
    calls: Cell<usize>,
}

impl<T: NewtonScalar + PyNumber> Memo<'_, '_, T> {
    /// Item `i` of `f(x)`: the value for `0`, the derivatives after it.
    fn get(&self, x: T, i: usize) -> T {
        // `!=` rather than `==`, so a NaN `x` is never served from the cache
        if self.x.get().is_none_or(|cached: T| cached != x) {
            self.ctx.several(self.f, x, &mut self.vals.borrow_mut()[..self.n]);
            self.x.set(Some(x));
            self.calls.set(self.calls.get() + 1);
        }
        self.vals.borrow()[i]
    }
}

/// `f'(x)` by a forward difference, for `newton` with no derivative given.
/// The step is `√ε` relative to `max(1, |x|)`, taken towards `+∞` from a
/// non-negative `x` (real part, in the complex plane) and towards `-∞`
/// otherwise, then rounded to a step that `x` can actually take. In the
/// complex plane the step is real, which suits the holomorphic `f` Newton
/// needs there. Two evaluations of `f`; in root_scalar the first is the cached
/// `f(x)` Newton just computed.
fn forward_difference<T: NewtonScalar>(f: &dyn Fn(T) -> T, x: T) -> T {
    let f0: T = f(x);
    let sign: f64 = if x.parts().0 >= 0.0 { 1.0 } else { -1.0 };
    let h: f64 = EPSILON.sqrt() * sign * x.modulus().max(1.0);
    let xh: T = x + T::ONE.scale(h);
    (f(xh) - f0) / (xh - x)
}

/// The callables as the solvers see them, over `f64` or `Complex64`. With
/// `fprime=True` every one of them reads the same cached call to `f`.
struct Funcs<'a, 'py, T> {
    ctx: &'a ScalarCtx<'py>,
    f: &'a Bound<'py, PyAny>,
    fprime: &'a Deriv<'py>,
    fprime2: &'a Deriv<'py>,
    memo: Option<Memo<'a, 'py, T>>,
    /// Newton with no `fprime` differentiates by a forward difference from
    /// `f(x)`, the value Newton has just computed at the same `x`. The last
    /// value is kept so that it is not paid for twice.
    reuse_last: bool,
    last: Cell<Option<(T, T)>>,
}

impl<'a, 'py, T: NewtonScalar + PyNumber> Funcs<'a, 'py, T> {
    fn new(
        ctx: &'a ScalarCtx<'py>, f: &'a Bound<'py, PyAny>,
        fprime: &'a Deriv<'py>, fprime2: &'a Deriv<'py>, reuse_last: bool,
    ) -> Self {
        let memo: Option<Memo<'a, 'py, T>> = match (fprime, fprime2) {
            (_, Deriv::FromF) => Some(3),
            (Deriv::FromF, _) => Some(2),
            _ => None,
        }.map(|n: usize| Memo {
            ctx, f, n, x: Cell::new(None), vals: RefCell::new([<T as PyNumber>::NAN; 3]), calls: Cell::new(0),
        });
        Self { ctx, f, fprime, fprime2, memo, reuse_last, last: Cell::new(None) }
    }

    fn value(&self, x: T) -> T {
        if let Some(m) = &self.memo {
            return m.get(x, 0);
        }
        if self.reuse_last {
            // `==` is false for NaN, so a NaN `x` is never served from here
            if let Some((_, fx)) = self.last.get().filter(|&(cx, _): &(T, T)| cx == x) {
                return fx;
            }
            let fx: T = self.ctx.scalar(self.f, x);
            self.last.set(Some((x, fx)));
            return fx;
        }
        self.ctx.scalar(self.f, x)
    }

    fn derivative(&self, d: &Deriv<'py>, i: usize, x: T) -> T {
        match d {
            Deriv::Callable(c) => self.ctx.scalar(c, x),
            Deriv::FromF => self.memo.as_ref().expect("a memo exists whenever a derivative comes from f").get(x, i),
            Deriv::Absent => forward_difference(&|x: T| self.value(x), x),
        }
    }

    fn deriv1(&self, x: T) -> T {
        self.derivative(self.fprime, 1, x)
    }

    fn deriv2(&self, x: T) -> T {
        self.derivative(self.fprime2, 2, x)
    }

    /// With `fprime=True` or `fprime2=True`, `function_calls` counts the
    /// Python calls to `f`, each of which returns the derivatives too.
    fn count_calls(&self, mut result: RootResults) -> RootResults {
        if let Some(m) = &self.memo {
            result.function_calls = m.calls.get();
        }
        result
    }
}

/// A starting point for the Newton family, real or complex.
enum Start {
    Real(f64, Option<f64>),
    Complex(Complex64, Option<Complex64>),
}

/// The one number in `p`; an array start is `newton`'s to solve.
fn single<T: Copy>(p: Points<T>, name: &str) -> PMFResult<T> {
    match p.shape {
        None => Ok(p.values[0]),
        Some(_) => Err(PMFError::value(format!(
            "{name} must be a single number for root_scalar; newton takes an array"
        ))),
    }
}

/// `x0`, and `x1` for the secant method alone, read as `newton` reads them:
/// the run is in the complex plane as soon as either is complex, and an `x1`
/// that another method ignores cannot move it there.
fn parse_start<'py>(
    py: Python<'py>, x0: &Bound<'py, PyAny>, x1: Option<&Bound<'py, PyAny>>, secant: bool,
) -> PMFResult<Start> {
    let x0: AnyPoints = AnyPoints::parse(py, x0)?;
    let x1: Option<AnyPoints> = match x1 {
        Some(x1) if secant => Some(AnyPoints::parse(py, x1)?),
        _ => None,
    };
    Ok(match (x0, x1) {
        (AnyPoints::Real(x0), None) => Start::Real(single(x0, "x0")?, None),
        (AnyPoints::Real(x0), Some(AnyPoints::Real(x1))) => {
            Start::Real(single(x0, "x0")?, Some(single(x1, "x1")?))
        }
        (x0, x1) => Start::Complex(
            single(x0.into_complex(), "x0")?,
            x1.map(|x1: AnyPoints| single(x1.into_complex(), "x1")).transpose()?,
        ),
    })
}

/// Newton, Halley or secant from `x0`, over `f64` or `Complex64`, with the
/// method's own defaults for any tolerance left as `None`.
fn solve_newton_family<T: NewtonScalar + PyNumber>(
    funcs: &Funcs<'_, '_, T>, meth: Method, x0: T, x1: Option<T>,
    xtol: Option<f64>, rtol: Option<f64>, maxiter: Option<i64>,
) -> PMFResult<RootResults> {
    let (tol, rtol): (f64, f64) = (xtol.unwrap_or(NEWTON_TOL), rtol.unwrap_or(ROOT_RTOL_MIN));
    let maxiter: usize = check_newton_inputs(
        tol, maxiter.unwrap_or(ROOT_MAXITER as i64), x0, x1, meth == Method::Secant,
    )?;
    let f_rust = |x: T, _: &()| -> T { funcs.value(x) };
    let fp_rust = |x: T, _: &()| -> T { funcs.deriv1(x) };
    let fpp_rust = |x: T, _: &()| -> T { funcs.deriv2(x) };
    // `newton_full` picks its method from the derivatives it is given,
    // so each method gets exactly the ones it uses.
    let (fp, fpp, x1) = match meth {
        Method::Secant => (None, None, x1),
        Method::Newton => (Some(&fp_rust), None, None),
        _ => (Some(&fp_rust), Some(&fpp_rust), None),
    };
    Ok(newton_full(f_rust, x0, fp, (), tol, maxiter, fpp, x1, rtol))
}

/// The two ends of `bracket`. Any sequence of at least two numbers will do;
/// elements past the second are ignored.
fn parse_bracket(bracket: Option<&Bound<'_, PyAny>>, method: Method) -> PMFResult<(f64, f64)> {
    let needed = || PMFError::value(format!("Bracket needed for {}", method.name()));
    let Some(bracket) = bracket.filter(|b| !b.is_none() && !b.is_instance_of::<PyString>()) else {
        return Err(needed());
    };
    let items: Vec<Bound<'_, PyAny>> = bracket.extract().map_err(|_| needed())?;
    if items.len() < 2 {
        return Err(PMFError::value(format!(
            "`bracket` must hold two numbers, got {} for {}", items.len(), method.name()
        )));
    }
    Ok((items[0].extract()?, items[1].extract()?))
}

// PYTHON
//-----------------------------------------------------------------------------#
/// # Root Finding of a Scalar Function [root_scalar]
/// Finds a root of a scalar function with the chosen method, or with the best
/// one the given arguments allow.
///
/// ## Description
/// One entry point for every scalar root finder. Each method needs one of two
/// starting points: a `bracket` `[a, b]` across which `f` changes sign, or an
/// initial guess `x0`.
///
/// | method | needs | also uses |
/// |---|---|---|
/// | `'bisect'`, `'brentq'`, `'brenth'`, `'ridder'` | `bracket` | `xtol`, `rtol`, `maxiter` |
/// | `'toms748'` | `bracket` | `xtol`, `rtol`, `maxiter`, `options['k']` |
/// | `'newton'` | `x0` | `fprime` (estimated by forward differences when absent), `xtol`, `rtol`, `maxiter` |
/// | `'secant'` | `x0` | `x1`, `xtol`, `rtol`, `maxiter` |
/// | `'halley'` | `x0`, `fprime`, `fprime2` | `xtol`, `rtol`, `maxiter` |
///
/// With no `method`, a `bracket` selects `'brentq'`; otherwise `x0` selects
/// `'halley'` when both derivatives are given, `'newton'` when `fprime` is,
/// `'secant'` when `x1` is, and `'newton'` with an estimated derivative when
/// there is nothing else. Arguments the chosen method does not use are
/// ignored.
///
/// Tolerances left as `None` keep each method's own defaults, the same as
/// calling it directly. Unlike the standalone functions, a run that does not
/// converge is reported rather than raised: `converged` is `False` and `flag`
/// says why, with `'value error'` meaning `f` returned NaN at `root`. Invalid
/// arguments, a bracket without a sign change, and exceptions raised by `f`
/// still raise.
///
/// ## Arguments
/// * `f` — The function whose root is sought: `f(x, *args) -> float`. With
///         `fprime = True` it returns `(f(x), f'(x))` instead, and with
///         `fprime2 = True`, `(f(x), f'(x), f''(x))`.
/// * `args` — Extra arguments passed to `f` and its derivatives. Accepts a
///            scalar, tuple, or list (default: `None`).
/// * `method` — Solver name, case-insensitive: `'bisect'`, `'brentq'`,
///              `'brenth'`, `'ridder'`, `'toms748'`, `'newton'`, `'secant'` or
///              `'halley'` (default: `None`, chosen as described above).
/// * `bracket` — `[a, b]`, for the bracketing methods; elements past the
///               second are ignored (default: `None`).
/// * `fprime` — First derivative of `f`: a callable `fprime(x, *args)`, or
///              `True` when `f` returns it (default: `None`).
/// * `fprime2` — Second derivative of `f`: a callable `fprime2(x, *args)`, or
///               `True` when `f` returns both derivatives, in which case
///               `fprime` comes from `f` as well (default: `None`).
/// * `x0` — Initial guess, for the Newton family: a real or complex number. A
///          complex `x0` (or, for `'secant'`, a complex `x1`) runs the
///          iteration in the complex plane, as in `newton`, and `root` is
///          then complex. For an array of starting points, use `newton`
///          (default: `None`).
/// * `x1` — Second initial guess, for `'secant'`; real or complex
///          (default: `None`).
/// * `xtol` — Absolute tolerance (default: `None`, the method's own).
/// * `rtol` — Relative tolerance (default: `None`, the method's own).
/// * `maxiter` — Maximum number of iterations (default: `None`, the method's
///               own).
/// * `options` — Method-specific settings, as a dict, which take precedence
///               over the arguments above: `xtol`, `rtol` and `maxiter` for
///               every method, `k` for `'toms748'`, and `tol` (another name
///               for `xtol`) for the Newton family. `disp` and `full_output`
///               are accepted for every method, as in SciPy, and ignored.
///               Any other key raises `TypeError` (default: `None`).
///
/// ## Returns
/// A `RootResults`: `root` (a `complex` for a run in the complex plane),
/// `converged`, `flag`, `iterations`, `function_calls` and `method`. With
/// `fprime = True` or `fprime2 = True`, `function_calls` counts calls to `f`,
/// each of which returns the derivatives too.
///
/// ## Examples
/// ```
/// >>> from rustylab.optimize import root_scalar
///
/// >>> def f(x):
/// ...     return x**3 - 1
///
/// >>> sol = root_scalar(f, bracket=[0, 3], method='brentq')
/// >>> sol.root, sol.converged, sol.method
/// (1.0, True, 'brentq')
///
/// >>> sol = root_scalar(f, bracket=[0, 3])                # selects 'brentq'
/// >>> sol.method
/// 'brentq'
///
/// >>> sol = root_scalar(f, x0=0.2, fprime=lambda x: 3 * x**2)
/// >>> round(sol.root, 12), sol.method
/// (1.0, 'newton')
///
/// >>> def f_p_pp(x):
/// ...     return x**3 - 1, 3 * x**2, 6 * x
///
/// >>> sol = root_scalar(f_p_pp, x0=0.2, fprime=True, fprime2=True)
/// >>> round(sol.root, 12), sol.method
/// (1.0, 'halley')
/// >>> sol.iterations, sol.function_calls          # one call per point; the last finds f == 0
/// (7, 8)
///
/// >>> sol = root_scalar(f, bracket=[0, 0.5], method='bisect', maxiter=3)
/// Traceback (most recent call last):
///     ...
/// ValueError: f(a) and f(b) must have different signs
///
/// >>> root_scalar(f)
/// Traceback (most recent call last):
///     ...
/// ValueError: Unable to select a solver as neither bracket nor starting point provided.
/// ```
///
/// ## References
/// * [Root-finding algorithms](https://en.wikipedia.org/wiki/Root-finding_algorithms)
/// * [An Introduction to Numerical Analysis, Chapter 1](https://doi.org/10.1017/CBO9780511801181)
/// * [An Algorithm with Guaranteed Convergence for Finding a Zero of a Function](https://doi.org/10.1093/comjnl/14.4.422)
/// * [Two Efficient Algorithms with Guaranteed Convergence for Finding a Zero of a Function](https://doi.org/10.1145/355656.355659)
/// * [A New Algorithm for Computing a Single Root of a Real Continuous Function](https://doi.org/10.1109/TCS.1979.1084580)
/// * [Algorithm 748: Enclosing Zeros of Continuous Functions](https://doi.org/10.1145/210089.210111)
/// * [Newton–Raphson method](https://en.wikipedia.org/wiki/Newton%27s_method)
/// * [On the Geometry of Halley's Method](https://doi.org/10.2307/2975033)
/// * [Numerical Optimization, 2nd ed., Section 8.1](https://doi.org/10.1007/978-0-387-40065-5)
#[pyfunction(name = "root_scalar")]
#[pyo3(signature = (
    f,
    args = None,
    method = None,
    bracket = None,
    fprime = None,
    fprime2 = None,
    x0 = None,
    x1 = None,
    xtol = None,
    rtol = None,
    maxiter = None,
    options = None
))]
#[allow(clippy::too_many_arguments)]
pub fn root_scalar_py<'py>(
    py: Python<'py>,
    f: Bound<'py, PyAny>,
    args: Option<Bound<'py, PyAny>>,
    method: Option<String>,
    bracket: Option<Bound<'py, PyAny>>,
    fprime: Option<Bound<'py, PyAny>>,
    fprime2: Option<Bound<'py, PyAny>>,
    x0: Option<Bound<'py, PyAny>>,
    x1: Option<Bound<'py, PyAny>>,
    xtol: Option<f64>,
    rtol: Option<f64>,
    maxiter: Option<i64>,
    options: Option<Bound<'py, PyDict>>,
) -> PMFResult<RootResults> {
    // Derivatives: `fprime2=True` means `f` returns both, so `fprime` comes
    // from `f` too, whatever was passed for it.
    let fprime2: Deriv<'py> = Deriv::parse(fprime2)?;
    let fprime: Deriv<'py> = match fprime2 {
        Deriv::FromF => Deriv::FromF,
        _ => Deriv::parse(fprime)?,
    };

    // Method: the one named, or the best the arguments allow
    let bracketed: bool = bracket.as_ref().is_some_and(|b| !b.is_none());
    let name: String = match method.filter(|m| !m.is_empty()) {
        Some(m) => m,
        None if bracketed => "brentq".to_owned(),
        None if x0.is_some() => {
            if fprime.is_present() && fprime2.is_present() { "halley" }
            else if fprime.is_present() { "newton" }
            else if x1.is_some() { "secant" }
            else { "newton" }
        }.to_owned(),
        None => return Err(PMFError::value(
            "Unable to select a solver as neither bracket nor starting point provided."
        )),
    };
    let meth: Method = Method::parse(&name)
        .ok_or_else(|| PMFError::value(format!("Unknown solver {}", name.to_lowercase())))?;

    // Options override the explicit arguments; an unknown key is an error,
    // as an unexpected keyword would be.
    let (mut xtol, mut rtol, mut maxiter, mut k): (Option<f64>, Option<f64>, Option<i64>, Option<i64>) =
        (xtol, rtol, maxiter, None);
    if let Some(options) = options.as_ref() {
        for key in options.keys() {
            let key: String = key.extract().unwrap_or_else(|_| key.to_string());
            if !meth.known_options().contains(&key.as_str()) {
                return Err(PMFError::type_error(format!(
                    "root_scalar() got an unexpected option '{key}' for method='{}'", meth.name()
                )));
            }
        }
        // `xtol` outranks `tol` when both are set
        xtol = opt(options, "xtol")?.or(opt(options, "tol")?).or(xtol);
        rtol = opt(options, "rtol")?.or(rtol);
        maxiter = opt(options, "maxiter")?.or(maxiter);
        k = opt(options, "k")?;
    }

    // What each method needs before it can start
    let start: Result<(f64, f64), Start> = if meth.is_bracketing() {
        Ok(parse_bracket(bracket.as_ref(), meth)?)
    } else {
        let x0: &Bound<'py, PyAny> = x0.as_ref().ok_or_else(|| {
            PMFError::value(format!("x0 must not be None for {}", meth.name()))
        })?;
        if meth == Method::Halley {
            if !fprime.is_present() {
                return Err(PMFError::value("fprime must be specified for halley"));
            }
            if !fprime2.is_present() {
                return Err(PMFError::value("fprime2 must be specified for halley"));
            }
        }
        Err(parse_start(py, x0, x1.as_ref(), meth == Method::Secant)?)
    };

    let ctx: ScalarCtx<'py> = ScalarCtx::new(py, args.as_ref())?;
    let reuse_last: bool = meth == Method::Newton && !fprime.is_present();

    let solved: PMFResult<RootResults> = match start {
        Ok((a, b)) => {
            let funcs: Funcs<'_, 'py, f64> = Funcs::new(&ctx, &f, &fprime, &fprime2, false);
            let f_rust = |x: f64, _: &()| -> f64 { funcs.value(x) };
            let solved: PMFResult<RootResults> = if meth == Method::Toms748 {
                let k: i64 = k.unwrap_or(1);
                let maxiter: i64 = maxiter.unwrap_or(ROOT_MAXITER as i64);
                let (k, maxiter) = check_inputs(
                    a, b, k, xtol.unwrap_or(ROOT_XTOL), rtol.unwrap_or(ROOT_RTOL_MIN), maxiter,
                )?;
                warn_if_clamped(py, k)?;
                toms748_full(f_rust, a, b, (), k, xtol.unwrap_or(ROOT_XTOL), rtol.unwrap_or(ROOT_RTOL_MIN), maxiter)
            } else {
                let maxiter: usize = match maxiter {
                    Some(m) => check_maxiter(m)?,
                    None => ROOT_MAXITER,
                };
                let (xtol, rtol): (f64, f64) = (xtol.unwrap_or(ROOT_XTOL), rtol.unwrap_or(ROOT_RTOL_MIN));
                match meth {
                    Method::Bisect => bisect_full(f_rust, a, b, (), xtol, rtol, maxiter),
                    Method::Brentq => brentq_full(f_rust, a, b, (), xtol, rtol, maxiter),
                    Method::Brenth => brenth_full(f_rust, a, b, (), xtol, rtol, maxiter),
                    _ => ridder_full(f_rust, a, b, (), xtol, rtol, maxiter),
                }
            };
            solved.map(|r: RootResults| funcs.count_calls(r))
        }
        Err(Start::Real(x0, x1)) => {
            let funcs: Funcs<'_, 'py, f64> = Funcs::new(&ctx, &f, &fprime, &fprime2, reuse_last);
            solve_newton_family(&funcs, meth, x0, x1, xtol, rtol, maxiter)
                .map(|r: RootResults| funcs.count_calls(r))
        }
        Err(Start::Complex(x0, x1)) => {
            let funcs: Funcs<'_, 'py, Complex64> = Funcs::new(&ctx, &f, &fprime, &fprime2, reuse_last);
            solve_newton_family(&funcs, meth, x0, x1, xtol, rtol, maxiter)
                .map(|r: RootResults| funcs.count_calls(r))
        }
    };

    // An exception raised by `f` outranks whatever the solver made of the NaN
    // it was handed in its place.
    if let Some(err) = ctx.take_err() {
        return Err(err);
    }
    solved
}
