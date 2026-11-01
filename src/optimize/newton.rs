//-----------------------------------------------------------------------------#
// ---- CRATES (PYTHON)
//-----------------------------------------------------------------------------#
use pyo3::prelude::*;
use crate::pyerr::{PMFError, PMFResult, PMFWarning};
use crate::optimize::pycall::{AnyPoints, ElementCtx, Points, PyNumber, ScalarCtx};
use crate::optimize::results::{RootFlag, RootMethod, RootResults};
use crate::optimize::rootfind::{finish_py, fmt_g, nan_error};

//-----------------------------------------------------------------------------#
// ---- CRATES (RUST)
//-----------------------------------------------------------------------------#
use rayon::prelude::*;
use std::ops::{Add, Div, Mul, Sub};
use crate::constants::ROOT_PAR_MIN_ELEMS;
use crate::utils::{Complex64, broadcast_grain, in_pool};

// RUST
//-----------------------------------------------------------------------------#
/// The arithmetic the iteration needs from the numbers it runs on: `f64` on
/// the real line, `Complex64` in the complex plane. Every test the iteration
/// makes on a size goes through `modulus`, so one set of tolerances serves
/// both.
pub trait NewtonScalar:
    Copy + PartialEq + Send + Sync
    + Add<Output = Self> + Sub<Output = Self> + Mul<Output = Self> + Div<Output = Self>
{
    const ZERO: Self;
    const ONE: Self;
    /// `k·self`, for a real `k`.
    fn scale(self, k: f64) -> Self;
    /// `|self|`.
    fn modulus(self) -> f64;
    fn is_nan(self) -> bool;
    fn is_finite(self) -> bool;
    /// The secant method's second point when none is given. It steps away
    /// from `x0` both relatively and absolutely: a purely relative step
    /// vanishes for a tiny `x0`, and the two values of `f` are then identical.
    fn default_x1(x0: Self) -> Self;
    /// The real part and, in the complex plane, the imaginary one.
    fn parts(self) -> (f64, Option<f64>);
}

impl NewtonScalar for f64 {
    const ZERO: f64 = 0.0;
    const ONE: f64 = 1.0;

    fn scale(self, k: f64) -> f64 {
        k * self
    }

    fn modulus(self) -> f64 {
        self.abs()
    }

    fn is_nan(self) -> bool {
        f64::is_nan(self)
    }

    fn is_finite(self) -> bool {
        f64::is_finite(self)
    }

    fn default_x1(x0: f64) -> f64 {
        let p: f64 = x0 * (1.0 + 1e-4);
        p + if p >= 0.0 { 1e-4 } else { -1e-4 }
    }

    fn parts(self) -> (f64, Option<f64>) {
        (self, None)
    }
}

impl NewtonScalar for Complex64 {
    const ZERO: Complex64 = Complex64::new(0.0, 0.0);
    const ONE: Complex64 = Complex64::new(1.0, 0.0);

    fn scale(self, k: f64) -> Complex64 {
        Complex64::new(k * self.re, k * self.im)
    }

    fn modulus(self) -> f64 {
        self.norm()
    }

    fn is_nan(self) -> bool {
        Complex64::is_nan(self)
    }

    fn is_finite(self) -> bool {
        Complex64::is_finite(self)
    }

    // The real part is nudged, to the side of `0` that `p` falls on when complex
    // numbers are ordered by real part, then imaginary
    fn default_x1(x0: Complex64) -> Complex64 {
        let p: Complex64 = x0.scale(1.0 + 1e-4);
        let up: bool = p.re > 0.0 || (p.re == 0.0 && p.im >= 0.0);
        Complex64::new(p.re + if up { 1e-4 } else { -1e-4 }, p.im)
    }

    fn parts(self) -> (f64, Option<f64>) {
        (self.re, Some(self.im))
    }
}

/// How far the point a step lands on may still be from the root, as a
/// multiple of the step. Near a simple root the steps shrink quadratically
/// and the step itself bounds the error: `1`. Near a repeated root they
/// shrink linearly, each the last one times a ratio `q` (about `(m - 1)/m` for
/// Newton at a root of multiplicity `m`), and the steps still to come sum to
/// `q/(1 - q)` of this one: twice the step for a triple root. In the complex
/// plane `q` may also turn the steps, which then partly cancel, so the moduli
/// are of `q` and of `1 - q`. Read off two consecutive steps; never below `1`,
/// so the stopping test can only get stricter. A ratio of `1` or more is not
/// convergence, and says nothing.
fn remaining_error_factor<T: NewtonScalar>(step: T, prev_step: T) -> f64 {
    if prev_step == T::ZERO {
        return 1.0;
    }
    let ratio: T = step / prev_step;
    let size: f64 = ratio.modulus();
    if size < 1.0 { (size / (T::ONE - ratio).modulus()).max(1.0) } else { 1.0 }
}

/// Which of the callables an element waits on.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Which {
    Func,
    Fprime,
    Fprime2,
}

/// The method the derivatives on hand allow: Halley's with both, Newton's
/// with the first alone, the secant method otherwise.
pub fn method_for(fprime: bool, fprime2: bool) -> RootMethod {
    match (fprime, fprime2) {
        (true, true) => RootMethod::Halley,
        (true, false) => RootMethod::Newton,
        (false, _) => RootMethod::Secant,
    }
}

/// One element's run: what `RootResults` reports, in the run's own numbers,
/// and whether it stopped on a zero derivative (`zero_der`).
#[derive(Debug, Clone, Copy)]
pub struct NewtonRun<T> {
    pub root: T,
    pub iterations: usize,
    pub function_calls: usize,
    pub flag: RootFlag,
    pub method: RootMethod,
    pub zero_der: bool,
}

impl<T: NewtonScalar> NewtonRun<T> {
    pub fn into_results(self) -> RootResults {
        let (root, root_imag): (f64, Option<f64>) = self.root.parts();
        RootResults {
            root,
            root_imag,
            iterations: self.iterations,
            function_calls: self.function_calls,
            flag: self.flag,
            method: self.method,
        }
    }
}

/// Where an element stands: which value it waits for, and what it already
/// knows about the current iterate.
#[derive(Debug, Clone, Copy)]
enum Stage<T> {
    /// Secant: `f` at the second point, before the first iteration.
    SecantStart,
    /// `f` at `x`.
    Func,
    /// Newton and Halley: `f'` at `x`, `f(x)` known.
    Fprime { f_x: T },
    /// Halley: `f''` at `x`, `f(x)` and `f'(x)` known.
    Fprime2 { f_x: T, f1: T },
    Done { flag: RootFlag, zero_der: bool },
}

/// One root-finding run, as a machine that asks for one value at a time and
/// is handed it back. Kept apart from how the values are obtained, so that a
/// scalar start and every element of an array start share the same
/// iteration, and an array's elements can be evaluated together.
struct Element<T> {
    method: RootMethod,
    x: T,
    /// Secant only: the previous point and `f` there.
    x_prev: T,
    f_prev: T,
    prev_step: T,
    iters: usize,
    funcalls: usize,
    tol: f64,
    rtol: f64,
    maxiter: usize,
    stage: Stage<T>,
}

impl<T: NewtonScalar> Element<T> {
    fn new(method: RootMethod, x0: T, x1: Option<T>, tol: f64, rtol: f64, maxiter: usize) -> Self {
        let mut elem: Self = Self {
            method, x: x0, x_prev: x0, f_prev: T::ZERO, prev_step: T::ZERO,
            iters: 0, funcalls: 0, tol, rtol, maxiter, stage: Stage::Func,
        };
        if method == RootMethod::Secant {
            // Only the secant method needs the second point / f_prev
            elem.x_prev = x1.filter(|&x1: &T| x1 != x0).unwrap_or_else(|| T::default_x1(x0));
            elem.stage = Stage::SecantStart;
        } else {
            elem.next_iteration();
        }
        elem
    }

    /// The callable this element waits on and the point to evaluate it at;
    /// `None` once it is done.
    fn wants(&self) -> Option<(Which, T)> {
        match self.stage {
            Stage::SecantStart => Some((Which::Func, self.x_prev)),
            Stage::Func => Some((Which::Func, self.x)),
            Stage::Fprime { .. } => Some((Which::Fprime, self.x)),
            Stage::Fprime2 { .. } => Some((Which::Fprime2, self.x)),
            Stage::Done { .. } => None,
        }
    }

    /// Hand the element the value `wants` asked for.
    fn give(&mut self, value: T) {
        self.funcalls += 1;
        let stage: Stage<T> = self.stage;
        match stage {
            Stage::SecantStart => self.secant_start(value),
            Stage::Func if self.method == RootMethod::Secant => self.secant_step(value),
            Stage::Func => {
                // `x` is an exact root: stop before paying for the derivatives.
                // This iteration took no step, so it is not counted.
                if value == T::ZERO {
                    return self.finish(self.x, self.iters - 1, RootFlag::Converged, false);
                }
                // NaN: nothing to step from, so stop here rather than iterate on it
                if value.is_nan() {
                    return self.finish(self.x, self.iters - 1, RootFlag::ValueError, false);
                }
                self.stage = Stage::Fprime { f_x: value };
            }
            Stage::Fprime { f_x } if self.method == RootMethod::Halley => {
                self.stage = Stage::Fprime2 { f_x, f1: value };
            }
            Stage::Fprime { f_x } => self.newton_step(f_x, value),
            Stage::Fprime2 { f_x, f1 } => self.halley_step(f_x, f1, value),
            Stage::Done { .. } => unreachable!("a finished element asks for nothing"),
        }
    }

    fn finish(&mut self, root: T, iterations: usize, flag: RootFlag, zero_der: bool) {
        self.x = root;
        self.iters = iterations;
        self.stage = Stage::Done { flag, zero_der };
    }

    /// Iterations Check — `iters` has not been spent yet once it passes
    /// `maxiter`, so the budget that was actually consumed is `maxiter`.
    fn next_iteration(&mut self) {
        self.iters += 1;
        if self.iters > self.maxiter {
            return self.finish(self.x, self.maxiter, RootFlag::ConvergenceError, false);
        }
        self.stage = Stage::Func;
    }

    /// Result assessment — on the error the step leaves behind, which near a
    /// repeated root is a multiple of the step itself — then carry state to
    /// the next iteration, from `x_new`.
    fn advance(&mut self, x_new: T, step: T) {
        // The factor is at least 1, so it only needs forming for a step
        // already within the bound
        let bound: f64 = self.tol + self.rtol * self.x.modulus();
        let size: f64 = step.modulus();
        if size < bound && size * remaining_error_factor(step, self.prev_step) < bound {
            return self.finish(x_new, self.iters, RootFlag::Converged, false);
        }
        self.prev_step = step;
        self.x = x_new;
        self.next_iteration();
    }

    /// Newton–Raphson.
    fn newton_step(&mut self, f_x: T, f1: T) {
        // No further increment possible — an infinite derivative included,
        // whose zero step would otherwise read as convergence
        let delta: T = f_x / f1;
        if f1 == T::ZERO || !f1.is_finite() || !delta.is_finite() {
            return self.finish(self.x, self.iters, RootFlag::ConvergenceError, f1 == T::ZERO);
        }
        self.advance(self.x - delta, delta);
    }

    /// Halley's method.
    fn halley_step(&mut self, f_x: T, f1: T, f2: T) {
        // No further increment possible
        if f1 == T::ZERO || !f1.is_finite() {
            return self.finish(self.x, self.iters, RootFlag::ConvergenceError, f1 == T::ZERO);
        }

        // Halley's step is the Newton step divided by `1 - adj`, where
        // `adj = f·f''/(2·f'²)` is built from ratios: the product `f·f''`
        // overflows long before the step does. The correction is applied
        // only while `|adj| < 1`; beyond that it would reverse the step
        // (`adj > 1`) or blow it up (`adj → 1`), and the plain Newton step is
        // the safer move. A NaN `f''` falls back the same way.
        let newton_step: T = f_x / f1;
        let adj: T = newton_step.scale(0.5) * (f2 / f1);
        let delta: T = if adj.modulus() < 1.0 { newton_step / (T::ONE - adj) } else { newton_step };
        if !delta.is_finite() {
            return self.finish(self.x, self.iters, RootFlag::ConvergenceError, false);
        }
        self.advance(self.x - delta, delta);
    }

    /// Secant method: `f` at the second point, before the first iteration.
    fn secant_start(&mut self, f_prev: T) {
        if f_prev.is_nan() {
            return self.finish(self.x_prev, 0, RootFlag::ValueError, false);
        }
        // The second point is an exact root: nothing to iterate on. Caught
        // here, before `f_x - f_prev` can vanish because `f(x0)` happens to be
        // zero too.
        if f_prev == T::ZERO {
            return self.finish(self.x_prev, 0, RootFlag::Converged, false);
        }
        // An infinite `f_prev` turns every step into `x·(f_x / ∞) = 0`, which
        // the step test would read as convergence at `x0`.
        if !f_prev.is_finite() {
            return self.finish(self.x, 0, RootFlag::ConvergenceError, false);
        }
        self.f_prev = f_prev;
        self.next_iteration();
    }

    /// Secant method: one iteration, from `f` at `x`.
    fn secant_step(&mut self, f_x: T) {
        if f_x.is_nan() {
            return self.finish(self.x, self.iters - 1, RootFlag::ValueError, false);
        }
        let denom: T = f_x - self.f_prev;

        // No further increment possible
        if denom == T::ZERO {
            return self.finish(self.x, self.iters, RootFlag::ConvergenceError, true);
        }

        // The ratio of `f` values is formed first, so the step neither
        // overflows for huge `f` nor underflows for tiny `f`. Values of opposite
        // sign near `f64::MAX` can still overflow `denom`, whose zero ratio
        // would read as convergence; halved, they cannot.
        let ratio: T = if denom.is_finite() {
            f_x / denom
        } else {
            let half: T = f_x.scale(0.5);
            half / (half - self.f_prev.scale(0.5))
        };
        let x_new: T = self.x - (self.x - self.x_prev) * ratio;
        if !x_new.is_finite() {
            return self.finish(self.x, self.iters, RootFlag::ConvergenceError, false);
        }
        let step: T = x_new - self.x;
        self.x_prev = self.x;
        self.f_prev = f_x;
        self.advance(x_new, step);
    }

    fn into_run(self) -> NewtonRun<T> {
        let Stage::Done { flag, zero_der } = self.stage else {
            unreachable!("an element is read only once it is done");
        };
        NewtonRun {
            root: self.x, iterations: self.iters, function_calls: self.funcalls,
            flag, method: self.method, zero_der,
        }
    }
}

/// Newton–Raphson, Halley's or the secant method from `x0`, whichever the
/// derivatives on hand allow (`method_for`), over `f64` or `Complex64`. The
/// iteration lives in `Element`; this drives a single one by calling the
/// closures directly, with no allocation.
pub fn newton_full<T, F, FP, FPP, Args>(
    func: F, x0: T, fprime: Option<FP>, args: Args,
    tol: f64, maxiter: usize, fprime2: Option<FPP>,
    x1: Option<T>, rtol: f64,
) -> RootResults
where
    T:   NewtonScalar,
    F:   Fn(T, &Args) -> T,
    FP:  Fn(T, &Args) -> T,
    FPP: Fn(T, &Args) -> T,
{
    let method: RootMethod = method_for(fprime.is_some(), fprime2.is_some());
    let mut elem: Element<T> = Element::new(method, x0, x1, tol, rtol, maxiter);
    while let Some((which, at)) = elem.wants() {
        let value: T = match which {
            Which::Func => func(at, &args),
            Which::Fprime => fprime.as_ref().expect("Newton and Halley are only chosen with `fprime`")(at, &args),
            Which::Fprime2 => fprime2.as_ref().expect("Halley is only chosen with `fprime2`")(at, &args),
        };
        elem.give(value);
    }
    elem.into_run().into_results()
}

/// One step of every element still running: hand it its value, and put the
/// point it stands at next in `at`. Running elements move in lockstep, so all
/// of them wait on the same callable, which is returned; `None` once all are
/// done.
fn give_all<T: NewtonScalar>(elems: &mut [Element<T>], values: &[T], at: &mut [T]) -> Option<Which> {
    let mut next: Option<Which> = None;
    for ((e, &v), p) in elems.iter_mut().zip(values).zip(at.iter_mut()) {
        if e.wants().is_some() {
            e.give(v);
        }
        *p = match e.wants() {
            Some((which, x)) => { next = Some(which); x }
            None => e.x,
        };
    }
    next
}

/// `give_all` across the pool. Elements are independent, so no split is
/// observable in the result.
fn give_all_par<T: NewtonScalar>(elems: &mut [Element<T>], values: &[T], at: &mut [T]) -> Option<Which> {
    let grain: usize = broadcast_grain(elems.len());
    elems.par_chunks_mut(grain)
        .zip(values.par_chunks(grain))
        .zip(at.par_chunks_mut(grain))
        .map(|((e, v), p): ((&mut [Element<T>], &[T]), &mut [T])| give_all(e, v, p))
        .reduce(|| None, Option::or)
}

/// `newton_full` over many starting points at once, one independent run per
/// element. `eval(which, at, out)` evaluates one callable at every point in
/// `at` into `out` (one call covers every element still waiting on it). The
/// elements that are not waiting are passed at their last point, and their
/// values are ignored. Each element ends exactly as `newton_full` from its own
/// start would, function-call count included. Past `ROOT_PAR_MIN_ELEMS` the
/// work between two calls of `eval` runs on the crate pool, with the GIL
/// released.
pub fn newton_elementwise<T, E>(
    py: Python<'_>, mut eval: E, x0: &[T], x1: Option<&[T]>, method: RootMethod,
    tol: f64, maxiter: usize, rtol: f64,
) -> Vec<NewtonRun<T>>
where
    T: NewtonScalar,
    E: FnMut(Which, &[T], &mut [T]),
{
    let mut elems: Vec<Element<T>> = x0.iter().enumerate()
        .map(|(i, &x): (usize, &T)| Element::new(method, x, x1.map(|x1: &[T]| x1[i]), tol, rtol, maxiter))
        .collect();
    let mut at: Vec<T> = elems.iter()
        .map(|e: &Element<T>| e.wants().map_or(e.x, |(_, x): (Which, T)| x))
        .collect();
    let mut values: Vec<T> = vec![T::ZERO; x0.len()];

    // `f` first, then the derivatives in the order the methods use them
    let mut next: Option<Which> = elems.iter().find_map(Element::wants).map(|(which, _): (Which, T)| which);
    let parallel: bool = x0.len() >= ROOT_PAR_MIN_ELEMS;
    while let Some(which) = next {
        eval(which, &at, &mut values);
        next = if parallel {
            py.detach(|| in_pool(|| give_all_par(&mut elems, &values, &mut at)))
        } else {
            give_all(&mut elems, &values, &mut at)
        };
    }
    elems.into_iter().map(Element::into_run).collect()
}

/// Validate what a Python caller passed, and resolve `maxiter` to a count.
/// Kept out of `newton_full`, which Rust callers may drive outside these
/// limits on purpose: `stats::prob_dists::t` takes exactly one Halley step by
/// passing `tol = 0` and `maxiter = 1`. `maxiter` arrives signed, so that a
/// negative value gets this message rather than an `OverflowError`.
pub fn check_inputs(tol: f64, maxiter: i64, x0: f64, x1: Option<f64>, secant: bool) -> PMFResult<usize> {
    let maxiter: usize = check_tol_maxiter(tol, maxiter)?;
    check_distinct(&[x0], x1.as_ref().map(std::slice::from_ref), secant)?;
    Ok(maxiter)
}

/// The checks of `check_inputs` that do not depend on the starting point.
fn check_tol_maxiter(tol: f64, maxiter: i64) -> PMFResult<usize> {
    // A non-positive `tol` could only be met by a step of exactly zero
    if tol <= 0.0 {
        return Err(PMFError::value(format!("tol too small ({} <= 0)", fmt_g(tol))));
    }
    if maxiter < 1 {
        return Err(PMFError::value("maxiter must be greater than 0"));
    }
    Ok(maxiter as usize)
}

/// A second guess equal to the first gives the secant method no slope — at
/// any element, for an array start.
fn check_distinct<T: PartialEq>(x0: &[T], x1: Option<&[T]>, secant: bool) -> PMFResult<()> {
    if secant && x1.is_some_and(|x1: &[T]| x0.iter().zip(x1).any(|(a, b): (&T, &T)| a == b)) {
        return Err(PMFError::value("x1 and x0 must be different"));
    }
    Ok(())
}

// PYTHON
//-----------------------------------------------------------------------------#
/// One Python call to `newton`: the callables and the settings, gathered so
/// that the real and the complex runs share one body.
struct NewtonCall<'a, 'py> {
    py: Python<'py>,
    func: &'a Bound<'py, PyAny>,
    fprime: Option<&'a Bound<'py, PyAny>>,
    fprime2: Option<&'a Bound<'py, PyAny>>,
    args: Option<&'a Bound<'py, PyAny>>,
    method: RootMethod,
    tol: f64,
    maxiter: usize,
    rtol: f64,
    full_output: bool,
    disp: bool,
}

impl<'a, 'py> NewtonCall<'a, 'py> {
    fn solve<T: NewtonScalar + PyNumber>(&self, x0: Points<T>, x1: Option<Points<T>>) -> PMFResult<Py<PyAny>> {
        // `x1` takes `x0`'s shape: a single number stands for every element
        let n: usize = x0.values.len();
        let x1: Option<Vec<T>> = match x1 {
            None => None,
            Some(x1) if x1.shape.is_none() => Some(vec![x1.values[0]; n]),
            Some(x1) if x1.shape == x0.shape => Some(x1.values),
            Some(_) => return Err(PMFError::value("x1 must be a single number or have the same shape as x0")),
        };
        check_distinct(&x0.values, x1.as_deref(), self.method == RootMethod::Secant)?;
        match x0.shape {
            None => self.scalar(x0.values[0], x1.map(|x1: Vec<T>| x1[0])),
            Some(shape) => self.elementwise(&x0.values, x1.as_deref(), shape),
        }
    }

    fn scalar<T: NewtonScalar + PyNumber>(&self, x0: T, x1: Option<T>) -> PMFResult<Py<PyAny>> {
        let ctx: ScalarCtx<'py> = ScalarCtx::new(self.py, self.args)?;

        // The callbacks go over as plain closures; the first exception any of them
        // raises is stored in `ctx`, and `finish_py` re-raises it with its own
        // type intact.
        let result: RootResults = {
            let ctx: &ScalarCtx<'py> = &ctx;
            let func_rust    = |x: T, _: &()| -> T { ctx.scalar(self.func, x) };
            let fprime_rust  = self.fprime.map( |fp: &Bound<'py, PyAny>|  move |x: T, _: &()| -> T { ctx.scalar(fp, x) });
            let fprime2_rust = self.fprime2.map(|fpp: &Bound<'py, PyAny>| move |x: T, _: &()| -> T { ctx.scalar(fpp, x) });
            newton_full(func_rust, x0, fprime_rust, (), self.tol, self.maxiter, fprime2_rust, x1, self.rtol)
        };

        finish_py(self.py, &ctx, result, self.full_output, self.disp)
    }

    fn elementwise<T: NewtonScalar + PyNumber>(
        &self, x0: &[T], x1: Option<&[T]>, shape: Vec<usize>,
    ) -> PMFResult<Py<PyAny>> {
        let ctx: ElementCtx<'py> = ElementCtx::new(self.py, self.args, shape)?;
        let runs: Vec<NewtonRun<T>> = {
            let ctx: &ElementCtx<'py> = &ctx;
            let eval = |which: Which, x: &[T], out: &mut [T]| {
                let callable: &Bound<'py, PyAny> = match which {
                    Which::Func => self.func,
                    Which::Fprime => self.fprime.expect("Newton and Halley are only chosen with `fprime`"),
                    Which::Fprime2 => self.fprime2.expect("Halley is only chosen with `fprime2`"),
                };
                ctx.values_into(callable, x, out);
            };
            newton_elementwise(self.py, eval, x0, x1, self.method, self.tol, self.maxiter, self.rtol)
        };
        self.finish_elementwise(&ctx, &runs)
    }

    /// The tail of an elementwise run: a callback's exception first, then a
    /// NaN at any element as in the scalar case, then a warning for elements
    /// that stopped on a zero derivative or did not converge, and an error
    /// when none converged. `disp = False` silences all but the callback's
    /// exception: the caller has asked for each element's outcome, and one NaN
    /// should not cost the others theirs, so it is reported as an element that
    /// did not converge, at the point it stopped.
    fn finish_elementwise<T: NewtonScalar + PyNumber>(
        &self, ctx: &ElementCtx<'py>, runs: &[NewtonRun<T>],
    ) -> PMFResult<Py<PyAny>> {
        if let Some(err) = ctx.take_err() {
            return Err(err);
        }
        if self.disp {
            if let Some(run) = runs.iter().find(|r: &&NewtonRun<T>| r.flag == RootFlag::ValueError) {
                return Err(nan_error(&run.root.to_py(self.py)));
            }
            let share = |k: usize| -> &'static str { if k == runs.len() { "all" } else { "some" } };
            let zero_der: usize = runs.iter().filter(|r: &&NewtonRun<T>| r.zero_der).count();
            let failed: usize = runs.iter().filter(|r: &&NewtonRun<T>| r.flag != RootFlag::Converged).count();
            if failed > 0 && failed == runs.len() {
                return Err(PMFError::runtime(if zero_der > 0 {
                    format!("no element converged: {} derivatives were zero", share(zero_der))
                } else {
                    format!("all failed to converge after {} iterations", self.maxiter)
                }));
            }
            if zero_der > 0 {
                PMFWarning::runtime(format!("{} derivatives were zero", share(zero_der))).emit(self.py)?;
            } else if failed > 0 {
                PMFWarning::runtime(format!("some failed to converge after {} iterations", self.maxiter)).emit(self.py)?;
            }
        }

        let roots: Bound<'py, PyAny> = ctx.array(&runs.iter().map(|r: &NewtonRun<T>| r.root).collect::<Vec<T>>())?;
        if !self.full_output {
            return Ok(roots.unbind());
        }

        // A named tuple of the roots and two flag arrays
        let converged: Bound<'py, PyAny> = ctx.flags(&runs.iter().map(|r: &NewtonRun<T>| r.flag == RootFlag::Converged).collect::<Vec<bool>>())?;
        let zero_der: Bound<'py, PyAny> = ctx.flags(&runs.iter().map(|r: &NewtonRun<T>| r.zero_der).collect::<Vec<bool>>())?;
        let result: Bound<'py, PyAny> = self.py.import("collections")?
            .getattr("namedtuple")?
            .call1(("result", ("root", "converged", "zero_der")))?;
        Ok(result.call1((roots, converged, zero_der))?.unbind())
    }
}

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
/// A complex `x0` (or, for the Secant method, a complex `x1`) runs the same
/// iteration in the complex plane, with `|x|` the modulus. An array `x0` is
/// solved elementwise: each element is a problem of its own, ending exactly as
/// a scalar start from it would, while `func`, `fprime` and `fprime2` are
/// called once per round with an array of every element's current point in
/// `x0`'s shape (a flat list without NumPy). A callback written with NumPy
/// therefore broadcasts against arrays in `args`; it may also return a single
/// number that stands for every element. Elements that have stopped are passed
/// at their last point, and what is returned for them is ignored.
///
/// ## Arguments
/// * `func` — The function whose root is sought: `f(x, *args)`.
/// * `x0` — Initial guess: a real or complex number, or an array of them.
/// * `fprime` — First derivative of `func` (optional).
/// * `args` — Extra arguments passed to `func`, `fprime`, and `fprime2`.
///            Accepts a scalar, tuple, or list (default: `None`).
/// * `tol` — Absolute tolerance for convergence; must be positive
///           (default: `1e-12`).
/// * `maxiter` — Maximum number of iterations; must be at least `1`
///               (default: `100`).
/// * `fprime2` — Second derivative of `func`, enables Halley's method (optional).
/// * `x1` — Second initial guess for the Secant method; must differ from `x0`
///          at every element. A single number, or an array of `x0`'s shape
///          (optional).
/// * `rtol` — Relative tolerance for convergence (default: `8.881784197001252e-16`).
/// * `full_output` — If `True`, returns the root with its diagnostics (see
///                   Returns) instead of just the root (default: `False`).
///                   Pair it with `disp = False`: with `disp = True` a
///                   non-converged scalar run still raises, as does an array
///                   run in which no element converged.
/// * `disp` — If `True`, raises `RuntimeError` on failure to converge (default: `True`).
///            For an array `x0`, it warns (`RuntimeWarning`) when some
///            elements stop on a zero derivative or do not converge, and
///            raises only when none converge.
///
/// ## Returns
/// The root of `func` as `float` (`complex` for a complex start), or
/// `(root, RootResults)` when `full_output = True`. `RootResults` exposes
/// `root`, `iterations`, `function_calls`, `converged`, `flag` and `method`.
/// For an array `x0`, an array of roots of its shape (a flat list without
/// NumPy); with `full_output = True`, a named tuple `(root, converged,
/// zero_der)` of that and two boolean arrays, `zero_der` marking the elements
/// that stopped on a zero derivative (for the Secant method, a zero slope).
/// When `func` is exactly zero at an iterate, Newton and Halley stop there
/// without evaluating the derivatives. Raises `TypeError` for an `x0` or `x1`
/// that is not a number or an array of numbers, and `ValueError` for
/// `tol <= 0`, `maxiter < 1`, an `x1` of another shape than `x0`, for the
/// Secant method `x1 == x0`, for a callback that returns complex values from a
/// real start or an array of the wrong shape, or if `func` returns NaN. With an
/// array `x0` and `disp = False`, a NaN does not raise: that element is
/// reported as not converged.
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
///
/// >>> root = newton(lambda z: z**2 + 1, 0.5 + 0.5j, fprime=lambda z: 2 * z)
/// >>> abs(root - 1j) < 1e-12
/// True
///
/// >>> import numpy as np
/// >>> roots = newton(lambda x, a: x**2 - a, np.ones(3), fprime=lambda x, a: 2 * x,
/// ...                args=(np.array([4.0, 9.0, 16.0]),))
/// >>> np.allclose(roots, [2.0, 3.0, 4.0])
/// True
/// >>> res = newton(lambda x: x**2 - 1, np.array([0.0, 2.0]), fprime=lambda x: 2 * x,
/// ...              full_output=True, disp=False)
/// >>> res.converged
/// array([False,  True])
/// >>> res.zero_der
/// array([ True, False])
/// ```
///
/// ## References
/// * [Historical Development of the Newton–Raphson Method](https://doi.org/10.1137/1037125)
/// * [On the Geometry of Halley's Method](https://doi.org/10.2307/2975033)
/// * [An Introduction to Numerical Analysis, Chapter 1](https://doi.org/10.1017/CBO9780511801181)
/// * [Newton–Raphson method](https://en.wikipedia.org/wiki/Newton%27s_method)
/// * [Halley's method](https://en.wikipedia.org/wiki/Halley%27s_method)
/// * [Secant method](https://en.wikipedia.org/wiki/Secant_method)
/// * [Smith's complex division](https://doi.org/10.1145/368637.368661)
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
    x0: Bound<'py, PyAny>,
    fprime: Option<Bound<'py, PyAny>>,
    args: Option<Bound<'py, PyAny>>,
    tol: f64,
    maxiter: i64,
    fprime2: Option<Bound<'py, PyAny>>,
    x1: Option<Bound<'py, PyAny>>,
    rtol: f64,
    full_output: bool,
    disp: bool,
) -> PMFResult<Py<PyAny>> {
    let maxiter: usize = check_tol_maxiter(tol, maxiter)?;
    let method: RootMethod = method_for(fprime.is_some(), fprime2.is_some());

    // `x1` only matters to the secant method; elsewhere it is ignored, and in
    // particular does not move a real run into the complex plane
    let x0: AnyPoints = AnyPoints::parse(py, &x0)?;
    let x1: Option<AnyPoints> = match x1 {
        Some(x1) if method == RootMethod::Secant => Some(AnyPoints::parse(py, &x1)?),
        _ => None,
    };

    let call: NewtonCall<'_, 'py> = NewtonCall {
        py, func: &func, fprime: fprime.as_ref(), fprime2: fprime2.as_ref(), args: args.as_ref(),
        method, tol, maxiter, rtol, full_output, disp,
    };

    // The run is in the complex plane as soon as either starting point is
    match (x0, x1) {
        (AnyPoints::Real(x0), None) => call.solve(x0, None),
        (AnyPoints::Real(x0), Some(AnyPoints::Real(x1))) => call.solve(x0, Some(x1)),
        (x0, x1) => call.solve(x0.into_complex(), x1.map(AnyPoints::into_complex)),
    }
}
