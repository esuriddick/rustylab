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
use std::ops::{Add, Div, Mul, Sub};
use crate::constants::{ROOT_PAR_MIN_ELEMS, ROOT_PAR_MIN_ELEMS_COMPLEX};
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
    /// How many elements an array run needs for threads to pay off.
    const PAR_MIN_ELEMS: usize;
    /// `k·self`, for a real `k`.
    fn scale(self, k: f64) -> Self;
    /// `|self|`.
    fn modulus(self) -> f64;
    /// A lower and an upper bound on `|self|`, for when those settle a test
    /// and the square root in `modulus` can be spared.
    fn modulus_bounds(self) -> (f64, f64);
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
    const PAR_MIN_ELEMS: usize = ROOT_PAR_MIN_ELEMS;

    fn scale(self, k: f64) -> f64 {
        k * self
    }

    fn modulus(self) -> f64 {
        self.abs()
    }

    fn modulus_bounds(self) -> (f64, f64) {
        (self.abs(), self.abs())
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
    const PAR_MIN_ELEMS: usize = ROOT_PAR_MIN_ELEMS_COMPLEX;

    fn scale(self, k: f64) -> Complex64 {
        Complex64::new(k * self.re, k * self.im)
    }

    fn modulus(self) -> f64 {
        self.norm()
    }

    fn modulus_bounds(self) -> (f64, f64) {
        let (re, im): (f64, f64) = (self.re.abs(), self.im.abs());
        (re.max(im), re + im)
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

/// Which of the callables a round evaluates.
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

/// Why a run ended, and whether it was on a zero derivative (`zero_der`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Stop {
    pub flag: RootFlag,
    pub zero_der: bool,
}

impl Stop {
    const CONVERGED: Stop = Stop { flag: RootFlag::Converged, zero_der: false };
    const FAILED: Stop = Stop { flag: RootFlag::ConvergenceError, zero_der: false };
    const ZERO_DER: Stop = Stop { flag: RootFlag::ConvergenceError, zero_der: true };
    const NAN: Stop = Stop { flag: RootFlag::ValueError, zero_der: false };
}

/// The tolerances of a run, which every element of an array start shares.
#[derive(Debug, Clone, Copy)]
struct Tols {
    tol: f64,
    rtol: f64,
}

/// What `f` at the iterate settles on its own, before any derivative is paid
/// for: an exact root, or a NaN, with nothing to step from. Neither iteration
/// took a step, so neither is counted.
fn stop_on_value<T: NewtonScalar>(f_x: T) -> Option<Stop> {
    if f_x == T::ZERO {
        return Some(Stop::CONVERGED);
    }
    if f_x.is_nan() {
        return Some(Stop::NAN);
    }
    None
}

/// Result assessment — on the error the step leaves behind, which near a
/// repeated root is a multiple of the step itself — then carry state to the
/// next iteration, from `x_new`.
fn advance<T: NewtonScalar>(t: Tols, x: &mut T, prev_step: &mut T, x_new: T, step: T) -> Option<Stop> {
    let (step_lo, step_hi): (f64, f64) = step.modulus_bounds();
    let (x_lo, x_hi): (f64, f64) = x.modulus_bounds();
    if !(t.rtol >= 0.0 && step_lo >= t.tol + t.rtol * x_hi) {
        // The other way round, the bounds settle the common last step: surely
        // within the tolerance, and at most a quarter of the previous step,
        // where the remaining-error factor is exactly 1. The margin covers the
        // rounding of the bounds, so this passes only where the exact test does.
        let surely: bool = t.rtol >= 0.0
            && step_hi * (1.0 + 8.0 * f64::EPSILON) < t.tol + t.rtol * x_lo
            && step_hi <= 0.25 * prev_step.modulus_bounds().0;
        let passes = || -> bool {
            let bound: f64 = t.tol + t.rtol * x.modulus();
            let size: f64 = step.modulus();
            size < bound && size * remaining_error_factor(step, *prev_step) < bound
        };
        if surely || passes() {
            *x = x_new;
            return Some(Stop::CONVERGED);
        }
    }
    *prev_step = step;
    *x = x_new;
    None
}

/// Newton–Raphson.
fn newton_step<T: NewtonScalar>(t: Tols, x: &mut T, prev_step: &mut T, f_x: T, f1: T) -> Option<Stop> {
    // No further increment possible — an infinite derivative included,
    // whose zero step would otherwise read as convergence
    let delta: T = f_x / f1;
    if f1 == T::ZERO {
        return Some(Stop::ZERO_DER);
    }
    if !f1.is_finite() || !delta.is_finite() {
        return Some(Stop::FAILED);
    }
    advance(t, x, prev_step, *x - delta, delta)
}

/// Halley's method.
fn halley_step<T: NewtonScalar>(t: Tols, x: &mut T, prev_step: &mut T, f_x: T, f1: T, f2: T) -> Option<Stop> {
    // No further increment possible
    if f1 == T::ZERO {
        return Some(Stop::ZERO_DER);
    }
    if !f1.is_finite() {
        return Some(Stop::FAILED);
    }

    // Halley's step is `f / (f' - h)`, with `h = (f/f')·f''/2`: the Newton
    // step's denominator, corrected. Formed so it takes two divisions, and
    // `h` is built from the Newton step: the product `f·f''` overflows long
    // before the step does. The correction is applied only while
    // `|h| < |f'|`, that is `|f·f''/(2·f'²)| < 1`; beyond that it would
    // reverse the step or blow it up, and the plain Newton step is the safer
    // move. A NaN `f''` falls back the same way, as does a denominator that
    // overflows (`|f'|` near `f64::MAX`), whose quotient would read as a zero
    // step.
    let newton_step: T = f_x / f1;
    let h: T = newton_step.scale(0.5) * f2;
    let (h_lo, h_hi): (f64, f64) = h.modulus_bounds();
    let (f1_lo, f1_hi): (f64, f64) = f1.modulus_bounds();
    let correct: bool = h_hi < f1_lo || (h_lo < f1_hi && h.modulus() < f1.modulus());
    let den: T = f1 - h;
    let delta: T = if correct && den.is_finite() { f_x / den } else { newton_step };
    if !delta.is_finite() {
        return Some(Stop::FAILED);
    }
    advance(t, x, prev_step, *x - delta, delta)
}

/// Secant method: `f` at the second point, before the first iteration. `x`
/// holds that point and `x_prev` the first; they swap here, so that the
/// iteration starts from the first.
fn secant_start<T: NewtonScalar>(x: &mut T, x_prev: &mut T, f_prev: &mut T, f_second: T) -> Option<Stop> {
    // A NaN, or a second point that is an exact root: nothing to iterate on.
    // Caught here, before `f_x - f_prev` can vanish because `f(x0)` happens to
    // be zero too.
    if let Some(stop) = stop_on_value(f_second) {
        return Some(stop);
    }
    // An infinite `f_prev` turns every step into `x·(f_x / ∞) = 0`, which
    // the step test would read as convergence at `x0`.
    if !f_second.is_finite() {
        *x = *x_prev;
        return Some(Stop::FAILED);
    }
    *f_prev = f_second;
    std::mem::swap(x, x_prev);
    None
}

/// Secant method: one iteration, from `f` at `x`, which is not NaN.
fn secant_step<T: NewtonScalar>(
    t: Tols, x: &mut T, x_prev: &mut T, f_prev: &mut T, prev_step: &mut T, f_x: T,
) -> Option<Stop> {
    let denom: T = f_x - *f_prev;

    // No further increment possible
    if denom == T::ZERO {
        return Some(Stop::ZERO_DER);
    }

    // The ratio of `f` values is formed first, so the step neither
    // overflows for huge `f` nor underflows for tiny `f`. Values of opposite
    // sign near `f64::MAX` can still overflow `denom`, whose zero ratio
    // would read as convergence; halved, they cannot.
    let ratio: T = if denom.is_finite() {
        f_x / denom
    } else {
        let half: T = f_x.scale(0.5);
        half / (half - f_prev.scale(0.5))
    };
    let x_new: T = *x - (*x - *x_prev) * ratio;
    if !x_new.is_finite() {
        return Some(Stop::FAILED);
    }
    let step: T = x_new - *x;
    *x_prev = *x;
    *f_prev = f_x;
    advance(t, x, prev_step, x_new, step)
}

/// Newton–Raphson, Halley's or the secant method from `x0`, whichever the
/// derivatives on hand allow (`method_for`), over `f64` or `Complex64`. The
/// steps are shared with `newton_elementwise`; this drives a single run by
/// calling the closures directly, with no allocation.
#[allow(clippy::too_many_arguments)]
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
    let t: Tols = Tols { tol, rtol };
    let method: RootMethod = method_for(fprime.is_some(), fprime2.is_some());
    let report = |root: T, iterations: usize, function_calls: usize, stop: Stop| -> RootResults {
        let (root, root_imag): (f64, Option<f64>) = root.parts();
        RootResults { root, root_imag, iterations, function_calls, flag: stop.flag, method }
    };
    let mut x: T = x0;
    let mut prev_step: T = T::ZERO;
    let mut calls: usize = 0;

    let Some(fprime) = fprime.as_ref() else {
        // Only the secant method needs the second point / f_prev
        let mut x_prev: T = x0;
        let mut f_prev: T = T::ZERO;
        x = second_point(x0, x1);
        let f_second: T = func(x, &args); calls += 1;
        if let Some(stop) = secant_start(&mut x, &mut x_prev, &mut f_prev, f_second) {
            return report(x, 0, calls, stop);
        }
        for iters in 1..=maxiter {
            let f_x: T = func(x, &args); calls += 1;
            if f_x.is_nan() {
                return report(x, iters - 1, calls, Stop::NAN);
            }
            if let Some(stop) = secant_step(t, &mut x, &mut x_prev, &mut f_prev, &mut prev_step, f_x) {
                return report(x, iters, calls, stop);
            }
        }
        return report(x, maxiter, calls, Stop::FAILED);
    };

    for iters in 1..=maxiter {
        let f_x: T = func(x, &args); calls += 1;
        if let Some(stop) = stop_on_value(f_x) {
            return report(x, iters - 1, calls, stop);
        }
        let f1: T = fprime(x, &args); calls += 1;
        let stop: Option<Stop> = match fprime2.as_ref() {
            Some(fprime2) => {
                let f2: T = fprime2(x, &args); calls += 1;
                halley_step(t, &mut x, &mut prev_step, f_x, f1, f2)
            }
            None => newton_step(t, &mut x, &mut prev_step, f_x, f1),
        };
        if let Some(stop) = stop {
            return report(x, iters, calls, stop);
        }
    }
    report(x, maxiter, calls, Stop::FAILED)
}

/// The secant method's second point: `x1` when it is given and differs from
/// `x0`, otherwise one stepped away from `x0`.
fn second_point<T: NewtonScalar>(x0: T, x1: Option<T>) -> T {
    x1.filter(|&x1: &T| x1 != x0).unwrap_or_else(|| T::default_x1(x0))
}

/// One slice per thing an array run tracks, element `i` of each belonging to
/// element `i` of the run. State is kept in separate arrays, rather than one
/// struct per element, since a pass over 1M elements is limited by memory
/// bandwidth: each pass touches only what its method needs, and lanes it does
/// not use are empty.
struct Lanes<'a, T> {
    x: &'a mut [T],
    prev_step: &'a mut [T],
    stop: &'a mut [Option<Stop>],
    /// Secant only.
    x_prev: &'a mut [T],
    f_prev: &'a mut [T],
    /// The values this round evaluated; `f1` and `f2` are for Newton and Halley.
    f: &'a [T],
    f1: &'a [T],
    f2: &'a [T],
}

impl<'a, T> Lanes<'a, T> {
    /// Split every lane at `mid`, an empty one staying empty.
    fn split_at(self, mid: usize) -> (Self, Self) {
        fn cut<U>(s: &mut [U], mid: usize) -> (&mut [U], &mut [U]) {
            s.split_at_mut(mid.min(s.len()))
        }
        fn cut_ref<U>(s: &[U], mid: usize) -> (&[U], &[U]) {
            s.split_at(mid.min(s.len()))
        }
        let (x_l, x_r) = cut(self.x, mid);
        let (prev_step_l, prev_step_r) = cut(self.prev_step, mid);
        let (stop_l, stop_r) = cut(self.stop, mid);
        let (x_prev_l, x_prev_r) = cut(self.x_prev, mid);
        let (f_prev_l, f_prev_r) = cut(self.f_prev, mid);
        let (f_l, f_r) = cut_ref(self.f, mid);
        let (f1_l, f1_r) = cut_ref(self.f1, mid);
        let (f2_l, f2_r) = cut_ref(self.f2, mid);
        (
            Lanes { x: x_l, prev_step: prev_step_l, stop: stop_l, x_prev: x_prev_l, f_prev: f_prev_l, f: f_l, f1: f1_l, f2: f2_l },
            Lanes { x: x_r, prev_step: prev_step_r, stop: stop_r, x_prev: x_prev_r, f_prev: f_prev_r, f: f_r, f1: f1_r, f2: f2_r },
        )
    }
}

/// `pass` over `lanes`, split across the pool down to `grain` elements.
/// Elements are independent, so no split is observable in the result. Returns
/// whether any element is still running.
fn par_pass<T, P>(lanes: Lanes<'_, T>, grain: usize, pass: &P) -> bool
where
    T: NewtonScalar,
    P: Fn(Lanes<'_, T>) -> bool + Sync,
{
    let n: usize = lanes.stop.len();
    if n <= grain {
        return pass(lanes);
    }
    let (left, right) = lanes.split_at(n / 2);
    let (l, r): (bool, bool) = rayon::join(|| par_pass(left, grain, pass), || par_pass(right, grain, pass));
    l || r
}

/// `secant_start` for every element.
fn pass_secant_start<T: NewtonScalar>(l: Lanes<'_, T>) -> bool {
    let mut running: bool = false;
    for (((x, x_prev), f_prev), (stop, &f)) in l.x.iter_mut().zip(l.x_prev.iter_mut()).zip(l.f_prev.iter_mut()).zip(l.stop.iter_mut().zip(l.f)) {
        *stop = secant_start(x, x_prev, f_prev, f);
        running |= stop.is_none();
    }
    running
}

/// `secant_step` for every element still running.
fn pass_secant<T: NewtonScalar>(t: Tols, l: Lanes<'_, T>) -> bool {
    let mut running: bool = false;
    for (((x, x_prev), (f_prev, prev_step)), (stop, &f)) in l.x.iter_mut().zip(l.x_prev.iter_mut())
        .zip(l.f_prev.iter_mut().zip(l.prev_step.iter_mut()))
        .zip(l.stop.iter_mut().zip(l.f))
    {
        if stop.is_none() {
            *stop = if f.is_nan() { Some(Stop::NAN) } else { secant_step(t, x, x_prev, f_prev, prev_step, f) };
            running |= stop.is_none();
        }
    }
    running
}

/// `newton_step` for every element still running.
fn pass_newton<T: NewtonScalar>(t: Tols, l: Lanes<'_, T>) -> bool {
    let mut running: bool = false;
    for ((x, prev_step), (stop, (&f, &f1))) in l.x.iter_mut().zip(l.prev_step.iter_mut())
        .zip(l.stop.iter_mut().zip(l.f.iter().zip(l.f1)))
    {
        if stop.is_none() {
            *stop = stop_on_value(f).or_else(|| newton_step(t, x, prev_step, f, f1));
            running |= stop.is_none();
        }
    }
    running
}

/// `halley_step` for every element still running.
fn pass_halley<T: NewtonScalar>(t: Tols, l: Lanes<'_, T>) -> bool {
    let mut running: bool = false;
    for ((x, prev_step), (stop, ((&f, &f1), &f2))) in l.x.iter_mut().zip(l.prev_step.iter_mut())
        .zip(l.stop.iter_mut().zip(l.f.iter().zip(l.f1).zip(l.f2)))
    {
        if stop.is_none() {
            *stop = stop_on_value(f).or_else(|| halley_step(t, x, prev_step, f, f1, f2));
            running |= stop.is_none();
        }
    }
    running
}

/// What an array run ends with: each element's root, and why it stopped.
pub struct ElementRuns<T> {
    pub roots: Vec<T>,
    pub stops: Vec<Stop>,
}

/// `newton_full` over many starting points at once, one independent run per
/// element. `eval(which, at, out)` evaluates one callable at every point in
/// `at` into `out` (one call covers every element still running). The elements
/// that have stopped are passed at their last point, and their values are
/// ignored. Each element ends exactly as `newton_full` from its own start
/// would. A derivative is not evaluated once no running element needs it. Past
/// `T::PAR_MIN_ELEMS` the work between two calls of `eval` runs on the crate
/// pool, with the GIL released.
#[allow(clippy::too_many_arguments)]
pub fn newton_elementwise<T, E>(
    py: Python<'_>, mut eval: E, x0: &[T], x1: Option<&[T]>, method: RootMethod,
    tol: f64, maxiter: usize, rtol: f64,
) -> ElementRuns<T>
where
    T: NewtonScalar,
    E: FnMut(Which, &[T], &mut [T]),
{
    let t: Tols = Tols { tol, rtol };
    let n: usize = x0.len();
    let secant: bool = method == RootMethod::Secant;
    let parallel: bool = n >= T::PAR_MIN_ELEMS;
    let lane = |used: bool| -> Vec<T> { if used { vec![T::ZERO; n] } else { Vec::new() } };

    let mut x: Vec<T> = x0.to_vec();
    let mut x_prev: Vec<T> = Vec::new();
    let mut prev_step: Vec<T> = vec![T::ZERO; n];
    let mut f_prev: Vec<T> = lane(secant);
    let mut stop: Vec<Option<Stop>> = vec![None; n];
    let mut f: Vec<T> = vec![T::ZERO; n];
    let mut f1: Vec<T> = lane(!secant);
    let mut f2: Vec<T> = lane(method == RootMethod::Halley);

    // One pass of `pass` over all elements, returning whether any still runs
    macro_rules! sweep {
        ($pass:expr) => {{
            let lanes: Lanes<'_, T> = Lanes {
                x: &mut x, prev_step: &mut prev_step, stop: &mut stop,
                x_prev: &mut x_prev, f_prev: &mut f_prev, f: &f, f1: &f1, f2: &f2,
            };
            if parallel {
                py.detach(|| in_pool(|| par_pass(lanes, broadcast_grain(n), &$pass)))
            } else {
                $pass(lanes)
            }
        }};
    }

    let mut running: bool = n > 0;
    if secant && running {
        x_prev = std::mem::replace(&mut x, x0.iter().enumerate()
            .map(|(i, &x): (usize, &T)| second_point(x, x1.map(|x1: &[T]| x1[i])))
            .collect());
        eval(Which::Func, &x, &mut f);
        running = sweep!(pass_secant_start::<T>);
    }

    // `f` first, then the derivatives in the order the methods use them
    let mut iters: usize = 0;
    while running && iters < maxiter {
        iters += 1;
        eval(Which::Func, &x, &mut f);
        running = if secant {
            sweep!(|l: Lanes<'_, T>| pass_secant(t, l))
        } else {
            // When `f` alone settles every running element the derivatives
            // are not needed, and the pass does not read them
            let needed: bool = stop.iter().zip(&f)
                .any(|(s, &v): (&Option<Stop>, &T)| s.is_none() && stop_on_value(v).is_none());
            if needed {
                eval(Which::Fprime, &x, &mut f1);
                if method == RootMethod::Halley {
                    eval(Which::Fprime2, &x, &mut f2);
                }
            }
            if method == RootMethod::Halley {
                sweep!(|l: Lanes<'_, T>| pass_halley(t, l))
            } else {
                sweep!(|l: Lanes<'_, T>| pass_newton(t, l))
            }
        };
    }

    // Whatever still runs has spent its budget
    let stops: Vec<Stop> = stop.into_iter().map(|s: Option<Stop>| s.unwrap_or(Stop::FAILED)).collect();
    ElementRuns { roots: x, stops }
}

/// Validate what a Python caller passed, and resolve `maxiter` to a count.
/// Kept out of `newton_full`, which Rust callers may drive outside these
/// limits on purpose: `stats::prob_dists::t` takes exactly one Halley step by
/// passing `tol = 0` and `maxiter = 1`. `maxiter` arrives signed, so that a
/// negative value gets this message rather than an `OverflowError`.
pub fn check_inputs<T: PartialEq>(tol: f64, maxiter: i64, x0: T, x1: Option<T>, secant: bool) -> PMFResult<usize> {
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
        let runs: ElementRuns<T> = {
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
        &self, ctx: &ElementCtx<'py>, runs: &ElementRuns<T>,
    ) -> PMFResult<Py<PyAny>> {
        if let Some(err) = ctx.take_err() {
            return Err(err);
        }
        let stops: &[Stop] = &runs.stops;
        if self.disp {
            if let Some(i) = stops.iter().position(|s: &Stop| s.flag == RootFlag::ValueError) {
                return Err(nan_error(&runs.roots[i].to_py(self.py)));
            }
            let share = |k: usize| -> &'static str { if k == stops.len() { "all" } else { "some" } };
            let zero_der: usize = stops.iter().filter(|s: &&Stop| s.zero_der).count();
            let failed: usize = stops.iter().filter(|s: &&Stop| s.flag != RootFlag::Converged).count();
            if failed > 0 && failed == stops.len() {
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

        let roots: Bound<'py, PyAny> = ctx.array(&runs.roots)?;
        if !self.full_output {
            return Ok(roots.unbind());
        }

        // A named tuple of the roots and two flag arrays
        let converged: Bound<'py, PyAny> = ctx.flags(&stops.iter().map(|s: &Stop| s.flag == RootFlag::Converged).collect::<Vec<bool>>())?;
        let zero_der: Bound<'py, PyAny> = ctx.flags(&stops.iter().map(|s: &Stop| s.zero_der).collect::<Vec<bool>>())?;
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
#[allow(clippy::too_many_arguments)]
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
