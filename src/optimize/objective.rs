//-----------------------------------------------------------------------------#
// ---- CRATES (RUST)
//-----------------------------------------------------------------------------#

//-----------------------------------------------------------------------------#
// ---- OBJECTIVE WRAPPER
//-----------------------------------------------------------------------------#
// Every gradient-based minimizer talks to the objective through `ScalarFunction`,
// never through the raw closures. It does three things:
//   1. caches `f(x)` and `g(x)` at the last `x` (exact `array_equal` match), so a
//      line search asking for `f` and then `g` at one point pays once for each;
//   2. counts evaluations (`nfev`, `ngev`), finite-difference probes included;
//   3. substitutes a finite-difference gradient when none was supplied.

// RUST
//-----------------------------------------------------------------------------#
/// Finite-difference scheme, `jac='2-point' | '3-point'`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FdScheme {
    TwoPoint,
    ThreePoint,
}

impl FdScheme {
    /// Relative step: `EPS^(1/2)` forward, `EPS^(1/3)` central.
    /// `powf(1/3)`, not `cbrt`, which is 1 ulp away from the
    /// correctly rounded cube root.
    fn rel_step(self) -> f64 {
        match self {
            FdScheme::TwoPoint => f64::EPSILON.sqrt(),
            FdScheme::ThreePoint => f64::EPSILON.powf(1.0 / 3.0),
        }
    }
}

/// Where the gradient comes from. An analytic gradient writes into a caller
/// supplied buffer rather than returning a `Vec`, so that neither the Python
/// bridge nor this module allocates once per evaluation.
pub enum GradSpec<G> {
    Analytic(G),
    FiniteDiff(FdScheme),
}

/// An absolute finite-difference step, per coordinate. `minimize` passes one
/// for a gradient method given no `jac` at all, where the default `eps` is a
/// flat `sqrt(EPS)`; naming `jac='2-point'` instead selects the relative step
/// of `absolute_step_into`.
pub type AbsStep<'a> = Option<&'a [f64]>;

/// Reusable buffers for `approx_fprime_into`. Held by `ScalarFunction` so a
/// finite-difference gradient allocates nothing after the first call.
#[derive(Debug, Default, Clone)]
pub struct FdScratch {
    probe: Vec<f64>,
    h: Vec<f64>,
    one_sided: Vec<bool>,
}

/// Box constraints as two dense vectors (`±inf` for a free side).
#[derive(Debug, Clone, PartialEq)]
pub struct Bounds {
    pub lb: Vec<f64>,
    pub ub: Vec<f64>,
}

impl Bounds {
    pub fn unbounded(n: usize) -> Self {
        Self { lb: vec![f64::NEG_INFINITY; n], ub: vec![f64::INFINITY; n] }
    }

    pub fn is_unbounded(&self) -> bool {
        self.lb.iter().all(|&l| l == f64::NEG_INFINITY) && self.ub.iter().all(|&u| u == f64::INFINITY)
    }
}

/// Counted, cached view of an objective `f: R^n → R` and its gradient.
pub struct ScalarFunction<F, G> {
    f: F,
    grad: GradSpec<G>,
    bounds: Bounds,
    x: Vec<f64>,
    fx: f64,
    gx: Vec<f64>,
    f_valid: bool,
    g_valid: bool,
    fd: FdScratch,
    abs_step: Option<Vec<f64>>,
    pub nfev: usize,
    pub ngev: usize,
}

impl<F, G> ScalarFunction<F, G>
where
    F: FnMut(&[f64]) -> f64,
    G: FnMut(&[f64], &mut Vec<f64>),
{
    /// No evaluation happens here; the first `fun`/`grad` call pays for it.
    pub fn new(f: F, grad: GradSpec<G>, n: usize, bounds: Option<Bounds>) -> Self {
        Self {
            f,
            grad,
            bounds: bounds.unwrap_or_else(|| Bounds::unbounded(n)),
            x: Vec::new(),
            fx: f64::NAN,
            gx: Vec::new(),
            f_valid: false,
            g_valid: false,
            fd: FdScratch::default(),
            abs_step: None,
            nfev: 0,
            ngev: 0,
        }
    }

    /// Use a fixed absolute step for finite differences instead of one scaled
    /// by `x`.
    pub fn with_abs_step(mut self, eps: Vec<f64>) -> Self {
        self.abs_step = Some(eps);
        self
    }

    fn move_to(&mut self, x: &[f64]) {
        if self.x.as_slice() != x {
            self.x.clear();
            self.x.extend_from_slice(x);
            self.f_valid = false;
            self.g_valid = false;
        }
    }

    /// `f(x)`, cached. The `x` buffer is moved out and back rather than cloned,
    /// so an evaluation allocates nothing.
    pub fn fun(&mut self, x: &[f64]) -> f64 {
        self.move_to(x);
        if !self.f_valid {
            let xb: Vec<f64> = core::mem::take(&mut self.x);
            self.nfev += 1;
            self.fx = (self.f)(&xb);
            self.x = xb;
            self.f_valid = true;
        }
        self.fx
    }

    /// `∇f(x)`, cached. A finite-difference gradient reuses the cached `f(x)` as
    /// its base point, so it costs `n` (2-point) or `2n` (3-point) extra `f`
    /// evaluations. The slice borrows the cache: copy it if the next call to
    /// this `ScalarFunction` has to happen first.
    pub fn grad(&mut self, x: &[f64]) -> &[f64] {
        self.move_to(x);
        if !self.g_valid {
            if let GradSpec::FiniteDiff(scheme) = self.grad {
                let f0: f64 = self.fun(x); // cached; evaluates only if needed
                self.ngev += 1;
                let Self { f, bounds, fd, nfev, x: xb, gx, abs_step, .. } = self;
                let x_owned: Vec<f64> = core::mem::take(xb);
                approx_fprime_into(
                    |p: &[f64]| { *nfev += 1; f(p) },
                    &x_owned, f0, scheme, bounds, abs_step.as_deref(), fd, gx,
                );
                *xb = x_owned;
            } else {
                self.ngev += 1;
                let Self { grad, x: xb, gx, .. } = self;
                let GradSpec::Analytic(g) = grad else { unreachable!() };
                let x_owned: Vec<f64> = core::mem::take(xb);
                g(&x_owned, gx);
                *xb = x_owned;
            }
            self.g_valid = true;
        }
        &self.gx
    }

    /// `(f(x), ∇f(x))`, evaluated in order: `f` first, then `g`.
    pub fn fun_and_grad(&mut self, x: &[f64]) -> (f64, &[f64]) {
        let f = self.fun(x);
        (f, self.grad(x))
    }
}

/// Step per coordinate, `_compute_absolute_step` with `rel_step=None`:
/// `h = r · sign(x) · max(1, |x|)`, with `sign(0) = +1`. The step is *not*
/// rounded to `(x + h) - x` here; only the denominators are, in `approx_fprime`.
fn absolute_step_into(x0: &[f64], scheme: FdScheme, eps: AbsStep<'_>, h: &mut Vec<f64>) {
    let r: f64 = scheme.rel_step();
    let relative = |x: f64| r * if x >= 0.0 { 1.0 } else { -1.0 } * x.abs().max(1.0);
    h.clear();
    match eps {
        // A step so small next to `x` that `x + h` rounds back to `x` would
        // make the difference quotient 0/0, so fall back to the relative step.
        Some(eps) => h.extend(x0.iter().zip(eps).map(|(&x, &e)| {
            if (x + e) - x == 0.0 { relative(x) } else { e }
        })),
        None => h.extend(x0.iter().map(|&x| relative(x))),
    }
}

/// `_adjust_scheme_to_bounds` with `num_steps = 1`. Writes the (possibly
/// flipped or shrunk) steps and, per coordinate, whether the one-sided
/// formula must be used.
fn adjust_to_bounds(x0: &[f64], h: &mut [f64], one_sided: &mut Vec<bool>, scheme: FdScheme, b: &Bounds) {
    let n = x0.len();
    one_sided.clear();
    one_sided.resize(n, scheme == FdScheme::TwoPoint);
    if scheme == FdScheme::ThreePoint {
        h.iter_mut().for_each(|hi| *hi = hi.abs());
    }
    if b.is_unbounded() {
        return;
    }
    for i in 0..n {
        let lower: f64 = x0[i] - b.lb[i];
        let upper: f64 = b.ub[i] - x0[i];
        match scheme {
            FdScheme::TwoPoint => {
                let x: f64 = x0[i] + h[i];
                let violated: bool = x < b.lb[i] || x > b.ub[i];
                let fitting: bool = h[i].abs() <= lower.max(upper);
                if violated && fitting {
                    h[i] = -h[i];
                } else if !fitting {
                    h[i] = if upper >= lower { upper } else { -lower };
                }
            }
            FdScheme::ThreePoint => {
                let central: bool = lower >= h[i] && upper >= h[i];
                if !central {
                    h[i] = if upper >= lower {
                        h[i].min(0.5 * upper)
                    } else {
                        -h[i].min(0.5 * lower)
                    };
                    one_sided[i] = true;
                    let min_dist: f64 = upper.min(lower);
                    if h[i].abs() <= min_dist {
                        h[i] = min_dist;
                        one_sided[i] = false;
                    }
                }
            }
        }
    }
}

/// Finite-difference gradient of `f` at `x0`, where `f0 = f(x0)` is already
/// known, written into `out`. Steps are adjusted against the bounds (flipped to
/// one-sided, or shortened), so probes never leave `bounds` (Nocedal and
/// Wright, 2006, §8.1).
/// All working storage comes from `scratch`, which makes repeated calls
/// allocation-free.
#[allow(clippy::too_many_arguments)]
pub fn approx_fprime_into<F>(
    mut f: F, x0: &[f64], f0: f64, scheme: FdScheme, bounds: &Bounds, eps: AbsStep<'_>,
    scratch: &mut FdScratch, out: &mut Vec<f64>,
)
where
    F: FnMut(&[f64]) -> f64,
{
    let FdScratch { probe, h, one_sided } = scratch;
    absolute_step_into(x0, scheme, eps, h);
    adjust_to_bounds(x0, h, one_sided, scheme, bounds);
    probe.clear();
    probe.extend_from_slice(x0);
    out.clear();
    out.resize(x0.len(), 0.0);
    for i in 0..x0.len() {
        // A variable fenced in at a single value has no room to be probed:
        // `adjust_to_bounds` hands back a step of zero and the difference
        // quotient would be 0/0. It cannot vary anywhere inside the feasible
        // set, so its derivative plays no part - leave it at zero and spend no
        // evaluation on it, which is exactly what dropping it from the problem
        // would have cost.
        if h[i] == 0.0 {
            continue;
        }

        out[i] = match (scheme, one_sided[i]) {
            (FdScheme::TwoPoint, _) => {
                probe[i] = x0[i] + h[i];
                let dx: f64 = probe[i] - x0[i];
                (f(probe) - f0) / dx
            }
            (FdScheme::ThreePoint, false) => {
                probe[i] = x0[i] - h[i];
                let x1: f64 = probe[i];
                let f1: f64 = f(probe);
                probe[i] = x0[i] + h[i];
                let dx: f64 = probe[i] - x1;
                (f(probe) - f1) / dx
            }
            (FdScheme::ThreePoint, true) => {
                probe[i] = x0[i] + h[i];
                let f1: f64 = f(probe);
                probe[i] = x0[i] + 2.0 * h[i];
                let dx: f64 = probe[i] - x0[i];
                (-3.0 * f0 + 4.0 * f1 - f(probe)) / dx
            }
        };
        probe[i] = x0[i];
    }
}
