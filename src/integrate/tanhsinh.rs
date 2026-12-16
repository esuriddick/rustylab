//-----------------------------------------------------------------------------#
// ---- CRATES (PYTHON)
//-----------------------------------------------------------------------------#
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyByteArray, PyFloat, PyInt, PyList};
use crate::pyerr::{PMFError, PMFResult};

//-----------------------------------------------------------------------------#
// ---- CRATES (RUST)
//-----------------------------------------------------------------------------#
use rayon::prelude::*;
use std::f64::consts::{FRAC_PI_2, LN_10, LOG10_2, PI};
use crate::constants::{
    TANHSINH_DEFAULT_MAXLEVEL, TANHSINH_MAX_LEVEL, TANHSINH_PAR_MIN_NODES, TANHSINH_PAR_MIN_POINTS, TANHSINH_T_MAX,
};
use crate::integrate::arrays::{read, write, Data, NdArray};
use crate::integrate::callback::{Callback, ErrSlot};
use crate::integrate::results::TanhSinhResult;
use crate::optimize::pycall::NumPy;
use crate::utils::{in_pool, Complex64};

//-----------------------------------------------------------------------------#
// ---- TANH-SINH (DOUBLE EXPONENTIAL) QUADRATURE
//-----------------------------------------------------------------------------#
// Takahasi and Mori's substitution `u = tanh(π/2·sinh t)` turns an integral
// over `[-1, 1]` into one over the whole real line whose integrand decays
// double exponentially, so the trapezoidal rule in `t` converges very fast,
// endpoint singularities included. Levels halve the step: level 0 samples the
// integers of `[-T, T]`, level `k ≥ 1` adds the odd multiples of `2^-k`, so a
// level reuses every value of the ones before it.
//
// Nodes are held by their distance `xc = 1 - |u|` to the nearer end of
// `[-1, 1]`, never by `u` itself: near an end `u` rounds to `±1` long before
// `xc` underflows, and a node placed as `b - half·xc` keeps every digit of its
// distance to `b`.
//
// Each element (one pair of limits) keeps its sum as `e^m·z`, so the same
// accumulator serves `log=True`, where a term is `exp(log f + log W)` and
// `exp` alone would overflow or underflow. With `log=False`, `m` stays 0 and
// the sum is a plain compensated one.

// RUST
//-----------------------------------------------------------------------------#
const ZERO: Complex64 = Complex64::new(0.0, 0.0);

fn scale(z: Complex64, k: f64) -> Complex64 {
    Complex64::new(z.re * k, z.im * k)
}

/// `a + b` and the rounding error it made (Knuth's TwoSum).
fn two_sum(a: f64, b: f64) -> (f64, f64) {
    let s: f64 = a + b;
    let z: f64 = s - a;
    (s, (a - (s - z)) + (b - z))
}

/// One node of the standard rule on `[-1, 1]`: its parameter `t`, its
/// distance `xc = 1 - tanh(π/2·sinh|t|)` to the nearer end, and its weight
/// `w = (π/2)·cosh t / cosh²(π/2·sinh t)`.
#[derive(Debug, Clone, Copy)]
pub struct Node {
    pub t: f64,
    pub xc: f64,
    pub u: f64,
    pub w: f64,
}

/// The node at `t`. Both `xc` and `w` are written in `e = exp(-π·sinh|t|)`,
/// which underflows gracefully, where `cosh²(π/2·sinh t)` would overflow.
pub fn node(t: f64) -> Node {
    let s: f64 = -PI * t.abs().sinh();
    let e: f64 = s.exp();
    let xc: f64 = 2.0 * e / (1.0 + e);
    // `|u| = (1 - e)/(1 + e)`, its numerator from `expm1`: near `t = 0`, where `e`
    // is near 1, `1 - xc` would cancel and keep only the absolute accuracy of `xc`
    let u: f64 = -s.exp_m1() / (1.0 + e);
    let w: f64 = FRAC_PI_2 * t.cosh() * 4.0 * e / ((1.0 + e) * (1.0 + e));
    Node { t, xc, u, w }
}

/// The nodes level `k` adds: the integers of `[-T, T]` at level 0, the odd
/// multiples of `2^-k` inside `(-T, T)` after it.
pub fn level_nodes(k: u32) -> Vec<Node> {
    let t_max: i64 = TANHSINH_T_MAX as i64;
    if k == 0 {
        return (-t_max..=t_max).map(|j: i64| node(j as f64)).collect();
    }
    let half: i64 = t_max << (k - 1);
    let h: f64 = (-(k as f64)).exp2();
    let at = |j: usize| -> Node { node((2 * (j as i64 - half) + 1) as f64 * h) };
    let n: usize = 2 * half as usize;
    if n >= TANHSINH_PAR_MIN_NODES {
        // Each node stands alone, and `collect` keeps their order: the same rule either way
        in_pool(|| (0..n).into_par_iter().map(at).collect())
    } else {
        (0..n).map(at).collect()
    }
}

/// How the standard interval `[-1, 1]` is carried onto an element's limits,
/// once they are in increasing order.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Map {
    /// `[a, b]`, both finite: `x = a + half·(1 + u)`, `half = (b - a)/2`, `mid = (a + b)/2`.
    Finite { a: f64, b: f64, mid: f64, half: f64 },
    /// `[a, ∞)`: `x = a + (1 - v)/v`, with `v = (1 + u)/2`.
    Above { a: f64 },
    /// `(-∞, b]`: `x = b - (1 - v)/v`, with `v = (1 + u)/2`.
    Below { b: f64 },
    /// `(-∞, ∞)`: `x = u/(1 - u²)`.
    Whole,
    /// Equal limits: no nodes, and an integral of zero.
    Empty,
}

impl Map {
    /// The map for limits `lo < hi`.
    pub fn new(lo: f64, hi: f64) -> Map {
        match (lo.is_finite(), hi.is_finite()) {
            (true, true) => Map::Finite { a: lo, b: hi, mid: 0.5 * lo + 0.5 * hi, half: 0.5 * hi - 0.5 * lo },
            (true, false) => Map::Above { a: lo },
            (false, true) => Map::Below { b: hi },
            (false, false) => Map::Whole,
        }
    }

    /// Where `n` lands, and its weight as two factors `(w1, w2)`, to be
    /// applied as `(f·w1)·w2`: on an infinite range the weight alone can
    /// overflow at a node where `f·weight` does not. `None` for a node that
    /// rounds onto a limit or out of range, which is left out of the sum.
    pub fn place(&self, n: &Node) -> Option<(f64, f64, f64)> {
        let (x, w1, w2): (f64, f64, f64) = match *self {
            Map::Finite { a, b, mid, half } => {
                // From the nearer limit where `xc` is small, from the midpoint where `u` is
                let x: f64 = match (n.xc < 0.5, n.t > 0.0) {
                    (true, true) => b - half * n.xc,
                    (true, false) => a + half * n.xc,
                    (false, true) => mid + half * n.u,
                    (false, false) => mid - half * n.u,
                };
                if !(a < x && x < b) {
                    return None;
                }
                (x, half * n.w, 1.0)
            }
            Map::Above { a: c } | Map::Below { b: c } => {
                // `v` and `1 - v`, each from `xc` directly on the side where it is small
                let (v, cv): (f64, f64) = if n.t < 0.0 {
                    (0.5 * n.xc, 1.0 - 0.5 * n.xc)
                } else {
                    (1.0 - 0.5 * n.xc, 0.5 * n.xc)
                };
                let d: f64 = cv / v;
                let x: f64 = if matches!(self, Map::Above { .. }) { c + d } else { c - d };
                if x == c {
                    return None;
                }
                (x, 0.5 * n.w / v, 1.0 / v)
            }
            Map::Whole => {
                let q: f64 = n.xc * (2.0 - n.xc); // 1 - u²
                let u: f64 = n.u;
                let x: f64 = if n.t < 0.0 { -u / q } else { u / q };
                (x, n.w * (1.0 + u * u) / q, 1.0 / q)
            }
            Map::Empty => return None,
        };
        let usable: bool = x.is_finite() && w1.is_finite() && w2.is_finite() && w1 > 0.0 && w2 > 0.0;
        usable.then_some((x, w1, w2))
    }
}

/// `e^m·z`, a value that may lie beyond the range of `f64`.
#[derive(Debug, Clone, Copy)]
pub struct Scaled {
    pub m: f64,
    pub z: Complex64,
}

impl Scaled {
    /// `log10|e^m·z|`; `-∞` for zero.
    pub fn log10_abs(&self) -> f64 {
        if self.m == f64::NEG_INFINITY {
            return f64::NEG_INFINITY;
        }
        (self.m + self.z.norm().ln()) / LN_10
    }

    /// `self - other`, on the larger of the two scales.
    pub fn minus(&self, other: &Scaled) -> Scaled {
        let m: f64 = self.m.max(other.m);
        if m == f64::NEG_INFINITY {
            return Scaled { m, z: ZERO };
        }
        let at = |s: &Scaled| -> Complex64 {
            if s.m == f64::NEG_INFINITY { ZERO } else { scale(s.z, (s.m - m).exp()) }
        };
        Scaled { m, z: at(self) - at(other) }
    }

    /// The value itself, for `log=False`, where `m` is 0 (or `-∞` for an empty sum).
    pub fn linear(&self) -> Complex64 {
        if self.m == f64::NEG_INFINITY { ZERO } else { scale(self.z, self.m.exp()) }
    }

    /// Its natural logarithm, for `log=True`: `m + ln|z| + i·arg z`.
    pub fn ln(&self) -> Complex64 {
        if self.m == f64::NEG_INFINITY {
            return Complex64::new(f64::NEG_INFINITY, 0.0);
        }
        Complex64::new(self.m + self.z.norm().ln(), self.z.im.atan2(self.z.re))
    }
}

/// A compensated running sum of terms `e^lm·z`, rescaled to the largest `lm`
/// seen. Terms of `log=False` all have `lm = 0`, and never trigger a rescale.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Acc {
    m: f64,
    s: Complex64,
    c: Complex64,
}

impl Acc {
    pub(crate) fn new() -> Self {
        Acc { m: f64::NEG_INFINITY, s: ZERO, c: ZERO }
    }

    /// Add a term of scale 0, as every term of `log=False` is: no rescale, and
    /// no `exp`, which the general `add` would take of 0.
    pub(crate) fn add_linear(&mut self, z: Complex64) {
        self.m = 0.0;
        let (re, ere): (f64, f64) = two_sum(self.s.re, z.re);
        let (im, eim): (f64, f64) = two_sum(self.s.im, z.im);
        self.s = Complex64::new(re, im);
        self.c = self.c + Complex64::new(ere, eim);
    }

    /// Add the term `e^lm·z`; `lm` must not be `-∞`.
    pub(crate) fn add(&mut self, lm: f64, z: Complex64) {
        if lm > self.m {
            let r: f64 = if self.m == f64::NEG_INFINITY { 0.0 } else { (self.m - lm).exp() };
            self.s = scale(self.s, r);
            self.c = scale(self.c, r);
            self.m = lm;
        }
        let x: Complex64 = scale(z, (lm - self.m).exp());
        let (re, ere): (f64, f64) = two_sum(self.s.re, x.re);
        let (im, eim): (f64, f64) = two_sum(self.s.im, x.im);
        self.s = Complex64::new(re, im);
        self.c = self.c + Complex64::new(ere, eim);
    }

    /// Add another running sum, its compensation included.
    pub(crate) fn absorb(&mut self, o: &Acc) {
        if o.m == f64::NEG_INFINITY {
            return;
        }
        self.add(o.m, o.s);
        let r: f64 = (o.m - self.m).exp();
        self.c = self.c + scale(o.c, r);
    }

    /// The sum times `2^-k`, the step of level `k`: exact, being a power of two.
    pub(crate) fn value(&self, k: u32) -> Scaled {
        Scaled { m: self.m, z: scale(self.s + self.c, (-(k as f64)).exp2()) }
    }
}

/// Status codes, as reported in `status`.
pub mod status {
    pub const CONVERGED: i32 = 0;
    pub const MAXLEVEL: i32 = -2;
    pub const NONFINITE: i32 = -3;
    pub const CALLBACK: i32 = -4;
    pub const RUNNING: i32 = 1;
}

/// The state of one integral.
#[derive(Debug, Clone)]
pub struct Element {
    pub map: Map,
    /// The limits were given in decreasing order: the integral changes sign.
    pub flip: bool,
    /// Terms arrive as logarithms (`log=True`), not as values.
    log: bool,
    acc: Acc,
    /// The estimates of the last three levels, latest last.
    est: Vec<Scaled>,
    /// The largest `|term|` summed, before the step is applied: as a value, or
    /// its natural logarithm with `log`. Kept raw, and taken to `log10` once a
    /// level, in `log10_raw`, rather than once a term.
    big: f64,
    /// `(|t|, |term|)` of the outermost term summed on each side of 0, raw as `big`.
    edge: [(f64, f64); 2],
    pub nfev: usize,
    /// The last level summed, `-1` before any.
    pub level: i32,
    pub status: i32,
    /// `log10` of the error estimate; NaN until there is one.
    pub log10_err: f64,
}

impl Element {
    /// The element for limits `a` and `b`, in either order, whose terms
    /// arrive as logarithms if `log`.
    pub fn new(a: f64, b: f64, log: bool) -> Element {
        let mut e: Element = Element {
            map: Map::Empty, flip: false, log, acc: Acc::new(), est: Vec::with_capacity(3),
            big: f64::NEG_INFINITY, edge: [(-1.0, f64::NEG_INFINITY); 2],
            nfev: 0, level: -1, status: status::RUNNING, log10_err: f64::NAN,
        };
        if a.is_nan() || b.is_nan() {
            e.status = status::NONFINITE;
        } else if a < b {
            e.map = Map::new(a, b);
        } else if a > b {
            e.map = Map::new(b, a);
            e.flip = true;
        }
        e
    }

    pub fn active(&self) -> bool {
        self.status == status::RUNNING
    }

    /// Add the term `z` of the node at `t` (`log=False`). A non-finite term
    /// ends the element.
    pub fn add_linear(&mut self, t: f64, z: Complex64) {
        if !self.active() || (z.re == 0.0 && z.im == 0.0) {
            return;
        }
        let r: f64 = z.norm();
        if !r.is_finite() {
            return self.fail();
        }
        self.acc.add_linear(z);
        self.record(t, r);
    }

    /// Add the term `exp(lm + iθ)` of the node at `t` (`log=True`). A
    /// non-finite term ends the element.
    pub fn add_log(&mut self, t: f64, lm: f64, theta: f64) {
        if !self.active() || lm == f64::NEG_INFINITY {
            return;
        }
        if lm.is_nan() || lm == f64::INFINITY || !theta.is_finite() {
            return self.fail();
        }
        // A real logarithm, the usual case, needs no trigonometry
        let z: Complex64 = if theta == 0.0 {
            Complex64::new(1.0, 0.0)
        } else {
            let (s, c): (f64, f64) = theta.sin_cos();
            Complex64::new(c, s)
        };
        self.acc.add(lm, z);
        self.record(t, lm);
    }

    fn fail(&mut self) {
        self.status = status::NONFINITE;
        self.log10_err = f64::NAN;
    }

    /// Track the largest term, and the outermost on each side, by `mag` (raw, as `big`).
    fn record(&mut self, t: f64, mag: f64) {
        self.big = self.big.max(mag);
        if t != 0.0 {
            let side: usize = (t > 0.0) as usize;
            if t.abs() > self.edge[side].0 {
                self.edge[side] = (t.abs(), mag);
            }
        }
    }

    /// `log10` of a magnitude kept raw, as `big` is; `-∞` for none.
    fn log10_raw(&self, raw: f64) -> f64 {
        if self.log {
            raw / LN_10
        } else if raw > 0.0 {
            raw.log10()
        } else {
            f64::NEG_INFINITY
        }
    }

    /// Sum this element's share of one call to `f`: `values[j]` taken at the
    /// point `block.plan[j]`, `block.counts[i]` of them for level `first + i`,
    /// closing each level as it ends. The order is the one they were laid out
    /// in, so the sum is the same on the pool as off it.
    fn sum_round(&mut self, block: &Block, values: &[Complex64], first: u32, stop: &Stop) {
        let mut j: usize = 0;
        for (k, &count) in (first..).zip(&block.counts) {
            for (&(t, w1, w2), &fx) in block.plan[j..j + count].iter().zip(&values[j..j + count]) {
                self.nfev += 1;
                if self.log {
                    // `w2` is 1 on a finite range, and its `ln` exactly 0
                    let lm: f64 = if w2 == 1.0 { fx.re + w1.ln() } else { fx.re + w1.ln() + w2.ln() };
                    self.add_log(t, lm, fx.im);
                } else {
                    self.add_linear(t, scale(scale(fx, w1), w2));
                }
            }
            j += count;
            self.close_level(k, k >= stop.minlevel, stop.lat, stop.lrt, stop.maxlevel);
        }
    }

    /// Close level `k`: record its estimate and, from the third level on,
    /// estimate the error and test it against `log10 atol` and `log10 rtol`.
    /// `check` is false for the levels a first call sums before `minlevel`.
    pub fn close_level(&mut self, k: u32, check: bool, lat: f64, lrt: f64, maxlevel: u32) {
        if !self.active() {
            return;
        }
        self.level = k as i32;
        if self.est.len() == 3 {
            self.est.remove(0);
        }
        self.est.push(self.acc.value(k));
        if self.est.len() == 3 {
            self.log10_err = self.estimate(k);
        }
        if check && self.log10_err <= lat.max(lrt + self.est[self.est.len() - 1].log10_abs()) {
            self.status = status::CONVERGED;
        } else if k >= maxlevel {
            self.status = status::MAXLEVEL;
        }
    }

    /// `log10` of the error estimate of Bailey, Jeyabalan and Li (2005, §5),
    /// with each quantity measured relative to the scale of the integral, so
    /// the estimate does not depend on the units of `f`:
    /// `E = σ·10^max(d1²/d2, 2·d1, d3, d4)`, where `σ` is the larger of the
    /// integral and the largest term, `d1` and `d2` are the `log10` of the
    /// change from the last level and from the one before it, `d3` that of
    /// `ε` (roundoff: no sum is closer than `ε·σ`), and `d4` that of the
    /// outermost terms, the truncation of the `t` range.
    ///
    /// `d4` takes those terms without the step `h`: what is left out beyond
    /// them is an integral in `t` over a tail about one unit wide, not one
    /// trapezoid panel. The distinction matters next to a nonzero limit,
    /// where points cannot come closer than its ulp, and an integrand
    /// singular there loses a tail the step-scaled term understates.
    fn estimate(&self, k: u32) -> f64 {
        let [s2, s1, s0]: [Scaled; 3] = [self.est[0], self.est[1], self.est[2]];
        let lh: f64 = -(k as f64) * LOG10_2;
        let big: f64 = self.log10_raw(self.big) + lh;
        let sigma: f64 = s0.log10_abs().max(big);
        if sigma == f64::NEG_INFINITY {
            // Every term was zero: so is the integral, exactly
            return f64::NEG_INFINITY;
        }
        let d1: f64 = s0.minus(&s1).log10_abs() - sigma;
        let d2: f64 = s0.minus(&s2).log10_abs() - sigma;
        let d3: f64 = f64::EPSILON.log10();
        let d4: f64 = self.log10_raw(self.edge[0].1.max(self.edge[1].1)) - sigma;
        let extrapolated: f64 = if d1 == f64::NEG_INFINITY || d2 == f64::NEG_INFINITY {
            f64::NEG_INFINITY
        } else if d2 < 0.0 {
            d1 * d1 / d2
        } else {
            d1
        };
        sigma + extrapolated.max(2.0 * d1).max(d3).max(d4)
    }

    /// The latest estimate of the integral, as a value or (`log`) its
    /// logarithm, with the sign of the limits' order applied; NaN without one.
    pub fn integral(&self, log: bool) -> Complex64 {
        let Some(s) = self.est.last().filter(|_| self.status != status::NONFINITE) else {
            return Complex64::new(f64::NAN, if log { 0.0 } else { f64::NAN });
        };
        match (log, self.flip) {
            (false, false) => s.linear(),
            (false, true) => ZERO - s.linear(),
            (true, false) => s.ln(),
            (true, true) => s.ln() + Complex64::new(0.0, PI),
        }
    }

    /// The latest estimate as `e^m·z`, before the sign of the limits' order:
    /// what `integral` reports, without a round trip through its logarithm.
    pub(crate) fn latest(&self) -> Option<Scaled> {
        self.est.last().copied()
    }

    /// The error estimate, as a value or (`log`) its natural logarithm.
    pub fn error(&self, log: bool) -> f64 {
        if log { self.log10_err * LN_10 } else { 10f64.powf(self.log10_err) }
    }
}

/// When an element stops: the levels to test, and the tolerances as `log10`.
#[derive(Debug, Clone, Copy)]
struct Stop {
    minlevel: u32,
    maxlevel: u32,
    lat: f64,
    lrt: f64,
}

/// One element's share of a call to `f`: its points, and for each the node's
/// `t` and weight factors `(w1, w2)`, level by level.
struct Block {
    xs: Vec<f64>,
    plan: Vec<(f64, f64, f64)>,
    /// Points per level, in order.
    counts: Vec<usize>,
}

impl Block {
    fn place(map: &Map, levels: &[Vec<Node>]) -> Block {
        let cap: usize = if matches!(map, Map::Empty) { 0 } else { levels.iter().map(Vec::len).sum() };
        let mut b: Block = Block { xs: Vec::with_capacity(cap), plan: Vec::with_capacity(cap), counts: Vec::with_capacity(levels.len()) };
        for nodes in levels {
            let before: usize = b.xs.len();
            for n in nodes {
                if let Some((x, w1, w2)) = map.place(n) {
                    b.xs.push(x);
                    b.plan.push((n.t, w1, w2));
                }
            }
            b.counts.push(b.xs.len() - before);
        }
        b
    }
}

// PYTHON
//-----------------------------------------------------------------------------#
/// An extra argument: numeric ones are broadcast against the limits and
/// handed to `f` one value per point, anything else is passed as given.
pub(crate) enum Extra<'py> {
    Each(Bound<'py, PyAny>),
    Whole(Bound<'py, PyAny>),
}

/// Real inputs and the extra arguments, broadcast together.
pub(crate) struct Broadcast<'py> {
    /// Each real input, flat in C order, in the broadcast shape.
    pub reals: Vec<Vec<f64>>,
    pub shape: Vec<usize>,
    pub extras: Vec<Extra<'py>>,
}

/// Broadcast the real inputs `reals` against each other and against the
/// numeric entries of `given`. `names` names the real inputs in errors, as a
/// phrase (`"a and b"`) and as the head of a list (`"a, b"`).
pub(crate) fn broadcast<'py>(
    py: Python<'py>, np: Option<&NumPy<'py>>, reals: &[Bound<'py, PyAny>], names: (&str, &str),
    given: Vec<Bound<'py, PyAny>>,
) -> PMFResult<Broadcast<'py>> {
    let (phrase, list): (&str, &str) = names;
    let Some(np) = np else {
        let mut out: Vec<Vec<f64>> = Vec::with_capacity(reals.len());
        for v in reals {
            if !(v.is_instance_of::<PyFloat>() || v.is_instance_of::<PyInt>()) {
                return Err(PMFError::type_error(format!("Without NumPy, {phrase} must be real numbers.")));
            }
            out.push(vec![v.extract()?]);
        }
        return Ok(Broadcast { reals: out, shape: vec![], extras: given.into_iter().map(Extra::Whole).collect() });
    };
    let numpy: Bound<'py, PyModule> = py.import("numpy")?;
    let mut arrs: Vec<Bound<'py, PyAny>> = Vec::with_capacity(reals.len());
    for v in reals {
        let refuse = || -> PMFError { PMFError::type_error(format!("{phrase} must be real numbers or arrays of them.")) };
        let arr: Bound<'py, PyAny> = np.asarray.call1((v,)).map_err(|_| refuse())?;
        let kind: String = arr.getattr("dtype")?.getattr("kind")?.extract()?;
        if !matches!(kind.as_str(), "b" | "i" | "u" | "f") {
            return Err(refuse());
        }
        arrs.push(arr);
    }
    let mut shapes: Vec<Bound<'py, PyAny>> = Vec::with_capacity(arrs.len() + given.len());
    for arr in &arrs {
        shapes.push(arr.getattr("shape")?);
    }
    let mut kinds: Vec<Option<Bound<'py, PyAny>>> = Vec::with_capacity(given.len());
    for g in &given {
        let arr: Option<Bound<'py, PyAny>> = np.asarray.call1((g,)).ok().filter(|arr: &Bound<'py, PyAny>| {
            arr.getattr("dtype").and_then(|d| d.getattr("kind")).and_then(|k| k.extract::<String>())
                .is_ok_and(|k: String| matches!(k.as_str(), "b" | "i" | "u" | "f" | "c"))
        });
        if let Some(arr) = &arr {
            shapes.push(arr.getattr("shape")?);
        }
        kinds.push(arr);
    }
    let shape_py: Bound<'py, PyAny> = numpy.getattr("broadcast_shapes")?
        .call1(pyo3::types::PyTuple::new(py, shapes)?)
        .map_err(|_| PMFError::value(format!("{list} and the numeric entries of args must broadcast together.")))?;
    let shape: Vec<usize> = shape_py.extract()?;
    let flat = |arr: &Bound<'py, PyAny>| -> PyResult<Bound<'py, PyAny>> {
        numpy.getattr("broadcast_to")?.call1((arr, &shape_py))?.call_method1("reshape", (-1,))
    };
    let mut out: Vec<Vec<f64>> = Vec::with_capacity(arrs.len());
    for arr in &arrs {
        out.push(np.read(&flat(arr)?)?);
    }
    let mut extras: Vec<Extra<'py>> = Vec::with_capacity(given.len());
    for (g, arr) in given.iter().zip(kinds) {
        extras.push(match arr {
            Some(arr) => Extra::Each(flat(&arr)?),
            None => Extra::Whole(g.clone()),
        });
    }
    Ok(Broadcast { reals: out, shape, extras })
}

/// One call to `f` at the points `xs`, of which the first `counts[0]` belong
/// to element 0, the next `counts[1]` to element 1, and so on; each numeric
/// extra argument arrives taken at the element of each point. Returns the
/// values, one per point, and whether `f` returned complex ones.
pub(crate) fn evaluate<'py>(
    py: Python<'py>, cb: &Callback<'py>, slot: &ErrSlot, xs: Vec<f64>, counts: &[usize], extras: &[Extra<'py>],
) -> PMFResult<(Vec<Complex64>, bool)> {
    let n: usize = xs.len();
    if n == 0 {
        return Ok((vec![], false));
    }
    let mut leading: Vec<Bound<'py, PyAny>> = vec![write(py, &xs, &[n])?];
    drop(xs);
    if extras.iter().any(|x: &Extra<'py>| matches!(x, Extra::Each(_))) {
        // The element each point belongs to, as the bytes of an `int64` array
        let mut bytes: Vec<u8> = Vec::with_capacity(8 * n);
        for (i, &count) in counts.iter().enumerate() {
            let i: [u8; 8] = (i as i64).to_ne_bytes();
            bytes.extend(std::iter::repeat_n(i, count).flatten());
        }
        let numpy: Bound<'py, PyModule> = py.import("numpy")?;
        let int64: Bound<'py, PyAny> = numpy.getattr("dtype")?.call1(("int64",))?;
        let idx: Bound<'py, PyAny> = numpy.getattr("frombuffer")?.call1((PyByteArray::new(py, &bytes), int64))?;
        for x in extras {
            leading.push(match x {
                Extra::Each(arr) => arr.call_method1("take", (&idx,))?,
                Extra::Whole(v) => v.clone(),
            });
        }
    } else {
        leading.extend(extras.iter().map(|x: &Extra<'py>| match x {
            Extra::Each(v) | Extra::Whole(v) => v.clone(),
        }));
    }
    let returned: Option<Bound<'py, PyAny>> = cb.call(leading);
    slot.check()?;
    let out: NdArray = read(py, &returned.expect("no error, so a value"), "The value f returns")?;
    let size: usize = out.shape.iter().product();
    if !(out.shape.is_empty() || size == n) {
        return Err(PMFError::value(format!(
            "f must be elementwise: it was given {n} points and returned shape {:?}.", out.shape
        )));
    }
    let complex: bool = matches!(out.data, Data::Complex(_));
    let v: Vec<Complex64> = out.data.into_complex();
    Ok((if v.len() == n { v } else { vec![v[0]; n] }, complex))
}

/// A tolerance as `log10`: a value (`log=False`) or a natural logarithm.
pub(crate) fn tolerance(v: Option<f64>, default_ln: f64, log: bool, name: &str) -> PMFResult<f64> {
    match v {
        None => Ok(default_ln / LN_10),
        Some(x) if log => {
            if x.is_nan() || x == f64::INFINITY {
                return Err(PMFError::value(format!(
                    "With log=True, {name} must be the logarithm of a finite, non-negative number."
                )));
            }
            Ok(x / LN_10)
        }
        Some(x) => {
            if !(x.is_finite() && x >= 0.0) {
                return Err(PMFError::value(format!("{name} must be finite and non-negative.")));
            }
            Ok(x.log10())
        }
    }
}

/// Integers in `shape`: a Python `int` for an empty shape, a NumPy array
/// otherwise.
pub(crate) fn ints<'py>(py: Python<'py>, np: Option<&NumPy<'py>>, v: Vec<i64>, shape: &[usize]) -> PyResult<Bound<'py, PyAny>> {
    if shape.is_empty() {
        return Ok(PyInt::new(py, v[0]).into_any());
    }
    let list: Bound<'py, PyList> = PyList::new(py, v)?;
    match np {
        Some(np) => np.asarray.call1((list,))?.call_method1("reshape", (shape.to_vec(),)),
        None => Ok(list.into_any()),
    }
}

/// Flags in `shape`, as `ints` lays them out.
pub(crate) fn flags<'py>(py: Python<'py>, np: Option<&NumPy<'py>>, v: Vec<bool>, shape: &[usize]) -> PyResult<Bound<'py, PyAny>> {
    if shape.is_empty() {
        return Ok(PyBool::new(py, v[0]).to_owned().into_any());
    }
    let list: Bound<'py, PyList> = PyList::new(py, v)?;
    match np {
        Some(np) => np.asarray.call1((list,))?.call_method1("reshape", (shape.to_vec(),)),
        None => Ok(list.into_any()),
    }
}

/// The state of every element as a `TanhSinhResult`.
fn snapshot<'py>(
    py: Python<'py>, np: Option<&NumPy<'py>>, elems: &[Element], shape: &[usize], log: bool, complex: bool,
) -> PyResult<TanhSinhResult> {
    let values: Vec<Complex64> = elems.iter().map(|e: &Element| e.integral(log)).collect();
    let complex: bool = complex || values.iter().any(|z: &Complex64| z.im != 0.0 && !z.im.is_nan());
    let integral: Bound<'py, PyAny> = if complex {
        write(py, &values, shape)?
    } else {
        write(py, &values.iter().map(|z: &Complex64| z.re).collect::<Vec<f64>>(), shape)?
    };
    let error: Vec<f64> = elems.iter().map(|e: &Element| e.error(log)).collect();
    Ok(TanhSinhResult {
        error: write(py, &error, shape)?.unbind(),
        integral: integral.unbind(),
        maxlevel: ints(py, np, elems.iter().map(|e: &Element| e.level as i64).collect(), shape)?.unbind(),
        nfev: ints(py, np, elems.iter().map(|e: &Element| e.nfev as i64).collect(), shape)?.unbind(),
        status: ints(py, np, elems.iter().map(|e: &Element| e.status as i64).collect(), shape)?.unbind(),
        success: flags(py, np, elems.iter().map(|e: &Element| e.status == status::CONVERGED).collect(), shape)?
            .unbind(),
    })
}

/// # Tanh-Sinh Quadrature [tanhsinh]
/// Computes definite integrals, elementwise, by double exponential quadrature.
///
/// ## Description
/// Maps each interval onto `[-1, 1]` and applies the substitution
/// `x = tanh(π/2·sinh t)` of Takahasi and Mori, which makes the integrand
/// decay double exponentially in `t`; the trapezoidal rule in `t` then
/// converges very fast, even for integrands with singularities at the
/// limits. Each level halves the step in `t` and reuses all earlier values,
/// so a level roughly doubles the evaluations made so far.
///
/// Infinite limits are handled by a change of variables: `x = a + (1 - v)/v`
/// on `[a, ∞)`, `x = b - (1 - v)/v` on `(-∞, b]`, and `x = u/(1 - u²)` on
/// `(-∞, ∞)`. Limits in decreasing order change the sign of the integral.
/// The function is never evaluated at the limits: nodes that round onto a
/// limit are left out.
///
/// `a`, `b` and the numeric entries of `args` are broadcast against each
/// other, and one integral is computed per element of the result. `f` must be
/// elementwise: it is called once per level with a 1-D array `x` holding the
/// points of every unfinished integral, and each numeric entry of `args`
/// arrives as a 1-D array of the same length, holding the value that goes
/// with each point. Other entries of `args` are passed unchanged. A scalar
/// return counts as a constant.
///
/// The error estimate is that of Bailey, Jeyabalan and Li, with each of its
/// terms measured relative to the scale of the integral and floored at `ε`
/// times that scale. It is not a bound, but works well in practice. Points
/// cannot come closer to a nonzero limit than its spacing of floats, so an
/// integrand singular there loses a sliver of its integral; the estimate
/// reports it. Moving such a singularity to `0` by a change of variables
/// avoids the loss. An integral stops as soon as
/// `error ≤ max(atol, rtol·|integral|)`, which is tested from `minlevel` on,
/// and once there are three levels to compare.
///
/// ## Arguments
/// * `f` — The integrand, `f(x, *args)`, elementwise over `x`. With
///         `log=True` it returns the natural logarithm of the integrand,
///         which may be complex (a negative integrand has imaginary part `π`).
/// * `a` — Lower limit(s); may be infinite.
/// * `b` — Upper limit(s); may be infinite.
/// * `args` — Extra arguments passed to `f` (default: `None`).
/// * `log` — Whether `f` returns, and the result holds, natural logarithms
///           (default: `False`).
/// * `maxlevel` — The last level to sum, at most `24`. Level `0` makes `13`
///                evaluations, and level `k ≥ 1` adds `12·2^(k-1)`, so all
///                levels up to `k` make `12·2^k + 1` (default: `10`).
/// * `minlevel` — The level the first call to `f` sums up to, and the first
///                at which convergence is tested. It changes how many times
///                `f` is called, not where; capped at `maxlevel`
///                (default: `2`).
/// * `atol` — Absolute tolerance, non-negative; its logarithm with
///            `log=True` (default: `0`).
/// * `rtol` — Relative tolerance, non-negative; its logarithm with
///            `log=True` (default: `ε^0.75`, about `1.8e-12`).
/// * `callback` — Called after each call to `f` with a `TanhSinhResult` of
///                the current state, where unfinished integrals have
///                `status` `1`. Raising `StopIteration` ends every unfinished
///                integral with `status` `-4` (default: `None`).
///
/// ## Returns
/// A `TanhSinhResult`, with fields of the broadcast shape (plain numbers when
/// every input is a scalar):
/// * `integral` — The estimate of the integral (its logarithm with `log`).
/// * `error` — The estimate of its error (its logarithm with `log`); NaN
///             before three levels were summed.
/// * `success` — `True` where `status` is `0`.
/// * `status` — `0` converged, `-2` `maxlevel` reached first, `-3` a
///              non-finite value (or a NaN limit) was met, `-4` stopped by
///              `callback`.
/// * `nfev` — Number of points at which `f` was evaluated.
/// * `maxlevel` — The last level summed.
///
/// ## Examples
/// ```
/// >>> import numpy as np
/// >>> from rustylab.integrate import tanhsinh
///
/// >>> res = tanhsinh(np.exp, 0, 1)
/// >>> res.success, round(res.integral, 14)
/// (True, 1.71828182845905)
///
/// >>> res = tanhsinh(lambda x: 1 / np.sqrt(x), 0, 1)
/// >>> round(res.integral, 12)
/// 2.0
///
/// >>> res = tanhsinh(lambda x: np.exp(-x), 0, np.inf)
/// >>> round(res.integral, 12)
/// 1.0
///
/// >>> res = tanhsinh(lambda x, c: x**c, 0, 1, args=([1, 2, 3],))
/// >>> np.round(res.integral, 12)
/// array([0.5       , 0.33333333, 0.25      ])
///
/// >>> # The integral of exp(-x - 1000), far below the smallest float
/// >>> res = tanhsinh(lambda x: -x - 1000, 0, np.inf, log=True)
/// >>> round(res.integral, 12)
/// -1000.0
/// ```
///
/// ## References
/// * [Tanh-sinh quadrature](https://en.wikipedia.org/wiki/Tanh-sinh_quadrature)
/// * Takahasi, H., & Mori, M. (1974). Double exponential formulas for numerical
///   integration. *Publications of RIMS, Kyoto University*, 9(3), 721–741.
/// * Bailey, D. H., Jeyabalan, K., & Li, X. S. (2005). A comparison of three
///   high-precision quadrature schemes. *Experimental Mathematics*, 14(3), 317–329.
#[pyfunction(name = "tanhsinh")]
#[pyo3(signature = (f, a, b, *, args = None, log = false, maxlevel = None, minlevel = 2, atol = None, rtol = None, callback = None))]
#[allow(clippy::too_many_arguments)]
pub fn tanhsinh_py<'py>(
    py: Python<'py>,
    f: Bound<'py, PyAny>,
    a: Bound<'py, PyAny>,
    b: Bound<'py, PyAny>,
    args: Option<Bound<'py, PyAny>>,
    log: bool,
    maxlevel: Option<i64>,
    minlevel: i64,
    atol: Option<f64>,
    rtol: Option<f64>,
    callback: Option<Bound<'py, PyAny>>,
) -> PMFResult<TanhSinhResult> {
    // ---- Options
    if !f.is_callable() {
        return Err(PMFError::type_error("f must be callable."));
    }
    let callback: Option<Bound<'py, PyAny>> = callback.filter(|c: &Bound<'py, PyAny>| !c.is_none());
    if callback.as_ref().is_some_and(|c: &Bound<'py, PyAny>| !c.is_callable()) {
        return Err(PMFError::type_error("callback must be callable."));
    }
    let maxlevel: i64 = maxlevel.unwrap_or(TANHSINH_DEFAULT_MAXLEVEL as i64);
    if !(0..=TANHSINH_MAX_LEVEL as i64).contains(&maxlevel) {
        return Err(PMFError::value(format!(
            "maxlevel must be an integer between 0 and {TANHSINH_MAX_LEVEL}."
        )));
    }
    if minlevel < 0 {
        return Err(PMFError::value("minlevel must be a non-negative integer."));
    }
    let maxlevel: u32 = maxlevel as u32;
    let minlevel: u32 = (minlevel as u32).min(maxlevel);
    let lat: f64 = tolerance(atol, f64::NEG_INFINITY, log, "atol")?;
    let lrt: f64 = tolerance(rtol, 0.75 * f64::EPSILON.ln(), log, "rtol")?;

    // ---- Limits and extra arguments, broadcast together
    let given: Vec<Bound<'py, PyAny>> = crate::integrate::callback::extra_args(args.as_ref());
    let np: Option<NumPy<'py>> = NumPy::get(py);
    let Broadcast { reals, shape, extras } = broadcast(py, np.as_ref(), &[a, b], ("a and b", "a, b"), given)?;
    let mut elems: Vec<Element> = reals[0].iter().zip(&reals[1])
        .map(|(&a, &b): (&f64, &f64)| Element::new(a, b, log))
        .collect();
    let stop: Stop = Stop { minlevel, maxlevel, lat, lrt };

    // ---- Levels: the first call sums 0..=minlevel, each later call one more.
    // The rule grows as levels are reached, not to `maxlevel` up front: most
    // integrals stop many levels short of it.
    let mut rule: Vec<Vec<Node>> = Vec::new();
    let slot = ErrSlot::new();
    let cb: Callback<'py> = Callback::new(py, f, vec![], slot.clone());
    let mut complex: bool = false;
    let mut first: u32 = 0;
    let mut last: u32 = minlevel;
    while elems.iter().any(Element::active) {
        while rule.len() <= last as usize {
            let k: u32 = rule.len() as u32;
            rule.push(py.detach(|| level_nodes(k)));
        }
        let levels: &[Vec<Node>] = &rule[first as usize..=last as usize];
        let active: usize = elems.iter().filter(|e: &&Element| e.active()).count();
        let per_elem: usize = levels.iter().map(Vec::len).sum();
        let par: bool = active > 1 && active.saturating_mul(per_elem) >= TANHSINH_PAR_MIN_POINTS;

        // Points of every unfinished element, element by element, level by level
        let mut blocks: Vec<Option<Block>> = py.detach(|| {
            let one = |e: &Element| -> Option<Block> { e.active().then(|| Block::place(&e.map, levels)) };
            if par { in_pool(|| elems.par_iter().map(one).collect()) } else { elems.iter().map(one).collect() }
        });
        let n: usize = blocks.iter().flatten().map(|b: &Block| b.plan.len()).sum();
        let mut xs: Vec<f64> = Vec::with_capacity(n);
        for b in blocks.iter_mut().flatten() {
            xs.extend_from_slice(&std::mem::take(&mut b.xs));
        }

        // One call for all of them
        let counts: Vec<usize> = blocks.iter()
            .map(|b: &Option<Block>| b.as_ref().map_or(0, |b: &Block| b.plan.len()))
            .collect();
        let (values, cplx): (Vec<Complex64>, bool) = evaluate(py, &cb, &slot, xs, &counts, &extras)?;
        complex |= cplx;

        // Sum them, each element on its own, level by level in the order they were laid out
        let mut jobs: Vec<(&mut Element, &Block, &[Complex64])> = Vec::with_capacity(active);
        let mut rest: &[Complex64] = &values;
        for (e, b) in elems.iter_mut().zip(&blocks) {
            if let Some(b) = b {
                let (mine, tail): (&[Complex64], &[Complex64]) = rest.split_at(b.plan.len());
                rest = tail;
                jobs.push((e, b, mine));
            }
        }
        let sum = |(e, b, v): (&mut Element, &Block, &[Complex64])| e.sum_round(b, v, first, &stop);
        py.detach(|| if par { in_pool(|| jobs.into_par_iter().for_each(sum)) } else { jobs.into_iter().for_each(sum) });

        // The caller's look at the state, which may end it
        if let Some(c) = &callback {
            let res: TanhSinhResult = snapshot(py, np.as_ref(), &elems, &shape, log, complex)?;
            if let Err(err) = c.call1((res,)) {
                if !PMFError::is_stop_iteration(py, &err) {
                    return Err(PMFError::from(err));
                }
                for e in elems.iter_mut().filter(|e: &&mut Element| e.active()) {
                    e.status = status::CALLBACK;
                }
            }
        }
        first = last + 1;
        last = first;
    }
    Ok(snapshot(py, np.as_ref(), &elems, &shape, log, complex)?)
}

