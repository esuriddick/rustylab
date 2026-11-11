//-----------------------------------------------------------------------------#
// ---- CRATES (PYTHON)
//-----------------------------------------------------------------------------#
use pyo3::prelude::*;
use pyo3::types::{PyFloat, PyInt, PyList, PyTuple};
use crate::pyerr::{PMFError, PMFResult};

//-----------------------------------------------------------------------------#
// ---- CRATES (RUST)
//-----------------------------------------------------------------------------#
use std::cmp::Ordering;
use std::collections::BinaryHeap;
use crate::integrate::arrays::{read, write, NdArray};
use crate::integrate::callback::{extra_args, Callback, ErrSlot};
use crate::integrate::qk::scale_error;
use crate::integrate::results::{BoundIntegrand, QuadVecResult};
use crate::integrate::rules::{gk15, gk21, KronrodRule};
use crate::utils::Complex64;

//-----------------------------------------------------------------------------#
// ---- ADAPTIVE QUADRATURE OF VECTOR-VALUED FUNCTIONS
//-----------------------------------------------------------------------------#
// The same global strategy as `quad` - bisect where the error is largest until
// the summed error meets the tolerance - for an integrand that returns an
// array. Each subinterval carries the integral of every component, and one
// error estimate: the chosen norm of the componentwise estimate. There is no
// epsilon extrapolation, whose extension to vectors has no agreed form; and
// several of the worst subintervals may be bisected per round, so that a
// parallel `workers` map has work to share. An infinite range is mapped onto
// a finite one first.

// RUST
//-----------------------------------------------------------------------------#
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Norm {
    Two,
    Max,
}

impl Norm {
    fn of(self, v: &[Complex64]) -> f64 {
        match self {
            Norm::Two => {
                // Scaled by the largest component first, as `hypot` is, so that
                // values past 1e154 (or below 1e-154) neither overflow to inf
                // nor underflow to 0 when squared
                let big: f64 = v.iter().map(|z: &Complex64| z.re.abs().max(z.im.abs())).fold(0.0, f64::max);
                if big > 0.0 && big.is_finite() {
                    let inv: f64 = 1.0 / big;
                    big * v.iter().map(|z: &Complex64| {
                        let (re, im): (f64, f64) = (z.re * inv, z.im * inv);
                        re * re + im * im
                    }).sum::<f64>().sqrt()
                } else {
                    // Zero, inf or NaN: the plain sum propagates them as they are
                    v.iter().map(|z: &Complex64| z.re * z.re + z.im * z.im).sum::<f64>().sqrt()
                }
            }
            Norm::Max => v.iter().map(|z: &Complex64| z.norm()).fold(0.0, f64::max),
        }
    }
}

#[derive(Debug, Clone, Copy)]
enum Rule {
    Kronrod(&'static KronrodRule),
    Trapezoid,
}

/// Panels of the composite trapezoid rule within one subinterval.
const TRAPEZOID_PANELS: usize = 16;

/// How the integration variable `t` maps to `x`.
#[derive(Debug, Clone, Copy)]
enum Map {
    Finite,
    /// `[a, ∞)`: `x = a + t/(1 - t)`, `t ∈ [0, 1)`.
    Upper(f64),
    /// `(-∞, b]`: `x = b - t/(1 - t)`, `t ∈ [0, 1)`.
    Lower(f64),
    /// `(-∞, ∞)`: `x = t/(1 - t²)`, `t ∈ (-1, 1)`.
    Both,
}

impl Map {
    /// `x(t)` and `|dx/dt|`.
    fn x(self, t: f64) -> (f64, f64) {
        match self {
            Map::Finite => (t, 1.0),
            Map::Upper(a) => (a + t / (1.0 - t), 1.0 / ((1.0 - t) * (1.0 - t))),
            Map::Lower(b) => (b - t / (1.0 - t), 1.0 / ((1.0 - t) * (1.0 - t))),
            Map::Both => {
                // (1 - t)(1 + t): exact factors, where 1 - t² cancels as |t| → 1
                let d: f64 = (1.0 - t) * (1.0 + t);
                (t / d, (1.0 + t * t) / (d * d))
            }
        }
    }

    /// `t(x)`, the inverse.
    fn t(self, x: f64) -> f64 {
        match self {
            Map::Finite => x,
            Map::Upper(a) => (x - a) / (1.0 + x - a),
            Map::Lower(b) => (b - x) / (1.0 + b - x),
            // hypot, not sqrt(1 + 4x²), which overflows past |x| ≈ 1e154 and maps x to 0
            Map::Both => 2.0 * x / (1.0 + 1.0f64.hypot(2.0 * x)),
        }
    }

    /// `x` at a subinterval end in `t`; the ends of the mapped range are the
    /// infinite limits.
    fn end(self, t: f64) -> f64 {
        match self {
            Map::Upper(_) if t == 1.0 => f64::INFINITY,
            Map::Lower(_) if t == 1.0 => f64::NEG_INFINITY,
            Map::Both if t == 1.0 => f64::INFINITY,
            Map::Both if t == -1.0 => f64::NEG_INFINITY,
            _ => self.x(t).0,
        }
    }
}

/// A map-like `workers` callable with the function it maps.
type Mapper<'py> = Option<(Bound<'py, PyAny>, Bound<'py, PyAny>)>;

/// Where the integrand's values come from: direct calls, or a map-like
/// `workers` callable.
struct Sampler<'py> {
    py: Python<'py>,
    cb: Callback<'py>,
    mapper: Mapper<'py>,
    shape: Option<Vec<usize>>,
    complex: bool,
    neval: usize,
}

impl<'py> Sampler<'py> {
    /// `f` at every point of `xs`, as complex vectors of one common length.
    fn eval(&mut self, xs: &[f64]) -> PMFResult<Vec<Vec<Complex64>>> {
        let objects: Vec<Bound<'py, PyAny>> = match &self.mapper {
            None => {
                let mut out: Vec<Bound<'py, PyAny>> = Vec::with_capacity(xs.len());
                for &x in xs {
                    match self.cb.call(vec![PyFloat::new(self.py, x).into_any()]) {
                        Some(v) => out.push(v),
                        None => {
                            self.cb.slot().check()?;
                            unreachable!("a failed call leaves an error");
                        }
                    }
                }
                out
            }
            Some((map, func)) => {
                let points: Bound<'py, PyList> = PyList::new(self.py, xs)?;
                let mapped: Bound<'py, PyAny> = map.call1((func, points))?;
                mapped.try_iter()?.collect::<PyResult<_>>()?
            }
        };
        self.neval += xs.len();
        let mut values: Vec<Vec<Complex64>> = Vec::with_capacity(objects.len());
        for obj in &objects {
            let arr: NdArray = read(self.py, obj, "The value f returns")?;
            match &self.shape {
                None => self.shape = Some(arr.shape.clone()),
                Some(s) if *s != arr.shape => {
                    return Err(PMFError::value(format!(
                        "f must return values of one shape: got {:?} after {:?}.", arr.shape, s
                    )));
                }
                _ => {}
            }
            self.complex |= matches!(arr.data, crate::integrate::arrays::Data::Complex(_));
            values.push(arr.data.into_complex());
        }
        Ok(values)
    }
}

/// One subinterval (in `t`) with its integral and error estimate. `floor` is
/// the part of the error that rounding alone accounts for.
#[derive(Debug, Clone)]
struct Piece {
    lo: f64,
    hi: f64,
    integral: Vec<Complex64>,
    err: f64,
    floor: f64,
}

/// Heap entry: a piece's error and its slot.
#[derive(Debug, Clone, Copy)]
struct Worst(f64, usize);

impl PartialEq for Worst {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other) == Ordering::Equal
    }
}
impl Eq for Worst {}
impl PartialOrd for Worst {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for Worst {
    fn cmp(&self, other: &Self) -> Ordering {
        self.0.total_cmp(&other.0).then(other.1.cmp(&self.1))
    }
}

/// The points in `t` at which `rule` samples `[lo, hi]`.
fn nodes(rule: Rule, lo: f64, hi: f64) -> Vec<f64> {
    match rule {
        Rule::Kronrod(r) => {
            let (c, h): (f64, f64) = (0.5 * (lo + hi), 0.5 * (hi - lo));
            r.nodes.iter().map(|t: &f64| c + h * t).collect()
        }
        Rule::Trapezoid => (0..=TRAPEZOID_PANELS)
            .map(|i: usize| lo + (hi - lo) * i as f64 / TRAPEZOID_PANELS as f64)
            .collect(),
    }
}

/// `acc += k·v`, componentwise.
fn axpy(acc: &mut [Complex64], k: f64, v: &[Complex64]) {
    for (a, z) in acc.iter_mut().zip(v) {
        a.re += k * z.re;
        a.im += k * z.im;
    }
}

/// The piece over `[lo, hi]` from the integrand's values `g` at `nodes(rule,
/// lo, hi)`, already multiplied by `|dx/dt|`.
fn piece(rule: Rule, norm: Norm, lo: f64, hi: f64, g: &[Vec<Complex64>]) -> Piece {
    let m: usize = g[0].len();
    let zero: Complex64 = Complex64::new(0.0, 0.0);
    match rule {
        Rule::Kronrod(r) => {
            let h: f64 = 0.5 * (hi - lo);
            let mut k: Vec<Complex64> = vec![zero; m];
            let mut diff: Vec<Complex64> = vec![zero; m];
            let mut resabs: f64 = 0.0;
            for ((gi, wk), wg) in g.iter().zip(&r.wk).zip(&r.wg) {
                axpy(&mut k, h * wk, gi);
                axpy(&mut diff, h * (wk - wg), gi);
                resabs += wk * norm.of(gi);
            }
            let mean: Vec<Complex64> = k.iter().map(|z: &Complex64| Complex64::new(z.re / (2.0 * h), z.im / (2.0 * h))).collect();
            let mut resasc: f64 = 0.0;
            let mut dev: Vec<Complex64> = vec![zero; m];
            for (gi, wk) in g.iter().zip(&r.wk) {
                for ((d, z), mu) in dev.iter_mut().zip(gi).zip(&mean) {
                    *d = *z - *mu;
                }
                resasc += wk * norm.of(&dev);
            }
            let (resabs, resasc): (f64, f64) = (resabs * h.abs(), resasc * h.abs());
            let err: f64 = scale_error(norm.of(&diff), resabs, resasc);
            Piece { lo, hi, integral: k, err, floor: 50.0 * f64::EPSILON * resabs }
        }
        Rule::Trapezoid => {
            let h: f64 = (hi - lo) / TRAPEZOID_PANELS as f64;
            let mut fine: Vec<Complex64> = vec![zero; m];
            let mut coarse: Vec<Complex64> = vec![zero; m];
            let mut resabs: f64 = 0.0;
            for (i, gi) in g.iter().enumerate() {
                let end: bool = i == 0 || i == TRAPEZOID_PANELS;
                let w: f64 = if end { 0.5 * h } else { h };
                axpy(&mut fine, w, gi);
                resabs += w * norm.of(gi);
                if i % 2 == 0 {
                    axpy(&mut coarse, 2.0 * w, gi);
                }
            }
            let diff: Vec<Complex64> = fine.iter().zip(&coarse).map(|(f, c): (&Complex64, &Complex64)| *f - *c).collect();
            let floor: f64 = 50.0 * f64::EPSILON * resabs.abs();
            let err: f64 = (norm.of(&diff) / 3.0).max(floor);
            Piece { lo, hi, integral: fine, err, floor }
        }
    }
}

/// `Σ` of the pieces' integrals, componentwise, each sum carrying its rounding
/// error (TwoSum), so the total stays good to a few ulps however many pieces
/// there are and however much they cancel.
fn sum_integrals<'a>(pieces: impl Iterator<Item = &'a Piece>, m: usize) -> Vec<Complex64> {
    let zero: Complex64 = Complex64::new(0.0, 0.0);
    let (mut s, mut c): (Vec<Complex64>, Vec<Complex64>) = (vec![zero; m], vec![zero; m]);
    for p in pieces {
        for ((sk, ck), &x) in s.iter_mut().zip(c.iter_mut()).zip(&p.integral) {
            let t: Complex64 = *sk + x;
            let z: Complex64 = t - *sk;
            *ck = *ck + ((*sk - (t - z)) + (x - z));
            *sk = t;
        }
    }
    s.into_iter().zip(c).map(|(sk, ck): (Complex64, Complex64)| if sk.is_finite() { sk + ck } else { sk }).collect()
}

/// Evaluate the pieces over `spans` with one call to the sampler.
fn evaluate(
    sampler: &mut Sampler<'_>, rule: Rule, norm: Norm, map: Map, spans: &[(f64, f64)],
) -> PMFResult<Vec<Piece>> {
    let ts: Vec<Vec<f64>> = spans.iter().map(|&(lo, hi): &(f64, f64)| nodes(rule, lo, hi)).collect();
    let mapped: Vec<(f64, f64)> = ts.iter().flatten().map(|&t: &f64| map.x(t)).collect();
    let xs: Vec<f64> = mapped.iter().map(|p: &(f64, f64)| p.0).collect();
    let mut values: Vec<Vec<Complex64>> = sampler.eval(&xs)?;
    for (v, &(_, jac)) in values.iter_mut().zip(&mapped) {
        if jac != 1.0 {
            for z in v.iter_mut() {
                z.re *= jac;
                z.im *= jac;
            }
        }
    }
    let mut out: Vec<Piece> = Vec::with_capacity(spans.len());
    let mut offset: usize = 0;
    for (&(lo, hi), t) in spans.iter().zip(&ts) {
        out.push(piece(rule, norm, lo, hi, &values[offset..offset + t.len()]));
        offset += t.len();
    }
    Ok(out)
}

fn too_narrow(a: f64, b: f64) -> bool {
    let mid: f64 = 0.5 * (a + b);
    a.abs().max(b.abs()) <= (1.0 + 100.0 * f64::EPSILON) * (mid.abs() + 1000.0 * f64::MIN_POSITIVE)
}

const MESSAGES: [&str; 4] = [
    "The requested accuracy was reached.",
    "The subinterval limit was reached before the requested accuracy.",
    "Roundoff error prevents the requested accuracy from being reached.",
    "The integrand returned a non-finite value.",
];

// PYTHON
//-----------------------------------------------------------------------------#
/// # Adaptive Vector Quadrature [quad_vec]
/// Computes the definite integral of a function that returns an array, all
/// components at once, by globally adaptive Gauss-Kronrod quadrature.
///
/// ## Description
/// `f(x)` may return a number or an array of any shape; every component is
/// integrated over the same adaptively refined subintervals, so each call of
/// `f` serves them all. The error estimate of a subinterval is the `norm` of
/// its componentwise estimates, and the range is subdivided where it is
/// largest until the summed estimate meets
/// `max(epsabs, epsrel * norm(integral))`. Infinite limits are mapped onto a
/// finite range first.
///
/// Compared with `quad`, there is no epsilon extrapolation, so integrable
/// end-point singularities converge more slowly, and the error estimate is a
/// single norm rather than one per component.
///
/// ## Arguments
/// * `f` — The integrand, `f(x, *args)`, returning a number or an array of
///         fixed shape.
/// * `a` — Lower limit; may be `-inf`.
/// * `b` — Upper limit; may be `inf`.
/// * `epsabs` — Absolute tolerance (default: `1e-200`).
/// * `epsrel` — Relative tolerance (default: `1e-8`).
/// * `norm` — How a component-wise error becomes one number: `'2'`, the
///            Euclidean norm, or `'max'`, the largest component (default:
///            `'2'`).
/// * `cache_size` — Accepted for compatibility and ignored: no evaluation is
///                  ever repeated, since no rule shares nodes between a
///                  subinterval and its halves (default: `1e8`).
/// * `limit` — Maximum number of subintervals; a soft bound, checked between
///             rounds (default: `10000`).
/// * `workers` — Parallel evaluation: `1` for none, an integer `n > 1` (or
///               `-1` for one per CPU) for a pool of `n` threads, or a
///               map-like callable such as `multiprocessing.Pool.map`, called
///               as `workers(func, points)`. Threads only overlap where `f`
///               releases the GIL, as NumPy-heavy code does. Each round then
///               bisects as many subintervals as there are workers (default:
///               `1`).
/// * `points` — Break points inside the range where `f` is difficult; the
///              integration starts from the subintervals they delimit
///              (default: `None`).
/// * `quadrature` — `'gk21'`, `'gk15'`, or `'trapezoid'` (a 17-point composite
///                  trapezoid rule, finite limits only); `None` picks `'gk21'`
///                  for finite limits and `'gk15'` otherwise (default:
///                  `None`).
/// * `full_output` — If `True`, also return a `QuadVecResult` (default:
///                   `False`).
/// * `args` — Extra arguments passed to `f`, keyword only (default: `None`).
///
/// ## Returns
/// `(res, err)`: the integral, a `float`/`complex` or an array of the shape
/// `f` returns, and the norm of its error estimate. With `full_output`,
/// `(res, err, info)`, where `info` is a `QuadVecResult`. A run that stops
/// short of the requested accuracy says so in `info.status` only; it raises
/// no warning.
///
/// ## Examples
/// ```
/// >>> import math
/// >>> import numpy as np
/// >>> from rustylab.integrate import quad_vec
///
/// >>> res, err = quad_vec(lambda x: np.array([x, x**2, x**3]), 0, 1)
/// >>> np.round(res, 12)
/// array([0.5       , 0.33333333, 0.25      ])
///
/// >>> res, err = quad_vec(lambda x, n: x**n, 0, 1, args=(np.arange(4),))
/// >>> np.round(res, 12)
/// array([1.        , 0.5       , 0.33333333, 0.25      ])
///
/// >>> res, err = quad_vec(lambda x: math.exp(-x * x), -math.inf, math.inf)
/// >>> round(res, 8) == round(math.sqrt(math.pi), 8)
/// True
/// ```
///
/// ## References
/// * [QUADPACK: A Subroutine Package for Automatic Integration](https://doi.org/10.1007/978-3-642-61786-7)
/// * [Adaptive quadrature](https://en.wikipedia.org/wiki/Adaptive_quadrature)
#[pyfunction(name = "quad_vec")]
#[pyo3(
    signature = (
        f,
        a,
        b,
        epsabs = 1e-200,
        epsrel = 1e-8,
        norm = "2",
        cache_size = 1e8,
        limit = 10000,
        workers = None,
        points = None,
        quadrature = None,
        full_output = false,
        *,
        args = None
    ),
    text_signature = "(f, a, b, epsabs=1e-200, epsrel=1e-08, norm='2', cache_size=100000000.0, limit=10000, workers=1, points=None, quadrature=None, full_output=False, *, args=None)"
)]
#[allow(clippy::too_many_arguments)]
pub fn quad_vec_py<'py>(
    py: Python<'py>,
    f: Bound<'py, PyAny>,
    a: f64,
    b: f64,
    epsabs: f64,
    epsrel: f64,
    norm: &str,
    cache_size: f64,
    limit: i64,
    workers: Option<Bound<'py, PyAny>>,
    points: Option<Bound<'py, PyAny>>,
    quadrature: Option<String>,
    full_output: bool,
    args: Option<Bound<'py, PyAny>>,
) -> PMFResult<Py<PyAny>> {
    let _ = cache_size;
    let norm: Norm = match norm {
        "2" => Norm::Two,
        "max" => Norm::Max,
        other => return Err(PMFError::value(format!("Unknown norm '{other}': expected '2' or 'max'."))),
    };
    if a.is_nan() || b.is_nan() {
        return Err(PMFError::value("The integration limits must not be NaN."));
    }
    let (lo, hi, sign): (f64, f64, f64) = if a > b { (b, a, -1.0) } else { (a, b, 1.0) };
    let map: Map = match (lo.is_finite(), hi.is_finite()) {
        (true, true) => Map::Finite,
        (true, false) => Map::Upper(lo),
        (false, true) => Map::Lower(hi),
        (false, false) => Map::Both,
    };
    let rule: Rule = match quadrature.as_deref() {
        None => if matches!(map, Map::Finite) { Rule::Kronrod(gk21()) } else { Rule::Kronrod(gk15()) },
        Some("gk21") => Rule::Kronrod(gk21()),
        Some("gk15") => Rule::Kronrod(gk15()),
        Some("trapezoid") => {
            if !matches!(map, Map::Finite) {
                return Err(PMFError::value("The trapezoid rule needs finite limits."));
            }
            Rule::Trapezoid
        }
        Some(other) => return Err(PMFError::value(format!(
            "Unknown quadrature '{other}': expected 'gk21', 'gk15' or 'trapezoid'."
        ))),
    };
    let limit: usize = limit.max(1) as usize;

    // The integration range in t, split at the break points
    let (t_lo, t_hi): (f64, f64) = match map {
        Map::Finite => (lo, hi),
        Map::Upper(_) | Map::Lower(_) => (0.0, 1.0),
        Map::Both => (-1.0, 1.0),
    };
    let mut cuts: Vec<f64> = match &points {
        Some(p) if !p.is_none() => {
            let raw: Vec<f64> = if let Ok(x) = p.extract::<f64>() { vec![x] } else {
                p.extract::<Vec<f64>>()
                    .map_err(|_| PMFError::type_error("points must be a number or a sequence of numbers."))?
            };
            raw.into_iter().filter(|&x: &f64| x > lo && x < hi).map(|x: f64| map.t(x)).collect()
        }
        _ => vec![],
    };
    cuts.sort_by(f64::total_cmp);
    cuts.dedup();
    cuts.retain(|&t: &f64| t > t_lo && t < t_hi);
    let mut edges: Vec<f64> = vec![t_lo];
    edges.extend(cuts);
    edges.push(t_hi);

    // Where values come from
    let slot = ErrSlot::new();
    let extra: Vec<Bound<'py, PyAny>> = extra_args(args.as_ref());
    let mut pool: Option<Bound<'py, PyAny>> = None;
    let (mapper, batch): (Mapper<'py>, usize) = {
        let bound = |func: &Bound<'py, PyAny>| -> PyResult<Bound<'py, PyAny>> {
            if extra.is_empty() {
                return Ok(func.clone());
            }
            let args: Bound<'py, PyTuple> = PyTuple::new(py, extra.iter())?;
            Ok(Bound::new(py, BoundIntegrand::new(func.clone().unbind(), args.unbind()))?.into_any())
        };
        match &workers {
            None => (None, 1),
            Some(w) if w.is_none() => (None, 1),
            Some(w) if w.is_instance_of::<PyInt>() => {
                let n: i64 = w.extract()?;
                let threads: usize = match n {
                    1 => 1,
                    -1 => std::thread::available_parallelism().map_or(1, |n| n.get()),
                    n if n > 1 => n as usize,
                    _ => return Err(PMFError::value("workers must be a positive integer, -1, or a map-like callable.")),
                };
                if threads == 1 {
                    (None, 1)
                } else {
                    let tp: Bound<'py, PyAny> = py.import("multiprocessing.pool")?.getattr("ThreadPool")?.call1((threads,))?;
                    let map: Bound<'py, PyAny> = tp.getattr("map")?;
                    pool = Some(tp);
                    (Some((map, bound(&f)?)), threads)
                }
            }
            Some(w) if w.is_callable() => {
                let threads: usize = std::thread::available_parallelism().map_or(1, |n| n.get());
                (Some((w.clone(), bound(&f)?)), threads)
            }
            Some(_) => return Err(PMFError::type_error("workers must be an integer or a map-like callable.")),
        }
    };
    let mut sampler: Sampler<'py> = Sampler {
        py, cb: Callback::new(py, f, extra.clone(), slot.clone()), mapper, shape: None, complex: false, neval: 0,
    };

    let outcome: PMFResult<(Vec<Piece>, i32)> = run(&mut sampler, rule, norm, map, &edges, epsabs, epsrel, limit, batch);
    if let Some(tp) = pool {
        tp.call_method0("terminate")?;
    }
    let (pieces, status): (Vec<Piece>, i32) = outcome?;

    // Totals over the final pieces, summed afresh with compensation
    let m: usize = pieces[0].integral.len();
    let total: Vec<Complex64> = sum_integrals(pieces.iter(), m).into_iter()
        .map(|z: Complex64| Complex64::new(sign * z.re, sign * z.im))
        .collect();
    let err: f64 = pieces.iter().map(|p: &Piece| p.err).sum();
    let shape: Vec<usize> = sampler.shape.clone().unwrap_or_default();
    let emit = |values: &[Complex64], shape: &[usize]| -> PyResult<Bound<'py, PyAny>> {
        if sampler.complex {
            write(py, values, shape)
        } else {
            let re: Vec<f64> = values.iter().map(|z: &Complex64| z.re).collect();
            write(py, &re, shape)
        }
    };
    let res: Bound<'py, PyAny> = emit(&total, &shape)?;
    if !full_output {
        return Ok((res, err).into_pyobject(py)?.into_any().unbind());
    }

    let mut order: Vec<&Piece> = pieces.iter().collect();
    order.sort_by(|p: &&Piece, q: &&Piece| p.lo.total_cmp(&q.lo));
    let k: usize = order.len();
    let mut bounds: Vec<f64> = Vec::with_capacity(2 * k);
    let mut all: Vec<Complex64> = Vec::with_capacity(k * m);
    let mut errors: Vec<f64> = Vec::with_capacity(k);
    for p in &order {
        bounds.push(map.end(p.lo));
        bounds.push(map.end(p.hi));
        all.extend(p.integral.iter().map(|z: &Complex64| Complex64::new(sign * z.re, sign * z.im)));
        errors.push(p.err);
    }
    let mut piece_shape: Vec<usize> = vec![k];
    piece_shape.extend(&shape);
    let info: QuadVecResult = QuadVecResult {
        errors: write(py, &errors, &[k])?.unbind(),
        integrals: emit(&all, &piece_shape)?.unbind(),
        intervals: write(py, &bounds, &[k, 2])?.unbind(),
        message: MESSAGES[status as usize].to_owned(),
        neval: sampler.neval,
        status,
    };
    Ok((res, err, Bound::new(py, info)?).into_pyobject(py)?.into_any().unbind())
}

/// The live pieces with running totals of their integrals and errors.
struct State {
    slots: Vec<Option<Piece>>,
    heap: BinaryHeap<Worst>,
    total: Vec<Complex64>,
    err: f64,
    floor: f64,
    active: usize,
}

impl State {
    fn add(&mut self, p: Piece) {
        axpy(&mut self.total, 1.0, &p.integral);
        self.err += p.err;
        self.floor += p.floor;
        self.heap.push(Worst(p.err, self.slots.len()));
        self.slots.push(Some(p));
        self.active += 1;
    }

    /// Take out the piece with the largest error.
    fn pop_worst(&mut self) -> Option<Piece> {
        let Worst(_, idx) = self.heap.pop()?;
        let p: Piece = self.slots[idx].take().expect("live piece");
        axpy(&mut self.total, -1.0, &p.integral);
        self.err -= p.err;
        self.floor -= p.floor;
        self.active -= 1;
        Some(p)
    }

    /// Recompute the totals from the live pieces, dropping the rounding the
    /// running updates have accumulated.
    fn resync(&mut self) {
        self.total = sum_integrals(self.slots.iter().flatten(), self.total.len());
        let (mut err, mut floor): (f64, f64) = (0.0, 0.0);
        for p in self.slots.iter().flatten() {
            err += p.err;
            floor += p.floor;
        }
        self.err = err;
        self.floor = floor;
    }
}

/// The adaptive loop: the final pieces and the status.
#[allow(clippy::too_many_arguments)]
fn run(
    sampler: &mut Sampler<'_>, rule: Rule, norm: Norm, map: Map, edges: &[f64],
    epsabs: f64, epsrel: f64, limit: usize, batch: usize,
) -> PMFResult<(Vec<Piece>, i32)> {
    let spans: Vec<(f64, f64)> = edges.windows(2).map(|w: &[f64]| (w[0], w[1])).collect();
    let first: Vec<Piece> = evaluate(sampler, rule, norm, map, &spans)?;
    let m: usize = first[0].integral.len();
    let mut st: State = State {
        slots: Vec::new(), heap: BinaryHeap::new(), total: vec![Complex64::new(0.0, 0.0); m],
        err: 0.0, floor: 0.0, active: 0,
    };
    for p in first {
        st.add(p);
    }
    // A single panel cannot judge its own error: always bisect once
    let mut forced: bool = st.active == 1;
    let status: i32 = loop {
        if !forced {
            let finite: bool = st.err.is_finite() && st.total.iter().all(|z: &Complex64| z.is_finite());
            if !finite {
                break 3;
            }
            let met = |st: &State| st.err <= epsabs.max(epsrel * norm.of(&st.total));
            // Confirm a stop on exact sums, not on the running ones
            if met(&st) || st.err <= 2.0 * st.floor {
                st.resync();
            }
            if met(&st) {
                break 0;
            }
            if st.active >= limit {
                break 1;
            }
            if st.err <= 2.0 * st.floor {
                break 2;
            }
        }
        forced = false;
        let mut parents: Vec<Piece> = Vec::with_capacity(batch);
        while parents.len() < batch {
            match st.pop_worst() {
                Some(p) => parents.push(p),
                None => break,
            }
        }
        if parents.iter().any(|p: &Piece| too_narrow(p.lo, p.hi)) {
            for p in parents {
                st.add(p);
            }
            break 2;
        }
        let halves: Vec<(f64, f64)> = parents.iter().flat_map(|p: &Piece| {
            let mid: f64 = 0.5 * (p.lo + p.hi);
            [(p.lo, mid), (mid, p.hi)]
        }).collect();
        for c in evaluate(sampler, rule, norm, map, &halves)? {
            st.add(c);
        }
    };
    let pieces: Vec<Piece> = st.slots.into_iter().flatten().collect();
    Ok((pieces, status))
}
