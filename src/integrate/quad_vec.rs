//-----------------------------------------------------------------------------#
// ---- CRATES (PYTHON)
//-----------------------------------------------------------------------------#
use pyo3::prelude::*;
use pyo3::types::{PyFloat, PyInt, PyList, PyTuple};
use crate::pyerr::{PMFError, PMFResult};

//-----------------------------------------------------------------------------#
// ---- CRATES (RUST)
//-----------------------------------------------------------------------------#
use std::cmp::{Ordering, Reverse};
use std::collections::{BinaryHeap, HashMap};
use std::ops::Range;
use rayon::prelude::*;
use crate::constants::{QUAD_VEC_PAR_BLOCK, QUAD_VEC_PAR_MIN_ELEMS, QUAD_VEC_TRAPEZOID_PAR_MIN_ELEMS};
use crate::integrate::arrays::{read, write, NdArray};
use crate::integrate::callback::{extra_args, Callback, ErrSlot};
use crate::integrate::qk::scale_error;
use crate::integrate::results::{BoundIntegrand, QuadVecResult};
use crate::integrate::rules::{gk15, gk21, KronrodRule};
use crate::utils::{in_pool, Complex64};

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
//
// What the subintervals keep of the integrand's values is the one part of the
// state that grows with the size of those values, so it is held within a
// memory budget, `cache_size`: each subinterval's integral and, with the
// trapezoid rule, the values at its nodes, which its halves take over as
// their even nodes, so that a bisection samples 16 new points instead of 33.
// Values of a real integrand are kept as reals, at half the memory.
// Subintervals are refined in decreasing order of error, and new ones never
// change that order among the old, so the one whose values are needed last is
// the one with the smallest error: those are the first to be dropped, node
// values before any integral, as they only save evaluations. A dropped
// integral stays in the totals, through a compensated sum of everything
// dropped, and is recomputed only if its subinterval is bisected after all;
// for the trapezoid rule, whose nodes are among those of the halves, that
// costs no evaluation.
//
// Building a round's subintervals from their node values runs on the crate
// pool, with the GIL released, once those values are many enough to repay it
// (`QUAD_VEC_PAR_MIN_ELEMS`): split by subinterval, by block of components and
// by node, never within one sum, so that every floating-point operation is
// the one a single thread would do, in the same order, and the result does
// not depend on the split.

// RUST
//-----------------------------------------------------------------------------#
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Norm {
    Two,
    Max,
}

// A norm takes up to two passes over the values: the first finds the largest
// `first` of them (`big`), which is the norm itself for `'max'`; the second,
// for `'2'` only, sums the squares scaled by `big`. Split this way, `piece`
// can fold the first pass into its other sweeps, and run the second passes of
// two norms in one sweep, without changing a bit: a maximum does not depend
// on the order it is taken in, and each sum still runs in component order.
impl Norm {
    fn of(self, v: &[Complex64]) -> f64 {
        self.finish(Norm::biggest(v.iter().map(|&z: &Complex64| self.first(z))), v.iter().copied())
    }

    /// What the first pass takes the largest of.
    fn first(self, z: Complex64) -> f64 {
        match self {
            Norm::Two => z.re.abs().max(z.im.abs()),
            Norm::Max => z.norm(),
        }
    }

    /// The largest of `v`, NaNs aside, or 0.
    fn biggest(v: impl Iterator<Item = f64>) -> f64 {
        v.fold(0.0, f64::max)
    }

    /// The norm, from `big` and, for `'2'`, a second pass over the values.
    fn finish(self, big: f64, v: impl Iterator<Item = Complex64>) -> f64 {
        match self {
            Norm::Two => {
                let (inv, outer): (f64, f64) = Norm::scale(big);
                outer * v.map(|z: Complex64| Norm::square(z, inv)).sum::<f64>().sqrt()
            }
            Norm::Max => big,
        }
    }

    /// Two norms at once, `finish` of each, from their `big`s and, for `'2'`,
    /// one second pass over pairs of values. Each sum starts from `-0.0`, as
    /// `Iterator::sum` does, so it is the one `finish` would take.
    fn finish_pair(self, big: (f64, f64), v: impl Iterator<Item = (Complex64, Complex64)>) -> (f64, f64) {
        match self {
            Norm::Two => {
                let ((ia, oa), (ib, ob)): ((f64, f64), (f64, f64)) = (Norm::scale(big.0), Norm::scale(big.1));
                let (sa, sb): (f64, f64) = v.fold((-0.0, -0.0), |(sa, sb): (f64, f64), (a, b): (Complex64, Complex64)| {
                    (sa + Norm::square(a, ia), sb + Norm::square(b, ib))
                });
                (oa * sa.sqrt(), ob * sb.sqrt())
            }
            Norm::Max => big,
        }
    }

    /// For `'2'`: scaled by the largest component first, as `hypot` is, so
    /// that values past 1e154 (or below 1e-154) neither overflow to inf nor
    /// underflow to 0 when squared. A `big` of zero, inf or NaN leaves the
    /// values unscaled, so the sum propagates them as they are: scaling by
    /// exactly 1 changes no bit.
    fn scale(big: f64) -> (f64, f64) {
        if big > 0.0 && big.is_finite() { (1.0 / big, big) } else { (1.0, 1.0) }
    }

    /// One term of the `'2'` norm's second pass.
    fn square(z: Complex64, inv: f64) -> f64 {
        let (re, im): (f64, f64) = (z.re * inv, z.im * inv);
        re * re + im * im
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
pub(crate) enum Map {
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
    pub(crate) fn x(self, t: f64) -> (f64, f64) {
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
    pub(crate) fn t(self, x: f64) -> f64 {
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
    pub(crate) fn end(self, t: f64) -> f64 {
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

/// Values kept in the cache. Those of a real integrand, every imaginary part
/// `+0.0` (which is what such an integrand always gives), are kept as reals,
/// at half the memory; the round trip is exact.
#[derive(Debug, Clone)]
enum Packed {
    Real(Vec<f64>),
    Complex(Vec<Complex64>),
}

/// Whether every imaginary part is exactly `+0.0`, so the values can be kept
/// as reals and restored bit for bit.
fn is_real(v: &[Complex64]) -> bool {
    v.iter().all(|z: &Complex64| z.im.to_bits() == 0)
}

// Each operation below picks the real or the complex branch once per vector,
// not once per value. Reals are collected from a borrow: collected by value
// from a `Vec<Complex64>`, they would reuse its buffer, twice the size.
impl Packed {
    fn new(v: Vec<Complex64>) -> Self {
        if is_real(&v) {
            Packed::Real(v.iter().map(|z: &Complex64| z.re).collect())
        } else {
            Packed::Complex(v)
        }
    }

    /// `parts`, one after another. The real parts are copied while the
    /// imaginary ones are checked, so values that turn out real, as they
    /// usually do, are read once.
    fn concat(parts: &[&[Complex64]]) -> Self {
        let n: usize = parts.iter().map(|v: &&[Complex64]| v.len()).sum();
        let mut out: Vec<f64> = Vec::with_capacity(n);
        for v in parts {
            let mut real: bool = true;
            out.extend(v.iter().map(|z: &Complex64| {
                real &= z.im.to_bits() == 0;
                z.re
            }));
            if !real {
                let mut out: Vec<Complex64> = Vec::with_capacity(n);
                for v in parts {
                    out.extend_from_slice(v);
                }
                return Packed::Complex(out);
            }
        }
        Packed::Real(out)
    }

    fn len(&self) -> usize {
        match self {
            Packed::Real(v) => v.len(),
            Packed::Complex(v) => v.len(),
        }
    }

    fn bytes(&self) -> usize {
        match self {
            Packed::Real(v) => v.len() * std::mem::size_of::<f64>(),
            Packed::Complex(v) => v.len() * std::mem::size_of::<Complex64>(),
        }
    }

    fn is_finite(&self) -> bool {
        match self {
            Packed::Real(v) => v.iter().all(|x: &f64| x.is_finite()),
            Packed::Complex(v) => v.iter().all(|z: &Complex64| z.is_finite()),
        }
    }

    /// The values in `range`, as complex numbers.
    fn slice(&self, range: Range<usize>) -> Vec<Complex64> {
        match self {
            Packed::Real(v) => v[range].iter().map(|&re: &f64| Complex64::new(re, 0.0)).collect(),
            Packed::Complex(v) => v[range].to_vec(),
        }
    }

    /// `acc += k·self`, componentwise.
    fn axpy_into(&self, acc: &mut [Complex64], k: f64) {
        match self {
            Packed::Real(v) => axpy(acc, k, v.iter().map(|&re: &f64| Complex64::new(re, 0.0))),
            Packed::Complex(v) => axpy(acc, k, v.iter().copied()),
        }
    }

    /// `acc += k·self`, with compensation.
    fn add_into(&self, acc: &mut Compensated, k: f64) {
        match self {
            Packed::Real(v) => acc.add(k, v.iter().map(|&re: &f64| Complex64::new(re, 0.0))),
            Packed::Complex(v) => acc.add(k, v.iter().copied()),
        }
    }
}

/// One subinterval (in `t`) with its integral and error estimate. `floor` is
/// the part of the error that rounding alone accounts for. `integral` is
/// `None` once it has been dropped from the cache. With the trapezoid rule,
/// `nodes` are the points where the rule sampled it (empty for a Kronrod rule,
/// whose nodes follow from `lo` and `hi`), and `samples` the values there,
/// node after node, while the cache keeps them.
#[derive(Debug, Clone)]
struct Piece {
    lo: f64,
    hi: f64,
    integral: Option<Packed>,
    nodes: Vec<f64>,
    samples: Option<Packed>,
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
        // The ends exactly, as the halves inherit them as theirs
        Rule::Trapezoid => (0..=TRAPEZOID_PANELS)
            .map(|i: usize| match i {
                0 => lo,
                TRAPEZOID_PANELS => hi,
                _ => lo + (hi - lo) * i as f64 / TRAPEZOID_PANELS as f64,
            })
            .collect(),
    }
}

/// `acc += k·v`, componentwise.
fn axpy(acc: &mut [Complex64], k: f64, v: impl IntoIterator<Item = Complex64>) {
    for (a, z) in acc.iter_mut().zip(v) {
        a.re += k * z.re;
        a.im += k * z.im;
    }
}

/// `body(first, a, b)` over matching blocks of `a` and `b`, `first` being the
/// index of a block's first component, with what it returns for each block,
/// in order: block by block on the crate pool when `par`, else once over
/// everything. Every component goes through the same operations in the same
/// order either way, so the sums are the same to the bit.
fn blockwise<R, F>(par: bool, a: &mut [Complex64], b: &mut [Complex64], body: F) -> Vec<R>
where
    R: Send,
    F: Fn(usize, &mut [Complex64], &mut [Complex64]) -> R + Sync,
{
    if par {
        a.par_chunks_mut(QUAD_VEC_PAR_BLOCK)
            .zip(b.par_chunks_mut(QUAD_VEC_PAR_BLOCK))
            .enumerate()
            .map(|(i, (a, b)): (usize, (&mut [Complex64], &mut [Complex64]))| body(i * QUAD_VEC_PAR_BLOCK, a, b))
            .collect()
    } else {
        vec![body(0, a, b)]
    }
}

/// `f(i)` for every node `i` of `n`, in node order: node by node on the crate
/// pool when `par`. Each is computed on its own, so the result is the same
/// either way.
fn per_node<R, F>(par: bool, n: usize, f: F) -> Vec<R>
where
    R: Send,
    F: Fn(usize) -> R + Sync + Send,
{
    if par {
        (0..n).into_par_iter().map(f).collect()
    } else {
        (0..n).map(f).collect()
    }
}

/// Each node's `big`, the largest of what `blockwise` found for it in each
/// block.
fn biggest_per_node(blocks: &[Vec<f64>], n: usize) -> Vec<f64> {
    (0..n).map(|i: usize| Norm::biggest(blocks.iter().map(|b: &Vec<f64>| b[i]))).collect()
}

/// The piece over `[lo, hi]` from the integrand's values `g` at the rule's
/// nodes, already multiplied by `|dx/dt|`.
///
/// The values are what the piece costs to build, as they are as many as the
/// integral's components times the nodes, and rarely fit in a cache: so they
/// are read as few times as the arithmetic allows. The first sweep, by block
/// of components, forms the rule's sums and the first pass of each node's
/// norm; for a Kronrod rule, a second, node by node, the first pass of each
/// deviation's norm from the mean; and a last one, node by node, the second
/// passes of the norms. With `par`, blocks and nodes are shared out on the
/// crate pool: every sum still runs in the same order, so the piece is the
/// same to the bit.
fn piece(rule: Rule, norm: Norm, lo: f64, hi: f64, g: &[&[Complex64]], par: bool) -> Piece {
    let m: usize = g[0].len();
    let zero: Complex64 = Complex64::new(0.0, 0.0);
    let first_pass = |v: &[Complex64]| -> f64 { Norm::biggest(v.iter().map(|&z: &Complex64| norm.first(z))) };
    let (integral, err, floor): (Vec<Complex64>, f64, f64) = match rule {
        Rule::Kronrod(r) => {
            let h: f64 = 0.5 * (hi - lo);
            let mut k: Vec<Complex64> = vec![zero; m];
            let mut diff: Vec<Complex64> = vec![zero; m];
            let blocks: Vec<Vec<f64>> = blockwise(par, &mut k, &mut diff, |first: usize, k: &mut [Complex64], diff: &mut [Complex64]| {
                let span: Range<usize> = first..first + k.len();
                g.iter().zip(&r.wk).zip(&r.wg).map(|((gi, wk), wg): ((&&[Complex64], &f64), &f64)| {
                    let gi: &[Complex64] = &gi[span.clone()];
                    axpy(k, h * wk, gi.iter().copied());
                    axpy(diff, h * (wk - wg), gi.iter().copied());
                    first_pass(gi)
                }).collect()
            });
            let big: Vec<f64> = biggest_per_node(&blocks, g.len());
            let mean: Vec<Complex64> = k.iter().map(|z: &Complex64| Complex64::new(z.re / (2.0 * h), z.im / (2.0 * h))).collect();
            // Each node's norm, and its deviation's from the mean, which is
            // computed as it is read, twice, rather than stored
            let norms: Vec<(f64, f64)> = per_node(par, g.len(), |i: usize| {
                let pairs = || g[i].iter().zip(&mean).map(|(&z, &mu): (&Complex64, &Complex64)| (z, z - mu));
                let big_dev: f64 = Norm::biggest(pairs().map(|(_, d): (Complex64, Complex64)| norm.first(d)));
                norm.finish_pair((big[i], big_dev), pairs())
            });
            let resabs: f64 = norms.iter().zip(&r.wk).fold(0.0, |acc: f64, (n, wk): (&(f64, f64), &f64)| acc + wk * n.0);
            let resasc: f64 = norms.iter().zip(&r.wk).fold(0.0, |acc: f64, (n, wk): (&(f64, f64), &f64)| acc + wk * n.1);
            let (resabs, resasc): (f64, f64) = (resabs * h.abs(), resasc * h.abs());
            let err: f64 = scale_error(norm.of(&diff), resabs, resasc);
            (k, err, 50.0 * f64::EPSILON * resabs)
        }
        Rule::Trapezoid => {
            let h: f64 = (hi - lo) / TRAPEZOID_PANELS as f64;
            let weight = |i: usize| -> f64 { if i == 0 || i == TRAPEZOID_PANELS { 0.5 * h } else { h } };
            let mut fine: Vec<Complex64> = vec![zero; m];
            let mut coarse: Vec<Complex64> = vec![zero; m];
            let blocks: Vec<Vec<f64>> = blockwise(par, &mut fine, &mut coarse, |first: usize, fine: &mut [Complex64], coarse: &mut [Complex64]| {
                let span: Range<usize> = first..first + fine.len();
                g.iter().enumerate().map(|(i, gi): (usize, &&[Complex64])| {
                    let gi: &[Complex64] = &gi[span.clone()];
                    let w: f64 = weight(i);
                    axpy(fine, w, gi.iter().copied());
                    if i % 2 == 0 {
                        axpy(coarse, 2.0 * w, gi.iter().copied());
                    }
                    first_pass(gi)
                }).collect()
            });
            let big: Vec<f64> = biggest_per_node(&blocks, g.len());
            let norms: Vec<f64> = per_node(par, g.len(), |i: usize| norm.finish(big[i], g[i].iter().copied()));
            let resabs: f64 = norms.iter().enumerate().fold(0.0, |acc: f64, (i, n): (usize, &f64)| acc + weight(i) * n);
            let diff: Vec<Complex64> = fine.iter().zip(&coarse).map(|(f, c): (&Complex64, &Complex64)| *f - *c).collect();
            let floor: f64 = 50.0 * f64::EPSILON * resabs.abs();
            let err: f64 = (norm.of(&diff) / 3.0).max(floor);
            (fine, err, floor)
        }
    };
    Piece { lo, hi, integral: Some(Packed::new(integral)), nodes: Vec::new(), samples: None, err, floor }
}

/// A componentwise sum that carries its rounding error (TwoSum), so it stays
/// good to a few ulps however many terms it takes and however much they
/// cancel. Shared with `cubature`.
#[derive(Debug, Clone)]
pub(crate) struct Compensated {
    s: Vec<Complex64>,
    c: Vec<Complex64>,
}

impl Compensated {
    pub(crate) fn new(m: usize) -> Self {
        let zero: Complex64 = Complex64::new(0.0, 0.0);
        Compensated { s: vec![zero; m], c: vec![zero; m] }
    }

    /// `self += k·v`. Each `k·x` is rounded once before it is added, which
    /// `quad_vec` avoids by passing only `k = ±1`; `cubature` passes weights,
    /// whose products then carry one rounding per term, as any input does.
    pub(crate) fn add(&mut self, k: f64, v: impl IntoIterator<Item = Complex64>) {
        for ((sk, ck), x) in self.s.iter_mut().zip(self.c.iter_mut()).zip(v) {
            let x: Complex64 = Complex64::new(k * x.re, k * x.im);
            let t: Complex64 = *sk + x;
            let z: Complex64 = t - *sk;
            *ck = *ck + ((*sk - (t - z)) + (x - z));
            *sk = t;
        }
    }

    pub(crate) fn value(&self) -> Vec<Complex64> {
        self.s.iter().zip(&self.c).map(|(&sk, &ck): (&Complex64, &Complex64)| if sk.is_finite() { sk + ck } else { sk }).collect()
    }
}

/// The cache's budget in bytes, given the most it could ever have to hold:
/// `usize::MAX`, under which nothing is tracked or dropped, once that fits.
fn budget(cache_size: f64, most: usize) -> usize {
    if cache_size >= most as f64 {
        usize::MAX
    } else {
        // Finite and non-negative here: `as` floors it
        cache_size as usize
    }
}

/// A subinterval to integrate: the points in `t` where the rule samples it,
/// the values there (times `|dx/dt|`) that are already known, and whether
/// its piece is to keep its node values (`keep`, the trapezoid rule only).
struct Job {
    lo: f64,
    hi: f64,
    ts: Vec<f64>,
    known: Vec<Option<Vec<Complex64>>>,
    keep: bool,
}

impl Job {
    fn new(rule: Rule, lo: f64, hi: f64) -> Self {
        let ts: Vec<f64> = nodes(rule, lo, hi);
        let known: Vec<Option<Vec<Complex64>>> = vec![None; ts.len()];
        Job { lo, hi, ts, known, keep: true }
    }

    /// The value `p` kept at its node `j`, if it kept its values.
    fn kept(p: &Piece, j: usize) -> Option<Vec<Complex64>> {
        p.samples.as_ref().map(|s: &Packed| {
            let m: usize = s.len() / p.nodes.len();
            s.slice(j * m..(j + 1) * m)
        })
    }

    /// `p` once more, at the points it was sampled at, for its integral
    /// alone: its node values are not kept, as it is not kept itself.
    fn again(rule: Rule, p: &Piece) -> Self {
        match rule {
            Rule::Kronrod(_) => Job::new(rule, p.lo, p.hi),
            Rule::Trapezoid => Job {
                lo: p.lo,
                hi: p.hi,
                ts: p.nodes.clone(),
                known: (0..p.nodes.len()).map(|j: usize| Job::kept(p, j)).collect(),
                keep: false,
            },
        }
    }

    /// The halves of `p`. A trapezoid piece passes its nodes on as the even
    /// nodes of its halves, with the values it kept there; the odd nodes fall
    /// halfway between. `keep`: whether the halves keep theirs in turn.
    fn halves(rule: Rule, p: &Piece, keep: bool) -> [Job; 2] {
        match rule {
            Rule::Kronrod(_) => {
                let mid: f64 = 0.5 * (p.lo + p.hi);
                [Job::new(rule, p.lo, mid), Job::new(rule, mid, p.hi)]
            }
            Rule::Trapezoid => {
                let n: usize = TRAPEZOID_PANELS;
                let half = |first: usize| -> Job {
                    let ts: Vec<f64> = (0..=n).map(|i: usize| {
                        let j: usize = first + i / 2;
                        if i.is_multiple_of(2) { p.nodes[j] } else { 0.5 * (p.nodes[j] + p.nodes[j + 1]) }
                    }).collect();
                    let known: Vec<Option<Vec<Complex64>>> = (0..=n)
                        .map(|i: usize| if i.is_multiple_of(2) { Job::kept(p, first + i / 2) } else { None })
                        .collect();
                    Job { lo: ts[0], hi: ts[n], ts, known, keep }
                };
                [half(0), half(n / 2)]
            }
        }
    }
}

/// Integrate `jobs` with one call to the sampler, which sees each distinct
/// point whose value is not known once, however many jobs share it. Only the
/// trapezoid rule's nodes can coincide (the ends of neighbours, a parent's
/// among its halves'); a Kronrod rule's are interior, so they skip the lookup.
fn evaluate(
    sampler: &mut Sampler<'_>, rule: Rule, norm: Norm, map: Map, jobs: Vec<Job>,
) -> PMFResult<Vec<Piece>> {
    let shared: bool = matches!(rule, Rule::Trapezoid);
    let mut seen: HashMap<u64, usize> = HashMap::new();
    let mut ts: Vec<f64> = Vec::new();
    // Where the value of each unknown node is, job after job, and where each
    // job's own nodes start in that list
    let mut slots: Vec<usize> = Vec::new();
    let mut starts: Vec<usize> = Vec::with_capacity(jobs.len());
    for job in &jobs {
        starts.push(slots.len());
        for (&t, known) in job.ts.iter().zip(&job.known) {
            if known.is_none() {
                let at: usize = if shared {
                    *seen.entry(t.to_bits()).or_insert_with(|| {
                        ts.push(t);
                        ts.len() - 1
                    })
                } else {
                    ts.push(t);
                    ts.len() - 1
                };
                slots.push(at);
            }
        }
    }
    let mapped: Vec<(f64, f64)> = ts.iter().map(|&t: &f64| map.x(t)).collect();
    let xs: Vec<f64> = mapped.iter().map(|p: &(f64, f64)| p.0).collect();
    let mut values: Vec<Vec<Complex64>> = if xs.is_empty() { Vec::new() } else { sampler.eval(&xs)? };
    // Components per value, from a new one or else from a known one
    let m: usize = match values.first() {
        Some(v) => v.len(),
        None => jobs.iter().flat_map(|job| job.known.iter().flatten()).next().map_or(0, Vec::len),
    };
    let work: usize = jobs.iter().map(|job: &Job| job.ts.len()).sum::<usize>().saturating_mul(m);
    let min: usize = match rule {
        Rule::Kronrod(_) => QUAD_VEC_PAR_MIN_ELEMS,
        Rule::Trapezoid => QUAD_VEC_TRAPEZOID_PAR_MIN_ELEMS,
    };
    let par: bool = work >= min;
    let scale = |(v, &(_, jac)): (&mut Vec<Complex64>, &(f64, f64))| {
        if jac != 1.0 {
            for z in v.iter_mut() {
                z.re *= jac;
                z.im *= jac;
            }
        }
    };
    let build = |values: &[Vec<Complex64>], (job, start): (Job, usize)| -> Piece {
        let mut next = slots[start..].iter();
        let g: Vec<&[Complex64]> = job.known.iter()
            .map(|known: &Option<Vec<Complex64>>| match known {
                Some(v) => v.as_slice(),
                None => values[*next.next().expect("a slot per unknown node")].as_slice(),
            })
            .collect();
        let mut p: Piece = piece(rule, norm, job.lo, job.hi, &g, par);
        if matches!(rule, Rule::Trapezoid) {
            if job.keep {
                p.samples = Some(Packed::concat(&g));
            }
            p.nodes = job.ts;
        }
        p
    };
    let out: Vec<Piece> = if par {
        sampler.py.detach(|| in_pool(|| {
            values.par_iter_mut().zip(&mapped).for_each(scale);
            let values: &[Vec<Complex64>] = &values;
            jobs.into_par_iter().zip(starts).map(|js: (Job, usize)| build(values, js)).collect()
        }))
    } else {
        values.iter_mut().zip(&mapped).for_each(scale);
        let values: &[Vec<Complex64>] = &values;
        jobs.into_iter().zip(starts).map(|js: (Job, usize)| build(values, js)).collect()
    };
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
/// * `cache_size` — Memory, in bytes, for what the subintervals keep: the
///                  integral of each and, with the trapezoid rule, the values
///                  at its 17 nodes, which its halves reuse; 8 bytes per
///                  component of a real value, 16 of a complex one. Past it,
///                  node values are dropped first, then integrals, those of
///                  the subintervals with the smallest errors first. The
///                  result keeps every integral, but a dropped one is
///                  recomputed if its subinterval is bisected later: at the
///                  cost of one more application of a Gauss-Kronrod rule, or
///                  at none with the trapezoid rule, whose nodes are among
///                  those of the halves. That recomputation assumes `f`
///                  returns the same value for the same `x`; if it does not,
///                  the difference ends up in the result. Outside the
///                  budget: what a round samples (up to 63 values of `f`
///                  per subinterval it bisects, one subinterval per
///                  worker), a few running totals the size of one
///                  integral, and a few hundred bytes of bookkeeping per
///                  subinterval. `0` keeps none; `inf` keeps all (default:
///                  `1e8`).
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
///                  trapezoid rule, finite limits only, whose bisections
///                  sample 16 new points while `cache_size` keeps the
///                  parent's values, 33 otherwise); `None` picks `'gk21'`
///                  for finite limits and `'gk15'` otherwise (default:
///                  `None`).
/// * `full_output` — If `True`, also return a `QuadVecResult`. Its
///                   `integrals` array has a row for every final
///                   subinterval, dropped ones included (as `nan`), so it
///                   takes the memory that `cache_size` saves (default:
///                   `False`).
/// * `args` — Extra arguments passed to `f`, keyword only (default: `None`).
///
/// ## Returns
/// `(res, err)`: the integral, a `float`/`complex` or an array of the shape
/// `f` returns, and the norm of its error estimate. With `full_output`,
/// `(res, err, info)`, where `info` is a `QuadVecResult`; its `integrals`
/// hold `nan` for the subintervals whose integral was dropped to fit
/// `cache_size`, and its `neval` counts the recomputations. A run that stops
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
    if cache_size.is_nan() || cache_size < 0.0 {
        return Err(PMFError::value("cache_size must be a non-negative number of bytes."));
    }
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

    let outcome: PMFResult<Outcome> = run(&mut sampler, rule, norm, map, &edges, epsabs, epsrel, limit, batch, cache_size);
    if let Some(tp) = pool {
        tp.call_method0("terminate")?;
    }
    let (pieces, total, status): Outcome = outcome?;

    // Totals over the final pieces, dropped integrals included, as `run`
    // summed them afresh with compensation
    let m: usize = total.len();
    let total: Vec<Complex64> = total.into_iter()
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
    let nan: Complex64 = Complex64::new(f64::NAN, f64::NAN);
    for p in &order {
        bounds.push(map.end(p.lo));
        bounds.push(map.end(p.hi));
        match &p.integral {
            Some(v) => all.extend(v.slice(0..v.len()).into_iter().map(|z: Complex64| Complex64::new(sign * z.re, sign * z.im))),
            None => all.extend(std::iter::repeat_n(nan, m)),
        }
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

/// The final pieces, the compensated total of their integrals, and the status.
type Outcome = (Vec<Piece>, Vec<Complex64>, i32);

/// The live pieces with running totals of their integrals and errors.
///
/// What the live pieces keep (`cached`, in bytes) stays within `budget`.
/// `keep_samples` and `keep` order the pieces that hold node values and
/// integrals, smallest error first, as the next to give them up; node values
/// go first, so a piece that holds them always holds its integral too. A
/// dropped integral moves into `retired` and stays in `total`, until its
/// piece is bisected and the recomputed value is taken out of both
/// (`settle`). A `budget` of `usize::MAX` drops nothing, so neither heap is
/// then filled.
struct State {
    slots: Vec<Option<Piece>>,
    heap: BinaryHeap<Worst>,
    keep_samples: BinaryHeap<Reverse<Worst>>,
    keep: BinaryHeap<Reverse<Worst>>,
    budget: usize,
    cached: usize,
    retired: Compensated,
    total: Vec<Complex64>,
    err: f64,
    floor: f64,
    active: usize,
}

impl State {
    fn new(m: usize, budget: usize) -> Self {
        State {
            slots: Vec::new(), heap: BinaryHeap::new(), keep_samples: BinaryHeap::new(), keep: BinaryHeap::new(),
            budget, cached: 0, retired: Compensated::new(m), total: vec![Complex64::new(0.0, 0.0); m],
            err: 0.0, floor: 0.0, active: 0,
        }
    }

    /// Add a piece. One without its integral is one `pop_worst` took out
    /// before it was settled, whose integral is still in the totals.
    fn add(&mut self, p: Piece) {
        let idx: usize = self.slots.len();
        let track: bool = self.budget != usize::MAX;
        if let Some(v) = &p.integral {
            v.axpy_into(&mut self.total, 1.0);
            self.cached += v.bytes();
            if track {
                self.keep.push(Reverse(Worst(p.err, idx)));
            }
        }
        if let Some(s) = &p.samples {
            self.cached += s.bytes();
            if track {
                self.keep_samples.push(Reverse(Worst(p.err, idx)));
            }
        }
        self.err += p.err;
        self.floor += p.floor;
        self.heap.push(Worst(p.err, idx));
        self.slots.push(Some(p));
        self.active += 1;
        self.shed();
    }

    /// Drop node values, then integrals, smallest error first, until what is
    /// kept fits the budget. Node values go first: they only save
    /// evaluations, at 17 times the memory of an integral. With the trapezoid
    /// rule a dropped integral is rebuilt at no cost, but the other order
    /// saves few evaluations (a few percent, on a budget too tight to keep
    /// most node values) and leaves every integral of `full_output` `nan`
    /// whenever the budget falls short of everything. An integral that
    /// is not finite is kept: the run stops on it at the next check, and,
    /// dropped and then recomputed, it would leave `inf - inf` in `retired`.
    fn shed(&mut self) {
        while self.cached > self.budget {
            let (Reverse(Worst(_, idx)), integral): (Reverse<Worst>, bool) = match self.keep_samples.pop() {
                Some(e) => (e, false),
                None => match self.keep.pop() {
                    Some(e) => (e, true),
                    None => break,
                },
            };
            // Entries of pieces already taken out are stale: skip them
            let Some(p) = self.slots[idx].as_mut() else { continue };
            if !integral {
                if let Some(s) = p.samples.take() {
                    self.cached -= s.bytes();
                }
            } else if let Some(v) = p.integral.take() {
                if !v.is_finite() {
                    p.integral = Some(v);
                    continue;
                }
                v.add_into(&mut self.retired, 1.0);
                self.cached -= v.bytes();
            }
        }
    }

    /// Take out the piece with the largest error. If its integral was
    /// dropped, that stays in the totals until `settle`.
    fn pop_worst(&mut self) -> Option<Piece> {
        let Worst(_, idx) = self.heap.pop()?;
        let p: Piece = self.slots[idx].take().expect("live piece");
        if let Some(v) = &p.integral {
            v.axpy_into(&mut self.total, -1.0);
            self.cached -= v.bytes();
        }
        if let Some(s) = &p.samples {
            self.cached -= s.bytes();
        }
        self.err -= p.err;
        self.floor -= p.floor;
        self.active -= 1;
        Some(p)
    }

    /// Take a dropped integral, recomputed, out of the totals.
    fn settle(&mut self, v: &Packed) {
        v.axpy_into(&mut self.total, -1.0);
        v.add_into(&mut self.retired, -1.0);
    }

    /// `Σ` of the live integrals, the dropped ones included, with compensation.
    fn exact(&self) -> Vec<Complex64> {
        let mut acc: Compensated = self.retired.clone();
        for v in self.slots.iter().flatten().filter_map(|p: &Piece| p.integral.as_ref()) {
            v.add_into(&mut acc, 1.0);
        }
        acc.value()
    }

    /// Recompute the totals from the live pieces, dropping the rounding the
    /// running updates have accumulated.
    fn resync(&mut self) {
        self.total = self.exact();
        let (mut err, mut floor): (f64, f64) = (0.0, 0.0);
        for p in self.slots.iter().flatten() {
            err += p.err;
            floor += p.floor;
        }
        self.err = err;
        self.floor = floor;
    }
}

/// The adaptive loop: the final pieces, their total and the status.
#[allow(clippy::too_many_arguments)]
fn run(
    sampler: &mut Sampler<'_>, rule: Rule, norm: Norm, map: Map, edges: &[f64],
    epsabs: f64, epsrel: f64, limit: usize, batch: usize, cache_size: f64,
) -> PMFResult<Outcome> {
    let spans: Vec<(f64, f64)> = edges.windows(2).map(|w: &[f64]| (w[0], w[1])).collect();
    let jobs: Vec<Job> = spans.iter().map(|&(lo, hi): &(f64, f64)| Job::new(rule, lo, hi)).collect();
    let first: Vec<Piece> = evaluate(sampler, rule, norm, map, jobs)?;
    let m: usize = first[0].integral.as_ref().map_or(0, Packed::len);
    // No more than `limit + batch` pieces are ever live at once (or the
    // initial ones, if more), and none keeps more than its integral and its
    // node values, at 16 bytes a component: a budget that covers that much
    // drops nothing
    let pieces: usize = spans.len().max(limit.saturating_add(batch));
    let each: usize = (1 + first[0].nodes.len()).saturating_mul(m).saturating_mul(std::mem::size_of::<Complex64>());
    let mut st: State = State::new(m, budget(cache_size, pieces.saturating_mul(each)));
    // Node values take at least 8 bytes a component at each node: a budget
    // short of that for one piece would drop them as soon as they were kept,
    // so they are not kept at all
    let hold: bool = st.budget >= (TRAPEZOID_PANELS + 1).saturating_mul(m).saturating_mul(std::mem::size_of::<f64>());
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
        // The halves of every parent, then every parent whose integral was
        // dropped, in one call to the sampler
        let mut jobs: Vec<Job> = parents.iter().flat_map(|p: &Piece| Job::halves(rule, p, hold)).collect();
        jobs.extend(parents.iter().filter(|p: &&Piece| p.integral.is_none()).map(|p: &Piece| Job::again(rule, p)));
        let mut halves: Vec<Piece> = evaluate(sampler, rule, norm, map, jobs)?;
        for redone in halves.split_off(2 * parents.len()) {
            st.settle(redone.integral.as_ref().expect("just computed"));
        }
        for c in halves {
            st.add(c);
        }
    };
    let total: Vec<Complex64> = st.exact();
    let pieces: Vec<Piece> = st.slots.into_iter().flatten().collect();
    Ok((pieces, total, status))
}
