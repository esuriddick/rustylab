//-----------------------------------------------------------------------------#
// ---- CRATES (PYTHON)
//-----------------------------------------------------------------------------#
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyInt};
use crate::pyerr::{PMFError, PMFResult};

//-----------------------------------------------------------------------------#
// ---- CRATES (RUST)
//-----------------------------------------------------------------------------#
use rayon::prelude::*;
use std::f64::consts::LN_10;
use crate::constants::{
    NSUM_CHUNK, NSUM_DEFAULT_MAXTERMS, NSUM_MAXLEVEL, NSUM_MAX_MAXTERMS, NSUM_MINLEVEL, NSUM_PAR_MIN_POINTS,
};
use crate::integrate::arrays::write;
use crate::integrate::callback::{extra_args, Callback, ErrSlot};
use crate::integrate::results::NsumResult;
use crate::integrate::tanhsinh::{
    self, broadcast, evaluate, flags, ints, level_nodes, tolerance, Acc, Broadcast, Element, Node, Scaled,
};
use crate::optimize::pycall::NumPy;
use crate::utils::{in_pool, Complex64};

//-----------------------------------------------------------------------------#
// ---- SUMS OF SERIES
//-----------------------------------------------------------------------------#
// A sum `Σ f(a + k·h)` over the points `a, a + h, …` up to `b` is added term by
// term when it has at most `maxterms` terms. A longer one, or an infinite one,
// is split at a term `K`: the first `K` terms are added one by one, and the
// rest, the tail, comes from the Euler–Maclaurin formula, written with
// `x_k = a + k·h`, `g_k = f(x_k)` and the last term at `x_N`:
//
//   Σ_{k=K}^{N} g_k ≈ (1/h)·∫_{x_K}^{x_N} f + (g_K + g_N)/2
//                     + (D1_N - D1_K)/12 - (D3_N - D3_K)/720,
//
// where `D1_k = h·f'(x_k)` and `D3_k = h³·f'''(x_k)`, taken from the five terms
// nearest each end: central differences about `K`, backward ones from `N`. On
// an infinite range the terms at `N` are 0. What this leaves, `O(h⁵·f⁽⁵⁾)`, is
// less than the `h³·f'''/72` a three-point slope alone would leave at each end,
// and that is the error kept for it, read off the larger of the two third
// differences among the five terms, so that an accident of symmetry cannot pass
// for a small one.
//
// The integral comes from the tanh-sinh rule of `tanhsinh`. On an infinite
// range it is taken in `d`, with `x = x_K + L·d` and `L = 2h/|ln(g_{K-1}/g_{K+1})|`
// the length over which the terms fall by `e`: exact for a geometric tail, `x/p`
// for `x^-p`. On that scale a tail converges in a few levels; on a unit scale
// one far from 0, or slow to decay, needs many more, and can pass its test
// before it is right.
//
// `K` is the first of `2, 4, 8, …` at which the error of the end terms is within
// half the tolerance, judged against a scale of the sum read off the same
// terms: for a positive, decreasing `f`, the terms from `2^j` to `2^(j+1)` are
// each at least `g_{2^(j+1)}`, so `g_0 + Σ_j 2^j·g_{2^(j+1)}` is at most the
// sum. Those terms are found in one call to `f`, before any other. The other
// half of the tolerance goes to the integral.
//
// Values travel as `e^m·z` (`Scaled`), so `log=True` sums far beyond the range
// of `f64` work as plain ones do.

// RUST
//-----------------------------------------------------------------------------#
const ZERO: Scaled = Scaled { m: f64::NEG_INFINITY, z: Complex64::new(0.0, 0.0) };

/// Status codes, as reported in `status`.
pub mod status {
    pub const CONVERGED: i32 = 0;
    pub const INVALID: i32 = -1;
    pub const MAXLEVEL: i32 = -2;
    pub const NONFINITE: i32 = -3;
    pub const TOLERANCE: i32 = -4;
    pub const RUNNING: i32 = 1;
}

fn cscale(z: Complex64, k: f64) -> Complex64 {
    Complex64::new(z.re * k, z.im * k)
}

/// `log10(10^x + 10^y)`, for magnitudes kept as `log10`.
fn log10_add(x: f64, y: f64) -> f64 {
    let (hi, lo): (f64, f64) = if x >= y { (x, y) } else { (y, x) };
    if lo == f64::NEG_INFINITY {
        return hi;
    }
    hi + (1.0 + 10f64.powf(lo - hi)).log10()
}

/// A value of `f` as `e^m·z`: from the value itself, or with `log` from its
/// natural logarithm.
fn scaled(v: Complex64, log: bool) -> Scaled {
    if log {
        if v.re == f64::NEG_INFINITY {
            return ZERO;
        }
        // A real logarithm, the usual case, needs no trigonometry
        let z: Complex64 = if v.im == 0.0 {
            Complex64::new(1.0, 0.0)
        } else {
            let (s, c): (f64, f64) = v.im.sin_cos();
            Complex64::new(c, s)
        };
        Scaled { m: v.re, z }
    } else if v.re == 0.0 && v.im == 0.0 {
        ZERO
    } else {
        Scaled { m: 0.0, z: v }
    }
}

/// Whether a value of `f` can be summed: finite, or with `log` the logarithm
/// of a finite value.
fn usable(v: Complex64, log: bool) -> bool {
    if log {
        !(v.re.is_nan() || v.re == f64::INFINITY) && v.im.is_finite()
    } else {
        v.is_finite()
    }
}

fn times(s: Scaled, k: f64) -> Scaled {
    Scaled { m: s.m, z: cscale(s.z, k) }
}

fn plus(x: Scaled, y: Scaled) -> Scaled {
    x.minus(&times(y, -1.0))
}

/// `Σ c·s` over the pairs `(c, s)`.
fn comb(terms: &[(f64, Scaled)]) -> Scaled {
    terms.iter().fold(ZERO, |acc: Scaled, &(c, s): &(f64, Scaled)| plus(acc, times(s, c)))
}

/// Add `s` to a running sum; zero adds nothing.
fn push(acc: &mut Acc, s: Scaled) {
    if s.m != f64::NEG_INFINITY {
        acc.add(s.m, s.z);
    }
}

/// Add one value of `f` to a running sum and to the sum of magnitudes;
/// `false` for one that cannot be summed.
fn add_term(acc: &mut Acc, mag: &mut Acc, v: Complex64, log: bool) -> bool {
    if !usable(v, log) {
        return false;
    }
    if log {
        if v.re != f64::NEG_INFINITY {
            let s: Scaled = scaled(v, true);
            acc.add(s.m, s.z);
            mag.add(s.m, Complex64::new(1.0, 0.0));
        }
    } else if v.re != 0.0 || v.im != 0.0 {
        acc.add_linear(v);
        // `|v|` without a `hypot` for a real term, as nearly all are
        mag.add_linear(Complex64::new(if v.im == 0.0 { v.re.abs() } else { v.norm() }, 0.0));
    }
    true
}

/// The switch points tried, `K = 2, 4, 8, …` up to `kmax`, and the indices of
/// the terms they need, each `K` with two neighbours on either side, in
/// increasing order.
fn switches(kmax: usize) -> (Vec<usize>, Vec<usize>) {
    let mut ks: Vec<usize> = Vec::new();
    let mut k: usize = 2;
    while k <= kmax {
        ks.push(k);
        k *= 2;
    }
    let mut idx: Vec<usize> = ks.iter().flat_map(|&k: &usize| k - 2..=k + 2).collect();
    idx.sort_unstable();
    idx.dedup();
    (ks, idx)
}

/// One sum's share of a round: its points (the head terms first, in the
/// first round), and for each node of its tail the node's `t` and weight
/// factors `(w1, w2)`, with the number placed at each level.
struct Round {
    xs: Vec<f64>,
    plan: Vec<(f64, f64, f64)>,
    per_level: Vec<usize>,
}

/// The state of one sum.
struct Series {
    /// The first term's point, and the step between points.
    a: f64,
    h: f64,
    /// Number of terms (`∞` for an infinite sum), and the last term's point.
    n: f64,
    last: f64,
    /// Every term is added one by one: there are at most `maxterms`.
    direct: bool,
    /// Terms added one by one, from the first; all of them for a direct sum.
    head: usize,
    /// Their sum, and the sum of their magnitudes.
    acc: Acc,
    mag: Acc,
    /// `(1/h)·∫ f` over the tail, from the first term not in `head` to the last.
    tail: Option<Element>,
    /// The tail's variable `d` lands at `x = x0 + len·d`: `(0, 1)` on a finite
    /// range, and on an infinite one `x_K` and the tail's length scale.
    tail_x: (f64, f64),
    /// The Euler–Maclaurin end terms of the tail, and `log10` of the error they leave.
    ends: Scaled,
    ends_err: f64,
    /// `log10` of the absolute tolerance of the integral of the tail.
    lat: f64,
    nfev: usize,
    status: i32,
    sum: Scaled,
    /// `log10` of the error estimate.
    log10_err: f64,
}

impl Series {
    fn new(a: f64, b: f64, h: f64, maxterms: usize) -> Series {
        let mut s: Series = Series {
            a, h, n: 0.0, last: b, direct: true, head: 0, acc: Acc::new(), mag: Acc::new(), tail: None,
            tail_x: (0.0, 1.0), ends: ZERO, ends_err: f64::NEG_INFINITY, lat: f64::NEG_INFINITY, nfev: 0,
            status: status::RUNNING, sum: ZERO, log10_err: f64::NAN,
        };
        if !(a.is_finite() && h.is_finite() && h > 0.0 && b >= a) {
            s.status = status::INVALID;
            return s;
        }
        if b == f64::INFINITY {
            s.n = f64::INFINITY;
        } else {
            // A quotient within rounding of an integer is that integer: `b` is then meant as a term
            let q: f64 = (b - a) / h;
            let r: f64 = q.round();
            let q: f64 = if (q - r).abs() <= 4.0 * f64::EPSILON * r.max(1.0) { r } else { q.floor() };
            s.n = q + 1.0;
            s.last = if q.is_finite() { q.mul_add(h, a) } else { b };
        }
        s.direct = s.n <= maxterms as f64;
        s
    }

    fn running(&self) -> bool {
        self.status == status::RUNNING
    }

    /// The point of term `k`, rounded once.
    fn at(&self, k: f64) -> f64 {
        k.mul_add(self.h, self.a)
    }

    /// The point `j` terms before the last.
    fn before_last(&self, j: usize) -> f64 {
        if self.n.is_finite() { self.at(self.n - 1.0 - j as f64) } else { (-(j as f64)).mul_add(self.h, self.last) }
    }

    /// The points the first call evaluates: every term of a direct sum, the
    /// terms that choose the switch point of any other.
    fn first_points(&self, idx: &[usize], xs: &mut Vec<f64>) {
        if self.direct {
            xs.extend((0..self.n as usize).map(|k: usize| self.at(k as f64)));
        } else {
            xs.extend(idx.iter().map(|&k: &usize| self.at(k as f64)));
            if self.last.is_finite() {
                xs.extend((0..5).map(|j: usize| self.before_last(j)));
            }
        }
    }

    /// Add terms to `head`'s sum, in fixed chunks of `NSUM_CHUNK`, each a
    /// compensated sum of its own, then the chunks' sums in order: the same
    /// result on the pool (`par`) as off it. A non-finite term ends the sum.
    fn add_terms(&mut self, values: &[Complex64], log: bool, par: bool) -> bool {
        let chunk = |c: &[Complex64]| -> Option<(Acc, Acc)> {
            let (mut acc, mut mag): (Acc, Acc) = (Acc::new(), Acc::new());
            let ok: bool = c.iter().all(|&v: &Complex64| add_term(&mut acc, &mut mag, v, log));
            ok.then_some((acc, mag))
        };
        let parts: Option<Vec<(Acc, Acc)>> = if par && values.len() > NSUM_CHUNK {
            in_pool(|| values.par_chunks(NSUM_CHUNK).map(chunk).collect())
        } else {
            values.chunks(NSUM_CHUNK).map(chunk).collect()
        };
        let Some(parts) = parts else {
            self.status = status::NONFINITE;
            return false;
        };
        for (acc, mag) in &parts {
            self.acc.absorb(acc);
            self.mag.absorb(mag);
        }
        true
    }

    /// `log10` of the rounding error of the terms added one by one.
    fn head_err(&self) -> f64 {
        f64::EPSILON.log10() + self.mag.value(0).log10_abs()
    }

    /// Close a direct sum, every term of which is in `values`.
    fn sum_direct(&mut self, values: &[Complex64], log: bool, par: bool) {
        if !self.add_terms(values, log, par) {
            return;
        }
        self.sum = self.acc.value(0);
        self.log10_err = self.head_err();
        self.status = status::CONVERGED;
    }

    /// Choose the switch point from the terms in `values`, laid out as
    /// `first_points` asked, and set up the tail. `lat` and `lrt` are the
    /// tolerances as `log10`.
    fn plan_tail(&mut self, values: &[Complex64], ks: &[usize], idx: &[usize], log: bool, lat: f64, lrt: f64) {
        if values.iter().any(|&v: &Complex64| !usable(v, log)) {
            self.status = status::NONFINITE;
            return;
        }
        let g = |k: usize| -> Scaled { scaled(values[idx.binary_search(&k).expect("a probed term")], log) };
        // The last term, `h·f'` and `h³·f'''` there from the five last terms, and
        // `log10` of the larger third difference among them
        let (g_end, d1_end, d3_end, t3_end): (Scaled, Scaled, Scaled, f64) = if self.last.is_finite() {
            let e: Vec<Scaled> = values[idx.len()..].iter().map(|&v: &Complex64| scaled(v, log)).collect();
            let d1: Scaled = times(comb(&[(25.0, e[0]), (-48.0, e[1]), (36.0, e[2]), (-16.0, e[3]), (3.0, e[4])]), 1.0 / 12.0);
            let d3: Scaled = times(comb(&[(5.0, e[0]), (-18.0, e[1]), (24.0, e[2]), (-14.0, e[3]), (3.0, e[4])]), 0.5);
            let t3: f64 = comb(&[(1.0, e[0]), (-3.0, e[1]), (3.0, e[2]), (-1.0, e[3])]).log10_abs()
                .max(comb(&[(1.0, e[1]), (-3.0, e[2]), (3.0, e[3]), (-1.0, e[4])]).log10_abs());
            (e[0], d1, d3, t3)
        } else {
            (ZERO, ZERO, ZERO, f64::NEG_INFINITY)
        };
        let mut scale: Acc = Acc::new();
        push(&mut scale, g(0));
        for &k in ks {
            push(&mut scale, times(g(k), (k / 2) as f64));
        }
        let budget: f64 = lat.max(lrt + scale.value(0).log10_abs()) + 0.5f64.log10();
        // The error the end terms leave at `K`: `h³·f'''/72` at each end, the larger
        // third difference about `g_K` standing for `h³·f'''`
        let lg72: f64 = 72f64.log10();
        let err = |k: usize| -> f64 {
            let t3: f64 = comb(&[(1.0, g(k + 1)), (-3.0, g(k)), (3.0, g(k - 1)), (-1.0, g(k - 2))]).log10_abs()
                .max(comb(&[(1.0, g(k + 2)), (-3.0, g(k + 1)), (3.0, g(k)), (-1.0, g(k - 1))]).log10_abs());
            log10_add(t3, t3_end) - lg72
        };
        let k: usize = ks.iter().copied().find(|&k: &usize| err(k) <= budget).unwrap_or(ks[ks.len() - 1]);
        let d1_k: Scaled = times(comb(&[(1.0, g(k - 2)), (-8.0, g(k - 1)), (8.0, g(k + 1)), (-1.0, g(k + 2))]), 1.0 / 12.0);
        let d3_k: Scaled = times(comb(&[(-1.0, g(k - 2)), (2.0, g(k - 1)), (-2.0, g(k + 1)), (1.0, g(k + 2))]), 0.5);
        self.ends = comb(&[
            (0.5, g(k)),
            (0.5, g_end),
            (1.0 / 12.0, d1_end.minus(&d1_k)),
            (-1.0 / 720.0, d3_end.minus(&d3_k)),
        ]);
        self.ends_err = err(k);
        self.head = k;
        self.lat = budget;
        let x_k: f64 = self.at(k as f64);
        if self.last == f64::INFINITY {
            // The tail on its own length scale, over which its terms fall by `e`
            let fall: f64 = (g(k - 1).log10_abs() - g(k + 1).log10_abs()).abs() * LN_10;
            let len: f64 = 2.0 * self.h / fall;
            let len: f64 = if len.is_finite() && len > 0.0 { len } else { self.h };
            self.tail_x = (x_k, len);
            self.tail = Some(Element::new(0.0, f64::INFINITY, log));
        } else {
            self.tail_x = (0.0, 1.0);
            self.tail = Some(Element::new(x_k, self.last, log));
        }
    }

    /// This round's points: the head terms (`opening`, the first round, only),
    /// then the tail's nodes, level by level.
    fn place(&self, levels: &[Vec<Node>], opening: bool) -> Round {
        let e: &Element = self.tail.as_ref().expect("a sum with a tail");
        let (x0, len): (f64, f64) = self.tail_x;
        let head: usize = if opening { self.head } else { 0 };
        let nodes: usize = levels.iter().map(Vec::len).sum();
        let mut r: Round = Round {
            xs: Vec::with_capacity(head + nodes), plan: Vec::with_capacity(nodes), per_level: Vec::with_capacity(levels.len()),
        };
        r.xs.extend((0..head).map(|k: usize| self.at(k as f64)));
        for level in levels {
            let before: usize = r.plan.len();
            for n in level {
                if let Some((d, w1, w2)) = e.map.place(n) {
                    let x: f64 = len.mul_add(d, x0);
                    if x.is_finite() {
                        r.xs.push(x);
                        r.plan.push((n.t, w1, w2));
                    }
                }
            }
            r.per_level.push(r.plan.len() - before);
        }
        r
    }

    /// Sum one round: `head` holds the terms added one by one (first round
    /// only), `nodes` the values of `f` at `round.plan`, `round.per_level[i]`
    /// of them for level `first + i`.
    #[allow(clippy::too_many_arguments)]
    fn sum_round(
        &mut self, head: &[Complex64], nodes: &[Complex64], round: &Round, first: u32, log: bool, lat: f64,
        lrt: f64, par: bool,
    ) {
        if !self.add_terms(head, log, par) {
            return;
        }
        // The weights carry `len/h`: the tail's stretch, and the `1/h` of the formula
        let len: f64 = self.tail_x.1;
        let (lw0, w0): (f64, f64) = (len.ln() - self.h.ln(), len / self.h);
        let e: &mut Element = self.tail.as_mut().expect("a sum with a tail");
        let mut j: usize = 0;
        for (k, &count) in (first..).zip(&round.per_level) {
            for (&(t, w1, w2), &fx) in round.plan[j..j + count].iter().zip(&nodes[j..j + count]) {
                if log {
                    let mut lm: f64 = fx.re + w1.ln() + lw0;
                    if w2 != 1.0 {
                        lm += w2.ln();
                    }
                    e.add_log(t, lm, fx.im);
                } else {
                    e.add_linear(t, cscale(cscale(cscale(fx, w1), w2), w0));
                }
            }
            j += count;
            e.close_level(k, k >= NSUM_MINLEVEL, self.lat, lrt, NSUM_MAXLEVEL);
        }
        if !e.active() {
            self.finish_tail(lat, lrt);
        }
    }

    /// Put the head, the integral and the end terms together, once the
    /// integral has stopped.
    fn finish_tail(&mut self, lat: f64, lrt: f64) {
        let e: &Element = self.tail.as_ref().expect("a sum with a tail");
        if e.status == tanhsinh::status::NONFINITE {
            self.status = status::NONFINITE;
            return;
        }
        let mut total: Acc = Acc::new();
        push(&mut total, self.acc.value(0));
        // As `e^m·z`, never through its logarithm: the tail is never flipped
        push(&mut total, e.latest().expect("a level summed"));
        push(&mut total, self.ends);
        self.sum = total.value(0);
        let size: f64 = self.sum.log10_abs();
        self.log10_err = [self.head_err(), e.log10_err, self.ends_err, f64::EPSILON.log10() + size]
            .into_iter()
            .fold(f64::NEG_INFINITY, log10_add);
        self.status = if e.status == tanhsinh::status::MAXLEVEL {
            status::MAXLEVEL
        } else if self.log10_err <= lat.max(lrt + size) {
            status::CONVERGED
        } else {
            status::TOLERANCE
        };
    }

    /// The sum, as a value or (`log`) its logarithm; NaN without one.
    fn value(&self, log: bool) -> Complex64 {
        if matches!(self.status, status::INVALID | status::NONFINITE) {
            return Complex64::new(f64::NAN, if log { 0.0 } else { f64::NAN });
        }
        if log { self.sum.ln() } else { self.sum.linear() }
    }

    /// The error estimate, as a value or (`log`) its natural logarithm.
    fn error(&self, log: bool) -> f64 {
        if matches!(self.status, status::INVALID | status::NONFINITE) {
            return f64::NAN;
        }
        if log { self.log10_err * LN_10 } else { 10f64.powf(self.log10_err) }
    }
}

// PYTHON
//-----------------------------------------------------------------------------#
/// `tolerances` as `log10` of `atol` and `rtol`.
fn tolerances(t: Option<&Bound<'_, PyAny>>, log: bool) -> PMFResult<(f64, f64)> {
    let (mut atol, mut rtol): (Option<f64>, Option<f64>) = (None, None);
    if let Some(t) = t.filter(|t: &&Bound<'_, PyAny>| !t.is_none()) {
        let d = t.cast::<PyDict>().map_err(|_| PMFError::type_error("tolerances must be a dict."))?;
        let refuse = || -> PMFError { PMFError::value("tolerances may only hold the keys atol and rtol.") };
        for (k, v) in d.iter() {
            let key: String = k.extract().map_err(|_| refuse())?;
            let v: Option<f64> = if v.is_none() {
                None
            } else {
                Some(v.extract().map_err(|_| PMFError::type_error(format!("{key} must be a real number.")))?)
            };
            match key.as_str() {
                "atol" => atol = v,
                "rtol" => rtol = v,
                _ => return Err(refuse()),
            }
        }
    }
    Ok((
        tolerance(atol, f64::NEG_INFINITY, log, "atol")?,
        tolerance(rtol, 0.5 * f64::EPSILON.ln(), log, "rtol")?,
    ))
}

/// # Sum of a Series [nsum]
/// Computes finite and infinite sums of `f(a + k·step)`, elementwise.
///
/// ## Description
/// Sums `f(x)` over the points `x = a, a + step, a + 2·step, …` that do not
/// exceed `b`, which may be infinite.
///
/// A sum of at most `maxterms` terms is added term by term, with compensated
/// summation. A longer one adds its first `K` terms the same way and takes
/// the rest, the tail, from the Euler–Maclaurin formula: the integral of `f`
/// over the tail divided by `step`, plus half its first and last terms, plus
/// corrections in the first and third derivatives of `f` at both ends, read
/// off the five terms nearest each. The integral is computed by the tanh-sinh
/// rule of `tanhsinh`, on an infinite range on the length over which the
/// terms decay. `K` is the first of `2, 4, 8, …` (up to `maxterms - 2`) at
/// which the error those corrections leave is within half the tolerance, so
/// a quickly converging sum adds only a few terms one by one.
///
/// The tail is only right if `f` is smooth there, with terms that shrink
/// steadily in magnitude toward `b`, as for a positive, decreasing `f`. The
/// error those corrections leave is taken as `step³·|f'''|/72` at each end,
/// which overstates it for a smooth tail. An `f` that oscillates, or changes
/// sign, from term to term should be summed in pieces, or as a sum of at most
/// `maxterms` terms.
///
/// `a`, `b`, `step` and the numeric entries of `args` are broadcast against
/// each other, and one sum is computed per element of the result. `f` must be
/// elementwise: it is called with a 1-D array `x` holding the points of every
/// unfinished sum, and each numeric entry of `args` arrives as a 1-D array of
/// the same length, holding the value that goes with each point. Other entries
/// of `args` are passed unchanged. A scalar return counts as a constant. `f`
/// is called once for the direct sums and the terms that choose `K`, then once
/// per level of the integrals of the tails.
///
/// A sum stops as soon as `error ≤ max(atol, rtol·|sum|)`.
///
/// ## Arguments
/// * `f` — The terms, `f(x, *args)`, elementwise over `x`. With `log=True` it
///         returns their natural logarithms, which may be complex (a negative
///         term has imaginary part `π`).
/// * `a` — The first point; must be finite.
/// * `b` — The last point not to exceed; at least `a`, and may be `inf`.
/// * `step` — The distance between points; finite and positive (default: `1`).
/// * `args` — Extra arguments passed to `f` (default: `None`).
/// * `log` — Whether `f` returns, and the result holds, natural logarithms
///           (default: `False`).
/// * `maxterms` — The most terms added one by one, between `4` and `2^24`
///                (default: `2^20`).
/// * `tolerances` — A dict with the keys `atol` (absolute tolerance,
///                  default `0`) and `rtol` (relative tolerance, default
///                  `ε^0.5`, about `1.5e-8`), either optional, non-negative,
///                  or their logarithms with `log=True` (default: `None`).
///
/// ## Returns
/// An `NsumResult`, with fields of the broadcast shape (plain numbers when
/// every input is a scalar):
/// * `sum` — The estimate of the sum (its logarithm with `log`).
/// * `error` — The estimate of its error (its logarithm with `log`).
/// * `success` — `True` where `status` is `0`.
/// * `status` — `0` converged, `-1` invalid `a`, `b` or `step`, `-2` the
///              integral of the tail did not converge (the sum may diverge),
///              `-3` a non-finite value was met, `-4` the error estimate
///              exceeds the tolerances (try a larger `maxterms`).
/// * `nfev` — Number of points at which `f` was evaluated.
///
/// ## Examples
/// ```
/// >>> import numpy as np
/// >>> from rustylab.integrate import nsum
///
/// >>> res = nsum(lambda k: k**-2.0, 1, np.inf)
/// >>> res.success, bool(abs(res.sum - np.pi**2 / 6) <= res.error)
/// (True, True)
///
/// >>> nsum(lambda k: k, 1, 10).sum
/// 55.0
///
/// >>> res = nsum(lambda x: np.exp(-x), 0, np.inf, step=0.5)
/// >>> bool(abs(res.sum - 1 / (1 - np.exp(-0.5))) <= res.error)
/// True
///
/// >>> res = nsum(lambda k, p: k**-p, 1, np.inf, args=([2, 4],))
/// >>> np.round(res.sum, 12)
/// array([1.64493407, 1.08232323])
///
/// >>> # Terms exp(-k - 1000), far below the smallest float
/// >>> res = nsum(lambda k: -k - 1000, 0, np.inf, log=True)
/// >>> bool(round(res.sum + 1000, 8) == round(-np.log1p(-np.exp(-1)), 8))
/// True
/// ```
///
/// ## References
/// * [Euler–Maclaurin formula](https://en.wikipedia.org/wiki/Euler%E2%80%93Maclaurin_formula)
/// * [Integral test for convergence](https://en.wikipedia.org/wiki/Integral_test_for_convergence)
/// * Takahasi, H., & Mori, M. (1974). Double exponential formulas for numerical
///   integration. *Publications of RIMS, Kyoto University*, 9(3), 721–741.
#[pyfunction(name = "nsum")]
#[pyo3(signature = (f, a, b, *, step = None, args = None, log = false, maxterms = None, tolerances = None))]
#[allow(clippy::too_many_arguments)]
pub fn nsum_py<'py>(
    py: Python<'py>,
    f: Bound<'py, PyAny>,
    a: Bound<'py, PyAny>,
    b: Bound<'py, PyAny>,
    step: Option<Bound<'py, PyAny>>,
    args: Option<Bound<'py, PyAny>>,
    log: bool,
    maxterms: Option<i64>,
    tolerances: Option<Bound<'py, PyAny>>,
) -> PMFResult<NsumResult> {
    // ---- Options
    if !f.is_callable() {
        return Err(PMFError::type_error("f must be callable."));
    }
    let maxterms: i64 = maxterms.unwrap_or(NSUM_DEFAULT_MAXTERMS as i64);
    if !(4..=NSUM_MAX_MAXTERMS as i64).contains(&maxterms) {
        return Err(PMFError::value(format!("maxterms must be an integer between 4 and {NSUM_MAX_MAXTERMS}.")));
    }
    let maxterms: usize = maxterms as usize;
    let (lat, lrt): (f64, f64) = self::tolerances(tolerances.as_ref(), log)?;

    // ---- Points and extra arguments, broadcast together
    let step: Bound<'py, PyAny> = match step {
        Some(s) if !s.is_none() => s,
        _ => PyInt::new(py, 1).into_any(),
    };
    let given: Vec<Bound<'py, PyAny>> = extra_args(args.as_ref());
    let np: Option<NumPy<'py>> = NumPy::get(py);
    let Broadcast { reals, shape, extras } =
        broadcast(py, np.as_ref(), &[a, b, step], ("a, b and step", "a, b, step"), given)?;
    let mut series: Vec<Series> = (0..reals[0].len())
        .map(|i: usize| Series::new(reals[0][i], reals[1][i], reals[2][i], maxterms))
        .collect();
    let slot = ErrSlot::new();
    let cb: Callback<'py> = Callback::new(py, f, vec![], slot.clone());
    let mut complex: bool = false;

    // ---- First call: every term of the direct sums, and the terms that choose
    // where the others switch to their tail
    let (ks, idx): (Vec<usize>, Vec<usize>) = switches(maxterms - 2);
    let mut xs: Vec<f64> = Vec::new();
    let mut counts: Vec<usize> = vec![0; series.len()];
    for (s, count) in series.iter().zip(counts.iter_mut()) {
        if s.running() {
            let before: usize = xs.len();
            s.first_points(&idx, &mut xs);
            *count = xs.len() - before;
        }
    }
    let (values, cplx): (Vec<Complex64>, bool) = evaluate(py, &cb, &slot, xs, &counts, &extras)?;
    complex |= cplx;
    let par: bool = values.len() >= NSUM_PAR_MIN_POINTS;
    let mut jobs: Vec<(&mut Series, &[Complex64])> = Vec::with_capacity(series.len());
    let mut rest: &[Complex64] = &values;
    for (s, &count) in series.iter_mut().zip(&counts) {
        if s.running() {
            let (mine, tail): (&[Complex64], &[Complex64]) = rest.split_at(count);
            rest = tail;
            s.nfev += count;
            jobs.push((s, mine));
        }
    }
    // Each sum on its own: the same result on the pool as off it
    let open = |(s, mine): (&mut Series, &[Complex64])| {
        if s.direct {
            s.sum_direct(mine, log, par);
        } else {
            s.plan_tail(mine, &ks, &idx, log, lat, lrt);
        }
    };
    py.detach(|| if par { in_pool(|| jobs.into_par_iter().for_each(open)) } else { jobs.into_iter().for_each(open) });
    drop(values);

    // ---- Tails: the first round adds the head terms and sums levels
    // 0..=NSUM_MINLEVEL of each integral, each later round one more level
    let mut rule: Vec<Vec<Node>> = Vec::new();
    let mut first: u32 = 0;
    let mut last: u32 = NSUM_MINLEVEL;
    while series.iter().any(Series::running) {
        while rule.len() <= last as usize {
            let k: u32 = rule.len() as u32;
            rule.push(py.detach(|| level_nodes(k)));
        }
        let levels: &[Vec<Node>] = &rule[first as usize..=last as usize];
        let opening: bool = first == 0;
        let per_sum: usize = levels.iter().map(Vec::len).sum();
        let points: usize = series.iter()
            .filter(|s: &&Series| s.running())
            .map(|s: &Series| per_sum + if opening { s.head } else { 0 })
            .sum();
        let par: bool = points >= NSUM_PAR_MIN_POINTS;

        // Points of every unfinished sum, sum by sum
        let mut rounds: Vec<Option<Round>> = py.detach(|| {
            let one = |s: &Series| -> Option<Round> { s.running().then(|| s.place(levels, opening)) };
            if par { in_pool(|| series.par_iter().map(one).collect()) } else { series.iter().map(one).collect() }
        });
        let counts: Vec<usize> = rounds.iter()
            .map(|r: &Option<Round>| r.as_ref().map_or(0, |r: &Round| r.xs.len()))
            .collect();
        let mut xs: Vec<f64> = Vec::with_capacity(counts.iter().sum());
        for r in rounds.iter_mut().flatten() {
            xs.extend_from_slice(&std::mem::take(&mut r.xs));
        }

        // One call for all of them, then each sum on its own
        let (values, cplx): (Vec<Complex64>, bool) = evaluate(py, &cb, &slot, xs, &counts, &extras)?;
        complex |= cplx;
        let mut jobs: Vec<(&mut Series, &Round, &[Complex64])> = Vec::with_capacity(series.len());
        let mut rest: &[Complex64] = &values;
        for ((s, r), &count) in series.iter_mut().zip(&rounds).zip(&counts) {
            if let Some(r) = r {
                let (mine, tail): (&[Complex64], &[Complex64]) = rest.split_at(count);
                rest = tail;
                s.nfev += count;
                jobs.push((s, r, mine));
            }
        }
        let sum = |(s, r, mine): (&mut Series, &Round, &[Complex64])| {
            let (head, nodes): (&[Complex64], &[Complex64]) = mine.split_at(if opening { s.head } else { 0 });
            s.sum_round(head, nodes, r, first, log, lat, lrt, par);
        };
        py.detach(|| if par { in_pool(|| jobs.into_par_iter().for_each(sum)) } else { jobs.into_iter().for_each(sum) });
        first = last + 1;
        last = first;
    }

    // ---- The result
    let sums: Vec<Complex64> = series.iter().map(|s: &Series| s.value(log)).collect();
    let complex: bool = complex || sums.iter().any(|z: &Complex64| z.im != 0.0 && !z.im.is_nan());
    let sum: Bound<'py, PyAny> = if complex {
        write(py, &sums, &shape)?
    } else {
        write(py, &sums.iter().map(|z: &Complex64| z.re).collect::<Vec<f64>>(), &shape)?
    };
    let error: Vec<f64> = series.iter().map(|s: &Series| s.error(log)).collect();
    Ok(NsumResult {
        error: write(py, &error, &shape)?.unbind(),
        nfev: ints(py, np.as_ref(), series.iter().map(|s: &Series| s.nfev as i64).collect(), &shape)?.unbind(),
        status: ints(py, np.as_ref(), series.iter().map(|s: &Series| s.status as i64).collect(), &shape)?.unbind(),
        success: flags(py, np.as_ref(), series.iter().map(|s: &Series| s.status == status::CONVERGED).collect(), &shape)?
            .unbind(),
        sum: sum.unbind(),
    })
}
