//-----------------------------------------------------------------------------#
// ---- CRATES (PYTHON)
//-----------------------------------------------------------------------------#
use pyo3::prelude::*;
use crate::pyerr::{PMFError, PMFResult};

//-----------------------------------------------------------------------------#
// ---- CRATES (RUST)
//-----------------------------------------------------------------------------#
use rayon::prelude::*;
use std::ops::{Add, Sub};
use crate::constants::INTEGRATE_PAR_MIN_ELEMS;
use crate::integrate::arrays::{read, write, Data, NdArray};
use crate::integrate::rules;
use crate::optimize::pycall::PyNumber;
use crate::optimize::rootfind::fmt_g;
use crate::utils::{in_pool, Complex64};

//-----------------------------------------------------------------------------#
// ---- INTEGRATION OF SAMPLED DATA
//-----------------------------------------------------------------------------#
// Every rule here reduces or accumulates along one axis of an N-dimensional
// array, independently for each "line" along that axis. A line is addressed
// by the product of the axes before it (`outer`) and after it (`inner`):
// element `i` of line `(o, j)` sits at `(o·n + i)·inner + j` in C order. The
// sample points come from a constant spacing `dx`, a one-dimensional `x` shared
// by every line, or an `x` of the same shape as `y`. Large arrays are split
// across the crate pool by line, with the GIL released.

// RUST
//-----------------------------------------------------------------------------#
/// A sample value: real or complex.
pub trait Sample: PyNumber + Add<Output = Self> + Sub<Output = Self> + Send + Sync + 'static {
    const ZERO: Self;
    fn scale(self, k: f64) -> Self;
    /// Whether every component is finite.
    fn finite(self) -> bool;
    /// Six significant digits, for `romb`'s table.
    fn show(self) -> String;
}

impl Sample for f64 {
    const ZERO: f64 = 0.0;
    fn scale(self, k: f64) -> f64 {
        self * k
    }
    fn show(self) -> String {
        fmt_g(self)
    }
    fn finite(self) -> bool {
        self.is_finite()
    }
}

impl Sample for Complex64 {
    const ZERO: Complex64 = Complex64::new(0.0, 0.0);
    fn scale(self, k: f64) -> Complex64 {
        Complex64::new(self.re * k, self.im * k)
    }
    fn show(self) -> String {
        let sign: char = if self.im.is_sign_negative() { '-' } else { '+' };
        format!("({}{sign}{}j)", fmt_g(self.re), fmt_g(self.im.abs()))
    }
    fn finite(self) -> bool {
        self.re.is_finite() && self.im.is_finite()
    }
}

/// Where the sample points come from.
#[derive(Debug, Clone)]
enum Spacing {
    /// Evenly spaced `dx` apart.
    Uniform(f64),
    /// One `x` of length `n`, shared by every line.
    Shared(Vec<f64>),
    /// An `x` of the same shape as `y`.
    Full(Vec<f64>),
}

/// The layout of the lines along `axis`.
#[derive(Debug, Clone, Copy)]
struct Lines {
    outer: usize,
    n: usize,
    inner: usize,
}

impl Lines {
    fn count(self) -> usize {
        self.outer * self.inner
    }

    /// Index in the flat array of element `i` of line `l`.
    fn at(self, l: usize, i: usize) -> usize {
        let (o, j): (usize, usize) = (l / self.inner, l % self.inner);
        (o * self.n + i) * self.inner + j
    }
}

/// One line: its samples and their positions. Element `i` sits at
/// `base + i·stride` in the flat arrays, worked out once per line rather than
/// with a division and a remainder on every access.
struct Line<'a, T> {
    y: &'a [T],
    x: &'a Spacing,
    l: usize,
    n: usize,
    base: usize,
    stride: usize,
}

impl<'a, T: Sample> Line<'a, T> {
    fn new(y: &'a [T], x: &'a Spacing, lines: Lines, l: usize) -> Self {
        Self { y, x, l, n: lines.n, base: lines.at(l, 0), stride: lines.inner }
    }

    fn len(&self) -> usize {
        self.n
    }

    fn y(&self, i: usize) -> T {
        self.y[self.base + i * self.stride]
    }

    fn x(&self, i: usize) -> f64 {
        match self.x {
            Spacing::Uniform(dx) => i as f64 * dx,
            Spacing::Shared(x) => x[i],
            Spacing::Full(x) => x[self.base + i * self.stride],
        }
    }

    /// The step from sample `i` to sample `i + 1`.
    fn h(&self, i: usize) -> f64 {
        match self.x {
            Spacing::Uniform(dx) => *dx,
            _ => self.x(i + 1) - self.x(i),
        }
    }

    fn uniform(&self) -> Option<f64> {
        match self.x {
            Spacing::Uniform(dx) => Some(*dx),
            _ => None,
        }
    }
}

/// `axis` as an index into a shape of `ndim` axes.
fn resolve_axis(axis: i64, ndim: usize) -> PMFResult<usize> {
    let nd: i64 = ndim as i64;
    if axis < -nd || axis >= nd {
        return Err(PMFError::value(format!("axis {axis} is out of bounds for an array of dimension {ndim}.")));
    }
    Ok(if axis < 0 { (axis + nd) as usize } else { axis as usize })
}

/// `y` read as an array with at least one axis, its line layout along `axis`,
/// and the sample positions.
fn prepare(
    py: Python<'_>, y: &Bound<'_, PyAny>, x: Option<&Bound<'_, PyAny>>, dx: f64, axis: i64,
) -> PMFResult<(NdArray, usize, Lines, Spacing)> {
    let arr: NdArray = read(py, y, "y")?;
    if arr.shape.is_empty() {
        return Err(PMFError::value("y must be an array with at least one axis."));
    }
    let ax: usize = resolve_axis(axis, arr.shape.len())?;
    let lines: Lines = Lines {
        outer: arr.shape[..ax].iter().product(),
        n: arr.shape[ax],
        inner: arr.shape[ax + 1..].iter().product(),
    };
    let spacing: Spacing = match x {
        Some(x) if !x.is_none() => {
            let xa: NdArray = read(py, x, "x")?;
            let Data::Real(xv) = xa.data else {
                return Err(PMFError::type_error("x must hold real numbers."));
            };
            if xa.shape.len() == 1 && xa.shape[0] == lines.n {
                Spacing::Shared(xv)
            } else if xa.shape == arr.shape {
                Spacing::Full(xv)
            } else {
                return Err(PMFError::value(format!(
                    "x must have shape ({},), the length of y along axis, or the shape of y, {:?}; got {:?}.",
                    lines.n, arr.shape, xa.shape
                )));
            }
        }
        _ => Spacing::Uniform(dx),
    };
    Ok((arr, ax, lines, spacing))
}

/// `per_line` applied to every line, each producing `width` values; the
/// result is laid out like the input with the axis replaced by `width`.
fn map_lines<T, F>(py: Python<'_>, y: &[T], x: &Spacing, lines: Lines, width: usize, per_line: F) -> Vec<T>
where
    T: Sample,
    F: Fn(&Line<'_, T>, &mut [T]) + Sync,
{
    let count: usize = lines.count();
    let run_line = |l: usize, out: &mut [T]| per_line(&Line::new(y, x, lines, l), out);
    let mut by_line: Vec<T> = vec![T::ZERO; count * width];
    // A single long line goes to the pool too: the rules split it into blocks
    if y.len() >= INTEGRATE_PAR_MIN_ELEMS {
        py.detach(|| in_pool(|| {
            by_line.par_chunks_mut(width.max(1)).enumerate().for_each(|(l, out): (usize, &mut [T])| run_line(l, out));
        }));
    } else {
        for (l, out) in by_line.chunks_mut(width.max(1)).enumerate() {
            run_line(l, out);
        }
    }
    if lines.inner == 1 || width == 0 {
        return by_line;
    }
    // From line-major back to C order with the new axis length: output row
    // `r = o·width + i` holds element `i` of lines `o·inner .. (o + 1)·inner`,
    // read `width` apart in `by_line`; rows are independent, so large outputs
    // fill them on the pool
    let block: usize = width * lines.inner;
    let mut out: Vec<T> = vec![T::ZERO; count * width];
    let gather = |r: usize, dst: &mut [T]| {
        let src: &[T] = &by_line[(r / width) * block + r % width..];
        for (d, s) in dst.iter_mut().zip(src.iter().step_by(width)) {
            *d = *s;
        }
    };
    if out.len() >= INTEGRATE_PAR_MIN_ELEMS {
        py.detach(|| in_pool(|| {
            out.par_chunks_mut(lines.inner).enumerate().for_each(|(r, dst): (usize, &mut [T])| gather(r, dst));
        }));
    } else {
        for (r, dst) in out.chunks_mut(lines.inner).enumerate() {
            gather(r, dst);
        }
    }
    out
}

/// The shape of the result: the input's, with axis `ax` replaced by `width`,
/// or removed when `width` is `None`.
fn out_shape(shape: &[usize], ax: usize, width: Option<usize>) -> Vec<usize> {
    let mut s: Vec<usize> = shape.to_vec();
    match width {
        Some(w) => s[ax] = w,
        None => {
            s.remove(ax);
        }
    }
    s
}

/// Dispatch on the kind of `y`: run `$body` with `$v` bound to its values,
/// real or complex.
macro_rules! with_data {
    ($data:expr, $v:ident => $body:expr) => {
        match $data {
            Data::Real($v) => $body,
            Data::Complex($v) => $body,
        }
    };
}

/// A running sum that carries its rounding error alongside (Knuth's TwoSum,
/// componentwise for complex values): the total is good to a few ulps of the
/// terms whatever their number, where a plain loop drifts by up to `n·ε`.
/// Only `+` and `-` are used, and Rust never reassociates them, so the error
/// term survives optimisation.
#[derive(Clone, Copy)]
struct Sum<T> {
    s: T,
    c: T,
}

impl<T: Sample> Sum<T> {
    fn new() -> Self {
        Self { s: T::ZERO, c: T::ZERO }
    }

    #[inline]
    fn add(&mut self, x: T) {
        let t: T = self.s + x;
        let z: T = t - self.s;
        self.c = self.c + ((self.s - (t - z)) + (x - z));
        self.s = t;
    }

    /// The total; an infinite or NaN running sum is returned as it is, since
    /// its error term is then NaN.
    #[inline]
    fn value(self) -> T {
        if self.s.finite() { self.s + self.c } else { self.s }
    }

    /// Fold in another running sum, keeping both error terms.
    #[inline]
    fn merge(&mut self, other: Sum<T>) {
        self.add(other.s);
        self.c = self.c + other.c;
    }
}

/// Length of the blocks a long line is split into on the pool. Fixed, so the
/// partial sums - and so the result, to the last bit - do not depend on how
/// many threads ran them.
const LINE_BLOCK: usize = 1 << 14;

/// `term(i, s)` for `i = 0..n`, each adding its part to the running sum `s`.
/// A line of at least `INTEGRATE_PAR_MIN_ELEMS` terms is summed in fixed blocks
/// on the pool, and the block sums are merged in order.
fn line_sum<T, F>(n: usize, term: F) -> Sum<T>
where
    T: Sample,
    F: Fn(usize, &mut Sum<T>) + Sync,
{
    let block = |lo: usize, hi: usize| -> Sum<T> {
        let mut s: Sum<T> = Sum::new();
        for i in lo..hi {
            term(i, &mut s);
        }
        s
    };
    if n < INTEGRATE_PAR_MIN_ELEMS {
        return block(0, n);
    }
    let parts: Vec<Sum<T>> = (0..n.div_ceil(LINE_BLOCK)).into_par_iter()
        .map(|b: usize| block(b * LINE_BLOCK, ((b + 1) * LINE_BLOCK).min(n)))
        .collect();
    let mut total: Sum<T> = Sum::new();
    for p in parts {
        total.merge(p);
    }
    total
}

/// `out[i] = finish(Σ_{k ≤ i} term(k))`, the running sum compensated. A long
/// line takes three passes: the blocks' sums on the pool, a short serial pass
/// that turns them into each block's starting sum, and the entries on the pool.
fn line_scan<T, F, G>(out: &mut [T], term: F, finish: G)
where
    T: Sample,
    F: Fn(usize, &mut Sum<T>) + Sync,
    G: Fn(Sum<T>) -> T + Sync,
{
    let n: usize = out.len();
    let run = |mut s: Sum<T>, base: usize, dst: &mut [T]| {
        for (k, o) in dst.iter_mut().enumerate() {
            term(base + k, &mut s);
            *o = finish(s);
        }
    };
    if n < INTEGRATE_PAR_MIN_ELEMS {
        run(Sum::new(), 0, out);
        return;
    }
    let blocks: usize = n.div_ceil(LINE_BLOCK);
    let totals: Vec<Sum<T>> = (0..blocks).into_par_iter().map(|b: usize| {
        let mut s: Sum<T> = Sum::new();
        for i in b * LINE_BLOCK..((b + 1) * LINE_BLOCK).min(n) {
            term(i, &mut s);
        }
        s
    }).collect();
    let mut seeds: Vec<Sum<T>> = Vec::with_capacity(blocks);
    let mut acc: Sum<T> = Sum::new();
    for t in totals {
        seeds.push(acc);
        acc.merge(t);
    }
    out.par_chunks_mut(LINE_BLOCK).zip(seeds.into_par_iter()).enumerate()
        .for_each(|(b, (dst, seed)): (usize, (&mut [T], Sum<T>))| run(seed, b * LINE_BLOCK, dst));
}

// RULES ON ONE LINE
//-----------------------------------------------------------------------------#
fn trapezoid_line<T: Sample>(line: &Line<'_, T>) -> T {
    let n: usize = line.len();
    if n < 2 {
        return T::ZERO;
    }
    if let Some(dx) = line.uniform() {
        let mut s: Sum<T> = line_sum(n - 2, |i: usize, s: &mut Sum<T>| s.add(line.y(i + 1)));
        s.add(line.y(0).scale(0.5));
        s.add(line.y(n - 1).scale(0.5));
        return s.value().scale(dx);
    }
    line_sum(n - 1, |i: usize, s: &mut Sum<T>| s.add((line.y(i) + line.y(i + 1)).scale(0.5 * line.h(i)))).value()
}

fn cumulative_trapezoid_line<T: Sample>(line: &Line<'_, T>, out: &mut [T]) {
    if let Some(dx) = line.uniform() {
        // Halving is exact, so both halves of every term enter the sum
        // unrounded, and the spacing is applied once per entry: each entry is
        // the correctly rounded prefix sum, up to that final scaling
        line_scan(out, |i: usize, s: &mut Sum<T>| {
            s.add(line.y(i).scale(0.5));
            s.add(line.y(i + 1).scale(0.5));
        }, |s: Sum<T>| s.value().scale(dx));
        return;
    }
    line_scan(out, |i: usize, s: &mut Sum<T>| s.add((line.y(i) + line.y(i + 1)).scale(0.5 * line.h(i))), Sum::value);
}

/// The integrals over `[x_0, x_1]` and `[x_1, x_2]` of the parabola through
/// three points with steps `h0 = x_1 - x_0` and `h1 = x_2 - x_1`. With the
/// parabola written `y_1 + B u + C u²` around `x_1`, both follow directly.
fn parabola_halves<T: Sample>(h0: f64, h1: f64, y0: T, y1: T, y2: T) -> (T, T) {
    let d1: T = (y2 - y1).scale(1.0 / h1);
    let d0: T = (y0 - y1).scale(1.0 / h0);
    let c: T = (d1 + d0).scale(1.0 / (h0 + h1));
    let b: T = d1 - c.scale(h1);
    let first: T = y1.scale(h0) - b.scale(0.5 * h0 * h0) + c.scale(h0 * h0 * h0 / 3.0);
    let second: T = y1.scale(h1) + b.scale(0.5 * h1 * h1) + c.scale(h1 * h1 * h1 / 3.0);
    (first, second)
}

/// The two halves of a parabola on even spacing `h`: `h(5y0 + 8y1 - y2)/12`
/// and `h(-y0 + 8y1 + 5y2)/12`.
fn even_halves<T: Sample>(h: f64, y0: T, y1: T, y2: T) -> (T, T) {
    let k: f64 = h / 12.0;
    (
        (y0.scale(5.0) + y1.scale(8.0) - y2).scale(k),
        (y2.scale(5.0) + y1.scale(8.0) - y0).scale(k),
    )
}

fn halves<T: Sample>(line: &Line<'_, T>, i: usize) -> (T, T) {
    let (y0, y1, y2): (T, T, T) = (line.y(i), line.y(i + 1), line.y(i + 2));
    match line.uniform() {
        Some(h) => even_halves(h, y0, y1, y2),
        None => parabola_halves(line.h(i), line.h(i + 1), y0, y1, y2),
    }
}

fn simpson_line<T: Sample>(line: &Line<'_, T>) -> T {
    let n: usize = line.len();
    if n < 2 {
        return T::ZERO;
    }
    if n == 2 {
        return trapezoid_line(line);
    }
    // Simpson's rule over pairs of intervals up to the last odd count...
    let pairs_end: usize = if n % 2 == 1 { n - 1 } else { n - 2 };
    let uniform: Option<f64> = line.uniform();
    let mut s: Sum<T> = line_sum(pairs_end / 2, |p: usize, s: &mut Sum<T>| {
        let i: usize = 2 * p;
        match uniform {
            Some(h) => s.add((line.y(i) + line.y(i + 1).scale(4.0) + line.y(i + 2)).scale(h / 3.0)),
            None => {
                let (h0, h1): (T, T) = halves(line, i);
                s.add(h0);
                s.add(h1);
            }
        }
    });
    // ...and for an odd number of intervals, the last one from the parabola
    // through the last three points
    if n.is_multiple_of(2) {
        s.add(halves(line, n - 3).1);
    }
    s.value()
}

/// Add `5a + 8b - c` to `s` as its parts `4a`, `a`, `8b` and `-c`, each exact,
/// so the combination enters the sum without rounding.
fn add_half<T: Sample>(s: &mut Sum<T>, a: T, b: T, c: T) {
    s.add(a.scale(4.0));
    s.add(a);
    s.add(b.scale(8.0));
    s.add(T::ZERO - c);
}

fn cumulative_simpson_line<T: Sample>(line: &Line<'_, T>, out: &mut [T]) {
    let n: usize = line.len();
    if n < 2 {
        return;
    }
    if n == 2 {
        out[0] = (line.y(0) + line.y(1)).scale(0.5 * line.h(0));
        return;
    }
    let intervals: usize = n - 1;
    // Interval pairs share the parabola through their three points: interval
    // `i` is the second half of the parabola through samples `i - 1 ..= i + 1`
    // when it closes a pair, or is the odd one out at the end, and otherwise
    // the first half of the parabola through `i ..= i + 2`
    let second = |i: usize| -> bool { i % 2 == 1 || i + 1 == intervals };
    if let Some(h) = line.uniform() {
        // On even spacing the halves are h/12·(5y0 + 8y1 - y2) and its mirror:
        // their exact parts go into the sum, and h/12 is applied once per entry
        let k: f64 = h / 12.0;
        line_scan(out, |i: usize, s: &mut Sum<T>| {
            if second(i) {
                add_half(s, line.y(i + 1), line.y(i), line.y(i - 1));
            } else {
                add_half(s, line.y(i), line.y(i + 1), line.y(i + 2));
            }
        }, |s: Sum<T>| s.value().scale(k));
        return;
    }
    line_scan(out, |i: usize, s: &mut Sum<T>| {
        s.add(if second(i) { halves(line, i - 1).1 } else { halves(line, i).0 });
    }, Sum::value);
}

/// The Romberg table of one line with `2^k + 1` samples spaced `dx`, row by
/// row.
fn romberg_table<T: Sample>(line: &Line<'_, T>, dx: f64) -> Vec<Vec<T>> {
    let n: usize = line.len();
    let intervals: usize = n - 1;
    let k: usize = intervals.trailing_zeros() as usize;
    let mut h: f64 = intervals as f64 * dx;
    let mut table: Vec<Vec<T>> = Vec::with_capacity(k + 1);
    table.push(vec![(line.y(0) + line.y(n - 1)).scale(0.5 * h)]);
    let mut stride: usize = intervals;
    for i in 1..=k {
        // Refine the trapezoid estimate with the midpoints of the last level
        let half: usize = stride / 2;
        let mut mids: Sum<T> = Sum::new();
        let mut j: usize = half;
        while j < n {
            mids.add(line.y(j));
            j += stride;
        }
        h *= 0.5;
        let mut row: Vec<T> = Vec::with_capacity(i + 1);
        row.push(table[i - 1][0].scale(0.5) + mids.value().scale(h));
        let mut factor: f64 = 1.0;
        for m in 1..=i {
            factor *= 4.0;
            let prev: T = row[m - 1];
            row.push(prev + (prev - table[i - 1][m - 1]).scale(1.0 / (factor - 1.0)));
        }
        table.push(row);
        stride = half;
    }
    table
}

// PYTHON
//-----------------------------------------------------------------------------#
/// # Trapezoidal Rule [trapezoid]
/// Integrates sampled data along one axis with the composite trapezoidal rule.
///
/// ## Description
/// Each interval between neighbouring samples contributes
/// `(x_{i+1} - x_i)(y_i + y_{i+1})/2`. The rule is exact for data on a straight
/// line. Samples are taken `dx` apart unless `x` gives their positions.
///
/// ## Arguments
/// * `y` — The samples: an array of real or complex numbers.
/// * `x` — Sample positions: one array of the length of `y` along `axis`, or
///         an array of the shape of `y` (default: `None`, evenly spaced).
/// * `dx` — Spacing of the samples when `x` is `None` (default: `1.0`).
/// * `axis` — The axis to integrate along (default: `-1`).
///
/// ## Returns
/// The integral: a `float` (or `complex`) for one-dimensional `y`, otherwise
/// an array with `axis` removed. Fewer than two samples integrate to `0`.
///
/// ## Examples
/// ```
/// >>> from rustylab.integrate import trapezoid
///
/// >>> trapezoid([1, 2, 3])
/// 4.0
/// >>> trapezoid([1, 2, 3], x=[4, 6, 8])
/// 8.0
/// >>> trapezoid([1, 2, 3], dx=2)
/// 8.0
/// >>> trapezoid([[0, 1, 2], [3, 4, 5]], axis=0)
/// array([1.5, 2.5, 3.5])
/// ```
///
/// ## References
/// * [Trapezoidal rule](https://en.wikipedia.org/wiki/Trapezoidal_rule)
#[pyfunction(name = "trapezoid")]
#[pyo3(signature = (y, x = None, dx = 1.0, axis = -1))]
pub fn trapezoid_py<'py>(
    py: Python<'py>, y: Bound<'py, PyAny>, x: Option<Bound<'py, PyAny>>, dx: f64, axis: i64,
) -> PMFResult<Py<PyAny>> {
    let (arr, ax, lines, spacing): (NdArray, usize, Lines, Spacing) = prepare(py, &y, x.as_ref(), dx, axis)?;
    let shape: Vec<usize> = out_shape(&arr.shape, ax, None);
    let out: Bound<'py, PyAny> = with_data!(arr.data, v => {
        let r = map_lines(py, &v, &spacing, lines, 1, |line, out| out[0] = trapezoid_line(line));
        write(py, &r, &shape)?
    });
    Ok(out.unbind())
}

/// `initial` for `cumulative_trapezoid`: only `None` or zero.
fn trapezoid_initial(initial: Option<&Bound<'_, PyAny>>) -> PMFResult<bool> {
    match initial {
        None => Ok(false),
        Some(v) if v.is_none() => Ok(false),
        Some(v) => match v.extract::<f64>() {
            Ok(0.0) => Ok(true),
            _ => Err(PMFError::value("initial must be None or 0.")),
        },
    }
}

/// # Cumulative Trapezoidal Rule [cumulative_trapezoid]
/// Integrates sampled data cumulatively along one axis with the trapezoidal
/// rule.
///
/// ## Description
/// Entry `i` of the result is the trapezoidal integral from the first sample
/// to sample `i + 1`, so the result has one entry fewer than `y` along `axis`,
/// unless `initial = 0` puts a zero in front.
///
/// ## Arguments
/// * `y` — The samples: an array of real or complex numbers.
/// * `x` — Sample positions: one array of the length of `y` along `axis`, or
///         an array of the shape of `y` (default: `None`, evenly spaced).
/// * `dx` — Spacing of the samples when `x` is `None` (default: `1.0`).
/// * `axis` — The axis to integrate along (default: `-1`).
/// * `initial` — `0` to start the result with a zero, or `None` (default:
///               `None`).
///
/// ## Returns
/// An array of the shape of `y`, with `axis` one shorter (the same length
/// with `initial = 0`).
///
/// ## Examples
/// ```
/// >>> from rustylab.integrate import cumulative_trapezoid
///
/// >>> cumulative_trapezoid([1, 4, 9, 16, 25])
/// array([ 2.5,  9. , 21.5, 42. ])
/// >>> cumulative_trapezoid([1, 4, 9, 16, 25], initial=0)
/// array([ 0. ,  2.5,  9. , 21.5, 42. ])
/// ```
///
/// ## References
/// * [Trapezoidal rule](https://en.wikipedia.org/wiki/Trapezoidal_rule)
#[pyfunction(name = "cumulative_trapezoid")]
#[pyo3(signature = (y, x = None, dx = 1.0, axis = -1, initial = None))]
pub fn cumulative_trapezoid_py<'py>(
    py: Python<'py>, y: Bound<'py, PyAny>, x: Option<Bound<'py, PyAny>>, dx: f64, axis: i64,
    initial: Option<Bound<'py, PyAny>>,
) -> PMFResult<Py<PyAny>> {
    let lead: bool = trapezoid_initial(initial.as_ref())?;
    let (arr, ax, lines, spacing): (NdArray, usize, Lines, Spacing) = prepare(py, &y, x.as_ref(), dx, axis)?;
    let steps: usize = lines.n.saturating_sub(1);
    let width: usize = steps + lead as usize;
    let shape: Vec<usize> = out_shape(&arr.shape, ax, Some(width));
    let out: Bound<'py, PyAny> = with_data!(arr.data, v => {
        let r = map_lines(py, &v, &spacing, lines, width, |line, out| {
            // A leading entry, if any, stays at the zero the buffer starts with
            cumulative_trapezoid_line(line, &mut out[lead as usize..][..steps]);
        });
        write(py, &r, &shape)?
    });
    Ok(out.unbind())
}

/// # Simpson's Rule [simpson]
/// Integrates sampled data along one axis with the composite Simpson rule.
///
/// ## Description
/// Each pair of neighbouring intervals is integrated exactly for the parabola
/// through its three samples, which on even spacing is
/// `h(y_0 + 4y_1 + y_2)/3`. With an odd number of intervals (an even number of
/// samples) the last interval is integrated by the parabola through the last
/// three samples. The rule is exact for quadratics, and on evenly spaced data
/// with an even number of intervals, for cubics.
///
/// ## Arguments
/// * `y` — The samples: an array of real or complex numbers.
/// * `x` — Sample positions: one array of the length of `y` along `axis`, or
///         an array of the shape of `y` (default: `None`, evenly spaced).
/// * `dx` — Spacing of the samples when `x` is `None`; keyword only (default:
///          `1.0`).
/// * `axis` — The axis to integrate along; keyword only (default: `-1`).
///
/// ## Returns
/// The integral: a `float` (or `complex`) for one-dimensional `y`, otherwise
/// an array with `axis` removed. Two samples fall back to the trapezoidal
/// rule, and fewer integrate to `0`.
///
/// ## Examples
/// ```
/// >>> from rustylab.integrate import simpson
///
/// >>> simpson([0, 1, 4, 9, 16])
/// 21.333333333333332
/// >>> simpson([1, 4, 9, 16])
/// 21.0
/// >>> simpson([1, 4, 9], x=[0, 1, 3])
/// 15.75
/// ```
///
/// ## References
/// * [Simpson's rule](https://en.wikipedia.org/wiki/Simpson%27s_rule)
/// * [Simpson's 1/3 rule for irregularly spaced data](https://en.wikipedia.org/wiki/Simpson%27s_rule#Composite_Simpson's_rule_for_irregularly_spaced_data)
#[pyfunction(name = "simpson")]
#[pyo3(signature = (y, x = None, *, dx = 1.0, axis = -1))]
pub fn simpson_py<'py>(
    py: Python<'py>, y: Bound<'py, PyAny>, x: Option<Bound<'py, PyAny>>, dx: f64, axis: i64,
) -> PMFResult<Py<PyAny>> {
    let (arr, ax, lines, spacing): (NdArray, usize, Lines, Spacing) = prepare(py, &y, x.as_ref(), dx, axis)?;
    let shape: Vec<usize> = out_shape(&arr.shape, ax, None);
    let out: Bound<'py, PyAny> = with_data!(arr.data, v => {
        let r = map_lines(py, &v, &spacing, lines, 1, |line, out| out[0] = simpson_line(line));
        write(py, &r, &shape)?
    });
    Ok(out.unbind())
}

/// # Cumulative Simpson's Rule [cumulative_simpson]
/// Integrates sampled data cumulatively along one axis with Simpson's rule.
///
/// ## Description
/// Each interval is integrated by a parabola through three neighbouring
/// samples: intervals are taken in pairs, both halves of the parabola through
/// the pair's three samples, and with an odd number of intervals the last uses
/// the second half of the parabola through the last three samples. The
/// pieces are then summed cumulatively, so on evenly spaced data the entries
/// at the end of each pair are exact for cubics, and all are exact for
/// quadratics. Two samples fall back to the trapezoidal rule.
///
/// ## Arguments
/// * `y` — The samples: an array of real or complex numbers.
/// * `x` — Sample positions, keyword only: one array of the length of `y`
///         along `axis`, or an array of the shape of `y` (default: `None`,
///         evenly spaced).
/// * `dx` — Spacing of the samples when `x` is `None`; keyword only (default:
///          `1.0`).
/// * `axis` — The axis to integrate along; keyword only (default: `-1`).
/// * `initial` — A value to put in front of the result and add to every entry:
///               a number, or an array of the shape of `y` with length `1`
///               along `axis`; keyword only (default: `None`).
///
/// ## Returns
/// An array of the shape of `y`, with `axis` one shorter (the same length
/// with `initial`).
///
/// ## Examples
/// ```
/// >>> from rustylab.integrate import cumulative_simpson
///
/// >>> cumulative_simpson([0, 1, 4, 9, 16])
/// array([ 0.33333333,  2.66666667,  9.        , 21.33333333])
/// >>> cumulative_simpson([0, 1, 4], initial=1)
/// array([1.        , 1.33333333, 3.66666667])
/// ```
///
/// ## References
/// * [Simpson's rule](https://en.wikipedia.org/wiki/Simpson%27s_rule)
/// * [Cartwright, Simpson's Rule Cumulative Integration with MS Excel and Irregularly-spaced Data](https://web.archive.org/web/20231226232305/https://www.researchgate.net/publication/320508290_Simpson%27s_Rule_Cumulative_Integration_with_MS_Excel_and_Irregularly-spaced_Data)
#[pyfunction(name = "cumulative_simpson")]
#[pyo3(signature = (y, *, x = None, dx = 1.0, axis = -1, initial = None))]
pub fn cumulative_simpson_py<'py>(
    py: Python<'py>, y: Bound<'py, PyAny>, x: Option<Bound<'py, PyAny>>, dx: f64, axis: i64,
    initial: Option<Bound<'py, PyAny>>,
) -> PMFResult<Py<PyAny>> {
    let (arr, ax, lines, spacing): (NdArray, usize, Lines, Spacing) = prepare(py, &y, x.as_ref(), dx, axis)?;
    let initial: Option<NdArray> = match &initial {
        Some(v) if !v.is_none() => {
            let init: NdArray = read(py, v, "initial")?;
            let mut line_shape: Vec<usize> = arr.shape.clone();
            line_shape[ax] = 1;
            if !init.shape.is_empty() && init.shape != line_shape {
                return Err(PMFError::value(format!(
                    "initial must be a number or an array of shape {line_shape:?}, the shape of y \
                     with one point along axis; got {:?}.", init.shape
                )));
            }
            Some(init)
        }
        _ => None,
    };
    let lead: usize = initial.is_some() as usize;
    let steps: usize = lines.n.saturating_sub(1);
    let width: usize = steps + lead;
    let shape: Vec<usize> = out_shape(&arr.shape, ax, Some(width));
    // A complex `y` or `initial` makes the whole result complex
    let complex: bool = matches!(arr.data, Data::Complex(_))
        || matches!(initial.as_ref().map(|i: &NdArray| &i.data), Some(Data::Complex(_)));
    let start_of = |l: usize| -> Complex64 {
        match &initial {
            None => Complex64::new(0.0, 0.0),
            Some(init) => {
                let k: usize = if init.shape.is_empty() { 0 } else { l };
                match &init.data {
                    Data::Real(v) => Complex64::new(v[k], 0.0),
                    Data::Complex(v) => v[k],
                }
            }
        }
    };
    let out: Bound<'py, PyAny> = if complex {
        let v: Vec<Complex64> = arr.data.into_complex();
        let r = map_lines(py, &v, &spacing, lines, width, |line, out| {
            let (zero, rest) = out.split_at_mut(lead);
            cumulative_simpson_line(line, &mut rest[..steps]);
            let s: Complex64 = start_of(line.l);
            if lead == 1 {
                zero[0] = s;
                for o in rest.iter_mut() {
                    *o = *o + s;
                }
            }
        });
        write(py, &r, &shape)?
    } else {
        let Data::Real(v) = arr.data else { unreachable!("checked real") };
        let r = map_lines(py, &v, &spacing, lines, width, |line, out| {
            let (zero, rest) = out.split_at_mut(lead);
            cumulative_simpson_line(line, &mut rest[..steps]);
            let s: f64 = start_of(line.l).re;
            if lead == 1 {
                zero[0] = s;
                for o in rest.iter_mut() {
                    *o += s;
                }
            }
        });
        write(py, &r, &shape)?
    };
    Ok(out.unbind())
}

/// # Romberg Integration of Samples [romb]
/// Integrates `2^k + 1` evenly spaced samples by Romberg's method.
///
/// ## Description
/// The trapezoidal rule is applied with `1, 2, 4, ..., 2^k` intervals, using
/// every `2^{k-i}`-th sample, and Richardson extrapolation then removes the
/// error terms `h², h⁴, ...` one column at a time. The final entry is exact for
/// polynomials of degree up to `2k + 1`.
///
/// ## Arguments
/// * `y` — The samples, `2^k + 1` of them along `axis` for some `k >= 0`.
/// * `dx` — Spacing of the samples (default: `1.0`).
/// * `axis` — The axis to integrate along (default: `-1`).
/// * `show` — If `True`, print the extrapolation table of each line
///            (default: `False`).
///
/// ## Returns
/// The integral: a `float` (or `complex`) for one-dimensional `y`, otherwise
/// an array with `axis` removed. Raises `ValueError` unless the number of
/// samples is one more than a power of two.
///
/// ## Examples
/// ```
/// >>> import math
/// >>> from rustylab.integrate import romb
///
/// >>> romb([2.0, 4.0, 3.0])
/// 7.0
/// >>> y = [math.exp(i / 8) for i in range(9)]
/// >>> round(romb(y, dx=1/8), 9)
/// 1.718281829
/// >>> romb([1.0, 2.0, 3.0], show=True)
/// Romberg extrapolation table (row i uses 2**i intervals)
///         4
///         4         4
/// 4.0
/// ```
///
/// ## References
/// * [Romberg's method](https://en.wikipedia.org/wiki/Romberg%27s_method)
/// * [Richardson extrapolation](https://en.wikipedia.org/wiki/Richardson_extrapolation)
#[pyfunction(name = "romb")]
#[pyo3(signature = (y, dx = 1.0, axis = -1, show = false))]
pub fn romb_py<'py>(
    py: Python<'py>, y: Bound<'py, PyAny>, dx: f64, axis: i64, show: bool,
) -> PMFResult<Py<PyAny>> {
    let (arr, ax, lines, spacing): (NdArray, usize, Lines, Spacing) = prepare(py, &y, None, dx, axis)?;
    let intervals: usize = lines.n.saturating_sub(1);
    if intervals == 0 || !intervals.is_power_of_two() {
        return Err(PMFError::value("The number of samples must be one more than a power of two (2**k + 1)."));
    }
    let shape: Vec<usize> = out_shape(&arr.shape, ax, None);
    let print: Option<Bound<'py, PyAny>> = if show { Some(py.import("builtins")?.getattr("print")?) } else { None };
    let out: Bound<'py, PyAny> = with_data!(arr.data, v => {
        if let Some(print) = &print {
            for l in 0..lines.count() {
                let line = Line::new(&v, &spacing, lines, l);
                print.call1(("Romberg extrapolation table (row i uses 2**i intervals)",))?;
                for row in romberg_table(&line, dx) {
                    let cells: Vec<String> = row.iter().map(|t| format!("{:>9}", t.show())).collect();
                    print.call1((cells.join(" "),))?;
                }
            }
        }
        let r = map_lines(py, &v, &spacing, lines, 1, |line, out| {
            let table = romberg_table(line, dx);
            out[0] = *table.last().and_then(|row| row.last()).expect("non-empty table");
        });
        write(py, &r, &shape)?
    });
    Ok(out.unbind())
}

/// # Newton-Cotes Weights [newton_cotes]
/// Returns the weights and error coefficient of a closed Newton-Cotes rule.
///
/// ## Description
/// For `N + 1` samples `y_i` at positions `x_i` running from `x_0` to
/// `x_N = x_0 + N·Δx`, the rule is
/// `∫ f ≈ Δx · Σ an_i y_i`, the integral of the polynomial through the samples.
/// Its error is `B · Δx^(p+1) · f^(p)(ξ)` for some `ξ` in the range, where
/// `p = N + 1`, or `N + 2` for an evenly spaced rule with `N` even, which is
/// exact one degree further by symmetry.
///
/// ## Mathematical Definition
/// `an_i = ∫_0^N ℓ_i(x) dx` with `ℓ_i` the Lagrange basis polynomial of node
/// `i`, and `B = ∫_0^N (x^p - P(x)) dx / p!` with `P` the interpolant of `x^p`.
///
/// ## Arguments
/// * `rn` — The order `N` (a positive integer) for evenly spaced samples, or
///          the relative sample positions, starting at `0` and ending at `N`,
///          as an array of length `N + 1`.
/// * `equal` — If non-zero, treat the samples as evenly spaced whatever `rn`
///             holds (default: `0`).
///
/// ## Returns
/// `(an, B)`: the weights as an array of length `N + 1`, and the error
/// coefficient as a `float`.
///
/// ## Examples
/// ```
/// >>> from rustylab.integrate import newton_cotes
///
/// >>> an, B = newton_cotes(1)
/// >>> [float(w) for w in an], B
/// ([0.5, 0.5], -0.08333333333333333)
/// >>> an, B = newton_cotes(4)
/// >>> [float(w) for w in an]
/// [0.3111111111111111, 1.4222222222222223, 0.5333333333333333, 1.4222222222222223, 0.3111111111111111]
/// >>> B
/// -0.008465608465608466
/// >>> an, B = newton_cotes([0, 1, 1.5, 3])
/// >>> [round(float(w), 12) for w in an]
/// [0.5, 0.0, 2.0, 0.5]
/// ```
///
/// ## References
/// * [Newton–Cotes formulas](https://en.wikipedia.org/wiki/Newton%E2%80%93Cotes_formulas)
#[pyfunction(name = "newton_cotes")]
#[pyo3(signature = (rn, equal = 0))]
pub fn newton_cotes_py<'py>(py: Python<'py>, rn: Bound<'py, PyAny>, equal: i64) -> PMFResult<Py<PyAny>> {
    let (nodes, even): (Vec<f64>, bool) = if let Ok(n) = rn.extract::<i64>() {
        if n < 1 {
            return Err(PMFError::value("The order N must be a positive integer."));
        }
        ((0..=n).map(|i: i64| i as f64).collect(), true)
    } else {
        let arr: NdArray = read(py, &rn, "rn")?;
        let Data::Real(v) = arr.data else {
            return Err(PMFError::type_error("rn must hold real numbers."));
        };
        if arr.shape.len() != 1 || v.len() < 2 {
            return Err(PMFError::value("rn must be a positive integer or a one-dimensional array of at least two positions."));
        }
        let n: usize = v.len() - 1;
        if equal != 0 {
            ((0..=n).map(|i: usize| i as f64).collect(), true)
        } else {
            if v[0] != 0.0 || v[n] != n as f64 {
                return Err(PMFError::value("The sample positions must start at 0 and end at N."));
            }
            let even: bool = v.iter().enumerate().all(|(i, &x): (usize, &f64)| x == i as f64);
            (v, even)
        }
    };
    let (weights, b): (Vec<f64>, f64) = rules::newton_cotes(&nodes, even);
    let an: Bound<'py, PyAny> = write(py, &weights, &[weights.len()])?;
    Ok((an, b).into_pyobject(py)?.into_any().unbind())
}
