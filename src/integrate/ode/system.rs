//-----------------------------------------------------------------------------#
// ---- CRATES (PYTHON)
//-----------------------------------------------------------------------------#
use pyo3::prelude::*;
use pyo3::types::{PyFloat, PyTuple};
use crate::pyerr::{PMFError, PMFResult};

//-----------------------------------------------------------------------------#
// ---- CRATES (RUST)
//-----------------------------------------------------------------------------#
use crate::integrate::arrays::{read, write, Data, NdArray};
use crate::integrate::ode::scalar::{Mat, Scalar};
use crate::integrate::ode::sparse::{Csc, JacMat};

//-----------------------------------------------------------------------------#
// ---- THE PROBLEM, AS THE SOLVERS SEE IT
//-----------------------------------------------------------------------------#
// The solvers call `f(t, y)`, and the implicit ones a Jacobian, through
// `System`. `Problem` holds the Python side - the callables, the extra
// arguments, the counters - in a form a `#[pyclass]` can keep between steps;
// `bind` turns it into a `System` for the length of one call into a solver.
// An exception a callback raises ends that call and reaches the caller as it
// was raised.

// RUST
//-----------------------------------------------------------------------------#
/// What a solver needs from the problem.
pub trait System<S: Scalar> {
    /// `f(t, y)`.
    fn rhs(&mut self, t: f64, y: &[S]) -> PMFResult<Vec<S>>;
    /// `f(t, y_j)` for each state `y_j`; one call when `f` is vectorized.
    fn rhs_cols(&mut self, t: f64, ys: &[Vec<S>]) -> PMFResult<Vec<Vec<S>>>;
    /// The Jacobian the caller gave as a function, at `(t, y)`: sparse when
    /// it returned a sparse matrix.
    fn jac(&mut self, t: f64, y: &[S]) -> PMFResult<JacMat<S>>;
    /// Count a Jacobian formed by finite differences.
    fn count_jac(&mut self);
}

/// The Python side of a problem, kept between steps.
pub struct Problem {
    pub fun: Py<PyAny>,
    pub args: Vec<Py<PyAny>>,
    pub vectorized: bool,
    pub n: usize,
    /// The Jacobian, when given as a function.
    pub jac: Option<Py<PyAny>>,
    pub nfev: usize,
    pub njev: usize,
}

impl Problem {
    pub fn bind<'a, 'py>(&'a mut self, py: Python<'py>) -> PySystem<'a, 'py> {
        let fun: Bound<'py, PyAny> = self.fun.bind(py).clone();
        let jac: Option<Bound<'py, PyAny>> = self.jac.as_ref().map(|j: &Py<PyAny>| j.bind(py).clone());
        let args: Vec<Bound<'py, PyAny>> = self.args.iter().map(|a: &Py<PyAny>| a.bind(py).clone()).collect();
        PySystem { py, fun, jac, args, p: self }
    }
}

/// A `Problem` bound to the GIL for one call into a solver.
pub struct PySystem<'a, 'py> {
    py: Python<'py>,
    fun: Bound<'py, PyAny>,
    jac: Option<Bound<'py, PyAny>>,
    args: Vec<Bound<'py, PyAny>>,
    p: &'a mut Problem,
}

impl<'py> PySystem<'_, 'py> {
    fn call(&self, f: &Bound<'py, PyAny>, t: f64, y: Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
        let mut items: Vec<Bound<'py, PyAny>> = Vec::with_capacity(2 + self.args.len());
        items.push(PyFloat::new(self.py, t).into_any());
        items.push(y);
        items.extend(self.args.iter().cloned());
        f.call1(PyTuple::new(self.py, items)?)
    }
}

/// `data` as `n`-vectors of `S`. A complex value for a real problem is an
/// error rather than a value silently cut to its real part.
pub fn take<S: Scalar>(data: Data, what: &str) -> PMFResult<Vec<S>> {
    match data {
        Data::Real(v) => Ok(v.into_iter().map(S::re).collect()),
        Data::Complex(v) if S::COMPLEX => Ok(v.into_iter().map(S::from_c).collect()),
        Data::Complex(_) => Err(PMFError::type_error(format!(
            "{what} is complex, but the problem is real; pass a complex `y0` to solve in the complex domain."
        ))),
    }
}

fn shape_text(shape: &[usize]) -> String {
    match shape {
        [] => "()".into(),
        [a] => format!("({a},)"),
        _ => format!("({})", shape.iter().map(usize::to_string).collect::<Vec<_>>().join(", ")),
    }
}

/// `f`'s return value for `k` states, as `k` columns. One state may come back
/// in any shape that holds `n` values (`(n,)`, `(n, 1)`, or a number when
/// `n = 1`); several must come back as `(n, k)`.
fn columns<S: Scalar>(out: NdArray, n: usize, k: usize) -> PMFResult<Vec<Vec<S>>> {
    let size: usize = out.shape.iter().product();
    let ok: bool = if k == 1 {
        size == n && out.shape.iter().filter(|&&d: &&usize| d != 1).count() <= 1
    } else {
        out.shape == [n, k]
    };
    if !ok {
        let want: String = if k == 1 { format!("({n},)") } else { format!("({n}, {k})") };
        return Err(PMFError::value(format!(
            "`fun` must return an array of shape {want}; it returned one of shape {}.", shape_text(&out.shape)
        )));
    }
    let flat: Vec<S> = take(out.data, "The value `fun` returns")?;
    if k == 1 {
        return Ok(vec![flat]);
    }
    Ok((0..k).map(|j: usize| (0..n).map(|i: usize| flat[i * k + j]).collect()).collect())
}

/// `out`, a value `fun` returned for `k` states, as `k` columns.
pub fn columns_py<S: Scalar>(py: Python<'_>, out: &Bound<'_, PyAny>, n: usize, k: usize) -> PMFResult<Vec<Vec<S>>> {
    columns(read(py, out, "The value `fun` returns")?, n, k)
}

impl<'py, S: Scalar> System<S> for PySystem<'_, 'py> {
    fn rhs(&mut self, t: f64, y: &[S]) -> PMFResult<Vec<S>> {
        let n: usize = self.p.n;
        let shape: Vec<usize> = if self.p.vectorized { vec![n, 1] } else { vec![n] };
        let arg: Bound<'py, PyAny> = write(self.py, y, &shape)?;
        self.p.nfev += 1;
        let out: Bound<'py, PyAny> = self.call(&self.fun, t, arg)?;
        let out: NdArray = read(self.py, &out, "The value `fun` returns")?;
        Ok(columns(out, n, 1)?.pop().expect("one column"))
    }

    fn rhs_cols(&mut self, t: f64, ys: &[Vec<S>]) -> PMFResult<Vec<Vec<S>>> {
        if !self.p.vectorized || ys.len() <= 1 {
            return ys.iter().map(|y: &Vec<S>| self.rhs(t, y)).collect();
        }
        let (n, k): (usize, usize) = (self.p.n, ys.len());
        let mut flat: Vec<S> = vec![S::ZERO; n * k];
        for (j, y) in ys.iter().enumerate() {
            for (i, &v) in y.iter().enumerate() {
                flat[i * k + j] = v;
            }
        }
        let arg: Bound<'py, PyAny> = write(self.py, &flat, &[n, k])?;
        self.p.nfev += 1;
        let out: Bound<'py, PyAny> = self.call(&self.fun, t, arg)?;
        columns(read(self.py, &out, "The value `fun` returns")?, n, k)
    }

    fn jac(&mut self, t: f64, y: &[S]) -> PMFResult<JacMat<S>> {
        let jac: Bound<'py, PyAny> = self.jac.clone().expect("a Jacobian function");
        let n: usize = self.p.n;
        let arg: Bound<'py, PyAny> = write(self.py, y, &[n])?;
        self.p.njev += 1;
        let out: Bound<'py, PyAny> = self.call(&jac, t, arg)?;
        jac_matrix(self.py, &out, n, "The value `jac` returns")
    }

    fn count_jac(&mut self) {
        self.p.njev += 1;
    }
}

/// An `n×n` matrix from an array-like, or from a sparse matrix (anything with
/// `toarray`, which is how it is read: the solvers factor dense matrices).
pub fn matrix<S: Scalar>(py: Python<'_>, obj: &Bound<'_, PyAny>, n: usize, what: &str) -> PMFResult<Mat<S>> {
    let obj: Bound<'_, PyAny> = if obj.hasattr("toarray")? { obj.call_method0("toarray")? } else { obj.clone() };
    let arr: NdArray = read(py, &obj, what)?;
    let ok: bool = arr.shape == [n, n] || (n == 1 && arr.shape.iter().product::<usize>() == 1);
    if !ok {
        return Err(PMFError::value(format!(
            "{what} must have shape ({n}, {n}); it has shape {}.", shape_text(&arr.shape)
        )));
    }
    Ok(Mat { n, data: take(arr.data, what)? })
}

/// Whether `obj` is a sparse matrix or array: anything with `tocoo`.
pub fn is_sparse(obj: &Bound<'_, PyAny>) -> PMFResult<bool> {
    Ok(obj.hasattr("tocoo")?)
}

/// An `n×n` Jacobian from an array-like, kept dense, or from a sparse matrix,
/// kept sparse: its coordinates are read through `tocoo`, and repeated
/// entries are summed. Stored zeros stay in the pattern.
pub fn jac_matrix<S: Scalar>(py: Python<'_>, obj: &Bound<'_, PyAny>, n: usize, what: &str) -> PMFResult<JacMat<S>> {
    if !is_sparse(obj)? {
        return Ok(JacMat::Dense(matrix(py, obj, n, what)?));
    }
    let (rows, cols, coo): (Vec<usize>, Vec<usize>, Bound<'_, PyAny>) = coordinates(py, obj, n, what)?;
    let vals: Vec<S> = coo_values(py, &coo, rows.len(), what)?;
    Ok(JacMat::Sparse(Csc::from_triplets(n, &rows, &cols, &vals)))
}

/// The stored values of a COO matrix, one per coordinate: a matrix with
/// fewer would leave entries out silently.
pub fn coo_values<S: Scalar>(py: Python<'_>, coo: &Bound<'_, PyAny>, count: usize, what: &str) -> PMFResult<Vec<S>> {
    let vals: Vec<S> = take(read(py, &coo.getattr("data")?, what)?.data, what)?;
    if vals.len() != count {
        return Err(PMFError::value(format!("{what} must have as many values as coordinates.")));
    }
    Ok(vals)
}

/// The stored coordinates of a sparse `n×n` matrix, and its COO form. Each
/// index must be a whole number in `[0, n)`: a negative or NaN one would
/// otherwise turn into row or column 0.
pub fn coordinates<'py>(
    py: Python<'py>, obj: &Bound<'py, PyAny>, n: usize, what: &str,
) -> PMFResult<(Vec<usize>, Vec<usize>, Bound<'py, PyAny>)> {
    let shape: Vec<usize> = obj.getattr("shape")?.extract()?;
    if shape != [n, n] {
        return Err(PMFError::value(format!(
            "{what} must have shape ({n}, {n}); it has shape {}.", shape_text(&shape)
        )));
    }
    let coo: Bound<'py, PyAny> = obj.call_method0("tocoo")?;
    let outside = || PMFError::value(format!("{what} has coordinates outside its shape ({n}, {n})."));
    let index = |name: &str| -> PMFResult<Vec<usize>> {
        let v: Vec<f64> = take(read(py, &coo.getattr(name)?, what)?.data, what)?;
        // A NaN is in no range, so it is refused too
        if v.iter().any(|&x: &f64| !(0.0..n as f64).contains(&x) || x.fract() != 0.0) {
            return Err(outside());
        }
        Ok(v.into_iter().map(|x: f64| x as usize).collect())
    };
    let (rows, cols): (Vec<usize>, Vec<usize>) = (index("row")?, index("col")?);
    if rows.len() != cols.len() {
        return Err(PMFError::value(format!("{what} must have as many rows as columns among its coordinates.")));
    }
    Ok((rows, cols, coo))
}

//-----------------------------------------------------------------------------#
// ---- FINITE-DIFFERENCE JACOBIANS
//-----------------------------------------------------------------------------#
// Forward differences, one column of `J` per change of one component of `y`,
// with the increment of each column adapted from call to call (after Salane,
// 1986, as in Shampine & Reichelt's `numjac`): it is `factor_j·max(|y_j|, t_j)`
// for a floor `t_j`, and `factor_j` grows when the difference it produced was
// lost in rounding and shrinks when the difference was so large that
// truncation error is likely to dominate. A column whose difference is pure
// rounding is redone at once with ten times the increment.
//
// The increment goes the way `f_j` points - the way the solution is moving -
// and is rounded to what `y_j + h_j` actually represents, so `J` is divided by
// the change `f` really saw.
//
// Columns that touch disjoint rows of `J` (by a given sparsity pattern or band)
// are perturbed together, one evaluation of `f` per group (Curtis, Powell &
// Reid, 1974); with a vectorized `f` all groups go in one call.

// RUST
//-----------------------------------------------------------------------------#
/// Differences below this fraction of `|f|` are rounding noise: redo the column.
const DIFF_REJECT: f64 = 2.0097183471152322e-14; // eps^0.875
/// Below this fraction of `|f|`, the next increment is ten times larger.
const DIFF_SMALL: f64 = 1.8189894035458565e-12; // eps^0.75
/// Above this fraction of `|f|`, the next increment is ten times smaller.
const DIFF_BIG: f64 = 1.220703125e-4; // eps^0.25
/// The initial `factor`, `sqrt(eps)`.
pub const FACTOR_START: f64 = 1.4901161193847656e-8;
/// The bounds on `factor`.
const FACTOR_MIN: f64 = 1e3 * f64::EPSILON;
const FACTOR_MAX: f64 = DIFF_BIG;

/// Which columns of the Jacobian may be nonzero in which rows, and which
/// columns can share an evaluation.
#[derive(Debug, Clone)]
pub struct Groups {
    /// For each column, the rows it may touch, in ascending order.
    pub rows: Vec<Vec<usize>>,
    /// The groups of columns, each touching disjoint rows.
    pub groups: Vec<Vec<usize>>,
    /// Whether the estimate is kept sparse (it is under a sparsity
    /// pattern); dense and banded estimates are dense matrices.
    pub sparse: bool,
}

impl Groups {
    /// Every column on its own.
    pub fn dense(n: usize) -> Self {
        Self { rows: vec![(0..n).collect(); n], groups: (0..n).map(|j: usize| vec![j]).collect(), sparse: false }
    }

    /// A band of `lower` sub- and `upper` super-diagonals: columns
    /// `lower + upper + 1` apart never share a row.
    pub fn banded(n: usize, lower: usize, upper: usize) -> Self {
        let width: usize = (lower + upper + 1).min(n.max(1));
        let rows: Vec<Vec<usize>> = (0..n).map(|j: usize| (j.saturating_sub(upper)..(j + lower + 1).min(n)).collect()).collect();
        let groups: Vec<Vec<usize>> = (0..width).map(|g: usize| (g..n).step_by(width).collect()).filter(|g: &Vec<usize>| !g.is_empty()).collect();
        Self { rows, groups, sparse: false }
    }

    /// From a pattern (`pattern[i·n + j]`: whether `J[i, j]` may be nonzero),
    /// grouped greedily: each column joins the first group none of whose
    /// rows it touches.
    pub fn from_pattern(n: usize, pattern: &[bool]) -> Self {
        let rows: Vec<Vec<usize>> = (0..n).map(|j: usize| (0..n).filter(|&i: &usize| pattern[i * n + j]).collect()).collect();
        Self::from_rows(n, rows)
    }

    /// From each column's rows (ascending), grouped as `from_pattern` does.
    pub fn from_rows(n: usize, rows: Vec<Vec<usize>>) -> Self {
        let words: usize = n.div_ceil(64).max(1);
        let mut taken: Vec<Vec<u64>> = vec![];
        let mut groups: Vec<Vec<usize>> = vec![];
        for (j, rj) in rows.iter().enumerate() {
            let mut mask: Vec<u64> = vec![0; words];
            for &i in rj {
                mask[i / 64] |= 1 << (i % 64);
            }
            let slot: Option<usize> = taken.iter().position(|t: &Vec<u64>| t.iter().zip(&mask).all(|(a, b): (&u64, &u64)| a & b == 0));
            match slot {
                Some(g) => {
                    for (a, b) in taken[g].iter_mut().zip(&mask) {
                        *a |= b;
                    }
                    groups[g].push(j);
                }
                None => {
                    taken.push(mask);
                    groups.push(vec![j]);
                }
            }
        }
        Self { rows, groups, sparse: true }
    }
}

/// `f(t, y + h_g)` for each group `g` of `cols`, `h_g` holding the
/// increments of that group's columns.
fn perturbed<S: Scalar>(
    sys: &mut dyn System<S>, t: f64, y: &[S], h: &[f64], groups: &[Vec<usize>],
) -> PMFResult<Vec<Vec<S>>> {
    let states: Vec<Vec<S>> = groups.iter()
        .map(|g: &Vec<usize>| {
            let mut yp: Vec<S> = y.to_vec();
            for &j in g {
                yp[j] = yp[j] + S::re(h[j]);
            }
            yp
        })
        .collect();
    sys.rhs_cols(t, &states)
}

/// The largest `|f_new_i - f_i|` over column `j`'s rows, and the size of `f`
/// at that row.
fn column_diff<S: Scalar>(rows: &[usize], f: &[S], fnew: &[S]) -> (f64, f64) {
    let Some(&first) = rows.first() else {
        return (0.0, 0.0);
    };
    let at = |i: usize| -> (f64, f64) { ((fnew[i] - f[i]).abs(), f[i].abs().max(fnew[i].abs())) };
    rows.iter().fold(at(first), |best: (f64, f64), &i: &usize| {
        let d: (f64, f64) = at(i);
        if d.0 > best.0 { d } else { best }
    })
}

/// The forward-difference Jacobian of `f` at `(t, y)`, `f` being `f(t, y)`.
/// `floor` bounds each increment's scale from below (the solvers pass
/// `atol`); `factor` carries the per-column factors between calls and is
/// filled with `FACTOR_START` if empty. The estimate is sparse, on
/// `groups.rows`, when `groups.sparse`.
pub fn num_jac<S: Scalar>(
    sys: &mut dyn System<S>, t: f64, y: &[S], f: &[S], floor: &[f64], factor: &mut Vec<f64>, groups: &Groups,
) -> PMFResult<JacMat<S>> {
    let n: usize = y.len();
    if factor.len() != n {
        *factor = vec![FACTOR_START; n];
    }
    // The column's increment, rounded to what `y_j + h` holds
    let step = |j: usize, fac: f64| -> f64 {
        let yj: f64 = y[j].to_c().re;
        let dir: f64 = if f[j].to_c().re >= 0.0 { 1.0 } else { -1.0 };
        let scale: f64 = y[j].abs().max(floor[j]);
        let raw: f64 = fac * if scale > 0.0 { scale } else { 1.0 };
        let h: f64 = (yj + dir * raw) - yj;
        if h != 0.0 { h } else { dir * raw }
    };
    let mut h: Vec<f64> = (0..n).map(|j: usize| step(j, factor[j])).collect();
    let fnew: Vec<Vec<S>> = perturbed(sys, t, y, &h, &groups.groups)?;

    // Each column's values on its rows, `groups.rows[j]`
    let mut est: Vec<Vec<S>> = groups.rows.iter().map(|r: &Vec<usize>| vec![S::ZERO; r.len()]).collect();
    let mut retry: Vec<usize> = vec![];
    let mut diffs: Vec<(f64, f64)> = vec![(0.0, 0.0); n];
    for (g, cols) in groups.groups.iter().enumerate() {
        for &j in cols {
            for (v, &i) in est[j].iter_mut().zip(&groups.rows[j]) {
                *v = (fnew[g][i] - f[i]).scale(1.0 / h[j]);
            }
            diffs[j] = column_diff(&groups.rows[j], f, &fnew[g]);
            if diffs[j].0 < DIFF_REJECT * diffs[j].1 {
                retry.push(j);
            }
        }
    }

    // Columns lost in rounding: once more with ten times the increment, kept
    // if the difference is no longer smaller
    if !retry.is_empty() {
        let regroup: Vec<Vec<usize>> = groups.groups.iter()
            .map(|g: &Vec<usize>| g.iter().copied().filter(|j: &usize| retry.contains(j)).collect::<Vec<usize>>())
            .filter(|g: &Vec<usize>| !g.is_empty())
            .collect();
        let mut h2: Vec<f64> = h.clone();
        for &j in &retry {
            h2[j] = step(j, (10.0 * factor[j]).min(FACTOR_MAX));
        }
        let fnew2: Vec<Vec<S>> = perturbed(sys, t, y, &h2, &regroup)?;
        for (g, cols) in regroup.iter().enumerate() {
            for &j in cols {
                let d: (f64, f64) = column_diff(&groups.rows[j], f, &fnew2[g]);
                if d.0 >= diffs[j].0 {
                    for (v, &i) in est[j].iter_mut().zip(&groups.rows[j]) {
                        *v = (fnew2[g][i] - f[i]).scale(1.0 / h2[j]);
                    }
                    factor[j] = (10.0 * factor[j]).min(FACTOR_MAX);
                    diffs[j] = d;
                    h[j] = h2[j];
                }
            }
        }
    }

    // The factors for next time
    for j in 0..n {
        let (d, s): (f64, f64) = diffs[j];
        if d < DIFF_SMALL * s {
            factor[j] = (10.0 * factor[j]).min(FACTOR_MAX);
        } else if d > DIFF_BIG * s {
            factor[j] = (0.1 * factor[j]).max(FACTOR_MIN);
        }
    }
    if groups.sparse {
        return Ok(JacMat::Sparse(Csc::from_columns(n, &groups.rows, est)));
    }
    let mut jac: Mat<S> = Mat::zeros(n);
    for (j, (rows, vals)) in groups.rows.iter().zip(est).enumerate() {
        for (&i, v) in rows.iter().zip(vals) {
            jac.set(i, j, v);
        }
    }
    Ok(JacMat::Dense(jac))
}
