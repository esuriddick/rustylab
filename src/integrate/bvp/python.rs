//-----------------------------------------------------------------------------#
// ---- CRATES (PYTHON)
//-----------------------------------------------------------------------------#
use pyo3::prelude::*;
use pyo3::types::{PyBool, PySequence, PyString};
use crate::pyerr::{PMFError, PMFResult, PMFWarning};

//-----------------------------------------------------------------------------#
// ---- CRATES (RUST)
//-----------------------------------------------------------------------------#
use crate::integrate::arrays::{read, write, Data, NdArray};
use crate::integrate::bvp::collocation::{
    fd_bc_jac, fd_fun_jac, solve, BvpSystem, Options, Outcome, Setup, Singular, Tols, MESSAGES,
};
use crate::integrate::ode::scalar::Scalar;
use crate::integrate::ode::solver::evaluate;
use crate::utils::Complex64;

//-----------------------------------------------------------------------------#
// ---- THE PYTHON SIDE OF A PROBLEM
//-----------------------------------------------------------------------------#
// `fun(x, y[, p])` takes `x` of shape `(m,)` and `y` of shape `(n, m)`, one
// column per point, and returns `(n, m)`; the solver keeps its values point by
// point, so they are transposed on the way in and out. `p` is passed only when
// it was given.

// RUST
//-----------------------------------------------------------------------------#
fn shape_text(shape: &[usize]) -> String {
    match shape {
        [] => "()".into(),
        [a] => format!("({a},)"),
        _ => format!("({})", shape.iter().map(usize::to_string).collect::<Vec<_>>().join(", ")),
    }
}

/// `data` as `S`. A complex value for a real problem is an error rather than
/// a value silently cut to its real part.
fn values<S: Scalar>(data: Data, what: &str) -> PMFResult<Vec<S>> {
    match data {
        Data::Real(v) => Ok(v.into_iter().map(S::re).collect()),
        Data::Complex(v) if S::COMPLEX => Ok(v.into_iter().map(S::from_c).collect()),
        Data::Complex(_) => Err(PMFError::type_error(format!(
            "{what} is complex, but the problem is real; pass a complex `y` to solve in the complex domain."
        ))),
    }
}

/// An `(r, c)` C-order array as `c` points of `r` values each, and back.
fn transpose<S: Copy>(v: &[S], r: usize, c: usize) -> Vec<S> {
    let mut out: Vec<S> = Vec::with_capacity(v.len());
    for j in 0..c {
        for i in 0..r {
            out.push(v[i * c + j]);
        }
    }
    out
}

struct PyBvp<'py> {
    py: Python<'py>,
    fun: Bound<'py, PyAny>,
    bc: Bound<'py, PyAny>,
    fun_jac: Option<Bound<'py, PyAny>>,
    bc_jac: Option<Bound<'py, PyAny>>,
    n: usize,
    k: usize,
    /// Whether `p` was given, and so is passed on.
    with_p: bool,
    print: Bound<'py, PyAny>,
}

impl<'py> PyBvp<'py> {
    fn call<S: Scalar>(&self, f: &Bound<'py, PyAny>, a: Bound<'py, PyAny>, b: Bound<'py, PyAny>, p: &[S]) -> PyResult<Bound<'py, PyAny>> {
        if self.with_p {
            f.call1((a, b, write(self.py, p, &[self.k])?))
        } else {
            f.call1((a, b))
        }
    }

    /// `obj` read as an array of exactly `shape`.
    fn array<S: Scalar>(&self, obj: &Bound<'py, PyAny>, shape: &[usize], what: &str) -> PMFResult<Vec<S>> {
        let obj: Bound<'py, PyAny> = if obj.hasattr("toarray")? { obj.call_method0("toarray")? } else { obj.clone() };
        let arr: NdArray = read(self.py, &obj, what)?;
        if arr.shape != shape {
            return Err(PMFError::value(format!(
                "{what} must have shape {}; it has shape {}.", shape_text(shape), shape_text(&arr.shape)
            )));
        }
        values(arr.data, what)
    }

    /// The parts of what a Jacobian function returned: `count` of them, or
    /// with `count = 1` also the single array itself.
    fn parts(&self, out: Bound<'py, PyAny>, count: usize, first: &[usize], what: &str) -> PMFResult<Vec<Bound<'py, PyAny>>> {
        if count == 1 {
            // The array itself, unless it does not have the right shape and
            // is a sequence holding one
            let whole: Option<NdArray> = read(self.py, &out, what).ok();
            if whole.is_some_and(|a: NdArray| a.shape == first) {
                return Ok(vec![out]);
            }
        }
        let items: Vec<Bound<'py, PyAny>> = if out.is_instance_of::<PySequence>() && !out.is_instance_of::<PyString>() {
            out.try_iter()?.collect::<PyResult<_>>()?
        } else {
            vec![]
        };
        if items.len() != count {
            return Err(PMFError::value(format!("{what} must hold {count} array(s); it holds {}.", items.len())));
        }
        Ok(items)
    }
}

impl<'py, S: Scalar> BvpSystem<S> for PyBvp<'py> {
    fn fun(&mut self, x: &[f64], y: &[S], p: &[S]) -> PMFResult<Vec<S>> {
        let (n, m): (usize, usize) = (self.n, x.len());
        let xa: Bound<'py, PyAny> = write(self.py, x, &[m])?;
        let ya: Bound<'py, PyAny> = write(self.py, &transpose(y, m, n), &[n, m])?;
        let out: Bound<'py, PyAny> = self.call(&self.fun, xa, ya, p)?;
        let flat: Vec<S> = self.array(&out, &[n, m], "The value `fun` returns")?;
        Ok(transpose(&flat, n, m))
    }

    fn fun_jac(&mut self, x: &[f64], y: &[S], p: &[S], f0: &[S]) -> PMFResult<(Vec<S>, Vec<S>)> {
        let (n, k, m): (usize, usize, usize) = (self.n, self.k, x.len());
        let Some(fj) = self.fun_jac.clone() else {
            return fd_fun_jac(self, x, y, p, f0, n, k);
        };
        let xa: Bound<'py, PyAny> = write(self.py, x, &[m])?;
        let ya: Bound<'py, PyAny> = write(self.py, &transpose(y, m, n), &[n, m])?;
        let out: Bound<'py, PyAny> = self.call(&fj, xa, ya, p)?;
        let parts: Vec<Bound<'py, PyAny>> = self.parts(out, if self.with_p { 2 } else { 1 }, &[n, n, m], "The value `fun_jac` returns")?;
        let dy: Vec<S> = self.array(&parts[0], &[n, n, m], "`df_dy`")?;
        let mut jy: Vec<S> = vec![S::ZERO; m * n * n];
        for (ix, &v) in dy.iter().enumerate() {
            let (rc, j): (usize, usize) = (ix / m, ix % m);
            jy[j * n * n + rc] = v;
        }
        let mut jp: Vec<S> = vec![S::ZERO; m * n * k];
        if self.with_p {
            let dp: Vec<S> = self.array(&parts[1], &[n, k, m], "`df_dp`")?;
            for (ix, &v) in dp.iter().enumerate() {
                let (rl, j): (usize, usize) = (ix / m, ix % m);
                jp[j * n * k + rl] = v;
            }
        }
        Ok((jy, jp))
    }

    fn bc(&mut self, ya: &[S], yb: &[S], p: &[S]) -> PMFResult<Vec<S>> {
        let n: usize = self.n;
        let a: Bound<'py, PyAny> = write(self.py, ya, &[n])?;
        let b: Bound<'py, PyAny> = write(self.py, yb, &[n])?;
        let out: Bound<'py, PyAny> = self.call(&self.bc, a, b, p)?;
        self.array(&out, &[n + self.k], "The value `bc` returns")
    }

    fn bc_jac(&mut self, ya: &[S], yb: &[S], p: &[S], r0: &[S]) -> PMFResult<(Vec<S>, Vec<S>, Vec<S>)> {
        let (n, k): (usize, usize) = (self.n, self.k);
        let Some(bj) = self.bc_jac.clone() else {
            return fd_bc_jac(self, ya, yb, p, r0, n, k);
        };
        let a: Bound<'py, PyAny> = write(self.py, ya, &[n])?;
        let b: Bound<'py, PyAny> = write(self.py, yb, &[n])?;
        let out: Bound<'py, PyAny> = self.call(&bj, a, b, p)?;
        let parts: Vec<Bound<'py, PyAny>> = self.parts(out, if self.with_p { 3 } else { 2 }, &[], "The value `bc_jac` returns")?;
        let rows: usize = n + k;
        let da: Vec<S> = self.array(&parts[0], &[rows, n], "`dbc_dya`")?;
        let db: Vec<S> = self.array(&parts[1], &[rows, n], "`dbc_dyb`")?;
        let dp: Vec<S> = if self.with_p { self.array(&parts[2], &[rows, k], "`dbc_dp`")? } else { vec![] };
        Ok((da, db, dp))
    }

    fn say(&mut self, line: &str) -> PMFResult<()> {
        self.print.call1((line,))?;
        Ok(())
    }
}

//-----------------------------------------------------------------------------#
// ---- solve_bvp
//-----------------------------------------------------------------------------#

// RUST
//-----------------------------------------------------------------------------#
/// The checked inputs.
struct Inputs<'py> {
    sys: PyBvp<'py>,
    x: Vec<f64>,
    /// `(n, m)`, C order.
    y: Data,
    p: Option<Data>,
    s: Option<Data>,
    opts: Options,
}

/// Solve in `S` and wrap the result.
fn run<S: Scalar + WrapCoefs>(py: Python<'_>, inp: Inputs<'_>) -> PMFResult<BvpResult> {
    let Inputs { mut sys, x, y, p, s, opts } = inp;
    let (n, k, m): (usize, usize, usize) = (sys.n, sys.k, x.len());
    let y: Vec<S> = transpose(&values::<S>(y, "`y`")?, n, m);
    let p: Vec<S> = match p {
        Some(d) => values(d, "`p`")?,
        None => vec![],
    };
    let singular: Option<Singular<S>> = match s {
        None => None,
        Some(d) => Some(Singular::new(x[0], values(d, "`S`")?, n).ok_or_else(|| {
            PMFError::value("`I - S` must be invertible, or no solution can be smooth at `a`.")
        })?),
    };
    let su: Setup<'_, S> = Setup { n, k, singular: singular.as_ref() };
    let with_p: bool = sys.with_p;
    let out: Outcome<S> = solve(&mut sys, &su, x, y, p, opts)?;
    let m: usize = out.x.len();
    let sol: BvpSolution = BvpSolution::cubic(&out.x, &out.y, &out.yp, n);
    Ok(BvpResult {
        sol: Py::new(py, sol)?,
        p: if with_p { Some(write(py, &out.p, &[k])?.unbind()) } else { None },
        x: write(py, &out.x, &[m])?.unbind(),
        y: write(py, &transpose(&out.y, m, n), &[n, m])?.unbind(),
        yp: write(py, &transpose(&out.yp, m, n), &[n, m])?.unbind(),
        rms_residuals: write(py, &out.rms, &[m - 1])?.unbind(),
        niter: out.niter,
        status: out.status,
    })
}

// PYTHON
//-----------------------------------------------------------------------------#
/// # Boundary Value Problem Solver [solve_bvp]
/// Solves a two-point boundary value problem for a system of ordinary
/// differential equations, `dy/dx = f(x, y, p) + S·y/(x - a)` on `[a, b]`
/// with `bc(y(a), y(b), p) = 0`.
///
/// ## Description
/// `y` has `n` components and `p` holds `k` unknown parameters found along
/// with it, so `bc` must return `n + k` residuals. The solution is a C¹
/// piecewise cubic, fixed by collocation at the midpoint of every mesh
/// interval (the fourth-order Lobatto IIIA formula); the collocation system
/// is solved by a damped Newton method, and the mesh is refined until, on
/// every interval, the root-mean-square of the relative residual
/// `(y' - f(x, y, p)) / (1 + |f|)` of the cubic is at most `tol`, and every
/// boundary residual at most `bc_tol`.
///
/// Values of `fun` or `bc` that are not finite - at the initial guess, at
/// the points where the residual is checked, or on a refined mesh - raise a
/// `ValueError`: the residual there can be neither judged nor refined away.
/// SciPy instead leaves such an interval unrefined and may report success
/// with a NaN in `rms_residuals`.
///
/// The optional singular term `S·y/(x - a)` covers problems such as those in
/// spherical coordinates. A smooth solution then needs `S·y(a) = 0`; it is
/// enforced throughout, so `bc` must not contradict it.
///
/// Passing a complex `y` solves in the complex domain: `y` and `p` are
/// complex, `x` stays real, and `fun` and `bc` must be complex
/// differentiable.
///
/// ## Arguments
/// * `fun` — The right-hand side, `fun(x, y)` or `fun(x, y, p)`: `x` of
///           shape `(m,)`, `y` of shape `(n, m)` (column `i` belongs to
///           `x[i]`) and `p` of shape `(k,)`; it returns shape `(n, m)`.
/// * `bc` — The boundary residuals, `bc(ya, yb)` or `bc(ya, yb, p)`,
///          returning shape `(n + k,)`.
/// * `x` — The initial mesh, strictly increasing from `a` to `b`, shape
///         `(m,)`.
/// * `y` — The initial guess at the mesh nodes, shape `(n, m)`; a complex
///         array solves in the complex domain.
/// * `p` — The initial guess for the parameters, shape `(k,)`; `None` when
///         there are none (default: `None`).
/// * `S` — The matrix of the singular term, shape `(n, n)`; `None` for none
///         (default: `None`).
/// * `fun_jac` — Derivatives of `f`, called like `fun`, returning `df_dy` of
///               shape `(n, n, m)` and, with parameters, `df_dp` of shape
///               `(n, k, m)`; `None` for forward differences (default:
///               `None`).
/// * `bc_jac` — Derivatives of `bc`, called like `bc`, returning `dbc_dya`
///              and `dbc_dyb` of shape `(n + k, n)` and, with parameters,
///              `dbc_dp` of shape `(n + k, k)`; `None` for forward
///              differences (default: `None`).
/// * `tol` — The tolerance on the residual's RMS per interval; raised to
///           `100 * eps` with a warning if below it (default: `1e-3`).
/// * `max_nodes` — The most mesh nodes allowed (default: `1000`).
/// * `verbose` — `0` silent, `1` a final report, `2` also one line per
///               iteration (default: `0`).
/// * `bc_tol` — The tolerance on each boundary residual (default: `tol`).
///
/// ## Returns
/// A `BvpResult` with fields:
/// * `sol` — The solution as a `BvpSolution`, the C¹ cubic spline.
/// * `p` — The parameters found, or `None` without `p`.
/// * `x` — The final mesh, shape `(m,)`.
/// * `y`, `yp` — The solution and its derivative at the mesh nodes, shape
///               `(n, m)`.
/// * `rms_residuals` — The RMS relative residual on each interval, shape
///                     `(m - 1,)`.
/// * `niter` — Solves of the collocation system.
/// * `status` — `0` converged, `1` more than `max_nodes` nodes were needed,
///              `2` the collocation system was singular, `3` the boundary
///              residuals stayed above `bc_tol`.
/// * `message` — The status in words.
/// * `success` — `True` if `status == 0`.
///
/// ## Examples
/// ```
/// >>> import numpy as np
/// >>> from rustylab.integrate import solve_bvp
///
/// Bratu's problem, y'' + exp(y) = 0 with y(0) = y(1) = 0, has two
/// solutions; the guess picks one.
///
/// >>> def fun(x, y):
/// ...     return np.vstack((y[1], -np.exp(y[0])))
/// >>> def bc(ya, yb):
/// ...     return np.array([ya[0], yb[0]])
/// >>> x = np.linspace(0, 1, 5)
/// >>> low = solve_bvp(fun, bc, x, np.zeros((2, 5)))
/// >>> high = solve_bvp(fun, bc, x, np.vstack((np.full(5, 3.0), np.zeros(5))))
/// >>> low.status, high.status
/// (0, 0)
/// >>> round(float(low.sol(0.5)[0]), 3), round(float(high.sol(0.5)[0]), 3)
/// (0.141, 4.091)
///
/// An eigenvalue: y'' + k²y = 0, y(0) = y(1) = 0, normalised by y'(0) = k.
///
/// >>> def fun(x, y, p):
/// ...     return np.vstack((y[1], -p[0] ** 2 * y[0]))
/// >>> def bc(ya, yb, p):
/// ...     return np.array([ya[0], yb[0], ya[1] - p[0]])
/// >>> y = np.zeros((2, 5))
/// >>> y[0, 1], y[0, 3] = 1.0, -1.0
/// >>> res = solve_bvp(fun, bc, x, y, p=[6.0], tol=1e-6)
/// >>> abs(float(res.p[0]) - 2 * np.pi) < 1e-5
/// True
/// ```
///
/// ## References
/// * [A BVP Solver Based on Residual Control and the MATLAB PSE](https://doi.org/10.1145/502800.502801)
/// * [Numerical Solution of Boundary Value Problems for Ordinary Differential Equations](https://doi.org/10.1137/1.9781611971231)
#[pyfunction(name = "solve_bvp")]
#[pyo3(
    signature = (fun, bc, x, y, p = None, S = None, fun_jac = None, bc_jac = None, tol = 0.001, max_nodes = 1000, verbose = 0, bc_tol = None),
    text_signature = "(fun, bc, x, y, p=None, S=None, fun_jac=None, bc_jac=None, tol=0.001, max_nodes=1000, verbose=0, bc_tol=None)"
)]
#[allow(clippy::too_many_arguments, non_snake_case)]
pub fn solve_bvp_py<'py>(
    py: Python<'py>,
    fun: Bound<'py, PyAny>,
    bc: Bound<'py, PyAny>,
    x: Bound<'py, PyAny>,
    y: Bound<'py, PyAny>,
    p: Option<Bound<'py, PyAny>>,
    S: Option<Bound<'py, PyAny>>,
    fun_jac: Option<Bound<'py, PyAny>>,
    bc_jac: Option<Bound<'py, PyAny>>,
    tol: f64,
    max_nodes: i64,
    verbose: i64,
    bc_tol: Option<f64>,
) -> PMFResult<Py<BvpResult>> {
    if !fun.is_callable() || !bc.is_callable() {
        return Err(PMFError::type_error("`fun` and `bc` must be callable."));
    }
    let callable = |f: Option<Bound<'py, PyAny>>, name: &str| -> PMFResult<Option<Bound<'py, PyAny>>> {
        match f.filter(|f: &Bound<'py, PyAny>| !f.is_none()) {
            Some(f) if !f.is_callable() => Err(PMFError::type_error(format!("`{name}` must be callable or None."))),
            f => Ok(f),
        }
    };
    let (fun_jac, bc_jac) = (callable(fun_jac, "fun_jac")?, callable(bc_jac, "bc_jac")?);

    // The mesh
    let xs: NdArray = read(py, &x, "`x`")?;
    if xs.shape.len() != 1 || xs.shape[0] < 2 {
        return Err(PMFError::value("`x` must be one-dimensional, with at least two nodes."));
    }
    let x: Vec<f64> = match xs.data {
        Data::Real(v) => v,
        Data::Complex(_) => return Err(PMFError::type_error("`x` must be real.")),
    };
    if x.iter().any(|v: &f64| !v.is_finite()) || x.windows(2).any(|w: &[f64]| w[1] <= w[0]) {
        return Err(PMFError::value("`x` must be finite and strictly increasing."));
    }
    let m: usize = x.len();

    // The guesses
    let ys: NdArray = read(py, &y, "`y`")?;
    if ys.shape.len() != 2 || ys.shape[1] != m || ys.shape[0] == 0 {
        return Err(PMFError::value(format!(
            "`y` must have shape (n, {m}), one column per node of `x`; it has shape {}.", shape_text(&ys.shape)
        )));
    }
    let n: usize = ys.shape[0];
    let complex: bool = matches!(ys.data, Data::Complex(_));
    let p: Option<Data> = match p.filter(|p: &Bound<'py, PyAny>| !p.is_none()) {
        None => None,
        Some(p) => {
            let ps: NdArray = read(py, &p, "`p`")?;
            if ps.shape.len() != 1 {
                return Err(PMFError::value(format!("`p` must be one-dimensional; it has shape {}.", shape_text(&ps.shape))));
            }
            Some(ps.data)
        }
    };
    let k: usize = match &p {
        Some(Data::Real(v)) => v.len(),
        Some(Data::Complex(v)) => v.len(),
        None => 0,
    };
    let s: Option<Data> = match S.filter(|s: &Bound<'py, PyAny>| !s.is_none()) {
        None => None,
        Some(s) => {
            let ss: NdArray = read(py, &s, "`S`")?;
            if ss.shape != [n, n] {
                return Err(PMFError::value(format!("`S` must have shape ({n}, {n}); it has shape {}.", shape_text(&ss.shape))));
            }
            Some(ss.data)
        }
    };

    // The options
    if !(tol > 0.0 && tol.is_finite()) {
        return Err(PMFError::value("`tol` must be positive and finite."));
    }
    let floor: f64 = 100.0 * f64::EPSILON;
    let tol: f64 = if tol < floor {
        PMFWarning::runtime(format!("`tol` below 100 * eps cannot be met; raised to {floor:e}.")).emit(py)?;
        floor
    } else {
        tol
    };
    let bc_tol: f64 = bc_tol.unwrap_or(tol);
    if bc_tol.is_nan() || bc_tol <= 0.0 {
        return Err(PMFError::value("`bc_tol` must be positive."));
    }
    if max_nodes < 2 {
        return Err(PMFError::value("`max_nodes` must be at least 2."));
    }
    let verbose: u8 = match verbose {
        0..=2 => verbose as u8,
        _ => return Err(PMFError::value("`verbose` must be 0, 1 or 2.")),
    };

    let sys: PyBvp<'py> = PyBvp {
        py,
        fun,
        bc,
        fun_jac,
        bc_jac,
        n,
        k,
        with_p: p.is_some(),
        print: py.import("builtins")?.getattr("print")?,
    };
    let opts: Options = Options { tols: Tols { tol, bc_tol }, max_nodes: max_nodes as usize, verbose };
    let inp: Inputs<'py> = Inputs { sys, x, y: ys.data, p, s, opts };
    let res: BvpResult = if complex { run::<Complex64>(py, inp)? } else { run::<f64>(py, inp)? };
    Ok(Py::new(py, res)?)
}

//-----------------------------------------------------------------------------#
// ---- THE CONTINUOUS SOLUTION
//-----------------------------------------------------------------------------#
// A piecewise polynomial in the layout of SciPy's `PPoly`: `c[d, i, :]` is the
// coefficient of `(x - x_i)^(order - 1 - d)` on interval `i`, highest power
// first. A point belongs to the interval that starts at or before it, the last
// interval taking `b` itself; points outside `[a, b]` are extrapolated from the
// end intervals unless `extrapolate` is false, when they give NaN.

// RUST
//-----------------------------------------------------------------------------#
/// The coefficients, real or complex.
#[derive(Debug, Clone)]
enum Coefs {
    Real(Vec<f64>),
    Complex(Vec<Complex64>),
}

/// Wrapping a solution's coefficients.
trait WrapCoefs: Sized {
    fn wrap(c: Vec<Self>) -> Coefs;
}

impl WrapCoefs for f64 {
    fn wrap(c: Vec<f64>) -> Coefs {
        Coefs::Real(c)
    }
}

impl WrapCoefs for Complex64 {
    fn wrap(c: Vec<Complex64>) -> Coefs {
        Coefs::Complex(c)
    }
}

/// `p·(p-1)···(p-nu+1)`, the factor differentiating `s^p` `nu` times leaves.
fn falling(p: usize, nu: usize) -> f64 {
    ((p + 1 - nu)..=p).fold(1.0, |acc: f64, q: usize| acc * q as f64)
}

/// The `nu`-th derivative at `t` of the piecewise polynomial `c` on the
/// breakpoints `x`, `n` values.
#[allow(clippy::too_many_arguments)]
fn eval_at<S: Scalar>(x: &[f64], c: &[S], order: usize, n: usize, nu: usize, extrapolate: bool, t: f64, out: &mut [S]) {
    let pieces: usize = x.len() - 1;
    if t.is_nan() || (!extrapolate && (t < x[0] || t > x[pieces])) {
        out.fill(S::re(f64::NAN));
        return;
    }
    let i: usize = x.partition_point(|&v: &f64| v <= t).saturating_sub(1).min(pieces - 1);
    let s: f64 = t - x[i];
    let deg: usize = order - 1;
    for (comp, o) in out.iter_mut().enumerate() {
        let mut acc: S = S::ZERO;
        for d in 0..order {
            let power: usize = deg - d;
            if power < nu {
                break;
            }
            acc = acc.scale(s) + c[(d * pieces + i) * n + comp].scale(falling(power, nu));
        }
        *o = acc;
    }
}

// PYTHON
//-----------------------------------------------------------------------------#
/// # BVP Solution [BvpSolution]
/// The continuous solution `solve_bvp` returns as `sol`: a piecewise
/// polynomial, the C¹ cubic spline through the mesh.
///
/// ## Description
/// Calling it evaluates the solution, or a derivative of it, at a point or an
/// array of points. On each mesh interval `[x_i, x_{i+1}]` the value is
/// `sum_d c[d, i] * (x - x_i)**(order - 1 - d)`, the layout of SciPy's
/// `PPoly`. Points outside the mesh are extrapolated from the end intervals,
/// unless `extrapolate` is `False`, when they give NaN.
///
/// ## Methods
/// * `__call__(x, nu=0, extrapolate=None)` — The `nu`-th derivative at `x`:
///   shape `(n,)` for a number, `(n, m)` for `m` points.
/// * `derivative(nu=1)` — The `nu`-th derivative as another `BvpSolution`.
/// * `x` — The breakpoints, shape `(m,)`.
/// * `c` — The coefficients, shape `(order, m - 1, n)`.
/// * `extrapolate` — Whether points outside the mesh are extrapolated.
///
/// ## Returns
/// A callable piecewise polynomial.
///
/// ## Examples
/// ```
/// >>> import numpy as np
/// >>> from rustylab.integrate import solve_bvp
///
/// >>> res = solve_bvp(lambda x, y: np.vstack((y[1], -y[0])),
/// ...                 lambda ya, yb: np.array([ya[0], yb[0] - 1.0]),
/// ...                 np.linspace(0, np.pi / 2, 5), np.zeros((2, 5)), tol=1e-8)
/// >>> sol = res.sol
/// >>> sol.c.shape == (4, res.x.size - 1, 2)
/// True
/// >>> bool(abs(sol(0.3)[0] - np.sin(0.3)) < 1e-7)
/// True
/// >>> bool(abs(sol(0.3, 1)[0] - np.cos(0.3)) < 1e-6)
/// True
/// >>> sol([0.1, 0.2]).shape
/// (2, 2)
/// ```
///
/// ## References
/// * [A Practical Guide to Splines](https://doi.org/10.1007/978-1-4612-6333-3)
#[pyclass(frozen, name = "BvpSolution", module = "rustylab.integrate")]
pub struct BvpSolution {
    x: Vec<f64>,
    n: usize,
    order: usize,
    coefs: Coefs,
    extrapolate: bool,
}

impl BvpSolution {
    /// The cubic Hermite spline of values `y` and slopes `yp` at the nodes `x`,
    /// both point by point.
    fn cubic<S: Scalar + WrapCoefs>(x: &[f64], y: &[S], yp: &[S], n: usize) -> Self {
        let pieces: usize = x.len() - 1;
        let mut c: Vec<S> = vec![S::ZERO; 4 * pieces * n];
        for i in 0..pieces {
            let h: f64 = x[i + 1] - x[i];
            for comp in 0..n {
                let (y0, y1) = (y[i * n + comp], y[(i + 1) * n + comp]);
                let (f0, f1) = (yp[i * n + comp], yp[(i + 1) * n + comp]);
                let slope: S = (y1 - y0).scale(1.0 / h);
                let at = |d: usize| (d * pieces + i) * n + comp;
                c[at(0)] = (f0 + f1 - slope.scale(2.0)).scale(1.0 / (h * h));
                c[at(1)] = (slope.scale(3.0) - f0.scale(2.0) - f1).scale(1.0 / h);
                c[at(2)] = f0;
                c[at(3)] = y0;
            }
        }
        Self { x: x.to_vec(), n, order: 4, coefs: S::wrap(c), extrapolate: true }
    }

    fn derived<S: Scalar>(&self, c: &[S], nu: usize) -> Vec<S> {
        let pieces: usize = self.x.len() - 1;
        let order: usize = self.order.saturating_sub(nu).max(1);
        if nu >= self.order {
            return vec![S::ZERO; pieces * self.n];
        }
        let deg: usize = self.order - 1;
        let mut out: Vec<S> = vec![S::ZERO; order * pieces * self.n];
        for d in 0..order {
            let f: f64 = falling(deg - d, nu);
            for ix in 0..pieces * self.n {
                out[d * pieces * self.n + ix] = c[d * pieces * self.n + ix].scale(f);
            }
        }
        out
    }
}

#[pymethods]
impl BvpSolution {
    #[pyo3(signature = (x, nu = 0, extrapolate = None))]
    fn __call__<'py>(&self, py: Python<'py>, x: &Bound<'py, PyAny>, nu: i64, extrapolate: Option<bool>) -> PMFResult<Bound<'py, PyAny>> {
        if nu < 0 {
            return Err(PMFError::value("`nu` must be a non-negative integer; antiderivatives are not available."));
        }
        let arr: NdArray = read(py, x, "`x`")?;
        let ts: Vec<f64> = match arr.data {
            Data::Real(v) => v,
            Data::Complex(_) => return Err(PMFError::type_error("`x` must be real.")),
        };
        let single: bool = match arr.shape.len() {
            0 => true,
            1 => false,
            _ => return Err(PMFError::value("`x` must be a number or a one-dimensional array.")),
        };
        let (nu, ext): (usize, bool) = (nu as usize, extrapolate.unwrap_or(self.extrapolate));
        let (xs, order, n): (&[f64], usize, usize) = (&self.x, self.order, self.n);
        Ok(match &self.coefs {
            Coefs::Real(c) => evaluate(py, &ts, single, n, |t: f64, out: &mut [f64]| eval_at(xs, c, order, n, nu, ext, t, out))?,
            Coefs::Complex(c) => evaluate(py, &ts, single, n, |t: f64, out: &mut [Complex64]| eval_at(xs, c, order, n, nu, ext, t, out))?,
        })
    }

    #[pyo3(signature = (nu = 1))]
    fn derivative(&self, nu: i64) -> PMFResult<Self> {
        if nu < 0 {
            return Err(PMFError::value("`nu` must be a non-negative integer."));
        }
        let nu: usize = nu as usize;
        let coefs: Coefs = match &self.coefs {
            Coefs::Real(c) => Coefs::Real(self.derived(c, nu)),
            Coefs::Complex(c) => Coefs::Complex(self.derived(c, nu)),
        };
        Ok(Self { x: self.x.clone(), n: self.n, order: self.order.saturating_sub(nu).max(1), coefs, extrapolate: self.extrapolate })
    }

    #[getter]
    fn x<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        write(py, &self.x, &[self.x.len()])
    }

    #[getter]
    fn c<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let shape: [usize; 3] = [self.order, self.x.len() - 1, self.n];
        match &self.coefs {
            Coefs::Real(c) => write(py, c, &shape),
            Coefs::Complex(c) => write(py, c, &shape),
        }
    }

    #[getter]
    fn extrapolate(&self) -> bool {
        self.extrapolate
    }
}

//-----------------------------------------------------------------------------#
// ---- RESULT OF solve_bvp
//-----------------------------------------------------------------------------#

// PYTHON
//-----------------------------------------------------------------------------#
/// # BVP Solution Result [BvpResult]
/// What `solve_bvp` returns.
///
/// ## Description
/// Read-only. Fields are attributes (`res.x`) and mapping keys (`res['x']`);
/// `keys()` lists them.
///
/// ## Methods
/// * `keys()` — The field names, verdict first.
///
/// ## Returns
/// An object with these fields:
/// * `message` — The status in words.
/// * `success` — `True` if `status == 0`.
/// * `status` — `0` converged, `1` more than `max_nodes` nodes were needed,
///              `2` the collocation system was singular, `3` the boundary
///              residuals stayed above `bc_tol`.
/// * `sol` — The continuous solution, a `BvpSolution`.
/// * `p` — The parameters found, or `None`.
/// * `x` — The final mesh, shape `(m,)`.
/// * `y` — The solution at the mesh nodes, shape `(n, m)`.
/// * `yp` — Its derivative there, shape `(n, m)`.
/// * `rms_residuals` — The RMS relative residual per interval, shape
///                     `(m - 1,)`.
/// * `niter` — Solves of the collocation system.
///
/// ## Examples
/// ```
/// >>> import numpy as np
/// >>> from rustylab.integrate import solve_bvp
///
/// >>> res = solve_bvp(lambda x, y: np.vstack((y[1], np.zeros_like(y[0]))),
/// ...                 lambda ya, yb: np.array([ya[0], yb[0] - 1.0]),
/// ...                 np.linspace(0, 1, 3), np.zeros((2, 3)))
/// >>> res.keys()
/// ['message', 'success', 'status', 'sol', 'p', 'x', 'y', 'yp', 'rms_residuals', 'niter']
/// >>> res['status'] == res.status == 0
/// True
/// ```
///
/// ## References
/// * [A BVP Solver Based on Residual Control and the MATLAB PSE](https://doi.org/10.1145/502800.502801)
#[pyclass(name = "BvpResult", module = "rustylab.integrate", frozen, skip_from_py_object)]
pub struct BvpResult {
    sol: Py<BvpSolution>,
    p: Option<Py<PyAny>>,
    x: Py<PyAny>,
    y: Py<PyAny>,
    yp: Py<PyAny>,
    rms_residuals: Py<PyAny>,
    niter: usize,
    status: usize,
}

/// The fields, in the order `keys()` gives and `__repr__` prints.
const BVP_KEYS: [&str; 10] = ["message", "success", "status", "sol", "p", "x", "y", "yp", "rms_residuals", "niter"];

impl BvpResult {
    fn field<'py>(&self, py: Python<'py>, key: &str) -> PyResult<Option<Bound<'py, PyAny>>> {
        let v: Bound<'py, PyAny> = match key {
            "message" => MESSAGES[self.status].into_pyobject(py)?.into_any(),
            "success" => PyBool::new(py, self.status == 0).to_owned().into_any(),
            "status" => self.status.into_pyobject(py)?.into_any(),
            "sol" => self.sol.bind(py).clone().into_any(),
            "p" => self.p.as_ref().map(|v: &Py<PyAny>| v.bind(py).clone()).unwrap_or_else(|| py.None().into_bound(py)),
            "x" => self.x.bind(py).clone(),
            "y" => self.y.bind(py).clone(),
            "yp" => self.yp.bind(py).clone(),
            "rms_residuals" => self.rms_residuals.bind(py).clone(),
            "niter" => self.niter.into_pyobject(py)?.into_any(),
            _ => return Ok(None),
        };
        Ok(Some(v))
    }
}

#[pymethods]
impl BvpResult {
    fn __getattr__<'py>(&self, py: Python<'py>, name: &str) -> PMFResult<Bound<'py, PyAny>> {
        self.field(py, name)?.ok_or_else(|| PMFError::attribute(name))
    }

    fn __getitem__<'py>(&self, py: Python<'py>, key: &str) -> PMFResult<Bound<'py, PyAny>> {
        self.field(py, key)?.ok_or_else(|| PMFError::key(key))
    }

    fn __contains__(&self, key: &str) -> bool {
        BVP_KEYS.contains(&key)
    }

    fn keys(&self) -> Vec<&'static str> {
        BVP_KEYS.to_vec()
    }

    /// Key-per-line, right-aligned on the longest key, values as Python's
    /// `str` renders them; the layout `OptimizeResult` uses.
    fn __repr__(&self, py: Python<'_>) -> PyResult<String> {
        let width: usize = BVP_KEYS.iter().map(|k: &&str| k.len()).max().unwrap_or(0);
        let mut lines: Vec<String> = Vec::with_capacity(BVP_KEYS.len());
        for k in BVP_KEYS {
            let v: Bound<'_, PyAny> = self.field(py, k)?.expect("listed key");
            let text: String = v.str()?.to_string().replace('\n', &format!("\n{}", " ".repeat(width + 2)));
            lines.push(format!("{k:>width$}: {text}"));
        }
        Ok(lines.join("\n"))
    }
}
