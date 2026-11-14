//-----------------------------------------------------------------------------#
// ---- CRATES (PYTHON)
//-----------------------------------------------------------------------------#
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyTuple, PyType};
use crate::pyerr::{PMFError, PMFResult};

//-----------------------------------------------------------------------------#
// ---- CRATES (RUST)
//-----------------------------------------------------------------------------#
use rayon::prelude::*;
use std::sync::Arc;
use crate::constants::ODE_DENSE_PAR_MIN_ELEMS;
use crate::integrate::arrays::{read, write, Data, NdArray};
use crate::integrate::ode::bdf::Bdf;
use crate::integrate::ode::common::{
    first_step, initial_step, max_step, sparsity_groups, tolerances, warn_extraneous, Core, Driver, Jac,
};
use crate::integrate::ode::dense::{Constant, Segment};
use crate::integrate::ode::lsoda::Lsoda;
use crate::integrate::ode::radau::Radau;
use crate::integrate::ode::rk::{Method, Rk};
use crate::integrate::ode::scalar::Scalar;
use crate::integrate::ode::system::{columns_py, take, Groups, Problem, System};
use crate::utils::{in_pool, Complex64};

//-----------------------------------------------------------------------------#
// ---- BUILDING A BUILT-IN SOLVER
//-----------------------------------------------------------------------------#

// RUST
//-----------------------------------------------------------------------------#
/// The built-in methods.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Kind {
    Rk(Method),
    Radau,
    Bdf,
    Lsoda,
}

impl Kind {
    pub fn from_name(name: &str) -> Option<Self> {
        Some(match name {
            "RK23" => Kind::Rk(Method::Rk23),
            "RK45" => Kind::Rk(Method::Rk45),
            "DOP853" => Kind::Rk(Method::Dop853),
            "Radau" => Kind::Radau,
            "BDF" => Kind::Bdf,
            "LSODA" => Kind::Lsoda,
            _ => return None,
        })
    }

    /// The options the method takes besides `vectorized`.
    fn options(self) -> &'static [&'static str] {
        match self {
            Kind::Rk(_) => &["max_step", "rtol", "atol", "first_step"],
            Kind::Radau | Kind::Bdf => &["max_step", "rtol", "atol", "jac", "jac_sparsity", "first_step"],
            Kind::Lsoda => &["first_step", "min_step", "max_step", "rtol", "atol", "jac", "lband", "uband"],
        }
    }
}

/// A built-in solver over real or complex states.
pub enum Native {
    Real(Driver<f64>),
    Complex(Driver<Complex64>),
}

/// `$body` with `$d` bound to the driver, whatever its scalar type.
macro_rules! on_native {
    ($n:expr, $d:ident => $body:expr) => {
        match $n {
            Native::Real($d) => $body,
            Native::Complex($d) => $body,
        }
    };
}


/// `y0` as a 1-D array of real or complex numbers.
pub fn initial_state(py: Python<'_>, y0: &Bound<'_, PyAny>) -> PMFResult<Data> {
    let arr: NdArray = read(py, y0, "`y0`")?;
    if arr.shape.len() != 1 {
        return Err(PMFError::value("`y0` must be one-dimensional."));
    }
    Ok(arr.data)
}

/// The value of option `key`, `None` when absent or `None`.
fn option<'py>(opts: &Bound<'py, PyDict>, key: &str) -> PMFResult<Option<Bound<'py, PyAny>>> {
    Ok(opts.get_item(key)?.filter(|v: &Bound<'py, PyAny>| !v.is_none()))
}

fn option_f64(opts: &Bound<'_, PyDict>, key: &str) -> PMFResult<Option<f64>> {
    match option(opts, key)? {
        Some(v) => Ok(Some(v.extract().map_err(|_| PMFError::type_error(format!("`{key}` must be a number.")))?)),
        None => Ok(None),
    }
}

/// A built-in solver for `kind`, started at `(t0, y0)`. `opts` holds the
/// method's options by name; any others are reported in a warning.
#[allow(clippy::too_many_arguments)]
pub fn build(
    py: Python<'_>, kind: Kind, fun: &Bound<'_, PyAny>, t0: f64, y0: &Bound<'_, PyAny>, t_bound: f64,
    vectorized: bool, args: Vec<Py<PyAny>>, opts: &Bound<'_, PyDict>,
) -> PMFResult<Native> {
    if !t0.is_finite() {
        return Err(PMFError::value("`t0` must be finite."));
    }
    if t_bound.is_nan() {
        return Err(PMFError::value("`t_bound` must not be NaN."));
    }
    let extra: Bound<'_, PyDict> = PyDict::new(py);
    for (k, v) in opts.iter() {
        let name: String = k.extract()?;
        if !kind.options().contains(&name.as_str()) {
            extra.set_item(k, v)?;
        }
    }
    warn_extraneous(py, Some(&extra))?;
    match initial_state(py, y0)? {
        Data::Real(y) => Ok(Native::Real(build_typed(py, kind, fun, t0, y, t_bound, vectorized, args, opts)?)),
        Data::Complex(y) => Ok(Native::Complex(build_typed(py, kind, fun, t0, y, t_bound, vectorized, args, opts)?)),
    }
}

#[allow(clippy::too_many_arguments)]
fn build_typed<S: Scalar>(
    py: Python<'_>, kind: Kind, fun: &Bound<'_, PyAny>, t0: f64, y0: Vec<S>, t_bound: f64, vectorized: bool,
    args: Vec<Py<PyAny>>, opts: &Bound<'_, PyDict>,
) -> PMFResult<Driver<S>> {
    let n: usize = y0.len();
    let default_rtol = pyo3::types::PyFloat::new(py, 1e-3).into_any();
    let default_atol = pyo3::types::PyFloat::new(py, 1e-6).into_any();
    let rtol = option(opts, "rtol")?.unwrap_or(default_rtol);
    let atol = option(opts, "atol")?.unwrap_or(default_atol);
    let tol = tolerances(py, &rtol, &atol, n)?;
    let max_step: f64 = max_step(option_f64(opts, "max_step")?.unwrap_or(f64::INFINITY))?;
    let first: Option<f64> = first_step(option_f64(opts, "first_step")?, t0, t_bound)?;
    let direction: f64 = if t_bound >= t0 { 1.0 } else { -1.0 };

    let mut problem = Problem { fun: fun.clone().unbind(), args, vectorized, n, jac: None, nfev: 0, njev: 0 };
    let core: Box<dyn Core<S>> = match kind {
        Kind::Rk(method) => {
            let mut sys = problem.bind(py);
            let f0: Vec<S> = sys.rhs(t0, &y0)?;
            let h_abs: f64 = match first {
                Some(h) => h,
                None => initial_step(&mut sys, t0, &y0, &f0, t_bound, direction, method.err_order(), &tol)?,
            };
            Box::new(Rk::new(method, t0, y0, f0, t_bound, tol, max_step, h_abs))
        }
        Kind::Radau | Kind::Bdf => {
            let groups: Groups = sparsity_groups(py, option(opts, "jac_sparsity")?.as_ref(), n)?;
            let (jac, jac_fun): (Jac<S>, Option<Py<PyAny>>) = Jac::parse(py, option(opts, "jac")?.as_ref(), n, groups)?;
            problem.jac = jac_fun;
            let mut sys = problem.bind(py);
            if kind == Kind::Radau {
                Box::new(Radau::new(&mut sys, t0, y0, t_bound, tol, max_step, first, jac)?)
            } else {
                Box::new(Bdf::new(&mut sys, t0, y0, t_bound, tol, max_step, first, jac)?)
            }
        }
        Kind::Lsoda => {
            let band = |key: &str| -> PMFResult<Option<usize>> {
                match option(opts, key)? {
                    None => Ok(None),
                    Some(v) => {
                        let k: i64 = v.extract().map_err(|_| PMFError::type_error(format!("`{key}` must be an integer.")))?;
                        if k < 0 {
                            return Err(PMFError::value(format!("`{key}` must be non-negative.")));
                        }
                        Ok(Some(k as usize))
                    }
                }
            };
            let (lband, uband): (Option<usize>, Option<usize>) = (band("lband")?, band("uband")?);
            let groups: Groups = match (lband, uband) {
                (None, None) => Groups::dense(n),
                (l, u) => Groups::banded(n, l.unwrap_or(n), u.unwrap_or(n)),
            };
            let (jac, jac_fun): (Jac<S>, Option<Py<PyAny>>) = Jac::parse(py, option(opts, "jac")?.as_ref(), n, groups)?;
            problem.jac = jac_fun;
            let min_step: f64 = option_f64(opts, "min_step")?.unwrap_or(0.0);
            if min_step.is_nan() || min_step < 0.0 {
                return Err(PMFError::value("`min_step` must be non-negative."));
            }
            let mut sys = problem.bind(py);
            Lsoda::boxed(&mut sys, t0, y0, t_bound, tol, max_step, min_step, first, jac)?
        }
    };
    Ok(Driver::new(core, problem, t0, t_bound))
}

//-----------------------------------------------------------------------------#
// ---- INTERPOLANTS, AS PYTHON SEES THEM
//-----------------------------------------------------------------------------#
/// An interpolant over real or complex states.
#[derive(Clone)]
pub enum AnySeg {
    Real(Segment<f64>),
    Complex(Segment<Complex64>),
}

/// `t` as times: one number, or a 1-D array.
fn times(py: Python<'_>, t: &Bound<'_, PyAny>) -> PMFResult<(Vec<f64>, bool)> {
    let arr: NdArray = read(py, t, "`t`")?;
    let ts: Vec<f64> = take(arr.data, "`t`")?;
    match arr.shape.len() {
        0 => Ok((ts, true)),
        1 => Ok((ts, false)),
        _ => Err(PMFError::value("`t` must be a number or a one-dimensional array.")),
    }
}

/// `pick(t, out)` evaluated at every time, as `(n,)` for one number and
/// `(n, m)` for `m` times. Each time's values go straight into its row of an
/// `(m, n)` buffer, which is then transposed; large requests run both passes
/// on the crate pool.
pub(crate) fn evaluate<'py, S, F>(py: Python<'py>, ts: &[f64], single: bool, n: usize, pick: F) -> PyResult<Bound<'py, PyAny>>
where
    S: Scalar,
    F: Fn(f64, &mut [S]) + Sync,
{
    if single {
        let mut v: Vec<S> = vec![S::ZERO; n];
        pick(ts[0], &mut v);
        return write(py, &v, &[n]);
    }
    let m: usize = ts.len();
    if n == 0 || m == 0 {
        return write(py, &Vec::<S>::new(), &[n, m]);
    }
    let mut rows: Vec<S> = vec![S::ZERO; n * m];
    let mut flat: Vec<S> = vec![S::ZERO; n * m];
    if n * m >= ODE_DENSE_PAR_MIN_ELEMS {
        py.detach(|| in_pool(|| {
            rows.par_chunks_mut(n).zip(ts.par_iter()).for_each(|(row, &t): (&mut [S], &f64)| pick(t, row));
            let rows: &[S] = &rows;
            flat.par_chunks_mut(m).enumerate().for_each(|(i, out): (usize, &mut [S])| {
                for (j, o) in out.iter_mut().enumerate() {
                    *o = rows[j * n + i];
                }
            });
        }));
    } else {
        for (row, &t) in rows.chunks_mut(n).zip(ts) {
            pick(t, row);
        }
        for (i, out) in flat.chunks_mut(m).enumerate() {
            for (j, o) in out.iter_mut().enumerate() {
                *o = rows[j * n + i];
            }
        }
    }
    write(py, &flat, &[n, m])
}

// PYTHON
//-----------------------------------------------------------------------------#
/// # Dense Output [DenseOutput]
/// A solver's interpolant over one step: call it with a time, or an array of
/// times, to get the solution there.
///
/// ## Description
/// The built-in solvers return one from `dense_output()`, and `OdeSolution`
/// is a sequence of them. Inside its step the interpolant is as accurate as
/// the method's dense output (order 3 for `RK23` and `BDF` at low orders, 4
/// for `RK45`, 7 for `DOP853`); outside it, it extrapolates.
///
/// To write an interpolant for a solver of your own, subclass it, call
/// `super().__init__(t_old, t)`, and implement `_call_impl(t)`, which gets a
/// NumPy array of times (0- or 1-D) and returns `(n,)` or `(n, m)` values.
///
/// ## Arguments
/// * `t_old` — Where the step starts.
/// * `t` — Where the step ends.
///
/// ## Methods
/// * `__call__(t)` — The solution at `t`: shape `(n,)` for a number, `(n, m)`
///                   for `m` times.
/// * `t_old`, `t` — The ends of the step.
/// * `t_min`, `t_max` — The same ends, in increasing order.
///
/// ## Returns
/// A callable interpolant.
///
/// ## Examples
/// ```
/// >>> import numpy as np
/// >>> from rustylab.integrate import RK45
///
/// >>> solver = RK45(lambda t, y: -y, 0.0, [1.0], 1.0)
/// >>> solver.step()
/// >>> sol = solver.dense_output()
/// >>> sol.t_old, bool(sol.t == solver.t)
/// (0.0, True)
/// >>> bool(np.allclose(sol(sol.t), solver.y))
/// True
/// >>> sol(np.array([0.0, 0.05])).shape
/// (1, 2)
/// ```
///
/// ## References
/// * [Solving Ordinary Differential Equations I, Sec. II.6](https://doi.org/10.1007/978-3-540-78862-1)
#[pyclass(subclass, dict, name = "DenseOutput", module = "rustylab.integrate")]
pub struct DenseOutput {
    t_old: f64,
    t: f64,
    seg: Option<AnySeg>,
}

impl DenseOutput {
    pub fn native(seg: AnySeg) -> Self {
        let (t_old, t): (f64, f64) = match &seg {
            AnySeg::Real(s) => (s.t_old, s.t),
            AnySeg::Complex(s) => (s.t_old, s.t),
        };
        Self { t_old, t, seg: Some(seg) }
    }

    pub fn seg(&self) -> Option<&AnySeg> {
        self.seg.as_ref()
    }
}

#[pymethods]
impl DenseOutput {
    #[new]
    #[pyo3(signature = (*_args, **_kwargs), text_signature = "(t_old, t)")]
    fn py_new(_args: &Bound<'_, PyTuple>, _kwargs: Option<&Bound<'_, PyDict>>) -> Self {
        Self { t_old: f64::NAN, t: f64::NAN, seg: None }
    }

    #[pyo3(signature = (t_old, t))]
    fn __init__(&mut self, t_old: f64, t: f64) {
        self.t_old = t_old;
        self.t = t;
    }

    #[getter]
    fn t_old(&self) -> f64 {
        self.t_old
    }

    #[setter]
    fn set_t_old(&mut self, v: f64) -> PMFResult<()> {
        self.writable()?;
        self.t_old = v;
        Ok(())
    }

    #[getter]
    fn t(&self) -> f64 {
        self.t
    }

    #[setter]
    fn set_t(&mut self, v: f64) -> PMFResult<()> {
        self.writable()?;
        self.t = v;
        Ok(())
    }

    #[getter]
    fn t_min(&self) -> f64 {
        self.t_old.min(self.t)
    }

    #[getter]
    fn t_max(&self) -> f64 {
        self.t_old.max(self.t)
    }

    fn __call__<'py>(slf: &Bound<'py, Self>, t: &Bound<'py, PyAny>) -> PMFResult<Bound<'py, PyAny>> {
        let py: Python<'py> = slf.py();
        let seg: Option<AnySeg> = slf.borrow().seg.clone();
        match seg {
            Some(AnySeg::Real(s)) => {
                let (ts, single) = times(py, t)?;
                Ok(evaluate(py, &ts, single, s.interp.len(), |x: f64, out: &mut [f64]| s.interp.eval(x, out))?)
            }
            Some(AnySeg::Complex(s)) => {
                let (ts, single) = times(py, t)?;
                Ok(evaluate(py, &ts, single, s.interp.len(), |x: f64, out: &mut [Complex64]| s.interp.eval(x, out))?)
            }
            None => {
                let arr: Bound<'py, PyAny> = match py.import("numpy") {
                    Ok(np) => np.getattr("asarray")?.call1((t,))?,
                    Err(_) => t.clone(),
                };
                if arr.hasattr("ndim")? && arr.getattr("ndim")?.extract::<usize>()? > 1 {
                    return Err(PMFError::value("`t` must be a number or a one-dimensional array."));
                }
                Ok(slf.call_method1("_call_impl", (arr,))?)
            }
        }
    }
}

impl DenseOutput {
    fn writable(&self) -> PMFResult<()> {
        if self.seg.is_some() {
            return Err(PMFError::attribute("The ends of a built-in interpolant are read-only."));
        }
        Ok(())
    }
}

//-----------------------------------------------------------------------------#
// ---- SOLVERS, AS PYTHON SEES THEM
//-----------------------------------------------------------------------------#

// PYTHON
//-----------------------------------------------------------------------------#
/// # ODE Solver Base Class [OdeSolver]
/// The interface every solver of `solve_ivp` has, and the base to subclass
/// for a solver of your own.
///
/// ## Description
/// A solver integrates `dy/dt = fun(t, y)` from `t0` towards `t_bound` one
/// step at a time: each `step()` advances `t` and `y` and updates `status`,
/// and `dense_output()` interpolates over the step just taken. The built-in
/// solvers (`RK23`, `RK45`, `DOP853`, `Radau`, `BDF`, `LSODA`) are its
/// subclasses, run natively; their state is read-only.
///
/// To write your own, subclass `OdeSolver` and:
///
/// * take `fun, t0, y0, t_bound, vectorized` (plus your options and
///   `**extraneous`) and call `super().__init__(fun, t0, y0, t_bound,
///   vectorized, support_complex)`;
/// * implement `_step_impl(self)`, which advances `self.t` and `self.y` and
///   returns `(success, message)`;
/// * implement `_dense_output_impl(self)`, which returns a `DenseOutput` over
///   the last step;
/// * evaluate the right-hand side through `self.fun(t, y)`, which counts the
///   calls in `nfev`.
///
/// `step()` handles the bookkeeping: `t_old`, `status`, and the corner cases
/// of an empty system or a zero-length interval. Such a class can be passed
/// to `solve_ivp` as `method`.
///
/// ## Arguments
/// * `fun` — The right-hand side, `fun(t, y)`, returning an array of shape
///           `(n,)`; with `vectorized=True`, `y` has shape `(n, k)` and so
///           must the result.
/// * `t0` — The initial time.
/// * `y0` — The initial state, shape `(n,)`.
/// * `t_bound` — The end of the interval; the solver never steps past it.
/// * `vectorized` — Whether `fun` takes several states at once.
/// * `support_complex` — Whether the solver accepts a complex `y0`
///                       (default: `False`).
///
/// ## Methods
/// * `step()` — Take one step; returns `None`, or a message when the step
///              failed.
/// * `dense_output()` — A `DenseOutput` over the last step.
/// * `fun(t, y)` — `fun` at one state, counted in `nfev`.
/// * `fun_single(t, y)`, `fun_vectorized(t, y)` — `fun` at one state of shape
///   `(n,)` or several of shape `(n, k)`, whatever `vectorized` is; not
///   counted.
/// * `n` — The number of equations.
/// * `status` — `'running'`, `'finished'` or `'failed'`.
/// * `t`, `y` — The current time and state.
/// * `t_old` — The time before the last step (`None` before the first).
/// * `step_size` — `|t - t_old|` (`None` before the first step).
/// * `t_bound`, `direction` — The end of the interval, and `±1` towards it.
/// * `nfev`, `njev`, `nlu` — Evaluations of `fun` and of the Jacobian, and
///   LU factorizations.
///
/// ## Returns
/// A solver positioned at `t0`.
///
/// ## Examples
/// ```
/// >>> import numpy as np
/// >>> from rustylab.integrate import OdeSolver, DenseOutput, solve_ivp
///
/// >>> class Euler(OdeSolver):
/// ...     def __init__(self, fun, t0, y0, t_bound, vectorized, h=0.01, **extraneous):
/// ...         super().__init__(fun, t0, y0, t_bound, vectorized)
/// ...         self.h = h
/// ...     def _step_impl(self):
/// ...         h = min(self.h, abs(self.t_bound - self.t)) * self.direction
/// ...         self.y_prev = self.y
/// ...         self.y = self.y + h * self.fun(self.t, self.y)
/// ...         self.t = self.t + h
/// ...         return True, None
/// ...     def _dense_output_impl(self):
/// ...         return Linear(self.t_old, self.t, self.y_prev, self.y)
/// >>> class Linear(DenseOutput):
/// ...     def __init__(self, t_old, t, y_old, y):
/// ...         super().__init__(t_old, t)
/// ...         self.y_old, self.y = y_old, y
/// ...     def _call_impl(self, t):
/// ...         w = (t - self.t_old) / (self.t - self.t_old)
/// ...         return np.add.outer(self.y_old, 0 * w) + np.multiply.outer(self.y - self.y_old, w)
///
/// >>> res = solve_ivp(lambda t, y: -y, (0, 1), [1.0], method=Euler)
/// >>> res.status, round(float(res.y[0, -1]), 4)
/// (0, 0.366)
/// ```
///
/// ## References
/// * [Solving Ordinary Differential Equations I](https://doi.org/10.1007/978-3-540-78862-1)
#[pyclass(subclass, dict, name = "OdeSolver", module = "rustylab.integrate")]
pub struct OdeSolver {
    native: Option<Native>,
    // The state of a solver written in Python
    fun: Option<Py<PyAny>>,
    t: f64,
    y: Option<Py<PyAny>>,
    t_old: Option<f64>,
    t_bound: f64,
    direction: f64,
    vectorized: bool,
    complex: bool,
    n: usize,
    status: String,
    nfev: usize,
    njev: usize,
    nlu: usize,
}

impl OdeSolver {
    pub fn from_native(native: Native) -> Self {
        Self {
            native: Some(native), fun: None, t: f64::NAN, y: None, t_old: None, t_bound: f64::NAN, direction: 1.0,
            vectorized: false, complex: false, n: 0, status: "running".into(), nfev: 0, njev: 0, nlu: 0,
        }
    }

    pub fn native_mut(&mut self) -> Option<&mut Native> {
        self.native.as_mut()
    }

    fn python_side(&self, what: &str) -> PMFResult<()> {
        if self.native.is_some() {
            return Err(PMFError::attribute(format!("`{what}` of a built-in solver is read-only.")));
        }
        Ok(())
    }

    /// The user's `fun`, its extra arguments, whether it is vectorized, `n`,
    /// and whether the states are complex.
    fn rhs_spec(&self, py: Python<'_>) -> PMFResult<RhsSpec> {
        match &self.native {
            Some(nat) => Ok(on_native!(nat, d => (
                d.problem.fun.clone_ref(py),
                d.problem.args.iter().map(|a: &Py<PyAny>| a.clone_ref(py)).collect(),
                d.problem.vectorized,
                d.problem.n,
                matches!(nat, Native::Complex(_)),
            ))),
            None => {
                let fun: Py<PyAny> = self.fun.as_ref()
                    .ok_or_else(|| PMFError::runtime("The solver was not initialized: call `OdeSolver.__init__`."))?
                    .clone_ref(py);
                Ok((fun, vec![], self.vectorized, self.n, self.complex))
            }
        }
    }
}

/// What `call_rhs` needs: `fun`, its extra arguments, whether it is
/// vectorized, `n`, and whether the states are complex.
type RhsSpec = (Py<PyAny>, Vec<Py<PyAny>>, bool, usize, bool);

/// `fun(t, y)` for states `y` of shape `(n,)` (`many = false`) or `(n, k)`,
/// whatever `fun` is vectorized or not; returned in the same shape.
fn call_rhs<'py>(
    py: Python<'py>, spec: RhsSpec, t: f64, y: &Bound<'py, PyAny>, many: bool,
) -> PMFResult<Bound<'py, PyAny>> {
    let (fun, args, vectorized, n, complex) = spec;
    let arr: NdArray = read(py, y, "`y`")?;
    let k: usize = if many {
        match arr.shape.as_slice() {
            [rows, k] if *rows == n => *k,
            _ => return Err(PMFError::value(format!("`y` must have shape ({n}, k)."))),
        }
    } else {
        if arr.shape != [n] {
            return Err(PMFError::value(format!("`y` must have shape ({n},).")));
        }
        1
    };
    let fun: Bound<'py, PyAny> = fun.into_bound(py);
    let args: Vec<Bound<'py, PyAny>> = args.into_iter().map(|a: Py<PyAny>| a.into_bound(py)).collect();
    let call = |state: Bound<'py, PyAny>| -> PyResult<Bound<'py, PyAny>> {
        let mut items: Vec<Bound<'py, PyAny>> = vec![pyo3::types::PyFloat::new(py, t).into_any(), state];
        items.extend(args.iter().cloned());
        fun.call1(PyTuple::new(py, items)?)
    };
    macro_rules! go {
        ($s:ty) => {{
            let flat: Vec<$s> = take(arr.data, "`y`")?;
            let cols: Vec<Vec<$s>> = if vectorized {
                let out: Bound<'py, PyAny> = call(write(py, &flat, &[n, k])?)?;
                columns_py::<$s>(py, &out, n, k)?
            } else {
                (0..k)
                    .map(|j: usize| -> PMFResult<Vec<$s>> {
                        let col: Vec<$s> = (0..n).map(|i: usize| flat[i * k + j]).collect();
                        let out: Bound<'py, PyAny> = call(write(py, &col, &[n])?)?;
                        Ok(columns_py::<$s>(py, &out, n, 1)?.pop().expect("one column"))
                    })
                    .collect::<PMFResult<_>>()?
            };
            if !many {
                return Ok(write(py, &cols[0], &[n])?);
            }
            let mut out: Vec<$s> = vec![<$s as Scalar>::ZERO; n * k];
            for (j, c) in cols.iter().enumerate() {
                for (i, &v) in c.iter().enumerate() {
                    out[i * k + j] = v;
                }
            }
            Ok(write(py, &out, &[n, k])?)
        }};
    }
    if complex { go!(Complex64) } else { go!(f64) }
}

#[pymethods]
impl OdeSolver {
    #[new]
    #[pyo3(signature = (*_args, **_kwargs), text_signature = "(fun, t0, y0, t_bound, vectorized, support_complex=False)")]
    fn py_new(_args: &Bound<'_, PyTuple>, _kwargs: Option<&Bound<'_, PyDict>>) -> Self {
        Self {
            native: None, fun: None, t: f64::NAN, y: None, t_old: None, t_bound: f64::NAN, direction: 1.0,
            vectorized: false, complex: false, n: 0, status: "running".into(), nfev: 0, njev: 0, nlu: 0,
        }
    }

    #[pyo3(signature = (fun, t0, y0, t_bound, vectorized, support_complex = false))]
    #[allow(clippy::too_many_arguments)]
    fn __init__(
        &mut self, py: Python<'_>, fun: Bound<'_, PyAny>, t0: f64, y0: &Bound<'_, PyAny>, t_bound: f64,
        vectorized: bool, support_complex: bool,
    ) -> PMFResult<()> {
        let data: Data = initial_state(py, y0)?;
        let (y, complex): (Bound<'_, PyAny>, bool) = match data {
            Data::Real(v) => (write(py, &v, &[v.len()])?, false),
            Data::Complex(_) if !support_complex => {
                return Err(PMFError::value("`y0` is complex, but this solver supports real values only."));
            }
            Data::Complex(v) => (write(py, &v, &[v.len()])?, true),
        };
        self.n = y.len()?;
        self.fun = Some(fun.unbind());
        self.t = t0;
        self.y = Some(y.unbind());
        self.t_old = None;
        self.t_bound = t_bound;
        self.direction = if t_bound >= t0 { 1.0 } else { -1.0 };
        self.vectorized = vectorized;
        self.complex = complex;
        self.status = "running".into();
        self.nfev = 0;
        self.njev = 0;
        self.nlu = 0;
        Ok(())
    }

    #[getter]
    fn n(&self) -> usize {
        match &self.native {
            Some(nat) => on_native!(nat, d => d.n()),
            None => self.n,
        }
    }

    #[getter]
    fn status(&self) -> String {
        match &self.native {
            Some(nat) => on_native!(nat, d => d.status.name().to_string()),
            None => self.status.clone(),
        }
    }

    #[setter]
    fn set_status(&mut self, v: String) -> PMFResult<()> {
        self.python_side("status")?;
        self.status = v;
        Ok(())
    }

    #[getter]
    fn t(&self) -> f64 {
        match &self.native {
            Some(nat) => on_native!(nat, d => d.t),
            None => self.t,
        }
    }

    #[setter]
    fn set_t(&mut self, v: f64) -> PMFResult<()> {
        self.python_side("t")?;
        self.t = v;
        Ok(())
    }

    #[getter]
    fn y<'py>(&self, py: Python<'py>) -> PMFResult<Bound<'py, PyAny>> {
        match &self.native {
            Some(nat) => Ok(on_native!(nat, d => write(py, d.y(), &[d.n()])?)),
            None => Ok(self.y.as_ref().map(|y: &Py<PyAny>| y.bind(py).clone()).unwrap_or_else(|| py.None().into_bound(py))),
        }
    }

    #[setter]
    fn set_y(&mut self, v: Py<PyAny>) -> PMFResult<()> {
        self.python_side("y")?;
        self.y = Some(v);
        Ok(())
    }

    #[getter]
    fn t_old(&self) -> Option<f64> {
        match &self.native {
            Some(nat) => on_native!(nat, d => d.t_old),
            None => self.t_old,
        }
    }

    #[setter]
    fn set_t_old(&mut self, v: Option<f64>) -> PMFResult<()> {
        self.python_side("t_old")?;
        self.t_old = v;
        Ok(())
    }

    #[getter]
    fn step_size(&self) -> Option<f64> {
        self.t_old().map(|t_old: f64| (self.t() - t_old).abs())
    }

    #[getter]
    fn t_bound(&self) -> f64 {
        match &self.native {
            Some(nat) => on_native!(nat, d => d.t_bound),
            None => self.t_bound,
        }
    }

    #[getter]
    fn direction(&self) -> f64 {
        match &self.native {
            Some(nat) => on_native!(nat, d => d.direction),
            None => self.direction,
        }
    }

    #[getter]
    fn vectorized(&self) -> bool {
        match &self.native {
            Some(nat) => on_native!(nat, d => d.problem.vectorized),
            None => self.vectorized,
        }
    }

    #[getter]
    fn nfev(&self) -> usize {
        match &self.native {
            Some(nat) => on_native!(nat, d => d.problem.nfev),
            None => self.nfev,
        }
    }

    #[setter]
    fn set_nfev(&mut self, v: usize) -> PMFResult<()> {
        self.python_side("nfev")?;
        self.nfev = v;
        Ok(())
    }

    #[getter]
    fn njev(&self) -> usize {
        match &self.native {
            Some(nat) => on_native!(nat, d => d.problem.njev),
            None => self.njev,
        }
    }

    #[setter]
    fn set_njev(&mut self, v: usize) -> PMFResult<()> {
        self.python_side("njev")?;
        self.njev = v;
        Ok(())
    }

    #[getter]
    fn nlu(&self) -> usize {
        match &self.native {
            Some(nat) => on_native!(nat, d => d.core.nlu()),
            None => self.nlu,
        }
    }

    #[setter]
    fn set_nlu(&mut self, v: usize) -> PMFResult<()> {
        self.python_side("nlu")?;
        self.nlu = v;
        Ok(())
    }

    /// `fun(t, y)` at one state, counted in `nfev`.
    fn fun<'py>(slf: &Bound<'py, Self>, t: f64, y: &Bound<'py, PyAny>) -> PMFResult<Bound<'py, PyAny>> {
        let py: Python<'py> = slf.py();
        let spec = slf.borrow().rhs_spec(py)?;
        {
            let mut me = slf.borrow_mut();
            match me.native.as_mut() {
                Some(nat) => on_native!(nat, d => d.problem.nfev += 1),
                None => me.nfev += 1,
            }
        }
        call_rhs(py, spec, t, y, false)
    }

    /// `fun(t, y)` at one state of shape `(n,)`.
    fn fun_single<'py>(slf: &Bound<'py, Self>, t: f64, y: &Bound<'py, PyAny>) -> PMFResult<Bound<'py, PyAny>> {
        let py: Python<'py> = slf.py();
        let spec = slf.borrow().rhs_spec(py)?;
        call_rhs(py, spec, t, y, false)
    }

    /// `fun(t, y)` at several states, `y` of shape `(n, k)`.
    fn fun_vectorized<'py>(slf: &Bound<'py, Self>, t: f64, y: &Bound<'py, PyAny>) -> PMFResult<Bound<'py, PyAny>> {
        let py: Python<'py> = slf.py();
        let spec = slf.borrow().rhs_spec(py)?;
        call_rhs(py, spec, t, y, true)
    }

    /// Take one step; `None`, or a message when it failed.
    fn step(slf: &Bound<'_, Self>) -> PMFResult<Option<String>> {
        let py: Python<'_> = slf.py();
        {
            let mut me = slf.borrow_mut();
            if let Some(nat) = me.native.as_mut() {
                return on_native!(nat, d => d.step(py));
            }
            if me.status != "running" {
                return Err(PMFError::runtime("The solver has already finished or failed; it cannot take another step."));
            }
            if me.n == 0 || me.t == me.t_bound {
                me.t_old = Some(me.t);
                me.t = me.t_bound;
                me.status = "finished".into();
                return Ok(None);
            }
        }
        let t: f64 = slf.borrow().t;
        let out: Bound<'_, PyAny> = slf.call_method0("_step_impl")?;
        let (success, message): (bool, Option<String>) = out.extract().map_err(|_| {
            PMFError::type_error("`_step_impl` must return a tuple (success, message).")
        })?;
        let mut me = slf.borrow_mut();
        if !success {
            me.status = "failed".into();
        } else {
            me.t_old = Some(t);
            if me.direction * (me.t - me.t_bound) >= 0.0 {
                me.status = "finished".into();
            }
        }
        Ok(message)
    }

    /// A `DenseOutput` over the last step.
    fn dense_output<'py>(slf: &Bound<'py, Self>) -> PMFResult<Bound<'py, PyAny>> {
        let py: Python<'py> = slf.py();
        {
            let mut me = slf.borrow_mut();
            if let Some(nat) = me.native.as_mut() {
                let seg: AnySeg = match nat {
                    Native::Real(d) => AnySeg::Real(d.dense(py)?),
                    Native::Complex(d) => AnySeg::Complex(d.dense(py)?),
                };
                return Ok(Bound::new(py, DenseOutput::native(seg))?.into_any());
            }
        }
        let (t_old, t, n, y): (Option<f64>, f64, usize, Option<Py<PyAny>>) = {
            let me = slf.borrow();
            (me.t_old, me.t, me.n, me.y.as_ref().map(|y: &Py<PyAny>| y.clone_ref(py)))
        };
        let Some(t_old) = t_old else {
            return Err(PMFError::runtime("Dense output is available only after a successful step."));
        };
        if n == 0 || t == t_old {
            let y: Bound<'py, PyAny> = y.map(|y: Py<PyAny>| y.into_bound(py)).unwrap_or_else(|| py.None().into_bound(py));
            let seg: AnySeg = match read(py, &y, "`y`")?.data {
                Data::Real(v) => AnySeg::Real(Segment { t_old, t, interp: Arc::new(Constant { y: v }) }),
                Data::Complex(v) => AnySeg::Complex(Segment { t_old, t, interp: Arc::new(Constant { y: v }) }),
            };
            return Ok(Bound::new(py, DenseOutput::native(seg))?.into_any());
        }
        Ok(slf.call_method0("_dense_output_impl")?)
    }
}

//-----------------------------------------------------------------------------#
// ---- THE BUILT-IN SOLVERS
//-----------------------------------------------------------------------------#
/// A built-in solver's class: `$opts` is the list of its options as named
/// arguments, gathered into the dict `build` reads.
macro_rules! native_solver {
    ($ty:ident, $name:literal, $kind:expr, $sig:literal, ($($opt:ident : $t:ty = $default:expr),*)) => {
        #[pymethods]
        impl $ty {
            #[new]
            #[pyo3(signature = (fun, t0, y0, t_bound, $($opt = $default,)* vectorized = false, **extraneous), text_signature = $sig)]
            #[allow(clippy::too_many_arguments)]
            fn py_new(
                py: Python<'_>, fun: Bound<'_, PyAny>, t0: f64, y0: Bound<'_, PyAny>, t_bound: f64,
                $($opt: $t,)* vectorized: bool, extraneous: Option<Bound<'_, PyDict>>,
            ) -> PMFResult<PyClassInitializer<Self>> {
                let opts: Bound<'_, PyDict> = PyDict::new(py);
                $(opts.set_item(stringify!($opt), $opt)?;)*
                if let Some(extra) = extraneous {
                    for (k, v) in extra.iter() {
                        opts.set_item(k, v)?;
                    }
                }
                let native: Native = build(py, $kind, &fun, t0, &y0, t_bound, vectorized, vec![], &opts)?;
                Ok(PyClassInitializer::from(OdeSolver::from_native(native)).add_subclass($ty))
            }

            #[pyo3(signature = (*_args, **_kwargs))]
            fn __init__(&self, _args: &Bound<'_, PyTuple>, _kwargs: Option<&Bound<'_, PyDict>>) {}
        }
    };
}

// PYTHON
//-----------------------------------------------------------------------------#
/// # Bogacki-Shampine 3(2) [RK23]
/// An explicit Runge-Kutta solver of order 3, for non-stiff problems at
/// modest accuracy.
///
/// ## Description
/// Each step costs three evaluations of `fun` (the fourth is reused by the
/// next step), and its error is estimated from the embedded 2nd-order
/// formula; the step is accepted when the RMS norm of the error, each
/// component scaled by `atol + rtol * |y|`, is at most 1. The dense output is
/// the cubic Hermite interpolant through the ends of the step. It can be
/// applied in the complex domain.
///
/// ## Arguments
/// * `fun` — The right-hand side, `fun(t, y)`.
/// * `t0` — The initial time.
/// * `y0` — The initial state, shape `(n,)`; complex for a complex problem.
/// * `t_bound` — The end of the interval.
/// * `max_step` — The largest step allowed (default: `inf`).
/// * `rtol` — Relative tolerance, a number or an array of shape `(n,)`
///            (default: `1e-3`).
/// * `atol` — Absolute tolerance, a number or an array of shape `(n,)`
///            (default: `1e-6`).
/// * `vectorized` — Whether `fun` takes states of shape `(n, k)` (default:
///                  `False`).
/// * `first_step` — The first step to try; `None` picks one (default: `None`).
/// * `extraneous` — Any other keyword; ignored with a warning.
///
/// ## Returns
/// A solver, an `OdeSolver`, positioned at `t0`.
///
/// ## Examples
/// ```
/// >>> from rustylab.integrate import RK23
///
/// >>> solver = RK23(lambda t, y: -2 * y, 0.0, [1.0], 1.0)
/// >>> while solver.status == 'running':
/// ...     solver.step()
/// >>> solver.status, round(float(solver.y[0]), 3)
/// ('finished', 0.135)
/// ```
///
/// ## References
/// * [A 3(2) pair of Runge-Kutta formulas](https://doi.org/10.1016/0893-9659(89)90079-7)
#[pyclass(extends = OdeSolver, name = "RK23", module = "rustylab.integrate")]
pub struct RK23;
native_solver!(RK23, "RK23", Kind::Rk(Method::Rk23),
    "(fun, t0, y0, t_bound, max_step=inf, rtol=0.001, atol=1e-06, vectorized=False, first_step=None, **extraneous)",
    (max_step: f64 = f64::INFINITY, rtol: Option<Bound<'_, PyAny>> = None, atol: Option<Bound<'_, PyAny>> = None,
     first_step: Option<f64> = None));

/// # Dormand-Prince 5(4) [RK45]
/// An explicit Runge-Kutta solver of order 5, the default of `solve_ivp`, for
/// non-stiff problems.
///
/// ## Description
/// Each step costs six evaluations of `fun` (the seventh is reused by the
/// next step), and its error is estimated from the embedded 4th-order
/// formula; the step is accepted when the RMS norm of the error, each
/// component scaled by `atol + rtol * |y|`, is at most 1. The dense output is
/// the 4th-order interpolant of Hairer, Nørsett and Wanner. It can be applied
/// in the complex domain.
///
/// ## Arguments
/// * `fun` — The right-hand side, `fun(t, y)`.
/// * `t0` — The initial time.
/// * `y0` — The initial state, shape `(n,)`; complex for a complex problem.
/// * `t_bound` — The end of the interval.
/// * `max_step` — The largest step allowed (default: `inf`).
/// * `rtol` — Relative tolerance, a number or an array of shape `(n,)`
///            (default: `1e-3`).
/// * `atol` — Absolute tolerance, a number or an array of shape `(n,)`
///            (default: `1e-6`).
/// * `vectorized` — Whether `fun` takes states of shape `(n, k)` (default:
///                  `False`).
/// * `first_step` — The first step to try; `None` picks one (default: `None`).
/// * `extraneous` — Any other keyword; ignored with a warning.
///
/// ## Returns
/// A solver, an `OdeSolver`, positioned at `t0`.
///
/// ## Examples
/// ```
/// >>> from rustylab.integrate import RK45
///
/// >>> solver = RK45(lambda t, y: [y[1], -y[0]], 0.0, [0.0, 1.0], 3.0, rtol=1e-8, atol=1e-10)
/// >>> while solver.status == 'running':
/// ...     solver.step()
/// >>> round(float(solver.y[0]), 6), round(float(solver.y[1]), 6)
/// (0.14112, -0.989992)
/// ```
///
/// ## References
/// * [A family of embedded Runge-Kutta formulae](https://doi.org/10.1016/0771-050X(80)90013-3)
/// * [Solving Ordinary Differential Equations I, Sec. II.5-II.6](https://doi.org/10.1007/978-3-540-78862-1)
#[pyclass(extends = OdeSolver, name = "RK45", module = "rustylab.integrate")]
pub struct RK45;
native_solver!(RK45, "RK45", Kind::Rk(Method::Rk45),
    "(fun, t0, y0, t_bound, max_step=inf, rtol=0.001, atol=1e-06, vectorized=False, first_step=None, **extraneous)",
    (max_step: f64 = f64::INFINITY, rtol: Option<Bound<'_, PyAny>> = None, atol: Option<Bound<'_, PyAny>> = None,
     first_step: Option<f64> = None));

/// # Dormand-Prince 8(5,3) [DOP853]
/// An explicit Runge-Kutta solver of order 8, for non-stiff problems at high
/// accuracy.
///
/// ## Description
/// Each step costs twelve evaluations of `fun`. The error estimate blends a
/// 5th-order and a 3rd-order one, `|h| E5² / sqrt(E5² + 0.01 E3²)`, which is
/// reliable on both small and large steps. The dense output is of order 7 and
/// costs three more evaluations, made only when it is asked for. It can be
/// applied in the complex domain.
///
/// ## Arguments
/// * `fun` — The right-hand side, `fun(t, y)`.
/// * `t0` — The initial time.
/// * `y0` — The initial state, shape `(n,)`; complex for a complex problem.
/// * `t_bound` — The end of the interval.
/// * `max_step` — The largest step allowed (default: `inf`).
/// * `rtol` — Relative tolerance, a number or an array of shape `(n,)`
///            (default: `1e-3`).
/// * `atol` — Absolute tolerance, a number or an array of shape `(n,)`
///            (default: `1e-6`).
/// * `vectorized` — Whether `fun` takes states of shape `(n, k)` (default:
///                  `False`).
/// * `first_step` — The first step to try; `None` picks one (default: `None`).
/// * `extraneous` — Any other keyword; ignored with a warning.
///
/// ## Returns
/// A solver, an `OdeSolver`, positioned at `t0`.
///
/// ## Examples
/// ```
/// >>> import math
/// >>> from rustylab.integrate import DOP853
///
/// >>> solver = DOP853(lambda t, y: [y[1], -y[0]], 0.0, [0.0, 1.0], 10.0, rtol=1e-12, atol=1e-12)
/// >>> while solver.status == 'running':
/// ...     solver.step()
/// >>> abs(float(solver.y[0]) - math.sin(10.0)) < 1e-10
/// True
/// ```
///
/// ## References
/// * [Solving Ordinary Differential Equations I, Sec. II.10](https://doi.org/10.1007/978-3-540-78862-1)
/// * [High order embedded Runge-Kutta formulae](https://doi.org/10.1016/0771-050X(81)90010-3)
#[pyclass(extends = OdeSolver, name = "DOP853", module = "rustylab.integrate")]
pub struct DOP853;
native_solver!(DOP853, "DOP853", Kind::Rk(Method::Dop853),
    "(fun, t0, y0, t_bound, max_step=inf, rtol=0.001, atol=1e-06, vectorized=False, first_step=None, **extraneous)",
    (max_step: f64 = f64::INFINITY, rtol: Option<Bound<'_, PyAny>> = None, atol: Option<Bound<'_, PyAny>> = None,
     first_step: Option<f64> = None));

/// # Radau IIA of Order 5 [Radau]
/// An implicit Runge-Kutta solver of order 5, for stiff problems, accurate
/// even at tight tolerances.
///
/// ## Description
/// The three-stage Radau IIA collocation method, implemented as Hairer and
/// Wanner describe: the stage equations are solved by simplified Newton,
/// decoupled into one real and one complex linear system; the error estimate
/// comes from an embedded 3rd-order formula, filtered through the iteration
/// matrix so it stays meaningful for very stiff components; and the step size
/// follows Gustafsson's predictive controller. The Jacobian is recomputed
/// only when Newton converges slowly, and LU factorizations are reused while
/// the step size holds. The dense output is the collocation polynomial (order
/// 3). It can be applied in the complex domain.
///
/// ## Arguments
/// * `fun` — The right-hand side, `fun(t, y)`.
/// * `t0` — The initial time.
/// * `y0` — The initial state, shape `(n,)`; complex for a complex problem.
/// * `t_bound` — The end of the interval.
/// * `max_step` — The largest step allowed (default: `inf`).
/// * `rtol` — Relative tolerance, a number or an array of shape `(n,)`
///            (default: `1e-3`).
/// * `atol` — Absolute tolerance, a number or an array of shape `(n,)`
///            (default: `1e-6`).
/// * `jac` — The Jacobian `d fun / d y`: a function `jac(t, y)` returning an
///           `(n, n)` array or sparse matrix, a constant array or sparse
///           matrix, or `None` for finite differences (default: `None`). A
///           sparse Jacobian stays sparse, and the iteration matrices are
///           factored by a sparse LU.
/// * `jac_sparsity` — Which entries of the Jacobian may be nonzero, an
///                    `(n, n)` array or sparse matrix (whose stored nonzeros
///                    are the pattern); finite differences then perturb
///                    columns that share no row together, and the estimate is
///                    sparse (default: `None`).
/// * `vectorized` — Whether `fun` takes states of shape `(n, k)`, which makes
///                  each finite-difference Jacobian one call (default:
///                  `False`).
/// * `first_step` — The first step to try; `None` picks one (default: `None`).
/// * `extraneous` — Any other keyword; ignored with a warning.
///
/// ## Returns
/// A solver, an `OdeSolver`, positioned at `t0`.
///
/// ## Examples
/// ```
/// >>> import math
/// >>> from rustylab.integrate import Radau
///
/// >>> solver = Radau(lambda t, y: [-1e4 * (y[0] - math.cos(t))], 0.0, [0.0], 2.0)
/// >>> while solver.status == 'running':
/// ...     solver.step()
/// >>> abs(float(solver.y[0]) - math.cos(2.0)) < 1e-3, solver.njev >= 1
/// (True, True)
/// ```
///
/// ## References
/// * [Solving Ordinary Differential Equations II, Sec. IV.8](https://doi.org/10.1007/978-3-642-05221-7)
/// * [Sparse partial pivoting in time proportional to arithmetic operations](https://doi.org/10.1137/0909058)
#[pyclass(extends = OdeSolver, name = "Radau", module = "rustylab.integrate")]
pub struct RadauSolver;
native_solver!(RadauSolver, "Radau", Kind::Radau,
    "(fun, t0, y0, t_bound, max_step=inf, rtol=0.001, atol=1e-06, jac=None, jac_sparsity=None, vectorized=False, first_step=None, **extraneous)",
    (max_step: f64 = f64::INFINITY, rtol: Option<Bound<'_, PyAny>> = None, atol: Option<Bound<'_, PyAny>> = None,
     jac: Option<Bound<'_, PyAny>> = None, jac_sparsity: Option<Bound<'_, PyAny>> = None,
     first_step: Option<f64> = None));

/// # Backward Differentiation Formulas [BDF]
/// An implicit multistep solver of variable order 1 to 5, for stiff
/// problems.
///
/// ## Description
/// The numerical differentiation formulas of Shampine and Reichelt (the
/// method of MATLAB's `ode15s`), kept as backward differences on a
/// quasi-constant step: a change of step re-samples the differences on the
/// new grid. Each step solves for the correction to a predicted value by
/// simplified Newton; the order is raised or lowered after `order + 1` steps
/// of one size, to whichever would allow the largest step. The Jacobian is
/// recomputed only when Newton fails with the current one. The dense output
/// is the interpolating polynomial through the last `order + 1` values. It
/// can be applied in the complex domain.
///
/// ## Arguments
/// * `fun` — The right-hand side, `fun(t, y)`.
/// * `t0` — The initial time.
/// * `y0` — The initial state, shape `(n,)`; complex for a complex problem.
/// * `t_bound` — The end of the interval.
/// * `max_step` — The largest step allowed (default: `inf`).
/// * `rtol` — Relative tolerance, a number or an array of shape `(n,)`
///            (default: `1e-3`).
/// * `atol` — Absolute tolerance, a number or an array of shape `(n,)`
///            (default: `1e-6`).
/// * `jac` — The Jacobian `d fun / d y`: a function `jac(t, y)` returning an
///           `(n, n)` array or sparse matrix, a constant array or sparse
///           matrix, or `None` for finite differences (default: `None`). A
///           sparse Jacobian stays sparse, and the iteration matrices are
///           factored by a sparse LU.
/// * `jac_sparsity` — Which entries of the Jacobian may be nonzero, an
///                    `(n, n)` array or sparse matrix (whose stored nonzeros
///                    are the pattern); finite differences then perturb
///                    columns that share no row together, and the estimate is
///                    sparse (default: `None`).
/// * `vectorized` — Whether `fun` takes states of shape `(n, k)`, which makes
///                  each finite-difference Jacobian one call (default:
///                  `False`).
/// * `first_step` — The first step to try; `None` picks one (default: `None`).
/// * `extraneous` — Any other keyword; ignored with a warning.
///
/// ## Returns
/// A solver, an `OdeSolver`, positioned at `t0`.
///
/// ## Examples
/// ```
/// >>> from rustylab.integrate import BDF
///
/// >>> def robertson(t, y):
/// ...     return [-0.04 * y[0] + 1e4 * y[1] * y[2],
/// ...             0.04 * y[0] - 1e4 * y[1] * y[2] - 3e7 * y[1]**2,
/// ...             3e7 * y[1]**2]
/// >>> solver = BDF(robertson, 0.0, [1.0, 0.0, 0.0], 40.0, rtol=1e-6, atol=1e-10)
/// >>> while solver.status == 'running':
/// ...     solver.step()
/// >>> round(float(solver.y[0]), 4)
/// 0.7158
/// ```
///
/// ## References
/// * [The MATLAB ODE Suite](https://doi.org/10.1137/S1064827594276424)
/// * [Solving Ordinary Differential Equations II, Sec. III.5](https://doi.org/10.1007/978-3-642-05221-7)
/// * [Sparse partial pivoting in time proportional to arithmetic operations](https://doi.org/10.1137/0909058)
#[pyclass(extends = OdeSolver, name = "BDF", module = "rustylab.integrate")]
pub struct BdfSolver;
native_solver!(BdfSolver, "BDF", Kind::Bdf,
    "(fun, t0, y0, t_bound, max_step=inf, rtol=0.001, atol=1e-06, jac=None, jac_sparsity=None, vectorized=False, first_step=None, **extraneous)",
    (max_step: f64 = f64::INFINITY, rtol: Option<Bound<'_, PyAny>> = None, atol: Option<Bound<'_, PyAny>> = None,
     jac: Option<Bound<'_, PyAny>> = None, jac_sparsity: Option<Bound<'_, PyAny>> = None,
     first_step: Option<f64> = None));

/// # Adams/BDF with Automatic Stiffness Detection [LSODA]
/// A multistep solver that switches between nonstiff Adams methods and
/// stiff BDF methods as the problem demands.
///
/// ## Description
/// Petzold's method selection on Hindmarsh's Nordsieck-form multistep
/// methods: the Adams-Moulton formulas (orders 1 to 12), corrected by
/// functional iteration, while the problem is nonstiff, and the backward
/// differentiation formulas (orders 1 to 5), corrected by simplified Newton,
/// once stiffness limits the Adams step. The switch is made when the other
/// family would take a step several times larger. Step size and order are
/// adapted throughout; the dense output interpolates the Nordsieck history.
/// It can be applied in the complex domain.
///
/// ## Arguments
/// * `fun` — The right-hand side, `fun(t, y)`.
/// * `t0` — The initial time.
/// * `y0` — The initial state, shape `(n,)`; complex for a complex problem.
/// * `t_bound` — The end of the interval.
/// * `first_step` — The first step to try; `None` picks one (default: `None`).
/// * `min_step` — The smallest step allowed (default: `0.0`).
/// * `max_step` — The largest step allowed (default: `inf`).
/// * `rtol` — Relative tolerance, a number or an array of shape `(n,)`
///            (default: `1e-3`).
/// * `atol` — Absolute tolerance, a number or an array of shape `(n,)`
///            (default: `1e-6`).
/// * `jac` — The Jacobian `d fun / d y`: a function `jac(t, y)` returning an
///           `(n, n)` array (a sparse matrix is converted to a dense one),
///           or `None` for finite differences (default: `None`).
/// * `lband` — The Jacobian's lower bandwidth: entries `jac[i, j]` with
///             `i - j > lband` are zero, and finite differences use that
///             (default: `None`).
/// * `uband` — The Jacobian's upper bandwidth: entries with `j - i > uband`
///             are zero (default: `None`).
/// * `vectorized` — Whether `fun` takes states of shape `(n, k)` (default:
///                  `False`).
/// * `extraneous` — Any other keyword; ignored with a warning.
///
/// ## Returns
/// A solver, an `OdeSolver`, positioned at `t0`.
///
/// ## Examples
/// ```
/// >>> import math
/// >>> from rustylab.integrate import LSODA
///
/// >>> solver = LSODA(lambda t, y: [y[1], -y[0]], 0.0, [0.0, 1.0], 2.0, rtol=1e-8, atol=1e-10)
/// >>> while solver.status == 'running':
/// ...     solver.step()
/// >>> abs(float(solver.y[0]) - math.sin(2.0)) < 1e-6
/// True
/// ```
///
/// ## References
/// * [Automatic Selection of Methods for Solving Stiff and Nonstiff Systems of ODEs](https://doi.org/10.1137/0904010)
/// * [Description and Use of LSODE](https://ntrs.nasa.gov/citations/19940030753)
#[pyclass(extends = OdeSolver, name = "LSODA", module = "rustylab.integrate")]
pub struct LsodaSolver;
native_solver!(LsodaSolver, "LSODA", Kind::Lsoda,
    "(fun, t0, y0, t_bound, first_step=None, min_step=0.0, max_step=inf, rtol=0.001, atol=1e-06, jac=None, lband=None, uband=None, vectorized=False, **extraneous)",
    (first_step: Option<f64> = None, min_step: f64 = 0.0, max_step: f64 = f64::INFINITY,
     rtol: Option<Bound<'_, PyAny>> = None, atol: Option<Bound<'_, PyAny>> = None,
     jac: Option<Bound<'_, PyAny>> = None, lband: Option<i64> = None, uband: Option<i64> = None));

/// The built-in method a class object stands for, if it is one of them.
pub fn kind_of_class(py: Python<'_>, cls: &Bound<'_, PyAny>) -> Option<Kind> {
    let is = |t: Bound<'_, PyType>| cls.is(&t);
    if is(py.get_type::<RK23>()) {
        Some(Kind::Rk(Method::Rk23))
    } else if is(py.get_type::<RK45>()) {
        Some(Kind::Rk(Method::Rk45))
    } else if is(py.get_type::<DOP853>()) {
        Some(Kind::Rk(Method::Dop853))
    } else if is(py.get_type::<RadauSolver>()) {
        Some(Kind::Radau)
    } else if is(py.get_type::<BdfSolver>()) {
        Some(Kind::Bdf)
    } else if is(py.get_type::<LsodaSolver>()) {
        Some(Kind::Lsoda)
    } else {
        None
    }
}

//-----------------------------------------------------------------------------#
// ---- A SEQUENCE OF INTERPOLANTS
//-----------------------------------------------------------------------------#

// RUST
//-----------------------------------------------------------------------------#
/// The interpolants of a run, when they are all built-in.
pub enum AnySegs {
    Real(Vec<Segment<f64>>),
    Complex(Vec<Segment<Complex64>>),
}

// PYTHON
//-----------------------------------------------------------------------------#
/// # Continuous ODE Solution [OdeSolution]
/// The solution of an ODE over a whole run, pieced together from the
/// interpolants of its steps.
///
/// ## Description
/// `solve_ivp(..., dense_output=True)` returns one as `sol`. Calling it picks,
/// for each time, the step it falls in and evaluates that step's interpolant;
/// times before the first step or after the last are extrapolated from the
/// nearest one. At a time two steps share, the step that ends there is used,
/// or with `alt_segment=True` the one that starts there.
///
/// ## Arguments
/// * `ts` — The times between the interpolants, increasing or decreasing,
///          shape `(n_segments + 1,)`.
/// * `interpolants` — The `DenseOutput`s, one per segment.
/// * `alt_segment` — Pick the segment that starts at a shared time rather
///                   than the one that ends there (default: `False`).
///
/// ## Methods
/// * `__call__(t)` — The solution at `t`: shape `(n,)` for a number, `(n, m)`
///                   for `m` times.
/// * `t_min`, `t_max` — The span of the solution.
///
/// ## Returns
/// A callable continuous solution.
///
/// ## Examples
/// ```
/// >>> import math
/// >>> from rustylab.integrate import solve_ivp
///
/// >>> res = solve_ivp(lambda t, y: -y, (0, 2), [1.0], dense_output=True, rtol=1e-8, atol=1e-10)
/// >>> sol = res.sol
/// >>> sol.t_min, sol.t_max
/// (0.0, 2.0)
/// >>> abs(float(sol(0.5)[0]) - math.exp(-0.5)) < 1e-7
/// True
/// >>> sol([0.5, 1.5]).shape
/// (1, 2)
/// ```
///
/// ## References
/// * [Solving Ordinary Differential Equations I, Sec. II.6](https://doi.org/10.1007/978-3-540-78862-1)
#[pyclass(frozen, name = "OdeSolution", module = "rustylab.integrate")]
pub struct OdeSolution {
    /// The breakpoints, negated when they decrease, so the search is ascending.
    keys: Vec<f64>,
    descending: bool,
    interpolants: Vec<Py<PyAny>>,
    native: Option<AnySegs>,
    alt_segment: bool,
    /// The number of segments.
    count: usize,
}

impl OdeSolution {
    /// From breakpoints already checked: `count` segments, given as Python
    /// interpolants, as native ones, or both.
    pub fn assemble(
        ts: Vec<f64>, interpolants: Vec<Py<PyAny>>, native: Option<AnySegs>, alt_segment: bool, count: usize,
    ) -> Self {
        let descending: bool = ts.len() >= 2 && ts[ts.len() - 1] < ts[0];
        let keys: Vec<f64> = if descending { ts.iter().map(|t: &f64| -t).collect() } else { ts };
        Self { keys, descending, interpolants, native, alt_segment, count }
    }

    /// The segment `t` belongs to.
    fn segment(&self, t: f64) -> usize {
        let m: usize = self.count;
        let key: f64 = if self.descending { -t } else { t };
        // By default the first breakpoint at or past `t` closes its segment;
        // the alternative takes the last breakpoint at or before `t` as the
        // segment's start
        let idx: usize = if self.alt_segment {
            self.keys.partition_point(|&k: &f64| k <= key)
        } else {
            self.keys.partition_point(|&k: &f64| k < key)
        };
        idx.saturating_sub(1).min(m - 1)
    }

    fn ends(&self) -> (f64, f64) {
        let (a, b): (f64, f64) = (self.keys[0], self.keys[self.keys.len() - 1]);
        if self.descending { (-b, -a) } else { (a, b) }
    }
}

#[pymethods]
impl OdeSolution {
    #[new]
    #[pyo3(signature = (ts, interpolants, alt_segment = false))]
    fn py_new(py: Python<'_>, ts: &Bound<'_, PyAny>, interpolants: &Bound<'_, PyAny>, alt_segment: bool) -> PMFResult<Self> {
        let arr: NdArray = read(py, ts, "`ts`")?;
        let ts: Vec<f64> = take(arr.data, "`ts`")?;
        if arr.shape.len() != 1 || ts.len() < 2 {
            return Err(PMFError::value("`ts` must be one-dimensional, with at least two times."));
        }
        let up: bool = ts.windows(2).all(|w: &[f64]| w[0] < w[1]);
        let down: bool = ts.windows(2).all(|w: &[f64]| w[0] > w[1]);
        let single: bool = ts.len() == 2 && ts[0] == ts[1];
        if !(up || down || single) {
            return Err(PMFError::value("`ts` must be strictly increasing or strictly decreasing."));
        }
        let interps: Vec<Py<PyAny>> = interpolants.try_iter()?.map(|x| x.map(Bound::unbind)).collect::<PyResult<_>>()?;
        if interps.len() != ts.len() - 1 {
            return Err(PMFError::value("There must be one interpolant fewer than there are times in `ts`."));
        }
        // All built-in, of one kind: evaluate natively
        let mut real: Vec<Segment<f64>> = vec![];
        let mut cplx: Vec<Segment<Complex64>> = vec![];
        for obj in &interps {
            let Ok(d) = obj.bind(py).cast::<DenseOutput>() else {
                break;
            };
            match d.borrow().seg() {
                Some(AnySeg::Real(s)) => real.push(s.clone()),
                Some(AnySeg::Complex(s)) => cplx.push(s.clone()),
                None => break,
            }
        }
        let native: Option<AnySegs> = if real.len() == interps.len() {
            Some(AnySegs::Real(real))
        } else if cplx.len() == interps.len() {
            Some(AnySegs::Complex(cplx))
        } else {
            None
        };
        let count: usize = interps.len();
        Ok(Self::assemble(ts, interps, native, alt_segment, count))
    }

    #[getter]
    fn t_min(&self) -> f64 {
        self.ends().0
    }

    #[getter]
    fn t_max(&self) -> f64 {
        self.ends().1
    }

    fn __call__<'py>(&self, py: Python<'py>, t: &Bound<'py, PyAny>) -> PMFResult<Bound<'py, PyAny>> {
        let (ts, single) = times(py, t)?;
        match &self.native {
            Some(AnySegs::Real(segs)) => {
                let n: usize = segs[0].interp.len();
                Ok(evaluate(py, &ts, single, n, |x: f64, out: &mut [f64]| segs[self.segment(x)].interp.eval(x, out))?)
            }
            Some(AnySegs::Complex(segs)) => {
                let n: usize = segs[0].interp.len();
                Ok(evaluate(py, &ts, single, n, |x: f64, out: &mut [Complex64]| segs[self.segment(x)].interp.eval(x, out))?)
            }
            None => {
                // Interpolants written in Python: one call per time, the
                // results stacked as columns
                let vals: Vec<Bound<'py, PyAny>> = ts.iter()
                    .map(|&x: &f64| self.interpolants[self.segment(x)].bind(py).call1((x,)))
                    .collect::<PyResult<_>>()?;
                if single {
                    return Ok(vals.into_iter().next().expect("one time"));
                }
                match py.import("numpy") {
                    Ok(np) => Ok(np.getattr("stack")?.call1((vals, -1))?),
                    Err(_) => Ok(pyo3::types::PyList::new(py, vals)?.into_any()),
                }
            }
        }
    }
}
