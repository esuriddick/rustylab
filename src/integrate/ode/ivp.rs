//-----------------------------------------------------------------------------#
// ---- CRATES (PYTHON)
//-----------------------------------------------------------------------------#
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyDict, PyFloat, PyList, PyTuple, PyType};
use crate::pyerr::{PMFError, PMFResult};

//-----------------------------------------------------------------------------#
// ---- CRATES (RUST)
//-----------------------------------------------------------------------------#
use std::cell::RefCell;
use crate::constants::ROOT_RTOL_MIN;
use crate::integrate::arrays::{read, write, Data, NdArray};
use crate::integrate::ode::common::{Driver, Status};
use crate::integrate::ode::dense::Segment;
use crate::integrate::ode::scalar::Scalar;
use crate::integrate::ode::solver::{
    build, initial_state, kind_of_class, AnySegs, Kind, Native, OdeSolution, OdeSolver,
};
use crate::integrate::ode::system::take;
use crate::optimize::brentq::brentq_full;
use crate::utils::Complex64;

//-----------------------------------------------------------------------------#
// ---- solve_ivp
//-----------------------------------------------------------------------------#
// The driver steps a solver from `t0` to `tf` and records what was asked
// for: every step, or the solution at `t_eval` from each step's interpolant,
// the interpolants themselves, and the events.
//
// An event is a sign change of `event(t, y)` within a step, `(t_old, t]`: a
// zero at the end of a step counts there, and so is not found again as the
// next step's start. A zero at `t0` itself counts too, at `t0`, in the
// direction the function then moves. Its time is located on the step's interpolant by Brent's
// method to a few ulps. A terminal event ends the run at that time, after
// its count of occurrences, and drops any later root of the same step.

// RUST
//-----------------------------------------------------------------------------#
const SUCCESS: &str = "The integration reached the end of the interval.";
const TERMINATED: &str = "A terminal event stopped the integration.";

/// One step's interpolant: built in, or a Python `DenseOutput`.
enum Seg<S> {
    Native(Segment<S>),
    Python(Py<PyAny>),
}

impl<S: Scalar> Seg<S> {
    fn at(&self, py: Python<'_>, t: f64, n: usize) -> PMFResult<Vec<S>> {
        match self {
            Seg::Native(s) => Ok(s.at(t)),
            Seg::Python(obj) => {
                let out: Bound<'_, PyAny> = obj.bind(py).call1((t,))?;
                let arr: NdArray = read(py, &out, "The value a dense output returns")?;
                let v: Vec<S> = take(arr.data, "The value a dense output returns")?;
                if v.len() != n {
                    return Err(PMFError::value(format!("A dense output must return {n} values for one time.")));
                }
                Ok(v)
            }
        }
    }
}

/// A solver as the driver sees it.
trait Run<S: Scalar> {
    /// One step: the status after it, and the failure message if any.
    fn step(&mut self, py: Python<'_>) -> PMFResult<(Status, Option<String>)>;
    fn t(&self, py: Python<'_>) -> PMFResult<f64>;
    fn t_old(&self, py: Python<'_>) -> PMFResult<f64>;
    fn y(&self, py: Python<'_>) -> PMFResult<Vec<S>>;
    fn segment(&mut self, py: Python<'_>) -> PMFResult<Seg<S>>;
    fn counts(&self, py: Python<'_>) -> PMFResult<(usize, usize, usize)>;
}

impl<S: Scalar> Run<S> for Driver<S> {
    fn step(&mut self, py: Python<'_>) -> PMFResult<(Status, Option<String>)> {
        let msg: Option<String> = Driver::step(self, py)?;
        Ok((self.status, msg))
    }

    fn t(&self, _py: Python<'_>) -> PMFResult<f64> {
        Ok(self.t)
    }

    fn t_old(&self, _py: Python<'_>) -> PMFResult<f64> {
        Ok(self.t_old.expect("after a step"))
    }

    fn y(&self, _py: Python<'_>) -> PMFResult<Vec<S>> {
        Ok(Driver::y(self).to_vec())
    }

    fn segment(&mut self, py: Python<'_>) -> PMFResult<Seg<S>> {
        Ok(Seg::Native(self.dense(py)?))
    }

    fn counts(&self, _py: Python<'_>) -> PMFResult<(usize, usize, usize)> {
        Ok((self.problem.nfev, self.problem.njev, self.core.nlu()))
    }
}

/// A solver written in Python: an `OdeSolver` instance.
struct PyRun<'py> {
    obj: Bound<'py, PyAny>,
}

impl<S: Scalar> Run<S> for PyRun<'_> {
    fn step(&mut self, _py: Python<'_>) -> PMFResult<(Status, Option<String>)> {
        let msg: Option<String> = self.obj.call_method0("step")?.extract()?;
        let status: String = self.obj.getattr("status")?.extract()?;
        let status: Status = match status.as_str() {
            "running" => Status::Running,
            "finished" => Status::Finished,
            "failed" => Status::Failed,
            other => return Err(PMFError::value(format!("A solver's status must be 'running', 'finished' or 'failed', not {other:?}."))),
        };
        Ok((status, msg))
    }

    fn t(&self, _py: Python<'_>) -> PMFResult<f64> {
        Ok(self.obj.getattr("t")?.extract()?)
    }

    fn t_old(&self, _py: Python<'_>) -> PMFResult<f64> {
        Ok(self.obj.getattr("t_old")?.extract()?)
    }

    fn y(&self, py: Python<'_>) -> PMFResult<Vec<S>> {
        let arr: NdArray = read(py, &self.obj.getattr("y")?, "The solver's `y`")?;
        take(arr.data, "The solver's `y`")
    }

    fn segment(&mut self, _py: Python<'_>) -> PMFResult<Seg<S>> {
        Ok(Seg::Python(self.obj.call_method0("dense_output")?.unbind()))
    }

    fn counts(&self, _py: Python<'_>) -> PMFResult<(usize, usize, usize)> {
        let get = |k: &str| -> PMFResult<usize> { Ok(self.obj.getattr(k)?.extract()?) };
        Ok((get("nfev")?, get("njev")?, get("nlu")?))
    }
}

/// An event function with its settings.
struct Event<'py> {
    func: Bound<'py, PyAny>,
    /// Occurrences that end the run; 0 for never.
    terminal: usize,
    direction: f64,
}

impl<'py> Event<'py> {
    fn read(func: Bound<'py, PyAny>) -> PMFResult<Self> {
        if !func.is_callable() {
            return Err(PMFError::type_error("Every event must be callable."));
        }
        let terminal: usize = match func.getattr_opt("terminal")? {
            None => 0,
            Some(v) if v.is_instance_of::<PyBool>() => usize::from(v.extract::<bool>()?),
            Some(v) => {
                let k: i64 = v.extract().map_err(|_| PMFError::type_error("An event's `terminal` must be a bool or an int."))?;
                if k < 0 {
                    return Err(PMFError::value("An event's `terminal` must be non-negative."));
                }
                k as usize
            }
        };
        let direction: f64 = match func.getattr_opt("direction")? {
            None => 0.0,
            Some(v) => v.extract().map_err(|_| PMFError::type_error("An event's `direction` must be a number."))?,
        };
        Ok(Self { func, terminal, direction })
    }

    fn value<S: Scalar>(&self, py: Python<'py>, t: f64, y: &[S], args: &[Bound<'py, PyAny>]) -> PMFResult<f64> {
        let mut items: Vec<Bound<'py, PyAny>> = vec![PyFloat::new(py, t).into_any(), write(py, y, &[y.len()])?];
        items.extend(args.iter().cloned());
        let v: Bound<'py, PyAny> = self.func.call1(PyTuple::new(py, items)?)?;
        v.extract::<f64>().map_err(|_| PMFError::type_error("An event function must return a number."))
    }

    /// Whether the change from `g_old` to `g_new` is a crossing this event
    /// watches for; `first` for the run's first step, whose start counts.
    fn crossed(&self, g_old: f64, g_new: f64, first: bool) -> bool {
        let (up, down): (bool, bool) = if g_old.is_nan() || g_new.is_nan() {
            (false, false)
        } else if g_old == 0.0 {
            if first { (g_new > 0.0, g_new < 0.0) } else { (false, false) }
        } else if g_new == 0.0 || (g_old < 0.0) != (g_new < 0.0) {
            (g_old < 0.0, g_old > 0.0)
        } else {
            (false, false)
        };
        (up && self.direction >= 0.0) || (down && self.direction <= 0.0)
    }
}

/// What a run produced.
struct Outcome<S> {
    status: i32,
    message: String,
    ts: Vec<f64>,
    ys: Vec<Vec<S>>,
    segments: Option<(Vec<f64>, Vec<Seg<S>>)>,
    t_events: Vec<Vec<f64>>,
    y_events: Vec<Vec<Vec<S>>>,
    counts: (usize, usize, usize),
}

/// The time in `(t_old, t]` where `event` crosses zero on `seg`.
#[allow(clippy::too_many_arguments)]
fn locate<'py, S: Scalar>(
    py: Python<'py>, event: &Event<'py>, seg: &Seg<S>, n: usize, t_old: f64, t: f64, g_old: f64, g_new: f64,
    args: &[Bound<'py, PyAny>],
) -> PMFResult<f64> {
    if g_old == 0.0 {
        return Ok(t_old);
    }
    if g_new == 0.0 {
        return Ok(t);
    }
    let failure: RefCell<Option<PMFError>> = RefCell::new(None);
    let g = |x: f64, _: &()| -> f64 {
        if x == t_old {
            return g_old;
        }
        if x == t {
            return g_new;
        }
        if failure.borrow().is_some() {
            return f64::NAN;
        }
        match seg.at(py, x, n).and_then(|y: Vec<S>| event.value(py, x, &y, args)) {
            Ok(v) => v,
            Err(e) => {
                *failure.borrow_mut() = Some(e);
                f64::NAN
            }
        }
    };
    let res = brentq_full(g, t_old, t, (), 4.0 * f64::EPSILON, ROOT_RTOL_MIN, 100)?;
    if let Some(e) = failure.into_inner() {
        return Err(e);
    }
    Ok(res.root)
}

/// The run itself.
#[allow(clippy::too_many_arguments)]
fn run<'py, S: Scalar>(
    py: Python<'py>, solver: &mut dyn Run<S>, t0: f64, tf: f64, y0: Vec<S>, t_eval: Option<&[f64]>,
    dense_output: bool, events: &[Event<'py>], args: &[Bound<'py, PyAny>],
) -> PMFResult<Outcome<S>> {
    let n: usize = y0.len();
    let direction: f64 = if tf >= t0 { 1.0 } else { -1.0 };
    let mut out: Outcome<S> = Outcome {
        status: 0,
        message: SUCCESS.into(),
        ts: vec![],
        ys: vec![],
        segments: dense_output.then(|| (vec![t0], vec![])),
        t_events: vec![vec![]; events.len()],
        y_events: vec![vec![]; events.len()],
        counts: (0, 0, 0),
    };
    if t_eval.is_none() {
        out.ts.push(t0);
        out.ys.push(y0.clone());
    }
    let mut g_old: Vec<f64> = events.iter().map(|e: &Event<'py>| e.value(py, t0, &y0, args)).collect::<PMFResult<_>>()?;
    let mut occurrences: Vec<usize> = vec![0; events.len()];
    let mut next_eval: usize = 0;
    let mut first: bool = true;

    loop {
        py.check_signals()?;
        let (status, msg): (Status, Option<String>) = solver.step(py)?;
        if status == Status::Failed {
            out.status = -1;
            out.message = msg.unwrap_or_else(|| "The solver failed.".into());
            break;
        }
        let t_old: f64 = solver.t_old(py)?;
        let t: f64 = solver.t(py)?;
        let y: Vec<S> = solver.y(py)?;
        let mut seg: Option<Seg<S>> = if dense_output { Some(solver.segment(py)?) } else { None };
        let (mut t_end, mut y_end): (f64, Vec<S>) = (t, y);
        let mut terminate: bool = false;

        if !events.is_empty() {
            let g_new: Vec<f64> = events.iter().map(|e: &Event<'py>| e.value(py, t, &y_end, args)).collect::<PMFResult<_>>()?;
            let active: Vec<usize> = (0..events.len()).filter(|&i: &usize| events[i].crossed(g_old[i], g_new[i], first)).collect();
            if !active.is_empty() {
                if seg.is_none() {
                    seg = Some(solver.segment(py)?);
                }
                let s: &Seg<S> = seg.as_ref().expect("an interpolant");
                let mut roots: Vec<(f64, usize)> = active.iter()
                    .map(|&i: &usize| Ok((locate(py, &events[i], s, n, t_old, t, g_old[i], g_new[i], args)?, i)))
                    .collect::<PMFResult<_>>()?;
                // In the order the integration meets them; ties by index
                roots.sort_by(|a: &(f64, usize), b: &(f64, usize)| {
                    (direction * a.0).total_cmp(&(direction * b.0)).then(a.1.cmp(&b.1))
                });
                for (r, i) in roots {
                    let yr: Vec<S> = if r == t { y_end.clone() } else if r == t_old && first { y0.clone() } else { s.at(py, r, n)? };
                    out.t_events[i].push(r);
                    out.y_events[i].push(yr.clone());
                    occurrences[i] += 1;
                    if events[i].terminal > 0 && occurrences[i] >= events[i].terminal {
                        terminate = true;
                        t_end = r;
                        y_end = yr;
                        break;
                    }
                }
            }
            g_old = g_new;
        }
        first = false;

        match t_eval {
            Some(te) => {
                let start: usize = next_eval;
                while next_eval < te.len() && direction * (te[next_eval] - t_end) <= 0.0 {
                    next_eval += 1;
                }
                if next_eval > start {
                    if seg.is_none() {
                        seg = Some(solver.segment(py)?);
                    }
                    let s: &Seg<S> = seg.as_ref().expect("an interpolant");
                    for &te_k in &te[start..next_eval] {
                        out.ts.push(te_k);
                        out.ys.push(if te_k == t { y_end.clone() } else { s.at(py, te_k, n)? });
                    }
                }
            }
            None => {
                out.ts.push(t_end);
                out.ys.push(y_end);
            }
        }
        if let Some((ts, segs)) = out.segments.as_mut() {
            ts.push(t_end);
            segs.push(seg.take().expect("dense output was asked for"));
        }
        if terminate {
            out.status = 1;
            out.message = TERMINATED.into();
            break;
        }
        if status == Status::Finished {
            break;
        }
    }
    out.counts = solver.counts(py)?;
    Ok(out)
}

/// `values` (each of length `n`) as an `(m, n)` array if `rows`, else as `(n, m)`.
fn stack<'py, S: Scalar>(py: Python<'py>, values: &[Vec<S>], n: usize, rows: bool) -> PyResult<Bound<'py, PyAny>> {
    let m: usize = values.len();
    let mut flat: Vec<S> = vec![S::ZERO; n * m];
    for (j, v) in values.iter().enumerate() {
        for (i, &x) in v.iter().enumerate() {
            if rows {
                flat[j * n + i] = x;
            } else {
                flat[i * m + j] = x;
            }
        }
    }
    write(py, &flat, &if rows { [m, n] } else { [n, m] })
}

/// The run's results as an `OdeResult`.
fn finish<S: Scalar + WrapSegments>(py: Python<'_>, out: Outcome<S>, n: usize, has_events: bool) -> PMFResult<OdeResult> {
    let sol: Option<Py<PyAny>> = match out.segments {
        None => None,
        Some((ts, segs)) => {
            let all_native: bool = segs.iter().all(|s: &Seg<S>| matches!(s, Seg::Native(_)));
            let interps: Vec<Py<PyAny>> = segs.iter()
                .filter_map(|s: &Seg<S>| match s {
                    Seg::Python(o) => Some(o.clone_ref(py)),
                    Seg::Native(_) => None,
                })
                .collect();
            let native: Option<AnySegs> = if all_native && !segs.is_empty() {
                let natives: Vec<Segment<S>> = segs.into_iter()
                    .map(|s: Seg<S>| match s {
                        Seg::Native(x) => x,
                        Seg::Python(_) => unreachable!(),
                    })
                    .collect();
                Some(S::wrap_segments(natives))
            } else {
                None
            };
            let count: usize = ts.len() - 1;
            Some(Bound::new(py, OdeSolution::assemble(ts, interps, native, false, count))?.into_any().unbind())
        }
    };
    let (t_events, y_events): (Option<Py<PyAny>>, Option<Py<PyAny>>) = if has_events {
        let te: Vec<Bound<'_, PyAny>> = out.t_events.iter().map(|v: &Vec<f64>| write(py, v, &[v.len()])).collect::<PyResult<_>>()?;
        let ye: Vec<Bound<'_, PyAny>> = out.y_events.iter().map(|v: &Vec<Vec<S>>| stack(py, v, n, true)).collect::<PyResult<_>>()?;
        (Some(PyList::new(py, te)?.into_any().unbind()), Some(PyList::new(py, ye)?.into_any().unbind()))
    } else {
        (None, None)
    };
    Ok(OdeResult {
        t: write(py, &out.ts, &[out.ts.len()])?.unbind(),
        y: stack(py, &out.ys, n, false)?.unbind(),
        sol,
        t_events,
        y_events,
        nfev: out.counts.0,
        njev: out.counts.1,
        nlu: out.counts.2,
        status: out.status,
        message: out.message,
    })
}

/// Wrapping a run's native segments for `OdeSolution`.
pub trait WrapSegments: Sized {
    fn wrap_segments(segs: Vec<Segment<Self>>) -> AnySegs;
}

impl WrapSegments for f64 {
    fn wrap_segments(segs: Vec<Segment<f64>>) -> AnySegs {
        AnySegs::Real(segs)
    }
}

impl WrapSegments for Complex64 {
    fn wrap_segments(segs: Vec<Segment<Complex64>>) -> AnySegs {
        AnySegs::Complex(segs)
    }
}

/// `fun(t, y, *args)` as a function of `(t, y)`, for solvers written in
/// Python, which call `fun` with two arguments.
#[pyclass(name = "_BoundRhs", module = "rustylab.integrate", frozen)]
pub struct BoundRhs {
    fun: Py<PyAny>,
    args: Py<PyTuple>,
}

#[pymethods]
impl BoundRhs {
    #[pyo3(signature = (*xs))]
    fn __call__<'py>(&self, py: Python<'py>, xs: &Bound<'py, PyTuple>) -> PyResult<Bound<'py, PyAny>> {
        let mut items: Vec<Bound<'py, PyAny>> = xs.iter().collect();
        items.extend(self.args.bind(py).iter());
        self.fun.bind(py).call1(PyTuple::new(py, items)?)
    }
}

// PYTHON
//-----------------------------------------------------------------------------#
/// # Initial Value Problem Solver [solve_ivp]
/// Solves an initial value problem for a system of ordinary differential
/// equations, `dy/dt = fun(t, y)`, `y(t0) = y0`.
///
/// ## Description
/// The solution is advanced from `t0` to `tf` (either way) by one of six
/// methods, each controlling its local error so that, componentwise, it stays
/// below `atol + rtol * |y|`:
///
/// * `'RK45'` (default), `'RK23'`, `'DOP853'` — explicit Runge-Kutta methods
///   of order 5, 3 and 8, for non-stiff problems;
/// * `'Radau'` — the implicit Radau IIA method of order 5, for stiff
///   problems;
/// * `'BDF'` — the variable-order (1 to 5) numerical differentiation
///   formulas, for stiff problems;
/// * `'LSODA'` — Adams and BDF methods with automatic stiffness detection,
///   switching between them as the problem demands.
///
/// When unsure whether a problem is stiff, try `'RK45'` first; if it takes
/// an inordinate number of steps, try `'Radau'` or `'BDF'`. Every method works
/// in the complex domain: pass a complex `y0`.
///
/// Events are functions `event(t, y)` whose zeros are located on the dense
/// output of each step. An event function may carry two attributes:
/// `terminal` (`True`, or the number of occurrences, after which the
/// integration stops) and `direction` (positive to catch only zeros where it
/// increases, negative only where it decreases, zero for both).
///
/// ## Arguments
/// * `fun` — The right-hand side, `fun(t, y, *args)`, returning an array of
///           shape `(n,)`; with `vectorized=True`, `y` has shape `(n, k)` and
///           so must the result.
/// * `t_span` — The interval, `(t0, tf)`; `tf < t0` integrates backwards.
/// * `y0` — The initial state, shape `(n,)`.
/// * `method` — The method's name, or an `OdeSolver` subclass (default:
///              `'RK45'`).
/// * `t_eval` — Times at which to store the solution, sorted in the
///              direction of integration and within `t_span`; `None` stores
///              every step (default: `None`).
/// * `dense_output` — Whether to return the continuous solution as `sol`
///                    (default: `False`).
/// * `events` — An event function, or a list of them (default: `None`).
/// * `vectorized` — Whether `fun` takes several states at once; this makes
///                  the finite-difference Jacobian of `'Radau'` and `'BDF'`
///                  one call (default: `False`).
/// * `args` — Extra arguments passed to `fun`, `jac` and the events
///            (default: `None`).
/// * `options` — The method's options: `first_step`, `max_step`, `rtol`
///               (default `1e-3`), `atol` (default `1e-6`); `jac` and
///               `jac_sparsity` for `'Radau'` and `'BDF'`; `jac`, `lband`,
///               `uband` and `min_step` for `'LSODA'`. A sparse `jac` (or a
///               `jac` returning sparse matrices) and the finite-difference
///               Jacobian under a `jac_sparsity` stay sparse in `'Radau'` and
///               `'BDF'`, which then factor them by a sparse LU; `'LSODA'`
///               factors dense matrices, converting a sparse `jac`.
///
/// ## Returns
/// An `OdeResult` with fields:
/// * `t` — The times, shape `(n_points,)`.
/// * `y` — The solution there, shape `(n, n_points)`.
/// * `sol` — An `OdeSolution`, or `None` without `dense_output`.
/// * `t_events` — For each event, the times it occurred (`None` without
///                events).
/// * `y_events` — For each event, the states there, shape `(k, n)` (`None`
///                without events).
/// * `nfev`, `njev`, `nlu` — Evaluations of `fun` and of the Jacobian, and
///   LU factorizations.
/// * `status` — `-1` a step failed, `0` the end of the interval was reached,
///              `1` a terminal event occurred.
/// * `message` — The status in words.
/// * `success` — `True` if `status >= 0`.
///
/// ## Examples
/// ```
/// >>> import math
/// >>> import numpy as np
/// >>> from rustylab.integrate import solve_ivp
///
/// >>> res = solve_ivp(lambda t, y: -0.5 * y, (0, 10), [2.0, 4.0, 8.0], rtol=1e-8, atol=1e-10)
/// >>> res.status, res.success
/// (0, True)
/// >>> bool(np.allclose(res.y[:, -1], np.array([2.0, 4.0, 8.0]) * math.exp(-5), rtol=1e-7))
/// True
///
/// >>> def hit_ground(t, y):
/// ...     return y[0]
/// >>> hit_ground.terminal = True
/// >>> hit_ground.direction = -1
/// >>> res = solve_ivp(lambda t, y: [y[1], -9.81], (0, 10), [10.0, 0.0], events=hit_ground)
/// >>> res.status
/// 1
/// >>> round(float(res.t_events[0][0]), 6) == round(math.sqrt(2 * 10.0 / 9.81), 6)
/// True
///
/// >>> res = solve_ivp(lambda t, y: [-1000 * (y[0] - math.cos(t))], (0, 1), [0.0], method='Radau')
/// >>> res.success, res.nfev < 500
/// (True, True)
/// ```
///
/// ## References
/// * [Solving Ordinary Differential Equations I](https://doi.org/10.1007/978-3-540-78862-1)
/// * [Solving Ordinary Differential Equations II](https://doi.org/10.1007/978-3-642-05221-7)
/// * [The MATLAB ODE Suite](https://doi.org/10.1137/S1064827594276424)
/// * [Automatic Selection of Methods for Solving Stiff and Nonstiff Systems of ODEs](https://doi.org/10.1137/0904010)
#[pyfunction(name = "solve_ivp")]
#[pyo3(
    signature = (fun, t_span, y0, method = None, t_eval = None, dense_output = false, events = None, vectorized = false, args = None, **options),
    text_signature = "(fun, t_span, y0, method='RK45', t_eval=None, dense_output=False, events=None, vectorized=False, args=None, **options)"
)]
#[allow(clippy::too_many_arguments)]
pub fn solve_ivp_py<'py>(
    py: Python<'py>,
    fun: Bound<'py, PyAny>,
    t_span: Bound<'py, PyAny>,
    y0: Bound<'py, PyAny>,
    method: Option<Bound<'py, PyAny>>,
    t_eval: Option<Bound<'py, PyAny>>,
    dense_output: bool,
    events: Option<Bound<'py, PyAny>>,
    vectorized: bool,
    args: Option<Bound<'py, PyAny>>,
    options: Option<Bound<'py, PyDict>>,
) -> PMFResult<Py<OdeResult>> {
    // The interval
    let span: Vec<f64> = t_span.try_iter()
        .and_then(|it| it.map(|x| x.and_then(|x| x.extract::<f64>())).collect::<PyResult<Vec<f64>>>())
        .map_err(|_| PMFError::value("`t_span` must be a pair of numbers (t0, tf)."))?;
    let [t0, tf]: [f64; 2] = span.try_into().map_err(|_| PMFError::value("`t_span` must be a pair of numbers (t0, tf)."))?;
    if !t0.is_finite() || tf.is_nan() {
        return Err(PMFError::value("`t0` must be finite and `tf` must not be NaN."));
    }
    let direction: f64 = if tf >= t0 { 1.0 } else { -1.0 };

    // The extra arguments
    let args: Vec<Bound<'py, PyAny>> = match args.filter(|a: &Bound<'py, PyAny>| !a.is_none()) {
        None => vec![],
        Some(a) => a.try_iter()
            .and_then(|it| it.collect::<PyResult<Vec<_>>>())
            .map_err(|_| PMFError::type_error("`args` must be a tuple."))?,
    };

    // Where to store the solution
    let t_eval: Option<Vec<f64>> = match t_eval.filter(|t: &Bound<'py, PyAny>| !t.is_none()) {
        None => None,
        Some(te) => {
            let arr: NdArray = read(py, &te, "`t_eval`")?;
            if arr.shape.len() != 1 {
                return Err(PMFError::value("`t_eval` must be one-dimensional."));
            }
            let v: Vec<f64> = take(arr.data, "`t_eval`")?;
            let (lo, hi): (f64, f64) = (t0.min(tf), t0.max(tf));
            if v.iter().any(|&x: &f64| !(lo..=hi).contains(&x)) {
                return Err(PMFError::value("Every value in `t_eval` must lie within `t_span`."));
            }
            if v.windows(2).any(|w: &[f64]| direction * (w[1] - w[0]) <= 0.0) {
                return Err(PMFError::value("`t_eval` must be strictly sorted in the direction of integration."));
            }
            Some(v)
        }
    };

    // The events; `t_events` and `y_events` are `None` only when none were given
    let has_events: bool = events.as_ref().is_some_and(|e: &Bound<'py, PyAny>| !e.is_none());
    let events: Vec<Event<'py>> = match events.filter(|e: &Bound<'py, PyAny>| !e.is_none()) {
        None => vec![],
        Some(e) if e.is_callable() => vec![Event::read(e)?],
        Some(e) => e.try_iter()
            .map_err(|_| PMFError::type_error("`events` must be a callable or a list of callables."))?
            .map(|x| Event::read(x?))
            .collect::<PMFResult<_>>()?,
    };

    // The solver
    let options: Bound<'py, PyDict> = options.unwrap_or_else(|| PyDict::new(py));
    let kind: Option<Kind> = match &method {
        None => Some(Kind::Rk(crate::integrate::ode::rk::Method::Rk45)),
        Some(m) if m.is_none() => Some(Kind::Rk(crate::integrate::ode::rk::Method::Rk45)),
        Some(m) => match m.extract::<String>() {
            Ok(name) => Some(Kind::from_name(&name).ok_or_else(|| PMFError::value(format!(
                "`method` must be 'RK23', 'RK45', 'DOP853', 'Radau', 'BDF', 'LSODA' or an OdeSolver subclass, not {name:?}."
            )))?),
            Err(_) => {
                let is_solver: bool = m.cast::<PyType>().is_ok_and(|t: &Bound<'py, PyType>| {
                    t.is_subclass_of::<OdeSolver>().unwrap_or(false)
                });
                if !is_solver {
                    return Err(PMFError::value("`method` must be a method's name or an OdeSolver subclass."));
                }
                kind_of_class(py, m)
            }
        },
    };
    let arg_objs: Vec<Py<PyAny>> = args.iter().map(|a: &Bound<'py, PyAny>| a.clone().unbind()).collect();

    match kind {
        Some(kind) => {
            let native: Native = build(py, kind, &fun, t0, &y0, tf, vectorized, arg_objs, &options)?;
            let result: OdeResult = match native {
                Native::Real(mut d) => {
                    let y: Vec<f64> = d.y().to_vec();
                    let n: usize = y.len();
                    let out = run(py, &mut d, t0, tf, y, t_eval.as_deref(), dense_output, &events, &args)?;
                    finish(py, out, n, has_events)?
                }
                Native::Complex(mut d) => {
                    let y: Vec<Complex64> = d.y().to_vec();
                    let n: usize = y.len();
                    let out = run(py, &mut d, t0, tf, y, t_eval.as_deref(), dense_output, &events, &args)?;
                    finish(py, out, n, has_events)?
                }
            };
            Ok(Py::new(py, result)?)
        }
        None => {
            // A solver written in Python: `fun` and a callable `jac` get the
            // extra arguments bound, as such a solver calls them with two
            let cls: Bound<'py, PyAny> = method.expect("a class");
            let bind = |f: &Bound<'py, PyAny>| -> PyResult<Bound<'py, PyAny>> {
                if args.is_empty() {
                    return Ok(f.clone());
                }
                Ok(Bound::new(py, BoundRhs { fun: f.clone().unbind(), args: PyTuple::new(py, &args)?.unbind() })?.into_any())
            };
            let kwargs: Bound<'py, PyDict> = options.copy()?;
            if let Some(j) = kwargs.get_item("jac")?.filter(|j: &Bound<'py, PyAny>| j.is_callable()) {
                kwargs.set_item("jac", bind(&j)?)?;
            }
            kwargs.set_item("vectorized", vectorized)?;
            let obj: Bound<'py, PyAny> = cls.call((bind(&fun)?, t0, y0.clone(), tf), Some(&kwargs))?;
            let mut solver: PyRun<'py> = PyRun { obj };
            let result: OdeResult = match initial_state(py, &y0)? {
                Data::Real(y) => {
                    let n: usize = y.len();
                    let out = run(py, &mut solver, t0, tf, y, t_eval.as_deref(), dense_output, &events, &args)?;
                    finish(py, out, n, has_events)?
                }
                Data::Complex(y) => {
                    let n: usize = y.len();
                    let out = run(py, &mut solver, t0, tf, y, t_eval.as_deref(), dense_output, &events, &args)?;
                    finish(py, out, n, has_events)?
                }
            };
            Ok(Py::new(py, result)?)
        }
    }
}

//-----------------------------------------------------------------------------#
// ---- RESULT OF solve_ivp
//-----------------------------------------------------------------------------#

// PYTHON
//-----------------------------------------------------------------------------#
/// # ODE Solution Result [OdeResult]
/// What `solve_ivp` returns.
///
/// ## Description
/// Read-only. Fields are attributes (`res.t`) and mapping keys (`res['t']`);
/// `keys()` lists them.
///
/// ## Methods
/// * `keys()` — The field names, verdict first.
///
/// ## Returns
/// An object with these fields:
/// * `message` — The status in words.
/// * `success` — `True` if `status >= 0`.
/// * `status` — `-1` a step failed, `0` the end of the interval was reached,
///              `1` a terminal event occurred.
/// * `t` — The times, shape `(n_points,)`.
/// * `y` — The solution there, shape `(n, n_points)`.
/// * `sol` — The continuous solution, an `OdeSolution`, or `None`.
/// * `t_events` — For each event, the times it occurred, or `None`.
/// * `y_events` — For each event, the states there, or `None`.
/// * `nfev` — Evaluations of `fun`.
/// * `njev` — Evaluations of the Jacobian.
/// * `nlu` — LU factorizations.
///
/// ## Examples
/// ```
/// >>> from rustylab.integrate import solve_ivp
///
/// >>> res = solve_ivp(lambda t, y: -y, (0, 1), [1.0])
/// >>> res.keys()
/// ['message', 'success', 'status', 't', 'y', 'sol', 't_events', 'y_events', 'nfev', 'njev', 'nlu']
/// >>> res['status'] == res.status
/// True
/// ```
///
/// ## References
/// * [Solving Ordinary Differential Equations I](https://doi.org/10.1007/978-3-540-78862-1)
#[pyclass(name = "OdeResult", module = "rustylab.integrate", frozen, skip_from_py_object)]
pub struct OdeResult {
    t: Py<PyAny>,
    y: Py<PyAny>,
    sol: Option<Py<PyAny>>,
    t_events: Option<Py<PyAny>>,
    y_events: Option<Py<PyAny>>,
    nfev: usize,
    njev: usize,
    nlu: usize,
    status: i32,
    message: String,
}

/// The fields, in the order `keys()` gives and `__repr__` prints.
const ODE_KEYS: [&str; 11] = ["message", "success", "status", "t", "y", "sol", "t_events", "y_events", "nfev", "njev", "nlu"];

impl OdeResult {
    fn field<'py>(&self, py: Python<'py>, key: &str) -> PyResult<Option<Bound<'py, PyAny>>> {
        let opt = |v: &Option<Py<PyAny>>| -> Bound<'py, PyAny> {
            v.as_ref().map(|x: &Py<PyAny>| x.bind(py).clone()).unwrap_or_else(|| py.None().into_bound(py))
        };
        let v: Bound<'py, PyAny> = match key {
            "message" => self.message.as_str().into_pyobject(py)?.into_any(),
            "success" => PyBool::new(py, self.status >= 0).to_owned().into_any(),
            "status" => self.status.into_pyobject(py)?.into_any(),
            "t" => self.t.bind(py).clone(),
            "y" => self.y.bind(py).clone(),
            "sol" => opt(&self.sol),
            "t_events" => opt(&self.t_events),
            "y_events" => opt(&self.y_events),
            "nfev" => self.nfev.into_pyobject(py)?.into_any(),
            "njev" => self.njev.into_pyobject(py)?.into_any(),
            "nlu" => self.nlu.into_pyobject(py)?.into_any(),
            _ => return Ok(None),
        };
        Ok(Some(v))
    }
}

#[pymethods]
impl OdeResult {
    fn __getattr__<'py>(&self, py: Python<'py>, name: &str) -> PMFResult<Bound<'py, PyAny>> {
        self.field(py, name)?.ok_or_else(|| PMFError::attribute(name))
    }

    fn __getitem__<'py>(&self, py: Python<'py>, key: &str) -> PMFResult<Bound<'py, PyAny>> {
        self.field(py, key)?.ok_or_else(|| PMFError::key(key))
    }

    fn __contains__(&self, key: &str) -> bool {
        ODE_KEYS.contains(&key)
    }

    fn keys(&self) -> Vec<&'static str> {
        ODE_KEYS.to_vec()
    }

    /// Key-per-line, right-aligned on the longest key, values as Python's
    /// `str` renders them; the layout `OptimizeResult` uses.
    fn __repr__(&self, py: Python<'_>) -> PyResult<String> {
        let width: usize = ODE_KEYS.iter().map(|k: &&str| k.len()).max().unwrap_or(0);
        let mut lines: Vec<String> = Vec::with_capacity(ODE_KEYS.len());
        for k in ODE_KEYS {
            let v: Bound<'_, PyAny> = self.field(py, k)?.expect("listed key");
            let text: String = v.str()?.to_string().replace('\n', &format!("\n{}", " ".repeat(width + 2)));
            lines.push(format!("{k:>width$}: {text}"));
        }
        Ok(lines.join("\n"))
    }
}
