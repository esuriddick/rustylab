//-----------------------------------------------------------------------------#
// ---- CRATES (PYTHON)
//-----------------------------------------------------------------------------#
use pyo3::prelude::*;
use pyo3::types::PyDict;
use crate::pyerr::{PMFError, PMFResult, PMFWarning};

//-----------------------------------------------------------------------------#
// ---- CRATES (RUST)
//-----------------------------------------------------------------------------#
use std::sync::Arc;
use crate::integrate::arrays::{read, NdArray};
use crate::integrate::ode::dense::{Constant, Interp, Segment};
use crate::integrate::ode::scalar::{rms, Mat, Scalar};
use crate::integrate::ode::sparse::{JacMat, OrderCache};
use crate::integrate::ode::system::{coo_values, coordinates, is_sparse, jac_matrix, matrix, num_jac, take, Groups, Problem, System};

//-----------------------------------------------------------------------------#
// ---- WHAT EVERY SOLVER SHARES
//-----------------------------------------------------------------------------#

// RUST
//-----------------------------------------------------------------------------#
/// The step-size controllers' safety factor and bounds on how much one step
/// may change the next.
pub const SAFETY: f64 = 0.9;
pub const MIN_FACTOR: f64 = 0.2;
pub const MAX_FACTOR: f64 = 10.0;

/// Why a step failed, in words.
pub const TOO_SMALL: &str = "The step size fell below the spacing of floating-point numbers near t.";

/// The local error tolerances, one per component.
#[derive(Debug, Clone)]
pub struct Tol {
    pub rtol: Vec<f64>,
    pub atol: Vec<f64>,
}

impl Tol {
    /// `atol + rtol·|y|`.
    pub fn scale<S: Scalar>(&self, y: &[S]) -> Vec<f64> {
        y.iter().zip(&self.rtol).zip(&self.atol).map(|((v, r), a): ((&S, &f64), &f64)| a + r * v.abs()).collect()
    }

    /// `atol + rtol·max(|y|, |y_new|)`.
    pub fn scale2<S: Scalar>(&self, y: &[S], y_new: &[S]) -> Vec<f64> {
        (0..y.len()).map(|i: usize| self.atol[i] + self.rtol[i] * y[i].abs().max(y_new[i].abs())).collect()
    }

    /// The tightest relative tolerance.
    pub fn rtol_min(&self) -> f64 {
        self.rtol.iter().copied().fold(f64::INFINITY, f64::min)
    }
}

/// A tolerance argument: a number, or one value per component.
fn per_component(py: Python<'_>, v: &Bound<'_, PyAny>, n: usize, name: &str) -> PMFResult<Vec<f64>> {
    let arr: NdArray = read(py, v, &format!("`{name}`"))?;
    let vals: Vec<f64> = take(arr.data, &format!("`{name}`"))?;
    let out: Vec<f64> = match arr.shape.as_slice() {
        [] => vec![vals[0]; n],
        [m] if *m == n => vals,
        _ => return Err(PMFError::value(format!("`{name}` must be a number or have shape ({n},)."))),
    };
    if out.iter().any(|x: &f64| x.is_nan() || *x < 0.0) {
        return Err(PMFError::value(format!("`{name}` must be non-negative.")));
    }
    Ok(out)
}

/// Read `rtol` and `atol`. A relative tolerance below `100·eps` cannot be
/// met in double precision; it is raised to that, with a warning.
pub fn tolerances(py: Python<'_>, rtol: &Bound<'_, PyAny>, atol: &Bound<'_, PyAny>, n: usize) -> PMFResult<Tol> {
    let mut rtol: Vec<f64> = per_component(py, rtol, n, "rtol")?;
    let atol: Vec<f64> = per_component(py, atol, n, "atol")?;
    let floor: f64 = 100.0 * f64::EPSILON;
    if rtol.iter().any(|&r: &f64| r < floor) {
        PMFWarning::runtime(format!("`rtol` below 100 * eps cannot be met; raised to {floor:e}.")).emit(py)?;
        for r in &mut rtol {
            *r = r.max(floor);
        }
    }
    Ok(Tol { rtol, atol })
}

/// `max_step`: positive, `inf` meaning no bound.
pub fn max_step(v: f64) -> PMFResult<f64> {
    if v.is_nan() || v <= 0.0 {
        return Err(PMFError::value("`max_step` must be positive."));
    }
    Ok(v)
}

/// `first_step`: positive and no longer than the interval.
pub fn first_step(v: Option<f64>, t0: f64, t_bound: f64) -> PMFResult<Option<f64>> {
    let Some(h) = v else {
        return Ok(None);
    };
    if h.is_nan() || h <= 0.0 {
        return Err(PMFError::value("`first_step` must be positive."));
    }
    if h > (t_bound - t0).abs() {
        return Err(PMFError::value("`first_step` exceeds the length of the integration interval."));
    }
    Ok(Some(h))
}

/// The smallest step allowed from `t`: ten times the spacing of floating-point
/// numbers there, in the direction of integration.
pub fn min_step(t: f64, direction: f64) -> f64 {
    let next: f64 = if direction > 0.0 { t.next_up() } else { t.next_down() };
    10.0 * (next - t).abs()
}

/// A first step for a method whose error estimate is of order `order`
/// (Hairer, Nørsett & Wanner, *Solving ODEs I*, Sec. II.4): from the sizes of
/// `y0`, `f0` and of the change in `f` over a trial Euler step, the step for
/// which the leading error term would be about `0.01` of the tolerance. Costs
/// one evaluation of `f`.
#[allow(clippy::too_many_arguments)]
pub fn initial_step<S: Scalar>(
    sys: &mut dyn System<S>, t0: f64, y0: &[S], f0: &[S], t_bound: f64, direction: f64, order: usize, tol: &Tol,
) -> PMFResult<f64> {
    let span: f64 = (t_bound - t0).abs();
    if y0.is_empty() || span == 0.0 {
        return Ok(span);
    }
    let scale: Vec<f64> = tol.scale(y0);
    let d0: f64 = rms(y0, &scale);
    let d1: f64 = rms(f0, &scale);
    let h0: f64 = if d0 < 1e-5 || d1 < 1e-5 { 1e-6 } else { 0.01 * d0 / d1 }.min(span);
    let y1: Vec<S> = y0.iter().zip(f0).map(|(&y, &f): (&S, &S)| y + f.scale(h0 * direction)).collect();
    let f1: Vec<S> = sys.rhs(t0 + h0 * direction, &y1)?;
    let df: Vec<S> = f1.iter().zip(f0).map(|(&a, &b): (&S, &S)| a - b).collect();
    let d2: f64 = rms(&df, &scale) / h0;
    let h1: f64 = if d1 <= 1e-15 && d2 <= 1e-15 {
        (h0 * 1e-3).max(1e-6)
    } else {
        (0.01 / d1.max(d2)).powf(1.0 / (order as f64 + 1.0))
    };
    Ok((100.0 * h0).min(h1).min(span))
}

/// Warn that the options in `extra` do nothing for this solver.
pub fn warn_extraneous(py: Python<'_>, extra: Option<&Bound<'_, PyDict>>) -> PMFResult<()> {
    let Some(extra) = extra else {
        return Ok(());
    };
    if extra.is_empty() {
        return Ok(());
    }
    let names: Vec<String> = extra.keys().iter().map(|k: Bound<'_, PyAny>| format!("`{k}`")).collect();
    PMFWarning::runtime(format!("These options have no effect on the chosen solver: {}.", names.join(", "))).emit(py)
}

//-----------------------------------------------------------------------------#
// ---- JACOBIANS OF THE IMPLICIT METHODS
//-----------------------------------------------------------------------------#
/// Where an implicit method's Jacobian comes from.
enum Source<S> {
    /// Finite differences, with the increments' factors kept between calls.
    Numeric { factor: Vec<f64>, groups: Groups },
    /// The function the caller gave (`Problem::jac`).
    Callable,
    /// Fixed, as the caller gave it.
    Constant(JacMat<S>),
}

/// How an implicit method gets its Jacobian. A sparse one - given sparse,
/// returned sparse by `jac`, or estimated under `jac_sparsity` - stays
/// sparse, and carries the column ordering its factorizations use, kept
/// while the pattern holds.
pub struct Jac<S> {
    source: Source<S>,
    order: OrderCache,
}

impl<S: Scalar> Jac<S> {
    /// `jac` as given: `None`, a function, or a matrix (dense or sparse);
    /// `groups` says which columns finite differences may perturb together.
    pub fn parse(py: Python<'_>, jac: Option<&Bound<'_, PyAny>>, n: usize, groups: Groups) -> PMFResult<(Self, Option<Py<PyAny>>)> {
        let (source, fun): (Source<S>, Option<Py<PyAny>>) = match jac {
            None => (Source::Numeric { factor: vec![], groups }, None),
            Some(j) if j.is_none() => (Source::Numeric { factor: vec![], groups }, None),
            Some(j) if j.is_callable() => (Source::Callable, Some(j.clone().unbind())),
            Some(j) => (Source::Constant(jac_matrix(py, j, n, "`jac`")?), None),
        };
        Ok((Self { source, order: OrderCache::default() }, fun))
    }

    /// The Jacobian at `(t, y)`. Finite differences need `f(t, y)`: pass it
    /// as `f` when it is at hand, or it is evaluated. `floor` bounds the
    /// increments' scale from below.
    pub fn eval(
        &mut self, sys: &mut dyn System<S>, t: f64, y: &[S], f: Option<&[S]>, floor: &[f64],
    ) -> PMFResult<JacMat<S>> {
        let j: JacMat<S> = match &mut self.source {
            Source::Numeric { factor, groups } => {
                let f: Vec<S> = match f {
                    Some(f) => f.to_vec(),
                    None => sys.rhs(t, y)?,
                };
                sys.count_jac();
                num_jac(sys, t, y, &f, floor, factor, groups)?
            }
            Source::Callable => sys.jac(t, y)?,
            Source::Constant(m) => m.clone(),
        };
        Ok(self.order.attach(j))
    }

    pub fn is_constant(&self) -> bool {
        matches!(self.source, Source::Constant(_))
    }
}

/// The sparsity pattern `jac_sparsity`, as column groups; `None` means dense.
/// A sparse matrix is read by its stored coordinates (nonzero values), never
/// as an `n×n` array.
pub fn sparsity_groups(py: Python<'_>, pattern: Option<&Bound<'_, PyAny>>, n: usize) -> PMFResult<Groups> {
    let Some(p) = pattern.filter(|p: &&Bound<'_, PyAny>| !p.is_none()) else {
        return Ok(Groups::dense(n));
    };
    if !is_sparse(p)? {
        let m: Mat<f64> = matrix(py, p, n, "`jac_sparsity`")?;
        let mask: Vec<bool> = m.data.iter().map(|&v: &f64| v != 0.0).collect();
        return Ok(Groups::from_pattern(n, &mask));
    }
    let (rows, cols, coo): (Vec<usize>, Vec<usize>, Bound<'_, PyAny>) = coordinates(py, p, n, "`jac_sparsity`")?;
    let vals: Vec<f64> = coo_values(py, &coo, rows.len(), "`jac_sparsity`")?;
    let mut by_col: Vec<Vec<usize>> = vec![vec![]; n];
    for ((&i, &j), &v) in rows.iter().zip(&cols).zip(&vals) {
        if v != 0.0 {
            by_col[j].push(i);
        }
    }
    for c in by_col.iter_mut() {
        c.sort_unstable();
        c.dedup();
    }
    Ok(Groups::from_rows(n, by_col))
}

//-----------------------------------------------------------------------------#
// ---- DRIVING A SOLVER
//-----------------------------------------------------------------------------#
/// One built-in method's state between steps.
pub trait Core<S: Scalar>: Send + Sync {
    fn t(&self) -> f64;
    fn y(&self) -> &[S];
    /// The step size the method plans to try next, in absolute value.
    fn h_abs(&self) -> f64;
    /// One step towards the end of the interval. `Ok(Err(why))` is a step
    /// that could not be taken; `Err` an exception raised by a callback.
    fn step(&mut self, sys: &mut dyn System<S>) -> PMFResult<Result<(), String>>;
    /// The interpolant over the last step taken (which may cost evaluations
    /// of `f`: DOP853's needs three).
    fn dense(&mut self, sys: &mut dyn System<S>) -> PMFResult<Arc<dyn Interp<S>>>;
    /// LU factorizations so far.
    fn nlu(&self) -> usize {
        0
    }
}

/// Where a solver stands.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Status {
    Running,
    Finished,
    Failed,
}

impl Status {
    pub fn name(self) -> &'static str {
        match self {
            Status::Running => "running",
            Status::Finished => "finished",
            Status::Failed => "failed",
        }
    }
}

/// A built-in method with the bookkeeping every solver shares: the status,
/// the previous time, the counters, and the edge cases of an empty system or
/// an interval of length zero.
pub struct Driver<S: Scalar> {
    pub core: Box<dyn Core<S>>,
    pub problem: Problem,
    pub t_bound: f64,
    pub direction: f64,
    pub t: f64,
    pub t_old: Option<f64>,
    pub status: Status,
    /// The interpolant of the last step, once asked for.
    pub last: Option<Segment<S>>,
}

impl<S: Scalar> Driver<S> {
    pub fn new(core: Box<dyn Core<S>>, problem: Problem, t0: f64, t_bound: f64) -> Self {
        let direction: f64 = if t_bound >= t0 { 1.0 } else { -1.0 };
        Self { core, problem, t_bound, direction, t: t0, t_old: None, status: Status::Running, last: None }
    }

    pub fn n(&self) -> usize {
        self.problem.n
    }

    pub fn y(&self) -> &[S] {
        self.core.y()
    }

    /// One step; the failure message, if the step failed.
    pub fn step(&mut self, py: Python<'_>) -> PMFResult<Option<String>> {
        if self.status != Status::Running {
            return Err(PMFError::runtime("The solver has already finished or failed; it cannot take another step."));
        }
        self.last = None;
        if self.n() == 0 || self.t == self.t_bound {
            self.t_old = Some(self.t);
            self.t = self.t_bound;
            self.status = Status::Finished;
            return Ok(None);
        }
        let t: f64 = self.t;
        let outcome: Result<(), String> = {
            let mut sys = self.problem.bind(py);
            self.core.step(&mut sys)?
        };
        match outcome {
            Err(why) => {
                self.status = Status::Failed;
                Ok(Some(why))
            }
            Ok(()) => {
                self.t_old = Some(t);
                self.t = self.core.t();
                if self.direction * (self.t - self.t_bound) >= 0.0 {
                    self.status = Status::Finished;
                }
                Ok(None)
            }
        }
    }

    /// The interpolant over the last step.
    pub fn dense(&mut self, py: Python<'_>) -> PMFResult<Segment<S>> {
        let Some(t_old) = self.t_old else {
            return Err(PMFError::runtime("Dense output is available only after a successful step."));
        };
        if let Some(seg) = &self.last {
            return Ok(seg.clone());
        }
        let interp: Arc<dyn Interp<S>> = if self.n() == 0 || self.t == t_old {
            Arc::new(Constant { y: self.y().to_vec() })
        } else {
            let mut sys = self.problem.bind(py);
            self.core.dense(&mut sys)?
        };
        let seg: Segment<S> = Segment { t_old, t: self.t, interp };
        self.last = Some(seg.clone());
        Ok(seg)
    }

    pub fn step_size(&self) -> Option<f64> {
        self.t_old.map(|t_old: f64| (self.t - t_old).abs())
    }
}
