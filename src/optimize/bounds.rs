//-----------------------------------------------------------------------------#
// ---- CRATES (PYTHON)
//-----------------------------------------------------------------------------#
use pyo3::prelude::*;
use crate::pyerr::{PMFError, PMFResult};
use pyo3::types::PyList;
use crate::optimize::pycall::to_array;

//-----------------------------------------------------------------------------#
// ---- CRATES (RUST)
//-----------------------------------------------------------------------------#
use crate::optimize::objective::Bounds;

//-----------------------------------------------------------------------------#
// ---- BOX CONSTRAINTS FROM PYTHON
//-----------------------------------------------------------------------------#
// `bounds` reaches `minimize` in either of two forms, and both end up as the
// dense `lb`/`ub` pair the minimizers work with:
//   * an object carrying `lb` and `ub` (a `Bounds`, or anything shaped like
//     one), each a scalar to broadcast or a vector of length n;
//   * a sequence of `(min, max)` pairs, one per variable, where `None` on
//     either side means that side is unbounded.

// RUST
//-----------------------------------------------------------------------------#
/// One side of a bound: a scalar broadcast to length `n`, or a vector that must
/// already be that length.
fn side(v: &Bound<'_, PyAny>, n: usize) -> PMFResult<Vec<f64>> {
    if let Ok(s) = v.extract::<f64>() {
        return Ok(vec![s; n]);
    }
    let v: Vec<f64> = v.extract().map_err(|_| {
        PMFError::value("The number of bounds is not compatible with the length of `x0`.")
    })?;
    Ok(v)
}

/// One `(min, max)` pair; `None` on a side leaves it unbounded.
fn pair(item: &Bound<'_, PyAny>) -> PMFResult<(f64, f64)> {
    let (lo, hi): (Option<f64>, Option<f64>) = item.extract().map_err(|_| {
        PMFError::value("`bounds` must be a sequence of (min, max) pairs, or a `Bounds` object.")
    })?;
    Ok((lo.unwrap_or(f64::NEG_INFINITY), hi.unwrap_or(f64::INFINITY)))
}

/// Parse and validate `bounds` against a problem of size `n`.
pub fn parse(bounds: Option<&Bound<'_, PyAny>>, n: usize) -> PMFResult<Option<Bounds>> {
    let Some(b) = bounds.filter(|b| !b.is_none()) else { return Ok(None) };

    let (lb, ub) = match (b.getattr("lb"), b.getattr("ub")) {
        (Ok(lb), Ok(ub)) => (side(&lb, n)?, side(&ub, n)?),
        _ => {
            let items: Vec<Bound<'_, PyAny>> = b.try_iter()?.collect::<PyResult<_>>()?;
            let mut lb: Vec<f64> = Vec::with_capacity(items.len());
            let mut ub: Vec<f64> = Vec::with_capacity(items.len());
            for item in &items {
                let (lo, hi) = pair(item)?;
                lb.push(lo);
                ub.push(hi);
            }
            (lb, ub)
        }
    };

    // One bound stands for all of them, the way NumPy would broadcast it:
    // `Bounds(0.0, 0.8)` keeps each side as a length-1 array, and a sequence
    // holding a single `(min, max)` pair means the same thing. Each side
    // broadcasts on its own, so a scalar lower bound pairs with a vector upper
    // one.
    let lb: Vec<f64> = if lb.len() == 1 && n != 1 { vec![lb[0]; n] } else { lb };
    let ub: Vec<f64> = if ub.len() == 1 && n != 1 { vec![ub[0]; n] } else { ub };

    if lb.len() != n || ub.len() != n {
        return Err(PMFError::value(
            "The number of bounds is not compatible with the length of `x0`.",
        ));
    }
    if lb.iter().zip(&ub).any(|(l, u)| u < l) {
        return Err(PMFError::value(
            "An upper bound is less than the corresponding lower bound.",
        ));
    }
    Ok(Some(Bounds { lb, ub }))
}

//-----------------------------------------------------------------------------#
// ---- BOX CONSTRAINTS AS AN OBJECT
//-----------------------------------------------------------------------------#

// RUST
//-----------------------------------------------------------------------------#
/// `np.atleast_1d` for one side: a scalar becomes a single element and a
/// sequence keeps its length. Broadcasting the sides against each other comes
/// afterwards, once all three lengths are known.
fn at_least_1d(v: Option<&Bound<'_, PyAny>>, default: f64) -> PMFResult<Vec<f64>> {
    let Some(v) = v.filter(|v| !v.is_none()) else { return Ok(vec![default]) };
    if let Ok(s) = v.extract::<f64>() {
        return Ok(vec![s]);
    }
    v.extract()
        .map_err(|_| PMFError::value("Lower and upper bounds must be dense arrays."))
}

/// The same for `keep_feasible`, cast element-wise to `bool` - so a number
/// counts, and zero is false.
fn at_least_1d_bool(v: Option<&Bound<'_, PyAny>>) -> PMFResult<Vec<bool>> {
    let Some(v) = v.filter(|v| !v.is_none()) else { return Ok(vec![false]) };
    if let Ok(b) = v.extract::<bool>() {
        return Ok(vec![b]);
    }
    if let Ok(xs) = v.extract::<Vec<bool>>() {
        return Ok(xs);
    }
    let xs: Vec<f64> = v
        .extract()
        .map_err(|_| PMFError::value("`keep_feasible` must be a dense array."))?;
    Ok(xs.into_iter().map(|x: f64| x != 0.0).collect())
}

/// A `bool` NumPy array, or a list without NumPy.
fn to_bool_array<'py>(py: Python<'py>, x: &[bool]) -> PyResult<Bound<'py, PyAny>> {
    let list: Bound<'_, PyList> = PyList::new(py, x)?;
    match py.import("numpy") {
        Ok(np) => np.getattr("asarray")?.call1((list, "bool")),
        Err(_) => Ok(list.into_any()),
    }
}

// Named `PyBounds` in Rust because `crate::optimize::objective::Bounds` is the
// plain `lb`/`ub` pair the minimizers work with, and that one has to stay
// Python-free.
/// # Box Constraints [Bounds]
/// Lower and upper bounds on the variables, as `lb <= x <= ub`.
///
/// ## Description
/// `minimize` takes either this or the sequence of `(min, max)` pairs.
/// The three arguments are broadcast against one another, so one number
/// fences in every variable; a side left out is unbounded. Setting `lb`
/// equal to `ub` for a variable fixes it at that value.
///
/// Holding the bounds is all this does - enforcing them is the minimizer's job,
/// and `keep_feasible` is carried for compatibility but no method here reads
/// it; it is reserved for constrained methods that must never step outside.
///
/// The object is read-only: build a new one rather than assigning to `lb` or
/// `ub`, which is the same rule the result objects follow.
///
/// ## Arguments
/// * `lb` — Lower bounds: a number, or one per variable. `None` means `-inf`,
///   that is, unbounded below (default: `None`).
/// * `ub` — Upper bounds, the same way. `None` means `+inf` (default: `None`).
/// * `keep_feasible` — Whether to hold each component feasible throughout, a
///   bool or one per variable. `None` means `False` (default: `None`).
///
/// ## Methods
/// * `lb`, `ub` — The bounds, as NumPy arrays of the broadcast length.
/// * `keep_feasible` — The flags, as a boolean array.
/// * `residual(x)` — The slack `(x - lb, ub - x)`; a negative entry in either
///   means that component of `x` lies outside its bound.
///
/// ## Returns
/// A frozen `Bounds`, suitable for `minimize`'s `bounds` argument.
///
/// ## Examples
/// ```
/// >>> import numpy as np
/// >>> from rustylab.optimize import Bounds, minimize
///
/// >>> b = Bounds(0.0, 0.8)              # one number fences in every variable
/// >>> b
/// Bounds(array([0.]), array([0.8]))
/// >>> res = minimize(lambda x: float((x - 2.0) @ (x - 2.0)), [0.5, 0.5], bounds=b)
/// >>> [round(float(v), 4) for v in res.x]
/// [0.8, 0.8]
///
/// >>> lo, hi = Bounds([0.0, 1.0], [2.0, 3.0]).residual([0.5, 2.0])
/// >>> [float(v) for v in lo], [float(v) for v in hi]
/// ([0.5, 1.0], [1.5, 1.0])
/// ```
///
/// ## References
/// * [Constrained optimization](https://en.wikipedia.org/wiki/Constrained_optimization)
/// * [A Limited Memory Algorithm for Bound Constrained Optimization](https://doi.org/10.1137/0916069)
#[pyclass(name = "Bounds", module = "rustylab.optimize", frozen, skip_from_py_object)]
#[derive(Debug, Clone)]
pub struct PyBounds {
    lb: Vec<f64>,
    ub: Vec<f64>,
    keep_feasible: Vec<bool>,
}

// PYTHON
//-----------------------------------------------------------------------------#
#[pymethods]
impl PyBounds {
    #[new]
    #[pyo3(signature = (lb = None, ub = None, keep_feasible = None))]
    fn new(
        lb: Option<&Bound<'_, PyAny>>, ub: Option<&Bound<'_, PyAny>>,
        keep_feasible: Option<&Bound<'_, PyAny>>,
    ) -> PMFResult<Self> {
        let lb: Vec<f64> = at_least_1d(lb, f64::NEG_INFINITY)?;
        let ub: Vec<f64> = at_least_1d(ub, f64::INFINITY)?;
        let keep_feasible: Vec<bool> = at_least_1d_bool(keep_feasible)?;
        if lb.is_empty() || ub.is_empty() {
            return Err(PMFError::value("`lb` and `ub` must be non-empty."));
        }
        // NumPy's rule for one dimension: every length is either the common one
        // or exactly one.
        let n: usize = lb.len().max(ub.len()).max(keep_feasible.len());
        let fits = |len: usize| len == n || len == 1;
        if !(fits(lb.len()) && fits(ub.len()) && fits(keep_feasible.len())) {
            return Err(PMFError::value(
                "`lb`, `ub`, and `keep_feasible` must be broadcastable.",
            ));
        }
        Ok(Self {
            lb: if lb.len() == 1 { vec![lb[0]; n] } else { lb },
            ub: if ub.len() == 1 { vec![ub[0]; n] } else { ub },
            keep_feasible: if keep_feasible.len() == 1 {
                vec![keep_feasible[0]; n]
            } else {
                keep_feasible
            },
        })
    }

    #[getter]
    fn lb<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        to_array(py, &self.lb)
    }

    #[getter]
    fn ub<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        to_array(py, &self.ub)
    }

    #[getter]
    fn keep_feasible<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        to_bool_array(py, &self.keep_feasible)
    }

    /// `(x - lb, ub - x)`, broadcasting a single-element `x` as NumPy would.
    fn residual<'py>(
        &self, py: Python<'py>, x: Vec<f64>,
    ) -> PMFResult<(Bound<'py, PyAny>, Bound<'py, PyAny>)> {
        let n: usize = self.lb.len();
        if x.len() != n && x.len() != 1 {
            return Err(PMFError::value(format!(
                "`x` has length {}, which does not broadcast against bounds of length {n}.",
                x.len()
            )));
        }
        let at = |i: usize| if x.len() == 1 { x[0] } else { x[i] };
        let lower: Vec<f64> = (0..n).map(|i: usize| at(i) - self.lb[i]).collect();
        let upper: Vec<f64> = (0..n).map(|i: usize| self.ub[i] - at(i)).collect();
        Ok((to_array(py, &lower)?, to_array(py, &upper)?))
    }

    /// Prints the arrays, and mentions `keep_feasible` only when some
    /// component asks for it.
    fn __repr__(&self, py: Python<'_>) -> PyResult<String> {
        let lb: String = to_array(py, &self.lb)?.repr()?.to_string();
        let ub: String = to_array(py, &self.ub)?.repr()?.to_string();
        let mut out: String = format!("Bounds({lb}, {ub}");
        if self.keep_feasible.iter().any(|&k| k) {
            let kf: String = to_bool_array(py, &self.keep_feasible)?.repr()?.to_string();
            out.push_str(&format!(", keep_feasible={kf}"));
        }
        out.push(')');
        Ok(out)
    }
}
