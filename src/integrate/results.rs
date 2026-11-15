//-----------------------------------------------------------------------------#
// ---- CRATES (PYTHON)
//-----------------------------------------------------------------------------#
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyTuple};
use crate::pyerr::{PMFError, PMFResult};

//-----------------------------------------------------------------------------#
// ---- RESULT OF quad_vec
//-----------------------------------------------------------------------------#

// PYTHON
//-----------------------------------------------------------------------------#
/// # Vector Quadrature Result [QuadVecResult]
/// Diagnostics of one `quad_vec` run, returned with `full_output=True`.
///
/// ## Description
/// Read-only. Fields are attributes (`res.neval`) and mapping keys
/// (`res['neval']`); `keys()` lists them.
///
/// ## Methods
/// * `keys()` — The field names, alphabetically.
///
/// ## Returns
/// An object with these fields:
/// * `errors` — The error estimate of each final subinterval.
/// * `integrals` — The integral over each final subinterval, one row per
///                 subinterval, in the shape the integrand returns; `nan`
///                 for a subinterval whose integral did not fit in
///                 `cache_size`.
/// * `intervals` — The final subintervals, one `[start, end]` row each, in
///                 ascending order.
/// * `message` — The status in words.
/// * `neval` — Number of calls to the integrand.
/// * `status` — `0` the requested accuracy was reached, `1` the subinterval
///              limit was reached first, `2` roundoff error prevents the
///              requested accuracy, `3` the integrand returned a non-finite
///              value.
/// * `success` — `True` if `status` is `0`.
///
/// ## Examples
/// ```
/// >>> from rustylab.integrate import quad_vec
///
/// >>> res, err, info = quad_vec(lambda x: [x, x**2], 0, 1, full_output=True)
/// >>> info.success, info.status
/// (True, 0)
/// >>> info['neval'] == info.neval
/// True
/// >>> info.keys()
/// ['errors', 'integrals', 'intervals', 'message', 'neval', 'status', 'success']
/// ```
///
/// ## References
/// * [Adaptive quadrature](https://en.wikipedia.org/wiki/Adaptive_quadrature)
#[pyclass(name = "QuadVecResult", module = "rustylab.integrate", frozen, skip_from_py_object)]
pub struct QuadVecResult {
    /// The error estimate of each final subinterval.
    #[pyo3(get)]
    pub errors: Py<PyAny>,
    /// The integral over each final subinterval.
    #[pyo3(get)]
    pub integrals: Py<PyAny>,
    /// The final subintervals, one `[start, end]` row each.
    #[pyo3(get)]
    pub intervals: Py<PyAny>,
    /// The status in words.
    #[pyo3(get)]
    pub message: String,
    /// Number of calls to the integrand.
    #[pyo3(get)]
    pub neval: usize,
    /// `0` success, `1` limit reached, `2` roundoff, `3` non-finite values.
    #[pyo3(get)]
    pub status: i32,
}

/// Field names, alphabetically: the order `keys()` returns and `__repr__`
/// prints.
const QUADVEC_KEYS: [&str; 7] = ["errors", "integrals", "intervals", "message", "neval", "status", "success"];

impl QuadVecResult {
    fn field<'py>(&self, py: Python<'py>, key: &str) -> PyResult<Option<Bound<'py, PyAny>>> {
        let v: Bound<'py, PyAny> = match key {
            "errors" => self.errors.bind(py).clone(),
            "integrals" => self.integrals.bind(py).clone(),
            "intervals" => self.intervals.bind(py).clone(),
            "message" => self.message.as_str().into_pyobject(py)?.into_any(),
            "neval" => self.neval.into_pyobject(py)?.into_any(),
            "status" => self.status.into_pyobject(py)?.into_any(),
            "success" => PyBool::new(py, self.status == 0).to_owned().into_any(),
            _ => return Ok(None),
        };
        Ok(Some(v))
    }
}

#[pymethods]
impl QuadVecResult {
    /// `True` if the requested accuracy was reached.
    #[getter]
    fn success(&self) -> bool {
        self.status == 0
    }

    fn __getitem__<'py>(&self, py: Python<'py>, key: &str) -> PMFResult<Bound<'py, PyAny>> {
        self.field(py, key)?.ok_or_else(|| PMFError::key(key))
    }

    fn __contains__(&self, key: &str) -> bool {
        QUADVEC_KEYS.contains(&key)
    }

    fn keys(&self) -> Vec<&'static str> {
        QUADVEC_KEYS.to_vec()
    }

    /// Key-per-line, right-aligned on the longest key, values as Python's
    /// `str` renders them; the layout `OptimizeResult` uses.
    fn __repr__(&self, py: Python<'_>) -> PyResult<String> {
        let width: usize = QUADVEC_KEYS.iter().map(|k: &&str| k.len()).max().unwrap_or(0);
        let mut lines: Vec<String> = Vec::with_capacity(QUADVEC_KEYS.len());
        for k in QUADVEC_KEYS {
            let v: Bound<'_, PyAny> = self.field(py, k)?.expect("listed key");
            let text: String = v.str()?.to_string().replace('\n', &format!("\n{}", " ".repeat(width + 2)));
            lines.push(format!("{k:>width$}: {text}"));
        }
        Ok(lines.join("\n"))
    }
}

//-----------------------------------------------------------------------------#
// ---- INTEGRAND WITH ITS EXTRA ARGUMENTS
//-----------------------------------------------------------------------------#
// `quad_vec` hands the integrand to a map-like `workers` callable, which takes
// a function of one argument. This binds the extra `args`, and pickles as its
// two parts, so a process pool can ship it to its workers.

// PYTHON
//-----------------------------------------------------------------------------#
/// `func(x, *args)` as a function of `x` alone.
#[pyclass(name = "_BoundIntegrand", module = "rustylab.integrate", frozen)]
pub struct BoundIntegrand {
    func: Py<PyAny>,
    args: Py<PyTuple>,
}

#[pymethods]
impl BoundIntegrand {
    #[new]
    pub fn new(func: Py<PyAny>, args: Py<PyTuple>) -> Self {
        Self { func, args }
    }

    fn __call__<'py>(&self, py: Python<'py>, x: Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
        let mut items: Vec<Bound<'py, PyAny>> = vec![x];
        items.extend(self.args.bind(py).iter());
        self.func.bind(py).call1(PyTuple::new(py, items)?)
    }

    fn __reduce__<'py>(slf: &Bound<'py, Self>) -> PyResult<Bound<'py, PyTuple>> {
        let py: Python<'py> = slf.py();
        let me = slf.get();
        let parts: Bound<'py, PyTuple> = PyTuple::new(py, [me.func.bind(py).clone(), me.args.bind(py).clone().into_any()])?;
        PyTuple::new(py, [slf.get_type().into_any(), parts.into_any()])
    }
}
