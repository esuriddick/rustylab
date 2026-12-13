//-----------------------------------------------------------------------------#
// ---- CRATES (PYTHON)
//-----------------------------------------------------------------------------#
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyList, PyTuple};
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

//-----------------------------------------------------------------------------#
// ---- RESULT OF tanhsinh
//-----------------------------------------------------------------------------#

// PYTHON
//-----------------------------------------------------------------------------#
/// # Tanh-Sinh Result [TanhSinhResult]
/// The outcome of one `tanhsinh` call, or its state as `callback` sees it.
///
/// ## Description
/// Read-only. Fields are attributes (`res.integral`) and mapping keys
/// (`res['integral']`); `keys()` lists them. Each field has the broadcast
/// shape of the limits and arguments, or is a plain number when all of them
/// are scalars.
///
/// ## Methods
/// * `keys()` — The field names, alphabetically.
///
/// ## Returns
/// An object with these fields:
/// * `error` — The estimate of the error (its logarithm with `log=True`);
///             NaN before three levels were summed.
/// * `integral` — The estimate of the integral (its logarithm with
///                `log=True`).
/// * `maxlevel` — The last level summed.
/// * `nfev` — Number of points at which the integrand was evaluated.
/// * `status` — `0` converged, `-2` `maxlevel` reached first, `-3` a
///              non-finite value was met, `-4` stopped by `callback`, `1`
///              still running (seen by `callback` only).
/// * `success` — `True` where `status` is `0`.
///
/// ## Examples
/// ```
/// >>> import numpy as np
/// >>> from rustylab.integrate import tanhsinh
///
/// >>> res = tanhsinh(np.cos, 0, 1)
/// >>> res.success, res.status
/// (True, 0)
/// >>> res['nfev'] == res.nfev
/// True
/// >>> res.keys()
/// ['error', 'integral', 'maxlevel', 'nfev', 'status', 'success']
/// ```
///
/// ## References
/// * [Tanh-sinh quadrature](https://en.wikipedia.org/wiki/Tanh-sinh_quadrature)
#[pyclass(name = "TanhSinhResult", module = "rustylab.integrate", frozen, skip_from_py_object)]
pub struct TanhSinhResult {
    /// The estimate of the error.
    #[pyo3(get)]
    pub error: Py<PyAny>,
    /// The estimate of the integral.
    #[pyo3(get)]
    pub integral: Py<PyAny>,
    /// The last level summed.
    #[pyo3(get)]
    pub maxlevel: Py<PyAny>,
    /// Number of points at which the integrand was evaluated.
    #[pyo3(get)]
    pub nfev: Py<PyAny>,
    /// `0` converged, `-2` maxlevel, `-3` non-finite, `-4` callback, `1` running.
    #[pyo3(get)]
    pub status: Py<PyAny>,
    /// `True` where `status` is `0`.
    #[pyo3(get)]
    pub success: Py<PyAny>,
}

/// Field names, alphabetically: the order `keys()` returns and `__repr__`
/// prints.
const TANHSINH_KEYS: [&str; 6] = ["error", "integral", "maxlevel", "nfev", "status", "success"];

impl TanhSinhResult {
    fn field<'py>(&self, py: Python<'py>, key: &str) -> Option<Bound<'py, PyAny>> {
        let v: &Py<PyAny> = match key {
            "error" => &self.error,
            "integral" => &self.integral,
            "maxlevel" => &self.maxlevel,
            "nfev" => &self.nfev,
            "status" => &self.status,
            "success" => &self.success,
            _ => return None,
        };
        Some(v.bind(py).clone())
    }
}

#[pymethods]
impl TanhSinhResult {
    fn __getitem__<'py>(&self, py: Python<'py>, key: &str) -> PMFResult<Bound<'py, PyAny>> {
        self.field(py, key).ok_or_else(|| PMFError::key(key))
    }

    fn __contains__(&self, key: &str) -> bool {
        TANHSINH_KEYS.contains(&key)
    }

    fn keys(&self) -> Vec<&'static str> {
        TANHSINH_KEYS.to_vec()
    }

    /// Key-per-line, right-aligned on the longest key, as `QuadVecResult`.
    fn __repr__(&self, py: Python<'_>) -> PyResult<String> {
        let width: usize = TANHSINH_KEYS.iter().map(|k: &&str| k.len()).max().unwrap_or(0);
        let mut lines: Vec<String> = Vec::with_capacity(TANHSINH_KEYS.len());
        for k in TANHSINH_KEYS {
            let v: Bound<'_, PyAny> = self.field(py, k).expect("listed key");
            let text: String = v.str()?.to_string().replace('\n', &format!("\n{}", " ".repeat(width + 2)));
            lines.push(format!("{k:>width$}: {text}"));
        }
        Ok(lines.join("\n"))
    }
}

//-----------------------------------------------------------------------------#
// ---- RESULT OF nsum
//-----------------------------------------------------------------------------#

// PYTHON
//-----------------------------------------------------------------------------#
/// # Series Sum Result [NsumResult]
/// The outcome of one `nsum` call.
///
/// ## Description
/// Read-only. Fields are attributes (`res.sum`) and mapping keys
/// (`res['sum']`); `keys()` lists them. Each field has the broadcast shape of
/// `a`, `b`, `step` and the arguments, or is a plain number when all of them
/// are scalars.
///
/// ## Methods
/// * `keys()` — The field names, alphabetically.
///
/// ## Returns
/// An object with these fields:
/// * `error` — The estimate of the error (its logarithm with `log=True`).
/// * `nfev` — Number of points at which `f` was evaluated.
/// * `status` — `0` converged, `-1` invalid `a`, `b` or `step`, `-2` the
///              integral of the tail did not converge (the sum may diverge),
///              `-3` a non-finite value was met, `-4` the error estimate
///              exceeds the tolerances.
/// * `success` — `True` where `status` is `0`.
/// * `sum` — The estimate of the sum (its logarithm with `log=True`).
///
/// ## Examples
/// ```
/// >>> import numpy as np
/// >>> from rustylab.integrate import nsum
///
/// >>> res = nsum(lambda k: k**-2.0, 1, np.inf)
/// >>> res.success, res.status
/// (True, 0)
/// >>> res['nfev'] == res.nfev
/// True
/// >>> res.keys()
/// ['error', 'nfev', 'status', 'success', 'sum']
/// ```
///
/// ## References
/// * [Series (mathematics)](https://en.wikipedia.org/wiki/Series_(mathematics))
#[pyclass(name = "NsumResult", module = "rustylab.integrate", frozen, skip_from_py_object)]
pub struct NsumResult {
    /// The estimate of the error.
    #[pyo3(get)]
    pub error: Py<PyAny>,
    /// Number of points at which `f` was evaluated.
    #[pyo3(get)]
    pub nfev: Py<PyAny>,
    /// `0` converged, `-1` invalid, `-2` tail not converged, `-3` non-finite, `-4` tolerances.
    #[pyo3(get)]
    pub status: Py<PyAny>,
    /// `True` where `status` is `0`.
    #[pyo3(get)]
    pub success: Py<PyAny>,
    /// The estimate of the sum.
    #[pyo3(get)]
    pub sum: Py<PyAny>,
}

/// Field names, alphabetically: the order `keys()` returns and `__repr__`
/// prints.
const NSUM_KEYS: [&str; 5] = ["error", "nfev", "status", "success", "sum"];

impl NsumResult {
    fn field<'py>(&self, py: Python<'py>, key: &str) -> Option<Bound<'py, PyAny>> {
        let v: &Py<PyAny> = match key {
            "error" => &self.error,
            "nfev" => &self.nfev,
            "status" => &self.status,
            "success" => &self.success,
            "sum" => &self.sum,
            _ => return None,
        };
        Some(v.bind(py).clone())
    }
}

#[pymethods]
impl NsumResult {
    fn __getitem__<'py>(&self, py: Python<'py>, key: &str) -> PMFResult<Bound<'py, PyAny>> {
        self.field(py, key).ok_or_else(|| PMFError::key(key))
    }

    fn __contains__(&self, key: &str) -> bool {
        NSUM_KEYS.contains(&key)
    }

    fn keys(&self) -> Vec<&'static str> {
        NSUM_KEYS.to_vec()
    }

    /// Key-per-line, right-aligned on the longest key, as `QuadVecResult`.
    fn __repr__(&self, py: Python<'_>) -> PyResult<String> {
        let width: usize = NSUM_KEYS.iter().map(|k: &&str| k.len()).max().unwrap_or(0);
        let mut lines: Vec<String> = Vec::with_capacity(NSUM_KEYS.len());
        for k in NSUM_KEYS {
            let v: Bound<'_, PyAny> = self.field(py, k).expect("listed key");
            let text: String = v.str()?.to_string().replace('\n', &format!("\n{}", " ".repeat(width + 2)));
            lines.push(format!("{k:>width$}: {text}"));
        }
        Ok(lines.join("\n"))
    }
}

//-----------------------------------------------------------------------------#
// ---- RESULT OF cubature
//-----------------------------------------------------------------------------#

// PYTHON
//-----------------------------------------------------------------------------#
/// # Cubature Result [CubatureResult]
/// The outcome of one `cubature` call.
///
/// ## Description
/// Read-only. Fields are attributes (`res.estimate`) and mapping keys
/// (`res['estimate']`); `keys()` lists them.
///
/// ## Methods
/// * `keys()` — The field names, alphabetically.
///
/// ## Returns
/// An object with these fields:
/// * `atol` — The absolute tolerance used.
/// * `error` — The error estimate of each component of the integral.
/// * `estimate` — The integral: a number, or an array of the shape of one
///                value of the integrand.
/// * `nfev` — Number of points at which the integrand was evaluated.
/// * `regions` — The final regions, as `CubatureRegion`s, in increasing
///               order of their lower corners.
/// * `rtol` — The relative tolerance used.
/// * `status` — `'converged'` or `'not_converged'`.
/// * `subdivisions` — Number of regions split.
/// * `success` — `True` if `status` is `'converged'`.
///
/// ## Examples
/// ```
/// >>> from rustylab.integrate import cubature
///
/// >>> res = cubature(lambda x: x.sum(axis=1), [0, 0], [1, 1])
/// >>> res.success, res.status
/// (True, 'converged')
/// >>> res['nfev'] == res.nfev
/// True
/// >>> res.keys()
/// ['atol', 'error', 'estimate', 'nfev', 'regions', 'rtol', 'status', 'subdivisions', 'success']
/// ```
///
/// ## References
/// * [Cubature](https://en.wikipedia.org/wiki/Numerical_integration#Multidimensional_integrals)
#[pyclass(name = "CubatureResult", module = "rustylab.integrate", frozen, skip_from_py_object)]
pub struct CubatureResult {
    /// The absolute tolerance used.
    #[pyo3(get)]
    pub atol: f64,
    /// The error estimate of each component.
    #[pyo3(get)]
    pub error: Py<PyAny>,
    /// The estimate of the integral.
    #[pyo3(get)]
    pub estimate: Py<PyAny>,
    /// Number of points at which the integrand was evaluated.
    #[pyo3(get)]
    pub nfev: usize,
    /// The final regions.
    #[pyo3(get)]
    pub regions: Py<PyList>,
    /// The relative tolerance used.
    #[pyo3(get)]
    pub rtol: f64,
    /// `'converged'` or `'not_converged'`.
    #[pyo3(get)]
    pub status: String,
    /// Number of regions split.
    #[pyo3(get)]
    pub subdivisions: usize,
}

/// Field names, alphabetically: the order `keys()` returns and `__repr__`
/// prints.
const CUBATURE_KEYS: [&str; 9] = ["atol", "error", "estimate", "nfev", "regions", "rtol", "status", "subdivisions", "success"];

impl CubatureResult {
    fn field<'py>(&self, py: Python<'py>, key: &str) -> PyResult<Option<Bound<'py, PyAny>>> {
        let v: Bound<'py, PyAny> = match key {
            "atol" => self.atol.into_pyobject(py)?.into_any(),
            "error" => self.error.bind(py).clone(),
            "estimate" => self.estimate.bind(py).clone(),
            "nfev" => self.nfev.into_pyobject(py)?.into_any(),
            "regions" => self.regions.bind(py).clone().into_any(),
            "rtol" => self.rtol.into_pyobject(py)?.into_any(),
            "status" => self.status.as_str().into_pyobject(py)?.into_any(),
            "subdivisions" => self.subdivisions.into_pyobject(py)?.into_any(),
            "success" => PyBool::new(py, self.success()).to_owned().into_any(),
            _ => return Ok(None),
        };
        Ok(Some(v))
    }
}

#[pymethods]
impl CubatureResult {
    /// `True` if every component met the tolerances.
    #[getter]
    fn success(&self) -> bool {
        self.status == "converged"
    }

    fn __getitem__<'py>(&self, py: Python<'py>, key: &str) -> PMFResult<Bound<'py, PyAny>> {
        self.field(py, key)?.ok_or_else(|| PMFError::key(key))
    }

    fn __contains__(&self, key: &str) -> bool {
        CUBATURE_KEYS.contains(&key)
    }

    fn keys(&self) -> Vec<&'static str> {
        CUBATURE_KEYS.to_vec()
    }

    /// Key-per-line, right-aligned on the longest key, as `QuadVecResult`;
    /// `regions` by its count, as there may be thousands.
    fn __repr__(&self, py: Python<'_>) -> PyResult<String> {
        let width: usize = CUBATURE_KEYS.iter().map(|k: &&str| k.len()).max().unwrap_or(0);
        let mut lines: Vec<String> = Vec::with_capacity(CUBATURE_KEYS.len());
        for k in CUBATURE_KEYS {
            let text: String = if k == "regions" {
                format!("[{} CubatureRegion]", self.regions.bind(py).len())
            } else {
                let v: Bound<'_, PyAny> = self.field(py, k)?.expect("listed key");
                v.str()?.to_string().replace('\n', &format!("\n{}", " ".repeat(width + 2)))
            };
            lines.push(format!("{k:>width$}: {text}"));
        }
        Ok(lines.join("\n"))
    }
}

// PYTHON
//-----------------------------------------------------------------------------#
/// # Cubature Region [CubatureRegion]
/// One final region of a `cubature` call, with its share of the integral.
///
/// ## Description
/// Read-only. Fields are attributes (`r.estimate`) and mapping keys
/// (`r['estimate']`); `keys()` lists them. The estimates of all the regions
/// add up to the result's, their errors to its error.
///
/// ## Methods
/// * `keys()` — The field names, alphabetically.
///
/// ## Returns
/// An object with these fields:
/// * `a` — The lower corner, one coordinate per dimension.
/// * `b` — The upper corner; `a[i] < b[i]` on every axis whose limits differ,
///         whatever order they were given in.
/// * `error` — The error estimate of each component over the region.
/// * `estimate` — The integral over the region, with the sign the order of
///                the limits gives the whole.
///
/// ## Examples
/// ```
/// >>> import numpy as np
/// >>> from rustylab.integrate import cubature
///
/// >>> res = cubature(lambda x: np.ones(len(x)), [0, 0], [1, 1], points=[[0.5, 0.5]])
/// >>> len(res.regions)
/// 4
/// >>> r = res.regions[0]
/// >>> r.a, r.b, round(r.estimate, 12)
/// (array([0., 0.]), array([0.5, 0.5]), 0.25)
/// >>> r.keys()
/// ['a', 'b', 'error', 'estimate']
/// ```
///
/// ## References
/// * [Cubature](https://en.wikipedia.org/wiki/Numerical_integration#Multidimensional_integrals)
#[pyclass(name = "CubatureRegion", module = "rustylab.integrate", frozen, skip_from_py_object)]
pub struct CubatureRegion {
    /// The lower corner.
    #[pyo3(get)]
    pub a: Py<PyAny>,
    /// The upper corner.
    #[pyo3(get)]
    pub b: Py<PyAny>,
    /// The error estimate of each component over the region.
    #[pyo3(get)]
    pub error: Py<PyAny>,
    /// The integral over the region.
    #[pyo3(get)]
    pub estimate: Py<PyAny>,
}

/// Field names, alphabetically: the order `keys()` returns and `__repr__`
/// prints.
const CUBATURE_REGION_KEYS: [&str; 4] = ["a", "b", "error", "estimate"];

impl CubatureRegion {
    fn field<'py>(&self, py: Python<'py>, key: &str) -> Option<Bound<'py, PyAny>> {
        let v: &Py<PyAny> = match key {
            "a" => &self.a,
            "b" => &self.b,
            "error" => &self.error,
            "estimate" => &self.estimate,
            _ => return None,
        };
        Some(v.bind(py).clone())
    }
}

#[pymethods]
impl CubatureRegion {
    fn __getitem__<'py>(&self, py: Python<'py>, key: &str) -> PMFResult<Bound<'py, PyAny>> {
        self.field(py, key).ok_or_else(|| PMFError::key(key))
    }

    fn __contains__(&self, key: &str) -> bool {
        CUBATURE_REGION_KEYS.contains(&key)
    }

    fn keys(&self) -> Vec<&'static str> {
        CUBATURE_REGION_KEYS.to_vec()
    }

    /// One line: `CubatureRegion(a=..., b=..., estimate=..., error=...)`.
    fn __repr__(&self, py: Python<'_>) -> PyResult<String> {
        let show = |k: &str| -> PyResult<String> {
            Ok(self.field(py, k).expect("listed key").repr()?.to_string().split_whitespace().collect::<Vec<&str>>().join(" "))
        };
        Ok(format!("CubatureRegion(a={}, b={}, estimate={}, error={})", show("a")?, show("b")?, show("estimate")?, show("error")?))
    }
}
