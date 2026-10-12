//-----------------------------------------------------------------------------#
// ---- CRATES (PYTHON)
//-----------------------------------------------------------------------------#
use pyo3::prelude::*;
use pyo3::types::{PyByteArray, PyDict, PyString, PyTuple};
use crate::pyerr::{PMFError, PMFResult};

//-----------------------------------------------------------------------------#
// ---- CRATES (RUST)
//-----------------------------------------------------------------------------#
use std::cell::RefCell;
use std::rc::Rc;
use crate::optimize::linalg::Mat;
use crate::optimize::objective::{FdScheme, GradSpec};
use crate::optimize::results::OptimizeResult;

//-----------------------------------------------------------------------------#
// ---- PYTHON ↔ RUST BRIDGE FOR THE MINIMIZERS
//-----------------------------------------------------------------------------#
// The Rust minimizers only see `FnMut(&[f64]) -> f64` closures, and the root
// finders `Fn(f64, &Args) -> f64` ones. This file builds both from Python
// callables, with one error discipline: the first exception raised by a
// callback is stored, every later call short-circuits to NaN without
// re-entering Python, and the caller re-raises the stored exception once the
// solver returns. The original `PyErr` is kept, so a user's
// `ZeroDivisionError` surfaces as a `ZeroDivisionError`.

// RUST
//-----------------------------------------------------------------------------#
pub type BoxFun<'a> = Box<dyn FnMut(&[f64]) -> f64 + 'a>;
pub type BoxGrad<'a> = Box<dyn FnMut(&[f64], &mut Vec<f64>) + 'a>;

/// `x` viewed as raw bytes, for handing a whole vector to NumPy in one call.
/// `f64` has no padding or invalid bit patterns, so the view is always valid,
/// and NumPy reads native-endian `float64` from it.
fn as_bytes(x: &[f64]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(x.as_ptr().cast::<u8>(), std::mem::size_of_val(x)) }
}

/// The NumPy entry points the bridge uses, resolved once per `minimize` call.
/// Looking them up again on every objective evaluation would cost two dict
/// lookups per call, and a minimizer makes hundreds of thousands of them.
///
/// Vectors cross the boundary as bytes rather than as lists: `np.frombuffer`
/// and `ndarray.tobytes` move `8n` bytes with a `memcpy`, where a list costs
/// `n` boxed Python floats in each direction. `pyo3`'s zero-copy `PyBuffer`
/// would be better still, but it is unavailable under this crate's
/// `abi3-py310` limited API (it needs 3.11+).
struct NumPy<'py> {
    frombuffer: Bound<'py, PyAny>,
    asarray: Bound<'py, PyAny>,
}

impl<'py> NumPy<'py> {
    fn get(py: Python<'py>) -> Option<Self> {
        let np: Bound<'_, PyModule> = py.import("numpy").ok()?;
        Some(Self {
            frombuffer: np.getattr("frombuffer").ok()?,
            asarray: np.getattr("asarray").ok()?,
        })
    }

    /// A fresh, writable `float64` array holding `x`. Built over a `bytearray`,
    /// which is writable and referenced by nothing else, so a callback may
    /// modify its argument without corrupting the minimizer's state - with one
    /// copy of `x`, where `bytes` followed by `.copy()` took two.
    fn array(&self, py: Python<'py>, x: &[f64]) -> PyResult<Bound<'py, PyAny>> {
        let buf: Bound<'_, PyByteArray> = PyByteArray::new(py, as_bytes(x));
        self.frombuffer.call1((buf, "float64"))
    }

    /// Copy a gradient into `out`, returning how many elements the callback
    /// actually produced. `asarray` is a no-op for an array that is already
    /// `float64`, and `tobytes` yields a contiguous block whatever the input's
    /// strides or dtype were.
    fn read_into(&self, g: &Bound<'py, PyAny>, out: &mut Vec<f64>) -> PyResult<usize> {
        let bytes: Bound<'_, PyAny> = self.asarray.call1((g, "float64"))?.call_method0("tobytes")?;
        let bytes: &[u8] = bytes.extract()?;
        out.clear();
        out.extend(bytes.chunks_exact(8).map(|c| f64::from_ne_bytes(c.try_into().unwrap())));
        Ok(out.len())
    }
}

/// Pull one option out of a solver's `options` dict, leaving the dict itself
/// untouched. A key set to `None` counts as absent.
pub fn opt<'py, T>(options: &Bound<'py, PyDict>, key: &str) -> PyResult<Option<T>>
where
    T: for<'a> FromPyObject<'a, 'py, Error = PyErr>,
{
    match options.get_item(key)? {
        Some(v) if !v.is_none() => Ok(Some(v.extract()?)),
        _ => Ok(None),
    }
}

/// `x` as a NumPy array when NumPy is importable (what callbacks expect:
/// `x**2`, `x @ A`), otherwise as a plain list — NumPy is not a hard dependency.
pub fn to_array<'py>(py: Python<'py>, x: &[f64]) -> PyResult<Bound<'py, PyAny>> {
    match NumPy::get(py) {
        Some(np) => np.array(py, x),
        None => Ok(x.to_vec().into_pyobject(py)?.into_any()),
    }
}

/// A `(rows x cols)` NumPy array, or a list of lists without NumPy. Used for
/// the small matrices a result carries, never for bulk data.
pub fn to_matrix<'py>(py: Python<'py>, rows: &[Vec<f64>]) -> PyResult<Bound<'py, PyAny>> {
    let items: Vec<Bound<'py, PyAny>> = rows.iter().map(|r| to_array(py, r)).collect::<PyResult<_>>()?;
    let list: Bound<'_, PyAny> = pyo3::types::PyList::new(py, items)?.into_any();
    match py.import("numpy") {
        Ok(np) => np.getattr("array")?.call1((list,)),
        Err(_) => Ok(list),
    }
}

/// `np.asarray(v).item()` without NumPy: a number, or a sequence holding
/// exactly one element, however deeply nested (`[f]`, `[[f]]`). Capped at
/// NumPy's 64 dimensions, so a list that contains itself errors instead of
/// recursing forever.
fn single_item(v: &Bound<'_, PyAny>) -> PyResult<f64> {
    let mut v: Bound<'_, PyAny> = v.clone();
    for _ in 0..64 {
        if let Ok(x) = v.extract::<f64>() {
            return Ok(x);
        }
        let mut items: Vec<Bound<'_, PyAny>> = v.extract()?;
        if items.len() != 1 {
            break;
        }
        v = items.pop().expect("one element");
    }
    Err(PMFError::value("not a single element").into())
}

/// `np.asarray(g).tobytes()` without NumPy: a flat sequence of floats as is,
/// or a sequence of rows (a Hessian as a list of lists) flattened row by row.
/// Anything else is a `ValueError`, as it is on the NumPy path, so `hess`
/// failures get the same `(n, n)` message either way.
fn read_flat(g: &Bound<'_, PyAny>) -> PyResult<Vec<f64>> {
    if let Ok(v) = g.extract::<Vec<f64>>() {
        return Ok(v);
    }
    g.extract::<Vec<Vec<f64>>>()
        .map(|rows: Vec<Vec<f64>>| rows.concat())
        .map_err(|_| PMFError::value("Expected a sequence of floats.").into())
}

/// Shared state of one `minimize` call: the extra `args` and the error slot.
pub struct PyCtx<'py> {
    py: Python<'py>,
    args: Vec<Bound<'py, PyAny>>,
    np: Option<NumPy<'py>>,
    err: RefCell<Option<PyErr>>,
}

impl<'py> PyCtx<'py> {
    /// `x` as the array callbacks receive, through the NumPy handles resolved once.
    fn array(&self, x: &[f64]) -> PyResult<Bound<'py, PyAny>> {
        match &self.np {
            Some(np) => np.array(self.py, x),
            None => Ok(x.to_vec().into_pyobject(self.py)?.into_any()),
        }
    }

    /// A tuple `args` is splatted, anything else is passed as a single extra
    /// argument (`args=5` ≡ `args=(5,)`).
    pub fn new(py: Python<'py>, args: Option<&Bound<'py, PyAny>>) -> Self {
        let args: Vec<Bound<'_, PyAny>> = match args {
            None => vec![],
            Some(a) if a.is_none() => vec![],
            Some(a) => match a.cast::<PyTuple>() {
                Ok(t) => t.iter().collect(),
                Err(_) => vec![a.clone()],
            },
        };
        Self { py, args, np: NumPy::get(py), err: RefCell::new(None) }
    }

    pub fn failed(&self) -> bool {
        self.err.borrow().is_some()
    }

    /// The first exception raised by any callback, if one was.
    pub fn take_err(&self) -> Option<PMFError> {
        self.err.borrow_mut().take().map(PMFError::from)
    }

    fn record(&self, e: PyErr) {
        let mut slot: std::cell::RefMut<'_, Option<PyErr>> = self.err.borrow_mut();
        if slot.is_none() {
            *slot = Some(e);
        }
    }

    fn call(&self, callable: &Bound<'py, PyAny>, x: &[f64]) -> PyResult<Bound<'py, PyAny>> {
        let arr: Bound<'_, PyAny> = self.array(x)?;
        if self.args.is_empty() {
            return callable.call1((arr,)); // the common case: no tuple to build
        }
        let mut items: Vec<Bound<'py, PyAny>> = Vec::with_capacity(1 + self.args.len());
        items.push(arr);
        items.extend(self.args.iter().cloned());
        callable.call1(PyTuple::new(self.py, items)?)
    }

    /// `callable(x, p, *args)`, for a Hessian-vector product.
    fn call2(
        &self, callable: &Bound<'py, PyAny>, x: &[f64], p: &[f64],
    ) -> PyResult<Bound<'py, PyAny>> {
        let (xa, pa) = (self.array(x)?, self.array(p)?);
        if self.args.is_empty() {
            return callable.call1((xa, pa));
        }
        let mut items: Vec<Bound<'py, PyAny>> = Vec::with_capacity(2 + self.args.len());
        items.push(xa);
        items.push(pa);
        items.extend(self.args.iter().cloned());
        callable.call1(PyTuple::new(self.py, items)?)
    }

    /// Coerce an objective's return value to `f64`: a Python/NumPy scalar
    /// directly, otherwise `np.asarray(fx).item()`, which also accepts a
    /// one-element array and rejects anything larger.
    fn as_scalar(&self, fx: &Bound<'py, PyAny>) -> PyResult<f64> {
        if let Ok(v) = fx.extract::<f64>() {
            return Ok(v);
        }
        let item: Result<f64, PyErr> = match &self.np {
            Some(np) => np.asarray.call1((fx,))
                .and_then(|a: Bound<'_, PyAny>| a.call_method0("item"))
                .and_then(|v: Bound<'_, PyAny>| v.extract::<f64>()),
            None => single_item(fx),
        };
        item.map_err(|_| PMFError::value(
            "The user-provided objective function must return a scalar value."
        ).into())
    }

    /// Read a gradient into `out`, checking its length. With NumPy present this
    /// is a single `memcpy` of `8n` bytes; without it, the object must be a
    /// plain sequence of floats.
    fn as_vector_into(&self, g: &Bound<'py, PyAny>, n: usize, out: &mut Vec<f64>) -> PyResult<()> {
        let len: usize = match &self.np {
            Some(np) => np.read_into(g, out)?,
            None => {
                *out = read_flat(g)?;
                out.len()
            }
        };
        if len != n {
            out.clear();
            out.resize(n, f64::NAN);
            return Err(PMFError::value(format!(
                "The gradient must have shape ({n},), got {len} element(s)."
            )).into());
        }
        Ok(())
    }

    /// `g(x, *args)` into `out`; all-NaN once any callback has failed.
    pub fn vector_into(&self, callable: &Bound<'py, PyAny>, x: &[f64], out: &mut Vec<f64>) {
        let fill_nan = |out: &mut Vec<f64>| { out.clear(); out.resize(x.len(), f64::NAN); };
        if self.failed() {
            return fill_nan(out);
        }
        if let Err(e) = self.call(callable, x).and_then(|r| self.as_vector_into(&r, x.len(), out)) {
            self.record(e);
            fill_nan(out);
        }
    }

    /// `hessp(x, p, *args)` into `out`; all-NaN once any callback has failed.
    pub fn hess_prod_into(
        &self, callable: &Bound<'py, PyAny>, x: &[f64], p: &[f64], out: &mut Vec<f64>,
    ) {
        let fill_nan = |out: &mut Vec<f64>| { out.clear(); out.resize(x.len(), f64::NAN); };
        if self.failed() {
            return fill_nan(out);
        }
        if let Err(e) = self.call2(callable, x, p).and_then(|r| self.as_vector_into(&r, x.len(), out)) {
            self.record(e);
            fill_nan(out);
        }
    }

    /// `hess(x, *args)` into `out`, which must already be `n×n`. A Hessian
    /// arrives flattened row by row, so the same reader as for gradients does
    /// the work; all-NaN once any callback has failed.
    pub fn matrix_into(&self, callable: &Bound<'py, PyAny>, x: &[f64], out: &mut Mat) {
        let n: usize = out.n;
        let fill_nan = |out: &mut Mat| out.data.iter_mut().for_each(|v| *v = f64::NAN);
        if self.failed() {
            return fill_nan(out);
        }
        let read: Result<(), PyErr> = self.call(callable, x).and_then(|r| {
            let mut flat: Vec<f64> = core::mem::take(&mut out.data);
            // Only a failure to read what `hess` returned is a shape problem: an
            // exception raised inside `hess` itself passes through untouched.
            let outcome: Result<(), PyErr> = self.as_vector_into(&r, n * n, &mut flat)
                .map_err(|e: PyErr| if PMFError::is_value_error(self.py, &e) {
                    PyErr::from(PMFError::value(format!("`hess` must return an ({n}, {n}) matrix.")))
                } else {
                    e
                });
            out.data = flat;
            outcome
        });
        if let Err(e) = read {
            self.record(e);
            fill_nan(out);
        }
    }

    /// `jac=True`: `fun` returns `(f, g)`. The gradient lands in `out`.
    pub fn scalar_and_vector(&self, callable: &Bound<'py, PyAny>, x: &[f64], out: &mut Vec<f64>) -> f64 {
        let fill_nan = |out: &mut Vec<f64>| { out.clear(); out.resize(x.len(), f64::NAN); };
        if self.failed() {
            fill_nan(out);
            return f64::NAN;
        }
        let res: Result<f64, PyErr> = self.call(callable, x).and_then(|r| {
            let (f, g): (Bound<'py, PyAny>, Bound<'py, PyAny>) = r.extract()?;
            let fx: f64 = self.as_scalar(&f)?;
            self.as_vector_into(&g, x.len(), out)?;
            Ok(fx)
        });
        match res {
            Ok(v) => v,
            Err(e) => { self.record(e); fill_nan(out); f64::NAN }
        }
    }

    /// `f(x, *args)` as `f64`; NaN once any callback has failed.
    pub fn scalar(&self, callable: &Bound<'py, PyAny>, x: &[f64]) -> f64 {
        if self.failed() {
            return f64::NAN;
        }
        match self.call(callable, x).and_then(|r| self.as_scalar(&r)) {
            Ok(v) => v,
            Err(e) => { self.record(e); f64::NAN }
        }
    }
}

/// The `jac` argument of `minimize`, resolved.
pub enum JacSpec<'py> {
    Callable(Bound<'py, PyAny>),
    /// `jac=True`: the objective returns `(f, g)`.
    Combined,
    FiniteDiff(FdScheme),
}

impl<'py> JacSpec<'py> {
    /// `None`/`False` → `'2-point'`: a gradient method with no `jac` still
    /// needs a gradient, so it is estimated.
    pub fn parse(jac: Option<&Bound<'py, PyAny>>) -> PMFResult<Self> {
        let Some(jac) = jac.filter(|j| !j.is_none()) else {
            return Ok(JacSpec::FiniteDiff(FdScheme::TwoPoint));
        };
        if let Ok(b) = jac.cast::<pyo3::types::PyBool>() {
            return Ok(if b.is_true() { JacSpec::Combined } else { JacSpec::FiniteDiff(FdScheme::TwoPoint) });
        }
        if let Ok(s) = jac.cast::<PyString>() {
            return match s.to_str()? {
                "2-point" => Ok(JacSpec::FiniteDiff(FdScheme::TwoPoint)),
                "3-point" => Ok(JacSpec::FiniteDiff(FdScheme::ThreePoint)),
                "cs" => Err(PMFError::not_implemented("jac='cs' is not supported yet.")),
                other => Err(PMFError::value(format!(
                    "jac must be callable, a bool, '2-point' or '3-point', not '{other}'."
                ))),
            };
        }
        if jac.is_callable() {
            return Ok(JacSpec::Callable(jac.clone()));
        }
        Err(PMFError::value("jac must be callable, a bool, '2-point' or '3-point'."))
    }
}

/// Build the Rust-side objective and gradient for `ScalarFunction`.
///
/// For `jac=True`, calling `f` caches the gradient that came with it, and
/// asking for the gradient at the same `x` reads the cache instead of calling
/// Python again. Counting still happens in `ScalarFunction`, so `nfev`/`njev`
/// count logical evaluations, not Python calls.
pub fn objective<'a, 'py: 'a>(
    ctx: &'a PyCtx<'py>, fun: &'a Bound<'py, PyAny>, jac: JacSpec<'py>,
) -> (BoxFun<'a>, GradSpec<BoxGrad<'a>>) {
    match jac {
        JacSpec::FiniteDiff(scheme) => (
            Box::new(move |x: &[f64]| ctx.scalar(fun, x)),
            GradSpec::FiniteDiff(scheme),
        ),
        JacSpec::Callable(jac) => (
            Box::new(move |x: &[f64]| ctx.scalar(fun, x)),
            GradSpec::Analytic(Box::new(move |x: &[f64], out: &mut Vec<f64>| ctx.vector_into(&jac, x, out))),
        ),
        JacSpec::Combined => {
            // The memo keeps the last (x, g) pair, so `f` and `g` at the same
            // point cost one Python call between them. Its buffers are reused.
            let memo: Rc<RefCell<(Vec<f64>, Vec<f64>)>> = Rc::new(RefCell::new((vec![], vec![])));
            let memo_f: Rc<RefCell<(Vec<f64>, Vec<f64>)>> = Rc::clone(&memo);
            let f = move |x: &[f64]| {
                let (mx, mg) = &mut *memo_f.borrow_mut();
                let fx: f64 = ctx.scalar_and_vector(fun, x, mg);
                mx.clear();
                mx.extend_from_slice(x);
                fx
            };
            let g = move |x: &[f64], out: &mut Vec<f64>| {
                let (mx, mg) = &mut *memo.borrow_mut();
                if mx.as_slice() != x {
                    ctx.scalar_and_vector(fun, x, mg);
                    mx.clear();
                    mx.extend_from_slice(x);
                }
                out.clear();
                out.extend_from_slice(mg);
            };
            (Box::new(f), GradSpec::Analytic(Box::new(g)))
        }
    }
}

/// A user `callback`, in whichever of the two supported conventions it was written.
pub struct PyCallback<'py> {
    cb: Bound<'py, PyAny>,
    /// `callback(intermediate_result)` — chosen exactly when the signature's
    /// only parameter is named `intermediate_result`. Otherwise the
    /// legacy `callback(xk)`.
    intermediate: bool,
}

impl<'py> PyCallback<'py> {
    pub fn parse(py: Python<'py>, cb: Option<&Bound<'py, PyAny>>) -> PMFResult<Option<Self>> {
        let Some(cb) = cb.filter(|c| !c.is_none()) else { return Ok(None) };
        if !cb.is_callable() {
            return Err(PMFError::value("callback must be callable."));
        }
        // Builtins may have no introspectable signature: treat those as legacy.
        let intermediate: bool = py.import("inspect")
            .and_then(|i: Bound<'_, PyModule>| i.getattr("signature")?.call1((cb,)))
            .and_then(|s: Bound<'_, PyAny>| s.getattr("parameters")?.try_iter()?
                .map(|k: Result<Bound<'_, PyAny>, PyErr>| k?.extract::<String>())
                .collect::<PyResult<Vec<String>>>())
            .map(|names| names == ["intermediate_result"])
            .unwrap_or(false);
        Ok(Some(Self { cb: cb.clone(), intermediate }))
    }

    /// Invoke once per iteration. Returns `true` when the minimizer must stop:
    /// on `StopIteration` (status 99) or on any other exception, which is
    /// stored in `ctx` and re-raised by `minimize_py`.
    pub fn call(&self, ctx: &PyCtx<'py>, x: &[f64], fun: f64) -> bool {
        if ctx.failed() {
            return true;
        }
        let res: Result<Bound<'_, PyAny>, PyErr> = if self.intermediate {
            Bound::new(ctx.py, OptimizeResult::intermediate(x.to_vec(), fun))
                .and_then(|r: Bound<'_, OptimizeResult>| self.cb.call1((r,)))
        } else {
            ctx.array(x).and_then(|a: Bound<'_, PyAny>| self.cb.call1((a,)))
        };
        match res {
            Ok(_) => false,
            Err(e) if PMFError::is_stop_iteration(ctx.py, &e) => true,
            Err(e) => { ctx.record(e); true }
        }
    }
}

//-----------------------------------------------------------------------------#
// ---- PYTHON ↔ RUST BRIDGE FOR THE SCALAR ROOT FINDERS
//-----------------------------------------------------------------------------#
// The scalar sibling of `PyCtx`: `x` crosses as a Python `float` rather than
// as an array, since the root finders work on one variable and a callback
// written for them expects `x**3 - 1`, not an element of a vector.

// RUST
//-----------------------------------------------------------------------------#
/// Shared state of one scalar root-finding call: the extra `args` and the
/// error slot.
pub struct ScalarCtx<'py> {
    py: Python<'py>,
    args: Vec<Bound<'py, PyAny>>,
    err: RefCell<Option<PyErr>>,
}

impl<'py> ScalarCtx<'py> {
    /// Any iterable `args` is splatted (`args=(8.0,)` ≡ `args=[8.0]`), anything
    /// else is passed as a single extra argument (`args=8.0`).
    pub fn new(py: Python<'py>, args: Option<&Bound<'py, PyAny>>) -> PyResult<Self> {
        let args: Vec<Bound<'py, PyAny>> = match args {
            None => vec![],
            Some(a) if a.is_none() => vec![],
            Some(a) => match a.try_iter() {
                Ok(items) => items.collect::<PyResult<_>>()?,
                Err(_) => vec![a.clone()],
            },
        };
        Ok(Self { py, args, err: RefCell::new(None) })
    }

    pub fn failed(&self) -> bool {
        self.err.borrow().is_some()
    }

    /// The first exception raised by any callback, if one was.
    pub fn take_err(&self) -> Option<PMFError> {
        self.err.borrow_mut().take().map(PMFError::from)
    }

    fn record(&self, e: PyErr) {
        let mut slot: std::cell::RefMut<'_, Option<PyErr>> = self.err.borrow_mut();
        if slot.is_none() {
            *slot = Some(e);
        }
    }

    /// `callable(x, *args)`, with `x` as a Python `float`.
    fn call(&self, callable: &Bound<'py, PyAny>, x: f64) -> PyResult<Bound<'py, PyAny>> {
        if self.args.is_empty() {
            return callable.call1((x,)); // the common case: no tuple to build
        }
        let mut items: Vec<Bound<'py, PyAny>> = Vec::with_capacity(1 + self.args.len());
        items.push(x.into_pyobject(self.py)?.into_any());
        items.extend(self.args.iter().cloned());
        callable.call1(PyTuple::new(self.py, items)?)
    }

    /// `f(x, *args)` as `f64`; NaN once any callback has failed.
    pub fn scalar(&self, callable: &Bound<'py, PyAny>, x: f64) -> f64 {
        if self.failed() {
            return f64::NAN;
        }
        let res: PyResult<f64> = self.call(callable, x).and_then(|r: Bound<'py, PyAny>| {
            r.extract::<f64>().map_err(|_| PMFError::value(
                "The user-provided function must return a scalar value."
            ).into())
        });
        match res {
            Ok(v) => v,
            Err(e) => { self.record(e); f64::NAN }
        }
    }

    /// `f(x, *args)` for an `f` that returns its value and derivatives in one
    /// sequence, `(f, f', ...)`: the first `out.len()` of them land in `out`,
    /// and any beyond are ignored. All-NaN once any callback has failed.
    pub fn several(&self, callable: &Bound<'py, PyAny>, x: f64, out: &mut [f64]) {
        if self.failed() {
            return out.fill(f64::NAN);
        }
        let n: usize = out.len();
        let res: PyResult<()> = self.call(callable, x).and_then(|r: Bound<'py, PyAny>| {
            let shape_error = || -> PyErr {
                PMFError::type_error(format!(
                    "The user-provided function must return a sequence of at least {n} numbers: \
                     its value and its derivatives."
                )).into()
            };
            let items: Vec<Bound<'py, PyAny>> = r.extract().map_err(|_| shape_error())?;
            if items.len() < n {
                return Err(shape_error());
            }
            for (o, item) in out.iter_mut().zip(items) {
                *o = item.extract::<f64>().map_err(|_| shape_error())?;
            }
            Ok(())
        });
        if let Err(e) = res {
            self.record(e);
            out.fill(f64::NAN);
        }
    }
}
