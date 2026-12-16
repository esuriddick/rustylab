//-----------------------------------------------------------------------------#
// ---- CRATES (PYTHON)
//-----------------------------------------------------------------------------#
use pyo3::prelude::*;
use pyo3::types::{PyByteArray, PyBytes, PyComplex, PyDict, PyFloat, PyInt, PyList, PySequence, PyString, PyTuple};
use crate::pyerr::{PMFError, PMFResult};

//-----------------------------------------------------------------------------#
// ---- CRATES (RUST)
//-----------------------------------------------------------------------------#
use rayon::prelude::*;
use std::cell::RefCell;
use std::rc::Rc;
use crate::constants::ROOT_COPY_PAR_MIN_BYTES;
use crate::optimize::linalg::Mat;
use crate::optimize::objective::{FdScheme, GradSpec};
use crate::optimize::results::OptimizeResult;
use crate::utils::{Complex64, in_pool};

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
/// `PyNumber`s have no padding or invalid bit patterns, so the view is always
/// valid, and NumPy reads their native-endian form from it.
fn as_bytes<T: PyNumber>(x: &[T]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(x.as_ptr().cast::<u8>(), std::mem::size_of_val(x)) }
}

/// `x` viewed as raw bytes to write into: every bit pattern is a valid `PyNumber`.
fn as_bytes_mut<T: PyNumber>(x: &mut [T]) -> &mut [u8] {
    unsafe { std::slice::from_raw_parts_mut(x.as_mut_ptr().cast::<u8>(), std::mem::size_of_val(x)) }
}

/// `dst.copy_from_slice(src)`, on the crate pool for a large block. Both sides
/// must be private to the run (Rust memory, or a `bytearray` nothing else
/// holds), so the GIL can be released while they are copied.
fn copy_bytes(py: Python<'_>, dst: &mut [u8], src: &[u8]) {
    if dst.len() < ROOT_COPY_PAR_MIN_BYTES {
        return dst.copy_from_slice(src);
    }
    py.detach(|| in_pool(|| {
        let chunk: usize = dst.len().div_ceil(rayon::current_num_threads() * 2).max(1 << 16);
        dst.par_chunks_mut(chunk).zip(src.par_chunks(chunk))
            .for_each(|(d, s): (&mut [u8], &[u8])| d.copy_from_slice(s));
    }));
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
///
/// `integrate` reads and writes its arrays through the same handles.
pub(crate) struct NumPy<'py> {
    frombuffer: Bound<'py, PyAny>,
    pub(crate) asarray: Bound<'py, PyAny>,
    copyto: Bound<'py, PyAny>,
}

impl<'py> NumPy<'py> {
    pub(crate) fn get(py: Python<'py>) -> Option<Self> {
        let np: Bound<'_, PyModule> = py.import("numpy").ok()?;
        Some(Self {
            frombuffer: np.getattr("frombuffer").ok()?,
            asarray: np.getattr("asarray").ok()?,
            copyto: np.getattr("copyto").ok()?,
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

    /// `v` as numbers of type `T`, flattened in C order: `np.asarray(v, dtype)`
    /// does the conversion, and `tobytes` hands the result over in one block.
    pub(crate) fn read<T: PyNumber>(&self, v: &Bound<'py, PyAny>) -> PyResult<Vec<T>> {
        let bytes: Bound<'_, PyAny> = self.asarray.call1((v, T::DTYPE))?.call_method0("tobytes")?;
        let bytes: &[u8] = bytes.extract()?;
        let mut out: Vec<T> = vec![T::NAN; bytes.len() / T::SIZE];
        as_bytes_mut(&mut out).copy_from_slice(bytes);
        Ok(out)
    }

    /// A fresh, writable array of `T` holding `x` in `shape`, built over a
    /// `bytearray` for the same reasons as `array`.
    pub(crate) fn array_of<T: PyNumber>(
        &self, py: Python<'py>, x: &[T], shape: &[usize],
    ) -> PyResult<Bound<'py, PyAny>> {
        let buf: Bound<'_, PyByteArray> = PyByteArray::new(py, as_bytes(x));
        self.frombuffer.call1((buf, T::DTYPE))?.call_method1("reshape", (shape.to_vec(),))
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
// The scalar sibling of `PyCtx`: `x` crosses as a Python number (a `float`, or
// a `complex` for a run in the complex plane) rather than as an array, since
// the root finders work on one variable and a callback written for them
// expects `x**3 - 1`, not an element of a vector.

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

    /// `callable(x, *args)`, with `x` already a Python object.
    fn call_with(
        &self, callable: &Bound<'py, PyAny>, x: Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyAny>> {
        if self.args.is_empty() {
            return callable.call1((x,)); // the common case: no tuple to build
        }
        let mut items: Vec<Bound<'py, PyAny>> = Vec::with_capacity(1 + self.args.len());
        items.push(x);
        items.extend(self.args.iter().cloned());
        callable.call1(PyTuple::new(self.py, items)?)
    }

    /// `callable(x, *args)`, with `x` as a Python `float` or `complex`.
    fn call<T: PyNumber>(&self, callable: &Bound<'py, PyAny>, x: T) -> PyResult<Bound<'py, PyAny>> {
        self.call_with(callable, x.to_py(self.py))
    }

    /// `f(x, *args)` as a number of `x`'s own kind; NaN once any callback has
    /// failed.
    pub fn scalar<T: PyNumber>(&self, callable: &Bound<'py, PyAny>, x: T) -> T {
        if self.failed() {
            return T::NAN;
        }
        let res: PyResult<T> = self.call(callable, x).and_then(|r: Bound<'py, PyAny>| {
            T::from_py(&r).map_err(|_| PMFError::value(
                "The user-provided function must return a scalar value."
            ).into())
        });
        match res {
            Ok(v) => v,
            Err(e) => { self.record(e); T::NAN }
        }
    }

    /// `f(x, *args)` for an `f` that returns its value and derivatives in one
    /// sequence, `(f, f', ...)`: the first `out.len()` of them land in `out`,
    /// and any beyond are ignored. All-NaN once any callback has failed.
    pub fn several<T: PyNumber>(&self, callable: &Bound<'py, PyAny>, x: T, out: &mut [T]) {
        if self.failed() {
            return out.fill(T::NAN);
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
                *o = T::from_py(&item).map_err(|_| shape_error())?;
            }
            Ok(())
        });
        if let Err(e) = res {
            self.record(e);
            out.fill(T::NAN);
        }
    }
}

//-----------------------------------------------------------------------------#
// ---- PYTHON ↔ RUST NUMBERS AND STARTING POINTS
//-----------------------------------------------------------------------------#
// What the root finders hand to Python and read back once they leave the real
// line or take more than one starting point.

// RUST
//-----------------------------------------------------------------------------#
/// A number the root finders pass through Python: `f64` crosses as a `float`
/// and `Complex64` as a `complex`, and arrays of either as NumPy's `float64`
/// and `complex128`, whose memory layout they share.
///
/// # Safety
/// `Self` must have no padding, and every bit pattern must be a valid `Self`.
pub unsafe trait PyNumber: Copy {
    /// NumPy's name for an array of these.
    const DTYPE: &'static str;
    /// Bytes one of these takes in such an array.
    const SIZE: usize;
    /// What a callback that raised is taken to have returned.
    const NAN: Self;
    /// Whether these can hold a complex value.
    const COMPLEX: bool;
    fn to_py<'py>(self, py: Python<'py>) -> Bound<'py, PyAny>;
    fn from_py(v: &Bound<'_, PyAny>) -> PyResult<Self>;
}

unsafe impl PyNumber for f64 {
    const DTYPE: &'static str = "float64";
    const SIZE: usize = 8;
    const NAN: f64 = f64::NAN;
    const COMPLEX: bool = false;

    fn to_py<'py>(self, py: Python<'py>) -> Bound<'py, PyAny> {
        PyFloat::new(py, self).into_any()
    }

    fn from_py(v: &Bound<'_, PyAny>) -> PyResult<f64> {
        v.extract()
    }
}

unsafe impl PyNumber for Complex64 {
    const DTYPE: &'static str = "complex128";
    const SIZE: usize = 16;
    const NAN: Complex64 = Complex64::new(f64::NAN, f64::NAN);
    const COMPLEX: bool = true;

    fn to_py<'py>(self, py: Python<'py>) -> Bound<'py, PyAny> {
        PyComplex::from_doubles(py, self.re, self.im).into_any()
    }

    /// A `complex` (NumPy's `complex128` is one) is read as is; anything else
    /// goes through `complex()`, which takes real numbers and NumPy's
    /// `complex64` alike. `float()` would not do: it drops the imaginary part
    /// of a `complex64` with only a warning. A string is refused, although
    /// `complex()` would parse it, as the real path refuses it too.
    fn from_py(v: &Bound<'_, PyAny>) -> PyResult<Complex64> {
        let c: Bound<'_, PyAny> = if v.is_instance_of::<PyComplex>() {
            v.clone()
        } else if v.is_instance_of::<PyString>() {
            return Err(PMFError::type_error("a string is not a number").into());
        } else {
            v.py().get_type::<PyComplex>().call1((v,))?
        };
        let c: &Bound<'_, PyComplex> = c.cast::<PyComplex>()?;
        Ok(Complex64::new(c.real(), c.imag()))
    }
}

/// A starting point as given: one number, or the elements of an array in C
/// order along with its shape.
pub struct Points<T> {
    pub values: Vec<T>,
    /// `None` for a single number, which is solved as a scalar.
    pub shape: Option<Vec<usize>>,
}

/// A starting point, real or complex.
pub enum AnyPoints {
    Real(Points<f64>),
    Complex(Points<Complex64>),
}

impl AnyPoints {
    /// The same points in the complex plane, real ones with a zero imaginary
    /// part.
    pub fn into_complex(self) -> Points<Complex64> {
        match self {
            AnyPoints::Complex(p) => p,
            AnyPoints::Real(p) => Points {
                values: p.values.into_iter().map(|x: f64| Complex64::new(x, 0.0)).collect(),
                shape: p.shape,
            },
        }
    }

    /// Read a starting point: a real or complex number, or an array of them.
    /// A plain Python number needs no NumPy. Anything else goes through
    /// `np.asarray`, which decides the shape and the kind, so NumPy scalars
    /// and 0-d arrays count as numbers. An object array gets its chance as
    /// real numbers (`Fraction`s, integers beyond 64 bits). Without NumPy, a
    /// flat sequence is the only array there is.
    pub fn parse<'py>(py: Python<'py>, v: &Bound<'py, PyAny>) -> PyResult<Self> {
        let not_numbers = || -> PyErr {
            PMFError::type_error("x0 and x1 must be real or complex numbers, or arrays of them.").into()
        };
        if v.is_exact_instance_of::<PyFloat>() || v.is_exact_instance_of::<PyInt>() {
            return Ok(AnyPoints::Real(Points { values: vec![v.extract()?], shape: None }));
        }
        if v.is_exact_instance_of::<PyComplex>() {
            return Ok(AnyPoints::Complex(Points { values: vec![Complex64::from_py(v)?], shape: None }));
        }
        let Some(np) = NumPy::get(py) else {
            return Self::parse_flat(v).map_err(|_| not_numbers());
        };
        let arr: Bound<'py, PyAny> = np.asarray.call1((v,)).map_err(|_| not_numbers())?;
        let kind: String = arr.getattr("dtype")?.getattr("kind")?.extract()?;
        let shape: Vec<usize> = arr.getattr("shape")?.extract()?;
        let shape: Option<Vec<usize>> = (!shape.is_empty()).then_some(shape);
        match kind.as_str() {
            "c" => Ok(AnyPoints::Complex(Points { values: np.read(&arr)?, shape })),
            "b" | "i" | "u" | "f" => np.read(&arr)
                .map(|values: Vec<f64>| AnyPoints::Real(Points { values, shape }))
                .map_err(|_| not_numbers()),
            // Element by element: casting the array would turn `None` into NaN
            "O" => arr.call_method0("ravel")?.try_iter()?
                .map(|v: PyResult<Bound<'py, PyAny>>| <f64 as PyNumber>::from_py(&v?))
                .collect::<PyResult<Vec<f64>>>()
                .map(|values: Vec<f64>| AnyPoints::Real(Points { values, shape }))
                .map_err(|_| not_numbers()),
            _ => Err(not_numbers()),
        }
    }

    /// Without NumPy: a number of any kind `float()` or `complex()` takes, or a
    /// flat sequence of them, real if every element is. The caller gives every
    /// failure here the same message.
    fn parse_flat(v: &Bound<'_, PyAny>) -> PyResult<Self> {
        if let Ok(x) = <f64 as PyNumber>::from_py(v) {
            return Ok(AnyPoints::Real(Points { values: vec![x], shape: None }));
        }
        if let Ok(z) = Complex64::from_py(v) {
            return Ok(AnyPoints::Complex(Points { values: vec![z], shape: None }));
        }
        // Only a sequence: `np.asarray` makes no array of a set, a mapping or a
        // generator either, and text and bytes iterate as characters and integers
        if v.is_instance_of::<PyString>() || v.is_instance_of::<PyBytes>() || !v.is_instance_of::<PySequence>() {
            return Err(PMFError::type_error("not a number or a sequence of numbers").into());
        }
        let items: Vec<Bound<'_, PyAny>> = v.try_iter()?.collect::<PyResult<_>>()?;
        let shape: Option<Vec<usize>> = Some(vec![items.len()]);
        if let Ok(values) = items.iter().map(<f64 as PyNumber>::from_py).collect::<PyResult<Vec<f64>>>() {
            return Ok(AnyPoints::Real(Points { values, shape }));
        }
        let values: Vec<Complex64> = items.iter().map(Complex64::from_py).collect::<PyResult<_>>()?;
        Ok(AnyPoints::Complex(Points { values, shape }))
    }
}

//-----------------------------------------------------------------------------#
// ---- PYTHON ↔ RUST BRIDGE FOR ELEMENTWISE ROOT FINDING
//-----------------------------------------------------------------------------#
// `newton` given an array `x0` solves one problem per element and calls each
// callback with every element's point at once: `x` arrives
// as an array of `x0`'s shape, so a callback written with NumPy broadcasts
// against arrays in `args`. Without NumPy, `x` is a flat list.

// RUST
//-----------------------------------------------------------------------------#
/// Shared state of one elementwise root-finding call: the extra `args`, the
/// error slot, and the shape every array crosses in.
pub struct ElementCtx<'py> {
    base: ScalarCtx<'py>,
    np: Option<NumPy<'py>>,
    shape: Vec<usize>,
    /// `shape` as a Python tuple, built once: what `reshape` takes, and what a
    /// returned array's `shape` is compared with.
    shape_py: Bound<'py, PyTuple>,
    /// `np.dtype("float64")` and `np.dtype("complex128")`, resolved once, so
    /// that an array of `T` is recognised by its dtype object alone. `None`
    /// without NumPy.
    dtypes: Option<(Bound<'py, PyAny>, Bound<'py, PyAny>)>,
    /// Where arrays returned by callbacks are read through: a `bytearray` and
    /// an array of `x0`'s shape over it, made at the first such return.
    landing: RefCell<Option<(Bound<'py, PyByteArray>, Bound<'py, PyAny>)>>,
    /// The memory the last round's points crossed in, for the next to reuse.
    outgoing: RefCell<Option<Bound<'py, PyByteArray>>>,
}

impl<'py> ElementCtx<'py> {
    pub fn new(py: Python<'py>, args: Option<&Bound<'py, PyAny>>, shape: Vec<usize>) -> PyResult<Self> {
        let np: Option<NumPy<'py>> = NumPy::get(py);
        let dtypes: Option<(Bound<'py, PyAny>, Bound<'py, PyAny>)> = match &np {
            Some(_) => {
                let dtype: Bound<'py, PyAny> = py.import("numpy")?.getattr("dtype")?;
                Some((dtype.call1(("float64",))?, dtype.call1(("complex128",))?))
            }
            None => None,
        };
        let shape_py: Bound<'py, PyTuple> = PyTuple::new(py, &shape)?;
        Ok(Self {
            base: ScalarCtx::new(py, args)?, np, shape, shape_py, dtypes,
            landing: RefCell::new(None), outgoing: RefCell::new(None),
        })
    }

    /// The dtype object of an array of `T`, when NumPy is present.
    fn dtype_of<T: PyNumber>(&self) -> Option<&Bound<'py, PyAny>> {
        self.dtypes.as_ref().map(|(f8, c16): &(Bound<'py, PyAny>, Bound<'py, PyAny>)| if T::COMPLEX { c16 } else { f8 })
    }

    /// The first exception raised by any callback, if one was.
    pub fn take_err(&self) -> Option<PMFError> {
        self.base.take_err()
    }

    /// `x` as an array of `x0`'s shape, or as a flat list without NumPy.
    pub fn array<T: PyNumber>(&self, x: &[T]) -> PyResult<Bound<'py, PyAny>> {
        let py: Python<'py> = self.base.py;
        match &self.np {
            Some(np) => np.array_of(py, x, &self.shape),
            None => Ok(PyList::new(py, x.iter().map(|v: &T| v.to_py(py)))?.into_any()),
        }
    }

    /// `x` as `array` gives it, for a callback, over the last round's memory
    /// when nothing kept it: a fresh block costs more than the copy (see
    /// `land`), and this runs once per round. What crosses is a new array each
    /// time, and an array or slice a callback keeps holds that memory, so it
    /// is left alone: what a callback does to its `x` stays with that `x`.
    fn points<T: PyNumber>(&self, x: &[T]) -> PyResult<Bound<'py, PyAny>> {
        let Some(np) = &self.np else { return self.array(x) };
        let mut outgoing = self.outgoing.borrow_mut();
        let free: Option<&Bound<'py, PyByteArray>> = outgoing.as_ref()
            .filter(|buf: &&Bound<'py, PyByteArray>| unsafe { pyo3::ffi::Py_REFCNT(buf.as_ptr()) } == 1);
        match free {
            // Private to this run, and nothing runs Python during the copy
            Some(buf) => copy_bytes(self.base.py, unsafe { buf.as_bytes_mut() }, as_bytes(x)),
            None => *outgoing = Some(PyByteArray::new(self.base.py, as_bytes(x))),
        }
        let buf: &Bound<'py, PyByteArray> = outgoing.as_ref().expect("filled above");
        let dtype: &Bound<'py, PyAny> = self.dtype_of::<T>().expect("resolved with NumPy");
        let arr: Bound<'py, PyAny> = np.frombuffer.call1((buf, dtype))?;

        // `frombuffer` already gives `(n,)`: x0's own shape when it is 1-D
        if self.shape.len() == 1 { Ok(arr) } else { arr.call_method1("reshape", (&self.shape_py,)) }
    }

    /// Flags as a boolean array of `x0`'s shape, or a flat list without NumPy.
    pub fn flags(&self, b: &[bool]) -> PyResult<Bound<'py, PyAny>> {
        let py: Python<'py> = self.base.py;
        match &self.np {
            Some(np) => {
                let bytes: Vec<u8> = b.iter().map(|&v: &bool| v as u8).collect();
                np.frombuffer.call1((PyByteArray::new(py, &bytes), "bool"))?
                    .call_method1("reshape", (self.shape.clone(),))
            }
            None => Ok(PyList::new(py, b)?.into_any()),
        }
    }

    /// `arr`, an array of `x0`'s shape, into `out` through the buffer kept for
    /// the whole run. A fresh `tobytes` per call would be more than a copy: at
    /// this size the allocator hands such blocks back to the system when freed,
    /// and each one is then faulted in page by page, in a kernel path no
    /// thread can share.
    fn land<T: PyNumber>(&self, np: &NumPy<'py>, arr: &Bound<'py, PyAny>, out: &mut [T]) -> PyResult<()> {
        let mut landing = self.landing.borrow_mut();
        if landing.is_none() {
            let py: Python<'py> = self.base.py;
            let buf: Bound<'py, PyByteArray> = PyByteArray::new(py, &vec![0u8; out.len() * T::SIZE]);
            let view: Bound<'py, PyAny> = np.frombuffer.call1((&buf, T::DTYPE))?
                .call_method1("reshape", (self.shape.clone(),))?;
            *landing = Some((buf, view));
        }
        let (buf, view) = landing.as_ref().expect("filled above");
        np.copyto.call1((view, arr, "unsafe"))?;

        // `buf` is private to this run, and nothing runs Python until the copy is done
        copy_bytes(self.base.py, as_bytes_mut(out), unsafe { buf.as_bytes() });
        Ok(())
    }

    /// A callback's return value into `out`: one value per element, or a
    /// single value that stands for all of them (`fprime=lambda x: 1.0`).
    fn read_into<T: PyNumber>(&self, r: &Bound<'py, PyAny>, out: &mut [T]) -> PyResult<()> {
        let not_numbers = || -> PyErr {
            PMFError::value("The user-provided function must return a number or an array of numbers.").into()
        };
        let values: Vec<T> = match &self.np {
            Some(np) => {
                let arr: Bound<'py, PyAny> = np.asarray.call1((r,)).map_err(|_| not_numbers())?;

                // An array of `T` itself, known by its dtype object, needs no look
                // at its kind. Otherwise: casting to `float64` would only warn as
                // it dropped the imaginary part
                let dtype: Bound<'py, PyAny> = arr.getattr("dtype")?;
                if !self.dtype_of::<T>().is_some_and(|d: &Bound<'py, PyAny>| dtype.is(d)) {
                    let kind: String = dtype.getattr("kind")?.extract()?;
                    if kind == "c" && !T::COMPLEX {
                        return Err(PMFError::value(
                            "The user-provided function returned complex values for a real x0; \
                             start from a complex x0 to search the complex plane."
                        ).into());
                    }
                }

                // `tobytes` flattens any shape, so a transposed array would
                // otherwise land on the wrong elements
                let shape_obj: Bound<'py, PyAny> = arr.getattr("shape")?;
                if shape_obj.eq(&self.shape_py)? {
                    return self.land(np, &arr, out).map_err(|_| not_numbers());
                }
                let shape: Vec<usize> = shape_obj.extract()?;
                if shape.iter().product::<usize>() != 1 {
                    return Err(PMFError::value(format!(
                        "The user-provided function must return an array of x0's shape {:?}, \
                         or a single value; got shape {shape:?}.", self.shape
                    )).into());
                }
                np.read(&arr).map_err(|_| not_numbers())?
            }
            None => match T::from_py(r) {
                Ok(v) => vec![v],
                Err(_) => r.try_iter()
                    .and_then(|it| it.map(|v| T::from_py(&v?)).collect::<PyResult<Vec<T>>>())
                    .map_err(|_| not_numbers())?,
            },
        };
        match values.len() {
            n if n == out.len() => out.copy_from_slice(&values),
            1 => out.fill(values[0]),
            got => return Err(PMFError::value(format!(
                "The user-provided function must return {} value(s), one per element of x0, \
                 or a single value; got {got}.", out.len()
            )).into()),
        }
        Ok(())
    }

    /// `f(x, *args)` for every element at once, into `out`; all-NaN once any
    /// callback has failed.
    pub fn values_into<T: PyNumber>(&self, callable: &Bound<'py, PyAny>, x: &[T], out: &mut [T]) {
        if self.base.failed() {
            return out.fill(T::NAN);
        }
        let res: PyResult<()> = self.points(x)
            .and_then(|a: Bound<'py, PyAny>| self.base.call_with(callable, a))
            .and_then(|r: Bound<'py, PyAny>| self.read_into(&r, out));
        if let Err(e) = res {
            self.base.record(e);
            out.fill(T::NAN);
        }
    }
}
