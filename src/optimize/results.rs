//-----------------------------------------------------------------------------#
// ---- CRATES (PYTHON)
//-----------------------------------------------------------------------------#
use pyo3::prelude::*;
use crate::pyerr::{PMFError, PMFResult};
use pyo3::types::{PyBool, PyComplex, PyDict, PyFloat};
use crate::optimize::pycall::{to_array, to_matrix};

//-----------------------------------------------------------------------------#
// ---- CRATES (RUST)
//-----------------------------------------------------------------------------#
use crate::optimize::linalg::{dot, Mat};

//-----------------------------------------------------------------------------#
// ---- ROOT-FINDER RESULT OBJECT
//-----------------------------------------------------------------------------#
/// Which algorithm produced the result, exposed to Python as
/// `RootResults.method`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RootMethod {
    Newton,
    Halley,
    Secant,
    Bisect,
    Ridder,
    Brentq,
    Brenth,
    Toms748,
}

impl RootMethod {
    pub fn as_str(self) -> &'static str {
        match self {
            RootMethod::Newton => "newton"
            ,RootMethod::Halley => "halley"
            ,RootMethod::Secant => "secant"
            ,RootMethod::Bisect => "bisect"
            ,RootMethod::Ridder => "ridder"
            ,RootMethod::Brentq => "brentq"
            ,RootMethod::Brenth => "brenth"
            ,RootMethod::Toms748 => "toms748"
        }
    }
}

/// Termination reason, exposed to Python as `RootResults.flag`. The three
/// distinct failure modes (iteration budget exhausted, zero derivative,
/// degenerate Halley denominator) all map to `ConvergenceError`: a caller
/// only needs to know the run did not converge, and the message says why.
/// `ValueError` is apart because nothing about the iteration went wrong:
/// `func` returned NaN, so there was no sign to bracket on.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RootFlag {
    Converged,
    ConvergenceError,
    ValueError,
}

impl RootFlag {
    pub fn as_str(self) -> &'static str {
        match self {
            RootFlag::Converged => "converged"
            ,RootFlag::ConvergenceError => "convergence error"
            ,RootFlag::ValueError => "value error",
        }
    }
}

/// # Root-Finding Result [RootResults]
/// The outcome of a root-finding run.
///
/// ## Description
/// Shared by every root finder in `crate::optimize`, so `newton`, `bisect`,
/// `ridder`, `brentq`, `brenth` and `toms748` all report in the same shape.
/// Attribute access (`info.root`) and dict-style access (`info['root']`) both
/// work, the same as on `OptimizeResult`. `frozen` because the result is a
/// snapshot: nothing on the Python side has any business mutating it.
///
/// ## Methods
/// * `root` — The root that was found: a `float`, or a `complex` for a run
///   started in the complex plane.
/// * `iterations` — Number of iterations taken.
/// * `function_calls` — Number of evaluations of `func`.
/// * `converged` — Whether the run met its tolerance.
/// * `flag` — Termination reason: `'converged'`, `'convergence error'`, or
///   `'value error'` when `func` returned NaN.
/// * `method` — Which algorithm produced the result.
/// * `keys()` — Names of the fields, in the order `repr` prints them.
///
/// ## Returns
/// A frozen result object; every field is read-only.
///
/// ## Examples
/// ```
/// >>> from rustylab.optimize import newton
///
/// >>> root, info = newton(lambda x: x**3 - 1, 1.5, maxiter=2,
/// ...                     full_output=True, disp=False)
/// >>> info.converged
/// False
/// >>> info.method
/// 'secant'
/// >>> info['iterations'] == info.iterations
/// True
/// >>> 'flag' in info
/// True
/// >>> info.keys()
/// ['converged', 'flag', 'function_calls', 'iterations', 'method', 'root']
/// ```
///
/// ## References
/// * [Root-finding algorithms](https://en.wikipedia.org/wiki/Root-finding_algorithms)
/// * [Newton–Raphson method](https://en.wikipedia.org/wiki/Newton%27s_method)
#[pyclass(
    name = "RootResults",
    module = "rustylab.optimize",
    frozen,
    skip_from_py_object
)]
#[derive(Debug, Clone)]
pub struct RootResults {
    /// The estimated root — on failure, the last iterate reached. Its real
    /// part, for a run in the complex plane.
    pub root: f64,

    /// The imaginary part of the root, for a run in the complex plane; `None`
    /// on the real line, where `root` is all there is.
    pub root_imag: Option<f64>,

    /// Iterations actually performed.
    #[pyo3(get)]
    pub iterations: usize,

    /// Total callback invocations: every call to `func`, `fprime` and
    /// `fprime2` counts, not just evaluations of `func`.
    #[pyo3(get)]
    pub function_calls: usize,

    pub flag: RootFlag,
    pub method: RootMethod,
}

/// Field names, alphabetically: the order `keys()` returns and `__repr__`
/// prints, the same layout `OptimizeResult` uses.
const ROOT_KEYS: [&str; 6] = ["converged", "flag", "function_calls", "iterations", "method", "root"];

// RUST
//-----------------------------------------------------------------------------#
// Constructors are named `success`/`failure` rather than `converged`/`failed`:
// `converged` is taken by the `#[getter]` below, and pyo3 lowers getters into
// inherent methods, which would collide.
impl RootResults {
    pub fn success(
        root: f64, iterations: usize, function_calls: usize, method: RootMethod
    ) -> Self {
        Self { root, root_imag: None, iterations, function_calls, flag: RootFlag::Converged, method }
    }

    pub fn failure(
        root: f64, iterations: usize, function_calls: usize, method: RootMethod
    ) -> Self {
        Self { root, root_imag: None, iterations, function_calls, flag: RootFlag::ConvergenceError, method }
    }

    /// `func` returned NaN at `root`; the counts include that evaluation.
    pub fn value_error(
        root: f64, iterations: usize, function_calls: usize, method: RootMethod
    ) -> Self {
        Self { root, root_imag: None, iterations, function_calls, flag: RootFlag::ValueError, method }
    }

    /// Rust-side predicate. Named `is_converged` for the collision reason above.
    pub fn is_converged(&self) -> bool {
        self.flag == RootFlag::Converged
    }

    /// `root` as Python holds it: a `float`, or a `complex` once a run in the
    /// complex plane has set `root_imag`.
    pub fn root_object<'py>(&self, py: Python<'py>) -> Bound<'py, PyAny> {
        match self.root_imag {
            None => PyFloat::new(py, self.root).into_any(),
            Some(im) => PyComplex::from_doubles(py, self.root, im).into_any(),
        }
    }

    /// One field as the Python object `info.<key>` would give, or `None` for
    /// a name that is not a field.
    fn field<'py>(&self, py: Python<'py>, key: &str) -> PyResult<Option<Bound<'py, PyAny>>> {
        let v: Bound<'py, PyAny> = match key {
            "converged" => PyBool::new(py, self.is_converged()).to_owned().into_any(),
            "flag" => self.flag.as_str().into_pyobject(py)?.into_any(),
            "function_calls" => self.function_calls.into_pyobject(py)?.into_any(),
            "iterations" => self.iterations.into_pyobject(py)?.into_any(),
            "method" => self.method.as_str().into_pyobject(py)?.into_any(),
            "root" => self.root_object(py),
            _ => return Ok(None),
        };
        Ok(Some(v))
    }
}

// PYTHON
//-----------------------------------------------------------------------------#
#[pymethods]
impl RootResults {
    /// The root that was found: a `float`, or a `complex` for a run in the
    /// complex plane.
    #[getter]
    fn get_root<'py>(&self, py: Python<'py>) -> Bound<'py, PyAny> {
        self.root_object(py)
    }

    /// `True` if the algorithm met its tolerance, `False` otherwise.
    #[getter]
    fn converged(&self) -> bool {
        self.is_converged()
    }

    /// Termination reason: `'converged'`, `'convergence error'` or
    /// `'value error'`.
    #[getter]
    fn flag(&self) -> &'static str {
        self.flag.as_str()
    }

    /// Algorithm used: `'newton'`, `'halley'`, `'secant'`, `'bisect'`,
    /// `'ridder'`, `'brentq'`, `'brenth'` or `'toms748'`.
    #[getter]
    fn method(&self) -> &'static str {
        self.method.as_str()
    }

    fn __getitem__<'py>(&self, py: Python<'py>, key: &str) -> PMFResult<Bound<'py, PyAny>> {
        self.field(py, key)?.ok_or_else(|| PMFError::key(key))
    }

    fn __contains__(&self, key: &str) -> bool {
        ROOT_KEYS.contains(&key)
    }

    fn keys(&self) -> Vec<&'static str> {
        ROOT_KEYS.to_vec()
    }

    /// Key-per-line, right-aligned on the longest key and alphabetically
    /// ordered, the same layout `OptimizeResult` uses. Values are rendered by
    /// Python's `str`, so they read the way they do at the prompt: `True`,
    /// `1.0`, `1e-300` - not Rust's `true`, `1`, or three hundred zeros.
    fn __repr__(&self, py: Python<'_>) -> PyResult<String> {
        let width: usize = ROOT_KEYS.iter().map(|k: &&str| k.len()).max().unwrap_or(0);
        let mut lines: Vec<String> = Vec::with_capacity(ROOT_KEYS.len());
        for k in ROOT_KEYS {
            let v: Bound<'_, PyAny> = self.field(py, k)?.expect("listed key");
            lines.push(format!("{k:>width$}: {}", v.str()?));
        }
        Ok(lines.join("\n"))
    }
}

//-----------------------------------------------------------------------------#
// ---- MINIMIZER RESULT OBJECT
//-----------------------------------------------------------------------------#
/// Inverse-Hessian approximation carried by some methods. Kept as plain Rust so
/// the minimizers stay Python-free; converted to NumPy only in the getter.
#[derive(Debug, Clone)]
pub enum HessInv {
    /// BFGS: the dense `n×n` matrix.
    Dense(Mat),
    /// L-BFGS-B: the correction pairs it was built from, which is all the
    /// method ever holds. Kept in that form because forming the matrix costs
    /// O(n²), and the whole point of the method is not to.
    Lbfgs { s: Vec<Vec<f64>>, y: Vec<Vec<f64>> },
}

/// Final result, or the lightweight `intermediate_result` handed to callbacks,
/// which carries only `x` and `fun`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ResultKind {
    Final,
    Intermediate,
}

/// # Optimization Result [OptimizeResult]
/// The outcome of a `minimize` run.
///
/// ## Description
/// Attribute access (`res.x`) and dict-style access (`res['x']`) both work,
/// and only the fields the method actually fills are present — `njev` is
/// absent for Nelder-Mead, `hess_inv` is absent for CG, and so on — so a
/// missing key means "not computed", never "computed as zero". `frozen`, like
/// `RootResults`, because the result is a snapshot.
///
/// ## Methods
/// * `x` — The solution, as a NumPy array (a list if NumPy is not installed).
/// * `fun` — Objective value at `x`.
/// * `jac` — Gradient at `x` (gradient-based methods only).
/// * `hess_inv` — Inverse-Hessian approximation (BFGS, L-BFGS-B only).
/// * `nit` — Iterations performed.
/// * `nfev`, `njev`, `nhev` — Evaluations of the objective, gradient, Hessian.
/// * `status` — Method-specific termination code; `0` is success, `99` means
///   the callback raised `StopIteration`.
/// * `success` — Whether the method reports success.
/// * `message` — Termination reason, in words.
/// * `keys()` — Names of the fields present.
///
/// ## Returns
/// A frozen result object; every field is read-only.
///
/// ## Examples
/// ```
/// >>> from rustylab.optimize import minimize
///
/// >>> res = minimize(lambda x: (x[0] - 3.0)**2, [0.0], method='Nelder-Mead')
/// >>> res.success
/// True
/// >>> round(float(res.x[0]), 4)
/// 3.0
/// >>> res.keys()
/// ['message', 'success', 'status', 'fun', 'x', 'nit', 'nfev', 'final_simplex']
/// >>> res['nfev'] == res.nfev
/// True
/// ```
///
/// ## References
/// * [Numerical Optimization, 2nd ed.](https://doi.org/10.1007/978-0-387-40065-5)
#[pyclass(
    name = "OptimizeResult",
    module = "rustylab.optimize",
    frozen,
    skip_from_py_object
)]
#[derive(Debug, Clone)]
pub struct OptimizeResult {
    pub x: Vec<f64>,
    pub fun: f64,
    pub jac: Option<Vec<f64>>,
    pub hess_inv: Option<HessInv>,
    /// Set when the field is reported but there is no operator behind it: with
    /// a finite-difference gradient and a variable fenced in at one value,
    /// nothing was measured in that direction, so no inverse Hessian covers
    /// the whole problem. The key still appears, holding `None`.
    pub hess_inv_unknown: bool,
    pub nit: usize,
    pub nfev: usize,
    pub njev: Option<usize>,
    pub nhev: Option<usize>,
    pub status: i32,
    pub message: String,
    /// Which order to print the fields in; methods differ.
    order: &'static [&'static str],
    /// Powell: the direction set it ended with, one direction per row.
    pub direc: Option<Mat>,
    /// Nelder-Mead: the final simplex and its function values.
    pub final_simplex: Option<(Vec<Vec<f64>>, Vec<f64>)>,
    /// The best point of every iteration, when `return_all` was set.
    pub allvecs: Option<Vec<Vec<f64>>>,
    kind: ResultKind,
}

/// Termination messages shared by all methods, so the same outcome reads the
/// same whichever minimizer produced it.
pub mod status_message {
    pub const SUCCESS: &str = "Optimization terminated successfully.";
    pub const MAXFEV: &str = "Maximum number of function evaluations has been exceeded.";
    pub const MAXITER: &str = "Maximum number of iterations has been exceeded.";
    pub const PR_LOSS: &str = "Desired error not necessarily achieved due to precision loss.";
    pub const NAN: &str = "NaN result encountered.";
    pub const OUT_OF_BOUNDS: &str = "The result is outside of the provided bounds.";
    pub const CALLBACK: &str = "`callback` raised `StopIteration`.";
}

/// Display order for `__repr__`: the verdict first (`message`, `success`,
/// `status`), then the answer, then the bookkeeping.
const KEY_ORDER: [&str; 14] = [
    "message", "success", "status", "fun", "x", "nit", "direc", "jac", "hess_inv", "nfev", "njev",
    "nhev", "final_simplex", "allvecs",
];

/// L-BFGS-B's order, which puts `hess_inv` last rather than beside `jac`:
/// here it is an operator rather than a matrix, and reads better after the
/// counts.
const KEY_ORDER_LBFGSB: [&str; 14] = [
    "message", "success", "status", "fun", "x", "nit", "direc", "jac", "nfev", "njev", "nhev",
    "hess_inv", "final_simplex", "allvecs",
];

/// What L-BFGS-B reports when the bounds fence every variable in at a single
/// value: there is nothing to minimize, so there is no iteration count and no
/// termination code to give.
const KEY_ORDER_EQUAL_BOUNDS: [&str; 7] =
    ["message", "success", "fun", "x", "nfev", "njev", "nhev"];

// RUST
//-----------------------------------------------------------------------------#
impl OptimizeResult {
    /// A final result with only the fields every method sets; the minimizer
    /// fills `jac`, `hess_inv`, `njev`, `nhev` as applicable.
    pub fn new(x: Vec<f64>, fun: f64, nit: usize, nfev: usize, status: i32, message: impl Into<String>) -> Self {
        Self {
            x, fun, jac: None, hess_inv: None, hess_inv_unknown: false, nit, nfev,
            njev: None, nhev: None,
            status, message: message.into(), order: &KEY_ORDER, direc: None,
            final_simplex: None, allvecs: None,
            kind: ResultKind::Final,
        }
    }

    pub fn intermediate(x: Vec<f64>, fun: f64) -> Self {
        Self { kind: ResultKind::Intermediate, ..Self::new(x, fun, 0, 0, 0, "") }
    }

    /// Print the fields in L-BFGS-B's order.
    pub fn lbfgsb_key_order(&mut self) {
        self.order = &KEY_ORDER_LBFGSB;
    }

    /// Print only the fields that mean anything when every variable is fixed.
    pub fn equal_bounds_key_order(&mut self) {
        self.order = &KEY_ORDER_EQUAL_BOUNDS;
    }

    pub fn is_success(&self) -> bool {
        self.status == 0
    }

    fn present_keys(&self) -> Vec<&'static str> {
        self.order.iter().copied().filter(|k: &&str| match (self.kind, *k) {
            (ResultKind::Intermediate, k) => k == "x" || k == "fun",
            (_, "jac") => self.jac.is_some(),
            (_, "hess_inv") => self.hess_inv.is_some() || self.hess_inv_unknown,
            (_, "njev") => self.njev.is_some(),
            (_, "nhev") => self.nhev.is_some(),
            (_, "direc") => self.direc.is_some(),
            (_, "final_simplex") => self.final_simplex.is_some(),
            (_, "allvecs") => self.allvecs.is_some(),
            _ => true,
        }).collect()
    }

    fn field<'py>(&self, py: Python<'py>, key: &str) -> PyResult<Option<Bound<'py, PyAny>>> {
        if !self.present_keys().contains(&key) {
            return Ok(None);
        }
        let v: Bound<'_, PyAny> = match key {
            "x" => to_array(py, &self.x)?,
            "fun" => self.fun.into_pyobject(py)?.into_any(),
            "jac" => to_array(py, self.jac.as_deref().unwrap_or_default())?,
            "hess_inv" => match self.hess_inv.as_ref() {
                Some(HessInv::Dense(m)) => to_matrix(py, &m.to_rows())?,
                Some(HessInv::Lbfgs { s, y }) => Bound::new(
                    py,
                    LbfgsInvHessProduct { s: s.clone(), y: y.clone() },
                )?
                .into_any(),
                None => py.None().into_bound(py),
            },
            "nit" => self.nit.into_pyobject(py)?.into_any(),
            "nfev" => self.nfev.into_pyobject(py)?.into_any(),
            "njev" => self.njev.into_pyobject(py)?.into_any(),
            "nhev" => self.nhev.into_pyobject(py)?.into_any(),
            "status" => self.status.into_pyobject(py)?.into_any(),
            "success" => pyo3::types::PyBool::new(py, self.is_success()).to_owned().into_any(),
            "direc" => match self.direc.as_ref() {
                Some(d) => to_matrix(py, &d.to_rows())?,
                None => py.None().into_bound(py),
            },
            "final_simplex" => match self.final_simplex.as_ref() {
                Some((sim, fsim)) => (to_matrix(py, sim)?, to_array(py, fsim)?).into_pyobject(py)?.into_any(),
                None => py.None().into_bound(py),
            },
            "allvecs" => match self.allvecs.as_ref() {
                Some(all) => {
                    let rows: Vec<Bound<'py, PyAny>> = all.iter()
                        .map(|v| to_array(py, v))
                        .collect::<PyResult<_>>()?;
                    pyo3::types::PyList::new(py, rows)?.into_any()
                }
                None => py.None().into_bound(py),
            },
            "message" => self.message.as_str().into_pyobject(py)?.into_any(),
            _ => return Ok(None),
        };
        Ok(Some(v))
    }
}

/// Every float exactly ten characters wide, so columns line up in `__repr__`.
fn float_formatter_10(py: Python<'_>) -> PyResult<Bound<'_, PyAny>> {
    py.eval(
        c"lambda x: '       inf' if x == float('inf') else '      -inf' if x == -float('inf') \
            else '       nan' if x != x \
            else __import__('numpy').format_float_scientific(x, precision=3, pad_left=2, unique=False)",
        None, None,
    )
}

// PYTHON
//-----------------------------------------------------------------------------#
#[pymethods]
impl OptimizeResult {
    /// Attribute access for every present field; absent ones raise
    /// `AttributeError`, so `hasattr(res, 'jac')` tells whether it was computed.
    fn __getattr__<'py>(&self, py: Python<'py>, name: &str) -> PMFResult<Bound<'py, PyAny>> {
        self.field(py, name)?.ok_or_else(|| PMFError::attribute(name))
    }

    fn __getitem__<'py>(&self, py: Python<'py>, key: &str) -> PMFResult<Bound<'py, PyAny>> {
        self.field(py, key)?.ok_or_else(|| PMFError::key(key))
    }

    fn __contains__(&self, key: &str) -> bool {
        self.present_keys().contains(&key)
    }

    fn keys(&self) -> Vec<&'static str> {
        self.present_keys()
    }

    /// Keys right-aligned one column past the longest,
    /// then `str` of the value. The whole block is rendered inside NumPy's
    /// `printoptions` - 3-digit scientific, `threshold=12`, `edgeitems=2`,
    /// width `76 - indent` - so arrays nested inside a tuple, as
    /// `final_simplex` is, are formatted the same way a bare array would be.
    fn __repr__(&self, py: Python<'_>) -> PyResult<String> {
        let keys: Vec<&str> = self.present_keys();
        let width: usize = keys.iter().map(|k: &&str| k.len()).max().unwrap_or(0) + 1;
        let indent: usize = width + 2;

        let ctx: Option<Bound<'_, PyAny>> = match py.import("numpy") {
            Ok(np) => {
                let kwargs: Bound<'_, PyDict> = PyDict::new(py);
                kwargs.set_item("linewidth", 76_usize.saturating_sub(indent))?;
                kwargs.set_item("edgeitems", 2)?;
                kwargs.set_item("threshold", 12)?;
                let formatter = PyDict::new(py);
                formatter.set_item("float_kind", float_formatter_10(py)?)?;
                kwargs.set_item("formatter", formatter)?;
                let ctx = np.getattr("printoptions")?.call((), Some(&kwargs))?;
                ctx.call_method0("__enter__")?;
                Some(ctx)
            }
            Err(_) => None,
        };

        // Render inside the context, then restore it whatever happened: an
        // early `?` here would otherwise leave the caller's print options
        // changed for the rest of the session.
        let rendered: Result<String, PyErr> = (|| -> PyResult<String> {
            let mut lines: Vec<String> = Vec::with_capacity(keys.len());
            let pad: String = " ".repeat(indent);
            for k in keys {
                let v: Bound<'_, PyAny> = self.field(py, k)?.expect("present key");
                let text: String = v.str()?.to_string();
                lines.push(format!("{k:>width$}: {}", text.replace('\n', &format!("\n{pad}"))));
            }
            Ok(lines.join("\n"))
        })();

        if let Some(ctx) = ctx {
            ctx.call_method1("__exit__", (py.None(), py.None(), py.None()))?;
        }
        rendered
    }
}

//-----------------------------------------------------------------------------#
// ---- L-BFGS INVERSE-HESSIAN OPERATOR
//-----------------------------------------------------------------------------#
/// # L-BFGS Inverse-Hessian Product [LbfgsInvHessProduct]
/// The inverse Hessian L-BFGS-B ended with, as something to multiply by.
///
/// ## Description
/// L-BFGS-B never forms an inverse Hessian; it keeps the correction pairs
/// `(s, y)` and applies them. This object does the same, so multiplying a
/// vector by it costs O(mn) rather than the O(n²) a matrix would need - which
/// matters, since a problem large enough to want this method is usually one
/// where the matrix would not fit. Ask for `todense()` only when `n` is small.
///
/// It holds every pair the run finished with, oldest first and the newest
/// included, so the operator reflects the final iterate rather than the one
/// before it.
///
/// ## Methods
/// * `shape` — `(n, n)`.
/// * `matvec(x)` — `H·x`, by the two-loop recursion over the stored pairs.
/// * `dot(x)` — Same as `matvec`; `@` works too.
/// * `todense()` — The full `n×n` matrix, formed one column at a time.
///
/// ## Returns
/// A frozen operator; the pairs it holds are read-only.
///
/// ## Examples
/// ```
/// >>> import numpy as np
/// >>> from rustylab.optimize import minimize
///
/// >>> res = minimize(lambda x: float(x @ x), [1.0, 2.0], method='L-BFGS-B',
/// ...                jac=lambda x: 2 * np.asarray(x))
/// >>> res.hess_inv.shape
/// (2, 2)
/// >>> H = res.hess_inv.todense()
/// >>> bool(np.allclose(H, H.T))
/// True
/// >>> bool(np.allclose(res.hess_inv.matvec([1.0, 0.0]), H[:, 0]))
/// True
/// ```
///
/// ## References
/// * [Updating Quasi-Newton Matrices with Limited Storage](https://doi.org/10.1090/S0025-5718-1980-0572855-7)
/// * [Representations of Quasi-Newton Matrices and Their Use in Limited Memory Methods](https://doi.org/10.1007/BF01582063)
/// * [Numerical Optimization, 2nd ed., Algorithm 7.4](https://doi.org/10.1007/978-0-387-40065-5)
#[pyclass(
    name = "LbfgsInvHessProduct",
    module = "rustylab.optimize",
    frozen,
    skip_from_py_object
)]
#[derive(Debug, Clone)]
pub struct LbfgsInvHessProduct {
    pub s: Vec<Vec<f64>>,
    pub y: Vec<Vec<f64>>,
}

// RUST
//-----------------------------------------------------------------------------#
impl LbfgsInvHessProduct {
    fn n(&self) -> usize {
        self.s.first().map_or(0, Vec::len)
    }

    /// `H·v` by the two-loop recursion, starting from the identity.
    fn apply(&self, v: &[f64]) -> Vec<f64> {
        let k: usize = self.s.len();
        let mut q: Vec<f64> = v.to_vec();
        let mut alpha: Vec<f64> = vec![0.0; k];
        let rho: Vec<f64> = (0..k).map(|i: usize| 1.0 / dot(&self.y[i], &self.s[i])).collect();
        for i in (0..k).rev() {
            alpha[i] = rho[i] * dot(&self.s[i], &q);
            q.iter_mut().zip(&self.y[i]).for_each(|(qi, yi)| *qi -= alpha[i] * yi);
        }
        for i in 0..k {
            let beta: f64 = rho[i] * dot(&self.y[i], &q);
            q.iter_mut().zip(&self.s[i]).for_each(|(qi, si)| *qi += (alpha[i] - beta) * si);
        }
        q
    }
}

// PYTHON
//-----------------------------------------------------------------------------#
#[pymethods]
impl LbfgsInvHessProduct {
    #[getter]
    fn shape(&self) -> (usize, usize) {
        (self.n(), self.n())
    }

    fn matvec<'py>(&self, py: Python<'py>, x: Vec<f64>) -> PMFResult<Bound<'py, PyAny>> {
        if x.len() != self.n() {
            return Err(PMFError::value(format!(
                "expected a vector of length {}, got {}", self.n(), x.len()
            )));
        }
        Ok(to_array(py, &self.apply(&x))?)
    }

    fn dot<'py>(&self, py: Python<'py>, x: Vec<f64>) -> PMFResult<Bound<'py, PyAny>> {
        self.matvec(py, x)
    }

    fn __matmul__<'py>(&self, py: Python<'py>, x: Vec<f64>) -> PMFResult<Bound<'py, PyAny>> {
        self.matvec(py, x)
    }

    /// The operator as a full matrix, column by column.
    fn todense<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let n: usize = self.n();
        let mut e: Vec<f64> = vec![0.0; n];
        let mut cols: Vec<Vec<f64>> = Vec::with_capacity(n);
        for j in 0..n {
            e[j] = 1.0;
            cols.push(self.apply(&e));
            e[j] = 0.0;
        }
        // `cols[j]` is the jth column, so the rows are its transpose.
        let rows: Vec<Vec<f64>> = (0..n).map(|i: usize| (0..n).map(|j: usize| cols[j][i]).collect()).collect();
        to_matrix(py, &rows)
    }

    /// Names the shape and dtype rather than printing the pairs, which is
    /// what a result's `repr` shows for this field.
    fn __repr__(&self) -> String {
        let n: usize = self.n();
        format!("<{n}x{n} LbfgsInvHessProduct with dtype=float64>")
    }
}
