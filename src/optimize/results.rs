//-----------------------------------------------------------------------------#
// ---- CRATES (PYTHON)
//-----------------------------------------------------------------------------#
use pyo3::prelude::*;

//-----------------------------------------------------------------------------#
// ---- ROOT-FINDER RESULT OBJECT
//-----------------------------------------------------------------------------#
/// Which algorithm produced the result. SciPy surfaces this as
/// `RootResults.method`; the strings below are SciPy's.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RootMethod {
    Newton,
    Halley,
    Secant,
}

impl RootMethod {
    pub fn as_str(self) -> &'static str {
        match self {
            RootMethod::Newton => "newton"
            ,RootMethod::Halley => "halley"
            ,RootMethod::Secant => "secant",
        }
    }
}

/// Termination reason. The strings mirror SciPy's `flag_map`, so that code
/// written against `scipy.optimize.RootResults` keeps working unchanged. The
/// three distinct rustylab failure modes (iteration budget exhausted, zero
/// derivative, degenerate Halley denominator) all map to `ConvergenceError`,
/// exactly as SciPy maps them all to `_ECONVERR`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RootFlag {
    Converged,
    ConvergenceError,
}

impl RootFlag {
    pub fn as_str(self) -> &'static str {
        match self {
            RootFlag::Converged => "converged"
            ,RootFlag::ConvergenceError => "convergence error",
        }
    }
}

/// # Root-Finding Result [RootResults]
/// The outcome of a root-finding run.
///
/// ## Description
/// Shared by every solver in `crate::optimize`, mirroring SciPy where a single
/// `RootResults` is returned by `newton`, `brentq`, `bisect`, `ridder` and
/// `toms748`. `frozen` because the result is a snapshot: nothing on the Python
/// side has any business mutating it.
///
/// ## Methods
/// * `root` — The root that was found.
/// * `iterations` — Number of iterations taken.
/// * `function_calls` — Number of evaluations of `func`.
/// * `converged` — Whether the run met its tolerance.
/// * `flag` — Termination reason, using SciPy's strings.
/// * `method` — Which algorithm produced the result.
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
/// ```
///
/// ## References
/// * [scipy.optimize.RootResults](https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.RootResults.html)
#[pyclass(
    name = "RootResults",
    module = "rustylab.optimize",
    frozen,
    skip_from_py_object
)]
#[derive(Debug, Clone)]
pub struct RootResults {
    /// The estimated root — on failure, the last iterate reached.
    #[pyo3(get)]
    pub root: f64,

    /// Iterations actually performed.
    #[pyo3(get)]
    pub iterations: usize,

    /// Total callback invocations: every call to `func`, `fprime` and
    /// `fprime2` counts, as in SciPy's `funcalls`.
    #[pyo3(get)]
    pub function_calls: usize,

    pub flag: RootFlag,
    pub method: RootMethod,
}

// RUST
//-----------------------------------------------------------------------------#
// Constructors are named `success`/`failure` rather than `converged`/`failed`:
// `converged` is taken by the `#[getter]` below, and pyo3 lowers getters into
// inherent methods, which would collide.
impl RootResults {
    pub fn success(
        root: f64, iterations: usize, function_calls: usize, method: RootMethod
    ) -> Self {
        Self { root, iterations, function_calls, flag: RootFlag::Converged, method }
    }

    pub fn failure(
        root: f64, iterations: usize, function_calls: usize, method: RootMethod
    ) -> Self {
        Self { root, iterations, function_calls, flag: RootFlag::ConvergenceError, method }
    }

    /// Rust-side predicate. Named `is_converged` for the collision reason above.
    pub fn is_converged(&self) -> bool {
        self.flag == RootFlag::Converged
    }
}

// PYTHON
//-----------------------------------------------------------------------------#
#[pymethods]
impl RootResults {
    /// `True` if the algorithm met its tolerance, `False` otherwise.
    #[getter]
    fn converged(&self) -> bool {
        self.is_converged()
    }

    /// Termination reason: `'converged'` or `'convergence error'`.
    #[getter]
    fn flag(&self) -> &'static str {
        self.flag.as_str()
    }

    /// Algorithm used: `'newton'`, `'halley'` or `'secant'`.
    #[getter]
    fn method(&self) -> &'static str {
        self.method.as_str()
    }

    /// Key-per-line, right-aligned on the longest key and alphabetically
    /// ordered, matching how SciPy's `_RichResult` renders `RootResults`.
    fn __repr__(&self) -> String {
        format!(
            "{:>14}: {}\n{:>14}: {}\n{:>14}: {}\n{:>14}: {}\n{:>14}: {}\n{:>14}: {}",
            "converged", if self.is_converged() { "True" } else { "False" },
            "flag", self.flag.as_str(),
            "function_calls", self.function_calls,
            "iterations", self.iterations,
            "method", self.method.as_str(),
            "root", self.root,
        )
    }
}