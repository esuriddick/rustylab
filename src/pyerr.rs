use pyo3::exceptions::{
    PyValueError, PyTypeError, PyOverflowError, PyRuntimeError, PyNotImplementedError, PyKeyError,
    PyAttributeError, PyStopIteration, PyRuntimeWarning, PyUserWarning,
};
use pyo3::prelude::*;
use pyo3::PyTypeInfo;
use std::{error::Error, ffi::CString, fmt};

/// Maps to Python exceptions:
/// - Value(...)          -> ValueError
/// - Type(...)           -> TypeError
/// - Overflow(...)       -> OverflowError
/// - Convergence(...)    -> RuntimeError
/// - Runtime(...)        -> RuntimeError
/// - NotImplemented(...) -> NotImplementedError
/// - Key(...)            -> KeyError
/// - Attribute(...)      -> AttributeError
/// - Python(...)         -> the original exception, unchanged
#[derive(Debug)]
pub enum PMFError {
    // Invalid input domain, parameter constraints
    Value(String),

    // Wrong kind of object entirely, rather than a bad value of the right kind
    Type(String),

    // Floating overflow / result too large
    Overflow(String),

    // Iterative algorithm did not converge
    Convergence {
        msg: String,
        iters: Option<usize>,
        last: Option<f64>
    },

    // Unexpected runtime error, e.g. bad Python callback
    Runtime(String),

    // Valid request for a feature/option that is not available yet
    NotImplemented(String),

    // Missing key in a mapping-like object (`obj[key]`)
    Key(String),

    // Missing attribute on an object (`obj.name`); keeps `hasattr` working
    Attribute(String),

    // A Python exception raised by user code, re-raised unchanged
    Python(PyErr),
}

impl From<PyErr> for PMFError {
    fn from(e: PyErr) -> Self {
        PMFError::Python(e)
    }
}

// Converting a plain number to Python cannot fail, so `?` passes straight through it
impl From<std::convert::Infallible> for PMFError {
    fn from(e: std::convert::Infallible) -> Self {
        match e {}
    }
}

impl PMFError {
    // Example: return Err(PMFError::value("Parameter 'x' must be >= 0.0."));
    pub fn value(msg: impl Into<String>) -> Self {
        Self::Value(msg.into())
    }

    // Example: return Err(PMFError::type_error("expected a stream of values, not a frame."));
    pub fn type_error(msg: impl Into<String>) -> Self {
        Self::Type(msg.into())
    }

    // Example: return Err(PMFError::overflow("An overflow error was encountered."));
    pub fn overflow(msg: impl Into<String>) -> Self {
        Self::Overflow(msg.into())
    }

    // Example: return Err(PMFError::convergence("Convergence was not achieved.", Some(1), None));
    pub fn convergence(
        msg: impl Into<String>,
        iters: Option<usize>,
        last: Option<f64>
    ) -> Self {
        Self::Convergence {
            msg: msg.into(),
            iters,
            last
        }
    }

    // Example: return Err(PMFError::runtime("fprime call failed: 'int' object is not callable"));
    pub fn runtime(msg: impl Into<String>) -> Self {
        Self::Runtime(msg.into())
    }

    // Example: return Err(PMFError::not_implemented("jac='cs' is not supported yet."));
    pub fn not_implemented(msg: impl Into<String>) -> Self {
        Self::NotImplemented(msg.into())
    }

    // Example: return Err(PMFError::key("jac"));
    pub fn key(msg: impl Into<String>) -> Self {
        Self::Key(msg.into())
    }

    // Example: return Err(PMFError::attribute("jac"));
    pub fn attribute(msg: impl Into<String>) -> Self {
        Self::Attribute(msg.into())
    }
}

impl fmt::Display for PMFError {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        match self {
            PMFError::Value(msg) => write!(f, "{msg}")
            ,PMFError::Type(msg) => write!(f, "{msg}")
            ,PMFError::Overflow(msg) => write!(f, "{msg}")
            ,PMFError::Convergence {msg, iters, last} => {
                write!(f, "{msg}")?;
                if let Some(i) = iters {
                    write!(f, " (iters={i})")?;
                }
                if let Some(v) = last {
                    write!(f, " (last={v})")?;
                }
                Ok(())
            }
            ,PMFError::Runtime(msg) => write!(f, "{msg}")
            ,PMFError::NotImplemented(msg) => write!(f, "{msg}")
            ,PMFError::Key(msg) => write!(f, "{msg}")
            ,PMFError::Attribute(msg) => write!(f, "{msg}")
            ,PMFError::Python(e) => write!(f, "{e}")
        }
    }
}

impl Error for PMFError {}

/// Enables '?' to auto-convert PMFError into Python exceptions in #[pyfunction] wrappers
impl From<PMFError> for PyErr {
    fn from(err: PMFError) -> PyErr {
        match err {
            PMFError::Value(msg) => PyValueError::new_err(msg)
            ,PMFError::Type(msg) => PyTypeError::new_err(msg)
            ,PMFError::Overflow(msg) => PyOverflowError::new_err(msg)
            ,PMFError::Convergence{msg, iters, last} => {
                let mut full = msg;
                if let Some(i) = iters {
                    full.push_str(&format!(" (iters={i})"));
                }
                if let Some(v) = last {
                    full.push_str(&format!(" (last={v})"));
                }
                PyRuntimeError::new_err(full)
            }
            ,PMFError::Runtime(msg) => PyRuntimeError::new_err(msg)
            ,PMFError::NotImplemented(msg) => PyNotImplementedError::new_err(msg)
            ,PMFError::Key(msg) => PyKeyError::new_err(msg)
            ,PMFError::Attribute(msg) => PyAttributeError::new_err(msg)
            ,PMFError::Python(e) => e
        }
    }
}

// Alias
pub type PMFResult<T> = Result<T, PMFError>;

// Checks on an exception caught from Python, so callers need not name pyo3's types
impl PMFError {
    // Example: if PMFError::is_value_error(py, &e) { ... }
    pub fn is_value_error(py: Python<'_>, e: &PyErr) -> bool {
        e.is_instance_of::<PyValueError>(py)
    }

    // Example: Err(e) if PMFError::is_stop_iteration(py, &e) => true,
    pub fn is_stop_iteration(py: Python<'_>, e: &PyErr) -> bool {
        e.is_instance_of::<PyStopIteration>(py)
    }
}

pyo3::create_exception!(
    rustylab.optimize,
    OptimizeWarning,
    PyUserWarning,
    "# Optimization Warning [OptimizeWarning]\n\
     Warns about a problem that does not stop the run.\n\
     \n\
     ## Description\n\
     Raised when `minimize` can carry on but the caller probably did not get what\n\
     they meant: an option the chosen method does not recognise, or a starting point\n\
     outside the bounds, which is moved onto them. A subclass of `UserWarning`, so\n\
     `warnings.filterwarnings` can single it out.\n\
     \n\
     ## Returns\n\
     Nothing; it is a warning category, passed to `warnings.simplefilter` or\n\
     `warnings.filterwarnings`, or caught with `warnings.catch_warnings`.\n\
     \n\
     ## Examples\n\
     ```\n\
     >>> import warnings\n\
     >>> from rustylab.optimize import minimize, OptimizeWarning\n\
     \n\
     >>> with warnings.catch_warnings(record=True) as caught:\n\
     ...     warnings.simplefilter('always')\n\
     ...     res = minimize(lambda x: x[0]**2, [1.0], method='Nelder-Mead',\n\
     ...                    options={'not_an_option': 1})\n\
     >>> print(caught[0].message)\n\
     Unknown solver options: not_an_option\n\
     >>> issubclass(caught[0].category, OptimizeWarning)\n\
     True\n\
     ```\n\
     \n\
     ## References\n\
     * [Python warnings module](https://docs.python.org/3/library/warnings.html)\n"
);

pyo3::create_exception!(
    rustylab.integrate,
    IntegrationWarning,
    PyUserWarning,
    "# Integration Warning [IntegrationWarning]\n\
     Warns that an integration did not reach the requested accuracy.\n\
     \n\
     ## Description\n\
     Raised by `quad`, `dblquad`, `tplquad` and `nquad` when a run returns a result\n\
     anyway: the subdivision limit was reached, roundoff prevents the requested\n\
     accuracy, the integrand behaves too badly, the extrapolation did not converge,\n\
     or the integral is probably divergent. The message says which. A subclass of\n\
     `UserWarning`, so `warnings.filterwarnings` can single it out, or turn it into\n\
     an error.\n\
     \n\
     ## Returns\n\
     Nothing; it is a warning category, passed to `warnings.simplefilter` or\n\
     `warnings.filterwarnings`, or caught with `warnings.catch_warnings`.\n\
     \n\
     ## Examples\n\
     ```\n\
     >>> import warnings\n\
     >>> from rustylab.integrate import quad, IntegrationWarning\n\
     \n\
     >>> with warnings.catch_warnings(record=True) as caught:\n\
     ...     warnings.simplefilter('always')\n\
     ...     y, err = quad(lambda x: abs(x - 0.3), 0, 1, limit=1)\n\
     >>> issubclass(caught[0].category, IntegrationWarning)\n\
     True\n\
     >>> str(caught[0].message).startswith('The maximum number of subdivisions (1)')\n\
     True\n\
     ```\n\
     \n\
     ## References\n\
     * [Python warnings module](https://docs.python.org/3/library/warnings.html)\n"
);

/// Maps to Python warning categories:
/// - Optimize(...)    -> rustylab.optimize.OptimizeWarning (a UserWarning)
/// - Integration(...) -> rustylab.integrate.IntegrationWarning (a UserWarning)
/// - Runtime(...)     -> RuntimeWarning
#[derive(Debug, Clone)]
pub enum PMFWarning {
    // The run carries on, but probably not as the caller meant
    Optimize(String),

    // An integration returned a result short of the requested accuracy
    Integration(String),

    // Input the method ignores, or a run that ended without success
    Runtime(String),
}

impl PMFWarning {
    // Example: PMFWarning::optimize("Initial guess is not within the specified bounds").emit(py)?;
    pub fn optimize(msg: impl Into<String>) -> Self {
        Self::Optimize(msg.into())
    }

    // Example: PMFWarning::integration("The maximum number of subdivisions (50) was reached.").emit(py)?;
    pub fn integration(msg: impl Into<String>) -> Self {
        Self::Integration(msg.into())
    }

    // Example: PMFWarning::runtime("Method Powell cannot handle bounds.").emit(py)?;
    pub fn runtime(msg: impl Into<String>) -> Self {
        Self::Runtime(msg.into())
    }

    /// Issue it through Python's `warnings` module, as `warnings.warn(msg, category)`
    /// would. Fails only when a filter turns the warning into an exception (which
    /// is passed on unchanged) or the text holds a NUL byte.
    pub fn emit(self, py: Python<'_>) -> PMFResult<()> {
        let (category, msg) = match self {
            PMFWarning::Optimize(msg) => (OptimizeWarning::type_object(py), msg),
            PMFWarning::Integration(msg) => (IntegrationWarning::type_object(py), msg),
            PMFWarning::Runtime(msg) => (PyRuntimeWarning::type_object(py), msg),
        };
        let msg: CString = CString::new(msg).map_err(|_| PMFError::value("invalid warning text"))?;
        Ok(PyErr::warn(py, category.as_any(), &msg, 1)?)
    }
}
