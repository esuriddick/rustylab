use pyo3::exceptions::{PyValueError, PyTypeError, PyOverflowError, PyRuntimeError};
use pyo3::PyErr;
use std::{error::Error, fmt};

/// Maps to Python exceptions:
/// - Value(...)       -> ValueError
/// - Type(...)        -> TypeError
/// - Overflow(...)    -> OverflowError
/// - Convergence(...) -> RuntimeError
#[derive(Debug, Clone)]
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
}

impl From<PyErr> for PMFError {
    fn from(e: PyErr) -> Self {
        PMFError::Value(e.to_string())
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
            ,PMFError::Runtime(msg) => write!(f, "{msg}"),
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
            ,PMFError::Runtime(msg) => PyRuntimeError::new_err(msg),
        }
    }
}

// Alias
pub type PMFResult<T> = Result<T, PMFError>;