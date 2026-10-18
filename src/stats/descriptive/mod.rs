//-----------------------------------------------------------------------------#
// ---- CRATES (PYTHON)
//-----------------------------------------------------------------------------#
use pyo3::prelude::*;

//-----------------------------------------------------------------------------#
// ---- MODULE DESCRIPTIVE - FUNCTIONS
//-----------------------------------------------------------------------------#
// The shared engine: exact shifted moments over a list, a Series, a frame or a LazyFrame.
pub mod moments;

// The user-facing reductions built on it.
pub mod reductions;

//-----------------------------------------------------------------------------#
// ---- PYTHON INTEGRATION
//-----------------------------------------------------------------------------#
pub fn register_py(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(reductions::len_py, m)?)?;
    m.add_function(wrap_pyfunction!(reductions::sum_py, m)?)?;
    m.add_function(wrap_pyfunction!(reductions::mean_py, m)?)?;
    m.add_function(wrap_pyfunction!(reductions::var_py, m)?)?;
    m.add_function(wrap_pyfunction!(reductions::std_py, m)?)?;
    Ok(())
}
