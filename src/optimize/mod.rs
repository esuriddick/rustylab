//-----------------------------------------------------------------------------#
// ---- CRATES (PYTHON)
//-----------------------------------------------------------------------------#
use pyo3::prelude::*;
use pyo3::PyTypeInfo;

//-----------------------------------------------------------------------------#
// ---- MODULE OPTIMIZE - FUNCTIONS
//-----------------------------------------------------------------------------#

// ROOT FINDING
pub mod bisect;
pub mod brentq;
pub mod fixed_point;
pub mod newton;
pub mod ridder;
pub mod root_scalar;
pub mod toms748;

// MINIMIZATION
pub mod minimize;
pub mod bfgs;
pub mod cg;
pub mod lbfgsb;
pub mod nelder_mead;
pub mod newton_cg;
pub mod powell;

// SHARED INFRASTRUCTURE
pub mod bounds;
pub mod brent;
pub mod linalg;
pub mod linesearch;
pub mod objective;
pub mod pycall;
pub mod results;
pub mod rootfind;

//-----------------------------------------------------------------------------#
// ---- PYTHON INTEGRATION
//-----------------------------------------------------------------------------#
pub fn register_py(m: &Bound<'_, PyModule>) -> PyResult<()> {
    // ROOT FINDING
    m.add_class::<results::RootResults>()?;
    m.add_function(wrap_pyfunction!(root_scalar::root_scalar_py, m)?)?;
    m.add_function(wrap_pyfunction!(bisect::bisect_py, m)?)?;
    m.add_function(wrap_pyfunction!(brentq::brentq_py, m)?)?;
    m.add_function(wrap_pyfunction!(brentq::brenth_py, m)?)?;
    m.add_function(wrap_pyfunction!(fixed_point::fixed_point_py, m)?)?;
    m.add_function(wrap_pyfunction!(newton::newton_py, m)?)?;
    m.add_function(wrap_pyfunction!(ridder::ridder_py, m)?)?;
    m.add_function(wrap_pyfunction!(toms748::toms748_py, m)?)?;

    // MINIMIZATION
    m.add_class::<bounds::PyBounds>()?;
    m.add_class::<results::OptimizeResult>()?;
    m.add_class::<results::LbfgsInvHessProduct>()?;
    m.add("OptimizeWarning", crate::pyerr::OptimizeWarning::type_object(m.py()))?;
    m.add_function(wrap_pyfunction!(minimize::minimize_py, m)?)?;
    Ok(())
}