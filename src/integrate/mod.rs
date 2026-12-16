//-----------------------------------------------------------------------------#
// ---- CRATES (PYTHON)
//-----------------------------------------------------------------------------#
use pyo3::prelude::*;
use pyo3::PyTypeInfo;

//-----------------------------------------------------------------------------#
// ---- MODULE INTEGRATE - FUNCTIONS
//-----------------------------------------------------------------------------#

// INTEGRATING FUNCTIONS, GIVEN FUNCTION OBJECT
pub mod cubature;
pub mod fixed_quad;
pub mod lebedev;
pub mod multi;
pub mod nsum;
pub mod quad;
pub mod quad_vec;
pub mod tanhsinh;

// INTEGRATING FUNCTIONS, GIVEN FIXED SAMPLES
pub mod sampled;

// SOLVING INITIAL VALUE PROBLEMS
pub mod ode;

// SOLVING BOUNDARY VALUE PROBLEMS
pub mod bvp;

// SHARED INFRASTRUCTURE
pub mod adaptive;
pub mod arrays;
pub mod callback;
pub mod epsilon;
pub mod qk;
pub mod results;
pub mod rules;
pub mod weighted;

//-----------------------------------------------------------------------------#
// ---- PYTHON INTEGRATION
//-----------------------------------------------------------------------------#
pub fn register_py(m: &Bound<'_, PyModule>) -> PyResult<()> {
    // INTEGRATING FUNCTIONS, GIVEN FUNCTION OBJECT
    m.add("IntegrationWarning", crate::pyerr::IntegrationWarning::type_object(m.py()))?;
    m.add_class::<results::QuadVecResult>()?;
    m.add_class::<results::BoundIntegrand>()?;
    m.add_function(wrap_pyfunction!(quad::quad_py, m)?)?;
    m.add_function(wrap_pyfunction!(quad_vec::quad_vec_py, m)?)?;
    m.add_function(wrap_pyfunction!(multi::dblquad_py, m)?)?;
    m.add_function(wrap_pyfunction!(multi::tplquad_py, m)?)?;
    m.add_function(wrap_pyfunction!(multi::nquad_py, m)?)?;
    m.add_function(wrap_pyfunction!(fixed_quad::fixed_quad_py, m)?)?;
    m.add_function(wrap_pyfunction!(lebedev::lebedev_rule_py, m)?)?;
    m.add_class::<results::TanhSinhResult>()?;
    m.add_function(wrap_pyfunction!(tanhsinh::tanhsinh_py, m)?)?;
    m.add_class::<results::NsumResult>()?;
    m.add_function(wrap_pyfunction!(nsum::nsum_py, m)?)?;
    m.add_class::<results::CubatureResult>()?;
    m.add_class::<results::CubatureRegion>()?;
    m.add_function(wrap_pyfunction!(cubature::cubature_py, m)?)?;

    // INTEGRATING FUNCTIONS, GIVEN FIXED SAMPLES
    m.add_function(wrap_pyfunction!(sampled::trapezoid_py, m)?)?;
    m.add_function(wrap_pyfunction!(sampled::cumulative_trapezoid_py, m)?)?;
    m.add_function(wrap_pyfunction!(sampled::simpson_py, m)?)?;
    m.add_function(wrap_pyfunction!(sampled::cumulative_simpson_py, m)?)?;
    m.add_function(wrap_pyfunction!(sampled::romb_py, m)?)?;
    m.add_function(wrap_pyfunction!(sampled::newton_cotes_py, m)?)?;

    // SOLVING INITIAL VALUE PROBLEMS
    m.add_function(wrap_pyfunction!(ode::ivp::solve_ivp_py, m)?)?;
    m.add_class::<ode::ivp::OdeResult>()?;
    m.add_class::<ode::solver::RK23>()?;
    m.add_class::<ode::solver::RK45>()?;
    m.add_class::<ode::solver::DOP853>()?;
    m.add_class::<ode::solver::RadauSolver>()?;
    m.add_class::<ode::solver::BdfSolver>()?;
    m.add_class::<ode::solver::LsodaSolver>()?;
    m.add_class::<ode::solver::OdeSolver>()?;
    m.add_class::<ode::solver::DenseOutput>()?;
    m.add_class::<ode::solver::OdeSolution>()?;

    // SOLVING BOUNDARY VALUE PROBLEMS
    m.add_function(wrap_pyfunction!(bvp::python::solve_bvp_py, m)?)?;
    m.add_class::<bvp::python::BvpResult>()?;
    m.add_class::<bvp::python::BvpSolution>()?;
    Ok(())
}
