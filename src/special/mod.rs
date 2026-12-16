//-----------------------------------------------------------------------------#
// ---- CRATES (PYTHON)
//-----------------------------------------------------------------------------#
use pyo3::prelude::*;

//-----------------------------------------------------------------------------#
// ---- MODULE SPECIAL - FUNCTIONS
//-----------------------------------------------------------------------------#
pub mod gamma;
pub mod lgamma;
pub mod digamma;
pub mod gammainc;
pub mod gammaincc;
pub mod gammaincinv;
pub mod gammainccinv;
pub mod beta;
pub mod lbeta;
pub mod betainc;
pub mod betaincc;
pub mod betaincinv;
pub mod betainccinv;
pub mod factorial;
pub mod lfactorial;
pub mod erf;
pub mod erfc;
pub mod logit;
pub mod expit;
pub mod log_expit;

//-----------------------------------------------------------------------------#
// ---- PYTHON INTEGRATION
//-----------------------------------------------------------------------------#
pub fn register_py(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(gamma::gamma_py, m)?)?;
    m.add_function(wrap_pyfunction!(lgamma::lgamma_py, m)?)?;
    m.add_function(wrap_pyfunction!(digamma::digamma_py, m)?)?;
    m.add_function(wrap_pyfunction!(gammainc::gammainc_py, m)?)?;
    m.add_function(wrap_pyfunction!(gammaincc::gammaincc_py, m)?)?;
    m.add_function(wrap_pyfunction!(gammaincinv::gammaincinv_py, m)?)?;
    m.add_function(wrap_pyfunction!(gammainccinv::gammainccinv_py, m)?)?;
    m.add_function(wrap_pyfunction!(beta::beta_py, m)?)?;
    m.add_function(wrap_pyfunction!(lbeta::lbeta_py, m)?)?;
    m.add_function(wrap_pyfunction!(betainc::betainc_py, m)?)?;
    m.add_function(wrap_pyfunction!(betaincc::betaincc_py, m)?)?;
    m.add_function(wrap_pyfunction!(betaincinv::betaincinv_py, m)?)?;
    m.add_function(wrap_pyfunction!(betainccinv::betainccinv_py, m)?)?;
    m.add_function(wrap_pyfunction!(factorial::factorial_py, m)?)?;
    m.add_function(wrap_pyfunction!(lfactorial::lfactorial_py, m)?)?;
    m.add_function(wrap_pyfunction!(erf::erf_py, m)?)?;
    m.add_function(wrap_pyfunction!(erfc::erfc_py, m)?)?;
    m.add_function(wrap_pyfunction!(logit::logit_py, m)?)?;
    m.add_function(wrap_pyfunction!(expit::expit_py, m)?)?;
    m.add_function(wrap_pyfunction!(log_expit::log_expit_py, m)?)?;
    Ok(())
}