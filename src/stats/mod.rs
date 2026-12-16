//-----------------------------------------------------------------------------#
// ---- CRATES (PYTHON)
//-----------------------------------------------------------------------------#
use pyo3::prelude::*;

//-----------------------------------------------------------------------------#
// ---- MODULE STATS - FUNCTIONS
//-----------------------------------------------------------------------------#

// DESCRIPTIVE STATISTICS
pub mod descriptive;

// HYPOTHESIS TESTING
pub mod hypothesis_testing;

// PROBABILITY DISTRIBUTIONS
pub mod prob_dists;

//-----------------------------------------------------------------------------#
// ---- PYTHON INTEGRATION
//-----------------------------------------------------------------------------#
pub fn register_py(m: &Bound<'_, PyModule>) -> PyResult<()> {
    // DESCRIPTIVE STATISTICS
    descriptive::register_py(m)?;

    // HYPOTHESIS TESTING
    hypothesis_testing::register_py(m)?;

    // PROBABILITY DISTRIBUTIONS
    prob_dists::register_py(m)?;

    Ok(())
}
