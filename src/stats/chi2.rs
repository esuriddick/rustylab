//-----------------------------------------------------------------------------#
// ---- CRATES (PYTHON)
//-----------------------------------------------------------------------------#
use pyo3::prelude::*;
use crate::pyerr::{PMFError, PMFResult};

//-----------------------------------------------------------------------------#
// ---- CRATES (RUST)
//-----------------------------------------------------------------------------#
use crate::stats::gamma::rvs as gamma_rvs_func;

//-----------------------------------------------------------------------------#
// ---- CHI-SQUARED DISTRIBUTION
//-----------------------------------------------------------------------------#

// RUST
//-----------------------------------------------------------------------------#
pub fn rvs(df: u64, loc: f64, scale: f64, size: usize, random_state: Option<u64>) -> PMFResult<Vec<f64>> {
    // Input(s)
    if df <= 0 {
        return Err(PMFError::value("Parameter 'df' must be > 0."));
    }

    if !(loc.is_finite()) {
        return Err(PMFError::value("Parameter 'loc' must be a finite value."));
    }

    if scale < 0.0 || !(scale.is_finite()) {
        return Err(PMFError::value("Parameter 'scale' must be ≥ 0 and finite."));
    }

    // Engine
    let result: Vec<f64>;

    // Edge Cases
    if scale == 0.0 {
        result = vec![loc; size];
    }
    
    // Normal
    else {
        result = gamma_rvs_func(df as f64 / 2.0, loc, scale * 2.0, size, random_state)?
    };
    
    // Output(s)
    return Ok(result);
}

// PYTHON
//-----------------------------------------------------------------------------#
/// # rvs
/// Generates random variates from the chi-squared distribution with `df` degrees of freedom,
/// shifted by `loc` and scaled by `scale`.
///
/// The chi-squared distribution is a continuous probability distribution commonly used in
/// hypothesis testing and confidence interval estimation. It arises as the sum of squares
/// of `df` independent standard normal random variables.
///
/// The returned values are sampled by summing `df` squared normal variates, each generated
/// using the Box-Muller transform.
/// 
/// ## Arguments
/// * `df`  — Degrees of freedom (ν) of the distribution.
/// * `loc` — Location parameter to shift the distribution (default: 0).
/// * `scale` — Scale parameter to stretch the distribution (default: 1).
/// * `size` — Number of random variates to generate (default: 1).
/// * `random_state` — Seed for reproducible sampling (default: None).
///
/// ## Returns
/// A vector of length `size` containing independent chi-squared random variates with `df`
/// degrees of freedom, shifted by `loc` and scaled by `scale`. If `scale` is 0, the output
/// is a vector of `loc` values.
/// 
/// ## Examples
/// ```
/// >>> from rustylab.stats import chi2
/// 
/// >>> chi2.rvs(2, 0, 1, 5, 123)
/// [0.4878043525920987,
/// 2.002943322963538,
/// 0.43145596226916516,
/// 0.11298544359076458,
/// 0.4152063473909886]
///
/// >>> chi2.rvs(1, random_state = 123)
/// [0.6598725385759345]
///
/// >>> chi2.rvs(3, 0, 2, random_state = 123)
/// [18.22607323872389]
/// ```
///
/// ## References
/// * [Chi-Squared Distribution](https://en.wikipedia.org/wiki/Chi-squared_distribution)
#[pyfunction(name = "rvs")]
#[pyo3(signature = (df, loc = 0.0, scale = 1.0, size = 1, random_state = None))]
pub fn rvs_py(df: u64, loc: f64, scale: f64, size: usize, random_state: Option<u64>) -> PMFResult<Vec<f64>> {
    rvs(df, loc, scale, size, random_state)
}

//-----------------------------------------------------------------------------#
// ---- REGISTER FUNCTION(S)
//-----------------------------------------------------------------------------#
pub fn register_py(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(rvs_py, m)?)?;
    // m.add_function(wrap_pyfunction!(pdf_py, m)?)?;
    // m.add_function(wrap_pyfunction!(cdf_py, m)?)?;
    // m.add_function(wrap_pyfunction!(sf_py, m)?)?;
    // m.add_function(wrap_pyfunction!(ppf_py, m)?)?;
    // m.add_function(wrap_pyfunction!(median_py, m)?)?;
    // m.add_function(wrap_pyfunction!(mean_py, m)?)?;
    // m.add_function(wrap_pyfunction!(var_py, m)?)?;
    // m.add_function(wrap_pyfunction!(std_py, m)?)?;
    // m.add_function(wrap_pyfunction!(interval_py, m)?)?;
    Ok(())
}
