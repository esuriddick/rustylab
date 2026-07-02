//-----------------------------------------------------------------------------#
// ---- CRATES (PYTHON)
//-----------------------------------------------------------------------------#
use pyo3::prelude::*;
use pyo3::Python;
use numpy::{IntoPyArray, PyArray1};
use crate::pyerr::{PMFError, PMFResult};
 
//-----------------------------------------------------------------------------#
// ---- CRATES (RUST)
//-----------------------------------------------------------------------------#
use core::f64::{INFINITY, MIN_POSITIVE, consts::LN_2};
use crate::special::{lgamma::lgamma, gammainc::gammainc, gammaincc::gammaincc, gammaincinv::gammaincinv, gammainccinv::gammainccinv};
use crate::utils::rvs_gamma as gamma_rvs_func;

//-----------------------------------------------------------------------------#
// ---- CHI-SQUARED DISTRIBUTION
//-----------------------------------------------------------------------------#

// RUST
//-----------------------------------------------------------------------------#
pub fn rvs<'py>(py: Python<'py>, df: f64, loc: f64, scale: f64, size: usize, random_state: Option<u64>) -> PMFResult<Bound<'py, PyArray1<f64>>> {
    // Input(s)
    if df <= 0.0 || !(df.is_finite()) {
        return Err(PMFError::value("Parameter 'df' must be > 0 and finite."));
    }
 
    if !(loc.is_finite()) {
        return Err(PMFError::value("Parameter 'loc' must be a finite value."));
    }
 
    if scale < 0.0 || !(scale.is_finite()) {
        return Err(PMFError::value("Parameter 'scale' must be ≥ 0 and finite."));
    }
 
    if size <= 0 {
        return Err(PMFError::value("Parameter 'size' must be greater than 0."));
    }
 
 
    // Engine
    let result: Vec<f64>;
 
    // Edge Cases
    if scale == 0.0 {
        result = vec![loc; size];
    }
    
    // Normal
    else {
        result = gamma_rvs_func(df / 2.0, loc, scale * 2.0, size, random_state)?
    };
    
    // Output(s)
    return Ok(result.into_pyarray(py));
}

pub fn pdf(x: f64, df: f64, loc: f64, scale: f64) -> PMFResult<f64> {
    // Input(s)
    if !(x.is_finite()) {
        return Err(PMFError::value("Parameter 'x' must be a finite value."));
    }
 
    if df <= 0.0 || !(df.is_finite()) {
        return Err(PMFError::value("Parameter 'df' must be > 0 and finite."));
    }
 
    if !(loc.is_finite()) {
        return Err(PMFError::value("Parameter 'loc' must be a finite value."));
    }
 
    if scale <= 0.0 || scale.is_nan() {
        return Err(PMFError::value("Parameter 'scale' must be > 0 and not missing."));
    }
 
    // Engine
    let a: f64 = df / 2.0; // Shape parameter k/2
 
    let result: f64 = if scale == INFINITY {
        0.0
    } else {
        let z: f64 = (x - loc) / scale;
 
        // Outside the support: f(x) = 0 for x < loc
        if z < 0.0 {
            0.0
        }
 
        // Lower boundary z = 0 (ln(z) is singular, handle in closed form)
        //   f(z) ∝ z^(k/2 - 1)  ⇒  +∞ for k < 2, 1/2 for k = 2, 0 for k > 2
        else if z == 0.0 {
            if df < 2.0 {
                INFINITY
            } else if df == 2.0 {
                0.5 / scale
            } else {
                0.0
            }
        }
 
        // Interior z > 0: evaluate in log-space for numerical stability
        //   ln f(z) = (k/2 - 1)·ln z − z/2 − (k/2)·ln 2 − lnΓ(k/2)
        else {
            let log_pdf: f64 = z.ln().mul_add(a - 1.0, -lgamma(a)?) + z.mul_add(-0.5, -a * LN_2);
 
            // Safeguard: true density underflows the smallest representable positive f64
            if log_pdf < MIN_POSITIVE.ln() {
                0.0
            } else {
                log_pdf.exp() / scale
            }
        }
    };
 
    // Output(s)
    return Ok(result);
}

pub fn cdf(x: f64, df: f64, loc: f64, scale: f64) -> PMFResult<f64> {
    // Input(s)
    if !(x.is_finite()) {
        return Err(PMFError::value("Parameter 'x' must be a finite value."));
    }
 
    if df <= 0.0 || !(df.is_finite()) {
        return Err(PMFError::value("Parameter 'df' must be > 0 and finite."));
    }
 
    if !(loc.is_finite()) {
        return Err(PMFError::value("Parameter 'loc' must be a finite value."));
    }
 
    if scale <= 0.0 || scale.is_nan() {
        return Err(PMFError::value("Parameter 'scale' must be > 0 and not missing."));
    }
 
    // Engine
    let a: f64 = df / 2.0;          // Shape parameter k/2
    let z: f64 = (x - loc) / scale; // Standardised variable (scale == ∞ ⇒ z = 0)
 
    //   F(x) = P(k/2, z/2)  (regularised lower incomplete gamma)
    let result: f64 = if z <= 0.0 {
        0.0
    } else {
        gammainc(a, 0.5 * z, true)?
    };
 
    // Output(s)
    return Ok(result);
}

pub fn sf(x: f64, df: f64, loc: f64, scale: f64) -> PMFResult<f64> {
    // Input(s)
    if !(x.is_finite()) {
        return Err(PMFError::value("Parameter 'x' must be a finite value."));
    }
 
    if df <= 0.0 || !(df.is_finite()) {
        return Err(PMFError::value("Parameter 'df' must be > 0 and finite."));
    }
 
    if !(loc.is_finite()) {
        return Err(PMFError::value("Parameter 'loc' must be a finite value."));
    }
 
    if scale <= 0.0 || scale.is_nan() {
        return Err(PMFError::value("Parameter 'scale' must be > 0 and not missing."));
    }
 
    // Engine
    let a: f64 = df / 2.0;          // Shape parameter k/2
    let z: f64 = (x - loc) / scale; // Standardised variable (scale == ∞ ⇒ z = 0)
 
    //   S(x) = Q(k/2, z/2)  (regularised upper incomplete gamma)
    let result: f64 = if z <= 0.0 {
        1.0
    } else {
        gammaincc(a, 0.5 * z, true)?
    };
 
    // Output(s)
    return Ok(result);
}

pub fn ppf(q: f64, df: f64, loc: f64, scale: f64) -> PMFResult<f64> {
    // Input(s)
    if !(q >= 0.0 && q <= 1.0) {
        return Err(PMFError::value("Parameter 'q' must be within the interval [0; 1]."));
    }
 
    if df <= 0.0 || !(df.is_finite()) {
        return Err(PMFError::value("Parameter 'df' must be > 0 and finite."));
    }
 
    if !(loc.is_finite()) {
        return Err(PMFError::value("Parameter 'loc' must be a finite value."));
    }
 
    if scale <= 0.0 || scale.is_nan() {
        return Err(PMFError::value("Parameter 'scale' must be > 0 and not missing."));
    }
 
    // Engine
    let a: f64 = df / 2.0; // Shape parameter k/2
 
    //   F(x) = P(k/2, z/2) = q  ⇒  z/2 = P⁻¹(k/2, q)  ⇒  x = loc + 2·scale·P⁻¹(k/2, q)
    let result: f64 = if q == 0.0 {
        loc            // Lower boundary of the support [loc, +∞)
    } else if q == 1.0 || scale == INFINITY {
        INFINITY
    } else {
        (2.0 * scale).mul_add(gammaincinv(a, q)?, loc)
    };
 
    // Output(s)
    return Ok(result);
}

pub fn isf(q: f64, df: f64, loc: f64, scale: f64) -> PMFResult<f64> {
    // Input(s)
    if !(q >= 0.0 && q <= 1.0) {
        return Err(PMFError::value("Parameter 'q' must be within the interval [0; 1]."));
    }
 
    if df <= 0.0 || !(df.is_finite()) {
        return Err(PMFError::value("Parameter 'df' must be > 0 and finite."));
    }
 
    if !(loc.is_finite()) {
        return Err(PMFError::value("Parameter 'loc' must be a finite value."));
    }
 
    if scale <= 0.0 || scale.is_nan() {
        return Err(PMFError::value("Parameter 'scale' must be > 0 and not missing."));
    }
 
    // Engine
    let a: f64 = df / 2.0; // Shape parameter k/2
 
    //   S(x) = Q(k/2, z/2) = q  ⇒  z/2 = Q⁻¹(k/2, q)  ⇒  x = loc + 2·scale·Q⁻¹(k/2, q)
    //   The upper-tail probability q is fed straight into the inverse complemented incomplete
    //   gamma, so no (1 − q) is ever formed and deep upper-tail quantiles keep full precision.
    let result: f64 = if q == 1.0 {
        loc            // Lower boundary of the support [loc, +∞): S(loc) = 1
    } else if q == 0.0 || scale == INFINITY {
        INFINITY
    } else {
        (2.0 * scale).mul_add(gammainccinv(a, q)?, loc)
    };
 
    // Output(s)
    return Ok(result);
}

// PYTHON
//-----------------------------------------------------------------------------#
/// # rvs
/// /// Generates random variates from the chi-squared distribution with `df` degrees of freedom,
/// shifted by `loc` and scaled by `scale`.
///
/// The chi-squared distribution is a continuous probability distribution commonly used in
/// hypothesis testing and confidence interval estimation. For integer `df` it arises as the
/// sum of squares of `df` independent standard normal random variables; more generally it is
/// defined for any real `df > 0` as the gamma distribution with shape `df/2` and scale `2`.
///
/// Sampling exploits this gamma equivalence directly: variates are drawn from a gamma
/// distribution with shape `df/2` and scale `2·scale`, then shifted by `loc`. This is exact
/// for any real `df > 0`, including non-integer values.
/// 
/// ## Arguments
/// * `df`  — Degrees of freedom (k) of the distribution.
/// * `loc` — Location parameter of the distribution (default: 0).
/// * `scale` — Scale parameter of the distribution (default: 1).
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
/// >>> chi2.rvs(2, 0, 1, 5, 123).tolist()
/// [1.8862519642257667,
/// 1.6018285247113024,
/// 2.6254145698532843,
/// 6.86196015992685,
/// 0.5424686099786139]
///
/// >>> chi2.rvs(1, random_state = 123).tolist()
/// [0.6598725385759345]
///
/// >>> chi2.rvs(3, 0, 2, random_state = 123).tolist()
/// [18.22607323872389]
/// ```
///
/// ## References
/// * [Chi-Squared Distribution](https://en.wikipedia.org/wiki/Chi-squared_distribution)
/// * [A simple method for generating gamma variables](https://doi.org/10.1145/358407.358414)
#[pyfunction(name = "rvs")]
#[pyo3(signature = (df, loc = 0.0, scale = 1.0, size = 1, random_state = None))]
pub fn rvs_py<'py>(py: Python<'py>, df: f64, loc: f64, scale: f64, size: usize, random_state: Option<u64>) -> PMFResult<Bound<'py, PyArray1<f64>>> {
    rvs(py, df, loc, scale, size, random_state)
}

/// # pdf
/// Computes the Probability Density Function (PDF) of the chi-squared distribution,
/// parameterized by degrees of freedom (`df`), location (`loc`), and scale (`scale`).
///
/// The chi-squared distribution is a continuous probability distribution with support on
/// `[loc, +∞)`. It is a special case of the gamma distribution with shape `df/2` and scale `2`,
/// and is defined for any real `df > 0`.
///
/// ## Mathematical Definition
/// For a chi-squared distribution with `df` degrees of freedom (k), location `loc`, and scale
/// `scale`, the PDF is:
///
/// ![chi2.pdf(x, df, loc, scale)](https://latex.codecogs.com/svg.image?f%28x%5Cmid%20k%2Cloc%2Cscale%29%3D%5Cfrac%7B1%7D%7Bscale%5C%2C2%5E%7Bk%2F2%7D%5CGamma%5C%21%5Cleft%28%5Cfrac%7Bk%7D%7B2%7D%5Cright%29%7D%5C%2Cz%5E%7B%5Cfrac%7Bk%7D%7B2%7D-1%7De%5E%7B-z%2F2%7D%2C%5Cquad%20z%3D%5Cfrac%7Bx-loc%7D%7Bscale%7D%5Cge%200)
///
/// ## Arguments
/// * `x` — Evaluation point of the PDF.
/// * `df` — Degrees of freedom (k) of the distribution.
/// * `loc` — Location parameter of the distribution (default: 0).
/// * `scale` — Scale parameter of the distribution (default: 1).
///
/// ## Returns
/// The value of the PDF at `x` for a chi-squared distribution with `df` degrees of freedom,
/// location `loc`, and scale `scale`. Returns `0` for `x < loc`. At the lower boundary `x = loc`
/// the density is `+∞` for `df < 2`, `0.5/scale` for `df = 2`, and `0` for `df > 2`.
///
/// ## Examples
/// ```
/// >>> from rustylab.stats import chi2
///
/// >>> chi2.pdf(1.0, 2)
/// 0.3032653298563167
///
/// >>> chi2.pdf(3.0, 4)
/// 0.16734762011132237
///
/// >>> chi2.pdf(5.0, 3, 1.0, 2.0)
/// 0.10377687435514855
/// ```
///
/// ## References
/// * [Chi-Squared Distribution](https://en.wikipedia.org/wiki/Chi-squared_distribution)
/// * [Incomplete Gamma Function](https://en.wikipedia.org/wiki/Incomplete_gamma_function)
#[pyfunction(name = "pdf")]
#[pyo3(signature = (x, df, loc = 0.0, scale = 1.0))]
pub fn pdf_py(x: f64, df: f64, loc: f64, scale: f64) -> PMFResult<f64> {
    pdf(x, df, loc, scale)
}

/// # cdf
/// Computes the Cumulative Distribution Function (CDF) of the chi-squared distribution,
/// parameterized by degrees of freedom (`df`), location (`loc`), and scale (`scale`).
///
/// The CDF gives the probability that a random variable drawn from the distribution is less
/// than or equal to a value `x`. It is expressed through the regularized lower incomplete
/// gamma function.
///
/// ## Mathematical Definition
/// For a chi-squared distribution with `df` degrees of freedom (k), location `loc`, and scale
/// `scale`, the CDF is:
///
/// ![chi2.cdf(x, df, loc, scale)](https://latex.codecogs.com/svg.image?F(x%5Cmid%20k,loc,scale)=%5Cfrac%7B%5Cint_0%5E%7Bz/2%7Dt%5E%7B%5Cfrac%7Bk%7D%7B2%7D-1%7De%5E%7B-t%7D%5C,dt%7D%7B%5CGamma%5C!%5Cleft(%5Cfrac%7Bk%7D%7B2%7D%5Cright)%7D,%5Cquad%20z=%5Cfrac%7Bx-loc%7D%7Bscale%7D)
///
/// ## Arguments
/// * `x` — Evaluation point of the CDF.
/// * `df` — Degrees of freedom (k) of the distribution.
/// * `loc` — Location parameter of the distribution (default: 0).
/// * `scale` — Scale parameter of the distribution (default: 1).
///
/// ## Returns
/// The value of the CDF at `x` for a chi-squared distribution with `df` degrees of freedom,
/// location `loc`, and scale `scale`. Returns `0` for `x ≤ loc`.
///
/// ## Examples
/// ```
/// >>> from rustylab.stats import chi2
///
/// >>> chi2.cdf(2.0, 2)
/// 0.6321205588285577
///
/// >>> chi2.cdf(3.0, 4)
/// 0.4421745996289254
///
/// >>> chi2.cdf(5.0, 3, 1.0, 2.0)
/// 0.4275932955291196
/// ```
///
/// ## References
/// * [Chi-Squared Distribution](https://en.wikipedia.org/wiki/Chi-squared_distribution)
/// * [Incomplete Gamma Function](https://en.wikipedia.org/wiki/Incomplete_gamma_function)
#[pyfunction(name = "cdf")]
#[pyo3(signature = (x, df, loc = 0.0, scale = 1.0))]
pub fn cdf_py(x: f64, df: f64, loc: f64, scale: f64) -> PMFResult<f64> {
    cdf(x, df, loc, scale)
}

/// # sf
/// Computes the Survival Function (SF) of the chi-squared distribution,
/// parameterized by degrees of freedom (`df`), location (`loc`), and scale (`scale`).
///
/// The Survival Function gives the probability that a random variable drawn from the
/// distribution is **greater than** a value `x`. It is the complement of the CDF and is
/// expressed through the regularized upper incomplete gamma function.
///
/// ## Mathematical Definition
/// For a chi-squared distribution with `df` degrees of freedom (k), location `loc`, and scale
/// `scale`, the SF is:
///
/// ![chi2.sf(x, df, loc, scale)](https://latex.codecogs.com/svg.image?S(x%5Cmid%20k,loc,scale)=1-F(x%5Cmid%20k,loc,scale)=%5Cfrac%7B%5Cint_%7Bz/2%7D%5E%7B%5Cinfty%7Dt%5E%7B%5Cfrac%7Bk%7D%7B2%7D-1%7De%5E%7B-t%7D%5C,dt%7D%7B%5CGamma%5C!%5Cleft(%5Cfrac%7Bk%7D%7B2%7D%5Cright)%7D,%5Cquad%20z=%5Cfrac%7Bx-loc%7D%7Bscale%7D)
///
/// ## Arguments
/// * `x` — Evaluation point of the SF.
/// * `df` — Degrees of freedom (k) of the distribution.
/// * `loc` — Location parameter of the distribution (default: 0).
/// * `scale` — Scale parameter of the distribution (default: 1).
///
/// ## Returns
/// The value of the SF at `x` for a chi-squared distribution with `df` degrees of freedom,
/// location `loc`, and scale `scale`. Returns `1` for `x ≤ loc`.
///
/// ## Examples
/// ```
/// >>> from rustylab.stats import chi2
///
/// >>> chi2.sf(2.0, 2)
/// 0.36787944117144245
///
/// >>> chi2.sf(3.0, 4)
/// 0.5578254003710745
///
/// >>> chi2.sf(5.0, 3, 1.0, 2.0)
/// 0.5724067044708795
/// ```
///
/// ## References
/// * [Chi-Squared Distribution](https://en.wikipedia.org/wiki/Chi-squared_distribution)
/// * [Survival Function](https://en.wikipedia.org/wiki/Survival_function)
/// * [Incomplete Gamma Function](https://en.wikipedia.org/wiki/Incomplete_gamma_function)
#[pyfunction(name = "sf")]
#[pyo3(signature = (x, df, loc = 0.0, scale = 1.0))]
pub fn sf_py(x: f64, df: f64, loc: f64, scale: f64) -> PMFResult<f64> {
    sf(x, df, loc, scale)
}

/// # ppf
/// Computes the Percent-Point Function (PPF), i.e. the inverse of the CDF (quantile function),
/// of the chi-squared distribution, parameterized by degrees of freedom (`df`), location
/// (`loc`), and scale (`scale`).
///
/// The PPF returns the value `x` such that the probability of the distribution being less than
/// or equal to `x` equals `q`. It is obtained by inverting the regularized lower incomplete
/// gamma function with respect to its second argument.
///
/// ## Mathematical Definition
/// For a chi-squared distribution with `df` degrees of freedom (k), location `loc`, and scale
/// `scale`, the PPF is:
///
/// ![chi2.ppf(q, df, loc, scale)](https://latex.codecogs.com/svg.image?x=F%5E%7B-1%7D(q%5Cmid%20k,loc,scale)=loc+2%5C,scale%5C,P%5E%7B-1%7D%5C!%5Cleft(%5Cfrac%7Bk%7D%7B2%7D,q%5Cright))
///
/// Where `P⁻¹` is the inverse of the regularized lower incomplete gamma function.
///
/// ## Arguments
/// * `q` — Lower-tail probability at which to evaluate the quantile, within `[0; 1]`.
/// * `df` — Degrees of freedom (k) of the distribution.
/// * `loc` — Location parameter of the distribution (default: 0).
/// * `scale` — Scale parameter of the distribution (default: 1).
///
/// ## Returns
/// The quantile `x` for a chi-squared distribution with `df` degrees of freedom, location `loc`,
/// and scale `scale`. Returns `loc` (the lower boundary of the support) for `q = 0` and `+∞`
/// for `q = 1`.
///
/// ## Examples
/// ```
/// >>> from rustylab.stats import chi2
///
/// >>> chi2.ppf(0.5, 2)
/// 1.3862943611198906
///
/// >>> chi2.ppf(0.95, 4)
/// 9.487729036781156
///
/// >>> chi2.ppf(0.5, 3, 1.0, 2.0)
/// 5.7319477687506835
/// ```
///
/// ## References
/// * [Chi-Squared Distribution](https://en.wikipedia.org/wiki/Chi-squared_distribution)
/// * [Incomplete Gamma Function](https://en.wikipedia.org/wiki/Incomplete_gamma_function)
/// * [Quantile Function](https://en.wikipedia.org/wiki/Quantile_function)
#[pyfunction(name = "ppf")]
#[pyo3(signature = (q, df, loc = 0.0, scale = 1.0))]
pub fn ppf_py(q: f64, df: f64, loc: f64, scale: f64) -> PMFResult<f64> {
    ppf(q, df, loc, scale)
}

/// # isf
/// Computes the Inverse Survival Function (ISF) of the chi-squared distribution, parameterized
/// by degrees of freedom (`df`), location (`loc`), and scale (`scale`).
///
/// The ISF returns the value `x` such that the probability of the distribution being **greater
/// than** `x` equals `q`; it is the inverse of the survival function and the quantile of the
/// upper tail. It is obtained by inverting the regularized upper incomplete gamma function with
/// respect to its second argument.
///
/// Unlike `ppf(1 − q)`, the ISF accepts the upper-tail probability `q` directly, so the
/// complement `1 − q` is never formed. Deep upper-tail quantiles (small `q`, e.g. critical
/// values for very small p-values) therefore retain full relative precision.
///
/// ## Mathematical Definition
/// For a chi-squared distribution with `df` degrees of freedom (k), location `loc`, and scale
/// `scale`, the ISF is:
///
/// ![chi2.isf(q, df, loc, scale)](https://latex.codecogs.com/svg.image?x=S%5E%7B-1%7D(q%5Cmid%20k,loc,scale)=loc+2%5C,scale%5C,Q%5E%7B-1%7D%5C!%5Cleft(%5Cfrac%7Bk%7D%7B2%7D,q%5Cright))
///
/// Where `Q⁻¹` is the inverse of the regularized upper incomplete gamma function.
///
/// ## Arguments
/// * `q` — Upper-tail probability at which to evaluate the quantile, within `[0; 1]`.
/// * `df` — Degrees of freedom (k) of the distribution.
/// * `loc` — Location parameter of the distribution (default: 0).
/// * `scale` — Scale parameter of the distribution (default: 1).
///
/// ## Returns
/// The upper-tail quantile `x` for a chi-squared distribution with `df` degrees of freedom,
/// location `loc`, and scale `scale`. Returns `loc` (the lower boundary of the support) for
/// `q = 1` and `+∞` for `q = 0`.
///
/// ## Examples
/// ```
/// >>> from rustylab.stats import chi2
///
/// >>> chi2.isf(0.05, 4)
/// 9.487729036781158
///
/// >>> chi2.isf(1e-12, 3)
/// 58.91975568320215
///
/// >>> chi2.isf(0.5, 3, 1.0, 2.0)
/// 5.731947768750683
/// ```
///
/// ## References
/// * [Chi-Squared Distribution](https://en.wikipedia.org/wiki/Chi-squared_distribution)
/// * [Survival Function](https://en.wikipedia.org/wiki/Survival_function)
/// * [Incomplete Gamma Function](https://en.wikipedia.org/wiki/Incomplete_gamma_function)
#[pyfunction(name = "isf")]
#[pyo3(signature = (q, df, loc = 0.0, scale = 1.0))]
pub fn isf_py(q: f64, df: f64, loc: f64, scale: f64) -> PMFResult<f64> {
    isf(q, df, loc, scale)
}

//-----------------------------------------------------------------------------#
// ---- REGISTER FUNCTION(S)
//-----------------------------------------------------------------------------#
pub fn register_py(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(rvs_py, m)?)?;
    m.add_function(wrap_pyfunction!(pdf_py, m)?)?;
    m.add_function(wrap_pyfunction!(cdf_py, m)?)?;
    m.add_function(wrap_pyfunction!(sf_py, m)?)?;
    m.add_function(wrap_pyfunction!(ppf_py, m)?)?;
    m.add_function(wrap_pyfunction!(isf_py, m)?)?;
    // m.add_function(wrap_pyfunction!(median_py, m)?)?;
    // m.add_function(wrap_pyfunction!(mean_py, m)?)?;
    // m.add_function(wrap_pyfunction!(var_py, m)?)?;
    // m.add_function(wrap_pyfunction!(std_py, m)?)?;
    // m.add_function(wrap_pyfunction!(interval_py, m)?)?;
    Ok(())
}
