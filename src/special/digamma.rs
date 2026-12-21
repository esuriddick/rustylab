// The coefficients keep every digit of their published sources, so they can
// be checked against them; the compiler rounds them.
#![allow(clippy::excessive_precision)]

//-----------------------------------------------------------------------------#
// ---- CRATES (PYTHON)
//-----------------------------------------------------------------------------#
use pyo3::prelude::*;
use pyo3_polars::derive::polars_expr;
use crate::pyerr::{PMFError, PMFResult};
use crate::utils::{Arg, broadcast1, broadcast1_series};

//-----------------------------------------------------------------------------#
// ---- CRATES (RUST)
//-----------------------------------------------------------------------------#
use polars::prelude::*;
use crate::constants::EULER_MASCHERONI;

//-----------------------------------------------------------------------------#
// ---- DIGAMMA FUNCTION
//-----------------------------------------------------------------------------#

// RUST
//-----------------------------------------------------------------------------#
// Everything in this section down to `digamma_engine` is derived from:
//
//  * Cephes Math Library Release 2.8, psi.c. Copyright 1984, 1987, 1992, 2000 by
//    Stephen L. Moshier. Incorporated by permission of the author under the 3-clause
//    BSD license (https://lists.debian.org/debian-legal/2004/12/msg00295.html), via
//    SciPy's C++ translation in xsf (include/xsf/cephes/psi.h), BSD-3-Clause.
//
//  * Boost.Math digamma_imp_1_2, the rational approximation on [1, 2].
//    (C) Copyright John Maddock 2006. Use, modification and distribution are subject
//    to the Boost Software License, Version 1.0.
//    (See https://www.boost.org/LICENSE_1_0.txt)

// Horner evaluation of coef[0] + coef[1]*x + coef[2]*x^2 + ... (ascending powers).
fn poly_ascending(coef: &[f64], x: f64) -> f64 {
    let mut ans: f64 = coef[coef.len() - 1];
    for &c in coef[..coef.len() - 1].iter().rev() {
        ans = ans * x + c;
    }
    ans
}

// psi(x) on [1, 2], in the form (x - root) * (Y + R(x - 1)): root is the positive
// zero of psi split into three parts so that (x - root) is exact to well below
// eps^2, Y is a constant and R is a minimax rational optimised for low absolute
// error against Y. Maximum deviation of the approximation: 2.452e-17.
fn digamma_1_2(x: f64) -> f64 {
    // Boost declares Y as a `float`; this literal is that float's exact value.
    const Y: f64 = 0.99558162689208984;
    const ROOT1: f64 = 1569415565.0 / 1073741824.0;
    const ROOT2: f64 = (381566830.0 / 1073741824.0) / 1073741824.0;
    const ROOT3: f64 = 0.9016312093258695918615325266959189453125e-19;
    const P: [f64; 6] = [
        0.25479851061131551,
        -0.32555031186804491,
        -0.65031853770896507,
        -0.28919126444774784,
        -0.045251321448739056,
        -0.0020713321167745952,
    ];
    const Q: [f64; 7] = [
        1.0,
        2.0767117023730469,
        1.4606242909763515,
        0.43593529692665969,
        0.054151797245674225,
        0.0021284987017821144,
        -0.55789841321675513e-6,
    ];
    let g: f64 = ((x - ROOT1) - ROOT2) - ROOT3;
    let t: f64 = x - 1.0;
    let r: f64 = poly_ascending(&P, t) / poly_ascending(&Q, t);
    g * Y + g * r
}

// psi(x) ~ ln(x) - 1/(2x) - sum_{k>=1} B_2k / (2k x^2k), for x >= 10. The
// coefficients are B_2k/(2k): 1/12, -1/120, 1/252, -1/240, 1/132, -691/32760, 1/12.
// Past 1e17 the whole tail is below 1e-34 relative and is skipped.
fn digamma_asymptotic(x: f64) -> f64 {
    const A: [f64; 7] = [
        8.33333333333333333333e-2,
        -8.33333333333333333333e-3,
        3.96825396825396825397e-3,
        -4.16666666666666666667e-3,
        7.57575757575757575758e-3,
        -2.10927960927960927961e-2,
        8.33333333333333333333e-2,
    ];
    let tail: f64 = if x < 1.0e17 {
        let z: f64 = 1.0 / (x * x);
        z * poly_ascending(&A, z)
    } else {
        0.0
    };
    x.ln() - 0.5 / x - tail
}

// psi(x) for x > 0, structured exactly as cephes' `psi`: integers up to 10 by
// the harmonic sum, x < 1 lifted by one recurrence step, 2 < x < 10 lowered
// into [1, 2] by recurrence, x >= 10 by the asymptotic series.
// `lbeta_dd` and `apser` call this directly and must pass x > 0: the engine does
// no validation, and returns a finite, wrong value at x = 0 instead of the pole.
pub fn digamma_engine(x: f64) -> f64 {
    let mut x: f64 = x;
    let mut y: f64 = 0.0;

    // Positive integers up to 10: psi(n) = H_{n-1} - gamma, no approximation at all.
    if x <= 10.0 && x == x.floor() {
        let n: i32 = x as i32;
        for i in 1..n {
            y += 1.0 / (i as f64);
        }
        return y - EULER_MASCHERONI;
    }

    // Recurrence psi(x + 1) = psi(x) + 1/x moves x into [1, 2].
    if x < 1.0 {
        y -= 1.0 / x;
        x += 1.0;
    } else if x < 10.0 {
        while x > 2.0 {
            x -= 1.0;
            y += 1.0 / x;
        }
    }

    if 1.0 <= x && x <= 2.0 {
        return y + digamma_1_2(x);
    }

    // x >= 10 (or NaN, which falls through every comparison above).
    y + digamma_asymptotic(x)
}

pub fn digamma(x: f64) -> PMFResult<f64> {
    // Input(s)
    if x < 0.0 {
        return Err(PMFError::value("Parameter 'x' must be >= 0.0."));
    }
    if x.is_nan() {
        return Ok(f64::NAN)
    }
    if x == 0.0 {
        // Answers -inf at +0 and +inf at -0; the sign is the only thing that
        // distinguishes the two sides of the pole.
        return Ok(if x.is_sign_negative() { f64::INFINITY } else { f64::NEG_INFINITY })
    }
    if x.is_infinite() {
        return Ok(f64::INFINITY)
    }

    // Engine
    let result: f64 = digamma_engine(x);

    // Output
    return Ok(result);
}

// PYTHON
//-----------------------------------------------------------------------------#
/// # Digamma [digamma]
/// Computes the digamma function — the logarithmic derivative of the Gamma function — for
/// real-valued input `x >= 0`. The implementation follows Cephes' `psi`:
/// integers up to 10 by the harmonic sum, the recurrence psi(x + 1) = psi(x) + 1/x to move
/// `x` into `[1, 2]`, where a minimax rational approximation from Boost.Math is evaluated,
/// and the asymptotic Bernoulli series for `x >= 10`.
/// 
/// ## Mathematical Definition
/// The function `digamma(x)` is defined as:
///
// tex: \psi(x)=\frac{d}{dx}\ln\Gamma(x)=\frac{\Gamma'(x)}{\Gamma(x)}
/// ![digamma(x)](https://codeberg.org/esuriddick/rustylab/raw/branch/main/images/equations/e680db1f4ff574eb.svg)
///
/// ## Arguments
/// * `x` — Input value of type `f64`.
///
/// ## Returns
/// The value of the digamma function at `x` as a `f64`.
///
/// ## Examples
/// ```
/// >>> from rustylab import special as sp
/// 
/// >>> sp.digamma(0.5)
/// -1.9635100260214235
/// 
/// >>> sp.digamma(5)
/// 1.5061176684318003
/// 
/// >>> sp.digamma(20)
/// 2.970523992242149
/// ```
///
/// ## References
/// * [Digamma Function](https://en.wikipedia.org/wiki/Digamma_function)
/// * [Gamma Function](https://en.wikipedia.org/wiki/Gamma_function)
/// * [Handbook of Mathematical Functions](https://personal.math.ubc.ca/~cbm/aands)
/// * [Cephes - Implementation](https://www.netlib.org/cephes/)
/// * [Cephes - License](https://opensource.org/license/BSD-3-Clause)
/// * [SciPy xsf - Implementation](https://github.com/scipy/xsf/blob/main/include/xsf/cephes/psi.h)
/// * [SciPy xsf - License](https://opensource.org/license/BSD-3-Clause)
/// * [Boost.Math - Implementation](https://www.boost.org/doc/libs/release/libs/math/doc/html/math_toolkit/sf_gamma/digamma.html)
/// * [Boost.Math - License](https://opensource.org/license/bsl-1-0)
#[pyfunction(name = "digamma")]
pub fn digamma_py(py: Python<'_>, x: Arg<f64>) -> PyResult<Py<PyAny>> {
    broadcast1(py, x, digamma)
}

//-----------------------------------------------------------------------------#
// ---- POLARS EXPRESSION PLUGIN
//-----------------------------------------------------------------------------#
#[polars_expr(output_type = Float64)]
fn special_digamma_expr(inputs: &[Series]) -> PolarsResult<Series> {
    broadcast1_series(inputs[0].name().as_str(), &inputs[0], digamma)
}
