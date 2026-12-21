// The coefficients keep every digit of their published sources, so they can
// be checked against them; the compiler rounds them.
#![allow(clippy::excessive_precision)]

//-----------------------------------------------------------------------------#
// ---- CRATES (PYTHON)
//-----------------------------------------------------------------------------#
use pyo3::prelude::*;
use pyo3_polars::derive::polars_expr;
use crate::pyerr::PMFResult;
use crate::utils::{Arg, broadcast1, broadcast1_series};

//-----------------------------------------------------------------------------#
// ---- CRATES (RUST)
//-----------------------------------------------------------------------------#
use polars::prelude::*;
use crate::constants::ONE_OVER_SQRT_PI;
use crate::utils::{two_sum, two_prod};

//-----------------------------------------------------------------------------#
// ---- COMPLEMENTARY ERROR FUNCTION
//-----------------------------------------------------------------------------#

// RUST
//-----------------------------------------------------------------------------#
fn neg_sqr_exp (y: f64) -> f64 {
    let (h, l) = two_prod(y, y);
    let e: f64 = (-h).exp();
    (-e).mul_add(l, e)
}

pub fn erfc(x: f64) -> PMFResult<f64> {
    // Input(s)
    if x.is_nan() {
        return Ok(f64::NAN);
    }
    if x == f64::INFINITY {
      return Ok(0.0);
    }
    if x == f64::NEG_INFINITY {
      return Ok(2.0);
    }

    // Coefficients from W. J. Cody, "Rational Chebyshev Approximations for the Error Function"
    // Region 1 coefficients (|x| <= 0.46875)
    const A: [f64; 5] = [
        3.161_123_743_870_565_596_947e00, // n=4, j=3
        1.138_641_541_510_501_556_495e02, // n=4, j=2
        3.774_852_376_853_020_208_137e02, // n=4, j=1
        3.209_377_589_138_469_472_562e03, // n=4, j=0
        1.857_777_061_846_031_526_730e-1, // n=4, j=4
    ];
    const B: [f64; 5] = [
        2.360_129_095_234_412_093_499e01, // n=4, j=3
        2.440_246_379_344_441_733_056e02, // n=4, j=2
        1.282_616_526_077_372_275_645e03, // n=4, j=1
        2.844_236_833_439_170_622_273e03, // n=4, j=0
        1.000_000_000_000_000_000_000e00, // n=4, j=4
    ];

    // Region 2 coefficients (0.46875 < |x| <= 4.0)
    const C: [f64; 9] = [
        5.641_884_969_886_700_891_80e-1, // n=8, j=7
        8.883_149_794_388_375_941_18e00, // n=8, j=6
        6.611_919_063_714_162_947_75e01, // n=8, j=5
        2.986_351_381_974_001_311_32e02, // n=8, j=4
        8.819_522_212_417_690_904_11e02, // n=8, j=3
        1.712_047_612_634_070_583_14e03, // n=8, j=2
        2.051_078_377_826_071_465_32e03, // n=8, j=1
        1.230_339_354_797_997_252_72e03, // n=8, j=0
        2.153_115_354_744_038_463_43e-8  // n=8, j=8
    ];
    const D: [f64; 9] = [
        1.574_492_611_070_983_472_53e01, // n=8, j=7
        1.176_939_508_913_124_993_05e02, // n=8, j=6
        5.371_811_018_620_098_575_09e02, // n=8, j=5
        1.621_389_574_566_690_188_74e03, // n=8, j=4
        3.290_799_235_733_459_626_78e03, // n=8, j=3
        4.362_619_090_143_247_158_20e03, // n=8, j=2
        3.439_367_674_143_721_636_96e03, // n=8, j=1
        1.230_339_354_803_749_420_43e03, // n=8, j=0
        1.000_000_000_000_000_000_00e00, // n=8, j=8
    ];

    // Region 3 coefficients (|x| > 4.0)
    const P: [f64; 6] = [
        -6.587_491_615_298_378_031_57e-4, // n=5, j=0
        -1.608_378_514_874_227_662_78e-2, // n=5, j=1
        -1.257_817_261_112_292_462_04e-1, // n=5, j=2
        -3.603_448_999_498_044_394_29e-1, // n=5, j=3
        -3.053_266_349_612_323_440_35e-1, // n=5, j=4
        -1.631_538_713_730_209_784_98e-2, // n=5, j=5
    ];
    const Q: [f64; 6] = [
        2.335_204_976_268_691_854_43e-3, // n=5, j=0
        6.051_834_131_244_131_911_78e-2, // n=5, j=1
        5.279_051_029_514_284_122_48e-1, // n=5, j=2
        1.872_952_849_923_460_472_09e00, // n=5, j=3
        2.568_520_192_289_822_420_72e00, // n=5, j=4
        1.000_000_000_000_000_000_00e00, // n=5, j=5
    ];

    let y: f64 = x.abs();

    // Region 1: |x| <= 0.46875
    if y <= 0.468_75 {
        if y == 0.0 {
            return Ok(1.0);
        }

        let y2: f64 = y * y;

        // Compensated Horner Scheme
        let mut chs_s: f64 = A[4];
        let mut chs_c: f64 = 0.0;

        for &coeff in &[A[0], A[1], A[2], A[3]] {
            let (p, p_err) = two_prod(chs_s, y2);
            let (s, s_err) = two_sum(p, coeff);
            chs_s = s;
            let (c_prod, c_prod_err) = two_prod(chs_c, y2);
            let (c_sum, c_sum_err) = two_sum(c_prod, p_err + s_err);
            chs_c = c_sum + (c_prod_err + c_sum_err);
        }
        let xnum: f64 = chs_s + chs_c;

        // Compensated Horner Scheme
        let mut chs_s: f64 = B[4];
        let mut chs_c: f64 = 0.0;

        for &coeff in &[B[0], B[1], B[2], B[3]] {
            let (p, p_err) = two_prod(chs_s, y2);
            let (s, s_err) = two_sum(p, coeff);
            chs_s = s;
            let (c_prod, c_prod_err) = two_prod(chs_c, y2);
            let (c_sum, c_sum_err) = two_sum(c_prod, p_err + s_err);
            chs_c = c_sum + (c_prod_err + c_sum_err);
        }
        let xden: f64 = chs_s + chs_c;

        let result: f64 = y * xnum / xden;

        // erfc(x) = 1 - erf(x); in this region Cody computes erfc directly:
        // erfc(x) = 1 - result for x > 0, 1 + result for x < 0
        if x < 0.0 {
            return Ok(1.0 + result);
        } else {
            return Ok(1.0 - result);
        }
    }

    // Region 2: 0.46875 < |x| <= 4.0
    else if y <= 4.0 {

        // Compensated Horner Scheme
        let mut chs_s: f64 = C[8];
        let mut chs_c: f64 = 0.0;

        for &coeff in &[C[0], C[1], C[2], C[3], C[4], C[5], C[6], C[7]] {
            let (p, p_err) = two_prod(chs_s, y);
            let (s, s_err) = two_sum(p, coeff);
            chs_s = s;
            let (c_prod, c_prod_err) = two_prod(chs_c, y);
            let (c_sum, c_sum_err) = two_sum(c_prod, p_err + s_err);
            chs_c = c_sum + (c_prod_err + c_sum_err);
        }
        let xnum: f64 = chs_s + chs_c;

        // Compensated Horner Scheme
        let mut chs_s: f64 = D[8];
        let mut chs_c: f64 = 0.0;

        for &coeff in &[D[0], D[1], D[2], D[3], D[4], D[5], D[6], D[7]] {
            let (p, p_err) = two_prod(chs_s, y);
            let (s, s_err) = two_sum(p, coeff);
            chs_s = s;
            let (c_prod, c_prod_err) = two_prod(chs_c, y);
            let (c_sum, c_sum_err) = two_sum(c_prod, p_err + s_err);
            chs_c = c_sum + (c_prod_err + c_sum_err);
        }
        let xden: f64 = chs_s + chs_c;

        let result: f64 = neg_sqr_exp(y) * xnum / xden;

        if x < 0.0 {
            return Ok(2.0 - result);
        } else {
            return Ok(result);
        }
    }
    
    // Region 3: |x| > 4.0
    else {
        let t: f64 = 1.0 / (y * y);

        // Compensated Horner Scheme
        let mut chs_s: f64 = P[5];
        let mut chs_c: f64 = 0.0;

        for &coeff in &[P[4], P[3], P[2], P[1], P[0]] {
            let (p, p_err) = two_prod(chs_s, t);
            let (s, s_err) = two_sum(p, coeff);
            chs_s = s;
            let (c_prod, c_prod_err) = two_prod(chs_c, t);
            let (c_sum, c_sum_err) = two_sum(c_prod, p_err + s_err);
            chs_c = c_sum + (c_prod_err + c_sum_err);
        }
        let xnum: f64 = chs_s + chs_c;

        // Compensated Horner Scheme
        let mut chs_s: f64 = Q[5];
        let mut chs_c: f64 = 0.0;

        for &coeff in &[Q[4], Q[3], Q[2], Q[1], Q[0]] {
            let (p, p_err) = two_prod(chs_s, t);
            let (s, s_err) = two_sum(p, coeff);
            chs_s = s;
            let (c_prod, c_prod_err) = two_prod(chs_c, t);
            let (c_sum, c_sum_err) = two_sum(c_prod, p_err + s_err);
            chs_c = c_sum + (c_prod_err + c_sum_err);
        }
        let xden: f64 = chs_s + chs_c;

        let result: f64 = (neg_sqr_exp(y) / y) * t.mul_add(xnum / xden, ONE_OVER_SQRT_PI);

        if x < 0.0 {
            return Ok(2.0 - result);
        } else {
            return Ok(result);
        }
    }
}

// PYTHON
//-----------------------------------------------------------------------------#
/// # Complementary Error Function [erfc]
/// Computes the complementary Error function.
///
/// ## Mathematical Definition
/// The function `erfc(x)` is defined as:
/// 
// tex: \text{erfc}(x)=1-\text{erf}(x)=\frac{2}{\sqrt{\pi}}\int_{x}^{\infty}e^{-t^2}\,dt
/// ![erfc(x)](https://codeberg.org/esuriddick/rustylab/raw/branch/main/images/equations/3466620ba145282f.svg)
///
/// ## Arguments
/// * `x` — Input value of type `f64`.
/// 
/// ## Returns
/// The value of the complementary Error function given the parameter `x` as a `f64`.
///
/// ## Examples
/// ```
/// >>> from rustylab import special as sp
/// 
/// >>> sp.erfc(1)
/// 0.15729920705028516
/// 
/// >>> sp.erfc(-1)
/// 1.8427007929497148
/// 
/// >>> sp.erfc(3)
/// 2.2090496998585445e-05
/// ```
/// 
/// ## References
/// * [Error Function](https://en.wikipedia.org/wiki/Error_function)
/// * [Rational Chebyshev Approximations for the Error Function](https://www.ams.org/journals/mcom/1969-23-107/S0025-5718-1969-0247736-4/S0025-5718-1969-0247736-4.pdf)
/// * [Horner's method](https://en.wikipedia.org/wiki/Horner%27s_method)
/// * [Compensated Horner Scheme](https://doi.org/10.4230/DagSemProc.05391.3)
#[pyfunction(name = "erfc")]
pub fn erfc_py(py: Python<'_>, x: Arg<f64>) -> PyResult<Py<PyAny>> {
    broadcast1(py, x, erfc)
}

//-----------------------------------------------------------------------------#
// ---- POLARS EXPRESSION PLUGIN
//-----------------------------------------------------------------------------#
#[polars_expr(output_type = Float64)]
fn special_erfc_expr(inputs: &[Series]) -> PolarsResult<Series> {
    broadcast1_series(inputs[0].name().as_str(), &inputs[0], erfc)
}