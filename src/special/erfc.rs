//-----------------------------------------------------------------------------#
// ---- CRATES (PYTHON)
//-----------------------------------------------------------------------------#
use pyo3::prelude::*;
use crate::pyerr::PMFResult;

//-----------------------------------------------------------------------------#
// ---- CRATES (RUST)
//-----------------------------------------------------------------------------#
use std::f64::NAN;
use crate::constants::SQRT_PI;

//-----------------------------------------------------------------------------#
// ---- ERROR FUNCTIONS
//-----------------------------------------------------------------------------#

// RUST
//-----------------------------------------------------------------------------#
pub fn erfc(x: f64) -> PMFResult<f64> {
    // Input(s)
    if !(x.is_finite()) {
        return Ok(NAN)
    }


    // Coefficients from W. J. Cody, "Rational Chebyshev Approximations for the Error Function"
    // Region 1 coefficients (|x| <= 0.46875)
    const A: [f64; 5] = [
        3.161_123_743_870_565_60e00,
        1.138_641_541_510_501_56e02,
        3.774_852_376_853_020_21e02,
        3.209_377_589_138_469_47e03,
        1.857_777_061_846_031_53e-1,
    ];
    const B: [f64; 4] = [
        2.360_129_095_234_412_09e01,
        2.440_246_379_344_441_73e02,
        1.282_616_526_077_372_28e03,
        2.844_236_833_439_170_62e03,
    ];

    // Region 2 coefficients (0.46875 < |x| <= 4.0)
    const C: [f64; 9] = [
        5.641_884_969_886_700_89e-1,
        8.883_149_794_388_375_94e00,
        6.611_919_063_714_162_95e01,
        2.986_351_381_974_001_31e02,
        8.819_522_212_417_690_90e02,
        1.712_047_612_634_070_58e03,
        2.051_078_377_826_071_47e03,
        1.230_339_354_797_997_25e03,
        2.153_115_354_744_038_46e-8,
    ];
    const D: [f64; 8] = [
        1.574_492_611_070_983_47e01,
        1.176_939_508_913_124_99e02,
        5.371_811_018_620_098_58e02,
        1.621_389_574_566_690_19e03,
        3.290_799_235_733_459_63e03,
        4.362_619_090_143_247_16e03,
        3.439_367_674_143_721_64e03,
        1.230_339_354_803_749_42e03,
    ];

    // Region 3 coefficients (|x| > 4.0)
    const P: [f64; 6] = [
        3.053_266_349_612_323_44e-1,
        3.603_448_999_498_044_39e-1,
        1.257_817_261_112_292_46e-1,
        1.608_378_514_874_227_66e-2,
        6.587_491_615_298_378_03e-4,
        0.0, // last term often unused in Horner form; kept for clarity
    ];
    const Q: [f64; 5] = [
        2.568_520_192_289_822_42e00,
        1.872_952_849_923_460_47e00,
        5.279_051_029_514_284_12e-1,
        6.051_834_131_244_131_91e-2,
        2.335_204_976_268_691_85e-3,
    ];

    let y = x.abs();

    // Region 1: |x| <= 0.46875
    if y <= 0.468_75 {
        if y == 0.0 {
            return Ok(1.0);
        }

        let y2: f64 = y * y;

        // Horner evaluation for numerator and denominator
        let mut xnum: f64 = A[4] * y2;
        let mut xden: f64 = y2;

        xnum = (xnum + A[0]) * y2;
        xden = (xden + B[0]) * y2;

        xnum = (xnum + A[1]) * y2;
        xden = (xden + B[1]) * y2;

        xnum = (xnum + A[2]) * y2;
        xden = (xden + B[2]) * y2;

        let xnum: f64 = xnum + A[3];
        let xden: f64 = xden + B[3];

        let result: f64 = y * xnum / xden;

        // erfc(x) = 1 - erf(x); in this region Cody computes erfc directly:
        // erfc(x) = 1 - result for x > 0, 1 + result for x < 0
        if x < 0.0 {
            return Ok(1.0 + result)
        } else {
            return Ok(1.0 - result)
        }
    }

    // Region 2: 0.46875 < |x| <= 4.0
    else if y <= 4.0 {
        let mut xnum: f64 = C[8] * y;
        let mut xden: f64 = y;

        xnum = (xnum + C[0]) * y;
        xden = (xden + D[0]) * y;

        xnum = (xnum + C[1]) * y;
        xden = (xden + D[1]) * y;

        xnum = (xnum + C[2]) * y;
        xden = (xden + D[2]) * y;

        xnum = (xnum + C[3]) * y;
        xden = (xden + D[3]) * y;

        xnum = (xnum + C[4]) * y;
        xden = (xden + D[4]) * y;

        xnum = (xnum + C[5]) * y;
        xden = (xden + D[5]) * y;

        xnum = (xnum + C[6]) * y;
        xden = (xden + D[6]) * y;

        let xnum: f64 = xnum + C[7];
        let xden: f64 = xden + D[7];

        let result: f64 = (-y * y).exp() * xnum / xden;

        if x < 0.0 {
            return Ok(2.0 - result)
        } else {
            return Ok(result)
        }
    }
    
    // Region 3: |x| > 4.0
    else {
        let y2: f64 = 1.0 / (y * y);

        let mut xnum: f64 = P[5] * y2;
        let mut xden: f64 = y2;

        xnum = (xnum + P[0]) * y2;
        xden = (xden + Q[0]) * y2;

        xnum = (xnum + P[1]) * y2;
        xden = (xden + Q[1]) * y2;

        xnum = (xnum + P[2]) * y2;
        xden = (xden + Q[2]) * y2;

        xnum = (xnum + P[3]) * y2;
        xden = (xden + Q[3]) * y2;

        let xnum: f64 = xnum + P[4];
        let xden: f64 = xden + Q[4];

        let mut result: f64 = y2 * xnum / xden;
        result = (1.0 / (SQRT_PI * y) - result) * (-y * y).exp();

        if x < 0.0 {
            return Ok(2.0 - result)
        } else {
            return Ok(result)
        }
    }
}

// PYTHON
//-----------------------------------------------------------------------------#
/// # erfc
/// Computes the complementary Error function.
///
/// ## Mathematical Definition
/// The function `erfc(x)` is defined as:
/// 
/// ![erfc(x)](https://latex.codecogs.com/svg.image?\text{erfc}(x)=1-\text{erf}(x)=\frac{2}{\sqrt{\pi}}\int_{x}^{\infty}e^{-t^2}\,dt)
///
/// ## Arguments
/// * `x` - Input value of type `f64`.
/// 
/// ## Returns
/// The value of the complementary Error function given the parameter `x` as an `f64`.
///
/// ## Examples
/// ```
/// from rustylab import special as sp
/// 
/// sp.erfc(1)
/// 0.15729920705028516
/// 
/// sp.erfc(-1)
/// 1.8427007929497148
/// 
/// sp.erfc(3)
/// 2.2090496998585438e-05
/// ```
/// 
/// ## References
/// * [Error Function](https://en.wikipedia.org/wiki/Error_function)
/// * [Rational Chebyshev Approximations for the Error Function](https://www.ams.org/journals/mcom/1969-23-107/S0025-5718-1969-0247736-4/S0025-5718-1969-0247736-4.pdf)
#[pyfunction(name = "erfc")]
pub fn erfc_py(x: f64) -> PMFResult<f64> {
    erfc(x)
}