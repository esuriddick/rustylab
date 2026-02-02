/// Calculated in WolframAlpha [ln(pi)]
#[allow(dead_code)]
pub const LN_PI: f64 = 1.1447298858494001741434273513530587116472948129153115715136230714;

/// Calculated in WolframAlpha [ln(2pi)]
#[allow(dead_code)]
pub const LN_2PI: f64 = 1.8378770664093454835606594728112352797227949472755668256343030809;

/// Calculated in WolframAlpha [2 * sqrt(e / pi)]
#[allow(dead_code)]
pub const TWO_SQRT_E_OVER_PI: f64 = 1.8603827342052657173362492472666631120594218414085774528900012979;

/// Calculated in WolframAlpha [ln(2 * sqrt(e / pi))]
#[allow(dead_code)]
pub const LN_2_SQRT_E_OVER_PI: f64 = 0.6207822376352452223455184457816472122518527279025994683638684737;

/// Paper "An Analysis of the Lanczos Gamma Approximation", Glendon Ralph Pugh, 2004 p. 116 (Table 8.5: Sample coefficients)
#[allow(dead_code)]
pub const GAMMA_R: f64 = 10.900511;

/// Paper "An Analysis of the Lanczos Gamma Approximation", Glendon Ralph Pugh, 2004 p. 116 (Table 8.5: Sample coefficients)
#[allow(dead_code)]
pub const GAMMA_DK: &[f64] = &[
    2.48574089138753565546e-5,
    1.05142378581721974210,
    -3.45687097222016235469,
    4.51227709466894823700,
    -2.98285225323576655721,
    1.05639711577126713077,
    -1.95428773191645869583e-1,
    1.70970543404441224307e-2,
    -5.71926117404305781283e-4,
    4.63399473359905636708e-6,
    -2.71994908488607703910e-9,
];