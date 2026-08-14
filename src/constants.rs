/// Chunk size for rayon in rvs functions of `stats`
/// **Part of the seeding contract, not a tuning knob.** Each chunk seeds its own RNG
/// stream from its chunk index (`splitmix64(base_seed + chunk_idx)`), so changing this
/// value changes every number `rvs` returns for a given `random_state`. It must stay
/// fixed, and it must not be derived from the thread count, or seeded draws would stop
/// being reproducible across machines.
pub const CHUNK_SIZE: usize = 2048;

/// Rows per morsel requested from `LazyFrame.collect_batches` in `misc::fsum`.
pub const FSUM_BATCH_ROWS: usize = 1 << 20;

/// ln(2) as a double-double pair: LN_2_HI is the nearest f64, LN_2_LO the remainder,
/// so LN_2_HI + LN_2_LO carries ln(2) to ~106 bits.
pub const LN_2_HI: f64 = 0.6931471805599453;
pub const LN_2_LO: f64 = 2.3190468138462996e-17;

/// The low limb of ln(2π): LN_2PI + LN_2PI_LO carries ln(2π) to ~106 bits, matching
/// the LN_2_HI / LN_2_LO convention above.
pub const LN_2PI_LO: f64 = -7.756588316134483e-17;

/// Odd reciprocals 1/(2k+1) of the atanh series, as double-double pairs. Only the leading
/// terms need the second word: term k carries a factor r^(2k) ≤ 0.0295^k, so from k = 6 the
/// f64 coefficient is already below the double-double floor.
pub const ATANH_COEFF: [(f64, f64); 6] = [
    (1.0,                 0.0),                      // 1/1
    (0.3333333333333333,  1.850371707708594e-17),    // 1/3
    (0.2,                -1.1102230246251566e-17),   // 1/5
    (0.14285714285714285, 7.93016446160826e-18),     // 1/7
    (0.1111111111111111,  6.1679056923619804e-18),   // 1/9
    (0.09090909090909091, -2.523234146875356e-18),   // 1/11
];

/// Number of atanh series terms: |r| ≤ 0.1716, so r² ≤ 0.0295 and 0.0295^20 ≈ 1e-31.
pub const ATANH_TERMS: usize = 20;

/// Caculated in WolframAlpha [2^63]
pub const  POW2_63: f64 = 9_223_372_036_854_775_808.0;

/// Calculated in WolframAlpha [ln(2^-1074)]
pub const LN_MIN_SUBNORMAL: f64 = -744.4400719213812623141072984460816341130871443029141429256103301;

/// Calculated in WolframAlpha [ln(pi)]
pub const LN_PI: f64 = 1.1447298858494001741434273513530587116472948129153115715136230714;

/// Calculated in WolframAlpha [2 * pi]
#[allow(dead_code)]
pub const TWO_PI: f64 = 6.2831853071795864769252867665590057683943387987502116419498891846;

/// Calculated in WolframAlpha [ln(2pi)]
pub const LN_2PI: f64 = 1.8378770664093454835606594728112352797227949472755668256343030809;

/// Calculated in WolframAlpha [2 / sqrt(pi)]
pub const TWO_OVER_SQRT_PI: f64 = 1.1283791670955125738961589031215451716881012586579977136881714434;

/// Calculated in WolframAlpha [ln(2 / sqrt(pi))]
pub const LN_TWO_OVER_SQRT_PI: f64 = 0.1207822376352452223455184457816472122518527279025994683638684737;

/// Calculated in WolframAlpha [2 * sqrt(e / pi)]
pub const TWO_SQRT_E_OVER_PI: f64 = 1.8603827342052657173362492472666631120594218414085774528900012979;

/// Calculated in WolframAlpha [ln(2 * sqrt(e / pi))]
pub const LN_2_SQRT_E_OVER_PI: f64 = 0.6207822376352452223455184457816472122518527279025994683638684737;

/// Calculated in WolframAlpha [sqrt(pi)]
pub const SQRT_PI: f64 = 1.7724538509055160272981674833411451827975494561223871282138077898;

/// Calculated in WolframAlpha [ln(sqrt(2*pi))]
pub const LN_SQRT_2PI: f64 = 0.9189385332046727417803297364056176398613974736377834128171515404;

/// Calculated in WolframAlpha [pi / 4]
pub const PIOV4: f64 = 0.7853981633974483096156608458198757210492923498437764552437361480;

// Calculated in WolframAlpha [1 / sqrt(2*pi)]
pub const ONE_OVER_SQRT_2PI: f64 = 0.3989422804014326779399460599343818684758586311649346576659258296;

// Calculated in WolframAlpha [1 / sqrt(pi)]
pub const ONE_OVER_SQRT_PI: f64 = 0.5641895835477562869480794515607725858440506293289988568440857217;

/// Calculated in WolframAlpha [2^(-3/2)]
pub const TWO_POWER_MINUS_3_OVER_TWO: f64 = 0.3535533905932737622004221810524245196424179688442370182941699344;

/// Calculated in WolframAlpha [1 / sqrt(2)]
pub const ONE_OVER_SQRT_2: f64 = 0.7071067811865475244008443621048490392848359376884740365883398689;

/// Euler–Mascheroni constant γ
pub const EULER_MASCHERONI: f64 = 0.57721566490153286061;
