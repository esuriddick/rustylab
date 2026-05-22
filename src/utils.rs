//-----------------------------------------------------------------------------#
// ---- ROUNDING TO DECIMALS
//-----------------------------------------------------------------------------#
pub fn smart_round(x: f64) -> f64 {
    let k: i32 = 14;

    // Step 01: If the integer part has more than 1 digit → skip
    if x.abs().floor() >= 10.0 {
        return x;
    }

    // Step 02: If the number is too small, rounding would zero it out → skip
    if x.abs() < 10f64.powi(-k) {
        return x;
    }

    // Step 03: Round to k decimals
    let factor: f64 = 10_f64.powi(k);
    let rounded: f64 = (x * factor).round() / factor;

    // Step 04: Count meaningful decimals in the rounded value
    let s: String = format!("{:.1$}", rounded, k as usize);
    let meaningful: usize = if let Some(pos) = s.find('.') {
        let frac: &str = &s[pos + 1..];
        frac.trim_end_matches('0').len()
    } else {
        0
    };

    // Step 05: If meaningful decimals < k - 2 (to avoid to consider useful when the 14th decimal is a zero)
    // rounding helped → use rounded; otherwise → keep original
    if meaningful < (k - 2) as usize {
        rounded
    } else {
        x
    }
}

//-----------------------------------------------------------------------------#
// ---- ERROR-FREE TRANSFORMATION FUNCTIONS
//-----------------------------------------------------------------------------#
pub fn two_sum(a: f64, b: f64) -> (f64, f64) {
    let s: f64 = a + b;
    let err: f64 = (a - (s - b)) + (b - (s - a));
    (s, err)
}

pub fn two_prod(a: f64, b: f64) -> (f64, f64) {
    let p: f64 = a * b;
    let err: f64 = f64::mul_add(a, b, -p);
    (p, err)
}

//-----------------------------------------------------------------------------#
// ---- SEED DERIVATION HASH FUNCTIONS
//-----------------------------------------------------------------------------#
pub fn splitmix64(mut x: u64) -> u64 {
    // Stage 1: Weyl sequence — spreads sequential inputs across u64 space
    // Constant is floor(2^64 / φ), where φ is the golden ratio
    x = x.wrapping_add(0x9e3779b97f4a7c15);

    // Stage 2 & 3: xorshift-multiply rounds — full avalanche mixing
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d049bb133111eb);
    x ^ (x >> 31)
}
