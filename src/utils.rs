//-----------------------------------------------------------------------------#
// ---- COMPENSATED HORNER SCHEME
//-----------------------------------------------------------------------------#
pub fn chs_two_sum(a: f64, b: f64) -> (f64, f64) {
    let s: f64 = a + b;
    let err: f64 = (a - (s - b)) + (b - (s - a));
    (s, err)
}

pub fn chs_two_prod(a: f64, b: f64) -> (f64, f64) {
    let p: f64 = a * b;
    let err: f64 = f64::mul_add(a, b, -p); // Exact residual via FMA
    (p, err)
}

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
