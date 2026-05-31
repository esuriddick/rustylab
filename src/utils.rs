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
