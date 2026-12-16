//-----------------------------------------------------------------------------#
// ---- CRATES (RUST)
//-----------------------------------------------------------------------------#
use crate::integrate::rules::KronrodRule;

//-----------------------------------------------------------------------------#
// ---- ONE GAUSS-KRONROD PANEL
//-----------------------------------------------------------------------------#
// The unit every adaptive integrator in this module is built from: one
// application of a Gauss-Kronrod pair to one subinterval, with the error
// estimate of Piessens, de Doncker-Kapenga, Überhuber and Kahaner. The raw
// difference between the Kronrod and Gauss results overstates the error of
// the far more accurate Kronrod result, so it is scaled down by a power law
// against the integrand's spread, and floored by the rounding the sums can
// carry.

// RUST
//-----------------------------------------------------------------------------#
/// One panel's estimates. `resabs` approximates the integral of `|f|`, and
/// `resasc` that of `|f - mean(f)|`; the adaptive drivers use both to tell
/// genuine progress from rounding noise.
#[derive(Debug, Clone, Copy)]
pub struct Panel {
    pub result: f64,
    pub abserr: f64,
    pub resabs: f64,
    pub resasc: f64,
}

impl Panel {
    /// A panel over an interval of zero width.
    pub const ZERO: Panel = Panel { result: 0.0, abserr: 0.0, resabs: 0.0, resasc: 0.0 };
}

/// Scale the raw Kronrod-Gauss difference into an error estimate: by
/// `min(1, (200·err/resasc)^1.5)` against the integrand's spread, and never
/// below the `50·eps·resabs` rounding the sums themselves can carry.
pub fn scale_error(raw: f64, resabs: f64, resasc: f64) -> f64 {
    let mut err: f64 = raw;
    if resasc != 0.0 && err != 0.0 {
        err = resasc * (200.0 * err / resasc).powf(1.5).min(1.0);
    }
    if resabs > f64::MIN_POSITIVE / (50.0 * f64::EPSILON) {
        err = err.max(50.0 * f64::EPSILON * resabs);
    }
    err
}

/// `rule` applied to `f` over `[a, b]`. The nodes never include the ends, so
/// an integrand singular at an end can still be integrated.
pub fn kronrod<F>(rule: &KronrodRule, f: &mut F, a: f64, b: f64) -> Panel
where
    F: FnMut(f64) -> f64,
{
    let center: f64 = 0.5 * (a + b);
    let half: f64 = 0.5 * (b - a);
    let mut values: Vec<f64> = Vec::with_capacity(rule.nodes.len());
    for &t in &rule.nodes {
        values.push(f(center + half * t));
    }
    let (mut resk, mut resg, mut resabs): (f64, f64, f64) = (0.0, 0.0, 0.0);
    for ((fv, wk), wg) in values.iter().zip(&rule.wk).zip(&rule.wg) {
        resk += wk * fv;
        resg += wg * fv;
        resabs += wk * fv.abs();
    }
    let mean: f64 = 0.5 * resk;
    let resasc: f64 = values.iter().zip(&rule.wk).map(|(fv, wk): (&f64, &f64)| wk * (fv - mean).abs()).sum::<f64>();
    let scale: f64 = half.abs();
    let raw: f64 = ((resk - resg) * half).abs();
    let (resabs, resasc): (f64, f64) = (resabs * scale, resasc * scale);
    Panel { result: resk * half, abserr: scale_error(raw, resabs, resasc), resabs, resasc }
}
