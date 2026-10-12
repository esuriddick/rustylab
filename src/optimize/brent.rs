//-----------------------------------------------------------------------------#
// ---- SCALAR MINIMIZATION: BRACKETING, BRENT, AND BOUNDED BRENT
//-----------------------------------------------------------------------------#
// Minimizing along a line, for methods that have no derivatives to follow.
// Three pieces, used together by Powell:
//
//   * `bracket` walks downhill until it has three points with the middle one
//     lowest, which is what guarantees a minimum lies between the outer two;
//   * `brent_minimize` then shrinks that bracket, taking a parabola through the
//     three best points when the parabola behaves and a golden-section step
//     when it does not;
//   * `brent_bounded` does the same inside a fixed interval, for a direction
//     that runs into a bound.
//
// Every evaluation goes through a closure returning `Option<f64>`, where `None`
// means the caller's evaluation budget is spent. That unwinds the search
// wherever it happens to be, like an exception thrown from inside the loop,
// and the partial result is still usable.

// RUST
//-----------------------------------------------------------------------------#
/// Three points with the middle one lowest: `f(xb) <= f(xa)` and
/// `f(xb) <= f(xc)`, with `xb` strictly between the other two.
#[derive(Debug, Clone, Copy)]
pub struct Bracket {
    pub xa: f64,
    pub xb: f64,
    pub xc: f64,
    pub fa: f64,
    pub fb: f64,
    pub fc: f64,
}

impl Bracket {
    /// The lowest of the three points, for when the search has to give up and
    /// report the best it saw.
    fn best(&self) -> (f64, f64) {
        let mut best: (f64, f64) = (self.xa, self.fa);
        for &(x, f) in &[(self.xb, self.fb), (self.xc, self.fc)] {
            if f < best.1 {
                best = (x, f);
            }
        }
        best
    }

    /// Whether the three points really do bracket a minimum. A search that
    /// wandered off downhill forever, or hit a flat region, fails this.
    fn is_valid(&self) -> bool {
        let ordered: bool = (self.xa < self.xb && self.xb < self.xc)
            || (self.xc < self.xb && self.xb < self.xa);
        let lowest: bool = (self.fb < self.fc && self.fb <= self.fa)
            || (self.fb < self.fa && self.fb <= self.fc);
        ordered && lowest && self.xa.is_finite() && self.xb.is_finite() && self.xc.is_finite()
    }
}

/// Search downhill from `xa`, `xb` for three points bracketing a minimum.
///
/// Returns the bracket whether or not it is valid - the caller decides what to
/// do with an invalid one - or `None` if the budget ran out first.
pub fn bracket<F>(f: &mut F, xa: f64, xb: f64) -> Option<Bracket>
where
    F: FnMut(f64) -> Option<f64>,
{
    const GOLD: f64 = 1.618034; // (1 + sqrt(5)) / 2
    const VERYSMALL: f64 = 1e-21;
    const GROW_LIMIT: f64 = 110.0;
    const MAXITER: usize = 1000;

    let (mut xa, mut xb) = (xa, xb);
    let mut fa: f64 = f(xa)?;
    let mut fb: f64 = f(xb)?;
    if fa < fb {
        // Make sure `xb` is the lower of the two, so that "downhill" is the
        // direction from `xa` towards `xb`.
        core::mem::swap(&mut xa, &mut xb);
        core::mem::swap(&mut fa, &mut fb);
    }
    let mut xc: f64 = xb + GOLD * (xb - xa);
    let mut fc: f64 = f(xc)?;

    let mut iter: usize = 0usize;
    while fc < fb {
        // Where a parabola through the three points says the minimum is.
        let tmp1: f64 = (xb - xa) * (fb - fc);
        let tmp2: f64 = (xb - xc) * (fb - fa);
        let val: f64 = tmp2 - tmp1;
        let denom: f64 = if val.abs() < VERYSMALL { 2.0 * VERYSMALL } else { 2.0 * val };
        let mut w: f64 = xb - ((xb - xc) * tmp2 - (xb - xa) * tmp1) / denom;
        let wlim: f64 = xb + GROW_LIMIT * (xc - xb);

        if iter > MAXITER {
            return Some(Bracket { xa, xb, xc, fa, fb, fc }); // caller sees it is invalid
        }
        iter += 1;

        if (w - xc) * (xb - w) > 0.0 {
            // The parabola's vertex lies between `xb` and `xc`.
            let fw: f64 = f(w)?;
            if fw < fc {
                return Some(Bracket { xa: xb, xb: w, xc, fa: fb, fb: fw, fc });
            } else if fw > fb {
                return Some(Bracket { xa, xb, xc: w, fa, fb, fc: fw });
            }
            w = xc + GOLD * (xc - xb);
            let fw: f64 = f(w)?;
            xa = xb; xb = xc; xc = w;
            fa = fb; fb = fc; fc = fw;
        } else if (w - wlim) * (wlim - xc) >= 0.0 {
            // Past the growth limit: step to the limit instead.
            w = wlim;
            let fw: f64 = f(w)?;
            xa = xb; xb = xc; xc = w;
            fa = fb; fb = fc; fc = fw;
        } else if (w - wlim) * (xc - w) > 0.0 {
            // Beyond `xc` but short of the limit.
            let mut fw: f64 = f(w)?;
            if fw < fc {
                xb = xc;
                xc = w;
                w = xc + GOLD * (xc - xb);
                fb = fc;
                fc = fw;
                fw = f(w)?;
            }
            xa = xb; xb = xc; xc = w;
            fa = fb; fb = fc; fc = fw;
        } else {
            // Nothing useful from the parabola: keep growing geometrically.
            w = xc + GOLD * (xc - xb);
            let fw: f64 = f(w)?;
            xa = xb; xb = xc; xc = w;
            fa = fb; fb = fc; fc = fw;
        }
    }

    Some(Bracket { xa, xb, xc, fa, fb, fc })
}

/// Minimize `f` along the whole line by Brent's method, bracketing first.
///
/// When no valid bracket can be found - an unbounded or flat direction - the
/// best of the three points seen is returned rather than an error, which is
/// what lets Powell keep going on a direction it cannot improve.
pub fn brent_minimize<F>(f: &mut F, tol: f64, maxiter: usize) -> Option<(f64, f64)>
where
    F: FnMut(f64) -> Option<f64>,
{
    const MINTOL: f64 = 1e-11;
    const CG: f64 = 0.3819660; // 1 - 1/phi, the golden-section fraction

    let br: Bracket = bracket(f, 0.0, 1.0)?;
    if !br.is_valid() {
        return Some(br.best());
    }

    let (mut x, mut w, mut v) = (br.xb, br.xb, br.xb);
    let (mut fx, mut fw, mut fv) = (br.fb, br.fb, br.fb);
    let (mut a, mut b) = if br.xa < br.xc { (br.xa, br.xc) } else { (br.xc, br.xa) };
    let mut deltax: f64 = 0.0_f64;
    let mut rat: f64 = 0.0_f64;

    for _ in 0..maxiter {
        let tol1: f64 = tol * x.abs() + MINTOL;
        let tol2: f64 = 2.0 * tol1;
        let xmid: f64 = 0.5 * (a + b);
        if (x - xmid).abs() < tol2 - 0.5 * (b - a) {
            break; // the bracket is as tight as the tolerance asks
        }

        if deltax.abs() <= tol1 {
            // Too small a move last time to trust a parabola: golden section.
            deltax = if x >= xmid { a - x } else { b - x };
            rat = CG * deltax;
        } else {
            // Parabola through (v, fv), (w, fw), (x, fx).
            let tmp1: f64 = (x - w) * (fx - fv);
            let mut tmp2: f64 = (x - v) * (fx - fw);
            let mut p: f64 = (x - v) * tmp2 - (x - w) * tmp1;
            tmp2 = 2.0 * (tmp2 - tmp1);
            if tmp2 > 0.0 {
                p = -p;
            }
            tmp2 = tmp2.abs();
            let dx_temp: f64 = deltax;
            deltax = rat;
            // Accept the parabolic step only if it lands inside the bracket and
            // is less than half the step before last - the usual guard against
            // a parabola that fits badly.
            if p > tmp2 * (a - x) && p < tmp2 * (b - x) && p.abs() < (0.5 * tmp2 * dx_temp).abs() {
                rat = p / tmp2;
                let u: f64 = x + rat;
                if (u - a) < tol2 || (b - u) < tol2 {
                    rat = if xmid - x >= 0.0 { tol1 } else { -tol1 };
                }
            } else {
                deltax = if x >= xmid { a - x } else { b - x };
                rat = CG * deltax;
            }
        }

        // Never move by less than `tol1`, or the search stalls.
        let u: f64 = if rat.abs() < tol1 {
            if rat >= 0.0 { x + tol1 } else { x - tol1 }
        } else {
            x + rat
        };
        let fu: f64 = f(u)?;

        if fu > fx {
            if u < x { a = u } else { b = u }
            if fu <= fw || w == x {
                v = w; w = u; fv = fw; fw = fu;
            } else if fu <= fv || v == x || v == w {
                v = u; fv = fu;
            }
        } else {
            if u >= x { a = x } else { b = x }
            v = w; w = x; x = u;
            fv = fw; fw = fx; fx = fu;
        }
    }

    Some((x, fx))
}

/// Minimize `f` inside `[lo, hi]` by Brent's method with golden-section
/// fallback (Brent, 1973, ch. 5). Never evaluates outside the interval.
pub fn brent_bounded<F>(f: &mut F, lo: f64, hi: f64, xatol: f64, maxfun: usize) -> Option<(f64, f64)>
where
    F: FnMut(f64) -> Option<f64>,
{
    let sqrt_eps: f64 = 2.2e-16_f64.sqrt();
    let golden_mean: f64 = 0.5 * (3.0 - 5.0_f64.sqrt());

    let (mut a, mut b) = (lo, hi);
    let mut fulc: f64 = a + golden_mean * (b - a);
    let (mut nfc, mut xf) = (fulc, fulc);
    let (mut rat, mut e) = (0.0_f64, 0.0_f64);
    let mut fx: f64 = f(xf)?;
    let mut num: usize = 1usize;
    let (mut ffulc, mut fnfc) = (fx, fx);
    let mut xm: f64 = 0.5 * (a + b);
    let mut tol1: f64 = sqrt_eps * xf.abs() + xatol / 3.0;
    let mut tol2: f64 = 2.0 * tol1;

    while (xf - xm).abs() > tol2 - 0.5 * (b - a) {
        let mut golden: bool = true;
        if e.abs() > tol1 {
            // Try a parabola through the three best points.
            golden = false;
            let r: f64 = (xf - nfc) * (fx - ffulc);
            let mut q: f64 = (xf - fulc) * (fx - fnfc);
            let mut p: f64 = (xf - fulc) * q - (xf - nfc) * r;
            q = 2.0 * (q - r);
            if q > 0.0 {
                p = -p;
            }
            q = q.abs();
            let r_prev: f64 = e;
            e = rat;

            if p.abs() < (0.5 * q * r_prev).abs() && p > q * (a - xf) && p < q * (b - xf) {
                rat = p / q;
                let x = xf + rat;
                // Keep the trial point away from the ends of the interval.
                if (x - a) < tol2 || (b - x) < tol2 {
                    let si: f64 = if xm - xf >= 0.0 { 1.0 } else { -1.0 };
                    rat = tol1 * si;
                }
            } else {
                golden = true;
            }
        }
        if golden {
            e = if xf >= xm { a - xf } else { b - xf };
            rat = golden_mean * e;
        }

        let si: f64 = if rat >= 0.0 { 1.0 } else { -1.0 };
        let x: f64 = xf + si * rat.abs().max(tol1);
        let fu: f64 = f(x)?;
        num += 1;

        if fu <= fx {
            if x >= xf { a = xf } else { b = xf }
            fulc = nfc; ffulc = fnfc;
            nfc = xf; fnfc = fx;
            xf = x; fx = fu;
        } else {
            if x < xf { a = x } else { b = x }
            if fu <= fnfc || nfc == xf {
                fulc = nfc; ffulc = fnfc;
                nfc = x; fnfc = fu;
            } else if fu <= ffulc || fulc == xf || fulc == nfc {
                fulc = x; ffulc = fu;
            }
        }

        xm = 0.5 * (a + b);
        tol1 = sqrt_eps * xf.abs() + xatol / 3.0;
        tol2 = 2.0 * tol1;

        if num >= maxfun {
            break;
        }
    }

    Some((xf, fx))
}
