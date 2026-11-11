//-----------------------------------------------------------------------------#
// ---- CRATES (RUST)
//-----------------------------------------------------------------------------#
use crate::integrate::epsilon::Epsilon;
use crate::integrate::qk::Panel;

//-----------------------------------------------------------------------------#
// ---- GLOBALLY ADAPTIVE SUBDIVISION
//-----------------------------------------------------------------------------#
// Both drivers keep a list of subintervals with their results and error
// estimates, and repeatedly bisect the one whose error is largest until the
// summed error meets the tolerance. `extrapolating` adds Wynn's epsilon
// algorithm on top, for integrands with end-point singularities: it alternates
// between refining the "large" subintervals and, once those are accurate
// enough, extrapolating the sequence of total results that the refinement
// near the singularity produces. "Large" is judged by bisection depth: a
// subinterval deeper than the current `levmax` is "small", and `levmax` grows
// by one after every extrapolation. `plain` is the same loop without that
// machinery, for integrands whose weight already absorbs the singularity.
//
// Status codes are the ones `quad` reports: 0 success, 1 subdivision limit
// reached, 2 roundoff prevents the tolerance, 3 a subinterval became too
// small to bisect, 4 the extrapolation did not converge, 5 the integral is
// probably divergent.

// RUST
//-----------------------------------------------------------------------------#
/// One subinterval with its estimates, and how many bisections produced it.
#[derive(Debug, Clone, Copy)]
pub struct Interval {
    pub a: f64,
    pub b: f64,
    pub result: f64,
    pub error: f64,
    pub level: u32,
}

/// What a driver returns: the estimates, the status code, and every
/// subinterval in the order it was created (a bisection replaces its parent
/// with the left half and appends the right half).
#[derive(Debug, Clone)]
pub struct Adaptive {
    pub result: f64,
    pub abserr: f64,
    pub ier: i32,
    pub intervals: Vec<Interval>,
    /// Per initial piece: whether its first error estimate saturated at the
    /// integrand's spread, a sign of a difficulty inside it.
    pub ndin: Vec<bool>,
}

impl Adaptive {
    /// What a run that a failed callback cut short returns.
    fn aborted(intervals: Vec<Interval>, ndin: Vec<bool>) -> Self {
        Self { result: f64::NAN, abserr: f64::NAN, ier: 0, intervals, ndin }
    }

    /// Indices of the subintervals by decreasing error estimate.
    pub fn order(&self) -> Vec<usize> {
        let mut idx: Vec<usize> = (0..self.intervals.len()).collect();
        idx.sort_by(|&i, &j| self.intervals[j].error.total_cmp(&self.intervals[i].error));
        idx
    }
}

/// Tolerances and the subinterval budget of one run.
#[derive(Debug, Clone, Copy)]
pub struct Tolerance {
    pub epsabs: f64,
    pub epsrel: f64,
    pub limit: usize,
}

impl Tolerance {
    fn bound(&self, value: f64) -> f64 {
        self.epsabs.max(self.epsrel * value.abs())
    }
}

/// The subinterval with the largest error, among those at most `levmax` deep
/// when `levmax` is given.
fn worst(intervals: &[Interval], levmax: Option<u32>) -> Option<usize> {
    let mut best: Option<usize> = None;
    for (i, iv) in intervals.iter().enumerate() {
        if levmax.is_some_and(|l: u32| iv.level > l) {
            continue;
        }
        if best.is_none_or(|j: usize| iv.error > intervals[j].error) {
            best = Some(i);
        }
    }
    best
}

/// `[a, b]` has become too narrow to split: its midpoint is not distinct from
/// its ends at the working precision.
fn too_narrow(a: f64, b: f64, mid: f64) -> bool {
    a.abs().max(b.abs()) <= (1.0 + 100.0 * f64::EPSILON) * (mid.abs() + 1000.0 * f64::MIN_POSITIVE)
}

/// The summed results and errors of the subintervals; the results carry
/// their rounding error (TwoSum), since oscillatory integrands leave terms
/// that largely cancel.
fn sum(intervals: &[Interval]) -> (f64, f64) {
    let (mut s, mut c, mut e): (f64, f64, f64) = (0.0, 0.0, 0.0);
    for iv in intervals {
        let t: f64 = s + iv.result;
        let z: f64 = t - s;
        c += (s - (t - z)) + (iv.result - z);
        s = t;
        e += iv.error;
    }
    (if s.is_finite() { s + c } else { s }, e)
}

/// The initial pass over the pieces `edges` delimits, all at level 0.
fn first_pass<P>(panel: &mut P, edges: &[f64], abort: &dyn Fn() -> bool) -> Option<(Vec<Interval>, Vec<bool>, Panel)>
where
    P: FnMut(f64, f64, u32) -> Panel,
{
    let mut intervals: Vec<Interval> = Vec::with_capacity(edges.len());
    let mut ndin: Vec<bool> = Vec::with_capacity(edges.len());
    let mut total: Panel = Panel::ZERO;
    for w in edges.windows(2) {
        let p: Panel = panel(w[0], w[1], 0);
        if abort() {
            return None;
        }
        intervals.push(Interval { a: w[0], b: w[1], result: p.result, error: p.abserr, level: 0 });
        ndin.push(p.abserr == p.resasc && p.abserr != 0.0);
        total.result += p.result;
        total.abserr += p.abserr;
        total.resabs += p.resabs;
        total.resasc += p.resasc;
    }
    Some((intervals, ndin, total))
}

/// The adaptive driver with epsilon extrapolation, over the pieces `edges`
/// delimits (`[a, b]` itself, or `[a, b]` split at break points). `panel`
/// integrates one subinterval at a given depth, and `abort` reports a failed
/// callback, which stops the run at once.
pub fn extrapolating<P>(mut panel: P, edges: &[f64], tol: &Tolerance, abort: &dyn Fn() -> bool) -> Adaptive
where
    P: FnMut(f64, f64, u32) -> Panel,
{
    let Some((mut ivs, ndin, first)) = first_pass(&mut panel, edges, abort) else {
        return Adaptive::aborted(vec![], vec![]);
    };
    let single: bool = ivs.len() == 1;
    let (area0, err0, resabs0): (f64, f64, f64) = (first.result, first.abserr, first.resabs);
    let errbnd0: f64 = tol.bound(area0);
    let mut ier: i32 = 0;
    if err0 <= 100.0 * f64::EPSILON * resabs0 && err0 > errbnd0 {
        ier = 2;
    }
    if ivs.len() >= tol.limit {
        ier = 1;
    }
    if area0.is_nan() || err0.is_nan() {
        return Adaptive { result: area0, abserr: err0, ier: 3, intervals: ivs, ndin };
    }
    let settled: bool = err0 <= errbnd0 && (!single || err0 != first.resasc);
    if ier != 0 || settled || err0 == 0.0 {
        return Adaptive { result: area0, abserr: err0, ier, intervals: ivs, ndin };
    }

    // Sign of the integrand overall: an integral much smaller than the
    // integral of |f| exempts it from the divergence test at the end
    let positive: bool = area0.abs() >= (1.0 - 50.0 * f64::EPSILON) * resabs0;

    let mut area: f64 = area0;
    let mut errsum: f64 = err0;
    let mut result: f64 = area0;
    let mut abserr: f64 = f64::MAX;
    let mut table: Epsilon = Epsilon::new();
    table.push(area0);

    let mut levmax: u32 = 1;
    let mut extrap: bool = false;
    let mut erlarg: f64 = errsum;
    let mut ertest: f64 = errbnd0;
    let mut correc: f64 = 0.0;
    let mut ktmin: usize = 0;
    let (mut iroff1, mut iroff2, mut iroff3): (usize, usize, usize) = (0, 0, 0);
    let mut extrap_roundoff: bool = false;
    let mut bisections: usize = 0;

    loop {
        // Bisect the worst subinterval: among the large ones while preparing
        // an extrapolation, otherwise among all
        let idx: usize = if extrap { worst(&ivs, Some(levmax)) } else { None }
            .or_else(|| worst(&ivs, None))
            .expect("at least one subinterval");
        let parent: Interval = ivs[idx];
        let mid: f64 = 0.5 * (parent.a + parent.b);
        let level: u32 = parent.level + 1;
        let left: Panel = panel(parent.a, mid, level);
        let right: Panel = panel(mid, parent.b, level);
        if abort() {
            return Adaptive::aborted(ivs, ndin);
        }
        bisections += 1;

        let area12: f64 = left.result + right.result;
        let erro12: f64 = left.abserr + right.abserr;
        errsum += erro12 - parent.error;
        area += area12 - parent.result;

        // Roundoff: the halves reproduce the parent without shrinking its
        // error, or a refinement grows the error, too often
        if left.resasc != left.abserr && right.resasc != right.abserr {
            if (parent.result - area12).abs() <= 1e-5 * area12.abs() && erro12 >= 0.99 * parent.error {
                if extrap { iroff2 += 1; } else { iroff1 += 1; }
            }
            if ivs.len() >= 10 && erro12 > parent.error {
                iroff3 += 1;
            }
        }

        ivs[idx] = Interval { a: parent.a, b: mid, result: left.result, error: left.abserr, level };
        ivs.push(Interval { a: mid, b: parent.b, result: right.result, error: right.abserr, level });

        if area.is_nan() || errsum.is_nan() {
            let (r, e): (f64, f64) = sum(&ivs);
            return Adaptive { result: r, abserr: e, ier: 3, intervals: ivs, ndin };
        }

        let errbnd: f64 = tol.bound(area);
        if errsum <= errbnd {
            let (r, e): (f64, f64) = sum(&ivs);
            return Adaptive { result: r, abserr: e, ier: 0, intervals: ivs, ndin };
        }
        if iroff1 + iroff2 >= 10 || iroff3 >= 20 {
            ier = 2;
        }
        if iroff2 >= 5 {
            extrap_roundoff = true;
        }
        if ivs.len() >= tol.limit {
            ier = 1;
        }
        if too_narrow(parent.a, parent.b, mid) {
            ier = 3;
        }
        if ier != 0 {
            break;
        }

        if bisections == 1 {
            erlarg = errsum;
            ertest = errbnd;
            table.push(area);
            continue;
        }

        erlarg -= parent.error;
        if level <= levmax {
            erlarg += erro12;
        }
        if !extrap {
            // Keep bisecting the worst subinterval while it is still large
            let top: usize = worst(&ivs, None).expect("at least one subinterval");
            if ivs[top].level <= levmax {
                continue;
            }
            extrap = true;
        }
        if !extrap_roundoff && erlarg > ertest && worst(&ivs, Some(levmax)).is_some() {
            continue;
        }

        // Extrapolate the sequence of total results
        let (reseps, abseps): (f64, f64) = table.push(area);
        ktmin += 1;
        if ktmin > 5 && abserr < 1e-3 * errsum {
            ier = 4;
        }
        if abseps < abserr {
            ktmin = 0;
            abserr = abseps;
            result = reseps;
            correc = erlarg;
            ertest = tol.bound(reseps);
            if abserr <= ertest {
                break;
            }
        }
        if ier == 4 {
            break;
        }

        // Start refining the large subintervals of the next generation
        extrap = false;
        levmax += 1;
        erlarg = errsum;
    }

    // Choose between the extrapolated result and the plain sum
    let (total, total_err): (f64, f64) = sum(&ivs);
    if abserr == f64::MAX {
        return Adaptive { result: total, abserr: total_err, ier, intervals: ivs, ndin };
    }
    if ier != 0 || extrap_roundoff {
        if extrap_roundoff {
            abserr += correc;
        }
        if ier == 0 {
            ier = 2;
        }
        let use_sum: bool = if result != 0.0 && area != 0.0 {
            abserr / result.abs() > total_err / area.abs()
        } else {
            abserr > total_err
        };
        if use_sum {
            return Adaptive { result: total, abserr: total_err, ier, intervals: ivs, ndin };
        }
        if area == 0.0 {
            return Adaptive { result, abserr, ier, intervals: ivs, ndin };
        }
    }
    // Divergence: the extrapolated value disagrees wildly with the sum
    if area != 0.0 && (positive || result.abs().max(area.abs()) > 0.01 * resabs0) {
        let ratio: f64 = result / area;
        if !(0.01..=100.0).contains(&ratio) || total_err > area.abs() {
            ier = 5;
        }
    }
    Adaptive { result, abserr, ier, intervals: ivs, ndin }
}

/// The adaptive driver without extrapolation, over the pieces `edges`
/// delimits. `split` picks the point at which a subinterval is bisected, and
/// `screened` says whether the panel over `[lo, hi]` came from the plain
/// Kronrod rule: as in QUADPACK, only such panels feed the roundoff test, since
/// a modified Clenshaw-Curtis estimate near a weight's singularity can stall
/// without any roundoff being involved.
pub fn plain<P, S, R>(
    mut panel: P, mut split: S, screened: R, edges: &[f64], tol: &Tolerance, abort: &dyn Fn() -> bool,
) -> Adaptive
where
    P: FnMut(f64, f64, u32) -> Panel,
    S: FnMut(f64, f64) -> f64,
    R: Fn(f64, f64) -> bool,
{
    let Some((mut ivs, ndin, first)) = first_pass(&mut panel, edges, abort) else {
        return Adaptive::aborted(vec![], vec![]);
    };
    let mut area: f64 = first.result;
    let mut errsum: f64 = first.abserr;
    let mut ier: i32 = 0;
    let (mut iroff1, mut iroff2): (usize, usize) = (0, 0);
    loop {
        if area.is_nan() || errsum.is_nan() {
            ier = 3;
            break;
        }
        if errsum <= tol.bound(area) {
            break;
        }
        if ivs.len() >= tol.limit {
            ier = 1;
            break;
        }
        let idx: usize = worst(&ivs, None).expect("at least one subinterval");
        let parent: Interval = ivs[idx];
        let cut: f64 = split(parent.a, parent.b);
        if too_narrow(parent.a, parent.b, cut) {
            ier = 3;
            break;
        }
        let level: u32 = parent.level + 1;
        let left: Panel = panel(parent.a, cut, level);
        let right: Panel = panel(cut, parent.b, level);
        if abort() {
            return Adaptive::aborted(ivs, ndin);
        }
        let area12: f64 = left.result + right.result;
        let erro12: f64 = left.abserr + right.abserr;
        errsum += erro12 - parent.error;
        area += area12 - parent.result;
        // Roundoff, judged as QUADPACK does: only on Kronrod halves whose
        // estimates did not saturate at the integrand's spread
        let judged: bool = left.resasc != left.abserr && right.resasc != right.abserr
            && screened(parent.a, cut) && screened(cut, parent.b);
        if judged {
            if (parent.result - area12).abs() <= 1e-5 * area12.abs() && erro12 >= 0.99 * parent.error {
                iroff1 += 1;
            }
            if ivs.len() >= 10 && erro12 > parent.error {
                iroff2 += 1;
            }
        }
        ivs[idx] = Interval { a: parent.a, b: cut, result: left.result, error: left.abserr, level };
        ivs.push(Interval { a: cut, b: parent.b, result: right.result, error: right.abserr, level });
        if errsum <= tol.bound(area) {
            break;
        }
        if iroff1 >= 6 || iroff2 >= 20 {
            ier = 2;
            break;
        }
    }
    let (result, abserr): (f64, f64) = sum(&ivs);
    Adaptive { result, abserr, ier, intervals: ivs, ndin }
}
