//-----------------------------------------------------------------------------#
// ---- CRATES (RUST)
//-----------------------------------------------------------------------------#
use core::f64::EPSILON;
use crate::optimize::linalg::{axpy, dot, norm2, sub, Mat};
use crate::optimize::linesearch::{StepOutcome, StepSearch};
use crate::optimize::objective::{Bounds, ScalarFunction};
use crate::optimize::results::{HessInv, OptimizeResult};
use crate::utils::{dd_add, dd_sub, two_prod};

//-----------------------------------------------------------------------------#
// ---- LIMITED-MEMORY BFGS WITH BOUNDS (L-BFGS-B)
//-----------------------------------------------------------------------------#
// BFGS without the matrix: instead of an `n×n` inverse Hessian, the last
// `maxcor` pairs `(s, y) = (Δx, Δ∇f)` are kept and the product `H·g` is formed
// from them by the two-loop recursion, which costs O(mn) time and memory. That
// is what makes this the method to reach for when `n` is large enough that
// `bfgs`'s dense matrix will not fit.
//
// Bounds are handled in two stages per iteration: the generalized Cauchy point
// walks the projected-gradient path to find which variables hit their bounds,
// and subspace minimization then takes a quasi-Newton step over the rest. With
// no bounds active the Cauchy point spans the whole ray and the subspace step
// reduces to the unconstrained `-H·g`, so the same code serves both cases.

// RUST
//-----------------------------------------------------------------------------#
/// Options, with the defaults `minimize` applies when the caller gives none.
#[derive(Debug, Clone)]
pub struct LbfgsbOptions {
    /// How many `(s, y)` pairs to keep. More is a better Hessian and more work
    /// per iteration; 10 is the usual compromise.
    pub maxcor: usize,
    /// Stop when one iteration reduces `f` by no more than
    /// `ftol · max(|f|, |f_prev|, 1)`.
    pub ftol: f64,
    /// Stop when the largest component of the projected gradient falls to this.
    pub gtol: f64,
    /// Budget on evaluations of `f`; checked after each completed iteration, so
    /// a single iteration may overshoot it.
    pub maxfun: usize,
    pub maxiter: usize,
    /// Evaluations one line search may spend before the run is abandoned.
    pub maxls: usize,
}

impl Default for LbfgsbOptions {
    fn default() -> Self {
        Self {
            maxcor: 10,
            ftol: 2.220446049250313e-09, // factr = 1e7 times machine epsilon
            gtol: 1e-5,
            maxfun: 15000,
            maxiter: 15000,
            maxls: 20,
        }
    }
}

/// The last `maxcor` correction pairs, oldest first, with the inner products
/// the compact form and the two-loop recursion need. Only the newest pair's
/// products are ever new, so they are taken once, on `push`.
#[derive(Debug, Clone, Default)]
pub struct Memory {
    pub s: Vec<Vec<f64>>,
    pub y: Vec<Vec<f64>>,
    /// `sty[i][k] = sᵢᵀyₖ` for `k <= i`: `D` on the diagonal, `L` below it.
    sty: Vec<Vec<f64>>,
    /// `sts[i][k] = sᵢᵀsₖ` for `k <= i`, the lower half of `SᵀS`.
    sts: Vec<Vec<f64>>,
    /// `yᵢᵀyᵢ`, for `θ` and `γ`.
    yty: Vec<f64>,
    maxcor: usize,
}

impl Memory {
    pub fn new(maxcor: usize) -> Self {
        Self {
            s: Vec::with_capacity(maxcor),
            y: Vec::with_capacity(maxcor),
            sty: Vec::with_capacity(maxcor),
            sts: Vec::with_capacity(maxcor),
            yty: Vec::with_capacity(maxcor),
            maxcor,
        }
    }

    /// Forget everything. L-BFGS-B does this when a line search fails: the
    /// stored curvature is the likeliest culprit, and steepest descent always
    /// has somewhere to go.
    fn clear(&mut self) {
        self.s.clear();
        self.y.clear();
        self.sty.clear();
        self.sts.clear();
        self.yty.clear();
    }

    /// Record a step and the gradient change across it, dropping the oldest
    /// pair once the memory is full. Every older inner product is unchanged,
    /// so only the new row is computed: `2m + 1` dot products, where
    /// recomputing the lot would take `m²`.
    fn push(&mut self, s: Vec<f64>, y: Vec<f64>) {
        // A memory with no room keeps nothing; `minimize_lbfgsb` refuses this
        // case up front, so this only guards other callers of `Memory`.
        if self.maxcor == 0 {
            return;
        }

        if self.s.len() == self.maxcor {
            self.s.remove(0);
            self.y.remove(0);
            self.sty.remove(0);
            self.sts.remove(0);
            self.yty.remove(0);
            for row in self.sty.iter_mut().chain(self.sts.iter_mut()) {
                row.remove(0);
            }
        }
        let mut sty_row: Vec<f64> = self.y.iter().map(|yk: &Vec<f64>| dot(&s, yk)).collect();
        sty_row.push(dot(&s, &y));
        let mut sts_row: Vec<f64> = self.s.iter().map(|sk: &Vec<f64>| dot(&s, sk)).collect();
        sts_row.push(dot(&s, &s));
        self.sty.push(sty_row);
        self.sts.push(sts_row);
        self.yty.push(dot(&y, &y));
        self.s.push(s);
        self.y.push(y);
    }

    /// `θ = yᵀy / sᵀy` from the newest pair: the scaling of `B₀ = θI`, and the
    /// reciprocal of the `γ` that `direction` puts on `H₀`. One without any
    /// pairs to go on.
    fn theta(&self) -> f64 {
        match self.yty.last() {
            Some(&yy) => yy / self.sty[self.sty.len() - 1][self.sty.len() - 1],
            None => 1.0,
        }
    }

    /// `-H·g` by the two-loop recursion (Nocedal, 1980), where `H` starts from
    /// `γI` with `γ = sᵀy / yᵀy` taken from the newest pair - the same scaling
    /// the bounded algorithm calls `1/θ`. With no pairs yet this is just
    /// steepest descent.
    fn direction(&self, g: &[f64]) -> Vec<f64> {
        let mut q: Vec<f64> = g.to_vec();
        let k: usize = self.s.len();
        if k == 0 {
            q.iter_mut().for_each(|v: &mut f64| *v = -*v);
            return q;
        }

        let rho: Vec<f64> = (0..k).map(|i: usize| 1.0 / self.sty[i][i]).collect();
        let mut alpha: Vec<f64> = vec![0.0; k];
        for i in (0..k).rev() {
            alpha[i] = rho[i] * dot(&self.s[i], &q);
            q.iter_mut().zip(&self.y[i]).for_each(|(qi, yi)| *qi -= alpha[i] * yi);
        }

        let last: usize = k - 1;
        let gamma: f64 = self.sty[last][last] / self.yty[last];
        q.iter_mut().for_each(|v: &mut f64| *v *= gamma);

        for i in 0..k {
            let beta: f64 = rho[i] * dot(&self.y[i], &q);
            q.iter_mut().zip(&self.s[i]).for_each(|(qi, si)| *qi += (alpha[i] - beta) * si);
        }
        q.iter_mut().for_each(|v: &mut f64| *v = -*v);
        q
    }
}

//-----------------------------------------------------------------------------#
// ---- THE COMPACT LIMITED-MEMORY MATRIX
//-----------------------------------------------------------------------------#
/// `B = θI - W·M·Wᵀ`, the compact representation of the limited-memory BFGS
/// matrix (Byrd, Lu, Nocedal and Zhu, 1995, §3).
///
/// `Memory::direction` already applies the *inverse* of this matrix by the
/// two-loop recursion, which is all an unbounded step needs. The Cauchy point
/// needs `B` itself - it minimizes the quadratic model along a piecewise-linear
/// path, and every kink changes the direction, so it needs `dᵀBd` and `dᵀBz` at
/// each one. The compact form gives those in O(m²) per kink instead of O(n²),
/// which is the whole reason the bounded algorithm is written around it.
///
/// `W = [Y, θS]` is never stored: its columns are the memory's own vectors, and
/// only `Wᵀv` and single rows of it are ever wanted. `M` is not stored either,
/// because it is defined as an inverse,
///
/// ```text
///     M = [ -D    Lᵀ   ]⁻¹        Dᵢᵢ = sᵢᵀyᵢ,   Lᵢⱼ = sᵢᵀyⱼ for i > j
///         [  L   θSᵀS  ]
/// ```
///
/// and inverting it outright would square the condition number. What is stored
/// is the factorization `K = A·E·Aᵀ` with
///
/// ```text
///     A = [ -D^½        0 ]        E = diag(-I, I)
///         [ L·D^-½      J ]        J·Jᵀ = θSᵀS + L·D⁻¹·Lᵀ
/// ```
///
/// so `M·v` is two triangular solves against `J` and some diagonal scaling.
pub struct Compact<'a> {
    s: &'a [Vec<f64>],
    y: &'a [Vec<f64>],
    theta: f64,
    /// `√(sᵢᵀyᵢ)`, the diagonal of `D^½`. Positive: the curvature test guarantees it.
    rd: Vec<f64>,
    /// `L`, strictly lower triangular.
    l: Mat,
    /// The Cholesky factor `J`.
    j: Mat,
}

impl<'a> Compact<'a> {
    /// Builds the factorization, or `None` when the memory is empty or the
    /// middle matrix will not factor - in which case the caller falls back to
    /// `B = θI`, which is what the algorithm does on a restart anyway.
    pub fn new(mem: &'a Memory, theta: f64) -> Option<Self> {
        let m: usize = mem.s.len();
        if m == 0 {
            return None;
        }
        let mut rd: Vec<f64> = Vec::with_capacity(m);
        for i in 0..m {
            let di: f64 = mem.sty[i][i];
            if !(di > 0.0) {
                return None;
            }
            rd.push(di.sqrt());
        }
        let mut l: Mat = Mat::try_zeros(m).ok()?;
        for i in 0..m {
            l.row_mut(i)[..i].copy_from_slice(&mem.sty[i][..i]);
        }
        // T = θSᵀS + L·D⁻¹·Lᵀ, symmetric and positive definite when the stored
        // pairs are. Dividing each factor by √dₖ rather than the product by dₖ
        // keeps the scaling balanced.
        let mut tm: Mat = Mat::try_zeros(m).ok()?;
        for i in 0..m {
            for k in 0..=i {
                let mut acc: f64 = 0.0;
                for q in 0..k {
                    acc += (l.get(i, q) / rd[q]) * (l.get(k, q) / rd[q]);
                }
                let v: f64 = theta * mem.sts[i][k] + acc;
                tm.row_mut(i)[k] = v;
                tm.row_mut(k)[i] = v;
            }
        }
        let j: Mat = tm.cholesky()?;
        Some(Self { s: &mem.s, y: &mem.y, theta, rd, l, j })
    }

    /// Pairs held, so `W` is `n × 2m` and `M` is `2m × 2m`.
    pub fn m(&self) -> usize {
        self.s.len()
    }

    /// `Wᵀv`, length `2m`.
    pub fn wtv(&self, v: &[f64]) -> Vec<f64> {
        let m: usize = self.m();
        let mut out: Vec<f64> = Vec::with_capacity(2 * m);
        (0..m).for_each(|k| out.push(dot(&self.y[k], v)));
        (0..m).for_each(|k| out.push(self.theta * dot(&self.s[k], v)));
        out
    }

    /// Row `i` of `W`, length `2m`: what `Wᵀeᵢ` would give.
    pub fn w_row(&self, i: usize) -> Vec<f64> {
        let m: usize = self.m();
        let mut out: Vec<f64> = Vec::with_capacity(2 * m);
        (0..m).for_each(|k| out.push(self.y[k][i]));
        (0..m).for_each(|k| out.push(self.theta * self.s[k][i]));
        out
    }

    /// `M·v`, by solving `K·out = v` through `K = A·E·Aᵀ`: forward-substitute
    /// against `A`, flip the sign of the first block, back-substitute against
    /// `Aᵀ`.
    pub fn m_prod(&self, v: &[f64]) -> Vec<f64> {
        let m: usize = self.m();
        let mut w: Vec<f64> = v.to_vec();

        // A·w = v. Top block first, since the bottom one needs it.
        for i in 0..m {
            w[i] = -w[i] / self.rd[i];
        }
        let mut lower: Vec<f64> = (0..m)
            .map(|i: usize| {
                let mut acc = w[m + i];
                for k in 0..i {
                    acc -= self.l.get(i, k) / self.rd[k] * w[k];
                }
                acc
            })
            .collect();
        self.j.solve_lower(&mut lower);

        // E, then Aᵀ·out = E·w, bottom block first this time.
        (0..m).for_each(|i: usize| w[i] = -w[i]);
        self.j.solve_upper_transposed(&mut lower);

        let mut out: Vec<f64> = vec![0.0; 2 * m];
        for i in 0..m {
            let mut lt: f64 = 0.0;
            for k in (i + 1)..m {
                lt += self.l.get(k, i) * lower[k];
            }
            let ri: f64 = self.rd[i];
            out[i] = -(w[i] - lt / ri) / ri;
        }
        out[m..].copy_from_slice(&lower);
        out
    }
}

//-----------------------------------------------------------------------------#
// ---- THE GENERALIZED CAUCHY POINT
//-----------------------------------------------------------------------------#
/// Where the projected-gradient path stopped, and which variables it left
/// pinned.
pub struct Gcp {
    /// The Cauchy point.
    pub x_cp: Vec<f64>,
    /// `true` for each variable still off its bounds there. The rest are the
    /// active set, which subspace minimization must hold where they are.
    pub free: Vec<bool>,
    /// `Wᵀ(x_cp - x)`, which the sweep accumulates anyway and which subspace
    /// minimization needs.
    pub c: Vec<f64>,
}

/// The generalized Cauchy point: the first local minimizer of the quadratic
/// model along the projected steepest-descent path `x(t) = P(x - t·g)` (Byrd
/// et al., 1995).
///
/// The path is piecewise linear: variable `i` runs into a bound at
/// `tᵢ = (xᵢ - bound) / gᵢ`, and past that point it stops contributing. Sorting
/// those breakpoints turns the search into a walk over segments, on each of
/// which the model is an ordinary quadratic in the step. The walk carries
///
/// ```text
///     f'  = gᵀd + θ·dᵀz - pᵀMc          f'' = θ·dᵀd - pᵀMp
/// ```
///
/// with `z` the displacement so far, `p = Wᵀd` and `c = Wᵀz`, and stops at the
/// first segment whose interior minimizer `-f'/f''` falls inside it. Each kink
/// costs O(m²), not O(n), which is why `p` and `c` are carried rather than
/// recomputed - and why they are checked against a fresh recomputation under
/// `debug_assertions`.
///
/// `x` must already lie inside `bounds`. `compact` is `None` for `B = θI` on a
/// restart, and `theta` is `B₀`'s scaling. When nothing can move - every
/// variable pinned by its bound against the gradient - the Cauchy point is `x`
/// itself.
pub fn cauchy_point(
    x: &[f64], g: &[f64], bounds: &Bounds, compact: Option<&Compact>, theta: f64,
) -> Gcp {
    let n: usize = x.len();
    let width: usize = compact.map_or(0, |c| 2 * c.m());
    let mut x_cp: Vec<f64> = x.to_vec();
    let mut d: Vec<f64> = vec![0.0; n];
    let mut free: Vec<bool> = vec![false; n];

    // Breakpoints. A variable already pressed against the bound the gradient
    // points at has tᵢ = 0 and never moves; one that cannot reach a bound has
    // tᵢ = ∞ and never kinks, so it is left out of the walk entirely.
    let mut brk: Vec<(f64, usize)> = Vec::new();
    for i in 0..n {
        let t: f64 = if bounds.lb[i] == bounds.ub[i] {
            // Fenced in at one value: it cannot move whatever the gradient
            // says, and a zero gradient there must not read as unbounded.
            0.0
        } else if g[i] < 0.0 {
            (x[i] - bounds.ub[i]) / g[i]
        } else if g[i] > 0.0 {
            (x[i] - bounds.lb[i]) / g[i]
        } else {
            f64::INFINITY
        };
        if t > 0.0 {
            d[i] = -g[i];
            free[i] = true;
            if t.is_finite() {
                brk.push((t, i));
            }
        }
    }
    // Ties broken on the index, which is the order the stable sort kept, so the
    // walk is unchanged; the unstable sort just skips the O(n) merge buffer.
    brk.sort_unstable_by(|a: &(f64, usize), b: &(f64, usize)| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));

    let mut c_acc: Vec<f64> = vec![0.0; width];
    let mut p: Vec<f64> = compact.map_or_else(Vec::new, |c: &Compact<'_>| c.wtv(&d));
    let drift: f64 = p.iter().fold(1.0_f64, |m: f64, v: &f64| m.max(v.abs()));
    // `dᵀd` loses one term at every kink, so subtracting them one at a time ends
    // up computing a small remainder as the difference of large numbers: by the
    // last kink there is nothing left but the rounding of the terms already
    // removed, and a quantity that should be exactly zero came out at 1e-8. So
    // it is carried in double-double, and - just as importantly - *summed* in
    // double-double to begin with: seeding it from `dot`, which rounds once at
    // the end, leaves that rounding behind as the residue instead (2e-9 on a
    // gradient of norm 1e3, however exact the removals afterwards).
    //
    // `gᵀd` and `dᵀz` need no tally of their own. `d` is `-g` wherever it is
    // nonzero, so `gᵀd` is exactly `-dᵀd`; and a pinned variable has `dᵢ = 0`,
    // so it drops out of `dᵀz` altogether, leaving every surviving term moving
    // at its own constant rate for the whole walk - `dᵀz` is just `t·dᵀd`.
    let mut dtd: (f64, f64) = d.iter().fold((0.0, 0.0), |acc: (f64, f64), &di| dd_add(acc, two_prod(di, di)));
    if dtd.0 == 0.0 {
        return Gcp { x_cp, free, c: c_acc };
    }

    let curve = |p: &[f64], c: &[f64], dtd: (f64, f64), t: f64| -> (f64, f64) {
        let dtd: f64 = dtd.0 + dtd.1;
        let (gtd, tdtd) = (-dtd, t * dtd);
        match compact {
            // `M` is symmetric, so one product serves both `pᵀMc` and `pᵀMp`.
            Some(k) => {
                let mp: Vec<f64> = k.m_prod(p);
                (gtd + theta * tdtd - dot(&mp, c), theta * dtd - dot(&mp, p))
            }
            None => (gtd + theta * tdtd, theta * dtd),
        }
    };
    let (mut f1, mut f2) = curve(&p, &c_acc, dtd, 0.0);
    let mut dt_min: f64 = if f2 > 0.0 { -f1 / f2 } else { f64::INFINITY };
    let mut tsum: f64 = 0.0;

    for &(t_next, b) in &brk {
        let dt: f64 = t_next - tsum;
        if dt_min < dt {
            break;
        }
        tsum = t_next;

        // Cross the kink: advance `z` over the segment, then drop variable `b`
        // out of `d` and pin it to the bound it just reached.
        let db: f64 = d[b];
        let gb: f64 = g[b];
        x_cp[b] = if db > 0.0 { bounds.ub[b] } else { bounds.lb[b] };
        let zb: f64 = x_cp[b] - x[b];
        free[b] = false;
        d[b] = 0.0;

        if let Some(k) = compact {
            // `c = Wᵀz` keeps every variable, pinned or not, so it has to be
            // carried. The advance uses `d` and `p` as they were over the
            // segment, so it comes first; then `b`'s own entry is corrected from
            // the distance it travelled to the bound it is now *at*, since
            // `tᵦ·(-gᵦ)` only equals that to within rounding - on a gradient of
            // norm 1e8 the two differ by 1e-8.
            let wb: Vec<f64> = k.w_row(b);
            axpy(dt, &p, &mut c_acc);
            axpy(zb - tsum * db, &wb, &mut c_acc);
            axpy(gb, &wb, &mut p);
        }
        dtd = dd_sub(dtd, two_prod(db, db));

        debug_assert!(
            carried_agree(compact, &d, x, &x_cp, &free, tsum, &p, &c_acc, dtd, drift),
            "Cauchy-point bookkeeping drifted from a direct recomputation"
        );

        let (nf1, nf2) = curve(&p, &c_acc, dtd, tsum);
        f1 = nf1;
        f2 = nf2;
        if f1 >= 0.0 {
            // The model is already climbing: stop at this breakpoint.
            dt_min = 0.0;
            break;
        }
        dt_min = if f2 > 0.0 { -f1 / f2 } else { f64::INFINITY };
    }

    let dt_min: f64 = if dt_min.is_finite() { dt_min.max(0.0) } else { 0.0 };
    let total: f64 = tsum + dt_min;
    for i in 0..n {
        if free[i] {
            x_cp[i] = (x[i] + total * d[i]).clamp(bounds.lb[i], bounds.ub[i]);
        }
    }
    if width > 0 && dt_min != 0.0 {
        axpy(dt_min, &p, &mut c_acc);
    }
    Gcp { x_cp, free, c: c_acc }
}

/// Recomputes what the Cauchy-point walk carries and compares, so an error in
/// the incremental updates cannot pass silently. Only ever reached from a
/// `debug_assert`: it rebuilds `z`, which costs the O(n) per kink that carrying
/// `p` and `c` exists to avoid.
///
/// `drift` is what `p` and `c` are allowed to be out by. It is set from their
/// size at the *start* of the walk, not their current size: entries that should
/// end at zero keep the rounding of the sum they began as, and driving that to
/// zero as well would mean carrying `p` and `c` in double-double for no gain -
/// measured, it moves the Cauchy point by 2e-14. What this still catches is a
/// wrong sign, a wrong row of `W` or a dropped term, none of which are subtle.
fn carried_agree(
    compact: Option<&Compact>, d: &[f64], x: &[f64], x_cp: &[f64], free: &[bool], tsum: f64,
    p: &[f64], c: &[f64], dtd: (f64, f64), drift: f64,
) -> bool {
    let close = |a: f64, b: f64| (a - b).abs() <= 1e-9 * a.abs().max(b.abs()).max(1.0);
    if !close(dtd.0 + dtd.1, dot(d, d)) {
        return false;
    }
    let Some(k) = compact else { return true };
    let z: Vec<f64> = (0..x.len())
        .map(|i: usize| if free[i] { tsum * d[i] } else { x_cp[i] - x[i] })
        .collect();
    let agree = |carried: &[f64], fresh: &[f64]| {
        carried.iter().zip(fresh).all(|(a, b)| (a - b).abs() <= 1e-9 * drift)
    };
    agree(p, &k.wtv(d)) && agree(c, &k.wtv(&z))
}

//-----------------------------------------------------------------------------#
// ---- SUBSPACE MINIMIZATION
//-----------------------------------------------------------------------------#
/// Minimize the quadratic model over the variables the Cauchy point left free,
/// holding the pinned ones where they are (Byrd et al., 1995).
///
/// The Cauchy point decides *which* bounds are active; this decides where to go
/// given that choice, and it is what makes the method converge at a
/// quasi-Newton rate rather than a steepest-descent one. The reduced problem is
/// `B̂d̂ = -r̂` with `B̂ = θI - Ŵ·M·Ŵᵀ` over the `t` free variables and
///
/// ```text
///     r̂ = Ẑᵀ(g + B·z_cp) = Ẑᵀ(g + θ·z_cp - W·M·c),      z_cp = x_cp - x
/// ```
///
/// Rather than form or factor a `t × t` matrix - `t` is as large as `n` - the
/// direct primal method inverts it through Woodbury,
///
/// ```text
///     B̂⁻¹ = (1/θ)I + (1/θ²)·Ŵ·N⁻¹·M·Ŵᵀ,      N = I - (1/θ)·M·ŴᵀŴ
/// ```
///
/// so the only system solved is `2m` on a side however large the problem is.
///
/// The step is then truncated back into the box, in the form L-BFGS-B 3.0 uses
/// (Morales and Nocedal, 2011).
///
/// Returns the point to aim the line search at. Falls back to the Cauchy point
/// itself when nothing is free or the `2m` system will not solve - which is
/// still a feasible step that reduces the model, just a weaker one.
pub fn subspace_min(
    x: &[f64], g: &[f64], bounds: &Bounds, gcp: &Gcp, compact: Option<&Compact>, theta: f64,
) -> Vec<f64> {
    let mut x_bar: Vec<f64> = gcp.x_cp.clone();
    let free: Vec<usize> = (0..x.len()).filter(|&i| gcp.free[i]).collect();
    if free.is_empty() {
        return x_bar;
    }
    let Some(mut d) = subspace_direction(x, g, gcp, compact, theta, &free) else {
        return x_bar;
    };

    // Truncate into the box, in the two stages L-BFGS-B 3.0 uses. First try the
    // plain componentwise projection; if nothing had to be clipped it is the
    // answer, and if something was, it is still the answer so long as it points
    // downhill from where the iteration began. Version 2.x went straight to the
    // backtracking below, which is a shorter step whenever the projection would
    // have done - and that difference alone cost two extra iterations per run.
    let mut clipped: bool = false;
    let mut cand: Vec<f64> = x_bar.clone();
    for (j, &i) in free.iter().enumerate() {
        let want: f64 = x_bar[i] + d[j];
        cand[i] = want.clamp(bounds.lb[i], bounds.ub[i]);
        if cand[i] != want {
            clipped = true;
        }
    }
    if !clipped {
        return cand;
    }
    // `g` is the gradient where the iteration started, so this is the slope of
    // the whole step, pinned variables included.
    let slope: f64 = dot(&sub(&cand, x), g);
    if slope <= 0.0 {
        return cand;
    }

    // Otherwise back off along one step length. The variable that binds first is
    // snapped exactly onto its bound and dropped from the direction, so the
    // scaling that follows cannot push it back off.
    let mut alpha: f64 = 1.0_f64;
    let mut binding: Option<usize> = None;
    for (j, &i) in free.iter().enumerate() {
        let dj: f64 = d[j];
        let mut limit: f64 = alpha;
        if dj < 0.0 && bounds.lb[i].is_finite() {
            let room: f64 = bounds.lb[i] - x_bar[i];
            if room >= 0.0 {
                limit = 0.0;
            } else if dj * alpha < room {
                limit = room / dj;
            }
        } else if dj > 0.0 && bounds.ub[i].is_finite() {
            let room: f64 = bounds.ub[i] - x_bar[i];
            if room <= 0.0 {
                limit = 0.0;
            } else if dj * alpha > room {
                limit = room / dj;
            }
        }
        if limit < alpha {
            alpha = limit;
            binding = Some(j);
        }
    }
    if let Some(j) = binding {
        let i: usize = free[j];
        x_bar[i] = if d[j] > 0.0 { bounds.ub[i] } else { bounds.lb[i] };
        d[j] = 0.0;
    }
    for (j, &i) in free.iter().enumerate() {
        x_bar[i] = (x_bar[i] + alpha * d[j]).clamp(bounds.lb[i], bounds.ub[i]);
    }
    x_bar
}

/// `d̂` over the free variables, before it is truncated into the box. `None`
/// when the `2m` system is singular.
fn subspace_direction(
    x: &[f64], g: &[f64], gcp: &Gcp, compact: Option<&Compact>, theta: f64, free: &[usize],
) -> Option<Vec<f64>> {
    // Rows of `Ŵ` over the free variables, built once: each is wanted three
    // times below.
    let rows: Vec<Vec<f64>> =
        compact.map_or_else(Vec::new, |k| free.iter().map(|&i: &usize| k.w_row(i)).collect());

    // r̂ = Ẑᵀ(g + θ·z_cp - W·M·c), the model's gradient at the Cauchy point
    // restricted to the free variables.
    let mc: Option<Vec<f64>> = compact.map(|k| k.m_prod(&gcp.c));
    let r: Vec<f64> = free
        .iter()
        .enumerate()
        .map(|(j, &i)| {
            let base: f64 = g[i] + theta * (gcp.x_cp[i] - x[i]);
            match mc.as_ref() {
                Some(mc) => base - dot(&rows[j], mc),
                None => base,
            }
        })
        .collect();

    // With no pairs stored B̂ is just θI, so this is the whole answer.
    let mut d: Vec<f64> = r.iter().map(|ri| -ri / theta).collect();
    let Some(k) = compact else { return Some(d) };
    let width: usize = 2 * k.m();

    // Ŵᵀr̂ and ŴᵀŴ, summed over the free rows only. `ŴᵀŴ` is symmetric, so
    // only its upper triangle is accumulated, then mirrored.
    let mut wtr: Vec<f64> = vec![0.0; width];
    let mut wtw: Mat = Mat::try_zeros(width).ok()?;
    for (j, wi) in rows.iter().enumerate() {
        axpy(r[j], wi, &mut wtr);
        for a in 0..width {
            let va: f64 = wi[a];
            if va != 0.0 {
                axpy(va, &wi[a..], &mut wtw.row_mut(a)[a..]);
            }
        }
    }
    for a in 0..width {
        for b in 0..a {
            wtw.data[a * width + b] = wtw.data[b * width + a];
        }
    }

    // N = I - (1/θ)·M·ŴᵀŴ, built a column at a time because `M` is applied to
    // vectors rather than stored.
    let mut nmat: Mat = Mat::try_zeros(width).ok()?;
    for b in 0..width {
        let col: Vec<f64> = (0..width).map(|a: usize| wtw.get(a, b)).collect();
        let mcol: Vec<f64> = k.m_prod(&col);
        (0..width).for_each(|a: usize| nmat.row_mut(a)[b] = -mcol[a] / theta);
    }
    (0..width).for_each(|a: usize| nmat.row_mut(a)[a] += 1.0);

    let u: Vec<f64> = nmat.solve(&k.m_prod(&wtr))?;
    // d̂ = -[(1/θ)·r̂ + (1/θ²)·Ŵ·u]; the first term is already in `d`.
    for (j, wi) in rows.iter().enumerate() {
        d[j] -= dot(wi, &u) / (theta * theta);
    }
    Some(d)
}

//-----------------------------------------------------------------------------#
// ---- THE L-BFGS-B DRIVER
//-----------------------------------------------------------------------------#
/// The largest step along `d` from `x` that stays inside the box, capped at the
/// line search's own ceiling.
fn max_feasible_step(x: &[f64], d: &[f64], bounds: &Bounds, ceiling: f64) -> f64 {
    let mut out: f64 = ceiling;
    for i in 0..x.len() {
        let limit: f64 = if d[i] > 0.0 && bounds.ub[i].is_finite() {
            (bounds.ub[i] - x[i]) / d[i]
        } else if d[i] < 0.0 && bounds.lb[i].is_finite() {
            (bounds.lb[i] - x[i]) / d[i]
        } else {
            continue;
        };
        if limit < out {
            out = limit;
        }
    }
    out.max(0.0)
}

/// `‖P(x - g) - x‖∞`, the projected-gradient norm the bounded convergence test
/// uses: a component pressed against its bound by the gradient counts as zero,
/// because the iterate cannot move that way. Reduces to `‖g‖∞` with no bounds,
/// and propagates NaN rather than letting `f64::max` swallow it.
fn projected_grad_norm(x: &[f64], g: &[f64], bounds: &Bounds) -> f64 {
    let mut out: f64 = 0.0_f64;
    for i in 0..x.len() {
        let gi: f64 = if g[i] < 0.0 {
            if bounds.ub[i].is_finite() { (x[i] - bounds.ub[i]).max(g[i]) } else { g[i] }
        } else if bounds.lb[i].is_finite() {
            (x[i] - bounds.lb[i]).min(g[i])
        } else {
            g[i]
        };
        let a: f64 = gi.abs();
        if a.is_nan() {
            return f64::NAN;
        }
        if a > out {
            out = a;
        }
    }
    out
}

/// Termination, in the vocabulary L-BFGS-B reports.
struct Stop {
    status: i32,
    message: &'static str,
}

const CONVERGED_PG: Stop =
    Stop { status: 0, message: "CONVERGENCE: NORM OF PROJECTED GRADIENT <= PGTOL" };
const CONVERGED_F: Stop =
    Stop { status: 0, message: "CONVERGENCE: RELATIVE REDUCTION OF F <= FACTR*EPSMCH" };
const MAXITER: Stop =
    Stop { status: 1, message: "STOP: TOTAL NO. OF ITERATIONS REACHED LIMIT" };
const MAXFUN: Stop =
    Stop { status: 1, message: "STOP: TOTAL NO. OF F,G EVALUATIONS EXCEEDS LIMIT" };
/// The line search gave up. The trailing space is deliberate: it joins a status
/// word to an empty detail.
const ABNORMAL: Stop = Stop { status: 2, message: "ABNORMAL: " };
const CALLBACK: Stop = Stop { status: 99, message: "`callback` raised `StopIteration`." };
/// `maxcor` of zero: no pairs to build `B` from. Reported the way the reference
/// implementation reports it - from its argument check, after the starting
/// point has been evaluated - as an abnormal stop rather than an exception.
const NO_MEMORY: Stop = Stop { status: 2, message: "ERROR: M <= 0" };

/// `x = xold + stp·d`, clipped back into the box. With bounds, a unit step
/// copies the subspace point `z` instead, as L-BFGS-B 3.0 does: `d` was formed
/// as `z - xold`, and `xold + (z - xold)` can round an ulp off a bound that `z`
/// sits on exactly - leaving a variable the Cauchy point pinned free by one ulp
/// on the next iteration, and an `x` reported a hair inside its bound.
fn take_step(
    x: &mut [f64], xold: &[f64], d: &[f64], stp: f64, bounds: &Bounds, z: Option<&[f64]>,
) {
    match z {
        Some(z) if stp == 1.0 => x.copy_from_slice(z),
        Some(_) => {
            for i in 0..x.len() {
                x[i] = (xold[i] + stp * d[i]).clamp(bounds.lb[i], bounds.ub[i]);
            }
        }
        None => {
            for i in 0..x.len() {
                x[i] = xold[i] + stp * d[i];
            }
        }
    }
}

/// Minimize `sf` from `x0` inside `bounds` with L-BFGS-B (Byrd et al., 1995;
/// Zhu et al., 1997; Morales and Nocedal, 2011), storing `opts.maxcor`
/// correction pairs instead of a dense inverse Hessian (Nocedal, 1980).
///
/// `x0` is clipped into `bounds` before anything else. For a free problem pass
/// `Bounds::unbounded`, and every bounded branch below collapses to the
/// unconstrained one. `callback` is called after each iteration with the
/// current point and value; returning `true` stops the run with status 99.
/// `hess_inv` is returned as the stored pairs, not a matrix.
pub fn minimize_lbfgsb<F, G, C>(
    sf: &mut ScalarFunction<F, G>, x0: &[f64], bounds: &Bounds, opts: &LbfgsbOptions,
    mut callback: C,
) -> OptimizeResult
where
    F: FnMut(&[f64]) -> f64,
    G: FnMut(&[f64], &mut Vec<f64>),
    C: FnMut(&[f64], f64) -> bool,
{
    // The line search is looser than the quasi-Newton one: L-BFGS-B expects to
    // take many inexpensive steps.
    const LS_FTOL: f64 = 1e-3;
    const LS_GTOL: f64 = 0.9;
    const LS_XTOL: f64 = 0.1;
    const STPMAX: f64 = 1e10;

    let n = x0.len();
    // Every bounded quantity below is written so that an unbounded box takes the
    // same arithmetic path it took before bounds existed.
    let cnstnd: bool = !bounds.is_unbounded();
    // `boxed` - every variable fenced on both sides - is what decides the very
    // first trial step, which is the one place the two cases differ.
    let boxed = (0..n).all(|i: usize| bounds.lb[i].is_finite() && bounds.ub[i].is_finite());
    let mut x: Vec<f64> = (0..n).map(|i: usize| x0[i].clamp(bounds.lb[i], bounds.ub[i])).collect();
    let (mut f, mut g) = {
        let (f, g) = sf.fun_and_grad(&x);
        (f, g.to_vec())
    };
    let mut memory: Memory = Memory::new(opts.maxcor);
    let mut nit: usize = 0usize;
    let mut fold: f64 = f;
    // A restart has put `x`, `f` and `g` back where the failed iteration began,
    // so the reduction test below would read a reduction of exactly zero and
    // call that convergence - turning every retry into a false success. The
    // reference implementation jumps past both tests on a restart; so does this.
    let mut restarted: bool = false;

    let stop: Stop = if opts.maxcor == 0 { NO_MEMORY } else { loop {
        // Tests at the top of the iteration, in L-BFGS-B's order: the
        // projected gradient first, then the reduction the last iteration
        // achieved. With no bounds the projected gradient is the gradient.
        if !restarted {
            if projected_grad_norm(&x, &g, bounds) <= opts.gtol {
                break CONVERGED_PG;
            }
            if nit > 0 && (fold - f) <= opts.ftol * fold.abs().max(f.abs()).max(1.0) {
                break CONVERGED_F;
            }
        }
        restarted = false;

        // With bounds, the step runs Cauchy point then subspace minimization:
        // the first decides which bounds are active, the second decides where to
        // go given that choice. Both are needed even when the Cauchy point pins
        // nothing at all - the *untruncated* subspace minimizer is then exactly
        // `x - B⁻¹g`, but if that lands outside the box the 3.0 projection
        // zeroes components and rescales, which is not the same point the line
        // search would reach by capping its step. Only a genuinely unbounded
        // problem can take the plain two-loop direction, and it must, to keep
        // the arithmetic the unbounded case was verified against.
        let theta: f64 = memory.theta();
        // With bounds the subspace point `z` is kept as well as `d = z - x`, so
        // that a unit step can land on it exactly (see `take_step`).
        let (d, z): (Vec<f64>, Option<Vec<f64>>) = if cnstnd {
            let compact: Option<Compact<'_>> = Compact::new(&memory, theta);
            let gcp: Gcp = cauchy_point(&x, &g, bounds, compact.as_ref(), theta);
            let z: Vec<f64> = subspace_min(&x, &g, bounds, &gcp, compact.as_ref(), theta);
            (sub(&z, &x), Some(z))
        } else {
            (memory.direction(&g), None)
        };
        let dnorm: f64 = norm2(&d);
        // How far the box lets the step run. Unbounded, this is the line
        // search's own ceiling, so the trial steps are the ones 6a took.
        let stpmx: f64 =
            if cnstnd { max_feasible_step(&x, &d, bounds, STPMAX) } else { STPMAX };
        // A first step of about one unit of `x`, then unit steps once the
        // memory has a scale of its own. A fully boxed problem skips the
        // scaled first step: its own bounds already set the scale.
        let mut stp: f64 = if nit == 0 && !boxed {
            (1.0 / dnorm).min(stpmx)
        } else {
            1.0_f64.min(stpmx)
        };

        let gd0: f64 = dot(&g, &d);
        if gd0 >= 0.0 {
            // Not a descent direction, which can only come from the stored
            // curvature: drop it and retry from steepest descent.
            if memory.s.is_empty() {
                break ABNORMAL;
            }
            memory.clear();
            restarted = true;
            continue;
        }

        let xold: Vec<f64> = x.clone();
        let gold: Vec<f64> = g.clone();
        fold = f;
        let mut search: StepSearch = StepSearch::new(LS_FTOL, LS_GTOL, LS_XTOL, 0.0, stpmx);
        let mut phi: f64 = f;
        let mut derphi: f64 = gd0;
        let mut evals: usize = 0usize;

        let accepted: Option<f64> = loop {
            match search.next(stp, phi, derphi) {
                StepOutcome::Evaluate(next) => {
                    // `maxls` is a hard cap on evaluations within one line
                    // search; running out is a failure, not an accepted step.
                    if evals >= opts.maxls {
                        break None;
                    }
                    stp = next;
                    take_step(&mut x, &xold, &d, stp, bounds, z.as_deref());
                    let (fx, gx) = sf.fun_and_grad(&x);
                    f = fx;
                    g.clear();
                    g.extend_from_slice(gx);
                    phi = f;
                    derphi = dot(&g, &d);
                    evals += 1;
                }
                StepOutcome::Done(alpha) => break Some(alpha),
                StepOutcome::Failed => break None,
            }
        };
        let Some(alpha) = accepted else {
            // The search found nothing usable. Go back to where the iteration
            // started and, if there is curvature to blame, forget it and try
            // again; with an empty memory there is nothing left to try.
            x.clear();
            x.extend_from_slice(&xold);
            f = fold;
            g.clear();
            g.extend_from_slice(&gold);
            if memory.s.is_empty() {
                break ABNORMAL;
            }
            memory.clear();
            restarted = true;
            continue;
        };
        // `x`, `f` and `g` already hold the accepted step unless the search
        // settled on one it had not just evaluated.
        if stp != alpha {
            stp = alpha;
            take_step(&mut x, &xold, &d, stp, bounds, z.as_deref());
            let (fx, gx) = sf.fun_and_grad(&x);
            f = fx;
            g.clear();
            g.extend_from_slice(gx);
        }

        // Keep the pair only if it carries positive curvature; without that
        // the update would not keep `H` positive definite.
        let s: Vec<f64> = x.iter().zip(&xold).map(|(xi, x0i)| xi - x0i).collect();
        let yk: Vec<f64> = g.iter().zip(&gold).map(|(gi, g0i)| gi - g0i).collect();
        if dot(&yk, &s) > EPSILON * -dot(&gold, &s) {
            memory.push(s, yk);
        }

        nit += 1;
        if callback(&x, f) {
            break CALLBACK;
        }
        if nit >= opts.maxiter {
            break MAXITER;
        }
        if sf.nfev > opts.maxfun {
            break MAXFUN;
        }
    }};

    debug_assert_eq!(x.len(), n);
    let mut res: OptimizeResult = OptimizeResult::new(x, f, nit, sf.nfev, stop.status, stop.message);
    res.jac = Some(g);
    res.njev = Some(sf.ngev);
    res.hess_inv = Some(HessInv::Lbfgs { s: memory.s, y: memory.y });
    res.lbfgsb_key_order();
    res
}
