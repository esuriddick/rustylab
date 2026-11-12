//-----------------------------------------------------------------------------#
// ---- CRATES (PYTHON)
//-----------------------------------------------------------------------------#
use crate::pyerr::{PMFError, PMFResult};

//-----------------------------------------------------------------------------#
// ---- CRATES (RUST)
//-----------------------------------------------------------------------------#
use rayon::prelude::*;
use crate::constants::BVP_PAR_MIN_WORK;
use crate::integrate::bvp::band::{Band, BandLu};
use crate::integrate::ode::scalar::{Lu, Mat, Scalar};
use crate::utils::{in_pool, Complex64};

//-----------------------------------------------------------------------------#
// ---- THE PROBLEM, AS THE SOLVER SEES IT
//-----------------------------------------------------------------------------#
// `y' = f(x, y, p) + S·y/(x - a)` on `[a, b]`, `bc(y(a), y(b), p) = 0`, with
// `n` components and `k` unknown parameters. Values at several points travel
// point by point: `y[j·n + i]` is component `i` at point `j`; a Jacobian is
// one row-major `n×n` (or `n×k`) block per point.

// RUST
//-----------------------------------------------------------------------------#
/// What the solver needs from the problem. Every call takes all its points
/// at once.
pub trait BvpSystem<S: Scalar> {
    /// `f(x_j, y_j, p)` at every point.
    fn fun(&mut self, x: &[f64], y: &[S], p: &[S]) -> PMFResult<Vec<S>>;
    /// `∂f/∂y` and `∂f/∂p` at every point, where `f0` is `f` there.
    fn fun_jac(&mut self, x: &[f64], y: &[S], p: &[S], f0: &[S]) -> PMFResult<(Vec<S>, Vec<S>)>;
    /// `bc(ya, yb, p)`, `n + k` residuals.
    fn bc(&mut self, ya: &[S], yb: &[S], p: &[S]) -> PMFResult<Vec<S>>;
    /// `∂bc/∂ya`, `∂bc/∂yb` (`(n+k)×n`) and `∂bc/∂p` (`(n+k)×k`), where `r0`
    /// is `bc` there.
    fn bc_jac(&mut self, ya: &[S], yb: &[S], p: &[S], r0: &[S]) -> PMFResult<(Vec<S>, Vec<S>, Vec<S>)>;
    /// One line of the progress report.
    fn say(&mut self, line: &str) -> PMFResult<()>;
}

/// The forward-difference increment's factor, `sqrt(eps)`.
const FD_STEP: f64 = 1.4901161193847656e-8;

/// `v + δ` for `δ = FD_STEP·(1 + |v|)`, and the increment the sum actually
/// holds, which is what the difference is divided by.
#[inline]
fn bump<S: Scalar>(v: S) -> (S, f64) {
    let up: S = v + S::re(FD_STEP * (1.0 + v.abs()));
    (up, (up - v).to_c().re)
}

/// `∂f/∂y` and `∂f/∂p` by forward differences: one evaluation of `f` at all
/// points per component of `y` (point `j`'s values depend only on `y_j`), and
/// one per parameter.
pub fn fd_fun_jac<S: Scalar, Y: BvpSystem<S> + ?Sized>(
    sys: &mut Y, x: &[f64], y: &[S], p: &[S], f0: &[S], n: usize, k: usize,
) -> PMFResult<(Vec<S>, Vec<S>)> {
    let m: usize = x.len();
    let mut jy: Vec<S> = vec![S::ZERO; m * n * n];
    let mut work: Vec<S> = y.to_vec();
    let mut steps: Vec<f64> = vec![0.0; m];
    for c in 0..n {
        for j in 0..m {
            let (up, h) = bump(y[j * n + c]);
            work[j * n + c] = up;
            steps[j] = h;
        }
        let f1: Vec<S> = sys.fun(x, &work, p)?;
        for j in 0..m {
            work[j * n + c] = y[j * n + c];
            let inv: f64 = 1.0 / steps[j];
            for i in 0..n {
                jy[j * n * n + i * n + c] = (f1[j * n + i] - f0[j * n + i]).scale(inv);
            }
        }
    }
    let mut jp: Vec<S> = vec![S::ZERO; m * n * k];
    let mut pw: Vec<S> = p.to_vec();
    for l in 0..k {
        let (up, h) = bump(p[l]);
        pw[l] = up;
        let f1: Vec<S> = sys.fun(x, y, &pw)?;
        pw[l] = p[l];
        let inv: f64 = 1.0 / h;
        for j in 0..m {
            for i in 0..n {
                jp[j * n * k + i * k + l] = (f1[j * n + i] - f0[j * n + i]).scale(inv);
            }
        }
    }
    Ok((jy, jp))
}

/// `∂bc/∂ya`, `∂bc/∂yb` and `∂bc/∂p` by forward differences, one evaluation
/// per variable.
pub fn fd_bc_jac<S: Scalar, Y: BvpSystem<S> + ?Sized>(
    sys: &mut Y, ya: &[S], yb: &[S], p: &[S], r0: &[S], n: usize, k: usize,
) -> PMFResult<(Vec<S>, Vec<S>, Vec<S>)> {
    let rows: usize = n + k;
    let mut column = |which: usize, l: usize| -> PMFResult<(Vec<S>, f64)> {
        let (mut a, mut b, mut q): (Vec<S>, Vec<S>, Vec<S>) = (ya.to_vec(), yb.to_vec(), p.to_vec());
        let v: &mut S = match which {
            0 => &mut a[l],
            1 => &mut b[l],
            _ => &mut q[l],
        };
        let (up, h) = bump(*v);
        *v = up;
        Ok((sys.bc(&a, &b, &q)?, h))
    };
    let mut out: [Vec<S>; 3] = [vec![S::ZERO; rows * n], vec![S::ZERO; rows * n], vec![S::ZERO; rows * k]];
    for (which, width) in [(0usize, n), (1, n), (2, k)] {
        for l in 0..width {
            let (r1, h) = column(which, l)?;
            let inv: f64 = 1.0 / h;
            for r in 0..rows {
                out[which][r * width + l] = (r1[r] - r0[r]).scale(inv);
            }
        }
    }
    let [da, db, dp] = out;
    Ok((da, db, dp))
}

//-----------------------------------------------------------------------------#
// ---- THE SINGULAR TERM
//-----------------------------------------------------------------------------#
// With `S·y/(x - a)` present, a smooth solution needs `S·y(a) = 0`, and then
// the term tends to `S·y'(a)` at `a`, so `y'(a) = (I - S)⁻¹·f(a, y(a), p)`
// (Shampine, Muir & Xu, 2006). The solver uses that value at `a` and keeps
// `y(a)` in the null space of `S` by projecting it there - with the
// orthogonal projector `B = I - Σ q·qᴴ` over an orthonormal basis `q` of the
// conjugated rows of `S` - after every change.

// RUST
//-----------------------------------------------------------------------------#
/// The singular term's matrices, row-major `n×n`.
pub struct Singular<S> {
    a: f64,
    s: Vec<S>,
    /// `(I - S)⁻¹`.
    d: Vec<S>,
    /// The projector onto the null space of `S`.
    b: Vec<S>,
}

impl<S: Scalar> Singular<S> {
    /// The term for `S` at `x = a`, or `None` when `I - S` is singular.
    pub fn new(a: f64, s: Vec<S>, n: usize) -> Option<Self> {
        // (I - S)⁻¹, column by column
        let mut ims: Mat<S> = Mat::zeros(n);
        for i in 0..n {
            for j in 0..n {
                let v: S = if i == j { S::ONE - s[i * n + j] } else { S::ZERO - s[i * n + j] };
                ims.set(i, j, v);
            }
        }
        let lu: Lu<S> = Lu::new(ims);
        let mut d: Vec<S> = vec![S::ZERO; n * n];
        for j in 0..n {
            let mut e: Vec<S> = vec![S::ZERO; n];
            e[j] = S::ONE;
            lu.solve(&mut e);
            for i in 0..n {
                d[i * n + j] = e[i];
            }
        }
        if d.iter().any(|v: &S| !v.finite()) {
            return None;
        }
        // An orthonormal basis of the conjugated rows of S, by modified
        // Gram-Schmidt applied twice; a row whose remainder is at rounding
        // level of the largest row adds nothing
        let conj = |z: Complex64| Complex64::new(z.re, -z.im);
        let row = |i: usize| -> Vec<Complex64> { (0..n).map(|j: usize| conj(s[i * n + j].to_c())).collect() };
        let norm = |v: &[Complex64]| -> f64 { v.iter().fold(0.0, |acc: f64, z: &Complex64| acc.hypot(z.norm())) };
        let big: f64 = (0..n).map(|i: usize| norm(&row(i))).fold(0.0, f64::max);
        let floor: f64 = n as f64 * f64::EPSILON * big;
        let mut basis: Vec<Vec<Complex64>> = vec![];
        for i in 0..n {
            let mut v: Vec<Complex64> = row(i);
            for _ in 0..2 {
                for q in &basis {
                    let dot: Complex64 = q.iter().zip(&v).fold(Complex64::new(0.0, 0.0), |acc: Complex64, (&a, &b): (&Complex64, &Complex64)| acc + conj(a) * b);
                    for (vi, &qi) in v.iter_mut().zip(q) {
                        *vi = *vi - dot * qi;
                    }
                }
            }
            let len: f64 = norm(&v);
            if big > 0.0 && len > floor {
                basis.push(v.into_iter().map(|z: Complex64| Complex64::new(z.re / len, z.im / len)).collect());
            }
        }
        let mut b: Vec<S> = vec![S::ZERO; n * n];
        for i in 0..n {
            for j in 0..n {
                let mut v: Complex64 = Complex64::new(if i == j { 1.0 } else { 0.0 }, 0.0);
                for q in &basis {
                    v = v - q[i] * conj(q[j]);
                }
                b[i * n + j] = S::from_c(v);
            }
        }
        Some(Self { a, s, d, b })
    }

    /// `M·v` for a row-major `n×n` `M`.
    fn apply(m: &[S], v: &[S], n: usize) -> Vec<S> {
        (0..n).map(|i: usize| (0..n).fold(S::ZERO, |acc: S, j: usize| acc + m[i * n + j] * v[j])).collect()
    }

    /// `y_0` projected onto the null space of `S`.
    fn project(&self, y: &mut [S], n: usize) {
        let v: Vec<S> = Self::apply(&self.b, &y[..n], n);
        y[..n].copy_from_slice(&v);
    }

    /// `f` at every point turned into the full right-hand side.
    fn rhs(&self, x: &[f64], y: &[S], f: &mut [S], n: usize) {
        for (j, &xj) in x.iter().enumerate() {
            let fj: &mut [S] = &mut f[j * n..(j + 1) * n];
            if xj == self.a {
                let v: Vec<S> = Self::apply(&self.d, fj, n);
                fj.copy_from_slice(&v);
            } else {
                let sy: Vec<S> = Self::apply(&self.s, &y[j * n..(j + 1) * n], n);
                let inv: f64 = 1.0 / (xj - self.a);
                for (o, v) in fj.iter_mut().zip(sy) {
                    *o = *o + v.scale(inv);
                }
            }
        }
    }

    /// `f`'s Jacobians at every point turned into the full right-hand side's.
    fn jac(&self, x: &[f64], jy: &mut [S], jp: &mut [S], n: usize, k: usize) {
        for (j, &xj) in x.iter().enumerate() {
            let by: &mut [S] = &mut jy[j * n * n..(j + 1) * n * n];
            if xj == self.a {
                let my: Vec<S> = matmul(&self.d, by, n, n);
                by.copy_from_slice(&my);
                let bp: &mut [S] = &mut jp[j * n * k..(j + 1) * n * k];
                let mp: Vec<S> = matmul(&self.d, bp, n, k);
                bp.copy_from_slice(&mp);
            } else {
                let inv: f64 = 1.0 / (xj - self.a);
                for (o, &s) in by.iter_mut().zip(&self.s) {
                    *o = *o + s.scale(inv);
                }
            }
        }
    }
}

/// `A·B` for row-major `A` (`n×n`) and `B` (`n×c`).
fn matmul<S: Scalar>(a: &[S], b: &[S], n: usize, c: usize) -> Vec<S> {
    let mut out: Vec<S> = vec![S::ZERO; n * c];
    for i in 0..n {
        for t in 0..n {
            let av: S = a[i * n + t];
            if av.abs() == 0.0 {
                continue;
            }
            for j in 0..c {
                out[i * c + j] = out[i * c + j] + av * b[t * c + j];
            }
        }
    }
    out
}

/// The problem's dimensions and its singular term.
pub struct Setup<'a, S> {
    pub n: usize,
    pub k: usize,
    pub singular: Option<&'a Singular<S>>,
}

impl<S: Scalar> Setup<'_, S> {
    /// The full right-hand side at every point: `f`, and `f` with the singular
    /// term.
    fn rhs<Y: BvpSystem<S> + ?Sized>(&self, sys: &mut Y, x: &[f64], y: &[S], p: &[S]) -> PMFResult<(Vec<S>, Vec<S>)> {
        let raw: Vec<S> = sys.fun(x, y, p)?;
        let mut full: Vec<S> = raw.clone();
        if let Some(s) = self.singular {
            s.rhs(x, y, &mut full, self.n);
        }
        Ok((raw, full))
    }

    fn project(&self, y: &mut [S]) {
        if let Some(s) = self.singular {
            s.project(y, self.n);
        }
    }
}

//-----------------------------------------------------------------------------#
// ---- COLLOCATION
//-----------------------------------------------------------------------------#
// The solution is a C¹ piecewise cubic: on `[x_i, x_{i+1}]`, width `h`, the
// cubic Hermite interpolant of `y_i, y_{i+1}` and the slopes `f_i, f_{i+1}`.
// Asking it to satisfy the ODE at the midpoint too gives, with
//
//     y_mid = (y_i + y_{i+1})/2 - h/8·(f_{i+1} - f_i),
//
// the residual `y_{i+1} - y_i - h/6·(f_i + 4·f(x_mid, y_mid) + f_{i+1})`: the
// three-stage Lobatto IIIA formula, of order 4, with the cubic as its
// continuous extension (Kierzenka & Shampine, 2001). These `n·(m-1)`
// equations and the `n + k` boundary conditions are solved for the `n·m`
// values at the nodes and the `k` parameters.

// RUST
//-----------------------------------------------------------------------------#
/// The collocation and boundary residuals at an iterate, with what they were
/// computed from.
#[derive(Debug, Clone)]
pub struct Residual<S> {
    /// `f` at the nodes, and the full right-hand side there.
    pub f_raw: Vec<S>,
    pub f: Vec<S>,
    /// The midpoints, `y_mid`, and `f` and the full right-hand side there.
    xm: Vec<f64>,
    ym: Vec<S>,
    fm_raw: Vec<S>,
    fm: Vec<S>,
    /// `n` per interval.
    col: Vec<S>,
    pub bc: Vec<S>,
}

impl<S: Scalar> Residual<S> {
    fn finite(&self) -> bool {
        let ok = |v: &[S]| v.iter().all(|z: &S| z.finite());
        ok(&self.f) && ok(&self.fm) && ok(&self.col) && ok(&self.bc)
    }

    /// The largest collocation residual relative to `h·(1 + |f_mid|)`: the
    /// continuous residual at the midpoint is `3/2·col/h`.
    fn col_max(&self, x: &[f64], n: usize) -> f64 {
        let mut worst: f64 = 0.0;
        for i in 0..x.len() - 1 {
            let h: f64 = x[i + 1] - x[i];
            for c in 0..n {
                let ix: usize = i * n + c;
                worst = worst.max(self.col[ix].abs() / (h * (1.0 + self.fm[ix].abs())));
            }
        }
        worst
    }

    pub fn bc_max(&self) -> f64 {
        self.bc.iter().fold(0.0, |acc: f64, v: &S| acc.max(v.abs()))
    }
}

/// The residuals at `(y, p)` on the mesh `x`.
fn residual<S: Scalar, Y: BvpSystem<S> + ?Sized>(
    sys: &mut Y, su: &Setup<'_, S>, x: &[f64], y: &[S], p: &[S],
) -> PMFResult<Residual<S>> {
    let (n, m): (usize, usize) = (su.n, x.len());
    let (f_raw, f) = su.rhs(sys, x, y, p)?;
    let xm: Vec<f64> = (0..m - 1).map(|i: usize| x[i] + 0.5 * (x[i + 1] - x[i])).collect();
    let mut ym: Vec<S> = vec![S::ZERO; n * (m - 1)];
    for i in 0..m - 1 {
        let h: f64 = x[i + 1] - x[i];
        for c in 0..n {
            let (a, b): (usize, usize) = (i * n + c, (i + 1) * n + c);
            ym[a] = (y[a] + y[b]).scale(0.5) - (f[b] - f[a]).scale(h / 8.0);
        }
    }
    let (fm_raw, fm) = su.rhs(sys, &xm, &ym, p)?;
    let mut col: Vec<S> = vec![S::ZERO; n * (m - 1)];
    for i in 0..m - 1 {
        let h: f64 = x[i + 1] - x[i];
        for c in 0..n {
            let (a, b): (usize, usize) = (i * n + c, (i + 1) * n + c);
            col[a] = y[b] - y[a] - (f[a] + f[b] + fm[a].scale(4.0)).scale(h / 6.0);
        }
    }
    let bc: Vec<S> = sys.bc(&y[..n], &y[(m - 1) * n..], p)?;
    Ok(Residual { f_raw, f, xm, ym, fm_raw, fm, col, bc })
}

/// One interval's derivatives of its collocation residual: by `y_i` (`a`),
/// by `y_{i+1}` (`b`), both `n×n`, and by `p` (`c`, `n×k`).
struct Blocks<S> {
    a: Vec<S>,
    b: Vec<S>,
    c: Vec<S>,
}

/// The derivatives of every collocation residual, or `None` when some are
/// not finite. With `J`, `K` the full right-hand side's Jacobians by `y` and
/// `p`, and `M_± = I/2 ± h/8·J_{i,i+1}` the derivatives of `y_mid`:
///
///     a = -I - h/6·J_i - 2h/3·J_mid·M_+
///     b =  I - h/6·J_{i+1} - 2h/3·J_mid·M_-
///     c = -h/6·(K_i + K_{i+1}) - 2h/3·(K_mid + J_mid·h/8·(K_i - K_{i+1}))
fn blocks<S: Scalar, Y: BvpSystem<S> + ?Sized>(
    sys: &mut Y, su: &Setup<'_, S>, x: &[f64], y: &[S], p: &[S], res: &Residual<S>,
) -> PMFResult<Option<Vec<Blocks<S>>>> {
    let (n, k, m): (usize, usize, usize) = (su.n, su.k, x.len());
    // Nodes and midpoints in one call
    let xs: Vec<f64> = x.iter().chain(&res.xm).copied().collect();
    let ys: Vec<S> = y.iter().chain(&res.ym).copied().collect();
    let fs: Vec<S> = res.f_raw.iter().chain(&res.fm_raw).copied().collect();
    let (mut jy, mut jp) = sys.fun_jac(&xs, &ys, p, &fs)?;
    if let Some(s) = su.singular {
        s.jac(&xs, &mut jy, &mut jp, n, k);
    }
    if jy.iter().chain(&jp).any(|v: &S| !v.finite()) {
        return Ok(None);
    }
    let (nn, nk): (usize, usize) = (n * n, n * k);
    let one = |i: usize| -> Blocks<S> {
        let h: f64 = x[i + 1] - x[i];
        let (ji, jn, jm): (&[S], &[S], &[S]) = (
            &jy[i * nn..(i + 1) * nn], &jy[(i + 1) * nn..(i + 2) * nn], &jy[(m + i) * nn..(m + i + 1) * nn],
        );
        let (ki, kn, km): (&[S], &[S], &[S]) = (
            &jp[i * nk..(i + 1) * nk], &jp[(i + 1) * nk..(i + 2) * nk], &jp[(m + i) * nk..(m + i + 1) * nk],
        );
        let half = |r: usize, c: usize| -> f64 { if r == c { 0.5 } else { 0.0 } };
        let mut mp: Vec<S> = vec![S::ZERO; nn];
        let mut mm: Vec<S> = vec![S::ZERO; nn];
        for r in 0..n {
            for c in 0..n {
                mp[r * n + c] = S::re(half(r, c)) + ji[r * n + c].scale(h / 8.0);
                mm[r * n + c] = S::re(half(r, c)) - jn[r * n + c].scale(h / 8.0);
            }
        }
        let jmp: Vec<S> = matmul(jm, &mp, n, n);
        let jmm: Vec<S> = matmul(jm, &mm, n, n);
        let mut a: Vec<S> = vec![S::ZERO; nn];
        let mut b: Vec<S> = vec![S::ZERO; nn];
        for r in 0..n {
            for c in 0..n {
                let ix: usize = r * n + c;
                let id: f64 = if r == c { 1.0 } else { 0.0 };
                a[ix] = S::re(-id) - ji[ix].scale(h / 6.0) - jmp[ix].scale(2.0 * h / 3.0);
                b[ix] = S::re(id) - jn[ix].scale(h / 6.0) - jmm[ix].scale(2.0 * h / 3.0);
            }
        }
        let mut c: Vec<S> = vec![S::ZERO; nk];
        if k > 0 {
            let dmid: Vec<S> = ki.iter().zip(kn).map(|(&u, &v): (&S, &S)| (u - v).scale(h / 8.0)).collect();
            let jd: Vec<S> = matmul(jm, &dmid, n, k);
            for ix in 0..nk {
                c[ix] = S::ZERO - (ki[ix] + kn[ix]).scale(h / 6.0) - (km[ix] + jd[ix]).scale(2.0 * h / 3.0);
            }
        }
        Blocks { a, b, c }
    };
    let work: usize = (m - 1).saturating_mul(nn * (n + k).max(1));
    let out: Vec<Blocks<S>> = if work >= BVP_PAR_MIN_WORK {
        in_pool(|| (0..m - 1).into_par_iter().map(one).collect())
    } else {
        (0..m - 1).map(one).collect()
    };
    Ok(Some(out))
}

//-----------------------------------------------------------------------------#
// ---- THE LINEAR SYSTEM
//-----------------------------------------------------------------------------#
// Each Newton step solves `J·Δ = -r`. Taken node by node - the unknowns of
// node `j`, then the residuals of interval `j` - `J` is banded except for the
// boundary conditions, which tie the first node to the last. Two layouts
// make it banded:
//
// * separated conditions (each depends on `ya` or on `yb`, not both): those
//   on `ya` alone go first and those on `yb` last, and every node carries a
//   copy `q_j` of the parameters, with `q_{j+1} - q_j = 0` among interval
//   `j`'s rows; `w = n + k` unknowns per node;
// * otherwise every node also carries a copy `c_j` of `y_0`, with
//   `c_0 - y_0 = 0` first and `c_{j+1} - c_j = 0` per interval, and all the
//   conditions go last, reading `ya` from `c_{m-1}`; `w = 2n + k`.
//
// The copies change nothing about the solution (Ascher, Mattheij & Russell,
// 1995, Sec. 1.4) and every row then reaches only its own node and the next:
// both bandwidths are below `2w`, and the band is factored with partial
// pivoting in `O(m·w³)`.

// RUST
//-----------------------------------------------------------------------------#
/// Where rows and unknowns go.
struct Layout {
    separated: bool,
    /// Unknowns per node.
    w: usize,
    /// Boundary conditions placed first and last.
    left: Vec<usize>,
    right: Vec<usize>,
    kl: usize,
    ku: usize,
}

impl Layout {
    fn new<S: Scalar>(n: usize, k: usize, da: &[S], db: &[S]) -> Self {
        let rows: usize = n + k;
        let uses = |d: &[S], r: usize| d[r * n..(r + 1) * n].iter().any(|v: &S| v.abs() != 0.0);
        let separated: bool = (0..rows).all(|r: usize| !(uses(da, r) && uses(db, r)));
        let (left, right): (Vec<usize>, Vec<usize>) = if separated {
            (0..rows).partition(|&r: &usize| !uses(db, r))
        } else {
            (vec![], (0..rows).collect())
        };
        let w: usize = if separated { n + k } else { 2 * n + k };
        let mut lay: Layout = Layout { separated, w, left, right, kl: 0, ku: 0 };
        // The bandwidths, from the entries of a two-node system: every
        // interval sits the same way relative to its nodes
        let zeros = |len: usize| vec![S::ZERO; len];
        let blk: Vec<Blocks<S>> = vec![Blocks { a: zeros(n * n), b: zeros(n * n), c: zeros(n * k) }];
        let (za, zb, zp): (Vec<S>, Vec<S>, Vec<S>) = (zeros(rows * n), zeros(rows * n), zeros(rows * k));
        let (mut kl, mut ku): (usize, usize) = (0, 0);
        lay.place(n, k, 2, &blk, (&za, &zb, &zp), &mut |r: usize, c: usize, _: S| {
            kl = kl.max(r.saturating_sub(c));
            ku = ku.max(c.saturating_sub(r));
        });
        (lay.kl, lay.ku) = (kl, ku);
        lay
    }

    /// Rows before the first interval's.
    fn lead(&self, n: usize) -> usize {
        if self.separated { self.left.len() } else { n }
    }

    /// Offset of the parameters' copy within a node.
    fn q0(&self, n: usize) -> usize {
        if self.separated { n } else { 2 * n }
    }

    /// Every entry of `J`, by `(row, column, value)`.
    fn place<S: Scalar>(
        &self, n: usize, k: usize, m: usize, blk: &[Blocks<S>], bcj: (&[S], &[S], &[S]),
        sink: &mut impl FnMut(usize, usize, S),
    ) {
        let (da, db, dp) = bcj;
        let (w, q0, lead): (usize, usize, usize) = (self.w, self.q0(n), self.lead(n));
        let (one, neg): (S, S) = (S::ONE, S::ZERO - S::ONE);
        // First rows
        if self.separated {
            for (r, &row) in self.left.iter().enumerate() {
                for c in 0..n {
                    sink(r, c, da[row * n + c]);
                }
                for l in 0..k {
                    sink(r, q0 + l, dp[row * k + l]);
                }
            }
        } else {
            for s in 0..n {
                sink(s, s, neg);
                sink(s, n + s, one);
            }
        }
        // Each interval: collocation, then the copies carried forward
        for (i, bl) in blk.iter().enumerate().take(m - 1) {
            let (row0, col0, col1): (usize, usize, usize) = (lead + i * w, i * w, (i + 1) * w);
            for r in 0..n {
                for c in 0..n {
                    sink(row0 + r, col0 + c, bl.a[r * n + c]);
                    sink(row0 + r, col1 + c, bl.b[r * n + c]);
                }
                for l in 0..k {
                    sink(row0 + r, col0 + q0 + l, bl.c[r * k + l]);
                }
            }
            if !self.separated {
                for s in 0..n {
                    sink(row0 + n + s, col0 + n + s, neg);
                    sink(row0 + n + s, col1 + n + s, one);
                }
            }
            for l in 0..k {
                sink(row0 + q0 + l, col0 + q0 + l, neg);
                sink(row0 + q0 + l, col1 + q0 + l, one);
            }
        }
        // Last rows
        let (row0, col0): (usize, usize) = (lead + (m - 1) * w, (m - 1) * w);
        for (r, &row) in self.right.iter().enumerate() {
            for c in 0..n {
                sink(row0 + r, col0 + c, db[row * n + c]);
                if !self.separated {
                    sink(row0 + r, col0 + n + c, da[row * n + c]);
                }
            }
            for l in 0..k {
                sink(row0 + r, col0 + q0 + l, dp[row * k + l]);
            }
        }
    }

    /// `-r` in this layout's row order.
    fn rhs<S: Scalar>(&self, n: usize, m: usize, res: &Residual<S>) -> Vec<S> {
        let (w, lead): (usize, usize) = (self.w, self.lead(n));
        let mut z: Vec<S> = vec![S::ZERO; m * w];
        if self.separated {
            for (r, &row) in self.left.iter().enumerate() {
                z[r] = S::ZERO - res.bc[row];
            }
        }
        for i in 0..m - 1 {
            for c in 0..n {
                z[lead + i * w + c] = S::ZERO - res.col[i * n + c];
            }
        }
        let row0: usize = lead + (m - 1) * w;
        for (r, &row) in self.right.iter().enumerate() {
            z[row0 + r] = S::ZERO - res.bc[row];
        }
        z
    }

    /// `(Δy, Δp)`, laid end to end, from the solution in this layout.
    fn unpack<S: Scalar>(&self, n: usize, k: usize, m: usize, z: &[S]) -> Vec<S> {
        let mut out: Vec<S> = Vec::with_capacity(n * m + k);
        for j in 0..m {
            out.extend_from_slice(&z[j * self.w..j * self.w + n]);
        }
        let q0: usize = self.q0(n);
        out.extend_from_slice(&z[q0..q0 + k]);
        out
    }
}

/// `J` factored, with its layout.
struct Factored<S> {
    lay: Layout,
    lu: BandLu<S>,
}

impl<S: Scalar> Factored<S> {
    /// The Newton step `-J⁻¹·r`, as `(Δy, Δp)`.
    fn step(&self, n: usize, k: usize, m: usize, res: &Residual<S>) -> Vec<S> {
        let mut z: Vec<S> = self.lay.rhs(n, m, res);
        self.lu.solve(&mut z);
        self.lay.unpack(n, k, m, &z)
    }
}

/// What forming and factoring `J` came to.
enum Jacobian<S> {
    Ready(Factored<S>),
    /// `J` is singular.
    Singular,
    /// Some derivative is not finite.
    NotFinite,
}

fn factor<S: Scalar, Y: BvpSystem<S> + ?Sized>(
    sys: &mut Y, su: &Setup<'_, S>, x: &[f64], y: &[S], p: &[S], res: &Residual<S>,
) -> PMFResult<Jacobian<S>> {
    let (n, k, m): (usize, usize, usize) = (su.n, su.k, x.len());
    let Some(blk) = blocks(sys, su, x, y, p, res)? else {
        return Ok(Jacobian::NotFinite);
    };
    let (da, db, dp) = sys.bc_jac(&y[..n], &y[(m - 1) * n..], p, &res.bc)?;
    if da.iter().chain(&db).chain(&dp).any(|v: &S| !v.finite()) {
        return Ok(Jacobian::NotFinite);
    }
    let lay: Layout = Layout::new(n, k, &da, &db);
    let mut band: Band<S> = Band::zeros(m * lay.w, lay.kl, lay.ku);
    lay.place(n, k, m, &blk, (&da, &db, &dp), &mut |r: usize, c: usize, v: S| band.set(r, c, v));
    Ok(match BandLu::new(band) {
        Ok(lu) => Jacobian::Ready(Factored { lay, lu }),
        Err(_) => Jacobian::Singular,
    })
}

//-----------------------------------------------------------------------------#
// ---- DAMPED NEWTON
//-----------------------------------------------------------------------------#
// The step `Δ = -J⁻¹·r` is damped by `λ ≤ 1` until the natural criterion
// `‖J⁻¹·r(u + λΔ)‖²`, with the same `J`, falls to `(1 - 2σλ)·‖Δ‖²`: this
// measures progress in the unknowns rather than the residuals, so it does
// not depend on how the equations are scaled (Deuflhard's affine-invariant
// test; Ascher, Mattheij & Russell, 1995, Sec. 8.2). The test's own solve
// is the next step, so when a full step contracts fast `J` is kept for it.
//
// The iteration has converged when every collocation residual is a small
// fraction of the tolerance, relative to `h·(1 + |f|)`, and every boundary
// residual is below `bc_tol`; or when a full step is at rounding level.

// RUST
//-----------------------------------------------------------------------------#
/// `σ` of the sufficient-decrease test.
const SIGMA: f64 = 0.2;
/// The factor that shrinks `λ`.
const TAU: f64 = 0.5;
/// The smallest `λ` tried.
const LAMBDA_MIN: f64 = 0.01;
/// Accepted steps per solve of the collocation system.
const NEWTON_MAX_ITER: usize = 8;
/// A full step whose criterion falls by this factor (in norm) keeps `J`.
const KEEP_JAC: f64 = 0.25;
/// The collocation residuals Newton aims for, as a fraction of `tol`.
const NEWTON_TOL: f64 = 1e-2;

/// How a solve of the collocation system ended.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Newton {
    Converged,
    Singular,
    /// No convergence in `NEWTON_MAX_ITER` steps, or no acceptable step; the
    /// last accepted iterate is kept.
    Failed,
}

/// The tolerances.
#[derive(Debug, Clone, Copy)]
pub struct Tols {
    pub tol: f64,
    pub bc_tol: f64,
}

fn sum_sq<S: Scalar>(v: &[S]) -> f64 {
    v.iter().map(|z: &S| z.abs() * z.abs()).sum()
}

fn max_abs<S: Scalar>(v: &[S]) -> f64 {
    v.iter().fold(0.0, |acc: f64, z: &S| acc.max(z.abs()))
}

/// Solve the collocation system on the mesh `x` from `(y, p)`, whose
/// residuals `res` holds; all three are updated to the last accepted iterate.
fn newton<S: Scalar, Y: BvpSystem<S> + ?Sized>(
    sys: &mut Y, su: &Setup<'_, S>, x: &[f64], y: &mut Vec<S>, p: &mut Vec<S>, res: &mut Residual<S>, tols: Tols,
) -> PMFResult<Newton> {
    let (n, k, m): (usize, usize, usize) = (su.n, su.k, x.len());
    let nm: usize = n * m;
    let col_tol: f64 = NEWTON_TOL * tols.tol;
    let col_ok = |r: &Residual<S>| r.col_max(x, n) <= col_tol;
    let bc_ok = |r: &Residual<S>| r.bc.iter().all(|v: &S| v.abs() < tols.bc_tol);
    if !res.finite() {
        return Ok(Newton::Failed);
    }
    let mut iters: usize = 0;
    loop {
        if col_ok(res) && bc_ok(res) {
            return Ok(Newton::Converged);
        }
        if iters >= NEWTON_MAX_ITER {
            return Ok(Newton::Failed);
        }
        let fac: Factored<S> = match factor(sys, su, x, y, p, res)? {
            Jacobian::Ready(f) => f,
            Jacobian::Singular => return Ok(Newton::Singular),
            Jacobian::NotFinite => return Ok(Newton::Failed),
        };
        let mut step: Vec<S> = fac.step(n, k, m, res);
        if step.iter().any(|v: &S| !v.finite()) {
            return Ok(Newton::Singular);
        }
        let mut cost: f64 = sum_sq(&step);
        let mut fresh: bool = true;
        loop {
            let mut lambda: f64 = 1.0;
            let accepted = loop {
                let mut yt: Vec<S> = y.iter().zip(&step[..nm]).map(|(&a, &d): (&S, &S)| a + d.scale(lambda)).collect();
                let pt: Vec<S> = p.iter().zip(&step[nm..]).map(|(&a, &d): (&S, &S)| a + d.scale(lambda)).collect();
                su.project(&mut yt);
                let rt: Residual<S> = residual(sys, su, x, &yt, &pt)?;
                if rt.finite() {
                    let st: Vec<S> = fac.step(n, k, m, &rt);
                    let ct: f64 = sum_sq(&st);
                    if ct.is_finite() && ct <= (1.0 - 2.0 * SIGMA * lambda) * cost {
                        break Some((yt, pt, rt, st, ct, lambda));
                    }
                }
                lambda *= TAU;
                if lambda < LAMBDA_MIN {
                    break None;
                }
            };
            iters += 1;
            let Some((yt, pt, rt, st, ct, lam)) = accepted else {
                if fresh {
                    return Ok(Newton::Failed);
                }
                // An old J may simply be out of date: form it again
                break;
            };
            (*y, *p, *res) = (yt, pt, rt);
            let size: f64 = max_abs(y).max(max_abs(p));
            let at_rounding: bool = lam == 1.0 && max_abs(&st) <= 8.0 * f64::EPSILON * (1.0 + size);
            if (col_ok(res) && bc_ok(res)) || at_rounding {
                return Ok(Newton::Converged);
            }
            if iters >= NEWTON_MAX_ITER {
                return Ok(Newton::Failed);
            }
            if lam == 1.0 && ct <= KEEP_JAC * KEEP_JAC * cost {
                (step, cost, fresh) = (st, ct, false);
                continue;
            }
            break;
        }
    }
}

//-----------------------------------------------------------------------------#
// ---- RESIDUAL CONTROL AND THE MESH
//-----------------------------------------------------------------------------#
// Once the collocation system is solved, the cubic `s(x)` is checked against
// the ODE itself: on each interval the RMS of the relative residual
// `(s' - f(x, s))/(1 + |f|)` must be at most `tol`, by the 5-point Lobatto
// rule. The residual vanishes at the nodes, where the slopes are `f`, which
// leaves the midpoint, of weight `16/45` relative to the interval, and
// `x_mid ± h/2·sqrt(3/7)`, each of weight `49/180`:
// `rms² = 16/45·|r_mid|² + 49/180·(|r_1|² + |r_2|²)` (Kierzenka & Shampine,
// 2001, who leave out the division by `h`). At the midpoint `s = y_mid` and
// `s' = 3/2·col/h + f_mid`, so `r_mid = 3/2·col/h` comes from the collocation
// residual without another evaluation of `f`, and without the cancellation
// of `s' - f`. It is small only when the collocation system is solved, which
// a last iterate that Newton stopped short at need not be.
//
// An interval over `tol` is split in two, or in three when it is at or over
// `100·tol`. When Newton stops short of its tolerance, its last iterate is
// judged the same way, as SciPy does. New nodes take their values from the
// cubic.
//
// A residual that is not finite - at the points where the cubic is checked,
// or on a refined mesh - ends the solve with an error. Such an interval can
// be neither judged nor safely refined: splitting it puts nodes where `fun`
// fails, and leaving it, as SciPy does, reports success with a NaN in
// `rms_residuals`.

// RUST
//-----------------------------------------------------------------------------#
/// Residuals at or above this multiple of `tol` split an interval in three.
const SPLIT3: f64 = 100.0;
/// The iteration from which boundary residuals still above `bc_tol`, on a
/// mesh that needs no more nodes, end the solve, as in SciPy.
const BC_MAX_ITER: usize = 10;

/// The cubic on an interval of width `h` at `s ∈ [0, 1]`, from the end values
/// and slopes; with `d`, its derivative too. Written as
/// `y_a + h01·(y_b - y_a) + h·(h10·f_a + h11·f_b)`, using `h00 = 1 - h01`,
/// with the basis in factored form: no basis function cancels on `(0, 1)`,
/// and a large, nearly constant component loses no more than the rounding
/// of its own size.
#[allow(clippy::too_many_arguments)]
fn hermite<S: Scalar>(ya: &[S], yb: &[S], fa: &[S], fb: &[S], h: f64, s: f64, out: &mut [S], d: Option<&mut [S]>) {
    let t: f64 = 1.0 - s;
    let (h01, h10, h11): (f64, f64, f64) = (s * s * (3.0 - 2.0 * s), s * t * t, -(s * s * t));
    for c in 0..out.len() {
        out[c] = ya[c] + (yb[c] - ya[c]).scale(h01) + (fa[c].scale(h10) + fb[c].scale(h11)).scale(h);
    }
    if let Some(d) = d {
        let (g01, g10, g11): (f64, f64, f64) = (6.0 * s * t / h, t * (1.0 - 3.0 * s), s * (3.0 * s - 2.0));
        for c in 0..d.len() {
            d[c] = (yb[c] - ya[c]).scale(g01) + fa[c].scale(g10) + fb[c].scale(g11);
        }
    }
}

/// The RMS relative residual of the cubic on every interval, from `res`, the
/// residuals at `(y, p)`.
fn rms_residuals<S: Scalar, Y: BvpSystem<S> + ?Sized>(
    sys: &mut Y, su: &Setup<'_, S>, x: &[f64], y: &[S], p: &[S], res: &Residual<S>,
) -> PMFResult<Vec<f64>> {
    let (n, m): (usize, usize) = (su.n, x.len());
    let f: &[S] = &res.f;
    let r: f64 = 0.5 * (3.0f64 / 7.0).sqrt();
    let at: [f64; 2] = [0.5 - r, 0.5 + r];
    let pts: usize = 2 * (m - 1);
    let mut xs: Vec<f64> = vec![0.0; pts];
    let mut ys: Vec<S> = vec![S::ZERO; pts * n];
    let mut ds: Vec<S> = vec![S::ZERO; pts * n];
    for i in 0..m - 1 {
        let h: f64 = x[i + 1] - x[i];
        let (ya, yb, fa, fb) = (&y[i * n..(i + 1) * n], &y[(i + 1) * n..(i + 2) * n], &f[i * n..(i + 1) * n], &f[(i + 1) * n..(i + 2) * n]);
        for (t, &s) in at.iter().enumerate() {
            let j: usize = 2 * i + t;
            xs[j] = x[i] + s * h;
            let (yo, dout): (&mut [S], &mut [S]) = (&mut ys[j * n..(j + 1) * n], &mut ds[j * n..(j + 1) * n]);
            hermite(ya, yb, fa, fb, h, s, yo, Some(dout));
        }
    }
    let (_, fs) = su.rhs(sys, &xs, &ys, p)?;
    Ok((0..m - 1)
        .map(|i: usize| {
            let mut side: f64 = 0.0;
            for j in [2 * i, 2 * i + 1] {
                for c in 0..n {
                    let ix: usize = j * n + c;
                    let rel: f64 = (ds[ix] - fs[ix]).abs() / (1.0 + fs[ix].abs());
                    side += rel * rel;
                }
            }
            let scale: f64 = 1.5 / (x[i + 1] - x[i]);
            let mut mid: f64 = 0.0;
            for c in 0..n {
                let ix: usize = i * n + c;
                let rel: f64 = res.col[ix].abs() * scale / (1.0 + res.fm[ix].abs());
                mid += rel * rel;
            }
            (16.0 / 45.0 * mid + 49.0 / 180.0 * side).sqrt()
        })
        .collect())
}

/// The mesh with `add[i]` equally spaced nodes put into interval `i`, the
/// values there taken from the cubic.
fn insert<S: Scalar>(x: &[f64], y: &[S], f: &[S], n: usize, add: &[usize]) -> (Vec<f64>, Vec<S>) {
    let m: usize = x.len();
    let total: usize = m + add.iter().sum::<usize>();
    let mut nx: Vec<f64> = Vec::with_capacity(total);
    let mut ny: Vec<S> = Vec::with_capacity(total * n);
    let mut buf: Vec<S> = vec![S::ZERO; n];
    for i in 0..m - 1 {
        nx.push(x[i]);
        ny.extend_from_slice(&y[i * n..(i + 1) * n]);
        let h: f64 = x[i + 1] - x[i];
        for q in 1..=add[i] {
            let s: f64 = q as f64 / (add[i] + 1) as f64;
            nx.push(x[i] + s * h);
            hermite(&y[i * n..(i + 1) * n], &y[(i + 1) * n..(i + 2) * n], &f[i * n..(i + 1) * n], &f[(i + 1) * n..(i + 2) * n], h, s, &mut buf, None);
            ny.extend_from_slice(&buf);
        }
    }
    nx.push(x[m - 1]);
    ny.extend_from_slice(&y[(m - 1) * n..]);
    (nx, ny)
}

//-----------------------------------------------------------------------------#
// ---- THE SOLVER
//-----------------------------------------------------------------------------#

// RUST
//-----------------------------------------------------------------------------#
pub const MESSAGES: [&str; 4] = [
    "The solver converged to the requested tolerance.",
    "The maximum number of mesh nodes was exceeded.",
    "A singular Jacobian was encountered when solving the collocation system.",
    "The boundary conditions could not be satisfied to `bc_tol` within 10 iterations.",
];

/// The options.
#[derive(Debug, Clone, Copy)]
pub struct Options {
    pub tols: Tols,
    pub max_nodes: usize,
    pub verbose: u8,
}

/// What `solve` found.
pub struct Outcome<S> {
    pub x: Vec<f64>,
    pub y: Vec<S>,
    pub p: Vec<S>,
    /// The full right-hand side at the nodes: the cubic's slopes.
    pub yp: Vec<S>,
    pub rms: Vec<f64>,
    pub niter: usize,
    pub status: usize,
}

/// `v` as Python's `{:.2e}` writes it (`1.64e-04`, `0.00e+00`), so the
/// verbose report reads as SciPy's does.
fn sci(v: f64) -> String {
    if v.is_nan() {
        return "nan".into();
    }
    let s: String = format!("{v:.2e}");
    match s.split_once('e') {
        Some((mant, exp)) => {
            let (sign, digits): (char, &str) = match exp.strip_prefix('-') {
                Some(d) => ('-', d),
                None => ('+', exp),
            };
            format!("{mant}e{sign}{digits:0>2}")
        }
        None => s,
    }
}

/// The largest of `r`, or NaN if any is: `f64::max` would skip it.
fn largest(r: &[f64]) -> f64 {
    r.iter().fold(0.0, |a: f64, &b: &f64| if a.is_nan() || b.is_nan() { f64::NAN } else { a.max(b) })
}

fn row(cells: [String; 5]) -> String {
    cells.iter().map(|c: &String| format!("{c:^15}")).collect::<String>().trim_end().to_string()
}

/// Solve the problem from the mesh `x` and the guesses `y`, `p`.
pub fn solve<S: Scalar, Y: BvpSystem<S> + ?Sized>(
    sys: &mut Y, su: &Setup<'_, S>, mut x: Vec<f64>, mut y: Vec<S>, mut p: Vec<S>, opts: Options,
) -> PMFResult<Outcome<S>> {
    let n: usize = su.n;
    let tol: f64 = opts.tols.tol;
    su.project(&mut y);
    let mut res: Residual<S> = residual(sys, su, &x, &y, &p)?;
    if !res.finite() {
        return Err(PMFError::value("`fun` or `bc` returned values that are not finite at the initial guess."));
    }
    if opts.verbose >= 2 {
        sys.say(&row(["Iteration", "Max residual", "Max BC residual", "Total nodes", "Nodes added"].map(String::from)))?;
    }
    let mut niter: usize = 0;
    let mut rms: Option<Vec<f64>> = None;
    let status: usize = loop {
        let outcome: Newton = newton(sys, su, &x, &mut y, &mut p, &mut res, opts.tols)?;
        niter += 1;
        let m: usize = x.len();
        let add: Vec<usize> = match outcome {
            Newton::Singular => break 2,
            // Solved, or stopped short (always at a finite iterate): as SciPy
            // does, the residual control decides the mesh from the last iterate
            Newton::Converged | Newton::Failed => {
                let r: Vec<f64> = rms_residuals(sys, su, &x, &y, &p, &res)?;
                if r.iter().any(|v: &f64| !v.is_finite()) {
                    return Err(PMFError::value(format!(
                        "`fun` returned values that are not finite where the residual is checked, on the mesh of {m} nodes at iteration {niter}."
                    )));
                }
                let worst: f64 = largest(&r);
                let add: Vec<usize> = r.iter().map(|&v: &f64| match v {
                    v if v <= tol => 0,
                    v if v < SPLIT3 * tol => 1,
                    _ => 2,
                }).collect();
                let done: bool = add.iter().all(|&a: &usize| a == 0);
                if opts.verbose >= 2 {
                    // As SciPy: the nodes the mesh had, and in brackets the
                    // nodes that would have gone over `max_nodes`
                    let added: usize = add.iter().sum();
                    let shown: String = if m + added > opts.max_nodes { format!("({added})") } else { added.to_string() };
                    sys.say(&row([niter.to_string(), sci(worst), sci(res.bc_max()), m.to_string(), shown]))?;
                }
                // `rms` is kept only while it describes `y`: not across the
                // solve that a `continue` starts
                if done {
                    if res.bc_max() <= opts.tols.bc_tol {
                        rms = Some(r);
                        break 0;
                    }
                    if niter >= BC_MAX_ITER {
                        rms = Some(r);
                        break 3;
                    }
                    continue;
                }
                rms = Some(r);
                add
            }
        };
        if m + add.iter().sum::<usize>() > opts.max_nodes {
            break 1;
        }
        (x, y) = insert(&x, &y, &res.f, n, &add);
        su.project(&mut y);
        res = residual(sys, su, &x, &y, &p)?;
        if !res.finite() {
            return Err(PMFError::value(format!(
                "`fun` or `bc` returned values that are not finite on the mesh of {} nodes refined at iteration {niter}.",
                x.len()
            )));
        }
        rms = None;
    };
    let rms: Vec<f64> = match rms {
        Some(r) => r,
        None => rms_residuals(sys, su, &x, &y, &p, &res)?,
    };
    if opts.verbose >= 1 {
        let worst: f64 = largest(&rms);
        sys.say(MESSAGES[status])?;
        sys.say(&format!(
            "{} {niter} iterations, with {} nodes. Largest relative residual {}, largest boundary residual {}.",
            if status == 0 { "Solved in" } else { "Stopped after" }, x.len(), sci(worst), sci(res.bc_max())
        ))?;
    }
    Ok(Outcome { yp: res.f, x, y, p, rms, niter, status })
}
