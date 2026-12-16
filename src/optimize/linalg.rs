//-----------------------------------------------------------------------------#
// ---- CRATES (PYTHON)
//-----------------------------------------------------------------------------#
use crate::pyerr::{PMFError, PMFResult};

//-----------------------------------------------------------------------------#
// ---- CRATES (RUST)
//-----------------------------------------------------------------------------#
use crate::constants::OPTIMIZE_MAX_DENSE_ELEMS;
use crate::utils::{frexp, ldexp, two_prod, two_sum};

//-----------------------------------------------------------------------------#
// ---- DENSE LINEAR ALGEBRA FOR THE MINIMIZERS
//-----------------------------------------------------------------------------#
// Just enough vector/matrix arithmetic for `crate::optimize`: the minimizers work
// on small dense problems (n rarely beyond a few hundred), so plain row-major
// `Vec<f64>` beats pulling in a BLAS dependency.
//
// Two dot products, deliberately:
//   * `dot` is compensated (Ogita-Rump-Oishi `Dot2`): the result is as accurate
//     as one computed in double-double and rounded once, so cancellation in
//     `gᵀp`, `yᵀs` or `gᵀg` cannot flip a sign. Every quantity that *decides*
//     something - a descent direction, a curvature condition, a convergence
//     test - goes through it.
//   * `dot_fast` is the plain sum, used only inside `matvec`, where the operand
//     is already an approximation (the quasi-Newton inverse Hessian) and the
//     cost is O(n²) rather than O(n).
// Measured on this crate (release, no `target-cpu`): `dot` costs 4-9x `dot_fast`
// - 2.6 µs vs 0.6 µs at n = 1000 - which is far below the cost of the single
// Python callback that every iteration pays anyway. Building with
// `RUSTFLAGS="-C target-cpu=x86-64-v3"` closes most of that gap, because
// `two_prod`'s `mul_add` then lowers to one FMA instead of a libm call.

// RUST
//-----------------------------------------------------------------------------#
/// `a · b`, compensated. Accurate to one rounding of the exact result, and NaN
/// propagating. An overflow to `±inf` in the products falls back to the plain
/// sum, so an infinite dot stays infinite instead of turning into NaN through
/// the error terms.
pub fn dot(a: &[f64], b: &[f64]) -> f64 {
    debug_assert_eq!(a.len(), b.len());
    let Some((&a0, &b0)) = a.first().zip(b.first()) else { return 0.0 };
    let (mut p, mut s) = two_prod(a0, b0);
    for (&x, &y) in a[1..].iter().zip(&b[1..]) {
        let (h, r) = two_prod(x, y);
        let (t, q) = two_sum(p, h);
        p = t;
        s += q + r;
    }
    if s.is_finite() { p + s } else { p }
}

/// `a · b`, plain. Only for products of an already-approximate matrix, where
/// the O(n²) cost dominates and the extra digits buy nothing.
pub fn dot_fast(a: &[f64], b: &[f64]) -> f64 {
    debug_assert_eq!(a.len(), b.len());
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

/// `c - a·b`, compensated in the same way as `dot`, with `c` folded in as the
/// first term: a residual that is small next to `c` keeps its leading digits
/// instead of losing them to a final subtraction of two rounded numbers.
pub fn residual(c: f64, a: &[f64], b: &[f64]) -> f64 {
    debug_assert_eq!(a.len(), b.len());
    let mut p: f64 = c;
    let mut s: f64 = 0.0;
    for (&x, &y) in a.iter().zip(b) {
        let (h, r) = two_prod(-x, y);
        let (t, q) = two_sum(p, h);
        p = t;
        s += q + r;
    }
    if s.is_finite() { p + s } else { p }
}

/// Exact power-of-two scaling for a norm whose largest component is `m`
/// (finite, nonzero): `(x·hi)·lo` maps `m` into `[0.5, 1)`, and `ldexp(_, e)`
/// undoes it. Two factors, because `2^-e` alone overflows once `m` is
/// subnormal below `2^-1023`; each half stays inside the normal range.
fn pow2_scale(m: f64) -> (f64, f64, i32) {
    let (_, e) = frexp(m);
    (ldexp(1.0, -(e / 2)), ldexp(1.0, -(e - e / 2)), e)
}

/// Euclidean norm. Scaling is by a power of two taken from the largest
/// component, so it is exact - unlike dividing by the component itself - and
/// the sum of squares is compensated. Cannot overflow or underflow for any
/// finite input, propagates NaN, and returns `inf` if any component is `inf`.
pub fn norm2(a: &[f64]) -> f64 {
    let m: f64 = norm_inf(a);
    if m == 0.0 || !m.is_finite() {
        return m; // 0, inf or NaN: all correct as they stand
    }
    let (hi, lo, e) = pow2_scale(m);
    let mut p: f64 = 0.0;
    let mut c: f64 = 0.0;
    for &x in a {
        let t: f64 = (x * hi) * lo; // exact for every component that matters
        let (h, r) = two_prod(t, t);
        let (u, q) = two_sum(p, h);
        p = u;
        c += q + r;
    }
    let ssq: f64 = if c.is_finite() { p + c } else { p };
    ldexp(ssq.sqrt(), e) // exact
}

/// Max-norm, `max |a_i|`. NaN propagating: a NaN anywhere makes the norm NaN,
/// which is what lets the minimizers detect a diverged gradient instead of
/// silently treating it as finite.
pub fn norm_inf(a: &[f64]) -> f64 {
    let mut m: f64 = 0.0_f64;
    for &x in a {
        let v = x.abs();
        if v.is_nan() {
            return f64::NAN;
        }
        if v > m {
            m = v;
        }
    }
    m
}

/// Vector p-norm: `inf` → max, `-inf` → min, `2` → `norm2`, anything else
/// → `(Σ|a_i|^p)^(1/p)`. NaN propagating throughout.
pub fn vecnorm(a: &[f64], ord: f64) -> f64 {
    if ord == f64::INFINITY {
        norm_inf(a)
    } else if ord == f64::NEG_INFINITY {
        let mut m: f64 = f64::INFINITY;
        for &x in a {
            let v: f64 = x.abs();
            if v.is_nan() {
                return f64::NAN;
            }
            if v < m {
                m = v;
            }
        }
        m
    } else if ord == 2.0 {
        norm2(a)
    } else if ord > 0.0 {
        // Scaled exactly by a power of two, as in `norm2`: every term is then at
        // most 1 and the largest about 1, so `powf` can neither overflow nor
        // flush the sum to zero, and the root acts on a sum in `[1, n]` - which
        // keeps the rounding of `1/ord` from being amplified by a huge logarithm.
        let m: f64 = norm_inf(a);
        if m == 0.0 || !m.is_finite() {
            return m;
        }
        let (hi, lo, e) = pow2_scale(m);
        let mut p: f64 = 0.0;
        let mut c: f64 = 0.0;
        for &x in a {
            let (u, q) = two_sum(p, ((x * hi) * lo).abs().powf(ord));
            p = u;
            c += q;
        }
        let s: f64 = if c.is_finite() { p + c } else { p };
        ldexp(s.powf(1.0 / ord), e)
    } else {
        let mut p: f64 = 0.0;
        let mut c: f64 = 0.0;
        for &x in a {
            let (u, q) = two_sum(p, x.abs().powf(ord));
            p = u;
            c += q;
        }
        let s: f64 = if c.is_finite() { p + c } else { p };
        s.powf(1.0 / ord)
    }
}

/// `y ← y + alpha·x`.
pub fn axpy(alpha: f64, x: &[f64], y: &mut [f64]) {
    debug_assert_eq!(x.len(), y.len());
    y.iter_mut().zip(x).for_each(|(yi, xi)| *yi += alpha * xi);
}

/// `a - b` into a new vector.
pub fn sub(a: &[f64], b: &[f64]) -> Vec<f64> {
    a.iter().zip(b).map(|(x, y)| x - y).collect()
}

/// Square row-major matrix. Only symmetric use is needed today (BFGS inverse
/// Hessian), but nothing here assumes symmetry except `bfgs_update`.
#[derive(Debug, Clone, PartialEq)]
pub struct Mat {
    pub n: usize,
    pub data: Vec<f64>,
}

impl Mat {
    /// `n×n` identity, or an error naming the size when it would exceed
    /// `OPTIMIZE_MAX_DENSE_ELEMS`. Every dense allocation in `crate::optimize`
    /// goes through a checked constructor: a dense inverse Hessian is O(n²),
    /// so a parameter vector that is merely large (n = 100_000, from a wide
    /// frame) asks for 80 GB and would otherwise take the process down.
    pub fn try_identity(n: usize) -> PMFResult<Self> {
        let mut m: Mat = Self::try_zeros(n)?;
        (0..n).for_each(|i: usize| m.data[i * n + i] = 1.0);
        Ok(m)
    }

    pub fn try_zeros(n: usize) -> PMFResult<Self> {
        let elems: usize = n.checked_mul(n).ok_or_else(|| PMFError::value(Self::too_big_msg(n)))?;
        if elems > OPTIMIZE_MAX_DENSE_ELEMS {
            return Err(PMFError::value(Self::too_big_msg(n)));
        }
        Ok(Self { n, data: vec![0.0; elems] })
    }

    fn too_big_msg(n: usize) -> String {
        let gib: f64 = (n as f64) * (n as f64) * 8.0 / (1024.0 * 1024.0 * 1024.0);
        format!(
            "A dense {n}x{n} matrix needs {gib:.1} GiB; use a method that does \
             not form one, such as 'L-BFGS-B'."
        )
    }

    /// Build from rows; errors if not square or too large to hold densely.
    pub fn from_rows(rows: Vec<Vec<f64>>) -> PMFResult<Self> {
        let n: usize = rows.len();
        if rows.iter().any(|r: &Vec<f64>| r.len() != n) {
            return Err(PMFError::value(format!("expected a square {n}x{n} matrix")));
        }
        let mut m: Mat = Self::try_zeros(n)?;
        m.data = rows.into_iter().flatten().collect();
        Ok(m)
    }

    #[inline]
    pub fn get(&self, i: usize, j: usize) -> f64 {
        self.data[i * self.n + j]
    }

    pub fn row(&self, i: usize) -> &[f64] {
        &self.data[i * self.n..(i + 1) * self.n]
    }

    pub fn row_mut(&mut self, i: usize) -> &mut [f64] {
        &mut self.data[i * self.n..(i + 1) * self.n]
    }

    pub fn to_rows(&self) -> Vec<Vec<f64>> {
        self.data.chunks(self.n).map(<[f64]>::to_vec).collect()
    }

    /// `A·x` into `out`, which is resized as needed. The allocation-free form:
    /// a line search calls this every iteration.
    pub fn matvec_into(&self, x: &[f64], out: &mut Vec<f64>) {
        debug_assert_eq!(x.len(), self.n);
        out.clear();
        out.extend((0..self.n).map(|i: usize| dot_fast(self.row(i), x)));
    }

    /// `A·x`.
    pub fn matvec(&self, x: &[f64]) -> Vec<f64> {
        let mut out: Vec<f64> = Vec::with_capacity(self.n);
        self.matvec_into(x, &mut out);
        out
    }

    /// The lower-triangular Cholesky factor `L` with `L·Lᵀ = self`, or `None`
    /// when `self` is not positive definite. Only the lower triangle is read,
    /// so a caller that filled just that half need not mirror it first. The
    /// inner products are compensated, so a nearly singular matrix is judged on
    /// the true pivot rather than on accumulated rounding.
    #[allow(clippy::neg_cmp_op_on_partial_ord)] // `!(a > b)` sends NaN down this branch on purpose
    pub fn cholesky(&self) -> Option<Mat> {
        let n: usize = self.n;
        let mut l: Mat = Mat::try_zeros(n).ok()?;
        for i in 0..n {
            for j in 0..=i {
                let sum: f64 = residual(self.get(i, j), &l.row(i)[..j], &l.row(j)[..j]);
                if i == j {
                    if !(sum > 0.0) {
                        return None;
                    }
                    l.row_mut(i)[j] = sum.sqrt();
                } else {
                    let pivot: f64 = l.get(j, j);
                    l.row_mut(i)[j] = sum / pivot;
                }
            }
        }
        Some(l)
    }

    /// Solves `L·out = b` in place, `self` being a lower-triangular factor.
    pub fn solve_lower(&self, b: &mut [f64]) {
        for i in 0..self.n {
            let sum: f64 = residual(b[i], &self.row(i)[..i], &b[..i]);
            b[i] = sum / self.get(i, i);
        }
    }

    /// Solves `Lᵀ·out = b` in place, `self` being a lower-triangular factor.
    /// The sum walks down a column, so it cannot borrow a row as a slice; it
    /// is the loop of `residual` written out longhand.
    #[allow(clippy::needless_range_loop)] // the index walks several arrays in lockstep
    pub fn solve_upper_transposed(&self, b: &mut [f64]) {
        let n: usize = self.n;
        for i in (0..n).rev() {
            let mut p: f64 = b[i];
            let mut s: f64 = 0.0;
            for k in (i + 1)..n {
                let (h, r) = two_prod(-self.get(k, i), b[k]);
                let (t, q) = two_sum(p, h);
                p = t;
                s += q + r;
            }
            let sum: f64 = if s.is_finite() { p + s } else { p };
            b[i] = sum / self.get(i, i);
        }
    }

    /// Solves `self·out = b` by Gaussian elimination with partial pivoting and
    /// one step of iterative refinement, or `None` when `self` is singular.
    /// Meant for the small square systems the limited-memory methods raise -
    /// `2m` on a side, so 20 at the default `maxcor`, whatever `n` is.
    pub fn solve(&self, b: &[f64]) -> Option<Vec<f64>> {
        let n: usize = self.n;
        // PA = LU, the unit-lower multipliers stored below the diagonal and the
        // row exchanges in `perm`, so the refinement step can reuse the factors.
        let mut lu: Vec<f64> = self.data.clone();
        let mut perm: Vec<usize> = (0..n).collect();
        for col in 0..n {
            let pivot: usize = (col..n)
                .max_by(|&r, &s| lu[r * n + col].abs().total_cmp(&lu[s * n + col].abs()))?;
            if lu[pivot * n + col] == 0.0 {
                return None;
            }
            if pivot != col {
                (0..n).for_each(|k: usize| lu.swap(col * n + k, pivot * n + k));
                perm.swap(col, pivot);
            }
            let diag: f64 = lu[col * n + col];
            for r in (col + 1)..n {
                let factor: f64 = lu[r * n + col] / diag;
                lu[r * n + col] = factor;
                if factor == 0.0 {
                    continue;
                }
                for k in (col + 1)..n {
                    lu[r * n + k] -= factor * lu[col * n + k];
                }
            }
        }

        let lu_solve = |rhs: &[f64]| -> Vec<f64> {
            let mut y: Vec<f64> = perm.iter().map(|&p: &usize| rhs[p]).collect();
            for i in 0..n {
                let v: f64 = residual(y[i], &lu[i * n..i * n + i], &y[..i]);
                y[i] = v;
            }
            for i in (0..n).rev() {
                let v: f64 = residual(y[i], &lu[i * n + i + 1..(i + 1) * n], &y[i + 1..]);
                y[i] = v / lu[i * n + i];
            }
            y
        };

        let mut x: Vec<f64> = lu_solve(b);
        // One step of iterative refinement. The residual `b - A·x` is exactly
        // what plain elimination gets wrong, so it is formed in compensated
        // arithmetic; solving for the correction recovers the digits the
        // factorization lost to growth and cancellation (Higham, 2002, §12.1).
        let r: Vec<f64> = (0..n).map(|i: usize| residual(b[i], self.row(i), &x)).collect();
        let dx: Vec<f64> = lu_solve(&r);
        if dx.iter().all(|v: &f64| v.is_finite()) {
            x.iter_mut().zip(&dx).for_each(|(xi, di)| *xi += di);
        }
        Some(x)
    }

    /// `true` when `self` is symmetric and positive definite, which for a
    /// quasi-Newton inverse Hessian is the property that makes its step a
    /// descent direction.
    pub fn is_positive_definite(&self) -> bool {
        let n: usize = self.n;
        for i in 0..n {
            for j in 0..i {
                if self.get(i, j) != self.get(j, i) {
                    return false;
                }
            }
        }
        self.cholesky().is_some()
    }

    /// `true` when the rows are linearly independent, by Gaussian elimination
    /// with partial pivoting and a scaled tolerance. A direction set that is
    /// rank deficient leaves some directions unexplored, which is worth a
    /// warning but not an error.
    pub fn is_full_rank(&self) -> bool {
        let n: usize = self.n;
        let mut a: Vec<f64> = self.data.clone();
        let scale: f64 = a.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
        if scale == 0.0 {
            return n == 0;
        }
        let tol: f64 = n as f64 * f64::EPSILON * scale;
        for col in 0..n {
            // Pivot on the largest remaining entry in this column.
            let (pivot, value) = (col..n)
                .map(|r: usize| (r, a[r * n + col].abs()))
                .fold((col, 0.0), |best: (usize, f64), cur: (usize, f64)| if cur.1 > best.1 { cur } else { best });
            if value <= tol {
                return false;
            }
            if pivot != col {
                for k in 0..n {
                    a.swap(col * n + k, pivot * n + k);
                }
            }
            for r in (col + 1)..n {
                let factor: f64 = a[r * n + col] / a[col * n + col];
                for k in col..n {
                    a[r * n + k] -= factor * a[col * n + k];
                }
            }
        }
        true
    }

    /// In-place BFGS update of an inverse-Hessian approximation `H`:
    ///
    /// `H+ = (I - ρ s yᵀ) H (I - ρ y sᵀ) + ρ s sᵀ`,  `ρ = 1 / (yᵀs)`,
    ///
    /// expanded (for symmetric `H`) to the O(n²) form
    /// `H+ = H - ρ (s (Hy)ᵀ + (Hy) sᵀ) + (ρ² yᵀHy + ρ) s sᵀ`.
    ///
    /// Applied as `H+ = H - (s uᵀ + u sᵀ)` with `u = ρ·Hy - (c/2)·s`, row by row:
    /// entry (j, i) adds the same two products as entry (i, j) in the other
    /// order, so `H` stays *exactly* symmetric however far the iteration runs,
    /// and a later Cholesky or eigenvalue check cannot fail on drift that is
    /// pure rounding. `yᵀHy` is compensated, since it scales the whole update.
    pub fn bfgs_update(&mut self, s: &[f64], y: &[f64], rho: f64, hy_buf: &mut Vec<f64>) {
        let n: usize = self.n;
        self.matvec_into(y, hy_buf);
        let c: f64 = rho * rho * dot(y, hy_buf) + rho;
        // Folded into one vector, the update is the symmetric rank-2
        // `H+ = H - (s uᵀ + u sᵀ)` with `u = ρ·Hy - (c/2)·s`: two products and two
        // subtractions per entry. Entry (j, i) computes `s_j·u_i + u_j·s_i`, the
        // same two products as entry (i, j) added in the other order, and IEEE
        // addition and multiplication are commutative - so walking whole rows
        // keeps `H` exactly symmetric while touching memory contiguously.
        let half_c: f64 = 0.5 * c;
        let u: &mut Vec<f64> = hy_buf;
        u.iter_mut().zip(s).for_each(|(ui, &si)| *ui = rho * *ui - half_c * si);
        for (row, (&si, &ui)) in self.data.chunks_exact_mut(n).zip(s.iter().zip(u.iter())) {
            for ((h, &sj), &uj) in row.iter_mut().zip(s).zip(u.iter()) {
                *h -= si * uj + ui * sj;
            }
        }
    }
}
