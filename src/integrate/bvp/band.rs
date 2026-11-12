//-----------------------------------------------------------------------------#
// ---- CRATES (RUST)
//-----------------------------------------------------------------------------#
use crate::integrate::ode::scalar::Scalar;

//-----------------------------------------------------------------------------#
// ---- BANDED MATRICES
//-----------------------------------------------------------------------------#
// The collocation system of `solve_bvp` is banded once its rows and unknowns
// are ordered node by node (see `collocation.rs`), so it is factored by
// Gaussian elimination with partial pivoting confined to the band: `O(N·b²)`
// work and `O(N·b)` storage for order `N` and bandwidth `b`, against `O(N³)`
// and `O(N²)` dense.
//
// Storage is by columns, each holding the `kl` subdiagonals, the diagonal,
// the `ku` superdiagonals and `kl` more rows above them, which row
// interchanges fill in: `U` then has `kl + ku` superdiagonals. This is the
// layout of LINPACK's and LAPACK's banded routines (Golub & Van Loan,
// *Matrix Computations*, 4th ed., Sec. 4.3).

// RUST
//-----------------------------------------------------------------------------#
/// A square matrix of order `n` with `kl` subdiagonals and `ku`
/// superdiagonals, column by column, with room for the fill-in of pivoting.
#[derive(Debug, Clone)]
pub struct Band<S> {
    n: usize,
    kl: usize,
    ku: usize,
    /// Stored entries per column, `2·kl + ku + 1`.
    ld: usize,
    ab: Vec<S>,
}

impl<S: Scalar> Band<S> {
    pub fn zeros(n: usize, kl: usize, ku: usize) -> Self {
        let ld: usize = 2 * kl + ku + 1;
        Self { n, kl, ku, ld, ab: vec![S::ZERO; ld * n] }
    }

    /// Where `A[i, j]` is stored; `j - kl - ku <= i <= j + kl`.
    #[inline]
    fn at(&self, i: usize, j: usize) -> usize {
        j * self.ld + self.kl + self.ku + i - j
    }

    /// `A[i, j] = v`, inside the band.
    #[inline]
    pub fn set(&mut self, i: usize, j: usize, v: S) {
        assert!(i <= j + self.kl && j <= i + self.ku, "entry ({i}, {j}) lies outside the band");
        let ix: usize = self.at(i, j);
        self.ab[ix] = v;
    }
}

/// `P·A = L·U` of a banded matrix: `L` unit lower triangular with `kl`
/// subdiagonals (its multipliers in place of the eliminated entries, applied
/// with the interchanges in order), `U` upper triangular with `kl + ku`
/// superdiagonals.
#[derive(Debug, Clone)]
pub struct BandLu<S> {
    a: Band<S>,
    piv: Vec<usize>,
}

impl<S: Scalar> BandLu<S> {
    /// The factorization, or the column at which every candidate pivot was
    /// exactly zero (or not finite): the matrix is singular.
    pub fn new(mut a: Band<S>) -> Result<Self, usize> {
        let (n, kl, ku): (usize, usize, usize) = (a.n, a.kl, a.ku);
        let ld: usize = a.ld;
        let mut piv: Vec<usize> = (0..n).collect();
        // The last column any row so far reaches into, after interchanges
        let mut ju: usize = 0;
        for (j, slot) in piv.iter_mut().enumerate() {
            let km: usize = kl.min(n - 1 - j);
            // Column `j`, rows `j..=j+km`, is contiguous from `A[j, j]`
            let col: usize = a.at(j, j);
            let (mut p, mut best): (usize, f64) = (0, -1.0);
            for r in 0..=km {
                let v: f64 = a.ab[col + r].abs();
                if v > best {
                    (p, best) = (r, v);
                }
            }
            if best == 0.0 || !a.ab[col + p].finite() {
                return Err(j);
            }
            let p: usize = j + p;
            *slot = p;
            ju = ju.max((p + ku).min(n - 1));
            if p != j {
                for c in j..=ju {
                    let (x, y): (usize, usize) = (a.at(j, c), a.at(p, c));
                    a.ab.swap(x, y);
                }
            }
            let inv: S = S::ONE / a.ab[col];
            for r in 1..=km {
                a.ab[col + r] = a.ab[col + r] * inv;
            }
            // The update of columns `j+1..=ju`, rows `j+1..=j+km`; within a
            // column those rows are contiguous too
            for c in j + 1..=ju {
                let u: S = a.ab[a.at(j, c)];
                if u.abs() == 0.0 {
                    continue;
                }
                let base: usize = c * ld + kl + ku + j - c;
                for r in 1..=km {
                    a.ab[base + r] = a.ab[base + r] - a.ab[col + r] * u;
                }
            }
        }
        Ok(Self { a, piv })
    }

    /// `A⁻¹·b`, in place.
    pub fn solve(&self, b: &mut [S]) {
        let a: &Band<S> = &self.a;
        let (n, kl, ku): (usize, usize, usize) = (a.n, a.kl, a.ku);
        // L, with the interchanges in the order they were made
        for j in 0..n {
            let p: usize = self.piv[j];
            if p != j {
                b.swap(p, j);
            }
            let bj: S = b[j];
            if bj.abs() == 0.0 {
                continue;
            }
            let col: usize = a.at(j, j);
            for r in 1..=kl.min(n - 1 - j) {
                b[j + r] = b[j + r] - a.ab[col + r] * bj;
            }
        }
        // U, by columns from the last
        for j in (0..n).rev() {
            let col: usize = a.at(j, j);
            let bj: S = b[j] / a.ab[col];
            b[j] = bj;
            if bj.abs() == 0.0 {
                continue;
            }
            let lo: usize = j.saturating_sub(kl + ku);
            for (off, bi) in b[lo..j].iter_mut().enumerate() {
                *bi = *bi - a.ab[col - (j - lo - off)] * bj;
            }
        }
    }
}
