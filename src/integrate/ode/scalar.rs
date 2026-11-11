//-----------------------------------------------------------------------------#
// ---- CRATES (RUST)
//-----------------------------------------------------------------------------#
use rayon::prelude::*;
use std::ops::{Add, Div, Mul, Sub};
use crate::constants::{ODE_LU_PAR_MIN_N, ODE_LU_PAR_MIN_ROWS, ODE_VEC_CHUNK, ODE_VEC_PAR_MIN_N};
use crate::optimize::pycall::PyNumber;
use crate::utils::{in_pool, Complex64};

//-----------------------------------------------------------------------------#
// ---- REAL AND COMPLEX STATES
//-----------------------------------------------------------------------------#
// Every solver but LSODA runs on real or complex states alike, as SciPy's do.
// The solvers are written once over `Scalar`, which `f64` and `Complex64`
// implement; only the size of a value (`abs`, the modulus) and the way it
// crosses into Python differ.

// RUST
//-----------------------------------------------------------------------------#
/// A state component: `f64` or `Complex64`.
pub trait Scalar:
    PyNumber + Copy + Send + Sync + 'static + std::fmt::Debug
    + Add<Output = Self> + Sub<Output = Self> + Mul<Output = Self> + Div<Output = Self>
{
    const ZERO: Self;
    const ONE: Self;
    /// The real number `x`.
    fn re(x: f64) -> Self;
    /// `self·k`.
    fn scale(self, k: f64) -> Self;
    /// `|self|`, the modulus.
    fn abs(self) -> f64;
    /// Whether every part is finite.
    fn finite(self) -> bool;
    /// As a complex number.
    fn to_c(self) -> Complex64;
    /// From a complex number; a real state keeps the real part.
    fn from_c(z: Complex64) -> Self;
}

impl Scalar for f64 {
    const ZERO: f64 = 0.0;
    const ONE: f64 = 1.0;
    #[inline]
    fn re(x: f64) -> f64 {
        x
    }
    #[inline]
    fn scale(self, k: f64) -> f64 {
        self * k
    }
    #[inline]
    fn abs(self) -> f64 {
        f64::abs(self)
    }
    #[inline]
    fn finite(self) -> bool {
        self.is_finite()
    }
    #[inline]
    fn to_c(self) -> Complex64 {
        Complex64::new(self, 0.0)
    }
    #[inline]
    fn from_c(z: Complex64) -> f64 {
        z.re
    }
}

impl Scalar for Complex64 {
    const ZERO: Complex64 = Complex64::new(0.0, 0.0);
    const ONE: Complex64 = Complex64::new(1.0, 0.0);
    #[inline]
    fn re(x: f64) -> Complex64 {
        Complex64::new(x, 0.0)
    }
    #[inline]
    fn scale(self, k: f64) -> Complex64 {
        Complex64::new(self.re * k, self.im * k)
    }
    #[inline]
    fn abs(self) -> f64 {
        self.norm()
    }
    #[inline]
    fn finite(self) -> bool {
        self.is_finite()
    }
    #[inline]
    fn to_c(self) -> Complex64 {
        self
    }
    #[inline]
    fn from_c(z: Complex64) -> Complex64 {
        z
    }
}

/// `base + h·Σ_j w_j·x_j` over `terms = [(x_j, w_j)]`, or `h·Σ_j w_j·x_j`
/// without a `base`, each of length `n`. Each component is summed in the
/// order of `terms` and then scaled, exactly as a run of `y += w·x` passes
/// would, but the work goes chunk by chunk, so a chunk of the result stays in
/// cache while every term streams past it once; long vectors are split over
/// the crate pool, which cannot change any value.
pub fn lincomb<S: Scalar>(base: Option<&[S]>, h: f64, terms: &[(&[S], f64)], n: usize) -> Vec<S> {
    let mut out: Vec<S> = vec![S::ZERO; n];
    let fill = |(c, chunk): (usize, &mut [S])| {
        let lo: usize = c * ODE_VEC_CHUNK;
        let hi: usize = lo + chunk.len();
        for &(x, w) in terms {
            for (o, &v) in chunk.iter_mut().zip(&x[lo..hi]) {
                *o = *o + v.scale(w);
            }
        }
        match base {
            Some(b) => {
                for (o, &bv) in chunk.iter_mut().zip(&b[lo..hi]) {
                    *o = bv + o.scale(h);
                }
            }
            None if h != 1.0 => {
                for o in chunk.iter_mut() {
                    *o = o.scale(h);
                }
            }
            None => {}
        }
    };
    if n >= ODE_VEC_PAR_MIN_N {
        in_pool(|| out.par_chunks_mut(ODE_VEC_CHUNK).enumerate().for_each(fill));
    } else {
        out.chunks_mut(ODE_VEC_CHUNK).enumerate().for_each(fill);
    }
    out
}

/// `sqrt(mean((|x_i| / scale_i)²))`, the norm every step-size controller
/// here measures errors in. An empty vector has norm zero.
///
/// One pass in the common case: a plain sum of squares is as accurate as a
/// rescaled one whenever it is finite and far enough above the underflow
/// threshold that terms lost to underflow cannot reach its last bit. Only
/// otherwise are the ratios scaled by the largest first, as `hypot` does.
pub fn rms<S: Scalar>(x: &[S], scale: &[f64]) -> f64 {
    let n: usize = x.len();
    if n == 0 {
        return 0.0;
    }
    let s: f64 = x.iter().zip(scale).map(|(v, sc): (&S, &f64)| {
        let r: f64 = v.abs() / sc;
        r * r
    }).sum();
    if s.is_finite() && s >= n as f64 * (f64::MIN_POSITIVE / f64::EPSILON) {
        return (s / n as f64).sqrt();
    }
    rms_scaled(x, scale)
}

/// `rms` with every ratio scaled by the largest, for sums that over- or
/// underflow; inf and NaN pass through as they are.
fn rms_scaled<S: Scalar>(x: &[S], scale: &[f64]) -> f64 {
    let n: usize = x.len();
    let ratio = |i: usize| -> f64 { x[i].abs() / scale[i] };
    let big: f64 = (0..n).map(ratio).fold(0.0, f64::max);
    if big == 0.0 || !big.is_finite() {
        // Zero; or inf/NaN, which the plain sum passes on as they are
        let s: f64 = (0..n).map(|i: usize| ratio(i).powi(2)).sum();
        return (s / n as f64).sqrt();
    }
    let inv: f64 = 1.0 / big;
    let s: f64 = (0..n).map(|i: usize| (ratio(i) * inv).powi(2)).sum();
    big * (s / n as f64).sqrt()
}

/// The same norm over several vectors laid end to end.
pub fn rms_many<S: Scalar>(xs: &[Vec<S>], scale: &[f64]) -> f64 {
    let n: usize = xs.iter().map(Vec::len).sum();
    if n == 0 {
        return 0.0;
    }
    let ratios = || xs.iter().flat_map(|x: &Vec<S>| x.iter().zip(scale).map(|(v, s): (&S, &f64)| v.abs() / s));
    let s: f64 = ratios().map(|r: f64| r * r).sum();
    if s.is_finite() && s >= n as f64 * (f64::MIN_POSITIVE / f64::EPSILON) {
        return (s / n as f64).sqrt();
    }
    let big: f64 = ratios().fold(0.0, f64::max);
    if big == 0.0 || !big.is_finite() {
        return (ratios().map(|r: f64| r * r).sum::<f64>() / n as f64).sqrt();
    }
    let inv: f64 = 1.0 / big;
    big * (ratios().map(|r: f64| (r * inv).powi(2)).sum::<f64>() / n as f64).sqrt()
}

//-----------------------------------------------------------------------------#
// ---- DENSE MATRICES
//-----------------------------------------------------------------------------#
/// A square matrix, row-major.
#[derive(Debug, Clone)]
pub struct Mat<S> {
    pub n: usize,
    pub data: Vec<S>,
}

impl<S: Scalar> Mat<S> {
    pub fn zeros(n: usize) -> Self {
        Self { n, data: vec![S::ZERO; n * n] }
    }

    #[inline]
    pub fn get(&self, i: usize, j: usize) -> S {
        self.data[i * self.n + j]
    }

    #[inline]
    pub fn set(&mut self, i: usize, j: usize, v: S) {
        self.data[i * self.n + j] = v;
    }

    /// `shift·I - k·self`, in the scalar type `T` the factorization needs:
    /// the iteration matrices of the implicit methods all have this form.
    pub fn shifted<T: Scalar>(&self, shift: T, k: f64) -> Mat<T> {
        let n: usize = self.n;
        let mut out: Mat<T> = Mat::zeros(n);
        for i in 0..n {
            for j in 0..n {
                let v: T = T::from_c(self.get(i, j).to_c().scale(-k));
                out.data[i * n + j] = if i == j { shift + v } else { v };
            }
        }
        out
    }

    /// `self·x`.
    pub fn matvec(&self, x: &[S]) -> Vec<S> {
        (0..self.n)
            .map(|i: usize| {
                let row: &[S] = &self.data[i * self.n..(i + 1) * self.n];
                row.iter().zip(x).fold(S::ZERO, |acc: S, (&a, &b): (&S, &S)| acc + a * b)
            })
            .collect()
    }
}

/// An LU factorization with partial pivoting, `P·A = L·U`, the unit lower
/// triangle and `U` stored together. A zero pivot is kept as it is: solving
/// then gives infinities or NaNs, which the Newton iterations read as
/// divergence and answer with a smaller step, as they would any other failure.
#[derive(Debug, Clone)]
pub struct Lu<S> {
    n: usize,
    lu: Vec<S>,
    piv: Vec<usize>,
}

impl<S: Scalar> Lu<S> {
    pub fn new(a: Mat<S>) -> Self {
        let n: usize = a.n;
        let mut lu: Vec<S> = a.data;
        let mut piv: Vec<usize> = (0..n).collect();
        let mut eliminate = || {
            for k in 0..n {
                // Pivot: the largest entry in modulus at or below the diagonal
                let p: usize = (k..n)
                    .fold((k, -1.0), |(bi, bv): (usize, f64), i: usize| {
                        let v: f64 = lu[i * n + k].abs();
                        if v > bv { (i, v) } else { (bi, bv) }
                    })
                    .0;
                if p != k {
                    for j in 0..n {
                        lu.swap(k * n + j, p * n + j);
                    }
                    piv.swap(k, p);
                }
                let pivot: S = lu[k * n + k];
                let (top, rest): (&mut [S], &mut [S]) = lu.split_at_mut((k + 1) * n);
                let prow: &[S] = &top[k * n..(k + 1) * n];
                // Rows below `k` are independent; a large matrix updates them
                // in parallel, each row exactly as the serial loop would, in
                // runs of rows long enough to outweigh the fork-join
                let update = |row: &mut [S]| {
                    let l: S = row[k] / pivot;
                    row[k] = l;
                    if l.abs() != 0.0 {
                        for j in k + 1..n {
                            row[j] = row[j] - l * prow[j];
                        }
                    }
                };
                if n - k > ODE_LU_PAR_MIN_N {
                    rest.par_chunks_mut(n).with_min_len(ODE_LU_PAR_MIN_ROWS).for_each(update);
                } else {
                    rest.chunks_mut(n).for_each(update);
                }
            }
        };
        // A large matrix enters the pool once for the whole factorization:
        // each step's split is then a fork-join on a worker, not a fresh
        // injection from outside the pool
        if n > ODE_LU_PAR_MIN_N {
            in_pool(eliminate);
        } else {
            eliminate();
        }
        Self { n, lu, piv }
    }

    /// `A⁻¹·b`, in place.
    pub fn solve(&self, b: &mut [S]) {
        let n: usize = self.n;
        let mut x: Vec<S> = self.piv.iter().map(|&p: &usize| b[p]).collect();
        for i in 0..n {
            let row: &[S] = &self.lu[i * n..i * n + i];
            let s: S = row.iter().zip(&x[..i]).fold(x[i], |acc: S, (&l, &xj): (&S, &S)| acc - l * xj);
            x[i] = s;
        }
        for i in (0..n).rev() {
            let row: &[S] = &self.lu[i * n + i + 1..(i + 1) * n];
            let s: S = row.iter().zip(&x[i + 1..]).fold(x[i], |acc: S, (&u, &xj): (&S, &S)| acc - u * xj);
            x[i] = s / self.lu[i * n + i];
        }
        b.copy_from_slice(&x);
    }
}
