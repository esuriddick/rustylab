//-----------------------------------------------------------------------------#
// ---- CRATES (RUST)
//-----------------------------------------------------------------------------#
use std::f64::consts::PI;
use std::sync::OnceLock;
use rayon::prelude::*;
use crate::constants::GAUSS_PAR_MIN_N;
use crate::utils::in_pool;

//-----------------------------------------------------------------------------#
// ---- QUADRATURE RULES
//-----------------------------------------------------------------------------#
// Every node and weight the integrators use is computed here from its
// definition, once, rather than copied from a table: Gauss-Legendre rules by
// Newton's method on the Legendre recurrence, the Kronrod extensions from
// their Stieltjes polynomials, and Newton-Cotes weights by integrating the
// Lagrange basis exactly. The rules live on [-1, 1]; callers map them.

// RUST
//-----------------------------------------------------------------------------#
/// `(P_n(x), P_n'(x))`, the Legendre polynomial of degree `n` and its
/// derivative, by the three-term recurrence. The derivative formula divides by
/// `x² - 1`, so `x` must lie strictly inside `(-1, 1)`.
pub fn legendre(n: usize, x: f64) -> (f64, f64) {
    if n == 0 {
        return (1.0, 0.0);
    }
    let (mut p0, mut p1): (f64, f64) = (1.0, x);
    for k in 2..=n {
        let kf: f64 = k as f64;
        let p2: f64 = ((2.0 * kf - 1.0) * x * p1 - (kf - 1.0) * p0) / kf;
        p0 = p1;
        p1 = p2;
    }
    let dp: f64 = n as f64 * (x * p1 - p0) / ((x - 1.0) * (x + 1.0));
    (p1, dp)
}

/// `P_0(x), ..., P_n(x)`, all at once.
fn legendre_all(n: usize, x: f64, out: &mut Vec<f64>) {
    out.clear();
    out.push(1.0);
    if n == 0 {
        return;
    }
    out.push(x);
    for k in 2..=n {
        let kf: f64 = k as f64;
        let p: f64 = ((2.0 * kf - 1.0) * x * out[k - 1] - (kf - 1.0) * out[k - 2]) / kf;
        out.push(p);
    }
}

/// An interpolatory rule on `[-1, 1]`: nodes in ascending order with their
/// weights.
#[derive(Debug, Clone)]
pub struct GaussRule {
    pub nodes: Vec<f64>,
    pub weights: Vec<f64>,
}

/// The `n`-point Gauss-Legendre rule, exact for polynomials of degree up to
/// `2n - 1`. Each root is found by Newton's method from the asymptotic guess
/// `cos(π(i + 3/4)/(n + 1/2))`, which lies close enough to the `i`-th largest
/// root for every `n` that the iteration converges to it and to no other. The
/// rule is built symmetric: the roots in `[0, 1)` are found and mirrored, and
/// the middle node of an odd rule is exactly `0`.
pub fn gauss_legendre(n: usize) -> GaussRule {
    // Root `i`, counted from the largest, with its weight; the roots are
    // independent, so a large rule finds them in parallel
    let root = |i: usize| -> (f64, f64) {
        if 2 * i + 1 == n {
            let d: f64 = legendre(n, 0.0).1;
            return (0.0, 2.0 / (d * d));
        }
        let mut x: f64 = (PI * (i as f64 + 0.75) / (n as f64 + 0.5)).cos();
        for _ in 0..100 {
            let (p, dp): (f64, f64) = legendre(n, x);
            let step: f64 = p / dp;
            x -= step;
            if step.abs() <= 2.0 * f64::EPSILON {
                break;
            }
        }
        let d: f64 = legendre(n, x).1;
        (x, 2.0 / ((1.0 - x) * (1.0 + x) * d * d))
    };
    let half: usize = n.div_ceil(2);
    let roots: Vec<(f64, f64)> = if n >= GAUSS_PAR_MIN_N {
        in_pool(|| (0..half).into_par_iter().map(root).collect())
    } else {
        (0..half).map(root).collect()
    };
    let mut nodes: Vec<f64> = vec![0.0; n];
    let mut weights: Vec<f64> = vec![0.0; n];
    for (i, &(x, w)) in roots.iter().enumerate() {
        nodes[n - 1 - i] = x;
        nodes[i] = -x;
        weights[n - 1 - i] = w;
        weights[i] = w;
    }
    GaussRule { nodes, weights }
}

/// A Gauss-Kronrod pair on `[-1, 1]`: `2n + 1` nodes in ascending order, the
/// Kronrod weights over all of them, and the weights of the embedded `n`-point
/// Gauss rule (zero at the nodes Kronrod added).
#[derive(Debug, Clone)]
pub struct KronrodRule {
    pub nodes: Vec<f64>,
    pub wk: Vec<f64>,
    pub wg: Vec<f64>,
}

/// The `(2n + 1)`-point Kronrod extension of the `n`-point Gauss rule.
///
/// The `n + 1` new nodes are the zeros of the Stieltjes polynomial
/// `E(x) = P_{n+1}(x) + Σ c_j P_j(x)`, the monic-in-`P_{n+1}` polynomial for
/// which `P_n·E` is orthogonal to every polynomial of degree `≤ n`. In the
/// Legendre basis that condition is a triangular system: the coupling
/// `∫ P_n P_k P_j` vanishes unless `|n - k| ≤ j ≤ n + k`, so the condition
/// for `P_1` fixes `c_{n-1}`, the one for `P_3` then fixes `c_{n-3}`, and so
/// on. The triple products are integrated exactly by a Gauss rule of
/// sufficient degree. The zeros interlace with the Gauss nodes, so each is
/// found by bisection between two neighbours. The weights are then those of
/// the interpolatory rule on all `2n + 1` nodes, solved from its moment
/// equations in the Legendre basis, where the system is well conditioned.
fn kronrod(n: usize) -> KronrodRule {
    let gauss: GaussRule = gauss_legendre(n);

    // Triple products ∫ P_n P_k P_j for k ≤ n and j ≤ n + 1: degree ≤ 3n + 1
    let exact: GaussRule = gauss_legendre((3 * n + 2).div_ceil(2) + 1);
    let mut p: Vec<f64> = Vec::with_capacity(n + 2);
    let mut table: Vec<Vec<f64>> = Vec::with_capacity(exact.nodes.len());
    for &x in &exact.nodes {
        legendre_all(n + 1, x, &mut p);
        table.push(p.clone());
    }
    let triple = |k: usize, j: usize| -> f64 {
        table.iter().zip(&exact.weights)
            .map(|(row, w): (&Vec<f64>, &f64)| w * row[n] * row[k] * row[j])
            .sum()
    };

    // Coefficients c_j, j = n-1, n-3, ..., by forward substitution
    let js: Vec<usize> = (0..n).rev().step_by(2).collect();
    let mut c: Vec<f64> = vec![0.0; n + 2];
    c[n + 1] = 1.0;
    for (i, &j) in js.iter().enumerate() {
        let k: usize = 2 * i + 1;
        let known: f64 = triple(k, n + 1) + js[..i].iter().map(|&jl: &usize| c[jl] * triple(k, jl)).sum::<f64>();
        c[j] = -known / triple(k, j);
    }
    let stieltjes = |x: f64, buf: &mut Vec<f64>| -> f64 {
        legendre_all(n + 1, x, buf);
        buf.iter().zip(&c).map(|(pj, cj): (&f64, &f64)| pj * cj).sum()
    };

    // Kronrod nodes: one zero of E between each pair of neighbouring Gauss
    // nodes, and one between each end of the interval and its nearest node
    let mut edges: Vec<f64> = Vec::with_capacity(n + 2);
    edges.push(-1.0);
    edges.extend_from_slice(&gauss.nodes);
    edges.push(1.0);
    let mut added: Vec<f64> = Vec::with_capacity(n + 1);
    for w in edges.windows(2) {
        let (mut lo, mut hi): (f64, f64) = (w[0], w[1]);
        let mut flo: f64 = stieltjes(lo, &mut p);
        loop {
            let mid: f64 = 0.5 * (lo + hi);
            if mid <= lo || mid >= hi {
                break;
            }
            let fm: f64 = stieltjes(mid, &mut p);
            if fm == 0.0 {
                lo = mid;
                hi = mid;
                break;
            }
            if fm.is_sign_negative() == flo.is_sign_negative() {
                lo = mid;
                flo = fm;
            } else {
                hi = mid;
            }
        }
        added.push(0.5 * (lo + hi));
    }
    // Exact symmetry, so that symmetric integrands see symmetric sums
    for i in 0..=n / 2 {
        let x: f64 = 0.5 * (added[n - i] - added[i]);
        added[n - i] = x;
        added[i] = -x;
    }
    if n.is_multiple_of(2) {
        added[n / 2] = 0.0;
    }

    // Merge: added nodes sit at even positions, Gauss nodes at odd ones
    let m: usize = 2 * n + 1;
    let mut nodes: Vec<f64> = vec![0.0; m];
    let mut wg: Vec<f64> = vec![0.0; m];
    for i in 0..=n {
        nodes[2 * i] = added[i];
    }
    for i in 0..n {
        nodes[2 * i + 1] = gauss.nodes[i];
        wg[2 * i + 1] = gauss.weights[i];
    }

    // Kronrod weights from the moment equations Σ w_i P_d(x_i) = 2 δ_{d0},
    // d = 0, 2, ..., 2n, over the nodes x ≥ 0 (odd degrees hold by symmetry)
    let half: Vec<f64> = nodes[n..].to_vec();
    let size: usize = half.len();
    let mut a: Vec<Vec<f64>> = vec![vec![0.0; size + 1]; size];
    for (col, &x) in half.iter().enumerate() {
        legendre_all(2 * n, x, &mut p);
        let mult: f64 = if x == 0.0 { 1.0 } else { 2.0 };
        for (row, line) in a.iter_mut().enumerate() {
            line[col] = mult * p[2 * row];
        }
    }
    a[0][size] = 2.0;
    let half_w: Vec<f64> = solve_dense(a);
    let mut wk: Vec<f64> = vec![0.0; m];
    for (i, &w) in half_w.iter().enumerate() {
        wk[n + i] = w;
        wk[n - i] = w;
    }
    KronrodRule { nodes, wk, wg }
}

/// Solve the square system held in the augmented matrix `a` (`size` rows of
/// `size + 1` entries) by Gaussian elimination with partial pivoting.
fn solve_dense(mut a: Vec<Vec<f64>>) -> Vec<f64> {
    let size: usize = a.len();
    for col in 0..size {
        let pivot: usize = (col..size)
            .max_by(|&r, &s| a[r][col].abs().total_cmp(&a[s][col].abs()))
            .expect("non-empty range");
        a.swap(col, pivot);
        let (top, rest): (&mut [Vec<f64>], &mut [Vec<f64>]) = a.split_at_mut(col + 1);
        let pivot_row: &[f64] = &top[col];
        for line in rest.iter_mut() {
            let factor: f64 = line[col] / pivot_row[col];
            if factor != 0.0 {
                for (v, p) in line[col..].iter_mut().zip(&pivot_row[col..]) {
                    *v -= factor * p;
                }
            }
        }
    }
    let mut x: Vec<f64> = vec![0.0; size];
    for row in (0..size).rev() {
        let tail: f64 = (row + 1..size).map(|k: usize| a[row][k] * x[k]).sum();
        x[row] = (a[row][size] - tail) / a[row][row];
    }
    x
}

static GK15: OnceLock<KronrodRule> = OnceLock::new();
static GK21: OnceLock<KronrodRule> = OnceLock::new();

/// The 7-point Gauss rule with its 15-point Kronrod extension.
pub fn gk15() -> &'static KronrodRule {
    GK15.get_or_init(|| kronrod(7))
}

/// The 10-point Gauss rule with its 21-point Kronrod extension.
pub fn gk21() -> &'static KronrodRule {
    GK21.get_or_init(|| kronrod(10))
}

/// Weights and error coefficient of the closed Newton-Cotes rule on `nodes`,
/// which run from `x_0 = 0` to `x_N = N`, so that the average spacing is one.
///
/// Each weight is `∫ ℓ_i` over `[0, N]`, with `ℓ_i` the Lagrange basis
/// polynomial of node `i`, integrated exactly by a Gauss rule; `ℓ_i` is
/// evaluated in product form, which stays accurate where an expanded
/// polynomial would cancel. The rule is exact up to degree `N`, and one
/// degree further for a symmetric (`equal`) rule with `N` even. The error
/// coefficient `B` is what the first monomial `x^p` it misses leaves over,
/// divided by `p!`. That residual is `∫ ω(x) q(x)`, where `ω(x) = Π (x - x_i)`
/// and `q = 1` (`p = N + 1`) or `q(x) = x + Σ x_i` (`p = N + 2`): integrating it
/// directly avoids the cancellation of `∫ x^p` minus the rule's sum.
pub fn newton_cotes(nodes: &[f64], equal: bool) -> (Vec<f64>, f64) {
    let n: usize = nodes.len() - 1;
    if equal && let Some(exact) = newton_cotes_exact(n) {
        return exact;
    }
    let (lo, hi): (f64, f64) = (nodes[0], nodes[n]);
    let gauss: GaussRule = gauss_legendre(n / 2 + 3);
    let half: f64 = 0.5 * (hi - lo);
    let xs: Vec<f64> = gauss.nodes.iter().map(|t: &f64| lo + half * (t + 1.0)).collect();
    let ws: Vec<f64> = gauss.weights.iter().map(|w: &f64| w * half).collect();

    let weights: Vec<f64> = (0..=n).map(|i: usize| {
        let denom: f64 = (0..=n).filter(|&j| j != i).map(|j: usize| nodes[i] - nodes[j]).product();
        xs.iter().zip(&ws).map(|(&x, &w): (&f64, &f64)| {
            let num: f64 = (0..=n).filter(|&j| j != i).map(|j: usize| x - nodes[j]).product();
            w * num / denom
        }).sum()
    }).collect();

    let symmetric: bool = equal && n.is_multiple_of(2);
    let p: usize = if symmetric { n + 2 } else { n + 1 };
    let shift: f64 = nodes.iter().sum();
    let residual: f64 = xs.iter().zip(&ws).map(|(&x, &w): (&f64, &f64)| {
        let omega: f64 = nodes.iter().map(|xi: &f64| x - xi).product();
        w * omega * if symmetric { x + shift } else { 1.0 }
    }).sum();
    let factorial: f64 = (2..=p).map(|k: usize| k as f64).product();
    (weights, residual / factorial)
}

fn gcd(mut a: i128, mut b: i128) -> i128 {
    (a, b) = (a.abs(), b.abs());
    while b != 0 {
        (a, b) = (b, a % b);
    }
    a
}

/// `num / den` as the nearest double, after reducing the fraction: exact
/// operands give a correctly rounded quotient.
fn ratio(num: i128, den: i128) -> f64 {
    let g: i128 = gcd(num, den).max(1);
    (num / g) as f64 / (den / g) as f64
}

/// `L · ∫_0^n Σ c_k x^k dx = Σ c_k n^(k+1) L/(k+1)` in integers, with `L` a
/// common multiple of `1, ..., c.len()`; `None` on overflow.
fn integrate_scaled(c: &[i128], n: i128, l: i128) -> Option<i128> {
    let mut total: i128 = 0;
    let mut power: i128 = n;
    for (k, &ck) in c.iter().enumerate() {
        let term: i128 = ck.checked_mul(power)?.checked_mul(l / (k as i128 + 1))?;
        total = total.checked_add(term)?;
        if k + 1 < c.len() {
            power = power.checked_mul(n)?;
        }
    }
    Some(total)
}

/// The evenly spaced Newton-Cotes rule of order `n` in exact rational
/// arithmetic, rounded once at the end, or `None` when the integers involved
/// outgrow 128 bits (from about `n = 16`).
///
/// `ω(x) = Π (x - j)` has integer coefficients, and so does `ω(x)/(x - i)`,
/// by synthetic division; their integrals over `[0, n]` are rationals with a
/// denominator dividing `lcm(1, ..., n + 3)`.
fn newton_cotes_exact(n: usize) -> Option<(Vec<f64>, f64)> {
    let ni: i128 = n as i128;
    // ω, ascending coefficients
    let mut omega: Vec<i128> = vec![1];
    for j in 0..=ni {
        let mut next: Vec<i128> = vec![0; omega.len() + 1];
        for (k, &c) in omega.iter().enumerate() {
            next[k + 1] = next[k + 1].checked_add(c)?;
            next[k] = next[k].checked_sub(c.checked_mul(j)?)?;
        }
        omega = next;
    }
    let mut l: i128 = 1;
    for k in 1..=(n as i128 + 3) {
        l = (l / gcd(l, k)).checked_mul(k)?;
    }

    let mut weights: Vec<f64> = Vec::with_capacity(n + 1);
    for i in 0..=ni {
        // ω / (x - i)
        let deg: usize = omega.len() - 1;
        let mut q: Vec<i128> = vec![0; deg];
        let mut carry: i128 = omega[deg];
        for k in (0..deg).rev() {
            q[k] = carry;
            carry = omega[k].checked_add(i.checked_mul(carry)?)?;
        }
        let num: i128 = integrate_scaled(&q, ni, l)?;
        let den: i128 = (0..=ni).filter(|&j| j != i).try_fold(1i128, |acc: i128, j: i128| acc.checked_mul(i - j))?;
        weights.push(ratio(num, l.checked_mul(den)?));
    }

    // Error coefficient: ∫ ω (times x + Σj when n is even) over p!
    let (integrand, p): (Vec<i128>, i128) = if n.is_multiple_of(2) {
        let shift: i128 = ni * (ni + 1) / 2;
        let mut out: Vec<i128> = vec![0; omega.len() + 1];
        for (k, &c) in omega.iter().enumerate() {
            out[k + 1] = out[k + 1].checked_add(c)?;
            out[k] = out[k].checked_add(c.checked_mul(shift)?)?;
        }
        (out, ni + 2)
    } else {
        (omega, ni + 1)
    };
    let num: i128 = integrate_scaled(&integrand, ni, l)?;
    let factorial: i128 = (2..=p).try_fold(1i128, |acc: i128, k: i128| acc.checked_mul(k))?;
    Some((weights, ratio(num, l.checked_mul(factorial)?)))
}
