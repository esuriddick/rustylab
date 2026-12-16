//-----------------------------------------------------------------------------#
// ---- CRATES (RUST)
//-----------------------------------------------------------------------------#
use std::cmp::Reverse;
use std::collections::{BTreeSet, BinaryHeap};
use std::sync::Arc;
use crate::integrate::ode::scalar::{Lu, Mat, Scalar};
use crate::utils::Complex64;

//-----------------------------------------------------------------------------#
// ---- SPARSE JACOBIANS AND ITERATION MATRICES
//-----------------------------------------------------------------------------#
// A Jacobian the caller gives as a sparse matrix, or one estimated under a
// sparsity pattern, stays sparse: the iteration matrices `shift·I - k·J` are
// formed on its pattern (plus the diagonal) and factored by a sparse LU.
//
// The factorization is left-looking, column by column (Gilbert & Peierls,
// 1988): column `k` of `L` and `U` comes from one sparse triangular solve
// with the columns of `L` already made, whose nonzeros are found by a depth-
// first search from the column's nonzeros before any arithmetic is done, so
// the work is proportional to the floating-point operations alone. The
// pivot is the largest candidate in modulus, unless the diagonal entry is at
// least a tenth of it (threshold partial pivoting): keeping to the diagonal
// keeps the fill the ordering planned for.
//
// The columns are ordered beforehand by minimum degree on the pattern of
// `A + Aᵀ` (Tinney & Walker's scheme 2, on the explicit elimination graph):
// the next column eliminated is one whose node has fewest neighbours, the
// neighbours of an eliminated node becoming a clique. Nodes of very high
// degree (dense rows) go last, as they would only slow the search. The
// ordering depends only on the pattern, so a solver keeps it while the
// pattern holds. An iteration matrix with a quarter or more of its entries
// stored is factored dense instead, with full partial pivoting.

// RUST
//-----------------------------------------------------------------------------#
/// Pivots within this fraction of the largest candidate keep the diagonal.
const PIVOT_THRESHOLD: f64 = 0.1;
/// Nodes with more neighbours than this multiple of `sqrt(n)` (and at least
/// `DENSE_MIN`) are ordered last.
const DENSE_RATIO: f64 = 10.0;
const DENSE_MIN: usize = 16;
/// No row: a row not yet chosen as a pivot.
const NONE: usize = usize::MAX;
/// An iteration matrix with at least this share of its entries stored is
/// factored dense: partial pivoting is the stabler choice, and on such a
/// pattern the sparse search and scattered updates only cost time.
const DENSE_SHARE: f64 = 0.25;

/// Whether `v` is exactly zero, without the square root of a modulus: the
/// same answer as `v.abs() == 0.0`, for NaNs too, at the cost of two
/// comparisons.
#[inline]
fn is_zero<S: Scalar>(v: S) -> bool {
    let z: Complex64 = v.to_c();
    z.re == 0.0 && z.im == 0.0
}

/// A square sparse matrix, compressed by columns: the rows of column `j` are
/// `idx[ptr[j]..ptr[j + 1]]`, in ascending order, with values `val[..]`.
#[derive(Debug, Clone)]
pub struct Csc<S> {
    pub n: usize,
    pub ptr: Vec<usize>,
    pub idx: Vec<usize>,
    pub val: Vec<S>,
    /// The column ordering for factoring this pattern, once known.
    pub order: Option<Arc<[usize]>>,
}

impl<S: Scalar> Csc<S> {
    /// From `(row, column, value)` triplets; repeated positions are summed.
    pub fn from_triplets(n: usize, rows: &[usize], cols: &[usize], vals: &[S]) -> Self {
        let mut count: Vec<usize> = vec![0; n + 1];
        for &j in cols {
            count[j + 1] += 1;
        }
        for j in 0..n {
            count[j + 1] += count[j];
        }
        let mut next: Vec<usize> = count.clone();
        let mut entries: Vec<(usize, S)> = vec![(0, S::ZERO); vals.len()];
        for ((&i, &j), &v) in rows.iter().zip(cols).zip(vals) {
            entries[next[j]] = (i, v);
            next[j] += 1;
        }
        let mut ptr: Vec<usize> = Vec::with_capacity(n + 1);
        let mut idx: Vec<usize> = Vec::with_capacity(vals.len());
        let mut val: Vec<S> = Vec::with_capacity(vals.len());
        ptr.push(0);
        for j in 0..n {
            let col: &mut [(usize, S)] = &mut entries[count[j]..count[j + 1]];
            col.sort_by_key(|e: &(usize, S)| e.0);
            for &(i, v) in col.iter() {
                if idx.len() > ptr[j] && idx[idx.len() - 1] == i {
                    let last: usize = val.len() - 1;
                    val[last] = val[last] + v;
                } else {
                    idx.push(i);
                    val.push(v);
                }
            }
            ptr.push(idx.len());
        }
        Self { n, ptr, idx, val, order: None }
    }

    /// From columns: column `j` has rows `rows[j]` (ascending) holding
    /// `vals[j]`.
    pub fn from_columns(n: usize, rows: &[Vec<usize>], vals: Vec<Vec<S>>) -> Self {
        let mut ptr: Vec<usize> = Vec::with_capacity(n + 1);
        ptr.push(0);
        let mut idx: Vec<usize> = vec![];
        let mut val: Vec<S> = vec![];
        for (r, v) in rows.iter().zip(vals) {
            idx.extend_from_slice(r);
            val.extend(v);
            ptr.push(idx.len());
        }
        Self { n, ptr, idx, val, order: None }
    }

    /// `shift·I - k·self` in the scalar type `T`, on this pattern plus the
    /// diagonal. The ordering carries over: it never depends on the diagonal.
    pub fn shifted<T: Scalar>(&self, shift: T, k: f64) -> Csc<T> {
        let n: usize = self.n;
        let mut ptr: Vec<usize> = Vec::with_capacity(n + 1);
        let mut idx: Vec<usize> = Vec::with_capacity(self.idx.len() + n);
        let mut val: Vec<T> = Vec::with_capacity(self.idx.len() + n);
        ptr.push(0);
        for j in 0..n {
            let mut placed: bool = false;
            for p in self.ptr[j]..self.ptr[j + 1] {
                let i: usize = self.idx[p];
                if !placed && i > j {
                    idx.push(j);
                    val.push(shift);
                    placed = true;
                }
                let v: T = T::from_c(self.val[p].to_c().scale(-k));
                idx.push(i);
                if i == j {
                    val.push(shift + v);
                    placed = true;
                } else {
                    val.push(v);
                }
            }
            if !placed {
                idx.push(j);
                val.push(shift);
            }
            ptr.push(idx.len());
        }
        Csc { n, ptr, idx, val, order: self.order.clone() }
    }

    /// As a dense matrix.
    pub fn to_dense(&self) -> Mat<S> {
        let mut m: Mat<S> = Mat::zeros(self.n);
        for j in 0..self.n {
            for p in self.ptr[j]..self.ptr[j + 1] {
                let i: usize = self.idx[p];
                m.set(i, j, m.get(i, j) + self.val[p]);
            }
        }
        m
    }

    /// Whether an iteration matrix on this pattern (plus the diagonal) is
    /// factored dense: at least `DENSE_SHARE` of its entries stored. The
    /// rows of each column are ascending, so a missing diagonal is found by
    /// binary search; on a matrix already shifted, none is missing.
    pub fn factors_dense(&self) -> bool {
        let missing: usize = (0..self.n)
            .filter(|&j: &usize| self.idx[self.ptr[j]..self.ptr[j + 1]].binary_search(&j).is_err())
            .count();
        (self.idx.len() + missing) as f64 >= DENSE_SHARE * (self.n as f64).powi(2)
    }
}

/// The column ordering for factoring a matrix of `a`'s pattern: minimum
/// degree on `A + Aᵀ`, dense nodes last.
pub fn min_degree<S>(a: &Csc<S>) -> Vec<usize> {
    let n: usize = a.n;
    let mut adj: Vec<BTreeSet<usize>> = vec![BTreeSet::new(); n];
    for j in 0..n {
        for &i in &a.idx[a.ptr[j]..a.ptr[j + 1]] {
            if i != j {
                adj[i].insert(j);
                adj[j].insert(i);
            }
        }
    }
    let dense_at: usize = ((DENSE_RATIO * (n as f64).sqrt()) as usize).max(DENSE_MIN);
    let mut done: Vec<bool> = vec![false; n];
    let mut last: Vec<usize> = vec![];
    for (v, nb) in adj.iter().enumerate() {
        if nb.len() > dense_at {
            done[v] = true;
            last.push(v);
        }
    }
    for &v in &last {
        adj[v].clear();
    }
    for nb in adj.iter_mut() {
        nb.retain(|u: &usize| !done[*u]);
    }
    let mut heap: BinaryHeap<Reverse<(usize, usize)>> =
        (0..n).filter(|&v: &usize| !done[v]).map(|v: usize| Reverse((adj[v].len(), v))).collect();
    let mut order: Vec<usize> = Vec::with_capacity(n);
    while let Some(Reverse((deg, v))) = heap.pop() {
        if done[v] || deg != adj[v].len() {
            continue;
        }
        done[v] = true;
        order.push(v);
        let nbrs: Vec<usize> = std::mem::take(&mut adj[v]).into_iter().collect();
        for &a in &nbrs {
            adj[a].remove(&v);
        }
        for (x, &a) in nbrs.iter().enumerate() {
            for &b in &nbrs[x + 1..] {
                adj[a].insert(b);
                adj[b].insert(a);
            }
        }
        for &a in &nbrs {
            heap.push(Reverse((adj[a].len(), a)));
        }
    }
    order.extend(last);
    order
}

/// `P·A·Q = L·U` for a sparse `A`: `L` unit lower triangular and `U` upper,
/// both by columns in the pivot order. A zero pivot is kept as it is, as the
/// dense factorization does: solving then gives infinities or NaNs.
#[derive(Debug, Clone)]
pub struct SparseLu<S> {
    n: usize,
    /// `q[k]`: the column of `A` eliminated at step `k`.
    q: Arc<[usize]>,
    /// `prow[k]`: the row of `A` chosen as pivot at step `k`.
    prow: Vec<usize>,
    /// `L`'s strictly lower part, rows in the pivot order.
    lp: Vec<usize>,
    li: Vec<usize>,
    lx: Vec<S>,
    /// `U`'s strictly upper part, rows in the pivot order.
    up: Vec<usize>,
    ui: Vec<usize>,
    ux: Vec<S>,
    /// `U`'s diagonal.
    diag: Vec<S>,
}

impl<S: Scalar> SparseLu<S> {
    pub fn new(a: &Csc<S>) -> Self {
        let n: usize = a.n;
        let q: Arc<[usize]> = a.order.clone().unwrap_or_else(|| min_degree(a).into());
        let mut pinv: Vec<usize> = vec![NONE; n];
        let mut prow: Vec<usize> = vec![NONE; n];
        // `L`'s rows stay in `A`'s numbering until every pivot is known
        // `L` and `U` hold at least `A`'s entries between them: reserve that
        // much, so the factors do not regrow through the small sizes
        let nnz: usize = a.idx.len();
        let (mut lp, mut li, mut lx): (Vec<usize>, Vec<usize>, Vec<S>) =
            (Vec::with_capacity(n + 1), Vec::with_capacity(nnz), Vec::with_capacity(nnz));
        let (mut up, mut ui, mut ux): (Vec<usize>, Vec<usize>, Vec<S>) =
            (Vec::with_capacity(n + 1), Vec::with_capacity(nnz), Vec::with_capacity(nnz));
        lp.push(0);
        up.push(0);
        let mut diag: Vec<S> = vec![S::ZERO; n];
        let mut x: Vec<S> = vec![S::ZERO; n];
        let mut mark: Vec<usize> = vec![NONE; n];
        let mut topo: Vec<usize> = Vec::with_capacity(n);
        let mut stack: Vec<(usize, usize)> = vec![];
        let mut free_from: usize = 0;
        for k in 0..n {
            let col: usize = q[k];
            // The rows `L \ A[:, col]` may touch, in topological order: a
            // depth-first search through the columns of `L` made so far
            topo.clear();
            for &start in &a.idx[a.ptr[col]..a.ptr[col + 1]] {
                if mark[start] == k {
                    continue;
                }
                mark[start] = k;
                stack.push((start, 0));
                while let Some(top) = stack.len().checked_sub(1) {
                    let (v, pos): (usize, usize) = stack[top];
                    let p: usize = pinv[v];
                    let (lo, hi): (usize, usize) = if p == NONE { (0, 0) } else { (lp[p], lp[p + 1]) };
                    let mut e: usize = lo + pos;
                    let mut descended: bool = false;
                    while e < hi {
                        let c: usize = li[e];
                        e += 1;
                        if mark[c] != k {
                            mark[c] = k;
                            stack[top].1 = e - lo;
                            stack.push((c, 0));
                            descended = true;
                            break;
                        }
                    }
                    if !descended {
                        topo.push(v);
                        stack.pop();
                    }
                }
            }
            // The triangular solve, in reverse post-order
            for p in a.ptr[col]..a.ptr[col + 1] {
                x[a.idx[p]] = x[a.idx[p]] + a.val[p];
            }
            for &v in topo.iter().rev() {
                let p: usize = pinv[v];
                if p == NONE {
                    continue;
                }
                let xv: S = x[v];
                if !is_zero(xv) {
                    for e in lp[p]..lp[p + 1] {
                        x[li[e]] = x[li[e]] - lx[e] * xv;
                    }
                }
            }
            // The pivot among the rows not yet chosen
            let mut best: usize = NONE;
            let mut best_abs: f64 = -1.0;
            let mut diag_ok: bool = false;
            for &v in &topo {
                if pinv[v] == NONE {
                    let m: f64 = x[v].abs();
                    if m > best_abs {
                        best_abs = m;
                        best = v;
                    }
                    diag_ok |= v == col;
                }
            }
            if diag_ok && pinv[col] == NONE && x[col].abs() >= PIVOT_THRESHOLD * best_abs {
                best = col;
            }
            if best == NONE {
                // A structurally empty column: any free row, with a zero pivot
                while pinv[free_from] != NONE {
                    free_from += 1;
                }
                best = if pinv[col] == NONE { col } else { free_from };
            }
            let pivot: S = x[best];
            pinv[best] = k;
            prow[k] = best;
            diag[k] = pivot;
            for &v in topo.iter().rev() {
                let p: usize = pinv[v];
                if v == best {
                    continue;
                }
                if p != NONE {
                    ui.push(p);
                    ux.push(x[v]);
                } else {
                    li.push(v);
                    lx.push(x[v] / pivot);
                }
                x[v] = S::ZERO;
            }
            x[best] = S::ZERO;
            up.push(ui.len());
            lp.push(li.len());
        }
        for r in li.iter_mut() {
            *r = pinv[*r];
        }
        Self { n, q, prow, lp, li, lx, up, ui, ux, diag }
    }

    /// `A⁻¹·b`, in place.
    pub fn solve(&self, b: &mut [S]) {
        let n: usize = self.n;
        let mut y: Vec<S> = self.prow.iter().map(|&r: &usize| b[r]).collect();
        for k in 0..n {
            let yk: S = y[k];
            if !is_zero(yk) {
                for e in self.lp[k]..self.lp[k + 1] {
                    y[self.li[e]] = y[self.li[e]] - self.lx[e] * yk;
                }
            }
        }
        for k in (0..n).rev() {
            let yk: S = y[k] / self.diag[k];
            y[k] = yk;
            for e in self.up[k]..self.up[k + 1] {
                y[self.ui[e]] = y[self.ui[e]] - self.ux[e] * yk;
            }
        }
        for k in 0..n {
            b[self.q[k]] = y[k];
        }
    }
}

/// A Jacobian, dense or sparse.
#[derive(Debug, Clone)]
pub enum JacMat<S> {
    Dense(Mat<S>),
    Sparse(Csc<S>),
}

impl<S: Scalar> JacMat<S> {
    pub fn n(&self) -> usize {
        match self {
            JacMat::Dense(m) => m.n,
            JacMat::Sparse(m) => m.n,
        }
    }

    /// The entries stored: `n²` for a dense matrix.
    pub fn stored(&self) -> usize {
        match self {
            JacMat::Dense(m) => m.n * m.n,
            JacMat::Sparse(m) => m.idx.len(),
        }
    }

    /// `shift·I - k·self` in the scalar type `T`, kept as dense or sparse.
    pub fn shifted<T: Scalar>(&self, shift: T, k: f64) -> JacMat<T> {
        match self {
            JacMat::Dense(m) => JacMat::Dense(m.shifted(shift, k)),
            JacMat::Sparse(m) => JacMat::Sparse(m.shifted(shift, k)),
        }
    }

    pub fn into_dense(self) -> Mat<S> {
        match self {
            JacMat::Dense(m) => m,
            JacMat::Sparse(m) => m.to_dense(),
        }
    }
}

/// An iteration matrix factored, by a dense or a sparse LU.
#[derive(Debug, Clone)]
pub enum Factor<S> {
    Dense(Lu<S>),
    Sparse(Box<SparseLu<S>>),
}

impl<S: Scalar> Factor<S> {
    /// A sparse matrix with at least `DENSE_SHARE` of its entries stored is
    /// expanded and factored dense, with partial pivoting.
    pub fn new(a: JacMat<S>) -> Self {
        match a {
            JacMat::Dense(m) => Factor::Dense(Lu::new(m)),
            JacMat::Sparse(m) if m.factors_dense() => Factor::Dense(Lu::new(m.to_dense())),
            JacMat::Sparse(m) => Factor::Sparse(Box::new(SparseLu::new(&m))),
        }
    }

    /// `A⁻¹·b`, in place.
    pub fn solve(&self, b: &mut [S]) {
        match self {
            Factor::Dense(lu) => lu.solve(b),
            Factor::Sparse(lu) => lu.solve(b),
        }
    }
}

/// The ordering of the last sparse pattern seen, kept while the pattern
/// holds.
#[derive(Debug, Clone, Default)]
pub struct OrderCache {
    /// The pattern (`ptr`, `idx`) and its ordering.
    last: Option<Ordered>,
}

type Ordered = (Vec<usize>, Vec<usize>, Arc<[usize]>);

impl OrderCache {
    /// `j` with its ordering attached: the cached one when the pattern is
    /// unchanged. A pattern whose iteration matrices are factored dense needs
    /// none, and its ordering would be the costliest to find.
    pub fn attach<S: Scalar>(&mut self, j: JacMat<S>) -> JacMat<S> {
        let JacMat::Sparse(mut m) = j else {
            return j;
        };
        if m.factors_dense() {
            return JacMat::Sparse(m);
        }
        let order: Arc<[usize]> = match &self.last {
            Some((ptr, idx, o)) if *ptr == m.ptr && *idx == m.idx => o.clone(),
            _ => {
                let o: Arc<[usize]> = min_degree(&m).into();
                self.last = Some((m.ptr.clone(), m.idx.clone(), o.clone()));
                o
            }
        };
        m.order = Some(order);
        JacMat::Sparse(m)
    }
}
