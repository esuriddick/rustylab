//-----------------------------------------------------------------------------#
// ---- CRATES (PYTHON)
//-----------------------------------------------------------------------------#
use pyo3::prelude::*;
use pyo3::types::{PyInt, PyList, PyTuple};
use crate::pyerr::{PMFError, PMFResult};

//-----------------------------------------------------------------------------#
// ---- CRATES (RUST)
//-----------------------------------------------------------------------------#
use std::cmp::Ordering;
use std::collections::BinaryHeap;
use std::ops::Range;
use rayon::prelude::*;
use crate::constants::{CUBATURE_MAX_CALL_VALUES, CUBATURE_MAX_RULE_POINTS, CUBATURE_PAR_BLOCK, CUBATURE_PAR_MIN_ELEMS};
use crate::integrate::arrays::{read, write, Data, NdArray};
use crate::integrate::callback::{extra_args, Callback, ErrSlot};
use crate::integrate::quad_vec::{Compensated, Map};
use crate::integrate::results::{BoundIntegrand, CubatureRegion, CubatureResult};
use crate::integrate::rules::{gk15, gk21, KronrodRule};
use crate::utils::{in_pool, Complex64};

//-----------------------------------------------------------------------------#
// ---- ADAPTIVE CUBATURE OVER HYPER-RECTANGLES
//-----------------------------------------------------------------------------#
// Written from the published descriptions only: the interface SciPy documents
// for `cubature`, and Genz and Malik's paper for their rule. No implementation
// was read.
//
// The same global strategy as `quad_vec`, in `n` dimensions: every region
// carries its estimate and a componentwise error estimate, and the region
// whose largest component of error is largest is split, until the summed
// errors meet the tolerance componentwise. A region's estimate comes from a
// rule on the cube `[-1, 1]^n` mapped onto it, and its error from the
// difference to an embedded rule of lower degree that shares its points,
// summed on its own with the weights' differences, and with compensation, as
// the two rules agree to most of their digits:
//
// * a product of one Gauss-Kronrod pair over every axis, `(2k + 1)^n` points
//   against the `k^n` of the embedded Gauss product. A region is split into
//   `2^n`, halving every axis, as the rule says nothing of which axis needs it.
// * Genz and Malik's degree-7 rule, `2^n + 2n² + 2n + 1` points, with its
//   embedded degree-5 rule. A region is halved along one axis: the one whose
//   fourth difference along it, read off points the rule already samples, is
//   largest.
//
// An infinite axis is mapped onto a finite one first, by `quad_vec`'s maps. A
// round evaluates the points of all its new regions in one call to `f`, or one
// call per region through a map-like `workers`; a round of more than
// `CUBATURE_MAX_CALL_VALUES` values takes several such calls, whole regions
// to each, to bound its memory. Placing the points, and then
// the regions' sums, run on the crate pool once there are enough of them to
// repay it: the points block by block, the sums region by region and block of
// components by block, each in the order a single thread would. A region is
// split only while the rule's outermost points still fall strictly inside
// its halves once rounded, so that splitting never brings `f` onto a
// region's boundary, nor onto an infinite limit's image. A domain, or a gap
// between `points`, already too narrow for that on some axis (a few hundred
// ulps for `gk21`) is integrated as it is, its ends included. As in
// `quad_vec`, each region also carries the
// part of its error that rounding alone accounts for, and the loop stops once
// every component either meets its tolerance or has no more error than twice
// that: further splits could only reshuffle rounding.

// RUST
//-----------------------------------------------------------------------------#
const ZERO: Complex64 = Complex64::new(0.0, 0.0);

/// `λ2² / λ3²` of Genz and Malik, `(9/70) / (9/10)`: what weighs the outer
/// second difference against the inner one in a fourth difference.
const GM_RATIO: f64 = 1.0 / 7.0;

#[derive(Debug, Clone, Copy)]
enum Rule {
    /// The product of a Gauss-Kronrod pair over every axis.
    Product(&'static KronrodRule),
    /// Genz and Malik's degree-7 rule with its embedded degree-5 one.
    GenzMalik,
}

impl Rule {
    /// Points per region in `n` dimensions; `None` past `usize`.
    fn points(self, n: usize) -> Option<usize> {
        match self {
            Rule::Product(r) => u32::try_from(n).ok().and_then(|e: u32| r.nodes.len().checked_pow(e)),
            Rule::GenzMalik => {
                let corners: usize = u32::try_from(n).ok().and_then(|e: u32| 1usize.checked_shl(e))?;
                corners.checked_add(n.checked_mul(n)?.checked_mul(2)?)?.checked_add(2 * n + 1)
            }
        }
    }
}

/// A rule on the cube `[-1, 1]^n`: its points, a row of `n` coordinates each,
/// the weights of the rule (`high`), and those less the embedded rule's
/// (`diff`), scaled so that `Π h_i · Σ w_k·f(c + h∘u_k)` estimates the
/// integral over the region of centre `c` and half-widths `h`, and its error.
struct Template {
    n: usize,
    points: Vec<f64>,
    high: Vec<f64>,
    diff: Vec<f64>,
    /// The largest coordinate of any point, in absolute value: how near the
    /// faces of the cube the rule samples.
    reach: f64,
    /// Genz-Malik only: the point index of the centre, and for each axis those
    /// of `+λ2·e_i`, `-λ2·e_i`, `+λ3·e_i` and `-λ3·e_i`.
    axes: Option<(usize, Vec<[usize; 4]>)>,
}

impl Template {
    fn new(rule: Rule, n: usize) -> Template {
        match rule {
            Rule::Product(r) => Template::product(r, n),
            Rule::GenzMalik => Template::genz_malik(n),
        }
    }

    /// Every combination of the pair's nodes, the last axis varying fastest,
    /// with the products of their Kronrod and of their Gauss weights (zero
    /// wherever one node is Kronrod's own).
    fn product(r: &KronrodRule, n: usize) -> Template {
        let k: usize = r.nodes.len();
        let count: usize = k.pow(n as u32);
        let mut t: Template = Template {
            n, points: Vec::with_capacity(count * n), high: Vec::with_capacity(count), diff: Vec::with_capacity(count),
            reach: r.nodes.iter().fold(0.0, |a: f64, x: &f64| a.max(x.abs())), axes: None,
        };
        let mut idx: Vec<usize> = vec![0; n];
        for _ in 0..count {
            let (mut wh, mut wl): (f64, f64) = (1.0, 1.0);
            for &j in &idx {
                t.points.push(r.nodes[j]);
                wh *= r.wk[j];
                wl *= r.wg[j];
            }
            t.high.push(wh);
            t.diff.push(wh - wl);
            for d in (0..n).rev() {
                idx[d] += 1;
                if idx[d] < k {
                    break;
                }
                idx[d] = 0;
            }
        }
        t
    }

    /// Genz and Malik (1980): with `λ2 = √(9/70)`, `λ3 = λ4 = √(9/10)` and
    /// `λ5 = √(9/19)`, the centre, the points `±λ2·e_i` and `±λ3·e_i` on each
    /// axis, `±λ4·e_i ± λ4·e_j` for each pair of axes, and the `2^n` corners
    /// `(±λ5, ..., ±λ5)`. Each weight set below sums to one, an average over
    /// the cube, so it is scaled by the cube's volume, `2^n`.
    fn genz_malik(n: usize) -> Template {
        let nf: f64 = n as f64;
        let (l2, l3, l5): (f64, f64, f64) = ((9.0f64 / 70.0).sqrt(), (9.0f64 / 10.0).sqrt(), (9.0f64 / 19.0).sqrt());
        let l4: f64 = l3;
        let vol: f64 = nf.exp2();
        let w7: [f64; 5] = [
            (12824.0 - 9120.0 * nf + 400.0 * nf * nf) / 19683.0,
            980.0 / 6561.0,
            (1820.0 - 400.0 * nf) / 19683.0,
            200.0 / 19683.0,
            6859.0 / 19683.0 / vol,
        ];
        let w5: [f64; 5] = [
            (729.0 - 950.0 * nf + 50.0 * nf * nf) / 729.0,
            245.0 / 486.0,
            (265.0 - 100.0 * nf) / 1458.0,
            25.0 / 729.0,
            0.0,
        ];
        let count: usize = Rule::GenzMalik.points(n).expect("checked by the caller");
        let mut t: Template = Template {
            n, points: Vec::with_capacity(count * n), high: Vec::with_capacity(count), diff: Vec::with_capacity(count),
            reach: l2.max(l3).max(l5), axes: None,
        };
        // `vol` is a power of two, so scaling by it is exact
        let push = |t: &mut Template, p: &[f64], class: usize| -> usize {
            t.points.extend_from_slice(p);
            t.high.push(vol * w7[class]);
            t.diff.push(vol * (w7[class] - w5[class]));
            t.high.len() - 1
        };
        let mut p: Vec<f64> = vec![0.0; n];
        let centre: usize = push(&mut t, &p, 0);
        let mut axes: Vec<[usize; 4]> = Vec::with_capacity(n);
        for i in 0..n {
            let mut at: [usize; 4] = [0; 4];
            for (slot, (lam, class, sign)) in [(l2, 1, 1.0), (l2, 1, -1.0), (l3, 2, 1.0), (l3, 2, -1.0)].into_iter().enumerate() {
                p[i] = sign * lam;
                at[slot] = push(&mut t, &p, class);
            }
            p[i] = 0.0;
            axes.push(at);
        }
        for i in 0..n {
            for j in i + 1..n {
                for (si, sj) in [(1.0, 1.0), (1.0, -1.0), (-1.0, 1.0), (-1.0, -1.0)] {
                    p[i] = si * l4;
                    p[j] = sj * l4;
                    push(&mut t, &p, 3);
                }
                p[i] = 0.0;
                p[j] = 0.0;
            }
        }
        for corner in 0..1usize << n {
            for (d, x) in p.iter_mut().enumerate() {
                *x = if corner >> (n - 1 - d) & 1 == 1 { -l5 } else { l5 };
            }
            push(&mut t, &p, 4);
        }
        t.axes = Some((centre, axes));
        t
    }
}

/// One region, in the mapped variables `t`, with its estimate and the error
/// of each component; `floor` is the part of each error that rounding alone
/// accounts for, `50·ε·Σ|w_k·J_k|·|g_k|` over the region as `quad_vec` takes
/// it (with `|re| + |im|` for `|g_k|`, which bounds the modulus within `√2`).
/// `key` is the largest of the errors, by which regions are refined. `axis`
/// is the one axis Genz-Malik would halve it along.
#[derive(Debug, Clone)]
struct Region {
    lo: Vec<f64>,
    hi: Vec<f64>,
    est: Vec<Complex64>,
    err: Vec<f64>,
    floor: Vec<f64>,
    key: f64,
    axis: Option<usize>,
}

/// A region's sums over one block of components, before scaling by its
/// volume: the rule's, the rule's less the embedded one's, and the rule's
/// over the moduli.
type Sums = (Vec<Complex64>, Vec<Complex64>, Vec<f64>);

/// The rule's sums over the components `span` of one region, from the values
/// `g` (`m` per point, point after point) of `f` at the template's points and
/// `jac`, `|dx/dt|` at each: `Σ w_k·J_k·g_k` with the rule's weights, with
/// those less the embedded rule's, and `Σ |w_k·J_k|·|g_k|`. The first two are
/// compensated, so a rule of millions of points loses no more than a rounding
/// per term to them. The difference is summed on its own, as the two rules
/// agree to most of their digits, which subtracting their sums would leave to
/// rounding: in five dimensions, `gk21`'s error estimate of a smooth integrand
/// would otherwise be that rounding, hundreds of times the error. The last
/// has no terms to cancel, and only sets the rounding floor.
fn sums(tpl: &Template, g: &[Complex64], jac: &[f64], m: usize, span: Range<usize>) -> Sums {
    let mut high: Compensated = Compensated::new(span.len());
    let mut diff: Compensated = Compensated::new(span.len());
    let mut abs: Vec<f64> = vec![0.0; span.len()];
    for (((row, &j), &wh), &wd) in g.chunks_exact(m).zip(jac).zip(&tpl.high).zip(&tpl.diff) {
        let row: &[Complex64] = &row[span.clone()];
        let w: f64 = wh * j;
        high.add(w, row.iter().copied());
        diff.add(wd * j, row.iter().copied());
        let w: f64 = w.abs();
        for (a, z) in abs.iter_mut().zip(row) {
            *a += w * (z.re.abs() + z.im.abs());
        }
    }
    (high.value(), diff.value(), abs)
}

/// The region over `[lo, hi]` from its rule's sums, block of components after
/// block (`parts`, from `sums`), and the values `g` and `jac` they were formed
/// from, which the Genz-Malik rule reads again to choose its axis.
fn finish(tpl: &Template, lo: &[f64], hi: &[f64], parts: &[Sums], g: &[Complex64], jac: &[f64], m: usize) -> Region {
    // Halved before subtracting, so that no finite limits overflow
    let vol: f64 = lo.iter().zip(hi).map(|(&l, &h): (&f64, &f64)| 0.5 * h - 0.5 * l).product();
    let scale = |z: &Complex64| -> Complex64 { Complex64::new(z.re * vol, z.im * vol) };
    let est: Vec<Complex64> = parts.iter().flat_map(|p: &Sums| p.0.iter().map(scale)).collect();
    let err: Vec<f64> = parts.iter().flat_map(|p: &Sums| p.1.iter().map(move |z: &Complex64| scale(z).norm())).collect();
    let floor: Vec<f64> = parts.iter()
        .flat_map(|p: &Sums| p.2.iter().map(move |&a: &f64| 50.0 * f64::EPSILON * a * vol))
        .collect();
    let key: f64 = err.iter().copied().fold(0.0, f64::max);
    // Genz-Malik: the axis of the largest fourth difference, the first on ties
    let axis: Option<usize> = tpl.axes.as_ref().map(|(c, axes): &(usize, Vec<[usize; 4]>)| {
        let at = |k: usize, i: usize| -> Complex64 {
            let z: Complex64 = g[k * m + i];
            Complex64::new(z.re * jac[k], z.im * jac[k])
        };
        let mut best: (f64, usize) = (f64::NEG_INFINITY, 0);
        for (d, &[p2, m2, p3, m3]) in axes.iter().enumerate() {
            let diff: f64 = (0..m).map(|i: usize| {
                let two: Complex64 = at(*c, i) + at(*c, i);
                let inner: Complex64 = at(p2, i) + at(m2, i) - two;
                let outer: Complex64 = at(p3, i) + at(m3, i) - two;
                (inner - Complex64::new(GM_RATIO * outer.re, GM_RATIO * outer.im)).norm()
            }).fold(0.0, f64::max);
            if diff > best.0 {
                best = (diff, d);
            }
        }
        best.1
    });
    Region { lo: lo.to_vec(), hi: hi.to_vec(), est, err, floor, key, axis }
}

/// A map-like `workers` callable with the function it maps.
type Mapper<'py> = Option<(Bound<'py, PyAny>, Bound<'py, PyAny>)>;

/// Where the integrand's values come from: one call to `f` with every point,
/// or one call per region through a map-like `workers` callable.
struct Sampler<'py> {
    py: Python<'py>,
    cb: Callback<'py>,
    mapper: Mapper<'py>,
    /// The shape of one value of `f`, once seen.
    shape: Option<Vec<usize>>,
    complex: bool,
    nfev: usize,
}

impl<'py> Sampler<'py> {
    /// `f` at the `n`-dimensional points `xs`, in groups of `counts` points:
    /// the values, all components of a point after one another.
    fn eval(&mut self, xs: &[f64], n: usize, counts: &[usize]) -> PMFResult<Vec<Complex64>> {
        let total: usize = counts.iter().sum();
        let mut out: Vec<Complex64> = Vec::new();
        match &self.mapper {
            None => {
                let arr: Bound<'py, PyAny> = write(self.py, xs, &[total, n])?;
                let Some(v) = self.cb.call(vec![arr]) else {
                    self.cb.slot().check()?;
                    unreachable!("a failed call leaves an error");
                };
                self.take(&v, total, &mut out)?;
            }
            Some((map, func)) => {
                let mut chunks: Vec<Bound<'py, PyAny>> = Vec::with_capacity(counts.len());
                let mut start: usize = 0;
                for &k in counts {
                    chunks.push(write(self.py, &xs[start * n..(start + k) * n], &[k, n])?);
                    start += k;
                }
                let mapped: Bound<'py, PyAny> = map.call1((func, PyList::new(self.py, chunks)?))?;
                let results: Vec<Bound<'py, PyAny>> = mapped.try_iter()?.collect::<PyResult<_>>()?;
                if results.len() != counts.len() {
                    return Err(PMFError::value(format!(
                        "workers returned {} results for {} calls.", results.len(), counts.len()
                    )));
                }
                for (v, &k) in results.iter().zip(counts) {
                    self.take(v, k, &mut out)?;
                }
            }
        }
        self.nfev += total;
        Ok(out)
    }

    /// Append what `f` returned for `k` points, after checking its shape.
    fn take(&mut self, obj: &Bound<'py, PyAny>, k: usize, out: &mut Vec<Complex64>) -> PMFResult<()> {
        let arr: NdArray = read(self.py, obj, "The value f returns")?;
        if arr.shape.first() != Some(&k) {
            return Err(PMFError::value(format!(
                "f must return one value per point along its first axis: it was given {k} points and returned shape {:?}.",
                arr.shape
            )));
        }
        let inner: Vec<usize> = arr.shape[1..].to_vec();
        if inner.contains(&0) {
            return Err(PMFError::value("f must return at least one value per point."));
        }
        match &self.shape {
            None => self.shape = Some(inner),
            Some(s) if *s != inner => {
                return Err(PMFError::value(format!(
                    "f must return values of one shape: got {inner:?} after {s:?}."
                )));
            }
            _ => {}
        }
        self.complex |= matches!(arr.data, Data::Complex(_));
        out.extend(arr.data.into_complex());
        Ok(())
    }
}

/// Integrate the regions `boxes`, in `t`, with one call to the sampler; see
/// `evaluate_round` for how a round is cut into such calls.
///
/// Placing the points runs on the crate pool, in blocks of
/// `CUBATURE_PAR_BLOCK` points, once the round holds `CUBATURE_PAR_MIN_ELEMS`
/// coordinates; forming the sums, region by region and block of as many
/// components by block, once it holds as many values. A round of one large
/// region still shares out the placing of its points, and its sums once it
/// has more components than a block; a region with fewer, a scalar
/// integrand's say, is summed on one thread. Every point and every
/// component's sum goes through the same operations in the same order either
/// way, so the regions are the same to the bit.
fn evaluate(
    sampler: &mut Sampler<'_>, tpl: &Template, maps: &[Map], boxes: Vec<(Vec<f64>, Vec<f64>)>,
) -> PMFResult<Vec<Region>> {
    let (n, k): (usize, usize) = (tpl.n, tpl.high.len());
    let total: usize = boxes.len() * k;
    // Each box's centre and half-width on each axis, halved before they are
    // added or subtracted so that no finite limits overflow; otherwise the
    // same to the bit as halving after, but for a limit below
    // `2·f64::MIN_POSITIVE` in magnitude, whose half may round
    let frames: Vec<Vec<(f64, f64)>> = boxes.iter()
        .map(|(lo, hi): &(Vec<f64>, Vec<f64>)| {
            lo.iter().zip(hi).map(|(&l, &h): (&f64, &f64)| (0.5 * l + 0.5 * h, 0.5 * h - 0.5 * l)).collect()
        })
        .collect();
    let mut xs: Vec<f64> = vec![0.0; total * n];
    let mut jac: Vec<f64> = vec![0.0; total];
    let place = |(block, (xs, jac)): (usize, (&mut [f64], &mut [f64]))| {
        for (i, (x, j)) in xs.chunks_exact_mut(n).zip(jac.iter_mut()).enumerate() {
            let i: usize = block * CUBATURE_PAR_BLOCK + i;
            let (frame, p): (&[(f64, f64)], &[f64]) = (&frames[i / k], &tpl.points[(i % k) * n..(i % k + 1) * n]);
            let mut dxdt: f64 = 1.0;
            for (((xd, &(c, h)), &pd), map) in x.iter_mut().zip(frame).zip(p).zip(maps) {
                let (v, dx): (f64, f64) = map.x(c + h * pd);
                *xd = v;
                dxdt *= dx;
            }
            *j = dxdt;
        }
    };
    if total * n >= CUBATURE_PAR_MIN_ELEMS {
        sampler.py.detach(|| in_pool(|| {
            xs.par_chunks_mut(CUBATURE_PAR_BLOCK * n).zip(jac.par_chunks_mut(CUBATURE_PAR_BLOCK)).enumerate().for_each(place)
        }));
    } else {
        xs.chunks_mut(CUBATURE_PAR_BLOCK * n).zip(jac.chunks_mut(CUBATURE_PAR_BLOCK)).enumerate().for_each(place);
    }
    let values: Vec<Complex64> = sampler.eval(&xs, n, &vec![k; boxes.len()])?;
    drop(xs);
    let m: usize = values.len() / total;
    let blocks: usize = m.div_ceil(CUBATURE_PAR_BLOCK);
    let par: bool = values.len() >= CUBATURE_PAR_MIN_ELEMS;
    let (values, jac): (&[Complex64], &[f64]) = (&values, &jac);
    // The values of box `b`, and `|dx/dt|` at its points
    let of = move |b: usize| (&values[b * k * m..(b + 1) * k * m], &jac[b * k..(b + 1) * k]);
    // Task `t`: the sums of box `t / blocks` over its block `t % blocks`
    let task = |t: usize| -> Sums {
        let (g, j) = of(t / blocks);
        let start: usize = (t % blocks) * CUBATURE_PAR_BLOCK;
        sums(tpl, g, j, m, start..(start + CUBATURE_PAR_BLOCK).min(m))
    };
    let build = |parts: &[Sums], b: usize| -> Region {
        let (g, j) = of(b);
        finish(tpl, &boxes[b].0, &boxes[b].1, &parts[b * blocks..(b + 1) * blocks], g, j, m)
    };
    Ok(if par {
        sampler.py.detach(|| in_pool(|| {
            let parts: Vec<Sums> = (0..boxes.len() * blocks).into_par_iter().map(task).collect();
            (0..boxes.len()).into_par_iter().map(|b: usize| build(&parts, b)).collect()
        }))
    } else {
        let parts: Vec<Sums> = (0..boxes.len() * blocks).map(task).collect();
        (0..boxes.len()).map(|b: usize| build(&parts, b)).collect()
    })
}

/// Integrate the regions `boxes` of one round, in as few calls to the sampler
/// as keep each within `CUBATURE_MAX_CALL_VALUES` values (points times
/// components), whole regions to a call; the first call takes one region, as
/// `f` has not yet shown how many components it returns. A
/// round of `gk21` in five dimensions splits a region into 32, some 1.3e8
/// points: in one call, their coordinates, values and the copies NumPy makes
/// of them would take well over 10 GB. Each region's sums read its own values
/// only, so how the round is cut never changes a region.
fn evaluate_round(
    sampler: &mut Sampler<'_>, tpl: &Template, maps: &[Map], boxes: Vec<(Vec<f64>, Vec<f64>)>,
) -> PMFResult<Vec<Region>> {
    let k: usize = tpl.high.len();
    let mut out: Vec<Region> = Vec::with_capacity(boxes.len());
    let mut rest: std::vec::IntoIter<(Vec<f64>, Vec<f64>)> = boxes.into_iter();
    loop {
        // At least one region, which the rule's own cap keeps within bounds
        // unless `f` returns many components; and only one until `f` has
        // shown its shape, as those components may be many
        let per: usize = match sampler.shape.as_ref() {
            None => 1,
            Some(s) => (CUBATURE_MAX_CALL_VALUES / k.saturating_mul(s.iter().product())).max(1),
        };
        let chunk: Vec<(Vec<f64>, Vec<f64>)> = rest.by_ref().take(per).collect();
        if chunk.is_empty() {
            return Ok(out);
        }
        out.extend(evaluate(sampler, tpl, maps, chunk)?);
    }
}

/// The halves of `r` along `axis`, or along every axis (`None`), the last
/// varying fastest; `None` once a half would be too narrow for the rule's
/// outermost points, `reach` half-widths from its centre, to fall strictly
/// inside it once rounded. A midpoint strictly inside is not enough: with
/// `gk21`, halves up to some 900 ulps wide would put a point on their own
/// end, where `f` may be singular, or `t = 1`, the image of an infinite limit.
fn split(r: &Region, axis: Option<usize>, reach: f64) -> Option<Vec<(Vec<f64>, Vec<f64>)>> {
    let n: usize = r.lo.len();
    let axes: Vec<usize> = match axis {
        Some(d) => vec![d],
        None => (0..n).collect(),
    };
    let mid: Vec<f64> = r.lo.iter().zip(&r.hi).map(|(&l, &h): (&f64, &f64)| 0.5 * l + 0.5 * h).collect();
    // The outermost points as `evaluate` places them: `c + h·p` rounds
    // monotonically in `p`, so the points between them are inside as well
    let holds = |l: f64, h: f64| -> bool {
        let (c, w): (f64, f64) = (0.5 * l + 0.5 * h, 0.5 * h - 0.5 * l);
        l < c - w * reach && c + w * reach < h
    };
    if axes.iter().any(|&d: &usize| !(holds(r.lo[d], mid[d]) && holds(mid[d], r.hi[d]))) {
        return None;
    }
    let mut out: Vec<(Vec<f64>, Vec<f64>)> = Vec::with_capacity(1 << axes.len());
    for bits in 0..1usize << axes.len() {
        let (mut lo, mut hi): (Vec<f64>, Vec<f64>) = (r.lo.clone(), r.hi.clone());
        for (j, &d) in axes.iter().enumerate() {
            if bits >> (axes.len() - 1 - j) & 1 == 0 {
                hi[d] = mid[d];
            } else {
                lo[d] = mid[d];
            }
        }
        out.push((lo, hi));
    }
    Some(out)
}

/// Heap entry: a region's key and its slot; the larger key first, then the
/// older slot.
#[derive(Debug, Clone, Copy)]
struct Worst(f64, usize);

impl PartialEq for Worst {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other) == Ordering::Equal
    }
}
impl Eq for Worst {}
impl PartialOrd for Worst {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for Worst {
    fn cmp(&self, other: &Self) -> Ordering {
        self.0.total_cmp(&other.0).then(other.1.cmp(&self.1))
    }
}

/// The live regions with running totals of their estimates, errors and
/// rounding floors.
struct State {
    slots: Vec<Option<Region>>,
    heap: BinaryHeap<Worst>,
    est: Vec<Complex64>,
    err: Vec<f64>,
    floor: Vec<f64>,
}

impl State {
    fn new(m: usize) -> Self {
        State { slots: Vec::new(), heap: BinaryHeap::new(), est: vec![ZERO; m], err: vec![0.0; m], floor: vec![0.0; m] }
    }

    fn add(&mut self, r: Region) {
        for (t, z) in self.est.iter_mut().zip(&r.est) {
            *t = *t + *z;
        }
        for (t, e) in self.err.iter_mut().zip(&r.err) {
            *t += e;
        }
        for (t, e) in self.floor.iter_mut().zip(&r.floor) {
            *t += e;
        }
        self.heap.push(Worst(r.key, self.slots.len()));
        self.slots.push(Some(r));
    }

    fn pop_worst(&mut self) -> Option<Region> {
        let Worst(_, idx) = self.heap.pop()?;
        let r: Region = self.slots[idx].take().expect("live region");
        for (t, z) in self.est.iter_mut().zip(&r.est) {
            *t = *t - *z;
        }
        for (t, e) in self.err.iter_mut().zip(&r.err) {
            *t -= e;
        }
        for (t, e) in self.floor.iter_mut().zip(&r.floor) {
            *t -= e;
        }
        Some(r)
    }

    fn finite(&self) -> bool {
        self.est.iter().all(|z: &Complex64| z.is_finite()) && self.err.iter().all(|e: &f64| e.is_finite())
    }

    /// Every component's error within `atol + rtol·|estimate|`.
    fn met(&self, atol: f64, rtol: f64) -> bool {
        self.est.iter().zip(&self.err).all(|(z, &e): (&Complex64, &f64)| e <= atol + rtol * z.norm())
    }

    /// Every component's error within its tolerance or within twice what
    /// rounding alone accounts for, as `quad_vec` judges it: splitting further
    /// would only reshuffle rounding, as the floors add up to much the same
    /// however the domain is cut, while the errors that remain are its noise.
    fn stalled(&self, atol: f64, rtol: f64) -> bool {
        self.est.iter().zip(&self.err).zip(&self.floor)
            .all(|((z, &e), &fl): ((&Complex64, &f64), &f64)| e <= atol + rtol * z.norm() || e <= 2.0 * fl)
    }

    /// Recompute the totals from the live regions with compensation,
    /// dropping the rounding the running updates have accumulated.
    fn resync(&mut self) {
        let m: usize = self.est.len();
        let real = |v: &[f64]| v.iter().map(|&e: &f64| Complex64::new(e, 0.0)).collect::<Vec<Complex64>>();
        let (mut est, mut err, mut floor): (Compensated, Compensated, Compensated) =
            (Compensated::new(m), Compensated::new(m), Compensated::new(m));
        for r in self.slots.iter().flatten() {
            est.add(1.0, r.est.iter().copied());
            err.add(1.0, real(&r.err));
            floor.add(1.0, real(&r.floor));
        }
        self.est = est.value();
        self.err = err.value().iter().map(|z: &Complex64| z.re).collect();
        self.floor = floor.value().iter().map(|z: &Complex64| z.re).collect();
    }
}

/// The final regions, the totals of their estimates and errors, whether they
/// converged, and the number of subdivisions made.
type Outcome = (Vec<Region>, Vec<Complex64>, Vec<f64>, bool, usize);

/// The adaptive loop.
#[allow(clippy::too_many_arguments)]
fn run(
    sampler: &mut Sampler<'_>, rule: Rule, tpl: &Template, maps: &[Map], boxes: Vec<(Vec<f64>, Vec<f64>)>,
    atol: f64, rtol: f64, max_subdivisions: usize, batch: usize,
) -> PMFResult<Outcome> {
    let first: Vec<Region> = evaluate_round(sampler, tpl, maps, boxes)?;
    let mut st: State = State::new(first[0].est.len());
    for r in first {
        st.add(r);
    }
    let mut subdivisions: usize = 0;
    let converged: bool = loop {
        if !st.finite() {
            break false;
        }
        // Confirm a stop on exact sums, not on the running ones. A tolerance
        // that rounding puts out of reach stops here too, rather than after
        // `max_subdivisions` splits that could not have reached it
        if st.stalled(atol, rtol) {
            st.resync();
            if st.met(atol, rtol) {
                break true;
            }
            if st.stalled(atol, rtol) {
                break false;
            }
        }
        if subdivisions >= max_subdivisions {
            break false;
        }
        let take: usize = batch.min(max_subdivisions - subdivisions);
        let mut parents: Vec<Region> = Vec::with_capacity(take);
        while parents.len() < take {
            match st.pop_worst() {
                Some(r) => parents.push(r),
                None => break,
            }
        }
        let mut children: Vec<(Vec<f64>, Vec<f64>)> = Vec::new();
        let mut narrow: bool = false;
        for p in &parents {
            let axis: Option<usize> = match rule {
                Rule::Product(_) => None,
                Rule::GenzMalik => p.axis,
            };
            match split(p, axis, tpl.reach) {
                Some(halves) => children.extend(halves),
                None => narrow = true,
            }
        }
        if narrow {
            for p in parents {
                st.add(p);
            }
            break false;
        }
        subdivisions += parents.len();
        for r in evaluate_round(sampler, tpl, maps, children)? {
            st.add(r);
        }
    };
    st.resync();
    let regions: Vec<Region> = st.slots.into_iter().flatten().collect();
    Ok((regions, st.est, st.err, converged, subdivisions))
}

/// Limits as a vector of reals: a number, or a sequence of them.
fn limits(obj: &Bound<'_, PyAny>, name: &str) -> PMFResult<Vec<f64>> {
    if let Ok(x) = obj.extract::<f64>() {
        return Ok(vec![x]);
    }
    obj.extract::<Vec<f64>>()
        .map_err(|_| PMFError::type_error(format!("{name} must be a real number or a 1-D sequence of them.")))
}

/// `workers` as where values come from: direct calls (`None`), or a map-like
/// callable with `f` bound to `args`; with the regions a round splits, and
/// the thread pool to close afterwards, if one was made.
fn parse_workers<'py>(
    py: Python<'py>, workers: Option<&Bound<'py, PyAny>>, f: &Bound<'py, PyAny>, extra: &[Bound<'py, PyAny>],
) -> PMFResult<(Mapper<'py>, usize, Option<Bound<'py, PyAny>>)> {
    let bound = || -> PyResult<Bound<'py, PyAny>> {
        if extra.is_empty() {
            return Ok(f.clone());
        }
        let args: Bound<'py, PyTuple> = PyTuple::new(py, extra.iter())?;
        Ok(Bound::new(py, BoundIntegrand::new(f.clone().unbind(), args.unbind()))?.into_any())
    };
    let cpus = || -> usize { std::thread::available_parallelism().map_or(1, |n| n.get()) };
    match workers {
        None => Ok((None, 1, None)),
        Some(w) if w.is_none() => Ok((None, 1, None)),
        Some(w) if w.is_instance_of::<PyInt>() => {
            let threads: usize = match w.extract::<i64>()? {
                1 => return Ok((None, 1, None)),
                -1 => cpus(),
                n if n > 1 => n as usize,
                _ => return Err(PMFError::value("workers must be a positive integer, -1, or a map-like callable.")),
            };
            if threads == 1 {
                return Ok((None, 1, None));
            }
            let tp: Bound<'py, PyAny> = py.import("multiprocessing.pool")?.getattr("ThreadPool")?.call1((threads,))?;
            let map: Bound<'py, PyAny> = tp.getattr("map")?;
            Ok((Some((map, bound()?)), threads, Some(tp)))
        }
        Some(w) if w.is_callable() => Ok((Some((w.clone(), bound()?)), cpus(), None)),
        Some(_) => Err(PMFError::type_error("workers must be an integer or a map-like callable.")),
    }
}

// PYTHON
//-----------------------------------------------------------------------------#
/// # Adaptive Cubature [cubature]
/// Computes the integral of a function over a hyper-rectangle, all its
/// components at once, by globally adaptive cubature.
///
/// ## Description
/// `f` is vectorised over points: it receives an array `x` of shape
/// `(npoints, ndim)`, one point per row, and returns an array of shape
/// `(npoints, *output_shape)`, every component of which is integrated over
/// the same regions. The domain starts as one region (or as the grid that
/// `points` cuts it into); each region is integrated by a rule and by an
/// embedded rule of lower degree, whose difference is the error estimate of
/// each component, and the region whose largest component of error is
/// largest is split, until every component meets
/// `error ≤ atol + rtol·|estimate|`, or until rounding leaves no component
/// that does not meet it any room to improve. The points of a round reach `f`
/// in calls of at most 4,194,304 values (points times components), whole
/// regions to a call, so `f` may be called more than once per round.
///
/// With a Gauss-Kronrod rule, a region takes the product rule over every
/// axis, `21^ndim` (or `15^ndim`) points, and is split into `2^ndim` by
/// halving every axis. The Genz-Malik rule, for `ndim ≥ 2`, takes
/// `2^ndim + 2·ndim² + 2·ndim + 1` points and halves a region along the one
/// axis whose fourth difference is largest, so it scales to more
/// dimensions; its degree, 7, is lower than the 31 of `gk21`, so smooth
/// integrands in few dimensions converge faster with the latter.
///
/// An infinite limit is mapped onto a finite one, axis by axis: `[a, ∞)` by
/// `x = a + t/(1 - t)`, `(-∞, b]` by `x = b - t/(1 - t)`, and `(-∞, ∞)` by
/// `x = t/(1 - t²)`. Limits in decreasing order change the sign of the
/// integral, once per such axis. `f` is never evaluated on the boundary of a
/// region, unless the domain, or the gap between two `points`, is zero or only
/// a few hundred ulps wide on some axis: too narrow for the rule's points to
/// fall strictly inside it once rounded.
///
/// ## Arguments
/// * `f` — The integrand, `f(x, *args)`, with `x` of shape `(npoints, ndim)`,
///         returning an array of shape `(npoints, *output_shape)`.
/// * `a` — Lower limits, one per dimension; may be `-inf`.
/// * `b` — Upper limits, one per dimension; may be `inf`.
/// * `rule` — `'gk21'` (or `'gauss-kronrod'`), `'gk15'`, or `'genz-malik'`
///            (at least two dimensions) (default: `'gk21'`).
/// * `rtol` — Relative tolerance, non-negative (default: `1e-8`).
/// * `atol` — Absolute tolerance, non-negative (default: `0`).
/// * `max_subdivisions` — Most regions to split before stopping
///                        (default: `10000`).
/// * `args` — Extra arguments passed to `f` (default: `()`).
/// * `workers` — Parallel evaluation: `1` for none, an integer `n > 1` (or
///               `-1` for one per CPU) for a pool of `n` threads, or a
///               map-like callable such as `multiprocessing.Pool.map`, called
///               as `workers(func, chunks)` with one chunk of points per
///               region. Each round then splits as many regions as there are
///               workers, so the order of refinement, and the last digits of
///               the result, can differ from a serial run (default: `1`).
/// * `points` — Points, each of `ndim` coordinates, where `f` is difficult
///              or undefined: the domain is cut through each one along every
///              axis, so that it lies on the boundary of the first regions,
///              where `f` is never evaluated (default: `None`).
///
/// ## Returns
/// A `CubatureResult`, with:
/// * `estimate` — The integral: a number, or an array of `output_shape`.
/// * `error` — Its error estimate, component by component.
/// * `status` — `'converged'`, or `'not_converged'` if `max_subdivisions`
///              was reached first, a region could not be split further, the
///              error was down to what rounding alone accounts for, or a
///              value was not finite.
/// * `success` — `True` if `status` is `'converged'`.
/// * `subdivisions` — Number of regions split.
/// * `nfev` — Number of points at which `f` was evaluated.
/// * `regions` — The final regions, as `CubatureRegion`s.
/// * `atol`, `rtol` — The tolerances used.
///
/// ## Examples
/// ```
/// >>> import numpy as np
/// >>> from rustylab.integrate import cubature
///
/// >>> # The integral of exp(-x² - y²) over the plane is π
/// >>> res = cubature(lambda x: np.exp(-(x**2).sum(axis=1)), [-np.inf, -np.inf], [np.inf, np.inf])
/// >>> res.status, round(res.estimate, 8) == round(np.pi, 8)
/// ('converged', True)
///
/// >>> # x·y and (x·y)² over the unit square, at once
/// >>> f = lambda x: np.stack([x[:, 0] * x[:, 1], (x[:, 0] * x[:, 1])**2], axis=-1)
/// >>> res = cubature(f, [0, 0], [1, 1], rule='genz-malik')
/// >>> np.round(res.estimate, 12)
/// array([0.25      , 0.11111111])
///
/// >>> # Extra arguments: the integral of x^n over [0, 1]^3
/// >>> res = cubature(lambda x, n: x.prod(axis=1)**n, [0, 0, 0], [1, 1, 1], args=(2,))
/// >>> round(res.estimate, 12) == round(1 / 27, 12)
/// True
/// ```
///
/// ## References
/// * Genz, A. C., & Malik, A. A. (1980). Remarks on algorithm 006: An
///   adaptive algorithm for numerical integration over an N-dimensional
///   rectangular region. *Journal of Computational and Applied Mathematics*,
///   6(4), 295–302.
/// * [Cubature](https://en.wikipedia.org/wiki/Numerical_integration#Multidimensional_integrals)
#[pyfunction(name = "cubature")]
#[pyo3(
    signature = (
        f,
        a,
        b,
        *,
        rule = "gk21",
        rtol = 1e-8,
        atol = 0.0,
        max_subdivisions = 10000,
        args = None,
        workers = None,
        points = None
    ),
    text_signature = "(f, a, b, *, rule='gk21', rtol=1e-08, atol=0, max_subdivisions=10000, args=(), workers=1, points=None)"
)]
#[allow(clippy::too_many_arguments)]
pub fn cubature_py<'py>(
    py: Python<'py>,
    f: Bound<'py, PyAny>,
    a: Bound<'py, PyAny>,
    b: Bound<'py, PyAny>,
    rule: &str,
    rtol: f64,
    atol: f64,
    max_subdivisions: i64,
    args: Option<Bound<'py, PyAny>>,
    workers: Option<Bound<'py, PyAny>>,
    points: Option<Bound<'py, PyAny>>,
) -> PMFResult<CubatureResult> {
    // ---- Options
    if !f.is_callable() {
        return Err(PMFError::type_error("f must be callable."));
    }
    let (a, b): (Vec<f64>, Vec<f64>) = (limits(&a, "a")?, limits(&b, "b")?);
    if a.len() != b.len() || a.is_empty() {
        return Err(PMFError::value(format!(
            "a and b must hold one limit per dimension, at least one: got {} and {}.", a.len(), b.len()
        )));
    }
    if a.iter().chain(&b).any(|x: &f64| x.is_nan()) {
        return Err(PMFError::value("The integration limits must not be NaN."));
    }
    for (v, name) in [(rtol, "rtol"), (atol, "atol")] {
        if v.is_nan() || v < 0.0 {
            return Err(PMFError::value(format!("{name} must be non-negative.")));
        }
    }
    if max_subdivisions < 0 {
        return Err(PMFError::value("max_subdivisions must be a non-negative integer."));
    }
    let n: usize = a.len();
    let rule: Rule = match rule {
        "gk21" | "gauss-kronrod" => Rule::Product(gk21()),
        "gk15" => Rule::Product(gk15()),
        "genz-malik" => {
            if n < 2 {
                return Err(PMFError::value("The Genz-Malik rule needs at least two dimensions."));
            }
            Rule::GenzMalik
        }
        other => return Err(PMFError::value(format!(
            "Unknown rule '{other}': expected 'gk21', 'gauss-kronrod', 'gk15' or 'genz-malik'."
        ))),
    };
    if rule.points(n).is_none_or(|k: usize| k > CUBATURE_MAX_RULE_POINTS) {
        return Err(PMFError::value(format!(
            "The rule would take more than {CUBATURE_MAX_RULE_POINTS} points per region in {n} dimensions; \
             try rule='genz-malik'."
        )));
    }

    // ---- Each axis in increasing order, mapped onto a finite range in t
    let mut sign: f64 = 1.0;
    let mut maps: Vec<Map> = Vec::with_capacity(n);
    let mut edges: Vec<Vec<f64>> = Vec::with_capacity(n);
    let mut bounds: Vec<(f64, f64)> = Vec::with_capacity(n);
    for (&ai, &bi) in a.iter().zip(&b) {
        let (lo, hi): (f64, f64) = if ai > bi {
            sign = -sign;
            (bi, ai)
        } else {
            (ai, bi)
        };
        let map: Map = match (lo.is_finite(), hi.is_finite()) {
            (true, true) => Map::Finite,
            (true, false) => Map::Upper(lo),
            (false, true) => Map::Lower(hi),
            // Equal infinite limits: an empty range, held as one of zero width at 0
            (false, false) if lo == hi => Map::Finite,
            (false, false) => Map::Both,
        };
        let (t_lo, t_hi): (f64, f64) = match map {
            Map::Finite if !lo.is_finite() => (0.0, 0.0),
            Map::Finite => (lo, hi),
            Map::Upper(_) | Map::Lower(_) => (0.0, 1.0),
            Map::Both => (-1.0, 1.0),
        };
        maps.push(map);
        edges.push(vec![t_lo, t_hi]);
        bounds.push((lo, hi));
    }

    // ---- Break points: each one inside the closed domain cuts every axis on
    // which it lies strictly inside
    if let Some(p) = points.as_ref().filter(|p: &&Bound<'py, PyAny>| !p.is_none()) {
        let refuse = || PMFError::type_error(format!("points must be a sequence of points of {n} coordinates each."));
        let list: Vec<Vec<f64>> = p.extract().map_err(|_| refuse())?;
        for q in list {
            if q.len() != n {
                return Err(refuse());
            }
            if !q.iter().zip(&bounds).all(|(&x, &(lo, hi)): (&f64, &(f64, f64))| lo <= x && x <= hi) {
                continue;
            }
            for (d, &x) in q.iter().enumerate() {
                if bounds[d].0 < x && x < bounds[d].1 {
                    let t: f64 = maps[d].t(x);
                    let e: &mut Vec<f64> = &mut edges[d];
                    if e[0] < t && t < e[e.len() - 1] {
                        e.push(t);
                    }
                }
            }
        }
        for e in &mut edges {
            e.sort_by(f64::total_cmp);
            e.dedup();
        }
    }
    let mut boxes: Vec<(Vec<f64>, Vec<f64>)> = vec![(Vec::with_capacity(n), Vec::with_capacity(n))];
    for e in &edges {
        let spans: Vec<(f64, f64)> = if e.len() == 1 { vec![(e[0], e[0])] } else { e.windows(2).map(|w: &[f64]| (w[0], w[1])).collect() };
        boxes = boxes.into_iter().flat_map(|(lo, hi): (Vec<f64>, Vec<f64>)| spans.iter().map(move |&(l, h): &(f64, f64)| {
            let (mut lo, mut hi): (Vec<f64>, Vec<f64>) = (lo.clone(), hi.clone());
            lo.push(l);
            hi.push(h);
            (lo, hi)
        })).collect();
    }

    // ---- Where values come from
    let slot = ErrSlot::new();
    let extra: Vec<Bound<'py, PyAny>> = extra_args(args.as_ref());
    let (mapper, batch, pool): (Mapper<'py>, usize, Option<Bound<'py, PyAny>>) = parse_workers(py, workers.as_ref(), &f, &extra)?;
    let mut sampler: Sampler<'py> = Sampler {
        py, cb: Callback::new(py, f, extra, slot.clone()), mapper, shape: None, complex: false, nfev: 0,
    };

    let tpl: Template = py.detach(|| Template::new(rule, n));
    let outcome: PMFResult<Outcome> = run(&mut sampler, rule, &tpl, &maps, boxes, atol, rtol, max_subdivisions as usize, batch);
    if let Some(tp) = pool {
        tp.call_method0("terminate")?;
    }
    let (mut regions, est, err, converged, subdivisions): Outcome = outcome?;

    // ---- The result
    let shape: Vec<usize> = sampler.shape.clone().unwrap_or_default();
    let complex: bool = sampler.complex;
    let emit = |values: &[Complex64]| -> PyResult<Bound<'py, PyAny>> {
        let signed: Vec<Complex64> = values.iter().map(|z: &Complex64| Complex64::new(sign * z.re, sign * z.im)).collect();
        if complex {
            write(py, &signed, &shape)
        } else {
            write(py, &signed.iter().map(|z: &Complex64| z.re).collect::<Vec<f64>>(), &shape)
        }
    };
    let end = |map: &Map, t: f64, lo: f64, hi: f64| -> f64 {
        // An empty range was held in t as [0, 0]: its end is the limit itself
        if lo == hi { lo } else { map.end(t) }
    };
    regions.sort_by(|p: &Region, q: &Region| {
        p.lo.iter().zip(&q.lo).map(|(x, y): (&f64, &f64)| x.total_cmp(y)).find(|o: &Ordering| o.is_ne()).unwrap_or(Ordering::Equal)
    });
    let mut list: Vec<Bound<'py, PyAny>> = Vec::with_capacity(regions.len());
    for r in &regions {
        let ra: Vec<f64> = (0..n).map(|d: usize| end(&maps[d], r.lo[d], bounds[d].0, bounds[d].1)).collect();
        let rb: Vec<f64> = (0..n).map(|d: usize| end(&maps[d], r.hi[d], bounds[d].0, bounds[d].1)).collect();
        let region: CubatureRegion = CubatureRegion {
            a: write(py, &ra, &[n])?.unbind(),
            b: write(py, &rb, &[n])?.unbind(),
            error: write(py, &r.err, &shape)?.unbind(),
            estimate: emit(&r.est)?.unbind(),
        };
        list.push(Bound::new(py, region)?.into_any());
    }
    Ok(CubatureResult {
        atol,
        error: write(py, &err, &shape)?.unbind(),
        estimate: emit(&est)?.unbind(),
        nfev: sampler.nfev,
        regions: PyList::new(py, list)?.unbind(),
        rtol,
        status: if converged { "converged" } else { "not_converged" }.to_owned(),
        subdivisions,
    })
}
