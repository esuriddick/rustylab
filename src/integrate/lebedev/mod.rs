//-----------------------------------------------------------------------------#
// ---- CRATES (PYTHON)
//-----------------------------------------------------------------------------#
use pyo3::prelude::*;
use crate::pyerr::{PMFError, PMFResult};

//-----------------------------------------------------------------------------#
// ---- CRATES (RUST)
//-----------------------------------------------------------------------------#
use std::f64::consts::PI;
use crate::integrate::arrays::write;

//-----------------------------------------------------------------------------#
// ---- MODULES
//-----------------------------------------------------------------------------#
// The published generators of every rule (`tables`); the expansion of a rule
// from them, and the Python side, live here.
pub mod tables;

//-----------------------------------------------------------------------------#
// ---- LEBEDEV QUADRATURE ON THE UNIT SPHERE
//-----------------------------------------------------------------------------#

// RUST
//-----------------------------------------------------------------------------#
/// One orbit of a Lebedev rule under the octahedral group with inversion
/// (order 48): a generating point, and the weight shared by all its images.
/// The coordinates a variant leaves out follow from the unit norm.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Orbit {
    /// The 6 points `(±1, 0, 0)`.
    A1(f64),
    /// The 12 points `(0, ±1/√2, ±1/√2)`.
    A2(f64),
    /// The 8 points `(±1/√3, ±1/√3, ±1/√3)`.
    A3(f64),
    /// The 24 points `(±a, ±a, ±b)`, `b = √(1 - 2a²)`.
    B(f64, f64),
    /// The 24 points `(±a, ±b, 0)`, `b = √(1 - a²)`.
    C(f64, f64),
    /// The 48 points `(±a, ±b, ±c)`, `c = √(1 - a² - b²)`.
    D(f64, f64, f64),
}

impl Orbit {
    /// The generating point, the number of distinct images and the weight of
    /// each image.
    fn generator(self) -> ([f64; 3], usize, f64) {
        match self {
            Orbit::A1(v) => ([1.0, 0.0, 0.0], 6, v),
            Orbit::A2(v) => {
                let a: f64 = 0.5_f64.sqrt();
                ([0.0, a, a], 12, v)
            }
            Orbit::A3(v) => {
                let a: f64 = (1.0_f64 / 3.0).sqrt();
                ([a, a, a], 8, v)
            }
            Orbit::B(a, v) => ([a, a, (1.0 - 2.0 * a * a).sqrt()], 24, v),
            Orbit::C(a, v) => ([a, (1.0 - a * a).sqrt(), 0.0], 24, v),
            Orbit::D(a, b, v) => ([a, b, (1.0 - a * a - b * b).sqrt()], 48, v),
        }
    }
}

/// The six orderings of the three axes.
const AXIS_PERMUTATIONS: [[usize; 3]; 6] = [[0, 1, 2], [1, 2, 0], [2, 0, 1], [0, 2, 1], [2, 1, 0], [1, 0, 2]];

/// Appends to `out` every image of `g` under the octahedral group with
/// inversion: each ordering of its coordinates, with each choice of signs.
/// A zero coordinate is never negated, and an image that repeats one already
/// made (two equal coordinates swapped) is dropped, so each point appears
/// once, with its coordinates exactly as `g` holds them up to sign. With
/// three distinct coordinates (the `C` and `D` orbits) no image can repeat,
/// and the search for one is skipped.
fn expand(g: [f64; 3], out: &mut Vec<[f64; 3]>) {
    let start: usize = out.len();
    let distinct: bool = g[0] != g[1] && g[1] != g[2] && g[0] != g[2];
    for p in AXIS_PERMUTATIONS {
        let base: [f64; 3] = [g[p[0]], g[p[1]], g[p[2]]];
        for signs in 0..8_u8 {
            let flip = |k: usize| -> bool { (signs >> k) & 1 == 1 };
            if (0..3).any(|k: usize| flip(k) && base[k] == 0.0) {
                continue;
            }
            let point: [f64; 3] = std::array::from_fn(|k: usize| if flip(k) { -base[k] } else { base[k] });
            if distinct || !out[start..].contains(&point) {
                out.push(point);
            }
        }
    }
}

/// A quadrature rule on the unit sphere: points on the sphere and their
/// weights, which sum to its area `4π`.
#[derive(Debug, Clone)]
pub struct SphereRule {
    pub points: Vec<[f64; 3]>,
    pub weights: Vec<f64>,
}

/// The Lebedev rule of algebraic order `order`: exact for every polynomial in
/// `(x, y, z)` of total degree up to `order` restricted to the unit sphere,
/// and invariant under the octahedral group with inversion. `None` unless
/// `order` is one of `tables::ORDERS`.
pub fn lebedev(order: usize) -> Option<SphereRule> {
    let orbits: &[Orbit] = tables::orbits(order)?;
    let size: usize = orbits.iter().map(|o: &Orbit| o.generator().1).sum();
    let mut points: Vec<[f64; 3]> = Vec::with_capacity(size);
    let mut weights: Vec<f64> = Vec::with_capacity(size);
    for &orbit in orbits {
        let (g, count, v): ([f64; 3], usize, f64) = orbit.generator();
        let before: usize = points.len();
        expand(g, &mut points);
        debug_assert_eq!(points.len() - before, count, "orbit {orbit:?} of order {order}");
        weights.resize(points.len(), 4.0 * PI * v);
    }
    Some(SphereRule { points, weights })
}

// PYTHON
//-----------------------------------------------------------------------------#
/// # Lebedev Quadrature on the Sphere [lebedev_rule]
/// Returns the points and weights of the Lebedev rule of order `n`.
///
/// ## Description
/// A Lebedev rule integrates functions over the surface of the unit sphere
/// as `Σ w_i f(x_i)`. The rule of order `n` is exact for every polynomial in
/// `(x, y, z)` of total degree up to `n`, and its points are invariant under
/// the 48 rotations and reflections of the cube, which makes it markedly
/// cheaper than a product of one-dimensional rules of the same degree: order
/// `131` takes 5810 points.
///
/// Rules exist for the 32 orders `3, 5, 7, ..., 31, 35, 41, 47, ..., 131`
/// (every odd order to 31, then every sixth from 35). The weights sum to
/// `4π`, the area of the sphere; a handful of rules (orders 13, 25 and 27)
/// have some negative weights.
///
/// For a sphere of radius `r` about `c`, use the points `c + r·x` and the
/// weights `r²·w`.
///
/// ## Arguments
/// * `n` — The order of the rule.
///
/// ## Returns
/// `(x, w)`: the points as an array of shape `(3, N)`, one column per point,
/// and their weights as an array of shape `(N,)` (nested lists and a list
/// without NumPy). Raises `NotImplementedError` when there is no rule of
/// order `n`.
///
/// ## Examples
/// ```
/// >>> import numpy as np
/// >>> from rustylab.integrate import lebedev_rule
///
/// >>> x, w = lebedev_rule(3)
/// >>> x.shape, w.shape
/// ((3, 6), (6,))
/// >>> round(float(w.sum()), 12)
/// 12.566370614359
///
/// >>> x, w = lebedev_rule(17)
/// >>> round(float(w @ (x[0]**4 * x[1]**2 * x[2]**10)), 14)
/// 0.00103384373627
///
/// >>> x, w = lebedev_rule(131)
/// >>> round(float(w @ np.exp(x[2])), 12)
/// 14.768013745765
/// ```
///
/// ## References
/// * V. I. Lebedev and D. N. Laikov, "A quadrature formula for the sphere of
///   the 131st algebraic order of accuracy", *Doklady Mathematics* 59(3),
///   1999, pp. 477-481.
/// * [Lebedev quadrature](https://en.wikipedia.org/wiki/Lebedev_quadrature)
#[pyfunction(name = "lebedev_rule")]
#[pyo3(signature = (n))]
pub fn lebedev_rule_py<'py>(py: Python<'py>, n: i64) -> PMFResult<Py<PyAny>> {
    let rule: Option<SphereRule> = usize::try_from(n).ok().and_then(lebedev);
    let Some(rule) = rule else {
        return Err(PMFError::not_implemented(format!(
            "Order n={n} not available. Available orders are {:?}.",
            tables::ORDERS
        )));
    };
    let size: usize = rule.weights.len();
    let coords: Vec<f64> = (0..3)
        .flat_map(|k: usize| rule.points.iter().map(move |p: &[f64; 3]| p[k]))
        .collect();
    let x: Bound<'py, PyAny> = write(py, &coords, &[3, size])?;
    let w: Bound<'py, PyAny> = write(py, &rule.weights, &[size])?;
    Ok((x, w).into_pyobject(py)?.into_any().unbind())
}
