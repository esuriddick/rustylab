//-----------------------------------------------------------------------------#
// ---- CRATES (PYTHON)
//-----------------------------------------------------------------------------#
use pyo3::prelude::*;
use crate::pyerr::{PMFError, PMFResult};

//-----------------------------------------------------------------------------#
// ---- CRATES (RUST)
//-----------------------------------------------------------------------------#
use crate::integrate::arrays::{read, write, Data, NdArray};
use crate::integrate::callback::{extra_args, Callback, ErrSlot};
use crate::integrate::rules::{gauss_legendre, GaussRule};
use crate::optimize::pycall::to_array;
use crate::utils::Complex64;

//-----------------------------------------------------------------------------#
// ---- FIXED-ORDER GAUSS-LEGENDRE QUADRATURE
//-----------------------------------------------------------------------------#

// RUST
//-----------------------------------------------------------------------------#
/// `Σ w_j v[o, j]` over the last axis of a block of rows of length `w.len()`,
/// scaled by `scale`. Each row's sum carries its rounding error (TwoSum), so a
/// high-order rule does not drift by `n·ε` the way a plain running sum does.
fn reduce<T>(values: &[T], w: &[f64], scale: f64, zero: T) -> Vec<T>
where
    T: Copy + std::ops::Add<Output = T> + std::ops::Sub<Output = T> + Weighted,
{
    values.chunks_exact(w.len())
        .map(|row: &[T]| {
            let (mut s, mut c): (T, T) = (zero, zero);
            for (&v, &wj) in row.iter().zip(w) {
                let x: T = v.times(wj);
                let t: T = s + x;
                let z: T = t - s;
                c = c + ((s - (t - z)) + (x - z));
                s = t;
            }
            let total: T = if s.finite() { s + c } else { s };
            total.times(scale)
        })
        .collect()
}

/// A value `reduce` can weight.
trait Weighted: Sized {
    fn times(self, k: f64) -> Self;
    fn finite(self) -> bool;
}

impl Weighted for f64 {
    fn times(self, k: f64) -> f64 {
        self * k
    }
    fn finite(self) -> bool {
        self.is_finite()
    }
}

impl Weighted for Complex64 {
    fn times(self, k: f64) -> Complex64 {
        Complex64::new(self.re * k, self.im * k)
    }
    fn finite(self) -> bool {
        self.is_finite()
    }
}

// PYTHON
//-----------------------------------------------------------------------------#
/// # Fixed-Order Gaussian Quadrature [fixed_quad]
/// Computes a definite integral with the `n`-point Gauss-Legendre rule.
///
/// ## Description
/// Evaluates `func` once, at all `n` nodes of the Gauss-Legendre rule mapped
/// onto `[a, b]`, and returns the weighted sum. The rule is exact for
/// polynomials of degree up to `2n - 1`. No error estimate is made: compare
/// two values of `n`, or use `quad`, when one is needed.
///
/// `func` must be vectorised: it receives all nodes as one array (a list
/// without NumPy) and returns their values in an array whose last axis has
/// length `n`. Leading axes are kept, so a function returning shape `(m, n)`
/// yields `m` integrals at once. A scalar return counts as a constant.
///
/// ## Arguments
/// * `func` — The integrand, `func(x, *args)`, vectorised over `x`.
/// * `a` — Lower limit; must be finite.
/// * `b` — Upper limit; must be finite.
/// * `args` — Extra arguments passed to `func` (default: `None`).
/// * `n` — Order of the rule, at least `1` (default: `5`).
///
/// ## Returns
/// `(val, None)`: the integral, a `float` (or `complex`), or an array for a
/// function with leading axes, and `None` in place of an error estimate.
///
/// ## Examples
/// ```
/// >>> import numpy as np
/// >>> from rustylab.integrate import fixed_quad
///
/// >>> val, _ = fixed_quad(np.cos, 0, 1)
/// >>> round(val, 12)
/// 0.841470984808
///
/// >>> val, _ = fixed_quad(lambda x: x**9, 0, 1, n=5)
/// >>> round(val, 14)
/// 0.1
///
/// >>> val, _ = fixed_quad(lambda x: np.vstack([x, x**2]), 0, 1)
/// >>> np.round(val, 12)
/// array([0.5       , 0.33333333])
/// ```
///
/// ## References
/// * [Gauss–Legendre quadrature](https://en.wikipedia.org/wiki/Gauss%E2%80%93Legendre_quadrature)
#[pyfunction(name = "fixed_quad")]
#[pyo3(signature = (func, a, b, args = None, n = 5))]
pub fn fixed_quad_py<'py>(
    py: Python<'py>,
    func: Bound<'py, PyAny>,
    a: f64,
    b: f64,
    args: Option<Bound<'py, PyAny>>,
    n: i64,
) -> PMFResult<Py<PyAny>> {
    if n < 1 {
        return Err(PMFError::value("n must be a positive integer."));
    }
    if !a.is_finite() || !b.is_finite() {
        return Err(PMFError::value("Gaussian quadrature is only available for finite limits."));
    }
    let n: usize = n as usize;
    let rule: GaussRule = py.detach(|| gauss_legendre(n));
    let half: f64 = 0.5 * (b - a);
    // Mapped about the centre, as `qk::kronrod` does: `a + half·(t + 1)` rounds
    // `t + 1` to an ulp of 1, which costs a node near 0 most of its digits, and
    // breaks the symmetry of the nodes on a symmetric range
    let center: f64 = 0.5 * (a + b);
    let xs: Vec<f64> = rule.nodes.iter().map(|t: &f64| center + half * t).collect();

    let slot = ErrSlot::new();
    let cb: Callback<'py> = Callback::new(py, func, extra_args(args.as_ref()), slot.clone());
    let returned: Option<Bound<'py, PyAny>> = cb.call(vec![to_array(py, &xs)?]);
    slot.check()?;
    let returned: Bound<'py, PyAny> = returned.expect("no error, so a value");
    let out: NdArray = read(py, &returned, "The value func returns")?;

    let value: Bound<'py, PyAny> = match out.shape.split_last() {
        None => match out.data {
            Data::Real(v) => write(py, &[(b - a) * v[0]], &[])?,
            Data::Complex(v) => {
                let s: f64 = b - a;
                write(py, &[Complex64::new(s * v[0].re, s * v[0].im)], &[])?
            }
        },
        Some((&last, lead)) => {
            if last != n {
                return Err(PMFError::value(format!(
                    "func must return its values along the last axis, of length n = {n}; got {last}."
                )));
            }
            match out.data {
                Data::Real(v) => {
                    let r: Vec<f64> = reduce(&v, &rule.weights, half, 0.0);
                    write(py, &r, lead)?
                }
                Data::Complex(v) => {
                    let r: Vec<Complex64> = reduce(&v, &rule.weights, half, Complex64::new(0.0, 0.0));
                    write(py, &r, lead)?
                }
            }
        }
    };
    Ok((value, py.None()).into_pyobject(py)?.into_any().unbind())
}
