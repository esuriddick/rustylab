//-----------------------------------------------------------------------------#
// ---- CRATES (PYTHON)
//-----------------------------------------------------------------------------#
use pyo3::prelude::*;
use pyo3::types::{PyList, PyIterator};
use crate::pyerr::{PMFError, PMFResult};

//-----------------------------------------------------------------------------#
// ---- CRATES (RUST)
//-----------------------------------------------------------------------------#
use core::f64::{NAN, INFINITY, NEG_INFINITY};
use crate::utils::two_sum;

//-----------------------------------------------------------------------------#
// ---- FSUM FUNCTION
//-----------------------------------------------------------------------------#

// RUST
//-----------------------------------------------------------------------------#
pub fn fsum<I>(iter: I) -> PMFResult<f64>
where
    I: IntoIterator<Item = f64>,
{
    // Input(s)
    let mut pos_inf: bool = false;
    let mut neg_inf: bool = false;
    let mut partials: Vec<f64> = Vec::with_capacity(64);
 
    // Engine
    for mut x in iter {
 
        // Edge cases
        if !x.is_finite() {
            if x.is_nan() {
                return Ok(NAN);
            }
            if x.is_sign_positive() {
                pos_inf = true;
            } else {
                neg_inf = true;
            }
            continue;
        }
 
        if partials.len() == partials.capacity() {
            partials.reserve(1);
        }
 
        // Main distillation loop
        unsafe {
            let len: usize = partials.len();
            let ptr: *mut f64 = partials.as_mut_ptr();
            let mut i: usize = 0usize;
 
            for j in 0..len {
                let y: f64 = *ptr.add(j);
                let (hi, lo) = two_sum(x, y);
                if lo != 0.0 {
                    *ptr.add(i) = lo;
                    i += 1;
                }
                x = hi;
            }
            *ptr.add(i) = x;
            partials.set_len(i + 1);
        }
    }
 
    // Resolve infinities
    match (pos_inf, neg_inf) {
        (true, true)  => return Ok(NAN),
        (true, false) => return Ok(INFINITY),
        (false, true) => return Ok(NEG_INFINITY),
        (false, false) => {}
    }
 
    // Final summation
    let mut n: usize = partials.len();
    let result: f64 = if n == 0 { 0.0 } else {
        let mut hi: f64 = partials[n - 1];
        let mut lo: f64 = 0.0;
        while n > 1 {
            n -= 1;
            let (s, e) = two_sum(hi, partials[n - 1]);
            hi = s;
            lo = e;
            if lo != 0.0 { break; }
        }
        // Round-half-even across partials
        if n > 1 && ((lo < 0.0 && partials[n - 2] < 0.0)
                || (lo > 0.0 && partials[n - 2] > 0.0)) {
            let y: f64 = 2.0 * lo;
            let x2: f64 = hi + y;
            if y == x2 - hi { hi = x2; }
        }
        hi
    };
 
    // Output(s)
    if result.is_nan() {
        return Err(PMFError::overflow("An overflow error was encountered."));
    } else {
        return Ok(result)
    };
}

// PYTHON
//-----------------------------------------------------------------------------#
/// # fsum
/// Computes the exact floating-point sum of an iterable of values.
///
/// ## Mathematical Definition
/// Given a sequence of floating-point values `x₁, x₂, ..., xₙ`, `fsum` returns
/// the nearest IEEE 754 double to the exact infinite-precision sum:
/// 
/// ![fsum](https://latex.codecogs.com/svg.image?%5Ctext%7Bfsum%7D(x_1,%5Cldots,x_n)=%5Ctext%7Bround%7D%5C!%5Cleft(%5Csum_%7Bi=1%7D%5E%7Bn%7Dx_i%5Cright))
///
/// ## Arguments
/// * `iter` — An iterable of `f64` values.
/// 
/// ## Returns
/// The correctly-rounded sum of all input values.
///
/// ## Examples
/// ```
/// >>> from rustylab import misc as rl
/// 
/// >>> rl.fsum([0.1, 0.2, 0.3])
/// 0.6
/// 
/// >>> rl.fsum([1e100, -1e100, 1.0])
/// 1.0
/// 
/// >>> rl.fsum([1, float('inf'), 2])
/// inf
/// ```
/// 
/// ## References
/// * [Shewchuk (1997) — Adaptive Precision Floating-Point Arithmetic](https://doi.org/10.1007/PL00009321)
#[pyfunction(name = "fsum")]
pub fn fsum_py(iterable: &Bound<'_, PyAny>) -> PMFResult<f64> {
    // Fast path: Python list — stream elements straight into `fsum` instead of
    // collecting a throwaway `Vec<f64>` first. This drops one O(n) allocation
    // and the extra pass over that buffer. Extraction can fail, so the first
    // error is captured out-of-band; `map_while` stops the iterator on that
    // error (mirroring the short-circuit of the old `collect::<Result<_>>()?`),
    // and it takes precedence over whatever `fsum` computed on the prefix.
    if let Ok(list) = iterable.cast::<PyList>() {
        let mut err: Option<PMFError> = None;
        let result = fsum(list.iter().map_while(|item| {
            match item.extract::<f64>() {
                Ok(v) => Some(v),
                Err(e) => {
                    err = Some(PMFError::from(e));
                    None
                }
            }
        }));
        return match err {
            Some(e) => Err(e),
            None => result,
        };
    }
 
    // Slow path: arbitrary iterable — unavoidable per-element FFI crossing, but
    // still streamed (no intermediate Vec). Both the iteration step and the
    // extraction can fail; either failure is captured and stops the iterator.
    let mut err: Option<PMFError> = None;
    let result = fsum(
        PyIterator::from_object(iterable)?.map_while(|item| {
            match item.and_then(|obj| obj.extract::<f64>()) {
                Ok(v) => Some(v),
                Err(e) => {
                    err = Some(PMFError::from(e));
                    None
                }
            }
        })
    );
    match err {
        Some(e) => Err(e),
        None => result,
    }
}