//-----------------------------------------------------------------------------#
// ---- CRATES (PYTHON)
//-----------------------------------------------------------------------------#
use pyo3::prelude::*;
use pyo3::types::{PyList, PyIterator};
use numpy::PyReadonlyArray1;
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
    let n: usize = partials.len();
    let result: f64 = match n {
        0 => 0.0,
        1 => partials[0],
        _ => {
            let (hi, lo) = two_sum(partials[n - 1], partials[n - 2]);
            if lo == 0.0 {
                hi
            } else {
                let lo: f64 = partials[..n - 2]
                    .iter()
                    .copied()
                    .fold(lo, |acc, p| acc + p);
                hi + lo
            }
        }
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

    // Fast path: NumPy array — zero-copy slice, no per-element FFI crossing
    if let Ok(arr) = iterable.extract::<PyReadonlyArray1<f64>>() {
        let slice = arr.as_slice().map_err(|e| PMFError::value(e.to_string()))?;
        return fsum(slice.iter().copied());
    }

    // Fast path: Python list — bulk-extract without iterator protocol overhead
    if let Ok(list) = iterable.cast::<PyList>() {
        let extracted: Vec<f64> = list.iter()
            .map(|item| item.extract::<f64>().map_err(PMFError::from))
            .collect::<PMFResult<_>>()?;
        return fsum(extracted);
    }

    // Slow path: arbitrary iterable — unavoidable per-element FFI crossing
    let extracted: Vec<f64> = PyIterator::from_object(iterable)?
        .map(|item| item?.extract::<f64>().map_err(PMFError::from))
        .collect::<PMFResult<_>>()?;
    fsum(extracted)
}