//-----------------------------------------------------------------------------#
// ---- CRATES (PYTHON)
//-----------------------------------------------------------------------------#
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyComplex, PyFloat, PyInt, PyList, PySequence, PyString};
use crate::pyerr::{PMFError, PMFResult};

//-----------------------------------------------------------------------------#
// ---- CRATES (RUST)
//-----------------------------------------------------------------------------#
use crate::constants::INTEGRATE_DIRECT_READ_MIN_BYTES;
use crate::optimize::pycall::{NumPy, PyNumber};
use crate::utils::Complex64;

//-----------------------------------------------------------------------------#
// ---- N-DIMENSIONAL ARRAYS ACROSS THE BOUNDARY
//-----------------------------------------------------------------------------#
// Arrays cross as flat C-order buffers with their shape. With NumPy present,
// `np.asarray` decides the shape and the kind, and the data moves in one
// block; without it, nested sequences are walked by hand and results go back
// as nested lists. NumPy stays an optional dependency, as in `optimize`.

// RUST
//-----------------------------------------------------------------------------#
/// Real or complex values, flat in C order.
#[derive(Debug, Clone)]
pub enum Data {
    Real(Vec<f64>),
    Complex(Vec<Complex64>),
}

impl Data {
    /// The values as complex numbers, real ones with a zero imaginary part.
    pub fn into_complex(self) -> Vec<Complex64> {
        match self {
            Data::Complex(v) => v,
            Data::Real(v) => v.into_iter().map(|x: f64| Complex64::new(x, 0.0)).collect(),
        }
    }
}

/// A read array: its values and its shape (empty for a single number).
#[derive(Debug, Clone)]
pub struct NdArray {
    pub data: Data,
    pub shape: Vec<usize>,
}

/// `arr` as a flat C-order vector of `T`. A large array that is C-contiguous,
/// aligned and native-endian once converted to `T::DTYPE` - as any array NumPy
/// built is - is copied once, straight from the address
/// `__array_interface__` gives; anything else goes through `tobytes`, which
/// fixes the layout at the price of a second copy. The GIL stays held, so no
/// other Python thread can write to the buffer mid-copy.
fn read_numbers<'py, T: PyNumber>(np: &NumPy<'py>, arr: &Bound<'py, PyAny>) -> PyResult<Vec<T>> {
    let typed: Bound<'py, PyAny> = np.asarray.call1((arr, T::DTYPE))?;
    let n: usize = typed.getattr("size")?.extract()?;
    if n * T::SIZE < INTEGRATE_DIRECT_READ_MIN_BYTES {
        return np.read(&typed);
    }
    let flags: Bound<'py, PyAny> = typed.getattr("flags")?;
    let direct: bool = flags.getattr("c_contiguous")?.extract::<bool>()?
        && flags.getattr("aligned")?.extract::<bool>()?
        && typed.getattr("dtype")?.getattr("isnative")?.extract::<bool>()?;
    if !direct {
        return np.read(&typed);
    }
    let (addr, _readonly): (usize, bool) = typed.getattr("__array_interface__")?.get_item("data")?.extract()?;
    // SAFETY: `typed` stays alive for the whole copy and holds `n > 0` aligned,
    // initialised values of native `T::DTYPE` from `addr` in C order; every bit
    // pattern is a valid `PyNumber`; and the GIL is held, so nothing else runs
    // Python code that could write to the buffer meanwhile.
    let src: &[T] = unsafe { std::slice::from_raw_parts(addr as *const T, n) };
    Ok(src.to_vec())
}

/// Read `obj` as an array of real or complex numbers. `name` goes into the
/// error raised for anything else.
pub fn read<'py>(py: Python<'py>, obj: &Bound<'py, PyAny>, name: &str) -> PMFResult<NdArray> {
    let refuse = || -> PMFError {
        PMFError::type_error(format!("{name} must be a number or an array of real or complex numbers."))
    };
    if obj.is_exact_instance_of::<PyFloat>() || obj.is_exact_instance_of::<PyInt>() {
        return Ok(NdArray { data: Data::Real(vec![obj.extract()?]), shape: vec![] });
    }
    if obj.is_exact_instance_of::<PyComplex>() {
        return Ok(NdArray { data: Data::Complex(vec![Complex64::from_py(obj)?]), shape: vec![] });
    }
    let Some(np) = NumPy::get(py) else {
        return read_nested(obj).ok_or_else(refuse);
    };
    let arr: Bound<'py, PyAny> = np.asarray.call1((obj,)).map_err(|_| refuse())?;
    let kind: String = arr.getattr("dtype")?.getattr("kind")?.extract()?;
    let shape: Vec<usize> = arr.getattr("shape")?.extract()?;
    let data: Data = match kind.as_str() {
        "b" | "i" | "u" | "f" => Data::Real(read_numbers(&np, &arr).map_err(|_| refuse())?),
        "c" => Data::Complex(read_numbers(&np, &arr)?),
        "O" => {
            let items: Vec<Bound<'py, PyAny>> = arr.call_method0("ravel")?.try_iter()?.collect::<PyResult<_>>()?;
            match items.iter().map(<f64 as PyNumber>::from_py).collect::<PyResult<Vec<f64>>>() {
                Ok(v) => Data::Real(v),
                Err(_) => Data::Complex(
                    items.iter().map(Complex64::from_py).collect::<PyResult<_>>().map_err(|_| refuse())?,
                ),
            }
        }
        _ => return Err(refuse()),
    };
    Ok(NdArray { data, shape })
}

/// Without NumPy: a number, or nested sequences of numbers of rectangular
/// shape.
fn read_nested(obj: &Bound<'_, PyAny>) -> Option<NdArray> {
    fn walk(
        obj: &Bound<'_, PyAny>, depth: usize, shape: &mut Vec<usize>, out: &mut Vec<Complex64>, complex: &mut bool,
    ) -> Option<()> {
        let is_seq: bool = obj.is_instance_of::<PySequence>()
            && !obj.is_instance_of::<PyString>()
            && !obj.is_instance_of::<PyBytes>();
        if !is_seq {
            if depth != shape.len() {
                return None;
            }
            if let Ok(x) = <f64 as PyNumber>::from_py(obj) {
                out.push(Complex64::new(x, 0.0));
                return Some(());
            }
            let z: Complex64 = Complex64::from_py(obj).ok()?;
            *complex = true;
            out.push(z);
            return Some(());
        }
        if depth >= 64 {
            return None;
        }
        let items: Vec<Bound<'_, PyAny>> = obj.try_iter().ok()?.collect::<PyResult<_>>().ok()?;
        if depth == shape.len() {
            if !out.is_empty() {
                // A sequence where an earlier element was a number: ragged
                return None;
            }
            shape.push(items.len());
        } else if shape[depth] != items.len() {
            return None;
        }
        for item in &items {
            walk(item, depth + 1, shape, out, complex)?;
        }
        Some(())
    }
    let mut shape: Vec<usize> = vec![];
    let mut out: Vec<Complex64> = vec![];
    let mut complex: bool = false;
    walk(obj, 0, &mut shape, &mut out, &mut complex)?;
    let expected: usize = shape.iter().product();
    if out.len() != expected {
        return None;
    }
    let data: Data = if complex {
        Data::Complex(out)
    } else {
        Data::Real(out.into_iter().map(|z: Complex64| z.re).collect())
    };
    Some(NdArray { data, shape })
}

/// `values` in `shape` as Python sees it: a single `float` or `complex` for an
/// empty shape, otherwise a NumPy array, or nested lists without NumPy.
pub fn write<'py, T: PyNumber>(py: Python<'py>, values: &[T], shape: &[usize]) -> PyResult<Bound<'py, PyAny>> {
    if shape.is_empty() {
        return Ok(values[0].to_py(py));
    }
    if let Some(np) = NumPy::get(py) {
        return np.array_of(py, values, shape);
    }
    nested(py, values, shape)
}

fn nested<'py, T: PyNumber>(py: Python<'py>, values: &[T], shape: &[usize]) -> PyResult<Bound<'py, PyAny>> {
    if shape.len() == 1 {
        let items: Vec<Bound<'py, PyAny>> = values.iter().map(|v: &T| v.to_py(py)).collect();
        return Ok(PyList::new(py, items)?.into_any());
    }
    let stride: usize = shape[1..].iter().product();
    let rows: Vec<Bound<'py, PyAny>> = (0..shape[0])
        .map(|i: usize| nested(py, &values[i * stride..(i + 1) * stride], &shape[1..]))
        .collect::<PyResult<_>>()?;
    Ok(PyList::new(py, rows)?.into_any())
}

/// A 32-bit integer array (or a list without NumPy).
pub fn int_array<'py>(py: Python<'py>, values: &[i32]) -> PyResult<Bound<'py, PyAny>> {
    let list: Bound<'py, PyList> = PyList::new(py, values)?;
    match NumPy::get(py) {
        Some(np) => np.asarray.call1((list, "int32")),
        None => Ok(list.into_any()),
    }
}
