use pyo3::prelude::*;

#[pyfunction]
#[allow(dead_code)]
pub fn factorial(n: u128) -> u128 {
    return (1..=n).product()
}

#[allow(dead_code)]
pub fn init(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(factorial, m)?)?;

    Ok(())
}
