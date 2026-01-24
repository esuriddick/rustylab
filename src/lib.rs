use pyo3::prelude::*;

// Load crates(s)
mod module;
mod special;
mod constants;

// Add Module
#[pymodule]
fn rustylab(m: &Bound<'_, PyModule>) -> PyResult<()> {
    module::init(m)
}
