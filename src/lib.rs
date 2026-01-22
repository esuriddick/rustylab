use pyo3::prelude::*;

// Load Module(s)
mod module;
mod utils;

// Add Module
#[pymodule]
fn stats_rs(m: &Bound<'_, PyModule>) -> PyResult<()> {
    module::init(m)
}
