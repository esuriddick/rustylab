use pyo3::prelude::*;

#[path = "./stats/binom.rs"]
mod binom;

pub fn init(m: &Bound<'_, PyModule>) -> PyResult<()> {

    // Discrete Distribution - Binomial
    let sub = PyModule::new(m.py(), "binom")?;
    binom::init(&sub)?;
    m.add_submodule(&sub)?;
    Ok(())
}
