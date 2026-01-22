use pyo3::prelude::*;

#[path = "stats.rs"]
mod stats;

#[path = "utils.rs"]
mod utils;

pub fn init(m: &Bound<'_, PyModule>) -> PyResult<()> {

    // Module stats
    let sub = PyModule::new(m.py(), "stats")?;
    stats::init(&sub)?;
    m.add_submodule(&sub)?;

    // Module utils
    let sub = PyModule::new(m.py(), "utils")?;
    utils::init(&sub)?;
    m.add_submodule(&sub)?;

    Ok(())
}
