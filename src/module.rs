use pyo3::prelude::*;

#[path = "stats.rs"]
mod stats;

#[path = "special.rs"]
mod special;

pub fn init(m: &Bound<'_, PyModule>) -> PyResult<()> {

    // Module stats
    let sub = PyModule::new(m.py(), "stats")?;
    stats::init(&sub)?;
    m.add_submodule(&sub)?;

    // Module special
    let sub = PyModule::new(m.py(), "special")?;
    special::init(&sub)?;
    m.add_submodule(&sub)?;

    Ok(())
}
