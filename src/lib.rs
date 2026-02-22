//-----------------------------------------------------------------------------#
// ---- CRATES (PYTHON)
//-----------------------------------------------------------------------------#
use pyo3::prelude::*;
use pyo3::types::PyDict;

//-----------------------------------------------------------------------------#
// ---- CRATES (RUST)
//-----------------------------------------------------------------------------#
mod constants;
mod pyerr;
mod utils;
mod special;
mod stats;

//-----------------------------------------------------------------------------#
// ---- MODULES
//-----------------------------------------------------------------------------#
#[pymodule]
fn rustylab(m: &Bound<'_, PyModule>) -> PyResult<()> {
    let py = m.py();
    let sys = py.import("sys")?;

    // Submodule: special
    let special_mod: Bound<'_, PyModule> = PyModule::new(m.py(), "special")?; // Create submodule
    special::register_py(&special_mod)?; // Register functions in the submodule
    m.add_submodule(&special_mod)?; // Attach as attribute
    let modules: Bound<'_, PyDict> = sys.getattr("modules")?.cast_into()?; // Register as importable module name (1/2)
    modules.set_item("rustylab.special", &special_mod)?; // Register as importable module name (2/2)

    // Submodule: stats
    let stats_mod: Bound<'_, PyModule> = PyModule::new(m.py(), "stats")?; // Create submodule
    stats::register_py(&stats_mod)?; // Register functions in the submodule
    m.add_submodule(&stats_mod)?; // Attach as attribute
    let modules: Bound<'_, PyDict> = sys.getattr("modules")?.cast_into()?; // Register as importable module name (1/2)
    modules.set_item("rustylab.stats", &stats_mod)?; // Register as importable module name (2/2)

    Ok(())
}
