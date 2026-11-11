//-----------------------------------------------------------------------------#
// ---- CRATES (PYTHON)
//-----------------------------------------------------------------------------#
use pyo3::prelude::*;
use pyo3::types::PyDict;
use pyo3_polars::PolarsAllocator;

//-----------------------------------------------------------------------------#
// ---- CRATES (RUST)
//-----------------------------------------------------------------------------#
mod constants;
mod pyerr;
mod integrate;
mod misc;
mod optimize;
mod utils;
mod special;
mod stats;

//-----------------------------------------------------------------------------#
// ---- CONFIGURATION
//-----------------------------------------------------------------------------#
#[global_allocator]
static ALLOC: PolarsAllocator = PolarsAllocator::new();

//-----------------------------------------------------------------------------#
// ---- MODULES
//-----------------------------------------------------------------------------#
#[pymodule]
fn rustylab(m: &Bound<'_, PyModule>) -> PyResult<()> {
    let py = m.py();
    let sys = py.import("sys")?;

    // Module: integrate
    let integrate_mod: Bound<'_, PyModule> = PyModule::new(m.py(), "integrate")?; // Create module
    integrate::register_py(&integrate_mod)?; // Register functions in the module
    m.add_submodule(&integrate_mod)?; // Attach as attribute
    let modules: Bound<'_, PyDict> = sys.getattr("modules")?.cast_into()?; // Register as importable module name (1/2)
    modules.set_item("rustylab.integrate", &integrate_mod)?; // Register as importable module name (2/2)

    // Module: misc
    let misc_mod: Bound<'_, PyModule> = PyModule::new(m.py(), "misc")?; // Create module
    misc::register_py(&misc_mod)?; // Register functions in the module
    m.add_submodule(&misc_mod)?; // Attach as attribute
    let modules: Bound<'_, PyDict> = sys.getattr("modules")?.cast_into()?; // Register as importable module name (1/2)
    modules.set_item("rustylab.misc", &misc_mod)?; // Register as importable module name (2/2)

    // Module: optimize
    let optimize_mod: Bound<'_, PyModule> = PyModule::new(m.py(), "optimize")?; // Create module
    optimize::register_py(&optimize_mod)?; // Register functions in the module
    m.add_submodule(&optimize_mod)?; // Attach as attribute
    let modules: Bound<'_, PyDict> = sys.getattr("modules")?.cast_into()?; // Register as importable module name (1/2)
    modules.set_item("rustylab.optimize", &optimize_mod)?; // Register as importable module name (2/2)

    // Module: special
    let special_mod: Bound<'_, PyModule> = PyModule::new(m.py(), "special")?; // Create module
    special::register_py(&special_mod)?; // Register functions in the module
    m.add_submodule(&special_mod)?; // Attach as attribute
    let modules: Bound<'_, PyDict> = sys.getattr("modules")?.cast_into()?; // Register as importable module name (1/2)
    modules.set_item("rustylab.special", &special_mod)?; // Register as importable module name (2/2)

    // Module: stats
    let stats_mod: Bound<'_, PyModule> = PyModule::new(m.py(), "stats")?; // Create module
    stats::register_py(&stats_mod)?; // Register functions in the module
    m.add_submodule(&stats_mod)?; // Attach as attribute
    let modules: Bound<'_, PyDict> = sys.getattr("modules")?.cast_into()?; // Register as importable module name (1/2)
    modules.set_item("rustylab.stats", &stats_mod)?; // Register as importable module name (2/2)

    Ok(())
}
