use pyo3::prelude::*;
use pyo3::types::PyDict;

//-----------------------------------------------------------------------------#
// ---- CRATES
//-----------------------------------------------------------------------------#
mod pyerr;
mod constants;
mod special;


//-----------------------------------------------------------------------------#
// ---- MODULES
//-----------------------------------------------------------------------------#
#[pymodule]
fn rustylab(m: &Bound<'_, PyModule>) -> PyResult<()> {
    let py = m.py();

    // Submodule: special
    let special_mod: Bound<'_, PyModule> = PyModule::new(m.py(), "special")?; // Create submodule
    special::register_py(&special_mod)?; // Register functions in the submodule
    m.add_submodule(&special_mod)?; // Attach as attribute
    let sys = py.import("sys")?; // Register as importable module name (1/3)
    let modules: Bound<'_, PyDict> = sys.getattr("modules")?.cast_into()?; // Register as importable module name (2/3)
    modules.set_item("rustylab.special", &special_mod)?; // Register as importable module name (3/3)

    Ok(())
}
