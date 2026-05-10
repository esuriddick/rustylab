//-----------------------------------------------------------------------------#
// ---- CRATES (PYTHON)
//-----------------------------------------------------------------------------#
use pyo3::prelude::*;
use pyo3::types::PyDict;

//-----------------------------------------------------------------------------#
// ---- MODULE STATS - FUNCTIONS
//-----------------------------------------------------------------------------#
pub mod bernoulli;
pub mod binom;
pub mod norm;
pub mod poisson;
pub mod randint;

//-----------------------------------------------------------------------------#
// ---- PYTHON INTEGRATION
//-----------------------------------------------------------------------------#
#[allow(dead_code)]
pub fn register_py(m: &Bound<'_, PyModule>) -> PyResult<()> {
    let py = m.py();
    let sys = py.import("sys")?;

    // Submodule: bernoulli
    let bernoulli_mod: Bound<'_, PyModule> = PyModule::new(m.py(), "bernoulli")?; // Create submodule
    bernoulli::register_py(&bernoulli_mod)?; // Register functions in the submodule
    m.add_submodule(&bernoulli_mod)?; // Attach as attribute
    let modules: Bound<'_, PyDict> = sys.getattr("modules")?.cast_into()?; // Register as importable module name (1/2)
    modules.set_item("rustylab.stats.bernoulli", &bernoulli_mod)?; // Register as importable module name (2/2)

    // Submodule: binom
    let binom_mod: Bound<'_, PyModule> = PyModule::new(m.py(), "binom")?; // Create submodule
    binom::register_py(&binom_mod)?; // Register functions in the submodule
    m.add_submodule(&binom_mod)?; // Attach as attribute
    let modules: Bound<'_, PyDict> = sys.getattr("modules")?.cast_into()?; // Register as importable module name (1/2)
    modules.set_item("rustylab.stats.binom", &binom_mod)?; // Register as importable module name (2/2)

    // Submodule: norm
    let norm_mod: Bound<'_, PyModule> = PyModule::new(m.py(), "norm")?; // Create submodule
    norm::register_py(&norm_mod)?; // Register functions in the submodule
    m.add_submodule(&norm_mod)?; // Attach as attribute
    let modules: Bound<'_, PyDict> = sys.getattr("modules")?.cast_into()?; // Register as importable module name (1/2)
    modules.set_item("rustylab.stats.norm", &norm_mod)?; // Register as importable module name (2/2)

    // Submodule: poisson
    let poisson_mod: Bound<'_, PyModule> = PyModule::new(m.py(), "poisson")?; // Create submodule
    poisson::register_py(&poisson_mod)?; // Register functions in the submodule
    m.add_submodule(&poisson_mod)?; // Attach as attribute
    let modules: Bound<'_, PyDict> = sys.getattr("modules")?.cast_into()?; // Register as importable module name (1/2)
    modules.set_item("rustylab.stats.poisson", &poisson_mod)?; // Register as importable module name (2/2)

    // Submodule: randint
    let randint_mod: Bound<'_, PyModule> = PyModule::new(m.py(), "randint")?; // Create submodule
    randint::register_py(&randint_mod)?; // Register functions in the submodule
    m.add_submodule(&randint_mod)?; // Attach as attribute
    let modules: Bound<'_, PyDict> = sys.getattr("modules")?.cast_into()?; // Register as importable module name (1/2)
    modules.set_item("rustylab.stats.randint", &randint_mod)?; // Register as importable module name (2/2)

    Ok(())
}