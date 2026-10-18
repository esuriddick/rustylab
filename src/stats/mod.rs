//-----------------------------------------------------------------------------#
// ---- CRATES (PYTHON)
//-----------------------------------------------------------------------------#
use pyo3::prelude::*;
use pyo3::types::PyDict;

//-----------------------------------------------------------------------------#
// ---- MODULE STATS - FUNCTIONS
//-----------------------------------------------------------------------------#

// DESCRIPTIVE STATISTICS
pub mod descriptive;

// HYPOTHESIS TESTING
pub mod ttest_1samp;

// PROBABILITY DISTRIBUTIONS
pub mod bernoulli;
pub mod beta;
pub mod binom;
pub mod cauchy;
pub mod chi2;
pub mod expon;
pub mod f;
pub mod gamma;
pub mod norm;
pub mod poisson;
pub mod randint;
pub mod t;
pub mod uniform;

//-----------------------------------------------------------------------------#
// ---- PYTHON INTEGRATION
//-----------------------------------------------------------------------------#
pub fn register_py(m: &Bound<'_, PyModule>) -> PyResult<()> {
    let py = m.py();
    let sys = py.import("sys")?;

    // DESCRIPTIVE STATISTICS
    // Submodule: descriptive
    let descriptive_mod: Bound<'_, PyModule> = PyModule::new(m.py(), "descriptive")?; // Create submodule
    descriptive::register_py(&descriptive_mod)?; // Register functions in the submodule
    m.add_submodule(&descriptive_mod)?; // Attach as attribute
    let modules: Bound<'_, PyDict> = sys.getattr("modules")?.cast_into()?; // Register as importable module name (1/2)
    modules.set_item("rustylab.stats.descriptive", &descriptive_mod)?; // Register as importable module name (2/2)

    // HYPOTHESIS TESTING
    m.add_function(wrap_pyfunction!(ttest_1samp::ttest_1samp_py, m)?)?;

    // PROBABILITY DISTRIBUTIONS
    // Submodule: bernoulli
    let bernoulli_mod: Bound<'_, PyModule> = PyModule::new(m.py(), "bernoulli")?; // Create submodule
    bernoulli::register_py(&bernoulli_mod)?; // Register functions in the submodule
    m.add_submodule(&bernoulli_mod)?; // Attach as attribute
    let modules: Bound<'_, PyDict> = sys.getattr("modules")?.cast_into()?; // Register as importable module name (1/2)
    modules.set_item("rustylab.stats.bernoulli", &bernoulli_mod)?; // Register as importable module name (2/2)

    // Submodule: beta
    let beta_mod: Bound<'_, PyModule> = PyModule::new(m.py(), "beta")?; // Create submodule
    beta::register_py(&beta_mod)?; // Register functions in the submodule
    m.add_submodule(&beta_mod)?; // Attach as attribute
    let modules: Bound<'_, PyDict> = sys.getattr("modules")?.cast_into()?; // Register as importable module name (1/2)
    modules.set_item("rustylab.stats.beta", &beta_mod)?; // Register as importable module name (2/2)

    // Submodule: binom
    let binom_mod: Bound<'_, PyModule> = PyModule::new(m.py(), "binom")?; // Create submodule
    binom::register_py(&binom_mod)?; // Register functions in the submodule
    m.add_submodule(&binom_mod)?; // Attach as attribute
    let modules: Bound<'_, PyDict> = sys.getattr("modules")?.cast_into()?; // Register as importable module name (1/2)
    modules.set_item("rustylab.stats.binom", &binom_mod)?; // Register as importable module name (2/2)

    // Submodule: cauchy
    let cauchy_mod: Bound<'_, PyModule> = PyModule::new(m.py(), "cauchy")?; // Create submodule
    cauchy::register_py(&cauchy_mod)?; // Register functions in the submodule
    m.add_submodule(&cauchy_mod)?; // Attach as attribute
    let modules: Bound<'_, PyDict> = sys.getattr("modules")?.cast_into()?; // Register as importable module name (1/2)
    modules.set_item("rustylab.stats.cauchy", &cauchy_mod)?; // Register as importable module name (2/2)

    // Submodule: chi2
    let chi2_mod: Bound<'_, PyModule> = PyModule::new(m.py(), "chi2")?; // Create submodule
    chi2::register_py(&chi2_mod)?; // Register functions in the submodule
    m.add_submodule(&chi2_mod)?; // Attach as attribute
    let modules: Bound<'_, PyDict> = sys.getattr("modules")?.cast_into()?; // Register as importable module name (1/2)
    modules.set_item("rustylab.stats.chi2", &chi2_mod)?; // Register as importable module name (2/2)

    // Submodule: expon
    let expon_mod: Bound<'_, PyModule> = PyModule::new(m.py(), "expon")?; // Create submodule
    expon::register_py(&expon_mod)?; // Register functions in the submodule
    m.add_submodule(&expon_mod)?; // Attach as attribute
    let modules: Bound<'_, PyDict> = sys.getattr("modules")?.cast_into()?; // Register as importable module name (1/2)
    modules.set_item("rustylab.stats.expon", &expon_mod)?; // Register as importable module name (2/2)

    // Submodule: f
    let f_mod: Bound<'_, PyModule> = PyModule::new(m.py(), "f")?; // Create submodule
    f::register_py(&f_mod)?; // Register functions in the submodule
    m.add_submodule(&f_mod)?; // Attach as attribute
    let modules: Bound<'_, PyDict> = sys.getattr("modules")?.cast_into()?; // Register as importable module name (1/2)
    modules.set_item("rustylab.stats.f", &f_mod)?; // Register as importable module name (2/2)

    // Submodule: gamma
    let gamma_mod: Bound<'_, PyModule> = PyModule::new(m.py(), "gamma")?; // Create submodule
    gamma::register_py(&gamma_mod)?; // Register functions in the submodule
    m.add_submodule(&gamma_mod)?; // Attach as attribute
    let modules: Bound<'_, PyDict> = sys.getattr("modules")?.cast_into()?; // Register as importable module name (1/2)
    modules.set_item("rustylab.stats.gamma", &gamma_mod)?; // Register as importable module name (2/2)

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

    // Submodule: t
    let t_mod: Bound<'_, PyModule> = PyModule::new(m.py(), "t")?; // Create submodule
    t::register_py(&t_mod)?; // Register functions in the submodule
    m.add_submodule(&t_mod)?; // Attach as attribute
    let modules: Bound<'_, PyDict> = sys.getattr("modules")?.cast_into()?; // Register as importable module name (1/2)
    modules.set_item("rustylab.stats.t", &t_mod)?; // Register as importable module name (2/2)

    // Submodule: uniform
    let uniform_mod: Bound<'_, PyModule> = PyModule::new(m.py(), "uniform")?; // Create submodule
    uniform::register_py(&uniform_mod)?; // Register functions in the submodule
    m.add_submodule(&uniform_mod)?; // Attach as attribute
    let modules: Bound<'_, PyDict> = sys.getattr("modules")?.cast_into()?; // Register as importable module name (1/2)
    modules.set_item("rustylab.stats.uniform", &uniform_mod)?; // Register as importable module name (2/2)

    Ok(())
}