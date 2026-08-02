# rustylab

A Python library with a Rust backend, built to merge and unify functionality
from SciPy, NumPy, statsmodels, scikit-learn, and river into a single API.

## Architecture

- Rust project where all functions are explicitly built for Python
  interoperability (via `pyo3` or similar crates).
- The project includes custom Rust modules that are part of this codebase,
  not external crates.
- Internal Rust functions are called through: `use crate::constants`,
  `use crate::optimize`, `use crate::special`, `use crate::stats`,
  `use crate::utils`, etc.

## How to work with me

- Do not edit files. Propose changes as suggestions or copy-pasteable
  code replacements, and show enough surrounding context that I can
  place the change myself.
- When suggesting a function, respect the existing `crate::` module
  boundaries above rather than introducing new top-level modules.
