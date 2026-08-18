# Contributing to RustyLab
Thank you for your interest in contributing to RustyLab! Contributions of all kinds are welcome — whether you want to report an issue, propose a feature, improve documentation, or submit code.

## Getting Help
Something is not working as expected? Is there a feature you would like to see implemented but are unsure how to approach it? Please head to the [Issues Page](https://codeberg.org/esuriddick/rustylab/issues) and open an issue.

When creating an issue, please include one of the following tags in the title:

- **FEATURE** — propose a new feature or an improvement to an existing one.
- **BUG** — report unexpected or incorrect behaviour.
- **HELP** — ask a question that does not fit the categories above.

Examples:

```bash
[FEATURE] Generalized Linear Models
[BUG] Function special.factorial is not returning the correct value
[HELP] How to install RustyLab in Python?
```

## Propose your own code

### Prerequisites

* **Python:** 3.12 or higher for development; released wheels support 3.10+.
* **Rust:** 1.92.0 or higher

### Optional Tools

* **Python package manager:** [uv](https://docs.astral.sh/uv/)
* **IDE:** [Positron](https://positron.posit.co/)

### Project layout

RustyLab is a hybrid package - a Rust core plus a Python layer, both shipped in the wheel:

* `src/**` - the Rust core. Eager functions are exposed with `pyo3`; expression functions
  are exposed with `#[polars_expr]`, which turns each one into an exported symbol.
* `python/rustylab/**` - the Python layer. The `expr/**` modules are thin wrappers that call
  `register_plugin_function(..., function_name="…")`, where the name **must** match the
  symbol exported by the Rust side.
* `tests/**` and `benchmarks/**` - the numerical accuracy suite and the benchmark notebooks.
* `docs/**` - the Quarto sources rendered into the Wiki.

### Quick setup
1. **Clone the repository**:
```bash
git clone https://codeberg.org/esuriddick/rustylab.git
cd rustylab
```

2. **Set up the required virtual environments**

There are three virtual environments, namely:

* **Development** (`./requirements.txt`) — includes `maturin` for building and packaging Rust-based Python extension.
* **Benchmarking** (`./benchmarks/requirements-benchmarking.txt`) — includes packages required for benchmarking.
* **Testing** (`./tests/requirements-testing.txt`) — includes packages used for numerical accuracy tests.

If you use `uv`, you can create the Development environment with:
```bash
uv venv
uv pip install -r requirements.txt 
```

To set up the Benchmarking environment:
```bash
cd benchmarks
uv venv
uv pip install -r requirements-benchmarking.txt
```

To set up the Testing environment:
```bash
cd ../ # To return to the repository's root folder
cd tests
uv venv
uv pip install -r requirements-testing.txt
```

### Development Workflow
Please follow the existing project structure and create new modules only when necessary. RustyLab aims to maintain conceptual alignment with established Python libraries such as SciPy, scikit-learn, and statsmodels.

When adding new functions or classes:

- Provide clear documentation, so others can understand and review your work.
- Ensure your implementation is testable.
- Include benchmarks and tests where appropriate.

An expression function is not finished until all five exist:

1. The Rust implementation, exposed with `#[polars_expr]` in the right `crate::` module;
2. The Python wrapper in `python/rustylab/expr/**`, whose `function_name` matches the exported symbol - `tests/test_plugin_symbols.py` enforces this;
3. A test that collects the expression under **both** the `in-memory` and `streaming` engines and compares the results;
4. A docstring on both sides - the eager one in `src/**`, the expression one in the Python wrapper;
5. The matching section in `docs/**`.

To debug your work before submission, build the RustyLab Python package using the Development environment:
```bash
source .venv/bin/activate # Linux / macOS
.\.venv\Scripts\activate  # Windows
maturin develop --release --strip
```

`maturin develop` installs **both** halves of the package, and it *copies* the modules under `python/rustylab/**` into `site-packages`. A Python-only edit is therefore not live: rebuild after touching `python/rustylab/**`, exactly as you would after touching `src/**`.

This allows you to import and test RustyLab directly from your local environment.

### Commit Guidelines
Commits should follow the [Conventional Commits](https://www.conventionalcommits.org/en/v1.0.0/) specification. Examples:
```
docs: documentation only changes
feat: a new feature is introduced
fix: a bug is fixed
perf: code change that improves performance
refactor: code change that neither fixes a bug nor adds a feature
style: changes that do not affect the meaning of the code (whitespace, formatting, missing semi-colons, etc.)
test: add missing tests or correcting existing tests
```

### Licence of contributions
By contributing, you agree that your contributions will be licensed under the [MIT licence](https://opensource.org/license/MIT).