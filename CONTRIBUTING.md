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
* `docs/**` - the Quarto sources for the Wiki. `docs/_tools/` holds the generator and its manifest; `docs/_generated/` is its output and is git-ignored; the `*.qmd` files at the top level are committed stubs that only `{{< include >}}` the generated fragments. No function documentation is written here - it all comes from the doc comments in `src/**`.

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

#### Documenting it

Documentation is written **once**, as a Rust doc comment in `src/**`. The wiki pages and the Python wrapper's docstring are both generated from it - nothing in `docs/**` is ever edited by hand.

1. **Write the doc comment** above the `#[pyfunction]` or `#[pyclass]`:

   ```rust
   /// # Probability Density Function [pdf]
   /// Computes the Probability Density Function (PDF) of the Cauchy distribution.
   ///
   /// ## Mathematical Definition
   /// ...
   /// ## Arguments
   /// * `x` — Evaluation point of the PDF.
   /// ## Returns
   /// ...
   /// ## Examples
   /// ```
   /// >>> from rustylab.stats import cauchy
   /// >>> cauchy.pdf(0.0)
   /// 0.3183098861837907
   /// ```
   /// ## References
   /// * [Cauchy Distribution](https://en.wikipedia.org/wiki/Cauchy_distribution)
   ```

   The first line is `/// # <Display Title> [<name>]` - the title becomes the wiki heading, and the signature is appended automatically.

   Sections must appear in this order, and any section not on the list is rejected as a typo:

   | Section | Required? |
   |---|---|
   | *(lead paragraph)* or `## Description` | yes |
   | `## Mathematical Definition` | optional |
   | `## Arguments` | yes, when the item takes parameters |
   | `## Methods` | classes only |
   | `## Returns` | yes |
   | `## Notes` | optional |
   | `## Examples` | yes - it is executed as a doctest |
   | `## Polars` | optional - how the eager form relates to the expression form |
   | `## Expression` | optional - what differs in the expression form |
   | `## References` | yes |

   Every parameter in the signature needs its own bullet under `## Arguments`:

   /// * x - Evaluation point of the PDF.

2. **Register it for the wiki** by adding one `Item` to the right `Fragment` in `docs/_tools/manifest.py`:

   ```python
   Item("rustylab.stats.cauchy.pdf", "src/stats/cauchy.rs")
   ```

   The first argument is the dotted path on the built module; the second is the Rust file behind the source-code badge. Pass `signature="(...)"` only when `__text_signature__` is not the spelling you want documented.

3. **Point the expression wrapper at it**, if the function has one. In `python/rustylab/expr/**`:

   ```python
   @doc_from("rustylab.stats.cauchy.pdf")
   def pdf(x: IntoExpr, loc: IntoExpr = 0.0, scale: IntoExpr = 1.0) -> pl.Expr:
       return register_plugin_function(
           plugin_path=_LIB,
           function_name="stats_cauchy_pdf_expr",
           ...
       )
   ```

   `@doc_from` takes the dotted path of the **eager twin** - the same path with `expr.` removed. It is separate from `function_name`, which is the symbol exported by `#[polars_expr]` and must match it exactly; `tests/test_plugin_symbols.py` enforces that. Write a docstring on the wrapper only to override the derived one - anything genuinely specific to the expression form belongs in `## Expression` instead, so the wiki gets it too.

4. **Rebuild and check.** The doc comment is compiled into the extension, so it is not live until you rebuild:

   ```bash
   maturin develop --release --strip
   cd tests
   ./.venv/bin/python -m pytest test_docs_contract.py test_doc_examples.py -q
   ```

   `test_docs_contract.py` fails if a doc comment is missing a required section, has its sections out of order, leaves a parameter undocumented, or documents an item absent from the manifest. `test_doc_examples.py` runs every `## Examples` block, so the outputs you write there must be exactly what the function returns.

An **expression** function is additionally not finished until all three exist:

1. The Rust implementation, exposed with `#[polars_expr]` in the right `crate::` module.
2. The Python wrapper in `python/rustylab/expr/**`, decorated as above.
3. A test that collects the expression under **both** the `in-memory` and `streaming` engines and compares the results.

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