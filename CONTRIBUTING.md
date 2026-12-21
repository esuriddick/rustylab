# Contributing to RustyLab
Thank you for your interest in RustyLab! Every kind of contribution is welcome: reporting something that is broken, suggesting a feature, improving the documentation, or writing code.

## Reporting a problem or asking a question

Something not working as expected? A feature you would like to see, but you are not sure how to approach it? Open an issue on the [Issues Page](https://codeberg.org/esuriddick/rustylab/issues).

Start the title with one of these three tags, so the issue can be sorted at a glance:

- **FEATURE** — propose a new feature, or an improvement to an existing one.
- **BUG** — report behaviour that is wrong or unexpected.
- **HELP** — ask anything that does not fit the two categories above.

For example:

```
[FEATURE] Generalized Linear Models
[BUG] Function special.factorial is not returning the correct value
[HELP] How to install RustyLab in Python?
```

## Contributing code

### What you need installed

* **Rust** 1.92.0 or newer — install it with [rustup](https://rustup.rs).
* **Python** 3.12 or newer for development. (The wheels published to PyPI support Python 3.10 and up; development itself targets 3.12+.)

You do not install `maturin` separately — it is pinned in `requirements.txt` and arrives with the Development environment below.

Optional, but what the maintainer uses:

* **Python package manager:** [uv](https://docs.astral.sh/uv/) — a faster drop-in for `pip` and `venv`. Every command in this guide also works with plain `python -m venv` and `pip`.
* **IDE:** [Positron](https://positron.posit.co/)
* **Quarto, with its TinyTeX** — only if you add or change an equation, to draw its image. See [Equations](#equations).

[RELEASING.md § Prerequisites](RELEASING.md#prerequisites) carries the full table with exact versions, including the tools only maintainers need.

### How the project is laid out

RustyLab is a hybrid package: a Rust core plus a Python layer, both shipped together in the wheel. Knowing which half you are editing tells you whether a rebuild is needed: `src/**` is compiled, so it needs one; `python/rustylab/**` is live as soon as you save.

* **`src/**`** — the Rust core, where the real work happens. Functions come in two flavours:

   * *Eager* functions, exposed to Python with `pyo3`. These take plain numbers or lists and return results immediately (e.g., `cauchy.pdf(0.0)`).
   * *Expression* functions, exposed with `#[polars_expr]`. These plug into Polars and run over a whole column inside a query. Each one is compiled into the shared library under a name (an "exported symbol") that Python later looks up by string.

* **`python/rustylab/**`** — the Python layer. The modules under `expr/**` are thin wrappers: each one calls `register_plugin_function(..., function_name="…")`, and that `function_name` **must** be spelled exactly like the symbol the Rust side exported. If the two drift apart, the function simply is not found at runtime.
* **`tests/**`** and **`benchmarks/**`** — the numerical accuracy suite and the benchmark notebooks.
* **`images/equations/**`** — the equation images the doc comments link to, drawn by `docs/_tools/equations.py`. Never edited by hand, and never deleted. See [Equations](#equations).
* **`docs/**`** — the Quarto sources for the wiki. `docs/_tools/` holds the generator and its manifest, `docs/_generated/` is the generator's output and is git-ignored, and the `*.qmd` files at the top level are committed stubs that do nothing but `{{< include >}}` the generated fragments. **No function documentation is written here** — all of it is extracted from the doc comments in `src/**`. Rendering the wiki with `quarto` is a maintainer step performed at release time ([RELEASING.md](RELEASING.md) <ins>Step 5</ins>); you need `quarto` to contribute documentation only if you add or change an equation, and then only for its LaTeX distribution (see [Equations](#equations)).

### Getting set up

**1. Clone the repository**

```bash
git clone https://codeberg.org/esuriddick/rustylab.git
cd rustylab
```

**2. Create the virtual environments**

There are three, because they need different things installed:

* **Development** (`requirements.txt`) — has `maturin`, the tool that compiles the Rust core and installs the whole package into the active environment. This is the one you build and experiment in.
* **Testing** (`tests/requirements-testing.txt`) — has `pytest` plus `numpy`, `scipy` and `mpmath`, which the numerical accuracy tests compare RustyLab's results against.
* **Benchmarking** (`benchmarks/requirements-benchmarking.txt`) — has the packages the benchmark notebooks measure against.

Each block below starts from the repository root.

Development:

```bash
uv venv
uv pip install -r requirements.txt
```

Testing:

```bash
uv venv tests/.venv
uv pip install --python tests/.venv -r tests/requirements-testing.txt
```

Benchmarking:

```bash
uv venv benchmarks/.venv
uv pip install --python benchmarks/.venv -r benchmarks/requirements-benchmarking.txt
```

### Building and trying your changes

From the repository root, with the Development environment active:

```bash
# Linux / macOS
source .venv/bin/activate
maturin develop --release --strip
```

```powershell
# Windows
.\.venv\Scripts\activate
maturin develop --release --strip
```

You can now `import rustylab` in that environment and try it out directly.

One thing to watch: `maturin develop` treats this as a mixed Rust/Python project — it reports `🍹 Building a mixed python/rust project` and `✏️ Setting installed package as editable`. It compiles the core into your working tree at `python/rustylab/rustylab.abi3.so`, and *links* the Python half rather than copying it: `site-packages` gets a `rustylab.pth` pointing back at `python/`.

So a Python-only edit is live the moment you save it. Only a change under `src/**` needs another `maturin develop`.

To confirm what your environment imports:

```bash
python -c "import pathlib, rustylab; print(pathlib.Path(rustylab.__file__).parent)"
```

It should print a path inside this repository. If it prints one inside `site-packages`, you have a copied install instead — rebuild after Python edits too, or restore the link with `uv pip install -e .`.

#### Faster builds while prototyping

`--release` builds with whole-program link-time optimisation and a single codegen unit. That produces the fastest extension, but it is slow to compile. While you are iterating on a change under `src/**`, you can build with the `proto` profile instead, from the same activated Development environment:

```bash
maturin develop --profile proto
```

The `proto` profile (defined in `Cargo.toml`) keeps `opt-level = 3` but drops LTO, compiles in parallel and reuses earlier work, so rebuilds are much quicker. It already strips the binary, so `--strip` is not needed. Do not add `--release`: maturin rejects it alongside `--profile`.

> **`proto` is for prototyping, not for release.** Its extension behaves the same but runs somewhat slower, and it overwrites the same `python/rustylab/rustylab.abi3.so` as a release build. Use it to try things out and to run tests while iterating. Before your final test run, before benchmarking and before submitting your changes, rebuild with `maturin develop --release --strip`.

### Writing the code

Please follow the existing project structure, and create a new module only when there is really no existing home for your function. RustyLab aims to stay conceptually close to the established Python libraries — SciPy, scikit-learn, statsmodels — so that someone who knows those can guess their way around this one.

When you add a function or a class:

* Document it (see below), so others can understand and review your work.
* Make sure it is testable.
* Add tests, and benchmarks where they are meaningful.

> Benchmarks live in the `benchmarks` folder as Jupyter notebooks — see [Running the benchmarks](#running-the-benchmarks).

### Writing the documentation

Documentation is written **once**, as a Rust doc comment in `src/**`. Both the wiki page and the Python wrapper's docstring are generated from that single source, which is why nothing in `docs/**` is ever edited by hand.

**1. Write the doc comment** directly above the `#[pyfunction]` or `#[pyclass]`:

````rust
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
````

The first line has a fixed shape: `/// # <Display Title> [<name>]`. The title becomes the wiki heading, and the function signature is appended to it automatically.

The sections must appear in the order below. Anything that is not on this list is treated as a typo and rejected:

| Section | Required? |
|---|---|
| *(lead paragraph)* or `## Description` | yes, by convention — see the note below |
| `## Mathematical Definition` | optional |
| `## Arguments` | yes, when the item takes parameters |
| `## Methods` | classes only |
| `## Returns` | yes |
| `## Notes` | optional |
| `## Examples` | yes — it is executed as a doctest |
| `## Polars` | optional — how the eager form relates to the expression form |
| `## Expression` | optional — what differs in the expression form |
| `## References` | yes |

`tests/test_docs_contract.py` is what enforces this: it rejects unknown sections, checks the order, requires `## Arguments` exactly when the signature takes parameters, and requires the three sections listed in `manifest.py`'s `REQUIRED_SECTIONS` — `## Returns`, `## Examples`, `## References`. The lead paragraph and `## Methods` are house style: a reviewer will ask for them, CI will not.

Every parameter in the signature needs its own bullet under `## Arguments`:

```rust
/// * `x` — Evaluation point of the PDF.
```

#### Equations

Equations go under `## Mathematical Definition`, as an image whose LaTeX sits in a plain `// tex:` comment directly above it. A `//` comment is not part of the doc comment, so the LaTeX never reaches `help()` or the wiki - only the image does:

```rust
/// ## Mathematical Definition
/// For a Cauchy distribution with location `loc` and scale `scale`, the PDF is:
///
// tex: f(x|x_0,\gamma)=\frac{1}{\pi\gamma\left[1+\left(\frac{x-x_0}{\gamma}\right)^2\right]}
/// ![cauchy.pdf(x, loc, scale)](https://codeberg.org/esuriddick/rustylab/raw/branch/main/images/equations/d5d78448d15b8ee3.svg)
///
```

For a new equation, write the `// tex:` line and an image line below it with any link, for example `.../images/equations/new.svg`. Then, from the repository root:

```bash
python docs/_tools/equations.py sync
```

`sync` replaces the link with the equation's own address - the first 16 hex digits of a SHA-256 of its LaTeX - and draws the image into `images/equations/` unless another function already uses the same equation. Commit the Rust file together with any new files under `images/equations/`. To change an equation, edit its `// tex:` line and run `sync` again: the new LaTeX gets a new image, and the old one stays for released versions.

* Write the LaTeX for math mode, without `$...$`. `amsmath` and `amssymb` are loaded.
* A long equation may continue on more `// tex:` lines directly below the first; they are joined with spaces.
* Never delete, rename or edit a file in `images/equations/`, even one nothing links to any more: the docstrings of released versions still point at it.
* `sync` needs Quarto's TinyTeX on `PATH`, plus `dvisvgm` - set it up as in [RELEASING.md § Prerequisites](RELEASING.md#prerequisites), *Setting up TinyTeX*. Without it, write the `// tex:` line, leave a placeholder link, and say so in your pull request: the maintainer draws it. `tests/test_equations.py` fails until then.

**2. Register it for the wiki** by adding one `Item` to the appropriate `Fragment` in `docs/_tools/manifest.py`:

```python
Item("rustylab.stats.cauchy.pdf", "src/stats/prob_dists/cauchy.rs")
```

The first argument is the dotted path on the built module; the second is the Rust file the "source code" badge links to. Pass `signature="(...)"` only when the automatically detected `__text_signature__` is not the spelling you want documented.

If your function belongs on a **new** page — a new module, or a new distribution — that page's stub does not exist yet. `docs/_tools/make_stubs.py` writes it:

```bash
python docs/_tools/make_stubs.py            # dry run: prints `same` or `write` per page
python docs/_tools/make_stubs.py --apply    # only when the dry run printed `write`
```

Commit the resulting `docs/*.qmd`. Stubs are source, not build output — `docs/_generated` is the generated half and is gitignored, while the stubs are committed even though they contain nothing but `{{< include >}}` lines. Adding an `Item` to a page that already exists needs no stub change.

**3. Point the expression wrapper at it**, if the function has an expression form. In `python/rustylab/expr/**`:

```python
@doc_from("rustylab.stats.cauchy.pdf")
def pdf(x: IntoExpr, loc: IntoExpr = 0.0, scale: IntoExpr = 1.0) -> pl.Expr:
    return register_plugin_function(
        plugin_path=_LIB,
        function_name="stats_cauchy_pdf_expr",
        ...
    )
```

Two different strings are in play here, and it is worth keeping them apart:

* `@doc_from` takes the dotted path of the **eager twin** — the same path with `expr.` removed. It is what pulls the documentation across.
* `function_name` is the symbol `#[polars_expr]` exported on the Rust side, and it must match character for character. `tests/test_plugin_symbols.py` checks this for you.

Write a docstring on the wrapper only if you deliberately want to override the inherited one. Anything genuinely specific to the expression form belongs in the `## Expression` section of the Rust doc comment instead, so that the wiki gets it too.

**4. Rebuild it.** The doc comment is compiled into the extension, so your changes are not live until you rebuild. From the repository root:

```bash
# Linux / macOS
source .venv/bin/activate
maturin develop --release --strip
```

```powershell
# Windows
.\.venv\Scripts\activate
maturin develop --release --strip
```

Then run the documentation tests — see [Running the tests](#running-the-tests).

### Extra requirements for expression functions

An expression function is not finished until all three of these exist:

1. The Rust implementation, exposed with `#[polars_expr]` in the right `crate::` module.
2. The Python wrapper in `python/rustylab/expr/**`, decorated as shown above.
3. A test that collects the expression under **both** Polars engines — the `in-memory` engine and the `streaming` engine — and checks that they agree. The streaming engine processes data in chunks, so this is what catches a function that quietly depends on seeing the whole column at once.

### Running the tests

The Testing environment does not build anything on its own, so build the package and copy the result across. Remove the previous copy first — otherwise a stale `rustylab.abi3.so` is what ends up being tested:

```bash
# Linux / macOS
## Build new version
source .venv/bin/activate
maturin develop --release --strip

## Copy-paste the new version into the Testing environment
rm -rf tests/.venv/lib/python3.12/site-packages/rustylab
cp -r python/rustylab tests/.venv/lib/python3.12/site-packages

## Activate the Testing environment
source tests/.venv/bin/activate
```

> When using a Linux or macOS operating system, adjust `python3.12` if your Testing environment was created with a different Python version.

```powershell
# Windows
## Build new version
.\.venv\Scripts\activate
maturin develop --release --strip

## Copy-paste the new version into the Testing environment
Remove-Item -Recurse -Force tests\.venv\Lib\site-packages\rustylab
Copy-Item -Recurse python\rustylab tests\.venv\Lib\site-packages\

## Activate the Testing environment
.\tests\.venv\Scripts\activate
```

Then confirm the copy matches the working tree. With the Testing environment active, this must print nothing:

```bash
diff -r --exclude=__pycache__ python/rustylab "$(python -c 'import pathlib, rustylab; print(pathlib.Path(rustylab.__file__).parent)')"
```

> **Any difference means the copy is stale.** Re-run the block above — rebuilding alone does not update the Testing environment.

To run the documentation tests, from the repository root:

```bash
pytest tests/test_docs_contract.py tests/test_doc_examples.py tests/test_equations.py -q
```

* `test_docs_contract.py` fails if a doc comment is missing a required section, has its sections out of order, leaves a parameter undocumented, or documents an item that is absent from the manifest.
* `test_doc_examples.py` runs every `## Examples` block as a doctest, so the output you write there has to be exactly what the function returns.
* `test_equations.py` fails if an equation link does not match the `// tex:` line above it, if its image is missing from `images/equations/`, or if a doc comment still links to an external equation renderer. It needs no TeX installation and no build.

To run the whole suite, from the repository root:
```bash
pytest
```

### Running the benchmarks

Benchmarks are Jupyter notebooks under `benchmarks/`. Numbers are only comparable when they come from the same build, and that build must be a release build: never benchmark a `--profile proto` build (see [Faster builds while prototyping](#faster-builds-while-prototyping)). Put the current release build into the Benchmarking environment the same way as for the Testing one:

```bash
# Linux / macOS
## Build new version
source .venv/bin/activate
maturin develop --release --strip

## Copy-paste the new version into the Benchmarking environment
rm -rf benchmarks/.venv/lib/python3.12/site-packages/rustylab
cp -r python/rustylab benchmarks/.venv/lib/python3.12/site-packages

## Activate the Benchmarking environment
source benchmarks/.venv/bin/activate
```

> When using a Linux or macOS operating system, adjust `python3.12` if your Benchmarking environment was created with a different Python version.

```powershell
# Windows
## Build new version
.\.venv\Scripts\activate
maturin develop --release --strip

## Copy-paste the new version into the Benchmarking environment
Remove-Item -Recurse -Force benchmarks\.venv\Lib\site-packages\rustylab
Copy-Item -Recurse python\rustylab benchmarks\.venv\Lib\site-packages\

## Activate the Benchmarking environment
.\benchmarks\.venv\Scripts\activate
```

Then confirm the copy matches the working tree. With the Benchmarking environment active, this must print nothing:

```bash
diff -r --exclude=__pycache__ python/rustylab "$(python -c 'import pathlib, rustylab; print(pathlib.Path(rustylab.__file__).parent)')"
```

> **Any difference means the copy is stale.** Re-run the block above — rebuilding alone does not update the Benchmarking environment.

Subsequently, open each `bench_*.ipynb` from an editor pointed at that environment, clear all outputs, restart the kernel, and re-run the notebook three times. `ipykernel` is not pinned in `requirements-benchmarking.txt`, so your editor will offer to install it the first time.

Finally, export the notebooks to Markdown:

```bash
cd benchmarks
jupyter nbconvert --to markdown *.ipynb
```

> On Linux, `benchmarks/export_notebooks.sh` does this for you.

### Commit messages

Commits follow the [Conventional Commits](https://www.conventionalcommits.org/en/v1.0.0/) specification — a short type, a colon, then the description:

```
docs: documentation only changes
feat: a new feature is introduced
fix: a bug is fixed
perf: code change that improves performance
refactor: code change that neither fixes a bug nor adds a feature
style: changes that do not affect the meaning of the code (whitespace, formatting, missing semi-colons, etc.)
test: add missing tests or correcting existing tests
```

### Submitting your changes

1. Fork the repository on Codeberg and create a branch for your work.
2. Make your changes, and make sure the test suite passes locally.
3. Push the branch to your fork and open a pull request against `main`.
4. If your change relates to an existing issue, mention it in the description.

The numerical accuracy suite (`.forgejo/workflows/num_acc_testing.yml`) runs on every push to `main` and whenever a pull request against `main` is closed — it does **not** run while your pull request is open. That is why it matters that the suite passes locally before you open one.

### License of contributions

By contributing, you agree that your contributions will be licensed under the [MIT license](https://opensource.org/license/MIT).
