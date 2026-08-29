# Releasing a New Version of RustyLab

This guide outlines the steps required to publish a new version of **RustyLab** to PyPI. Follow each step in order to ensure a smooth and reproducible release.

## Prerequisites

**Tools Requirements:**

| Tool       | Minimum Version | Notes                                                     |
|------------|-----------------|-----------------------------------------------------------|
| `git`      | 2.43.0+         | Configured with your credentials.                         |
| Rust       | 1.92.0+         | `rustup default stable`; builds the compiled core.        |
| `maturin`  | 1.14.1          | Pinned in `requirements.txt`; builds the hybrid wheel.    |
| `uv`       | 0.11.12+        | Python package manager.                                   |
| `quarto`   | 1.9.37+         | For documentation rendering.                              |
| Python     | 3.12+           | For development. Wheels target 3.10+ (`abi3-py310`).      |

**Access Requirements:**

* Maintainer access to the [Codeberg repository](https://codeberg.org/esuriddick/rustylab)
* Maintainer access to the [PyPI project](https://pypi.org/project/rustylab/)

## Release Workflow

### Step 1. Update Version and Dependencies

The package version lives in **one** place. `pyproject.toml` declares `dynamic = ["version"]`, so maturin reads it from `Cargo.toml`:

```toml
[package]
name = "rustylab"
version = "X.Y.Z"    # Semantic Versioning: https://semver.org/
(...)
```

Then review the dependency pins. RustyLab's Python layer is a **Polars plugin**, so the Python `polars` release must be ABI-compatible with the `polars` crate that the `pyo3-polars` version pulls in. A mismatch does not fail on `import rustylab` - it fails when a query is collected, which is why the pins below must move together:

| File | Pin | Current |
|------|-----|---------|
| `Cargo.toml` | `pyo3-polars` (drives the pair below) | `0.28.0` |
| `Cargo.toml` | `polars` crate | `0.55.2` |
| `Cargo.toml` | `pyo3` (with `abi3-py310`) | `0.29.2` |
| `pyproject.toml` | `dependencies` upper bound | `polars>=1.43.2,<1.44.0` |
| `requirements.txt` | `maturin`, `polars`, `polars-runtime-32` | `1.14.1`, `1.43.2`, `1.43.2` |
| `tests/requirements-testing.txt` | `polars`, `polars-runtime-32` | `1.43.2` |
| `benchmarks/requirements-benchmarking.txt` | `polars`, `polars-runtime-32` | `1.43.2` |

Order of operations when bumping:

1. Bump `pyo3-polars` in `Cargo.toml` and let `cargo update` resolve the `polars` and `pyo3` crate versions it requires.
2. Set the `pyproject.toml` `polars` bound to the matching Python `polars` release, keeping the `<1.(N+1).0` upper bound - the plugin ABI is not stable across minor releases.
3. Pin the same `polars` **and** `polars-runtime-32` version in all three requirements files, so the development, testing and benchmarking environments cannot disagree.
4. If the supported Python floor changes, update all of `requires-python`, the `abi3-pyXY` feature in `Cargo.toml`, and the `Programming Language :: Python :: 3.XY` classifiers.

### Step 2. Build the Package into the Testing Environment

RustyLab is a hybrid package: a compiled core plus the Python expression layer under `python/rustylab/`. `maturin develop` installs **both**, and it *copies* the Python modules into site-packages - so every edit under `python/rustylab/**` needs a rebuild, exactly like an edit under `src/`.

1. Clone the repository:

```bash
git clone https://codeberg.org/esuriddick/rustylab.git
cd rustylab
```

2. Set up the testing virtual environment, including the pinned `maturin`:

```bash
cd tests
uv venv
uv pip install -r requirements-testing.txt
uv pip install -r ../requirements.txt   # maturin, pinned in one place
```

3. Activate the virtual environment:

```bash
source .venv/bin/activate    # Linux / macOS
.\.venv\Scripts\activate     # Windows
```

4. Build and install from the repository root:

```bash
cd ..
maturin develop --release --strip
```

5. Confirm the installed Python layer matches the working tree. This must print nothing:

```bash
diff -r --exclude=__pycache__ --exclude='*.so' \
       python/rustylab \
       "$(python -c 'import pathlib, rustylab; print(pathlib.Path(rustylab.__file__).parent)')"
```

> **Any difference means the venv is stale.** Re-run `maturin develop --release --strip` before testing - otherwise the suite validates wrappers that will not be released.

### Step 3. Run Tests

All tests **must** pass before proceeding. The suite covers both surfaces of the package: the eager functions and the `rustylab.expr` Polars expressions, the latter compared across the `in-memory` and `streaming` engines.

1. With the testing environment from <ins>Step 2</ins> active, run:

```bash
pytest
```

> **Do not proceed if any tests fail.** In particular, `tests/test_plugin_symbols.py` failing means the Python layer references a plugin function the compiled library does not export - a mismatch that would otherwise surface only when a user collects a query.

### Step 4. Benchmarking

All benchmarks must be re-run and verified before releasing.

1. Set up the benchmarking virtual environment in the folder `benchmarks`:

```bash
cd benchmarks
uv venv
uv pip install -r requirements-benchmarking.txt
uv pip install -r ../requirements.txt   # maturin
```

2. Activate it, then build the package into it - benchmark numbers are only comparable if they come from the version being released:

```bash
source .venv/bin/activate        # Linux / macOS
.\.venv\Scripts\activate         # Windows
cd .. && maturin develop --release --strip && cd benchmarks
```

3. Open each `bench_*.ipynb` notebook, clear all outputs, restart the kernel, and re-run it **3 times**.

4. Convert all benchmark notebooks to Markdown:

```bash
jupyter nbconvert --to markdown *.ipynb
```

> **Linux shortcut:** Run `export_notebooks.sh` to perform the conversion automatically.

### Step 5. Wiki

1. Clone the wiki repository into the same parent directory as `rustylab`:

```bash
git clone https://codeberg.org/esuriddick/rustylab.wiki.git
```

2. Navigate to the root of the `rustylab` repository and activate the **Development** environment. The wiki is generated from the doc comments compiled into the installed extension, so it must be the current build - not the benchmarking environment left active by Step 4:

```bash
cd (...)/rustylab # Example
source .venv/bin/activate # Linux / macOS
.\.venv\Scripts\activate  # Windows
maturin develop --release --strip
```

> If a new module or distribution was added since the last release, its stub page must exist first. `python docs/_tools/make_stubs.py` lists every page; it prints `same` for pages already present and `write` for any that are missing. Run it with `--apply` only in that case, and commit the new stub - stubs are source, not build output.

3. Render. `quarto render` runs `docs/_tools/gen.py` first through the `pre-render` hook in `_quarto.yml`, so the fragments under `docs/_generated/` are rebuilt automatically. The output is written straight into the `rustylab.wiki` repository:

```bash
cd docs
quarto render
cd ..
```

### Step 6. Create a tag for the release

1. Navigate to the root of the `rustylab` repository:

```bash
cd (...)/rustylab # Example
```

2. Confirm you are on the correct branch:

```bash
git branch
```

3. Review the staged changes:

```bash
git status
```

4. Confirm no build artifacts are staged - in particular `python/rustylab/rustylab.abi3.so` and any `__pycache__/`. Both are gitignored; if either shows up as staged, the ignore rules were bypassed and the wheel would ship a stale binary.

5. Stage all changes:

```bash
git add .
```

6. Commit the release:

```bash
git commit -m "Release version X.Y.Z" # Replace X.Y.Z by the actual version
```

7. Create a version tag:

```bash
git tag vX.Y.Z # Replace X.Y.Z by the actual version
```

8. Push the branch and tag:

```bash
git push origin <branch-name> --tags # Replace <branch-name> with the branch's name
```

### Step 7. Merge into `main`

Merge the release branch into `main` via Codeberg UI, or `git` (inside `rustylab` repository):

```bash
git checkout main # Change to the main branch
git merge <branch-name> # Replace <branch-name> with the to be merged branch's name
git push origin main
```

This is also the right moment to push any updated Wiki files.

### Step 8. Mirror to GitHub

Codeberg CI only supports Linux. The `main` branch must be mirrored to the private GitHub repository, where Windows, macOS, and Linux builds are compiled via GitHub Actions.

1. Go to the repository's settings on Codeberg.

2. Press "Synchronize now" to trigger the mirror.

Once mirrored, the GitHub Actions workflow will start automatically.

### Step 9. Upload to PyPI

1. Download the compiled artifacts from the Actions tab on GitHub (listed under "Artifacts").

2. Create a `dist/` temporary folder in the `rustylab` repository and place the downloaded files there:
```
rustylab/
└── dist/
    ├── rustylab-X.Y.Z-cp310-abi3-win_*.whl
    ├── rustylab-X.Y.Z-cp310-abi3-macosx_*.whl
    ├── rustylab-X.Y.Z-cp310-abi3-manylinux_*.whl
    └── rustylab-X.Y.Z.tar.gz
```

3. Navigate to the repository root:

```bash
cd (...)/rustylab # Example
```

4. Verify every wheel actually ships the Python layer. RustyLab's wheels contain several Python modules alongside the compiled library; a wheel missing one breaks `import rustylab`. From the repository root, run:

```bash
python3 - <<'PY'
import pathlib, sys, zipfile

want = {p.relative_to("python").as_posix()
              for p in pathlib.Path("python/rustylab").rglob("*.py")}
bad = False
for whl in sorted(pathlib.Path("dist").glob("*.whl")):
       have = {n for n in zipfile.ZipFile(whl).namelist() if n.endswith(".py")}
       missing = sorted(want - have)
       print(whl.name, "OK" if not missing else f"MISSING {missing}")
       bad |= bool(missing)
sys.exit(1 if bad else 0)
PY
```

> Every wheel must report `OK`. For reference, the 0.2.0 wheels predate the expression layer and report all `rustylab/expr/**` modules missing. **On Windows**, run this from Git Bash - or save the script between the PY markers as *check_wheels.py* and run *python check_wheels.py*.

5. Publish to PyPI using `uv`:

```bash
uv publish dist/* --token <token-code> # Replace <token-code> with RustyLab's PyPI API token
```

> The user account's PyPI API token can be created under **Account Settings** in your PyPI account, and it starts with `pypi`. The token value is only shown **once** at creation time.
