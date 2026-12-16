# Releasing a New Version of RustyLab

This guide outlines the steps required to publish a new version of **RustyLab** to PyPI. Follow each step in order to ensure a smooth and reproducible release.

## Prerequisites

**Tools Requirements:**

This is the full tool table for the project; [CONTRIBUTING.md](CONTRIBUTING.md#what-you-need-installed) points here rather than repeating it.

| Tool      | Minimum Version | Needed by   | Notes                                                                                  |
|-----------|-----------------|-------------|----------------------------------------------------------------------------------------|
| `git`     | 2.43.0+         | everyone    | Configured with your credentials.                                                        |
| Rust      | 1.92.0+         | everyone    | `rustup default stable`; builds the compiled core.                                       |
| Python    | 3.12+           | everyone    | For development. Wheels target 3.10+ (`abi3-py310`).                                     |
| `maturin` | 1.14.1          | everyone    | Not installed by hand — pinned in `requirements.txt` and lands in the Development env.    |
| `uv`      | 0.11.12+        | everyone    | `python -m venv` and `pip` work everywhere except `uv publish` in <ins>Step 9</ins>.      |
| `quarto`  | 1.9.37+         | maintainers | Renders the wiki (<ins>Step 5</ins>). Contributors never render.                          |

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
3. Pin the same `polars` **and** `polars-runtime-32` version in all three requirements files, so the Development, Testing and Benchmarking environments cannot disagree.
4. If the supported Python floor changes, update all of `requires-python`, the `abi3-pyXY` feature in `Cargo.toml`, and the `Programming Language :: Python :: 3.XY` classifiers.

### Step 2. Prepare the Testing Environment

RustyLab is a hybrid package: a compiled core plus the Python expression layer under `python/rustylab/`. `maturin develop --release --strip` compiles the core into the working tree at `python/rustylab/rustylab.abi3.so` and installs the package as editable, so `python/rustylab/` always holds both halves of the build being released.

> **Always build with `--release --strip` here, never `--profile proto`.** The faster prototyping profile described in [CONTRIBUTING.md § Faster builds while prototyping](CONTRIBUTING.md#faster-builds-while-prototyping) writes to the same `rustylab.abi3.so`. If your last build was a prototype one, the rebuild in step 2 below is what replaces it, so do not skip it. Published wheels are unaffected either way: CI builds them with `--release`.

Only the Development environment has `maturin`. The Testing and Benchmarking environments get a plain copy of that directory, so they must be refreshed by hand after every rebuild — which is what the `diff -r` check below verifies.

1. If the Testing environment does not exist yet, create it as described in [CONTRIBUTING.md § Getting set up](CONTRIBUTING.md#getting-set-up):

```bash
uv venv tests/.venv
uv pip install --python tests/.venv -r tests/requirements-testing.txt
```

2. Build in the Development environment — it is the only one with `maturin` — then replace the copy of the package inside the Testing environment. Remove the old copy first, so a stale `rustylab.abi3.so` cannot survive:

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

3. Confirm the copy matches the working tree. With the Testing environment active, this must print nothing:

```bash
diff -r --exclude=__pycache__ python/rustylab "$(python -c 'import pathlib, rustylab; print(pathlib.Path(rustylab.__file__).parent)')"
```

> **Any difference means the copy is stale.** Re-run step 2 — rebuilding alone does not update the Testing environment.

### Step 3. Run Tests

All tests **must** pass before proceeding. The suite covers both surfaces of the package: the eager functions and the `rustylab.expr` Polars expressions, the latter compared across the `in-memory` and `streaming` engines.

1. With the Testing environment from <ins>Step 2</ins> active, run:

```bash
pytest
```

> **Do not proceed if any tests fail.** In particular, `tests/test_plugin_symbols.py` failing means the Python layer references a plugin function the compiled library does not export - a mismatch that would otherwise surface only when a user collects a query.

### Step 4. Benchmarking

All benchmarks must be re-run and verified before releasing.

1. If the Benchmarking environment does not exist yet, create it as described in [CONTRIBUTING.md § Getting set up](CONTRIBUTING.md#getting-set-up):

```bash
uv venv benchmarks/.venv
uv pip install --python benchmarks/.venv -r benchmarks/requirements-benchmarking.txt
```

2. Build in the Development environment and copy the result across — benchmark numbers are only comparable if they come from the version being released:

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

3. Confirm the copy matches the working tree. With the Benchmarking environment active, this must print nothing:

```bash
diff -r --exclude=__pycache__ python/rustylab "$(python -c 'import pathlib, rustylab; print(pathlib.Path(rustylab.__file__).parent)')"
```

> **Any difference means the copy is stale.** Re-run step 2 — rebuilding alone does not update the Benchmarking environment.

4. Open each `bench_*.ipynb` notebook, clear all outputs, restart the kernel, and re-run it **3 times**.

5. Convert all benchmark notebooks to Markdown:

```bash
cd benchmarks
jupyter nbconvert --to markdown *.ipynb
```

> **Linux shortcut:** Run `export_notebooks.sh` to perform the conversion automatically.

### Step 5. Wiki

1. Clone the wiki repository into the same parent directory as `rustylab`:

```bash
git clone https://codeberg.org/esuriddick/rustylab.wiki.git
```

2. Navigate to the root of the `rustylab` repository and activate the **Development** environment. The wiki is generated from the doc comments compiled into the installed extension, so it must be the current build - not the Benchmarking environment left active by Step 4:

```bash
# Linux / macOS
cd (...)/rustylab # Example
source .venv/bin/activate
maturin develop --release --strip
```

```powershell
# Windows
cd (...)/rustylab # Example
.\.venv\Scripts\activate
maturin develop --release --strip
```

> Confirm every stub page is committed: `python docs/_tools/make_stubs.py` must print `same` for every page. A `write` means a module or distribution reached `main` without its stub — see [CONTRIBUTING.md § Writing the documentation](CONTRIBUTING.md#writing-the-documentation), and commit the stub before continuing.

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

2. Create a `dist/` folder at the root of the `rustylab` repository — **emptying it first if it still holds the previous release's artifacts**, since the `uv publish` command below publishes everything in it — and place the downloaded files there. `dist/` is gitignored:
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

4. Re-verify the **downloaded** artifacts. CI already ran this exact check on every wheel it built, alongside a smoke test that imports `rustylab` and collects a plugin expression under both engines, and a check that the sdist carries both halves of the package. Running it again here catches what CI cannot see: a truncated download, or the wrong run's artifacts landing in `dist/`. From the repository root, run:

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

> Every wheel must report `OK`. A `MISSING` here, when CI reported the same wheels green, means the file in `dist/` is not the file CI built — re-download it. **On Windows**, run this from Git Bash - or save the script between the PY markers as *check_wheels.py* and run *python check_wheels.py*.

5. Publish to PyPI using `uv`:

```bash
uv publish dist/* --token <token-code> # Replace <token-code> with RustyLab's PyPI API token
```

> The user account's PyPI API token can be created under **Account Settings** in your PyPI account, and it starts with `pypi`. The token value is only shown **once** at creation time.

### Step 10. Record the uploaded files

The **Release Integrity** job compares what PyPI serves against the tags in this
repository, and against the SHA-256 of every file recorded in
`security/pypi_baseline.json`. Once the upload in Step 9 has finished, teach it
about the new files:

```bash
python3 security/pypi_integrity.py --update-baseline
```

> Review the diff - it should add **only** the files you just uploaded and change
> nothing else. A digest that changes for a file that was *already* published is
> exactly the event this baseline exists to catch, so never commit such a change
> without knowing why it happened.

Then commit the refreshed baseline:

```bash
git add security/pypi_baseline.json
git commit -m "docs: recorded the PyPI files for version X.Y.Z"
git push origin main
```

> PyPI's JSON API can lag a minute or two behind an upload. If a file you have
> just pushed is missing, wait and re-run the command above.
