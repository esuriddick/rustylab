# Releasing a New Version of RustyLab

This guide outlines the steps required to publish a new version of **RustyLab** to PyPI. Follow each step in order to ensure a smooth and reproducible release.

## Prerequisites

**Tools Requirements:**

| Tool       | Minimum Version | Notes                                  |
|------------|-----------------|----------------------------------------|
| `git`      | 2.43.0+         | Configured with your credentials.      |
| `uv`       | 0.11.12+        | Python package manager.                |
| `quarto`   | 1.9.37+         | For documentation rendering.           |
| Python     | 3.12+           | Required for development and testing.  |

**Access Requirements:**

* Maintainer access to the [Codeberg repository](https://codeberg.org/esuriddick/rustylab)
* Maintainer access to the [PyPI project](https://pypi.org/project/rustylab/)

## Release Workflow

### Step 1. Update Version and Dependencies

1. Review and update dependencies in `Cargo.toml` to their latest compatible versions.

* Bump the package version following [Semantic Versioning (SemVer)](https://semver.org/):

```toml
[package]
name = "rustylab"
version = "X.Y.Z"
(...)
```

### 2. Run Tests

All tests **must** pass locally before proceeding.

1. Clone the repository:

```bash
git clone https://codeberg.org/esuriddick/rustylab.git
cd rustylab
```

2. Set up the testing virtual environment:

```bash
cd tests
uv venv
uv pip install -r requirements-testing.txt
```

3. Activate the virtual environment:

```bash
# Linux / macOS
source .venv/bin/activate

# Windows
.\.venv\Scripts\activate
```

4. Run the test suite:

```bash
pytest
```

> **Do not proceed if any tests fail.**

### 3. Benchmarking

All benchmarks must be re-run and verified before releasing.

1. Clone the repository if not already done in <ins>Step 2</ins>:

```bash
git clone https://codeberg.org/esuriddick/rustylab.git
cd rustylab
```

2. Set up the benchmarking virtual environment in the folder `benchmarks`:

```bash
cd benchmarks
uv venv
uv pip install -r requirements-benchmarking.txt
```

3. Activate the virtual environment:

```bash
# Linux / macOS
source .venv/bin/activate

# Windows
.\.venv\Scripts\activate
```

4. Open each `bench_*.ipynb` notebook, clear all outputs, restart the kernel, and re-run it **3 times**.

5. Convert all benchmark notebooks to Markdown:

```bash
jupyter nbconvert --to markdown *.ipynb
```

> **Linux shortcut:** Run `export_notebooks.sh` to perform the conversion automatically.

### 4. Wiki

1. Clone the wiki repository into the same parent directory as `rustylab`:

```bash
git clone https://codeberg.org/esuriddick/rustylab.wiki.git
```

2. Navigate to the `docs` folder inside the `rustylab` repository:

```bash
cd  (...)/rustylab/docs # Example
```

3. Render the `*.qmd` files to Markdown. The output files will be placed automatically in the `rustylab.wiki` repository:

```bash
quarto render
```

4. Move the `*.md` files outside the subfolders, and make sure that no hyperlink considers the existence of a subfolder. Subfolders are not supported in the Wiki page of Codeberg.

> **Linux shortcut:** Run `flatten_output.sh` to automatically move the `*.md` files outside the subfolders.

### 5. Create a tag for the release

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

4. Stage all changes:

```bash
git add .
```

5. Commit the release:

```bash
git commit -m "Release version X.Y.Z" # Replace X.Y.Z by the actual version
```

6. Create a version tag:

```bash
git tag vX.Y.Z # Replace X.Y.Z by the actual version
```

7. Push the branch and tag:

```bash
git push origin <branch-name> --tags # Replace <branch-name> with the branch's name
```

### 6. Merge into `main`

Merge the release branch into `main` via Codeberg UI, or `git` (inside `rustylab` repository):

```bash
git checkout main # Change to the main branch
git merge <branch-name> # Replace <branch-name> with the to be merged branch's name
git push origin main
```

This is also the right moment to push any updated Wiki files.

### 7. Mirror to GitHub

Codeberg CI only supports Linux. The `main` branch must be mirrored to the private GitHub repository, where Windows, macOS, and Linux builds are compiled via GitHub Actions.

1. Go to the repository's settings on Codeberg.

2. Press "Synchronize now" to trigger the mirror.

Once mirrored, the GitHub Actions workflow will start automatically.

### 8. Upload to PyPI

1. Download the compiled artifacts from the Actions tab on GitHub (listed under "Artifacts").

2. Create a `dist/` temporary folder in the `rustylab` repository and place the downloaded files there:
```
rustylab/
└── dist/
    ├── rustylab-X.Y.Z-cp310-abi3-win_*.whl
    ├── rustylab-X.Y.Z-cp310-abi3-macosx_*.whl
    └── rustylab-X.Y.Z-cp310-abi3-manylinux_*.whl
```
3. Navigate to the repository root:

```bash
cd (...)/rustylab # Example
```

4. Publish to PyPI using `uv`:

```bash
uv publish dist/* --token <token-code> # Replace <token-code> with rustylab's PyPI API token
```

> The user account's PyPI API token can be created under **Account Settings** in your PyPI account, and it starts with `pypi`. The token value is only shown **once** at creation time.
