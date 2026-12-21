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
| `maturin` | 1.16.0          | everyone    | Not installed by hand — pinned in `requirements.txt` and lands in the Development env.    |
| `uv`      | 0.11.12+        | everyone    | `python -m venv` and `pip` work everywhere except `uv publish` in <ins>Step 10</ins>.     |
| `quarto`  | 1.9.37+         | maintainers, and anyone adding an equation | Renders the wiki (<ins>Step 5</ins>) and installs TinyTeX. Contributors never render. |
| TinyTeX   | via `quarto`    | maintainers, and anyone adding an equation | Quarto's own LaTeX distribution, plus `dvisvgm`. Draws the equation images (<ins>Step 1</ins>). See *Setting up TinyTeX* below. |
| `forgejo-runner` | 13.0.0+  | maintainers | Runs the numerical accuracy workflow. See *Continuous Integration*.                   |
| Node.js   | 20.0.0+         | maintainers | Required by `actions/checkout` inside the runner.                                        |

**Setting up TinyTeX:**

`docs/_tools/equations.py` draws the equation images with `latex` and `dvisvgm`, which it looks for on `PATH`. Both come from TinyTeX, Quarto's own small LaTeX distribution, so no separate TeX installation is needed. TinyTeX already carries every LaTeX package the equations use; only `dvisvgm` is added to it.

1. Install TinyTeX through Quarto, letting it add TinyTeX to `PATH`:

```bash
quarto install tinytex --update-path
```

2. Open a new terminal and check that TinyTeX is found. This must print a path:

```bash
command -v tlmgr          # Linux / macOS
```

```powershell
Get-Command tlmgr         # Windows
```

   If it prints nothing - for example because TinyTeX was installed earlier without `--update-path` - add TinyTeX's binary folder to `PATH` yourself, then open a new terminal:

| OS | TinyTeX binary folder |
|----|-----------------------|
| Linux | `~/.TinyTeX/bin/x86_64-linux` (`aarch64-linux` on ARM) |
| macOS | `~/Library/TinyTeX/bin/universal-darwin` |
| Windows | `%APPDATA%\TinyTeX\bin\windows` |

```bash
# Linux (bash)
echo 'export PATH="$HOME/.TinyTeX/bin/x86_64-linux:$PATH"' >> ~/.bashrc

# macOS (zsh)
echo 'export PATH="$HOME/Library/TinyTeX/bin/universal-darwin:$PATH"' >> ~/.zshrc
```

```powershell
# Windows
[Environment]::SetEnvironmentVariable("Path", "$env:APPDATA\TinyTeX\bin\windows;" + [Environment]::GetEnvironmentVariable("Path", "User"), "User")
```

3. Add `dvisvgm` with TinyTeX's package manager, and confirm both tools are found - this must print two paths:

```bash
tlmgr install dvisvgm
command -v latex dvisvgm          # Linux / macOS
```

```powershell
tlmgr install dvisvgm
Get-Command latex, dvisvgm        # Windows
```

> If a future equation needs a LaTeX package TinyTeX lacks, `sync` stops with `latex`'s error naming the missing `.sty` file. Add it with `tlmgr install <package>` and re-run.

**Access Requirements:**

* Maintainer access to the [Codeberg repository](https://codeberg.org/esuriddick/rustylab)
* Maintainer access to the [PyPI project](https://pypi.org/project/rustylab/)
* A GitHub personal access token that can push to the private GitHub repository (see <ins>Step 9</ins>)

## Continuous Integration

The `Numerical Accuracy Testing` workflow (`.forgejo/workflows/num_acc_testing.yml`) does not run on Codeberg's shared runners. It requires a **self-hosted Forgejo runner**, which is a one-time setup per machine. This section covers that setup; the release workflow below assumes it is already done.

### Why a self-hosted runner is required

Codeberg's hosted runners are capped, and the largest tier is the smallest of the three constraints that matter:

| Label             | CPU | RAM | Max job runtime |
|-------------------|-----|-----|-----------------|
| `codeberg-tiny`   | 1   | 2 GB  | 2 min         |
| `codeberg-small`  | 2   | 4 GB  | 5 min         |
| `codeberg-medium` | 4   | 8 GB  | 10 min        |

The workflow builds RustyLab from source with `maturin develop --release  --strip`. Since RustyLab became a Polars plugin, that means compiling roughly 190 crates - the entire `polars` crate graph - and then linking `rustylab` with `lto = "fat"` and `codegen-units = 1`, as declared in `[profile.release]` of `Cargo.toml`. On four cores this takes far longer than ten minutes, so the job is terminated mid-build. The failure is reported not as a timeout but as a container error, which makes it easy to misread as a transient infrastructure fault:

```
Compiling rustylab v0.3.0 (/workspace/esuriddick/rustylab)
⚙️ [runner]: context deadline exceeded ... podman.sock ...
```

Note also that Codeberg counts **filesystem writes against the RAM quota**, with only 2 GB of extra scratch space per container - and a release build of the `polars` graph produces several GB of artifacts. No combination of caching or reduced optimization brings the job inside the limits.

> Re-running a failed job will not help. If the log stops at `Compiling rustylab`, the runner ran out of budget.

### Installing the runner

Forgejo publishes **official binaries for Linux (amd64 and arm64) only**. The container image is the portable route and works on any host with Docker or Podman.

| Host OS | Recommended route |
|---------|-------------------|
| Linux   | Official signed binary |
| macOS   | Container image, or build from source with Go |
| Windows | WSL2 (then follow the Linux route inside it), or the container image |

Official documentation - follow it rather than reproducing commands here, since
they change between releases:

* Overview: <https://forgejo.org/docs/latest/admin/actions/>
* Binary install: <https://forgejo.org/docs/latest/admin/actions/installation/binary/>
* Container install: <https://forgejo.org/docs/latest/admin/actions/installation/docker/>
* Packaging: <https://forgejo.org/docs/latest/admin/actions/installation/packaging/>
* Configuration: <https://forgejo.org/docs/latest/admin/actions/configuration/>
* Codeberg specifics: <https://docs.codeberg.org/ci/actions/>

The container image is `data.forgejo.org/forgejo/runner:13`; verify with:

```bash
docker run --rm data.forgejo.org/forgejo/runner:13 forgejo-runner --version
```

The binary releases are GPG-signed. Verify before use:

```bash
gpg --keyserver hkps://keys.openpgp.org --recv EB114F5E6C0DC2BCDD183550A4B61A2DC5923710
gpg --verify forgejo-runner.asc forgejo-runner
```

> A `WARNING: This key is not certified with a trusted signature` message is expected and is **not** a failure - it means the key has no assigned ownertrust. What matters is the line `Good signature from "Forgejo ..."` and a primary key fingerprint matching the one above.

Whichever route is taken, the machine must also provide **Node.js 20+**, which `actions/checkout` needs, plus the toolchain listed in *Prerequisites* - Rust, Python and `uv`. Distribution packages are often too old for Node; check with `node --version`.

> **Execution model.** The workflow uses a `host` label, meaning steps run directly on the machine with its own toolchain. If the runner is installed as a container - the usual choice on macOS and Windows - "host" means *inside that container*, so either give the container the full toolchain or switch the label to a `docker://` image that has it. The label in `config.yml` and the `runs-on:` value in `num_acc_testing.yml` must always match.

### Registering the runner for this repository only

Register at repository scope so the runner can never pick up jobs from other repositories or organizations.

1. On Codeberg, open the repository's **Settings → Units → Overview** and enable **Actions**. It is disabled by default.

2. Open **Settings → Actions → Runners** and press **Create new Runner**. Copy the registration token.

   > Registering from the *repository's* settings page - not the user or organization settings page - is what scopes the runner to this repository.

3. Register. `register` is deprecated as of runner 13.0.0 but still functional, and it keeps the credential out of `config.yml`:

```bash
forgejo-runner register \
  --no-interactive \
  --instance https://codeberg.org \
  --token <REGISTRATION-TOKEN> \
  --name rustylab-local \
  --config config.yml
```

Expect three warnings, all benign: the `register` deprecation notice, `Runner in user-mode` (the runner is deliberately not root), and `Labels from command will be ignored` (labels come from `config.yml`, see below).

The successor mechanism is a `server.connections` map inside `config.yml`, documented in the configuration link above. Either works; prefer `connections` if a second Forgejo instance is ever added.

4. Restrict the credential file that registration writes, and reset the registration token:

```bash
chmod 600 .runner        # created world-readable
```

> A registration token stays valid for registering **further** runners until it is rotated - it is not consumed by a single use. Treat any token that has appeared in a terminal transcript or screenshot as burned and reset it under **Settings → Actions → Runners**. Already-registered runners keep working, because they authenticate with the separate credential in `.runner`.

### Configuring the runner

Generate the template and edit it - do not hand-write the file, since its schema changes between releases:

```bash
forgejo-runner generate-config > config.yml
```

Change only these keys. Paths below use a placeholder `<RUNNER_HOME>` for the directory holding `config.yml` (for example `~/.local/share/forgejo-runner` on Linux or macOS, `C:\Users\<user>\forgejo-runner` on Windows).

```yaml
runner:
  capacity: 1                      # already the default; a fat-LTO link is memory-hungry
  envs:                            # REPLACE the A_TEST_ENV_NAME_* placeholders
    CARGO_TARGET_DIR: <RUNNER_HOME>/cargo-target
    CARGO_HOME: <RUNNER_HOME>/cargo-home
    UV_CACHE_DIR: <RUNNER_HOME>/uv-cache
    CARGO_TERM_COLOR: always
  timeout: 3h                      # already the default
  fetch_interval: 30s              # raise from 2s
  labels:
    - "rustylab-host:host"         # replaces `labels: []`

host:
  workdir_parent: <RUNNER_HOME>/workspace

cache:
  enabled: true                    # already the default
  dir: <RUNNER_HOME>/cache
```

Why each of these matters:

* **`runner.envs`** is the whole performance story. The job workspace is wiped between runs, so any build artifacts left inside it are recompiled from scratch. Pointing `CARGO_TARGET_DIR` *outside* the workspace turns every run after the first into an incremental build - roughly one minute instead of twenty. A separate `CARGO_HOME` also keeps CI from disturbing the `~/.cargo` used for development.
* **`runner.labels`** must match `runs-on:` in `num_acc_testing.yml`. If this is left as `labels: []`, the runner accepts no jobs at all and every run sits pending forever.
* **`host.workdir_parent`**, *not* `container.workdir_parent`. The `container:` section applies only to `docker://` labels. The `host:` section sits near the bottom of the generated file, past the long `cache:` and `container:` blocks, and its key is present but blank - it is easy to edit the wrong one. Verify with `grep -A4 '^host:' config.yml`.
* **`fetch_interval`** defaults to 2 seconds, i.e. a poll to Codeberg every two seconds for as long as the runner is up. Codeberg asks users to keep CI usage to a minimum, and the runner's own template warns that Codeberg may enforce a floor. A job measured in minutes loses nothing to a 30 seconds pickup delay.

> Neither `config.yml` nor `.runner` belongs in version control. Both live in the runner's own directory, outside the repository.

The runner is started by hand for one job at a time, so nothing stays up between releases. The command is in <ins>Step 8</ins> of the release workflow.

### Maintaining the runner's cargo cache

The persistent `CARGO_TARGET_DIR` grows only when the **dependency graph** changes: every `pyo3-polars` / `polars` / `pyo3` bump orphans the previous versions' artifacts, which are never reclaimed. Ordinary commits reuse the same artifacts and add almost nothing, so there is no reason to clean on a schedule - clean when the pins move, which is <ins>Step 1</ins> of the release workflow.

```bash
rm -rf <RUNNER_HOME>/cargo-target
```

Or equivalently, through cargo:

```bash
CARGO_TARGET_DIR=<RUNNER_HOME>/cargo-target \
  cargo clean --manifest-path /path/to/rustylab/Cargo.toml
```

The next CI run is then a full cold build; every run after it is incremental again. `<RUNNER_HOME>/cargo-home` may be deleted on the same occasion - it holds only downloaded crates and repopulates itself:

```bash
rm -rf <RUNNER_HOME>/cargo-home
```

**Optionally, the same applies to the local development checkout.** The repository's own `target/` accumulates in exactly the same way and is typically far larger, because it also carries debug artifacts:

```bash
cargo clean                  # from the repository root
cargo clean --release        # release artifacts only, keeping debug ones
```

If a size cap is preferred over occasional manual cleaning, `cargo install cargo-sweep` provides `cargo sweep --maxsize 10GiB <project>` and `cargo sweep --time 30 <project>` (drop artifacts unused for 30 days), with `--dry-run` to preview. Note that `cargo-sweep` expects to find a directory literally named `target` beneath the path given, so using it against the runner's cache means naming that directory `<RUNNER_HOME>/cargo/target` and updating `CARGO_TARGET_DIR` to match.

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
| `Cargo.toml` | `pyo3` (with `abi3-py310`) | `0.29.3` |
| `pyproject.toml` | `dependencies` upper bound | `polars>=1.44.2,<1.45.0` |
| `requirements.txt` | `maturin`, `polars`, `polars-runtime-32` | `1.16.0`, `1.44.2`, `1.44.2` |
| `tests/requirements-testing.txt` | `polars`, `polars-runtime-32` | `1.44.2` |
| `benchmarks/requirements-benchmarking.txt` | `polars`, `polars-runtime-32` | `1.44.2` |

Order of operations when bumping:

1. Bump `pyo3-polars` in `Cargo.toml` and let `cargo update` resolve the `polars` and `pyo3` crate versions it requires.
2. Set the `pyproject.toml` `polars` bound to the matching Python `polars` release, keeping the `<1.(N+1).0` upper bound - the plugin ABI is not stable across minor releases.
3. Pin the same `polars` **and** `polars-runtime-32` version in all three requirements files, so the Development, Testing and Benchmarking environments cannot disagree.
4. If the supported Python floor changes, update all of `requires-python`, the `abi3-pyXY` feature in `Cargo.toml`, and the `Programming Language :: Python :: 3.XY` classifiers.
5. If any pin above changed, clear the self-hosted runner's cargo cache - stale artifacts from the previous `polars` graph are never reclaimed otherwise. See *Continuous Integration → Maintaining the runner's cargo cache*.

Finally, bring the equation images up to date. Each equation in a doc comment links to an image in `images/equations/`, named after a hash of the LaTeX in the `// tex:` line above it ([CONTRIBUTING.md § Equations](CONTRIBUTING.md#equations)). From the repository root:

```bash
python docs/_tools/equations.py sync
```

This rewrites links in `src/**` whose `// tex:` line changed, and draws only the images that do not exist yet. Run it **before** the build in <ins>Step 2</ins>: the links are compiled into the extension, so a build made earlier carries the old links into the wheel and the wiki. If it reports a `latex` error, fix the `// tex:` line it names and re-run. Any new `images/equations/*` files are committed with the release in <ins>Step 6</ins>; `tests/test_equations.py` in <ins>Step 3</ins> fails if this step was skipped.

> **Never delete or rename a file in `images/equations/`**, even one nothing links to any more. The docstrings of every release already on PyPI point at these files on `main`. `sync` reports how many are kept only for released versions.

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

3. Generate the fragments, then render. Run `gen.py` first: `quarto render` fails on any page whose fragment does not exist yet. The output is written straight into the `rustylab.wiki` repository:

```bash
cd docs
python _tools/gen.py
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

This is also the right moment to push any updated Wiki files - **after** `main`, never before. The wiki's equation images are served from `main`, so a wiki pushed first shows broken images for any equation new in this release.

### Step 8. Run the numerical accuracy workflow

Pushing to `main` in <ins>Step 7</ins> queues the `Numerical Accuracy Testing` workflow on Codeberg. Because the runner is self-hosted and deliberately not configured to start automatically, the job waits until a runner is started by hand. Queued jobs are never lost - Codeberg holds them until a matching runner appears.

1. Start the runner for exactly one job:

```bash
cd <RUNNER_HOME>
forgejo-runner --config config.yml one-job --wait
```

`--wait` blocks until Codeberg assigns a task, runs that single job, then exits. Logs stream to the terminal. `Ctrl-C` abandons the wait without affecting the queued job.

> Reminder that `<RUNNER_HOME>` refers to the directory holding `config.yml` (for example `~/.local/share/forgejo-runner` on Linux or macOS, `C:\Users\<user>\forgejo-runner` on Windows)

2. Watch the run in the repository's **Actions** tab and confirm it is green.

> **Do not proceed if the workflow fails.** This is the same suite as <ins>Step 3</ins>, but built and run on a clean checkout, so a failure here with a green local run usually means something needed by the build is untracked or gitignored.

3. To keep the runner up across several pushes instead - for example while iterating on a fix - run the daemon and stop it when finished:

```bash
forgejo-runner --config config.yml daemon
```

On Linux this can be wrapped in a **user** systemd unit that is installed but never enabled, so it starts only on `systemctl --user start forgejo-runner` and never at login. Omit the `[Install]` section so it cannot be enabled by accident, and set `Environment=PATH=...` explicitly to include the directories holding `cargo` and `uv` - a systemd user service does not reliably inherit an interactive shell's `PATH`.

> `forgejo-runner exec` runs a workflow locally without involving Codeberg, which is the quickest way to iterate on `num_acc_testing.yml` itself before pushing changes to it.

### Step 9. Mirror to GitHub

The self-hosted runner covers only the platform it runs on. The `main` branch must be mirrored to the private GitHub repository, where GitHub Actions builds wheels for Linux (x86_64 and aarch64), macOS (Apple Silicon and Intel) and Windows (x64), plus the sdist.

The `Build wheels` workflow (`.github/workflows/build-wheels.yml`) starts when a `v*` tag is pushed, not when `main` is. Whichever option below is used, the `vX.Y.Z` tag from <ins>Step 6</ins> must reach GitHub. Pushing `main` alone builds nothing.

Both options authenticate with the same GitHub personal access token. GitHub does not accept the account password for git over HTTPS. Create the token under **GitHub → Settings → Developer settings → Personal access tokens** as a fine-grained token, limited to `esuriddick/rustylab`, with:

| Permission | Access |
|------------|--------|
| Contents   | Read and write |
| Workflows  | Read and write |

> **Workflows** is required because the repository contains `.github/workflows/`. Without it, GitHub rejects any push that creates or changes a workflow file. With a classic token, the equivalent scopes are `repo` and `workflow`.

**Option A: Codeberg push mirror (default)**

1. On Codeberg, open the repository's **Settings → Repository → Mirror settings**.

2. Press the synchronize button (🔄) on the `https://github.com/esuriddick/rustylab.git` push mirror.

3. Wait a minute, then reload the page. **Last update** must show a time. If the sync failed, hovering over that time shows the error.

> **If Last update stays at "Never"**, the sync never ran. This usually means the mirror was created without the token. Forgejo cannot change a push mirror's credentials after it is created, because the edit button only changes the sync interval. Delete the mirror and add it again with `esuriddick` as the username and the token as the password. The same applies when the token expires or is replaced. Tick **Sync when commits are pushed** so later pushes to Codeberg reach GitHub without this step.

**Option B: Push from the local checkout**

If the mirror fails, or Codeberg's queue has not picked it up, push the release to GitHub directly. This pushes the *local* `main` and tag, so run it inside the `rustylab` repository, and first confirm both match Codeberg:

```bash
git fetch origin --tags
git status -sb             # must print "## main...origin/main", with no [ahead]/[behind]
```

Then push:

```bash
git push https://github.com/esuriddick/rustylab.git main vX.Y.Z # Replace X.Y.Z by the actual version
```

When git asks, enter `esuriddick` as the username and paste the token as the password.

> Push only commits that are already on Codeberg. GitHub is a copy. The push mirror force-pushes, so anything pushed only to GitHub is overwritten at the next sync. This option also sends only `main` and the release tag, not every branch and tag the mirror would.

Once the tag reaches GitHub, the `Build wheels` workflow starts automatically. If the tag was already on GitHub, for example from a mirror sync whose build failed, pushing it again does not start a new run. In that case, start the workflow by hand from GitHub's **Actions** tab (**Run workflow**) and select the `vX.Y.Z` tag.

### Step 10. Upload to PyPI

1. Download the compiled artifacts from the Actions tab on GitHub (listed under "Artifacts"), and unzip each of the files.

2. Create a `dist/` folder at the root of the `rustylab` repository — **emptying it first if it still holds the previous release's artifacts**, since the `uv publish` command below publishes everything in it — and place the downloaded files there. `dist/` is gitignored:
```
rustylab/
└── dist/
    ├── rustylab-X.Y.Z-cp310-abi3-win_amd64.whl
    ├── rustylab-X.Y.Z-cp310-abi3-macosx_*_arm64.whl
    ├── rustylab-X.Y.Z-cp310-abi3-macosx_*_x86_64.whl
    ├── rustylab-X.Y.Z-cp310-abi3-manylinux_*_x86_64.*.whl
    ├── rustylab-X.Y.Z-cp310-abi3-manylinux_*_aarch64.*.whl
    └── rustylab-X.Y.Z.tar.gz
```

That is five wheels and one sdist: one `wheels-<runner>` artifact per runner in the matrix of `.github/workflows/build-wheels.yml`, plus `sdist`. Publish only when all six are there. PyPI accepts a wheel added to a release later, but until then users on the missing platform get the sdist and must compile `rustylab` themselves, which needs a Rust toolchain.

Example of how the structure looked like in version 0.3.0, before the Linux aarch64 and macOS x86_64 wheels were added:

```
rustylab/
└── dist/
    ├── rustylab-0.3.0-cp310-abi3-win_amd64.whl
    ├── rustylab-0.3.0-cp310-abi3-macosx_11_0_arm64.whl
    ├── rustylab-0.3.0-cp310-abi3-manylinux_2_17_x86_64.manylinux2014_x86_64.whl
    └── rustylab-0.3.0.tar.gz
```

3. Navigate to the repository root:

```bash
cd (...)/rustylab # Example
```

4. Scan the **downloaded** wheels. The scan compares their Python files with the `vX.Y.Z` tag, and fails on any unexpected file, networking function, program-starting function or web address. It also catches what CI cannot see: a truncated download, or the wrong run's artifacts landing in `dist/`. From the repository root, run:

```bash
python3 security/wheel_scan.py dist/*.whl
```

> All five wheels must report `OK`. **Do not publish a wheel that reports `FAIL`** until every line under it is explained. `missing` or `differs from vX.Y.Z` usually means the file in `dist/` is not the one CI built from the tag — re-download it. Anything else may come from a new dependency, Rust version or Python import: if it is legitimate, extend the matching list at the top of `security/wheel_scan.py` and commit it. **On Windows**, run this from Git Bash. The sdist is not scanned.

5. Publish to PyPI using `uv`:

```bash
read -rs UV_PUBLISH_TOKEN && export UV_PUBLISH_TOKEN   # paste RustyLab's PyPI API token, then Enter; nothing is shown
uv publish dist/*
unset UV_PUBLISH_TOKEN
```

> The user account's PyPI API token can be created under **Account Settings** in your PyPI account, and it starts with `pypi`. The token value is only shown **once** at creation time.

### Step 11. Record the uploaded files

The **Release Integrity** job compares what PyPI serves against the tags in this
repository, and against the SHA-256 of every file recorded in
`security/pypi_baseline.json`. Every file PyPI serves must be recorded there, so
from the moment the upload in <ins>Step 10</ins> finishes, the job fails until
the new files are recorded. That is by design: a file added to PyPI without
being recorded is exactly what a stolen upload token looks like. Record them:

```bash
python3 security/pypi_integrity.py --update-baseline X.Y.Z # Replace X.Y.Z by the actual version
```

The command adds only the files PyPI serves for `X.Y.Z`, and refuses to write
anything if `vX.Y.Z` is not tagged, or if a file that was *already* recorded has
disappeared from PyPI or changed its digest.

> Review the diff anyway - it should add **only** the files you just uploaded,
> one per file in your `dist/` folder, and change nothing else. If it lists a
> file you did not upload, do not commit it: someone else has upload access.

Then commit the refreshed baseline:

```bash
git add security/pypi_baseline.json
git commit -m "docs: recorded the PyPI files for version X.Y.Z"
git push origin main
```

The push also starts the **Wheel Scan** job, which repeats the scan of
<ins>Step 10</ins> on the files PyPI actually serves. Check that it passes.

> PyPI's JSON API can lag a minute or two behind an upload. If a file you have
> just pushed is missing, wait and re-run the command above.
