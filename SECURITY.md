# Security

This page explains what RustyLab's automated checks look for, what they cannot see, and how to verify a release yourself before installing it.

## What the badges mean

The audit badges on the README and the wiki show the result of the **most recent run** on `main`. Crate Audit, Python Dependency Audit and Release Integrity run on every relevant push and **once a day at 05:13 UTC**, so a green badge can be up to about 24 hours old. Wheel Scan runs **once per release**, when the new files are recorded in the baseline, because a published file cannot change without Release Integrity failing.

| Badge | Kind | What it checks | A red badge means |
|-------|------|----------------|-------------------|
| **Crate Audit** | Security | Every Rust crate version pinned in `Cargo.lock` (the exact versions the wheels are built from) is checked against the [OSV](https://osv.dev) database, which includes RustSec. | A crate compiled into RustyLab has a published vulnerability or "unmaintained" advisory that has not been reviewed and accepted. |
| **Python Dependency Audit** | Security | Installs RustyLab's dependencies from `pyproject.toml`, optional extras included, the way `pip install "rustylab[numpy]"` would, then checks every resolved package with [`pip-audit`](https://pypi.org/project/pip-audit/). | A package that installing RustyLab pulls in today has a known vulnerability, or could not be audited at all. |
| **Release Integrity** | Security | Compares what PyPI serves for `rustylab` with this repository: every version on PyPI must have a matching `vX.Y.Z` tag here, and PyPI must serve exactly the files recorded in [`security/pypi_baseline.json`](security/pypi_baseline.json), each under the same SHA-256. | PyPI serves a version nobody tagged, a file nobody recorded, or a recorded file that was removed or replaced. Any of these can mean the PyPI account or upload token was compromised. **Do not install until it is explained.** |
| **Wheel Scan** | Security | Reads every wheel of the newest release on PyPI with [`security/wheel_scan.py`](security/wheel_scan.py). RustyLab is meant to work entirely offline, so a wheel must hold no unexpected file, no Python code that differs from its tag or imports an unexpected module, and no compiled library that names a function for using the network or starting a program, an unexpected system library, or a web address on a host the source code does not cite. The same scan runs before a release is uploaded. | A published wheel holds something it should not. **Do not install until it is explained.** |
| **Numerical Accuracy Testing** | Correctness | Builds RustyLab from a clean checkout of `main` and runs the full test suite against reference values. | A result is wrong or a test broke. This says nothing about tampering. |

A Release Integrity failure can also be benign for a few minutes during a release: the files are uploaded first and recorded in the baseline right after.

### Accepted advisories

Some advisories have no fix available yet, usually because they come in through Polars. These are listed in [`security/osv-scanner.toml`](security/osv-scanner.toml), each with a reason and an expiry date. When the date passes, Crate Audit fails on that advisory again, so it has to be reviewed rather than forgotten.

## What these checks cannot tell you

- **They do not inspect RustyLab's own code for malicious changes.** The audits only match dependency versions against *published* advisories. A newly compromised dependency with no advisory yet passes.
- **They do not prove a wheel was built from its tag.** Wheels are built by CI and uploaded by a maintainer. Release Integrity checks that published files are never altered or added to afterwards, not what went into them. Wheel Scan compares only the Python files with the tag, not the compiled library.
- **They do not prove a wheel is harmless.** Wheel Scan reads wheels without running them, so code that deliberately hides what it does can get past it. It also does not cover Polars, which can use the network, for example when given a web address to read from.
- **Your own install may resolve differently.** The Python audit runs on Linux with the newest versions allowed on the day it runs. A different platform, Python version or existing environment can end up with other versions.

## Verifying a release yourself

Every file published to PyPI is recorded, with its SHA-256, in [`security/pypi_baseline.json`](security/pypi_baseline.json) in this repository. To check a wheel before installing it, download it without installing:

```bash
pip download "rustylab==X.Y.Z" --no-deps --only-binary=:all: -d rustylab-check
```

Then compute its digest:

```bash
sha256sum rustylab-check/*.whl                                  # Linux
shasum -a 256 rustylab-check/*.whl                              # macOS
Get-FileHash rustylab-check\*.whl -Algorithm SHA256             # Windows (PowerShell)
```

Find the file's name in `pypi_baseline.json` and compare the digest. If it does not match, or the file name is not listed, do not install it and report it (see below). If it matches, install that exact file, so that nothing is downloaded again in between:

```bash
pip install rustylab-check/rustylab-X.Y.Z-*.whl
```

To pin the digest in a project, use a lock file with hashes for every package, for example from `uv pip compile --generate-hashes` or `pip-compile --generate-hashes`, and install it with `pip install --require-hashes`. In that mode pip demands a hash for *every* package, so a single `rustylab==X.Y.Z --hash=...` line on its own is not enough.

## Reporting a security concern

If you think you have found a vulnerability in RustyLab, a tampered release, or anything else on this page that looks wrong, email [as10936463@sapo.pt](mailto:as10936463@sapo.pt).

Please do **not** open a public issue for it, so that it can be looked into before the details are public. Where you can, include:

- the RustyLab version, and the file name and SHA-256 of any wheel involved;
- your platform and Python version;
- what you saw, and the steps or code to reproduce it;
- for a failing badge, a link to the workflow run.

Reports about a dependency are welcome too, but please also report those to the dependency's own maintainers, since the fix usually has to come from them.
