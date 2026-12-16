#!/usr/bin/env python3
"""Check the RustyLab releases on PyPI against the tags in this repository.

RELEASING.md describes the only route a version of RustyLab is supposed to take
to PyPI: a `vX.Y.Z` tag is pushed to Codeberg, wheels are built from that tag,
and the resulting files are uploaded once and never touched again. This script
verifies that PyPI still tells the same story:

1. every version on PyPI has a matching `vX.Y.Z` tag in this repository; and
2. every file recorded in `pypi_baseline.json` is still served by PyPI under
   the same SHA-256.

A version nobody tagged, or a file whose digest moved, means the PyPI project no
longer matches the source of truth - which is what an account hijack or a stolen
upload token looks like from the outside.

Usage:
    python3 security/pypi_integrity.py                    # check; exit 1 on failure
    python3 security/pypi_integrity.py --update-baseline  # record the current files
"""

from __future__ import annotations

import argparse
import json
import pathlib
import re
import subprocess
import sys
import urllib.request

PYPI_URL = "https://pypi.org/pypi/rustylab/json"
BASELINE = pathlib.Path(__file__).resolve().with_name("pypi_baseline.json")
CARGO_TOML = pathlib.Path(__file__).resolve().parent.parent / "Cargo.toml"
USER_AGENT = "rustylab-release-integrity (+https://codeberg.org/esuriddick/rustylab)"
TAG_PATTERN = re.compile(r"^v(\d+\.\d+\.\d+)$")


def pypi_files() -> dict[str, dict]:
    """Every file PyPI currently serves for the project, keyed by filename."""
    request = urllib.request.Request(PYPI_URL, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=60) as response:
        metadata = json.load(response)

    return {
        file["filename"]: {
            "version": version,
            "sha256": file["digests"]["sha256"],
            "upload_time": file["upload_time_iso_8601"],
        }
        for version, files in sorted(metadata["releases"].items())
        for file in sorted(files, key=lambda entry: entry["filename"])
    }


def tagged_versions() -> set[str]:
    """The versions this repository has released, taken from its `vX.Y.Z` tags."""
    tags = subprocess.run(
        ["git", "tag"], capture_output=True, text=True, check=True
    ).stdout.split()
    return {match.group(1) for tag in tags if (match := TAG_PATTERN.match(tag))}


def cargo_version() -> str | None:
    """The version declared in `[package]` of Cargo.toml, the one place it lives."""
    in_package = False
    for line in CARGO_TOML.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if stripped.startswith("["):
            in_package = stripped == "[package]"
        elif in_package and (match := re.match(r'version\s*=\s*"([^"]+)"', stripped)):
            return match.group(1)
    return None


def check() -> int:
    files = pypi_files()
    published = {entry["version"] for entry in files.values()}
    tagged = tagged_versions()
    baseline = (
        json.loads(BASELINE.read_text(encoding="utf-8"))["files"]
        if BASELINE.exists()
        else {}
    )

    failures: list[str] = []
    notes: list[str] = []

    if not tagged:
        failures.append(
            "no vX.Y.Z tags are present - the clone has no tags, so there is "
            "nothing to compare PyPI against"
        )

    untagged = sorted(published - tagged)
    if untagged and tagged:
        failures.append(
            "PyPI serves version(s) that no tag in this repository accounts for: "
            + ", ".join(untagged)
        )

    for filename, recorded in sorted(baseline.items()):
        current = files.get(filename)
        if current is None:
            failures.append(f"{filename}: in the baseline but no longer served by PyPI")
        elif current["sha256"] != recorded["sha256"]:
            failures.append(
                f"{filename}: SHA-256 changed\n"
                f"    baseline {recorded['sha256']}\n"
                f"    PyPI     {current['sha256']}"
            )

    added = sorted(set(files) - set(baseline))
    if added:
        notes.append(
            "file(s) on PyPI that the baseline does not record yet, all covered by "
            "a tag: " + ", ".join(added) + " (refresh it - RELEASING.md, Step 10)"
        )

    unpublished = sorted(tagged - published)
    if unpublished:
        notes.append("tagged but not on PyPI: " + ", ".join(unpublished))

    declared = cargo_version()
    newest = (
        max(tagged, key=lambda version: tuple(int(part) for part in version.split(".")))
        if tagged
        else None
    )
    if declared and newest and declared != newest:
        notes.append(
            f"Cargo.toml declares {declared} but the newest tag is v{newest} - "
            "expected only while a release is in flight"
        )

    for note in notes:
        print(f"note: {note}")
    for failure in failures:
        print(f"FAIL: {failure}")

    if failures:
        return 1

    print(
        f"OK: {len(files)} file(s) across {len(published)} version(s) on PyPI match "
        f"the repository's tags and the recorded digests."
    )
    return 0


def update_baseline() -> int:
    files = pypi_files()
    BASELINE.write_text(
        json.dumps({"project": "rustylab", "files": files}, indent=2, sort_keys=True)
        + "\n",
        encoding="utf-8",
    )
    print(f"Wrote {BASELINE} with {len(files)} file(s). Review the diff and commit it.")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--update-baseline",
        action="store_true",
        help="record the files PyPI currently serves instead of checking them",
    )
    arguments = parser.parse_args()
    return update_baseline() if arguments.update_baseline else check()


if __name__ == "__main__":
    sys.exit(main())
