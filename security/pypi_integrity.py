#!/usr/bin/env python3
"""Check the RustyLab releases on PyPI against the tags in this repository.

RELEASING.md describes the only route a version of RustyLab is supposed to take
to PyPI: a `vX.Y.Z` tag is pushed to Codeberg, wheels are built from that tag,
and the resulting files are uploaded once and never touched again. This script
verifies that PyPI still tells the same story:

1. every version on PyPI has a matching `vX.Y.Z` tag in this repository;
2. every file recorded in `pypi_baseline.json` is still served by PyPI under
   the same SHA-256; and
3. PyPI serves no file that `pypi_baseline.json` does not record.

A version nobody tagged, a file whose digest moved, or a file nobody recorded
means the PyPI project no longer matches the source of truth - which is what an
account hijack or a stolen upload token looks like from the outside. The third
rule matters because PyPI accepts new files for a release that already exists,
and pip prefers some of them (a wheel with a build tag, or a newer platform tag)
over the files uploaded at release time.

Right after a release is uploaded, rule 3 fails until its files are recorded
(RELEASING.md, Step 11).

Usage:
    python3 security/pypi_integrity.py                          # check; exit 1 on failure
    python3 security/pypi_integrity.py --update-baseline X.Y.Z  # record X.Y.Z's files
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


def load_baseline() -> dict[str, dict]:
    """The files recorded at release time, keyed by filename."""
    if not BASELINE.exists():
        return {}
    return json.loads(BASELINE.read_text(encoding="utf-8"))["files"]


def recorded_file_problems(files: dict[str, dict], baseline: dict[str, dict]) -> list[str]:
    """Recorded files that PyPI no longer serves, or serves under another digest."""
    problems: list[str] = []
    for filename, recorded in sorted(baseline.items()):
        current = files.get(filename)
        if current is None:
            problems.append(f"{filename}: in the baseline but no longer served by PyPI")
        elif current["sha256"] != recorded["sha256"]:
            problems.append(
                f"{filename}: SHA-256 changed\n"
                f"    baseline {recorded['sha256']}\n"
                f"    PyPI     {current['sha256']}"
            )
    return problems


def check() -> int:
    files = pypi_files()
    published = {entry["version"] for entry in files.values()}
    tagged = tagged_versions()
    baseline = load_baseline()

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

    failures.extend(recorded_file_problems(files, baseline))

    # A failure, not a note: PyPI accepts new files for an existing release, and
    # pip may prefer them over the ones uploaded at release time.
    unrecorded = sorted(set(files) - set(baseline))
    if unrecorded:
        failures.append(
            "PyPI serves file(s) that the baseline does not record: "
            + ", ".join(unrecorded)
            + " - right after a release, record them with --update-baseline X.Y.Z "
            "(RELEASING.md, Step 11); otherwise someone else uploaded them"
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
        f"the repository's tags and the recorded digests, with none unrecorded."
    )
    return 0


def update_baseline(version: str) -> int:
    """Record the files PyPI serves for `version`, and change nothing else.

    Refuses to write if `version` is not tagged, if PyPI serves no unrecorded
    file for it, or if any file already recorded has gone missing or changed:
    those are what the baseline exists to catch, so they must never be
    overwritten by a routine refresh.
    """
    files = pypi_files()
    baseline = load_baseline()

    problems = recorded_file_problems(files, baseline)
    if version not in tagged_versions():
        problems.append(f"there is no v{version} tag in this repository")

    new = {
        filename: entry
        for filename, entry in files.items()
        if filename not in baseline and entry["version"] == version
    }
    if not new:
        problems.append(
            f"PyPI serves no unrecorded file for version {version} - if you have just "
            "uploaded it, PyPI's JSON API may lag a minute or two; wait and re-run"
        )

    if problems:
        for problem in problems:
            print(f"FAIL: {problem}")
        print(f"Left {BASELINE} unchanged.")
        return 1

    baseline.update(new)
    BASELINE.write_text(
        json.dumps({"project": "rustylab", "files": baseline}, indent=2, sort_keys=True)
        + "\n",
        encoding="utf-8",
    )
    for filename in sorted(new):
        print(f"recorded: {filename}  {new[filename]['sha256']}")

    others = sorted(set(files) - set(baseline))
    if others:
        print(
            "note: still unrecorded, from other versions, so the check keeps failing "
            "on them: " + ", ".join(others)
        )

    print(
        f"Wrote {BASELINE} with {len(new)} new file(s). Check that they are exactly "
        "the files you uploaded, then commit it."
    )
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--update-baseline",
        metavar="X.Y.Z",
        help="record the files PyPI serves for this tagged version instead of checking",
    )
    arguments = parser.parse_args()
    if arguments.update_baseline:
        return update_baseline(arguments.update_baseline)
    return check()


if __name__ == "__main__":
    sys.exit(main())
