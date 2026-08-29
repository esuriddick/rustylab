#!/usr/bin/env python3
"""Write the committed stub pages that include the generated fragments.

One page per module and per distribution, flat in `docs/`, so the rendered wiki has no
subfolders - which is what removes step 5.4 from RELEASING.md. Run once, commit the
result; re-run only after adding a page to the manifest.

    python docs/_tools/make_stubs.py            # dry run
    python docs/_tools/make_stubs.py --apply
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import manifest as mf  # noqa: E402

DOCS = Path(__file__).resolve().parents[1]

def stub(page: mf.Page) -> str:
    parts: list[str] = []
    if page.heading:
        parts += [page.heading, ""]
    for section in page.sections:
        if section.heading:
            parts += [section.heading, ""]
        for slug in section.fragments:
            parts += ["{{< include ./_generated/" + slug + ".qmd >}}", ""]
    return "\n".join(parts).rstrip("\n") + "\n"

def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--apply", action="store_true", help="write the files")
    args = parser.parse_args(argv)

    for page in mf.PAGES:
        path = DOCS / f"{page.slug}.qmd"
        text = stub(page)
        status = "same" if path.exists() and path.read_text() == text else "write"
        print(f"{status:6} {path.relative_to(DOCS.parent)}")
        if args.apply and status == "write":
            path.write_text(text, encoding="utf-8")

    if not args.apply:
        print("\nre-run with --apply to write")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
