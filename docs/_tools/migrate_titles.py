#!/usr/bin/env python3
"""One-time: move each wiki display title into the Rust doc comment heading.

`docs/stats/cauchy.qmd` says `#### Probability Density Function [pdf(x, loc = 0, ...)]`
while `src/stats/cauchy.rs` says only `/// # pdf`. This lifts the title out of the
committed `.qmd` and rewrites the heading to `/// # Probability Density Function [pdf]`,
after which the generator needs no title table at all.

Titles are matched per source file - the badge `href` above each heading names the Rust
file - so a name that means different things in two modules cannot be crossed over.

    python docs/_tools/migrate_titles.py            # dry run
    python docs/_tools/migrate_titles.py --apply
"""

from __future__ import annotations

import argparse
import re
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DOCS = ROOT / "docs"

_BADGE_SRC = re.compile(r'href="[^"]*/src/branch/\w+/(?P<src>src/[^"]+\.rs)"')
_QMD_HEADING = re.compile(r"^#{2,4}\s+(?P<title>[^\[]+?)\s+\[(?P<name>\w+)\s*[\(\[]")

def titles_by_source() -> dict[str, dict[str, str]]:
    """{'src/stats/cauchy.rs': {'pdf': 'Probability Density Function', ...}}

    Two badge layouts exist. The distribution pages put one badge above every heading in
    the file; the module pages put a badge directly under each heading. Look ahead first,
    so a per-heading badge wins, and fall back to the last badge seen for the file-level
    layout.
    """
    found: dict[str, dict[str, str]] = defaultdict(dict)
    for qmd in sorted(DOCS.rglob("*.qmd")):
        if any(part.startswith("_") for part in qmd.relative_to(DOCS).parts):
            continue
        lines = qmd.read_text(encoding="utf-8").splitlines()
        last: str | None = None
        for index, line in enumerate(lines):
            badge = _BADGE_SRC.search(line)
            if badge:
                last = badge["src"]
                continue
            heading = _QMD_HEADING.match(line)
            if heading is None:
                continue
            ahead = next(
                (_BADGE_SRC.search(l)["src"] for l in lines[index + 1:index + 4]
                 if _BADGE_SRC.search(l)),
                None,
            )
            src = ahead or last
            if src:
                found[src][heading["name"]] = heading["title"].strip()
    return dict(found)

def rewrite(path: Path, titles: dict[str, str]) -> tuple[str, list[str]]:
    lines = path.read_text(encoding="utf-8").splitlines(keepends=True)
    notes: list[str] = []
    for index, line in enumerate(lines):
        match = re.match(r"^(?P<indent>\s*)///\s+#\s+(?P<name>\w+)\s*$", line)
        if not match:
            continue
        name = match["name"]
        title = titles.get(name)
        if title is None:
            notes.append(f"  no wiki title for '{name}' - left as is")
            continue
        lines[index] = f"{match['indent']}/// # {title} [{name}]\n"
        notes.append(f"  # {name} -> # {title} [{name}]")
    return "".join(lines), notes

def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--apply", action="store_true", help="write the changes")
    args = parser.parse_args(argv)

    total = 0
    for src, titles in sorted(titles_by_source().items()):
        path = ROOT / src
        if not path.exists():
            print(f"{src}: missing")
            continue
        new, notes = rewrite(path, titles)
        if not notes:
            continue
        print(src)
        for note in notes:
            print(note)
        total += len(notes)
        if args.apply:
            path.write_text(new, encoding="utf-8")

    print(f"\n{total} heading(s) {'rewritten' if args.apply else 'to rewrite'}")
    if not args.apply:
        print("re-run with --apply to write, then rebuild with `maturin develop`")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
