#!/usr/bin/env python3
"""One-time: put `@doc_from(...)` on every Polars expression wrapper.

The eager twin of `rustylab.expr.stats.cauchy.pdf` is `rustylab.stats.cauchy.pdf` - the
same dotted path with `expr.` removed. Private wrapper modules (`_ttest_1samp`) hold a
function whose eager twin sits on the parent package, so an unresolvable target falls
back to that before giving up.

    python docs/_tools/decorate_expr.py            # dry run
    python docs/_tools/decorate_expr.py --apply
"""

from __future__ import annotations

import argparse
import importlib
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
EXPR = ROOT / "python" / "rustylab" / "expr"

_DEF = re.compile(r"^def (?P<name>\w+)\(", re.M)

def eager_target(module: str, func: str) -> str | None:
    """`rustylab.expr.stats.cauchy` + `pdf` -> `rustylab.stats.cauchy.pdf`."""
    base = module.replace("rustylab.expr", "rustylab", 1)
    for candidate in (f"{base}.{func}", f"{base.rsplit('.', 1)[0]}.{func}"):
        head, _, attr = candidate.rpartition(".")
        try:
            if hasattr(importlib.import_module(head), attr):
                return candidate
        except ImportError:
            continue
    return None

def module_name(path: Path) -> str:
    rel = path.relative_to(ROOT / "python").with_suffix("")
    return ".".join(rel.parts)

def decorate(path: Path) -> tuple[str, list[str]]:
    text = path.read_text(encoding="utf-8")
    module = module_name(path)
    notes: list[str] = []
    out: list[str] = []
    lines = text.splitlines(keepends=True)

    for index, line in enumerate(lines):
        match = _DEF.match(line)
        if match and not match["name"].startswith("_"):
            already = index > 0 and lines[index - 1].lstrip().startswith("@doc_from")
            target = eager_target(module, match["name"])
            if target and not already:
                out.append(f'@doc_from("{target}")\n')
                notes.append(f"  {match['name']} -> {target}")
            elif not target:
                notes.append(f"  {match['name']}: no eager twin, skipped")
        out.append(line)

    new = "".join(out)
    if notes and "doc_from" not in text.split("def ", 1)[0]:
        anchor = "from pathlib import Path\n"
        import_line = ("from ._doc import doc_from\n" if path.parent == EXPR
                       else "from ._common import doc_from\n")
        new = (new.replace(anchor, anchor + import_line, 1) if anchor in new
               else import_line + new)
        notes.append("  + import doc_from")
    return new, notes

def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--apply", action="store_true", help="write the changes")
    args = parser.parse_args(argv)

    sys.path.insert(0, str(ROOT / "python"))
    total = 0
    for path in sorted(EXPR.rglob("*.py")):
        if path.name in {"__init__.py", "_common.py", "_doc.py"}:
            continue
        new, notes = decorate(path)
        if not notes:
            continue
        print(path.relative_to(ROOT))
        for note in notes:
            print(note)
        total += len([n for n in notes if "->" in n])
        if args.apply:
            path.write_text(new, encoding="utf-8")

    print(f"\n{total} wrapper(s) {'decorated' if args.apply else 'to decorate'}")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
