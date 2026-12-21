#!/usr/bin/env python3
r"""Self-hosted, content-addressed equation images for the `///` doc comments.

The LaTeX lives in the Rust source, in a plain `// tex:` comment directly above the image
line. Plain `//` comments are not doc comments, so they never reach `__doc__`, the wiki or
an IDE tooltip:

    /// The function `erf(x)` is defined as:
    ///
    // tex: \text{erf}(x)=\frac{2}{\sqrt{\pi}}\int_{0}^{x}e^{-t^2}\,dt
    /// ![erf(x)](https://codeberg.org/esuriddick/rustylab/raw/branch/main/images/equations/<hash>.svg)

A long equation may span several consecutive `// tex:` lines; they are joined with spaces.
<hash> is the first 16 hex digits of SHA-256 over the whitespace-normalized LaTeX, so the
same equation anywhere in the crate maps to one `.tex`/`.svg` pair in `images/equations/`,
rendered once. Editing an equation yields a new hash and a new file.

Never delete or rename a file in `images/equations/`: the docstrings of released wheels
point at them on `main` for as long as those wheels are installed somewhere.

Usage, from the repository root
-------------------------------
    python docs/_tools/equations.py sync              # fix links to match `// tex:`, render missing images
    python docs/_tools/equations.py sync --rerender   # also redraw every existing image (after a TEMPLATE change)
    python docs/_tools/equations.py check             # read-only, exit 1 on any problem (also run by pytest)
    python docs/_tools/equations.py migrate           # one-off: codecogs URLs -> `// tex:` lines, then sync

`sync` and `migrate` need `latex` and `dvisvgm` on PATH: Quarto's TinyTeX plus
`tlmgr install dvisvgm`, as set up in RELEASING.md § Prerequisites. `check` needs nothing
beyond Python.
"""

from __future__ import annotations

import argparse
import hashlib
import re
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Iterator
from pathlib import Path
from urllib.parse import unquote

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
EQ = ROOT / "images" / "equations"
BASE = "https://codeberg.org/esuriddick/rustylab/raw/branch/main/images/equations/"

# The whole line is the image; codecogs URLs may hold unencoded parentheses, so match to the last ')'.
CODECOGS = re.compile(
    r"^(?P<indent>[ \t]*)///\s*!\[[^\]]*\]\(https://latex\.codecogs\.com/svg\.image\?(?P<q>.*)\)\s*$"
)
TEX = re.compile(r"^[ \t]*// tex:[ \t]?(?P<tex>.*?)\s*$")
IMG = re.compile(r"^(?P<head>[ \t]*///\s*!\[[^\]]*\]\()(?P<url>.*)\)\s*$")

TEMPLATE = r"""\documentclass[border=4pt,12pt]{standalone}
\usepackage{amsmath,amssymb}
\begin{document}
$\displaystyle %s$
\end{document}
"""


def read(path: Path) -> str:
    # utf-8: doc comments hold "—", "μ", ... and Windows would otherwise decode them as cp1252.
    # newline="": keep the file's own line endings, so a CRLF checkout is not rewritten as LF.
    with open(path, encoding="utf-8", newline="") as f:
        return f.read()


def write(path: Path, text: str) -> None:
    with open(path, "w", encoding="utf-8", newline="") as f:
        f.write(text)


def eol(line: str) -> str:
    return line[len(line.rstrip("\r\n")):]


def normalize(tex: str) -> str:
    """Collapse whitespace runs: TeX ignores them in math mode, so the hash should too."""
    return " ".join(tex.split())


def key(tex: str) -> str:
    return hashlib.sha256(normalize(tex).encode()).hexdigest()[:16]


def rust_files() -> list[Path]:
    return sorted(SRC.rglob("*.rs"))


def blocks(lines: list[str], where: str) -> Iterator[tuple[int, str]]:
    """Yield (index of the image line, LaTeX) for each run of `// tex:` lines and its image."""
    i = 0
    while i < len(lines):
        parts: list[str] = []
        while i < len(lines) and (m := TEX.match(lines[i])):
            parts.append(m["tex"])
            i += 1
        if not parts:
            i += 1
            continue
        if i >= len(lines) or not IMG.match(lines[i]):
            raise ValueError(f"{where}:{i}: `// tex:` is not directly followed by a `/// ![...](...)` line")
        yield i, normalize(" ".join(parts))


def decode_codecogs(query: str) -> str:
    """codecogs query -> LaTeX: percent-encoding plus its two entities. A raw '+' stays '+'."""
    tex = unquote(query)
    while unquote(tex) != tex:  # some links were percent-encoded twice
        tex = unquote(tex)
    tex = normalize(tex.replace("&space;", " ").replace("&plus;", "+"))
    # TEMPLATE supplies math mode, so drop a `$...$` wrapper written into the URL.
    if len(tex) > 1 and tex[0] == tex[-1] == "$":
        tex = tex[1:-1].strip()
    return tex


def migrate_text(text: str) -> str:
    """Insert a `// tex:` line above every codecogs image line; `relink_text` fixes the link."""
    out: list[str] = []
    for line in text.splitlines(keepends=True):
        if m := CODECOGS.match(line):
            end = eol(line) or "\n"
            out.append(f"{m['indent']}// tex: {decode_codecogs(m['q'])}{end}")
        out.append(line)
    return "".join(out)


def relink_text(text: str, where: str = "<text>") -> tuple[str, dict[str, str]]:
    """Point every image under a `// tex:` block at its hash. Returns (text, {hash: LaTeX})."""
    lines = text.splitlines(keepends=True)
    used: dict[str, str] = {}
    for i, tex in blocks(lines, where):
        h = key(tex)
        used[h] = tex
        lines[i] = f"{IMG.match(lines[i])['head']}{BASE}{h}.svg){eol(lines[i])}"
    return "".join(lines), used


def render(h: str, tex: str) -> None:
    with tempfile.TemporaryDirectory() as tmp:
        write(Path(tmp) / "eq.tex", TEMPLATE % tex)
        for cmd in (
            ["latex", "-interaction=nonstopmode", "-halt-on-error", "eq.tex"],
            ["dvisvgm", "--no-fonts", "--exact-bbox", "--zoom=1.4", "eq.dvi", "-o", "eq.svg"],
        ):
            run = subprocess.run(cmd, cwd=tmp, capture_output=True, text=True)
            if run.returncode:
                sys.exit(f"{cmd[0]} failed on {h}:\n  {tex}\n\n{run.stdout[-2000:]}{run.stderr[-2000:]}")
        svg = read(Path(tmp) / "eq.svg")
    # White background: a rect covering the viewBox, inserted as the first child, so the
    # equation stays readable on dark themes.
    x, y, w, hh = re.search(r'viewBox=["\']([^"\']+)', svg).group(1).split()
    rect = f'<rect x="{x}" y="{y}" width="{w}" height="{hh}" fill="#fff"/>'
    svg = re.sub(r"(<svg\b[^>]*>)", lambda m: m.group(1) + rect, svg, count=1)
    write(EQ / f"{h}.svg", svg)


def migrate() -> None:
    for rs in rust_files():
        text = read(rs)
        new = migrate_text(text)
        if new != text:
            write(rs, new)


def sync(rerender: bool) -> None:
    EQ.mkdir(parents=True, exist_ok=True)
    used: dict[str, str] = {}
    for rs in rust_files():
        text = read(rs)
        new, found = relink_text(text, str(rs.relative_to(ROOT)))
        used |= found
        if new != text:
            write(rs, new)
            print("relinked", rs.relative_to(ROOT))
    for h, tex in used.items():
        if not (EQ / f"{h}.tex").exists():
            write(EQ / f"{h}.tex", tex + "\n")
    # Every .tex on disk, including ones only released wheels still use, so --rerender covers them.
    for p in sorted(EQ.glob("*.tex")):
        if rerender or not p.with_suffix(".svg").exists():
            print("render", p.stem)
            render(p.stem, read(p).strip())
    on_disk = len(list(EQ.glob("*.tex")))
    print(f"{len(used)} unique equations in use; {on_disk - len(used)} kept for released versions only")


def problems() -> list[str]:
    errors: list[str] = []
    used: set[str] = set()
    for rs in rust_files():
        rel = str(rs.relative_to(ROOT))
        text = read(rs)
        lines = text.splitlines()
        for n, line in enumerate(lines, 1):
            if "latex.codecogs.com" in line:
                errors.append(f"{rel}:{n}: still links to latex.codecogs.com")
            elif BASE in line and (n < 2 or not TEX.match(lines[n - 2])):
                errors.append(f"{rel}:{n}: equation image has no `// tex:` line directly above it")
        try:
            relinked, found = relink_text(text, rel)
        except ValueError as e:
            errors.append(str(e))
            continue
        if relinked != text:
            errors.append(f"{rel}: an equation link does not match its `// tex:` line - run `sync`")
        used |= found.keys()
    for h in sorted(used):
        for ext in ("tex", "svg"):
            if not (EQ / f"{h}.{ext}").exists():
                errors.append(f"images/equations/{h}.{ext} is missing - run `sync` and commit it")
    for p in sorted(EQ.glob("*.tex")):
        if key(read(p)) != p.stem:
            errors.append(f"images/equations/{p.name}: content does not match its name")
    return errors


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("action", choices=["sync", "check", "migrate"])
    parser.add_argument("--rerender", action="store_true",
                        help="with sync: redraw every image, e.g. after changing TEMPLATE")
    args = parser.parse_args()
    if args.action == "check":
        errors = problems()
        print("\n".join(errors) or "equations OK")
        return 1 if errors else 0
    if not (shutil.which("latex") and shutil.which("dvisvgm")):
        sys.exit("`latex` and `dvisvgm` must be on PATH - see RELEASING.md § Prerequisites, Setting up TinyTeX")
    try:
        if args.action == "migrate":
            migrate()
        sync(args.rerender)
    except ValueError as e:
        sys.exit(str(e))
    return 0


if __name__ == "__main__":
    sys.exit(main())
