#!/usr/bin/env python3
"""Render the Quarto wiki sources from the doc comments carried by the built extension.

The Rust `///` block above each `#[pyfunction]` / `#[pyclass]` is the single source of
truth. pyo3 hands it to Python as `__doc__`, so reading it back here guarantees the wiki
and `help()` can never disagree - there is only one string.

Usage
-----
    python docs/_tools/gen.py            # write docs/_generated/**
    python docs/_tools/gen.py --check    # diff against the committed docs/**, exit 1 on drift
    python docs/_tools/gen.py --check --strict   # byte-for-byte instead of normalized

`--check` normalizes line wrapping on both sides by default: the committed files are
hand-wrapped inconsistently (`Fsum`'s Description is hard-wrapped, its Notes is not), and
that is noise, not drift. Use `--strict` only after the tree has been generated once.

Requires the extension to be importable, i.e. `maturin develop` in the active venv.
"""

from __future__ import annotations

import argparse
import difflib
import importlib
import re
import sys
from dataclasses import dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import manifest as mf  # noqa: E402

DOCS = Path(__file__).resolve().parents[1]
OUT = DOCS / "_generated"

BADGE = (
    '<a href="{repo}/src/branch/{branch}/{src}" target="_blank">\n'
    '    <img src="https://img.shields.io/badge/Source%20Code-2185D0?style=for-the-badge'
    '&logo=codeberg&logoColor=white" alt="Source Code">\n'
    "</a>"
)

_HEADING = re.compile(r"^#\s+(?:(?P<title>.+?)\s+\[(?P<name>[\w.]+)\]|(?P<bare>[\w.]+))\s*$")
_SECTION = re.compile(r"^##\s+(?P<name>.+?)\s*$")
_BULLET = re.compile(r"^\s*[*+-]\s")
_VERBATIM = ("|", "!", "#", ">", "<")

# ---------------------------------------------------------------------------#
# ---- PARSING
# ---------------------------------------------------------------------------#
@dataclass
class Doc:
    name: str
    title: str
    lead: str
    sections: list[tuple[str, str]]

    def section(self, heading: str) -> str | None:
        for found, body in self.sections:
            if found == heading:
                return body
        return None

def parse_doc(doc: str, *, target: str) -> Doc:
    """Split a doc comment into its lead paragraph and `##` sections.

    Accepts both the migrated heading (`# Probability Density Function [pdf]`) and the
    legacy one (`# pdf`), so the generator works either side of the title migration.
    """
    lines = doc.strip("\n").split("\n")
    match = _HEADING.match(lines[0])
    if match is None:
        raise ValueError(f"{target}: first doc line is not '# <Title> [<name>]': {lines[0]!r}")
    name = match["name"] or match["bare"]
    title = match["title"] or name

    lead: list[str] = []
    sections: list[tuple[str, str]] = []
    current: str | None = None
    body: list[str] = []
    fence = False

    for line in lines[1:]:
        if line.lstrip().startswith("```"):
            fence = not fence
        section = None if fence else _SECTION.match(line)
        if section is not None:
            if current is None:
                lead = body
            else:
                sections.append((current, "\n".join(body).strip("\n")))
            current, body = section["name"], []
            continue
        body.append(line)

    if current is None:
        lead = body
    else:
        sections.append((current, "\n".join(body).strip("\n")))

    return Doc(name=name, title=title, lead="\n".join(lead).strip("\n"), sections=sections)

# ---------------------------------------------------------------------------#
# ---- TEXT
# ---------------------------------------------------------------------------#
def unwrap(text: str) -> str:
    """Join hard-wrapped prose into single lines, leaving structure alone.

    Fenced blocks, tables, images and raw HTML pass through untouched. A line beginning
    with a bullet marker starts a bullet when the current paragraph is empty, is itself a
    bullet, or ended on a colon; otherwise a paragraph continuing with an em-dash-style
    '- the scale parameter itself -' would be torn in half, which is what happens naively
    in `stats.cauchy.var`. Runs of spaces inside joined prose are collapsed.
    """
    out: list[str] = []
    buf: list[str] = []
    mode: str | None = None
    fence = False

    def flush() -> None:
        nonlocal buf, mode
        if buf:
            out.append(re.sub(r"[ \t]{2,}", " ", " ".join(buf)))
            buf = []
        mode = None

    for line in text.split("\n"):
        stripped = line.strip()
        if stripped.startswith("```"):
            flush()
            fence = not fence
            out.append(line)
            continue
        if fence:
            out.append(line)
            continue
        if not stripped:
            flush()
            out.append("")
            continue
        if stripped.startswith(_VERBATIM):
            flush()
            out.append(line)
            continue
        if _BULLET.match(line) and not line.startswith((" ", "\t")):
            # A list may interrupt a paragraph, but only where the paragraph invited it
            # with a colon. Without that guard a paragraph continuing '- the `scale`
            # parameter itself -' becomes a spurious bullet, which is what naive
            # splitting does to `stats.cauchy.var`.
            if mode in (None, "bullet") or (buf and buf[-1].rstrip().endswith(":")):
                flush()
                buf = [stripped]
                mode = "bullet"
                continue
        buf.append(stripped)
        if mode is None:
            mode = "para"

    flush()
    return "\n".join(out)

def tag_fences(text: str, tag: str = "python") -> str:
    """Give bare opening fences a language, leaving already-tagged ones alone."""
    out: list[str] = []
    fence = False
    for line in text.split("\n"):
        if line.lstrip().startswith("```"):
            if not fence and line.strip() == "```":
                line = line.replace("```", f"```{tag}")
            fence = not fence
        out.append(line)
    return "\n".join(out)

def collapse(text: str) -> str:
    text = re.sub(r"[ \t]+$", "", text, flags=re.M)
    return re.sub(r"\n{3,}", "\n\n", text).strip("\n")

def signature_of(obj: object, override: str | None) -> str:
    if override is not None:
        return override
    sig = getattr(obj, "__text_signature__", None) or "()"
    sig = re.sub(r"^\((\$self|\$module|\$cls)(, )?", "(", sig)
    return re.sub(r"([\w\]'\"])=", r"\1 = ", sig)

def gfm_anchor(heading: str) -> str:
    """Anchor for a heading, as Codeberg's (Forgejo's) wiki computes it.

    Mirrors Forgejo's `markup/common.CleanValue`: Unicode letters, digits and `_` are
    kept (lowercased); every run of any other character, `-` and punctuation included,
    collapses to a single `-`, and only between two kept characters, so
    `nsum(f, a` gives `nsum-f-a` rather than `nsumf-a`.
    """
    out: list[str] = []
    pending_dash = False
    for ch in heading.strip():
        if ch.isalnum() or ch == "_":
            if pending_dash and out:
                out.append("-")
            pending_dash = False
            out.append(ch.lower())
        else:
            pending_dash = True
    return "".join(out)

# ---------------------------------------------------------------------------#
# ---- RENDERING
# ---------------------------------------------------------------------------#
def resolve(target: str) -> object:
    """Fetch a documented object by dotted path from the built extension."""
    parts = target.split(".")
    for split in range(len(parts) - 1, 0, -1):
        module_name = ".".join(parts[:split])
        try:
            module = importlib.import_module(module_name)
        except ImportError:
            continue
        obj: object = module
        for attr in parts[split:]:
            obj = getattr(obj, attr)
        return obj
    raise ImportError(f"cannot resolve {target!r}; is the extension built?")

def badge(src: str) -> str:
    return BADGE.format(repo=mf.REPO, branch=mf.BRANCH, src=src)

def render_item(item: mf.Item, *, level: str, with_badge: bool) -> str:
    obj = resolve(item.target)
    raw = getattr(obj, "__doc__", None)
    if not raw:
        raise ValueError(f"{item.target}: no doc comment")

    doc = parse_doc(raw, target=item.target)
    sig = signature_of(obj, item.signature)

    parts = [f"{level} {doc.title} [{doc.name}{sig}]"]
    if with_badge:
        parts.append(badge(item.src))
    parts.append("")

    described = doc.section("Description")
    lead = "\n\n".join(chunk for chunk in (doc.lead, described) if chunk)
    if lead:
        parts += ["**Description**", "", unwrap(lead), ""]

    for heading, body in doc.sections:
        if heading == "Description":
            continue
        if heading not in mf.KNOWN_SECTIONS:
            raise ValueError(f"{item.target}: unknown section '## {heading}'")
        body = unwrap(body)
        if heading == "Examples":
            body = tag_fences(body)
        parts += [f"**{heading}**", "", body, ""]

    return collapse("\n".join(parts)) + "\n"

def render_fragment(frag: mf.Fragment) -> str:
    parts: list[str] = []
    if frag.heading:
        parts.append(frag.heading)
        if frag.heading_src:
            parts.append(badge(frag.heading_src))
        parts.append("")
    for item in frag.items:
        parts.append(render_item(item, level=frag.item_level, with_badge=frag.item_badges))
    return collapse("\n".join(parts)) + "\n"

def render_page(page: mf.Page, fragments: dict[str, str]) -> str:
    parts: list[str] = []
    if page.heading:
        parts += [page.heading, ""]
    for section in page.sections:
        if section.heading:
            parts += [section.heading, ""]
        for slug in section.fragments:
            parts.append(fragments[slug])
    return collapse("\n".join(parts)) + "\n"

def render_index() -> str:
    """The *List of Functions/Classes* block of Home.qmd.

    The hand-written version carries hand-computed anchors, and at least one is already
    wrong: `./optimize.md#newton-raphson-method` misses the signature the heading
    actually contains. Computing them removes that whole class of rot.
    """
    lines = ["The list below includes all the currently implemented functions, classes and "
             "submodules per module.", ""]

    def entry(item: mf.Item, page: str) -> str:
        obj = resolve(item.target)
        doc = parse_doc(obj.__doc__, target=item.target)
        sig = signature_of(obj, item.signature)
        anchor = gfm_anchor(f"{doc.title} [{doc.name}{sig}]")
        kind = "class" if isinstance(obj, type) else "function"
        return f"- [{doc.title}](./{page}.md#{anchor}) ({kind} `{doc.name}`)"

    for page in mf.PAGES:
        if not page.index_title:
            continue
        lines += ["<details>", f"  <summary><strong>{page.index_title}</strong></summary>", ""]
        groups = mf.INDEX_GROUPS.get(page.slug)
        if groups is None:
            # Mirror the page's own sections: a `##` heading becomes a bold label, a
            # `###` an italic one under it. Items before the first heading stay unlabelled.
            for section in page.sections:
                if section.heading:
                    level, _, label = section.heading.partition(" ")
                    lines += ["", f"**{label}**" if level == "##" else f"*{label}*", ""]
                for slug in section.fragments:
                    for item in mf.fragment(slug).items:
                        lines.append(entry(item, page.slug))
        else:
            for label, slugs in groups:
                lines += [f"**{label}**", ""]
                for slug in slugs:
                    frag = mf.fragment(slug)
                    name = slug.split("/")[-1]
                    if frag.heading:
                        title = frag.heading.split("(")[0].lstrip("# ").strip()
                        lines.append(f"- [{title} Distribution](./{name}.md) "
                                     f"(submodule `{name}`)")
                    else:
                        for item in frag.items:
                            lines.append(entry(item, name))
                lines.append("")
        lines += ["", "</details>", ""]

    return collapse("\n".join(lines)) + "\n"

# ---------------------------------------------------------------------------#
# ---- ENTRY POINT
# ---------------------------------------------------------------------------#
def build() -> dict[str, str]:
    fragments = {frag.slug: render_fragment(frag) for frag in mf.FRAGMENTS}
    pages = {page.slug: render_page(page, fragments) for page in mf.PAGES}
    return {"_fragments": fragments, "_pages": pages, "index": render_index()}

def write(built: dict[str, str]) -> list[Path]:
    """Emit the included fragments and the Home index.

    Pages are committed stubs (see `_tools/make_stubs.py`), not generated output: Quarto
    ignores anything under a `_`-prefixed directory, so a page written here would never
    render. `built["_pages"]` stays available for `--check`.
    """
    written: list[Path] = []
    for slug, text in built["_fragments"].items():
        path = OUT / f"{slug}.qmd"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
        written.append(path)
    (OUT / "index.qmd").write_text(built["index"], encoding="utf-8")
    written.append(OUT / "index.qmd")
    return written

def check(built: dict[str, str], *, strict: bool) -> int:
    """Diff the generated fragments against the committed `.qmd`. Migration gate."""
    def norm(text: str) -> str:
        text = re.sub(r"^#+ ", lambda m: m.group(0), text)
        return collapse(unwrap(text)) if not strict else collapse(text)

    failures = 0
    for frag in mf.FRAGMENTS:
        if frag.check_against is None:
            continue
        committed = DOCS / frag.check_against
        if not committed.exists():
            print(f"MISSING  {committed}")
            failures += 1
            continue
        want = norm(committed.read_text(encoding="utf-8"))
        got = norm(built["_fragments"][frag.slug])
        # The committed module pages carry a `# Module x` heading the fragment does not.
        want = re.sub(r"\A# Module \w+\n+", "", want)
        if want == got:
            continue
        failures += 1
        print(f"DRIFT    {committed}")
        for line in difflib.unified_diff(want.splitlines(), got.splitlines(),
                                         "committed", "generated", lineterm="", n=1):
            print(f"    {line}")
    return failures

def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true",
                        help="diff against the committed docs instead of writing")
    parser.add_argument("--strict", action="store_true",
                        help="with --check, compare byte-for-byte instead of unwrapped")
    args = parser.parse_args(argv)

    built = build()
    if args.check:
        failures = check(built, strict=args.strict)
        print("no drift" if not failures else f"{failures} file(s) drifted")
        return 1 if failures else 0

    for path in write(built):
        print(path.relative_to(DOCS.parent))
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
