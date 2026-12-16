"""Derive an expression wrapper's docstring from its eager twin.

The eager function's doc comment already describes the mathematics, the parameters and
the references; restating any of that on the Python side is the duplication this removes.
What the wrapper adds is only what differs, and that lives in the Rust doc comment too,
under `## Expression`.

Resolution happens at import. `rustylab/__init__.py` runs `from .rustylab import *`
before `from . import expr`, and the pymodule registers `rustylab.stats.cauchy` and
friends in `sys.modules` (see `src/lib.rs` and `src/stats/prob_dists/mod.rs`), so the
eager object is reachable without a circular import.
"""

from __future__ import annotations

import re
import sys
from collections.abc import Callable
from typing import TypeVar

F = TypeVar("F", bound=Callable[..., object])

_SECTION = re.compile(r"^##\s+(?P<name>.+?)\s*$", re.M)

DROP = frozenset({"Examples", "Polars", "Returns"})
"""Eager-shaped sections. `Examples` and `Polars` call the eager API; `Returns` describes
an `f64` or a `Series`, where the expression always yields a `pl.Expr`."""

PREAMBLE = "Polars expression form of `{target}`. Arguments accept anything Polars takes \
as an expression: a column name, `pl.col(...)`, `pl.lit(...)`, or a compound expression."


def _resolve(target: str) -> object:
    parts = target.split(".")
    for split in range(len(parts) - 1, 0, -1):
        module = sys.modules.get(".".join(parts[:split]))
        if module is None:
            continue
        obj: object = module
        try:
            for attr in parts[split:]:
                obj = getattr(obj, attr)
        except AttributeError:
            continue
        return obj
    raise ImportError(f"cannot resolve {target!r} from sys.modules")


def _split(doc: str) -> tuple[str, str, list[tuple[str, str]]]:
    """-> (heading line, lead paragraph, [(section name, body)])"""
    lines = doc.strip("\n").split("\n")
    heading, rest = lines[0], "\n".join(lines[1:])
    chunks = _SECTION.split(rest)
    lead = chunks[0].strip("\n")
    sections = [(chunks[i], chunks[i + 1].strip("\n")) for i in range(1, len(chunks), 2)]
    return heading, lead, sections


def build_doc(target: str, *, drop: frozenset[str] = DROP) -> str | None:
    """Rebuild an expression docstring from the eager `__doc__`, or None if unavailable."""
    eager = _resolve(target)
    doc = getattr(eager, "__doc__", None)
    if not doc:
        return None

    heading, lead, sections = _split(doc)
    parts = [heading, "", PREAMBLE.format(target=target), ""]
    if lead:
        parts += [lead, ""]

    expression = None
    for name, body in sections:
        if name == "Expression":
            expression = body
            continue
        if name in drop:
            continue
        parts += [f"## {name}", "", body, ""]

    if expression:
        parts += ["## Expression", "", expression, ""]

    return re.sub(r"\n{3,}", "\n\n", "\n".join(parts)).strip("\n") + "\n"


def doc_from(target: str, *, drop: frozenset[str] = DROP) -> Callable[[F], F]:
    """Attach the derived docstring to an expression wrapper.

        @doc_from("rustylab.stats.cauchy.pdf")
        def pdf(x: IntoExpr, loc: IntoExpr = 0.0, scale: IntoExpr = 1.0) -> pl.Expr:
            ...

    A docstring already written on the wrapper wins, so a function can still opt out.
    A stripped build with no `__doc__` leaves the wrapper untouched rather than failing
    the import.
    """
    def decorate(func: F) -> F:
        if func.__doc__:
            return func
        derived = build_doc(target, drop=drop)
        if derived is not None:
            func.__doc__ = derived
        return func

    return decorate
