"""Every equation in the doc comments is self-hosted and matches its LaTeX source.

The images themselves are drawn by `python docs/_tools/equations.py sync`, which needs a TeX
installation. This test needs none: it only checks that `sync` was run and its output
committed, so it runs anywhere `pytest` does.
"""

import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "docs" / "_tools"))

import equations  # noqa: E402


def test_equations_are_in_sync():
    errors = equations.problems()
    assert not errors, "\n".join(errors)


def test_normalization_ignores_whitespace_only():
    assert equations.key(r"a + \frac{1}{2}") == equations.key("a  +\n\\frac{1}{2}")
    assert equations.key(r"x\le y") != equations.key(r"x\leq y")
