"""The `## Examples` blocks actually run and produce what they claim.

They were unverifiable while three hand-kept copies existed. With one copy, running it is
cheap - and these examples are the part of the documentation most likely to rot silently,
because a changed last digit looks like nothing in a diff.
"""

import doctest
import pathlib
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "docs" / "_tools"))

import gen  # noqa: E402
import manifest as mf  # noqa: E402

OPTIONS = doctest.NORMALIZE_WHITESPACE | doctest.IGNORE_EXCEPTION_DETAIL

ITEMS = [item for item in mf.all_items() if item.target not in mf.DOCTEST_SKIP]


@pytest.mark.parametrize("item", ITEMS, ids=[item.target for item in ITEMS])
def test_examples_run(item):
    obj = gen.resolve(item.target)
    doc = gen.parse_doc(obj.__doc__, target=item.target)
    examples = doc.section("Examples")
    if not examples:
        pytest.skip("no examples")

    source = "\n".join(
        line for line in examples.split("\n") if not line.lstrip().startswith("```")
    )
    parser = doctest.DocTestParser()
    test = parser.get_doctest(source, {}, item.target, None, 0)
    if not test.examples:
        pytest.skip("no interactive examples")

    runner = doctest.DocTestRunner(optionflags=OPTIONS, verbose=False)
    runner.run(test, out=lambda text: None)
    failures, attempted = runner.failures, runner.tries

    if failures:
        report = doctest.DocTestRunner(optionflags=OPTIONS, verbose=False)
        collected: list[str] = []
        report.run(test, out=collected.append)
        pytest.fail(f"{failures}/{attempted} examples failed in {item.target}\n"
                    + "".join(collected))
