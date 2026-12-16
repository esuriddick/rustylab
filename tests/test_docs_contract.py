"""Every documented item satisfies the doc-comment contract.

The wiki and the expression docstrings are both generated from these strings, so a
missing section is a hole in three places at once. Catching it here keeps the
documentation build from being the thing that discovers it.
"""

import pathlib
import re
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "docs" / "_tools"))

import gen  # noqa: E402
import manifest as mf  # noqa: E402

ITEMS = mf.all_items()
IDS = [item.target for item in ITEMS]


@pytest.fixture(scope="module", params=ITEMS, ids=IDS)
def item(request):
    return request.param


def test_manifest_covers_every_exported_callable():
    """Nothing public is documented into the void, and nothing new is forgotten."""
    documented = {item.target for item in ITEMS}
    missing = []
    for module_name in ("rustylab.integrate", "rustylab.misc", "rustylab.optimize", "rustylab.special"):
        module = __import__(module_name, fromlist=["*"])
        for name in dir(module):
            if name.startswith("_"):
                continue
            obj = getattr(module, name)
            if callable(obj) and f"{module_name}.{name}" not in documented:
                missing.append(f"{module_name}.{name}")
    assert not missing, f"exported but absent from docs/_tools/manifest.py: {missing}"


def test_has_doc(item):
    obj = gen.resolve(item.target)
    assert obj.__doc__, f"{item.target} has no doc comment"


def test_heading_carries_title_and_name(item):
    obj = gen.resolve(item.target)
    doc = gen.parse_doc(obj.__doc__, target=item.target)
    assert doc.name == item.target.rsplit(".", 1)[1]
    assert doc.title != doc.name, (
        f"{item.target}: heading is still '# {doc.name}'; expected "
        f"'# <Display Title> [{doc.name}]' (run docs/_tools/migrate_titles.py)"
    )


def test_sections_are_known_and_ordered(item):
    obj = gen.resolve(item.target)
    doc = gen.parse_doc(obj.__doc__, target=item.target)
    names = [name for name, _ in doc.sections]

    unknown = [name for name in names if name not in mf.KNOWN_SECTIONS]
    assert not unknown, f"{item.target}: unknown section(s) {unknown}"

    order = {name: index for index, name in enumerate(mf.KNOWN_SECTIONS)}
    positions = [order[name] for name in names]
    assert positions == sorted(positions), (
        f"{item.target}: sections out of canonical order: {names}"
    )

    missing = [name for name in mf.REQUIRED_SECTIONS if name not in names]
    assert not missing, f"{item.target}: missing section(s) {missing}"


def test_every_parameter_is_documented(item):
    obj = gen.resolve(item.target)
    signature = gen.signature_of(obj, None)
    params = [
        part.split("=")[0].strip()
        for part in signature.strip("()").split(",")
        if part.strip() and not part.strip().startswith(("*", "/"))
    ]

    doc = gen.parse_doc(obj.__doc__, target=item.target)
    arguments = doc.section("Arguments")
    if not params:
        # Classes that take no arguments, so an '## Arguments' section
        # would be documenting parameters that do not exist.
        assert arguments is None, (
            f"{item.target}: takes no parameters but has an '## Arguments' section"
        )
        return

    assert arguments, f"{item.target}: takes {params} but has no '## Arguments'"

    documented = set(re.findall(r"^\s*[*+-]\s+`(\w+)`", arguments, flags=re.M))
    missing = [name for name in params if name not in documented]
    assert not missing, f"{item.target}: undocumented parameter(s) {missing}"


def test_renders_without_error(item):
    assert gen.render_item(item, level="##", with_badge=True).strip()


def test_expression_wrappers_inherit_a_docstring():
    """Every expression wrapper ends up documented, one way or another."""
    from rustylab import expr

    bare = []
    for module_name in ("misc", "special", "stats"):
        module = getattr(expr, module_name)
        targets = [module]
        targets += [
            getattr(module, name) for name in getattr(module, "__all__", [])
            if not isinstance(getattr(module, name), type)
        ]
        for target in targets:
            for name in dir(target):
                if name.startswith("_"):
                    continue
                obj = getattr(target, name)
                if callable(obj) and getattr(obj, "__module__", "").startswith("rustylab.expr"):
                    if not obj.__doc__:
                        bare.append(f"{target.__name__}.{name}")
    assert not bare, f"expression wrappers with no docstring: {sorted(set(bare))}"
