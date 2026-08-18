"""Every plugin name the Python layer references must exist in the compiled library.

A renamed Rust plugin function otherwise fails only when a query is collected, which no
import-level smoke test reaches.
"""
import ast
import ctypes
import pathlib

import rustylab


def test_every_plugin_function_name_is_exported():
    pkg = pathlib.Path(rustylab.__file__).parent
    lib = ctypes.CDLL(
        str(next(p for p in pkg.iterdir() if p.suffix in {".so", ".pyd", ".dylib"}))
    )
    names = {
        ast.literal_eval(node.value)
        for path in pkg.rglob("*.py")
        for node in ast.walk(ast.parse(path.read_text()))
        if isinstance(node, ast.keyword) and node.arg == "function_name"
    }
    missing = sorted(n for n in names if not hasattr(lib, f"_polars_plugin_{n}"))
    assert not missing, f"not exported by the compiled library: {missing}"