from pathlib import Path

import polars as pl
from polars.plugins import register_plugin_function

_LIB = Path(__file__).parents[1]   # the dir holding rustylab.abi3.so

def beta(a: pl.Expr | str, b: pl.Expr | str) -> pl.Expr:
    return register_plugin_function(
        plugin_path=_LIB,
        function_name="special_beta_expr",
        args=[a, b],
        is_elementwise=True,
    )

def lbeta(a: pl.Expr | str, b: pl.Expr | str) -> pl.Expr:
    return register_plugin_function(
        plugin_path=_LIB,
        function_name="special_lbeta_expr",
        args=[a, b],
        is_elementwise=True,
    )

def factorial(n: pl.Expr | str) -> pl.Expr:
    return register_plugin_function(
        plugin_path=_LIB,
        function_name="special_factorial_expr",
        args=[n],
        is_elementwise=True,
    )
