from pathlib import Path

import polars as pl
from polars.plugins import register_plugin_function

_LIB = Path(__file__).parents[1]   # the dir holding rustylab.abi3.so

def gamma(x: pl.Expr | str) -> pl.Expr:
    return register_plugin_function(
        plugin_path=_LIB,
        function_name="special_gamma_expr",
        args=[x],
        is_elementwise=True,
    )

def lgamma(x: pl.Expr | str) -> pl.Expr:
    return register_plugin_function(
        plugin_path=_LIB,
        function_name="special_lgamma_expr",
        args=[x],
        is_elementwise=True,
    )

def gammainc(s: pl.Expr | str, x: pl.Expr | str, regularized: bool = True) -> pl.Expr:
    return register_plugin_function(
        plugin_path=_LIB,
        function_name="special_gammainc_expr",
        args=[s, x],
        kwargs={"regularized": regularized},
        is_elementwise=True,
    )

def gammaincc(s: pl.Expr | str, x: pl.Expr | str, regularized: bool = True) -> pl.Expr:
    return register_plugin_function(
        plugin_path=_LIB,
        function_name="special_gammaincc_expr",
        args=[s, x],
        kwargs={"regularized": regularized},
        is_elementwise=True,
    )

def gammaincinv(a: pl.Expr | str, y: pl.Expr | str) -> pl.Expr:
    return register_plugin_function(
        plugin_path=_LIB,
        function_name="special_gammaincinv_expr",
        args=[a, y],
        is_elementwise=True,
    )

def gammainccinv(a: pl.Expr | str, y: pl.Expr | str) -> pl.Expr:
    return register_plugin_function(
        plugin_path=_LIB,
        function_name="special_gammainccinv_expr",
        args=[a, y],
        is_elementwise=True,
    )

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

def betainc(a: pl.Expr | str, b: pl.Expr | str, x: pl.Expr | str, regularized: bool = True) -> pl.Expr:
    return register_plugin_function(
        plugin_path=_LIB,
        function_name="special_betainc_expr",
        args=[a, b, x],
        kwargs={"regularized": regularized},
        is_elementwise=True,
    )

def betaincc(a: pl.Expr | str, b: pl.Expr | str, x: pl.Expr | str, regularized: bool = True) -> pl.Expr:
    return register_plugin_function(
        plugin_path=_LIB,
        function_name="special_betaincc_expr",
        args=[a, b, x],
        kwargs={"regularized": regularized},
        is_elementwise=True,
    )

def betaincinv(a: pl.Expr | str, b: pl.Expr | str, y: pl.Expr | str) -> pl.Expr:
    return register_plugin_function(
        plugin_path=_LIB,
        function_name="special_betaincinv_expr",
        args=[a, b, y],
        is_elementwise=True,
    )

def betainccinv(a: pl.Expr | str, b: pl.Expr | str, y: pl.Expr | str) -> pl.Expr:
    return register_plugin_function(
        plugin_path=_LIB,
        function_name="special_betainccinv_expr",
        args=[a, b, y],
        is_elementwise=True,
    )

def factorial(n: pl.Expr | str) -> pl.Expr:
    return register_plugin_function(
        plugin_path=_LIB,
        function_name="special_factorial_expr",
        args=[n],
        is_elementwise=True,
    )

def lfactorial(n: pl.Expr | str) -> pl.Expr:
    return register_plugin_function(
        plugin_path=_LIB,
        function_name="special_lfactorial_expr",
        args=[n],
        is_elementwise=True,
    )

def erf(x: pl.Expr | str) -> pl.Expr:
    return register_plugin_function(
        plugin_path=_LIB,
        function_name="special_erf_expr",
        args=[x],
        is_elementwise=True,
    )

def erfc(x: pl.Expr | str) -> pl.Expr:
    return register_plugin_function(
        plugin_path=_LIB,
        function_name="special_erfc_expr",
        args=[x],
        is_elementwise=True,
    )
