from pathlib import Path
from ._doc import doc_from

import polars as pl
from polars.plugins import register_plugin_function

_LIB = Path(__file__).parents[1]   # the dir holding rustylab.abi3.so

@doc_from("rustylab.special.gamma")
def gamma(x: pl.Expr | str) -> pl.Expr:
    return register_plugin_function(
        plugin_path=_LIB,
        function_name="special_gamma_expr",
        args=[x],
        is_elementwise=True,
    )

@doc_from("rustylab.special.lgamma")
def lgamma(x: pl.Expr | str) -> pl.Expr:
    return register_plugin_function(
        plugin_path=_LIB,
        function_name="special_lgamma_expr",
        args=[x],
        is_elementwise=True,
    )

@doc_from("rustylab.special.digamma")
def digamma(x: pl.Expr | str) -> pl.Expr:
    return register_plugin_function(
        plugin_path=_LIB,
        function_name="special_digamma_expr",
        args=[x],
        is_elementwise=True,
    )

@doc_from("rustylab.special.gammainc")
def gammainc(s: pl.Expr | str, x: pl.Expr | str, regularized: bool = True) -> pl.Expr:
    return register_plugin_function(
        plugin_path=_LIB,
        function_name="special_gammainc_expr",
        args=[s, x],
        kwargs={"regularized": regularized},
        is_elementwise=True,
    )

@doc_from("rustylab.special.gammaincc")
def gammaincc(s: pl.Expr | str, x: pl.Expr | str, regularized: bool = True) -> pl.Expr:
    return register_plugin_function(
        plugin_path=_LIB,
        function_name="special_gammaincc_expr",
        args=[s, x],
        kwargs={"regularized": regularized},
        is_elementwise=True,
    )

@doc_from("rustylab.special.gammaincinv")
def gammaincinv(a: pl.Expr | str, y: pl.Expr | str) -> pl.Expr:
    return register_plugin_function(
        plugin_path=_LIB,
        function_name="special_gammaincinv_expr",
        args=[a, y],
        is_elementwise=True,
    )

@doc_from("rustylab.special.gammainccinv")
def gammainccinv(a: pl.Expr | str, y: pl.Expr | str) -> pl.Expr:
    return register_plugin_function(
        plugin_path=_LIB,
        function_name="special_gammainccinv_expr",
        args=[a, y],
        is_elementwise=True,
    )

@doc_from("rustylab.special.beta")
def beta(a: pl.Expr | str, b: pl.Expr | str) -> pl.Expr:
    return register_plugin_function(
        plugin_path=_LIB,
        function_name="special_beta_expr",
        args=[a, b],
        is_elementwise=True,
    )

@doc_from("rustylab.special.lbeta")
def lbeta(a: pl.Expr | str, b: pl.Expr | str) -> pl.Expr:
    return register_plugin_function(
        plugin_path=_LIB,
        function_name="special_lbeta_expr",
        args=[a, b],
        is_elementwise=True,
    )

@doc_from("rustylab.special.betainc")
def betainc(a: pl.Expr | str, b: pl.Expr | str, x: pl.Expr | str, regularized: bool = True) -> pl.Expr:
    return register_plugin_function(
        plugin_path=_LIB,
        function_name="special_betainc_expr",
        args=[a, b, x],
        kwargs={"regularized": regularized},
        is_elementwise=True,
    )

@doc_from("rustylab.special.betaincc")
def betaincc(a: pl.Expr | str, b: pl.Expr | str, x: pl.Expr | str, regularized: bool = True) -> pl.Expr:
    return register_plugin_function(
        plugin_path=_LIB,
        function_name="special_betaincc_expr",
        args=[a, b, x],
        kwargs={"regularized": regularized},
        is_elementwise=True,
    )

@doc_from("rustylab.special.betaincinv")
def betaincinv(a: pl.Expr | str, b: pl.Expr | str, y: pl.Expr | str) -> pl.Expr:
    return register_plugin_function(
        plugin_path=_LIB,
        function_name="special_betaincinv_expr",
        args=[a, b, y],
        is_elementwise=True,
    )

@doc_from("rustylab.special.betainccinv")
def betainccinv(a: pl.Expr | str, b: pl.Expr | str, y: pl.Expr | str) -> pl.Expr:
    return register_plugin_function(
        plugin_path=_LIB,
        function_name="special_betainccinv_expr",
        args=[a, b, y],
        is_elementwise=True,
    )

@doc_from("rustylab.special.factorial")
def factorial(n: pl.Expr | str) -> pl.Expr:
    return register_plugin_function(
        plugin_path=_LIB,
        function_name="special_factorial_expr",
        args=[n],
        is_elementwise=True,
    )

@doc_from("rustylab.special.lfactorial")
def lfactorial(n: pl.Expr | str) -> pl.Expr:
    return register_plugin_function(
        plugin_path=_LIB,
        function_name="special_lfactorial_expr",
        args=[n],
        is_elementwise=True,
    )

@doc_from("rustylab.special.erf")
def erf(x: pl.Expr | str) -> pl.Expr:
    return register_plugin_function(
        plugin_path=_LIB,
        function_name="special_erf_expr",
        args=[x],
        is_elementwise=True,
    )

@doc_from("rustylab.special.erfc")
def erfc(x: pl.Expr | str) -> pl.Expr:
    return register_plugin_function(
        plugin_path=_LIB,
        function_name="special_erfc_expr",
        args=[x],
        is_elementwise=True,
    )

@doc_from("rustylab.special.logit")
def logit(x: pl.Expr | str) -> pl.Expr:
    return register_plugin_function(
        plugin_path=_LIB,
        function_name="special_logit_expr",
        args=[x],
        is_elementwise=True,
    )

@doc_from("rustylab.special.expit")
def expit(x: pl.Expr | str) -> pl.Expr:
    return register_plugin_function(
        plugin_path=_LIB,
        function_name="special_expit_expr",
        args=[x],
        is_elementwise=True,
    )


@doc_from("rustylab.special.log_expit")
def log_expit(x: pl.Expr | str) -> pl.Expr:
    return register_plugin_function(
        plugin_path=_LIB,
        function_name="special_log_expit_expr",
        args=[x],
        is_elementwise=True,
    )
