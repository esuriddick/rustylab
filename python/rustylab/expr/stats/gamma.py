import polars as pl
from polars.plugins import register_plugin_function

from ._common import _LIB, IntoExpr, _seed_to_i64, doc_from

@doc_from("rustylab.stats.gamma.rvs")
def rvs(
    a: IntoExpr,
    loc: IntoExpr = 0.0,
    scale: IntoExpr = 1.0,
    random_state: int | None = None,
    index: pl.Expr | str | None = None,
) -> pl.Expr:
    return register_plugin_function(
        plugin_path=_LIB,
        function_name="stats_gamma_rvs_expr",
        args=[
            a,
            loc,
            scale,
            pl.int_range(pl.len(), dtype=pl.UInt64) if index is None else index,
        ],
        kwargs={"random_state": _seed_to_i64(random_state)},
        is_elementwise=True,
    )

@doc_from("rustylab.stats.gamma.pdf")
def pdf(x: IntoExpr, a: IntoExpr, loc: IntoExpr = 0.0, scale: IntoExpr = 1.0) -> pl.Expr:
    return register_plugin_function(
        plugin_path=_LIB,
        function_name="stats_gamma_pdf_expr",
        args=[x, a, loc, scale],
        is_elementwise=True,
    )

@doc_from("rustylab.stats.gamma.cdf")
def cdf(x: IntoExpr, a: IntoExpr, loc: IntoExpr = 0.0, scale: IntoExpr = 1.0) -> pl.Expr:
    return register_plugin_function(
        plugin_path=_LIB,
        function_name="stats_gamma_cdf_expr",
        args=[x, a, loc, scale],
        is_elementwise=True,
    )

@doc_from("rustylab.stats.gamma.sf")
def sf(x: IntoExpr, a: IntoExpr, loc: IntoExpr = 0.0, scale: IntoExpr = 1.0) -> pl.Expr:
    return register_plugin_function(
        plugin_path=_LIB,
        function_name="stats_gamma_sf_expr",
        args=[x, a, loc, scale],
        is_elementwise=True,
    )

@doc_from("rustylab.stats.gamma.ppf")
def ppf(q: IntoExpr, a: IntoExpr, loc: IntoExpr = 0.0, scale: IntoExpr = 1.0) -> pl.Expr:
    return register_plugin_function(
        plugin_path=_LIB,
        function_name="stats_gamma_ppf_expr",
        args=[q, a, loc, scale],
        is_elementwise=True,
    )

@doc_from("rustylab.stats.gamma.isf")
def isf(q: IntoExpr, a: IntoExpr, loc: IntoExpr = 0.0, scale: IntoExpr = 1.0) -> pl.Expr:
    return register_plugin_function(
        plugin_path=_LIB,
        function_name="stats_gamma_isf_expr",
        args=[q, a, loc, scale],
        is_elementwise=True,
    )

@doc_from("rustylab.stats.gamma.median")
def median(a: IntoExpr, loc: IntoExpr = 0.0, scale: IntoExpr = 1.0) -> pl.Expr:
    return register_plugin_function(
        plugin_path=_LIB,
        function_name="stats_gamma_median_expr",
        args=[a, loc, scale],
        is_elementwise=True,
    )

@doc_from("rustylab.stats.gamma.mean")
def mean(a: IntoExpr, loc: IntoExpr = 0.0, scale: IntoExpr = 1.0) -> pl.Expr:
    return register_plugin_function(
        plugin_path=_LIB,
        function_name="stats_gamma_mean_expr",
        args=[a, loc, scale],
        is_elementwise=True,
    )

@doc_from("rustylab.stats.gamma.var")
def var(a: IntoExpr, loc: IntoExpr = 0.0, scale: IntoExpr = 1.0) -> pl.Expr:
    return register_plugin_function(
        plugin_path=_LIB,
        function_name="stats_gamma_var_expr",
        args=[a, loc, scale],
        is_elementwise=True,
    )

@doc_from("rustylab.stats.gamma.std")
def std(a: IntoExpr, loc: IntoExpr = 0.0, scale: IntoExpr = 1.0) -> pl.Expr:
    return register_plugin_function(
        plugin_path=_LIB,
        function_name="stats_gamma_std_expr",
        args=[a, loc, scale],
        is_elementwise=True,
    )

@doc_from("rustylab.stats.gamma.interval")
def interval(confidence: IntoExpr, a: IntoExpr, loc: IntoExpr = 0.0, scale: IntoExpr = 1.0) -> pl.Expr:
    return pl.struct(
        lower=register_plugin_function(
            plugin_path=_LIB,
            function_name="stats_gamma_interval_low_expr",
            args=[confidence, a, loc, scale],
            is_elementwise=True,
        ),
        upper=register_plugin_function(
            plugin_path=_LIB,
            function_name="stats_gamma_interval_high_expr",
            args=[confidence, a, loc, scale],
            is_elementwise=True,
        ),
    )
