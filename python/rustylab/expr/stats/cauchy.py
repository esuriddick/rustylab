import polars as pl
from polars.plugins import register_plugin_function

from ._common import _LIB, IntoExpr, _seed_to_i64, doc_from

@doc_from("rustylab.stats.cauchy.rvs")
def rvs(
    loc: IntoExpr = 0.0,
    scale: IntoExpr = 1.0,
    random_state: int | None = None,
    index: pl.Expr | str | None = None,
) -> pl.Expr:
    return register_plugin_function(
        plugin_path=_LIB,
        function_name="stats_cauchy_rvs_expr",
        args=[
            loc,
            scale,
            pl.int_range(pl.len(), dtype=pl.UInt64) if index is None else index,
        ],
        kwargs={"random_state": _seed_to_i64(random_state)},
        is_elementwise=True,
    )

@doc_from("rustylab.stats.cauchy.pdf")
def pdf(x: IntoExpr, loc: IntoExpr = 0.0, scale: IntoExpr = 1.0) -> pl.Expr:
    return register_plugin_function(
        plugin_path=_LIB,
        function_name="stats_cauchy_pdf_expr",
        args=[x, loc, scale],
        is_elementwise=True,
    )

@doc_from("rustylab.stats.cauchy.cdf")
def cdf(x: IntoExpr, loc: IntoExpr = 0.0, scale: IntoExpr = 1.0) -> pl.Expr:
    return register_plugin_function(
        plugin_path=_LIB,
        function_name="stats_cauchy_cdf_expr",
        args=[x, loc, scale],
        is_elementwise=True,
    )

@doc_from("rustylab.stats.cauchy.sf")
def sf(x: IntoExpr, loc: IntoExpr = 0.0, scale: IntoExpr = 1.0) -> pl.Expr:
    return register_plugin_function(
        plugin_path=_LIB,
        function_name="stats_cauchy_sf_expr",
        args=[x, loc, scale],
        is_elementwise=True,
    )

@doc_from("rustylab.stats.cauchy.ppf")
def ppf(q: IntoExpr, loc: IntoExpr = 0.0, scale: IntoExpr = 1.0) -> pl.Expr:
    return register_plugin_function(
        plugin_path=_LIB,
        function_name="stats_cauchy_ppf_expr",
        args=[q, loc, scale],
        is_elementwise=True,
    )

@doc_from("rustylab.stats.cauchy.isf")
def isf(q: IntoExpr, loc: IntoExpr = 0.0, scale: IntoExpr = 1.0) -> pl.Expr:
    return register_plugin_function(
        plugin_path=_LIB,
        function_name="stats_cauchy_isf_expr",
        args=[q, loc, scale],
        is_elementwise=True,
    )

@doc_from("rustylab.stats.cauchy.median")
def median(loc: IntoExpr = 0.0, scale: IntoExpr = 1.0) -> pl.Expr:
    return register_plugin_function(
        plugin_path=_LIB,
        function_name="stats_cauchy_median_expr",
        args=[loc, scale],
        is_elementwise=True,
    )

@doc_from("rustylab.stats.cauchy.mean")
def mean(loc: IntoExpr = 0.0, scale: IntoExpr = 1.0) -> pl.Expr:
    return register_plugin_function(
        plugin_path=_LIB,
        function_name="stats_cauchy_mean_expr",
        args=[loc, scale],
        is_elementwise=True,
    )

@doc_from("rustylab.stats.cauchy.var")
def var(loc: IntoExpr = 0.0, scale: IntoExpr = 1.0) -> pl.Expr:
    return register_plugin_function(
        plugin_path=_LIB,
        function_name="stats_cauchy_var_expr",
        args=[loc, scale],
        is_elementwise=True,
    )

@doc_from("rustylab.stats.cauchy.std")
def std(loc: IntoExpr = 0.0, scale: IntoExpr = 1.0) -> pl.Expr:
    return register_plugin_function(
        plugin_path=_LIB,
        function_name="stats_cauchy_std_expr",
        args=[loc, scale],
        is_elementwise=True,
    )

@doc_from("rustylab.stats.cauchy.interval")
def interval(confidence: IntoExpr, loc: IntoExpr = 0.0, scale: IntoExpr = 1.0) -> pl.Expr:
    return pl.struct(
        lower=register_plugin_function(
            plugin_path=_LIB,
            function_name="stats_cauchy_interval_low_expr",
            args=[confidence, loc, scale],
            is_elementwise=True,
        ),
        upper=register_plugin_function(
            plugin_path=_LIB,
            function_name="stats_cauchy_interval_high_expr",
            args=[confidence, loc, scale],
            is_elementwise=True,
        ),
    )
