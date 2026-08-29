import polars as pl
from polars.plugins import register_plugin_function

from ._common import _LIB, IntoExpr, _seed_to_i64, doc_from

@doc_from("rustylab.stats.expon.rvs")
def rvs(
    loc: IntoExpr = 0.0,
    scale: IntoExpr = 1.0,
    random_state: int | None = None,
    index: pl.Expr | str | None = None,
) -> pl.Expr:
    return register_plugin_function(
        plugin_path=_LIB,
        function_name="stats_expon_rvs_expr",
        args=[
            loc,
            scale,
            pl.int_range(pl.len(), dtype=pl.UInt64) if index is None else index,
        ],
        kwargs={"random_state": _seed_to_i64(random_state)},
        is_elementwise=True,
    )

@doc_from("rustylab.stats.expon.pdf")
def pdf(x: IntoExpr, loc: IntoExpr = 0.0, scale: IntoExpr = 1.0) -> pl.Expr:
    return register_plugin_function(
        plugin_path=_LIB,
        function_name="stats_expon_pdf_expr",
        args=[x, loc, scale],
        is_elementwise=True,
    )

@doc_from("rustylab.stats.expon.cdf")
def cdf(x: IntoExpr, loc: IntoExpr = 0.0, scale: IntoExpr = 1.0) -> pl.Expr:
    return register_plugin_function(
        plugin_path=_LIB,
        function_name="stats_expon_cdf_expr",
        args=[x, loc, scale],
        is_elementwise=True,
    )

@doc_from("rustylab.stats.expon.sf")
def sf(x: IntoExpr, loc: IntoExpr = 0.0, scale: IntoExpr = 1.0) -> pl.Expr:
    return register_plugin_function(
        plugin_path=_LIB,
        function_name="stats_expon_sf_expr",
        args=[x, loc, scale],
        is_elementwise=True,
    )

@doc_from("rustylab.stats.expon.ppf")
def ppf(q: IntoExpr, loc: IntoExpr = 0.0, scale: IntoExpr = 1.0) -> pl.Expr:
    return register_plugin_function(
        plugin_path=_LIB,
        function_name="stats_expon_ppf_expr",
        args=[q, loc, scale],
        is_elementwise=True,
    )

@doc_from("rustylab.stats.expon.isf")
def isf(q: IntoExpr, loc: IntoExpr = 0.0, scale: IntoExpr = 1.0) -> pl.Expr:
    return register_plugin_function(
        plugin_path=_LIB,
        function_name="stats_expon_isf_expr",
        args=[q, loc, scale],
        is_elementwise=True,
    )

@doc_from("rustylab.stats.expon.median")
def median(loc: IntoExpr = 0.0, scale: IntoExpr = 1.0) -> pl.Expr:
    return register_plugin_function(
        plugin_path=_LIB,
        function_name="stats_expon_median_expr",
        args=[loc, scale],
        is_elementwise=True,
    )

@doc_from("rustylab.stats.expon.mean")
def mean(loc: IntoExpr = 0.0, scale: IntoExpr = 1.0) -> pl.Expr:
    return register_plugin_function(
        plugin_path=_LIB,
        function_name="stats_expon_mean_expr",
        args=[loc, scale],
        is_elementwise=True,
    )

@doc_from("rustylab.stats.expon.var")
def var(loc: IntoExpr = 0.0, scale: IntoExpr = 1.0) -> pl.Expr:
    return register_plugin_function(
        plugin_path=_LIB,
        function_name="stats_expon_var_expr",
        args=[loc, scale],
        is_elementwise=True,
    )

@doc_from("rustylab.stats.expon.std")
def std(loc: IntoExpr = 0.0, scale: IntoExpr = 1.0) -> pl.Expr:
    return register_plugin_function(
        plugin_path=_LIB,
        function_name="stats_expon_std_expr",
        args=[loc, scale],
        is_elementwise=True,
    )

@doc_from("rustylab.stats.expon.interval")
def interval(confidence: IntoExpr, loc: IntoExpr = 0.0, scale: IntoExpr = 1.0) -> pl.Expr:
    return pl.struct(
        lower=register_plugin_function(
            plugin_path=_LIB,
            function_name="stats_expon_interval_low_expr",
            args=[confidence, loc, scale],
            is_elementwise=True,
        ),
        upper=register_plugin_function(
            plugin_path=_LIB,
            function_name="stats_expon_interval_high_expr",
            args=[confidence, loc, scale],
            is_elementwise=True,
        ),
    )
