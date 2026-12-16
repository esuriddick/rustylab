import polars as pl
from polars.plugins import register_plugin_function

from ._common import _LIB, IntoExpr, _seed_to_i64, doc_from

@doc_from("rustylab.stats.f.rvs")
def rvs(
    dfn: IntoExpr,
    dfd: IntoExpr,
    loc: IntoExpr = 0.0,
    scale: IntoExpr = 1.0,
    random_state: int | None = None,
    index: pl.Expr | str | None = None,
) -> pl.Expr:
    return register_plugin_function(
        plugin_path=_LIB,
        function_name="stats_f_rvs_expr",
        args=[
            dfn,
            dfd,
            loc,
            scale,
            pl.int_range(pl.len(), dtype=pl.UInt64) if index is None else index,
        ],
        kwargs={"random_state": _seed_to_i64(random_state)},
        is_elementwise=True,
    )

@doc_from("rustylab.stats.f.pdf")
def pdf(x: IntoExpr, dfn: IntoExpr, dfd: IntoExpr, loc: IntoExpr = 0.0, scale: IntoExpr = 1.0) -> pl.Expr:
    return register_plugin_function(
        plugin_path=_LIB,
        function_name="stats_f_pdf_expr",
        args=[x, dfn, dfd, loc, scale],
        is_elementwise=True,
    )

@doc_from("rustylab.stats.f.cdf")
def cdf(x: IntoExpr, dfn: IntoExpr, dfd: IntoExpr, loc: IntoExpr = 0.0, scale: IntoExpr = 1.0) -> pl.Expr:
    return register_plugin_function(
        plugin_path=_LIB,
        function_name="stats_f_cdf_expr",
        args=[x, dfn, dfd, loc, scale],
        is_elementwise=True,
    )

@doc_from("rustylab.stats.f.sf")
def sf(x: IntoExpr, dfn: IntoExpr, dfd: IntoExpr, loc: IntoExpr = 0.0, scale: IntoExpr = 1.0) -> pl.Expr:
    return register_plugin_function(
        plugin_path=_LIB,
        function_name="stats_f_sf_expr",
        args=[x, dfn, dfd, loc, scale],
        is_elementwise=True,
    )

@doc_from("rustylab.stats.f.ppf")
def ppf(q: IntoExpr, dfn: IntoExpr, dfd: IntoExpr, loc: IntoExpr = 0.0, scale: IntoExpr = 1.0) -> pl.Expr:
    return register_plugin_function(
        plugin_path=_LIB,
        function_name="stats_f_ppf_expr",
        args=[q, dfn, dfd, loc, scale],
        is_elementwise=True,
    )

@doc_from("rustylab.stats.f.isf")
def isf(q: IntoExpr, dfn: IntoExpr, dfd: IntoExpr, loc: IntoExpr = 0.0, scale: IntoExpr = 1.0) -> pl.Expr:
    return register_plugin_function(
        plugin_path=_LIB,
        function_name="stats_f_isf_expr",
        args=[q, dfn, dfd, loc, scale],
        is_elementwise=True,
    )

@doc_from("rustylab.stats.f.median")
def median(dfn: IntoExpr, dfd: IntoExpr, loc: IntoExpr = 0.0, scale: IntoExpr = 1.0) -> pl.Expr:
    return register_plugin_function(
        plugin_path=_LIB,
        function_name="stats_f_median_expr",
        args=[dfn, dfd, loc, scale],
        is_elementwise=True,
    )

@doc_from("rustylab.stats.f.mean")
def mean(dfn: IntoExpr, dfd: IntoExpr, loc: IntoExpr = 0.0, scale: IntoExpr = 1.0) -> pl.Expr:
    return register_plugin_function(
        plugin_path=_LIB,
        function_name="stats_f_mean_expr",
        args=[dfn, dfd, loc, scale],
        is_elementwise=True,
    )

@doc_from("rustylab.stats.f.var")
def var(dfn: IntoExpr, dfd: IntoExpr, loc: IntoExpr = 0.0, scale: IntoExpr = 1.0) -> pl.Expr:
    return register_plugin_function(
        plugin_path=_LIB,
        function_name="stats_f_var_expr",
        args=[dfn, dfd, loc, scale],
        is_elementwise=True,
    )

@doc_from("rustylab.stats.f.std")
def std(dfn: IntoExpr, dfd: IntoExpr, loc: IntoExpr = 0.0, scale: IntoExpr = 1.0) -> pl.Expr:
    return register_plugin_function(
        plugin_path=_LIB,
        function_name="stats_f_std_expr",
        args=[dfn, dfd, loc, scale],
        is_elementwise=True,
    )

@doc_from("rustylab.stats.f.interval")
def interval(confidence: IntoExpr, dfn: IntoExpr, dfd: IntoExpr, loc: IntoExpr = 0.0, scale: IntoExpr = 1.0) -> pl.Expr:
    return pl.struct(
        lower=register_plugin_function(
            plugin_path=_LIB, function_name="stats_f_interval_low_expr",
            args=[confidence, dfn, dfd, loc, scale], is_elementwise=True,
        ),
        upper=register_plugin_function(
            plugin_path=_LIB, function_name="stats_f_interval_high_expr",
            args=[confidence, dfn, dfd, loc, scale], is_elementwise=True,
        ),
    )
    