import polars as pl
from polars.plugins import register_plugin_function

from ._common import _LIB, IntoExpr, _seed_to_i64, doc_from

@doc_from("rustylab.stats.t.rvs")
def rvs(
    df: IntoExpr,
    loc: IntoExpr = 0.0,
    scale: IntoExpr = 1.0,
    random_state: int | None = None,
    index: pl.Expr | str | None = None,
) -> pl.Expr:
    return register_plugin_function(
        plugin_path=_LIB,
        function_name="stats_t_rvs_expr",
        args=[
            df,
            loc,
            scale,
            pl.int_range(pl.len(), dtype=pl.UInt64) if index is None else index,
        ],
        kwargs={"random_state": _seed_to_i64(random_state)},
        is_elementwise=True,
    )

@doc_from("rustylab.stats.t.pdf")
def pdf(x: IntoExpr, df: IntoExpr, loc: IntoExpr = 0.0, scale: IntoExpr = 1.0) -> pl.Expr:
    return register_plugin_function(
        plugin_path=_LIB,
        function_name="stats_t_pdf_expr",
        args=[x, df, loc, scale],
        is_elementwise=True,
    )

@doc_from("rustylab.stats.t.cdf")
def cdf(x: IntoExpr, df: IntoExpr, loc: IntoExpr = 0.0, scale: IntoExpr = 1.0) -> pl.Expr:
    return register_plugin_function(
        plugin_path=_LIB,
        function_name="stats_t_cdf_expr",
        args=[x, df, loc, scale],
        is_elementwise=True,
    )

@doc_from("rustylab.stats.t.sf")
def sf(x: IntoExpr, df: IntoExpr, loc: IntoExpr = 0.0, scale: IntoExpr = 1.0) -> pl.Expr:
    return register_plugin_function(
        plugin_path=_LIB,
        function_name="stats_t_sf_expr",
        args=[x, df, loc, scale],
        is_elementwise=True,
    )

@doc_from("rustylab.stats.t.ppf")
def ppf(q: IntoExpr, df: IntoExpr, loc: IntoExpr = 0.0, scale: IntoExpr = 1.0) -> pl.Expr:
    return register_plugin_function(
        plugin_path=_LIB,
        function_name="stats_t_ppf_expr",
        args=[q, df, loc, scale],
        is_elementwise=True,
    )

@doc_from("rustylab.stats.t.isf")
def isf(q: IntoExpr, df: IntoExpr, loc: IntoExpr = 0.0, scale: IntoExpr = 1.0) -> pl.Expr:
    return register_plugin_function(
        plugin_path=_LIB,
        function_name="stats_t_isf_expr",
        args=[q, df, loc, scale],
        is_elementwise=True,
    )

@doc_from("rustylab.stats.t.median")
def median(df: IntoExpr, loc: IntoExpr = 0.0, scale: IntoExpr = 1.0) -> pl.Expr:
    return register_plugin_function(
        plugin_path=_LIB,
        function_name="stats_t_median_expr",
        args=[df, loc, scale],
        is_elementwise=True,
    )

@doc_from("rustylab.stats.t.mean")
def mean(df: IntoExpr, loc: IntoExpr = 0.0, scale: IntoExpr = 1.0) -> pl.Expr:
    return register_plugin_function(
        plugin_path=_LIB,
        function_name="stats_t_mean_expr",
        args=[df, loc, scale],
        is_elementwise=True,
    )

@doc_from("rustylab.stats.t.var")
def var(df: IntoExpr, loc: IntoExpr = 0.0, scale: IntoExpr = 1.0) -> pl.Expr:
    return register_plugin_function(
        plugin_path=_LIB,
        function_name="stats_t_var_expr",
        args=[df, loc, scale],
        is_elementwise=True,
    )

@doc_from("rustylab.stats.t.std")
def std(df: IntoExpr, loc: IntoExpr = 0.0, scale: IntoExpr = 1.0) -> pl.Expr:
    return register_plugin_function(
        plugin_path=_LIB,
        function_name="stats_t_std_expr",
        args=[df, loc, scale],
        is_elementwise=True,
    )

@doc_from("rustylab.stats.t.interval")
def interval(confidence: IntoExpr, df: IntoExpr, loc: IntoExpr = 0.0, scale: IntoExpr = 1.0) -> pl.Expr:
    return pl.struct(
        lower=register_plugin_function(
            plugin_path=_LIB, function_name="stats_t_interval_low_expr",
            args=[confidence, df, loc, scale], is_elementwise=True,
        ),
        upper=register_plugin_function(
            plugin_path=_LIB, function_name="stats_t_interval_high_expr",
            args=[confidence, df, loc, scale], is_elementwise=True,
        ),
    )
