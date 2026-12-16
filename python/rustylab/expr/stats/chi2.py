import polars as pl
from polars.plugins import register_plugin_function

from ._common import _LIB, IntoExpr, _seed_to_i64, doc_from

@doc_from("rustylab.stats.chi2.rvs")
def rvs(
    df: IntoExpr,
    loc: IntoExpr = 0.0,
    scale: IntoExpr = 1.0,
    random_state: int | None = None,
    index: pl.Expr | str | None = None,
) -> pl.Expr:
    return register_plugin_function(
        plugin_path=_LIB,
        function_name="stats_chi2_rvs_expr",
        args=[
            df,
            loc,
            scale,
            pl.int_range(pl.len(), dtype=pl.UInt64) if index is None else index,
        ],
        kwargs={"random_state": _seed_to_i64(random_state)},
        is_elementwise=True,
    )

@doc_from("rustylab.stats.chi2.pdf")
def pdf(x: IntoExpr, df: IntoExpr, loc: IntoExpr = 0.0, scale: IntoExpr = 1.0) -> pl.Expr:
    return register_plugin_function(
        plugin_path=_LIB,
        function_name="stats_chi2_pdf_expr",
        args=[x, df, loc, scale],
        is_elementwise=True,
    )

@doc_from("rustylab.stats.chi2.cdf")
def cdf(x: IntoExpr, df: IntoExpr, loc: IntoExpr = 0.0, scale: IntoExpr = 1.0) -> pl.Expr:
    return register_plugin_function(
        plugin_path=_LIB,
        function_name="stats_chi2_cdf_expr",
        args=[x, df, loc, scale],
        is_elementwise=True,
    )

@doc_from("rustylab.stats.chi2.sf")
def sf(x: IntoExpr, df: IntoExpr, loc: IntoExpr = 0.0, scale: IntoExpr = 1.0) -> pl.Expr:
    return register_plugin_function(
        plugin_path=_LIB,
        function_name="stats_chi2_sf_expr",
        args=[x, df, loc, scale],
        is_elementwise=True,
    )

@doc_from("rustylab.stats.chi2.ppf")
def ppf(q: IntoExpr, df: IntoExpr, loc: IntoExpr = 0.0, scale: IntoExpr = 1.0) -> pl.Expr:
    return register_plugin_function(
        plugin_path=_LIB,
        function_name="stats_chi2_ppf_expr",
        args=[q, df, loc, scale],
        is_elementwise=True,
    )

@doc_from("rustylab.stats.chi2.isf")
def isf(q: IntoExpr, df: IntoExpr, loc: IntoExpr = 0.0, scale: IntoExpr = 1.0) -> pl.Expr:
    return register_plugin_function(
        plugin_path=_LIB,
        function_name="stats_chi2_isf_expr",
        args=[q, df, loc, scale],
        is_elementwise=True,
    )

@doc_from("rustylab.stats.chi2.median")
def median(df: IntoExpr, loc: IntoExpr = 0.0, scale: IntoExpr = 1.0) -> pl.Expr:
    return register_plugin_function(
        plugin_path=_LIB,
        function_name="stats_chi2_median_expr",
        args=[df, loc, scale],
        is_elementwise=True,
    )

@doc_from("rustylab.stats.chi2.mean")
def mean(df: IntoExpr, loc: IntoExpr = 0.0, scale: IntoExpr = 1.0) -> pl.Expr:
    return register_plugin_function(
        plugin_path=_LIB,
        function_name="stats_chi2_mean_expr",
        args=[df, loc, scale],
        is_elementwise=True,
    )

@doc_from("rustylab.stats.chi2.var")
def var(df: IntoExpr, loc: IntoExpr = 0.0, scale: IntoExpr = 1.0) -> pl.Expr:
    return register_plugin_function(
        plugin_path=_LIB,
        function_name="stats_chi2_var_expr",
        args=[df, loc, scale],
        is_elementwise=True,
    )

@doc_from("rustylab.stats.chi2.std")
def std(df: IntoExpr, loc: IntoExpr = 0.0, scale: IntoExpr = 1.0) -> pl.Expr:
    return register_plugin_function(
        plugin_path=_LIB,
        function_name="stats_chi2_std_expr",
        args=[df, loc, scale],
        is_elementwise=True,
    )

@doc_from("rustylab.stats.chi2.interval")
def interval(confidence: IntoExpr, df: IntoExpr, loc: IntoExpr = 0.0, scale: IntoExpr = 1.0) -> pl.Expr:
    return pl.struct(
        lower=register_plugin_function(
            plugin_path=_LIB, function_name="stats_chi2_interval_low_expr",
            args=[confidence, df, loc, scale], is_elementwise=True,
        ),
        upper=register_plugin_function(
            plugin_path=_LIB, function_name="stats_chi2_interval_high_expr",
            args=[confidence, df, loc, scale], is_elementwise=True,
        ),
    )
