import polars as pl
from polars.plugins import register_plugin_function

from ._common import _LIB, IntoExpr, _seed_to_i64, doc_from

@doc_from("rustylab.stats.beta.rvs")
def rvs(
    a: IntoExpr,
    b: IntoExpr,
    loc: IntoExpr = 0.0,
    scale: IntoExpr = 1.0,
    random_state: int | None = None,
    index: pl.Expr | str | None = None,
) -> pl.Expr:
    return register_plugin_function(
        plugin_path=_LIB,
        function_name="stats_beta_rvs_expr",
        args=[
            a,
            b,
            loc,
            scale,
            pl.int_range(pl.len(), dtype=pl.UInt64) if index is None else index,
        ],
        kwargs={"random_state": _seed_to_i64(random_state)},
        is_elementwise=True,
    )

@doc_from("rustylab.stats.beta.pdf")
def pdf(x: IntoExpr, a: IntoExpr, b: IntoExpr, loc: IntoExpr = 0.0, scale: IntoExpr = 1.0) -> pl.Expr:
    return register_plugin_function(
        plugin_path=_LIB,
        function_name="stats_beta_pdf_expr",
        args=[x, a, b, loc, scale],
        is_elementwise=True,
    )

@doc_from("rustylab.stats.beta.cdf")
def cdf(x: IntoExpr, a: IntoExpr, b: IntoExpr, loc: IntoExpr = 0.0, scale: IntoExpr = 1.0) -> pl.Expr:
    return register_plugin_function(
        plugin_path=_LIB,
        function_name="stats_beta_cdf_expr",
        args=[x, a, b, loc, scale],
        is_elementwise=True,
    )

@doc_from("rustylab.stats.beta.sf")
def sf(x: IntoExpr, a: IntoExpr, b: IntoExpr, loc: IntoExpr = 0.0, scale: IntoExpr = 1.0) -> pl.Expr:
    return register_plugin_function(
        plugin_path=_LIB,
        function_name="stats_beta_sf_expr",
        args=[x, a, b, loc, scale],
        is_elementwise=True,
    )

@doc_from("rustylab.stats.beta.ppf")
def ppf(q: IntoExpr, a: IntoExpr, b: IntoExpr, loc: IntoExpr = 0.0, scale: IntoExpr = 1.0) -> pl.Expr:
    return register_plugin_function(
        plugin_path=_LIB,
        function_name="stats_beta_ppf_expr",
        args=[q, a, b, loc, scale],
        is_elementwise=True,
    )

@doc_from("rustylab.stats.beta.isf")
def isf(q: IntoExpr, a: IntoExpr, b: IntoExpr, loc: IntoExpr = 0.0, scale: IntoExpr = 1.0) -> pl.Expr:
    return register_plugin_function(
        plugin_path=_LIB,
        function_name="stats_beta_isf_expr",
        args=[q, a, b, loc, scale],
        is_elementwise=True,
    )

@doc_from("rustylab.stats.beta.median")
def median(a: IntoExpr, b: IntoExpr, loc: IntoExpr = 0.0, scale: IntoExpr = 1.0) -> pl.Expr:
    return register_plugin_function(
        plugin_path=_LIB,
        function_name="stats_beta_median_expr",
        args=[a, b, loc, scale],
        is_elementwise=True,
    )

@doc_from("rustylab.stats.beta.mean")
def mean(a: IntoExpr, b: IntoExpr, loc: IntoExpr = 0.0, scale: IntoExpr = 1.0) -> pl.Expr:
    return register_plugin_function(
        plugin_path=_LIB,
        function_name="stats_beta_mean_expr",
        args=[a, b, loc, scale],
        is_elementwise=True,
    )

@doc_from("rustylab.stats.beta.var")
def var(a: IntoExpr, b: IntoExpr, loc: IntoExpr = 0.0, scale: IntoExpr = 1.0) -> pl.Expr:
    return register_plugin_function(
        plugin_path=_LIB,
        function_name="stats_beta_var_expr",
        args=[a, b, loc, scale],
        is_elementwise=True,
    )

@doc_from("rustylab.stats.beta.std")
def std(a: IntoExpr, b: IntoExpr, loc: IntoExpr = 0.0, scale: IntoExpr = 1.0) -> pl.Expr:
    return register_plugin_function(
        plugin_path=_LIB,
        function_name="stats_beta_std_expr",
        args=[a, b, loc, scale],
        is_elementwise=True,
    )

@doc_from("rustylab.stats.beta.interval")
def interval(confidence: IntoExpr, a: IntoExpr, b: IntoExpr, loc: IntoExpr = 0.0, scale: IntoExpr = 1.0) -> pl.Expr:
    return pl.struct(
        lower=register_plugin_function(
            plugin_path=_LIB, function_name="stats_beta_interval_low_expr",
            args=[confidence, a, b, loc, scale], is_elementwise=True,
        ),
        upper=register_plugin_function(
            plugin_path=_LIB, function_name="stats_beta_interval_high_expr",
            args=[confidence, a, b, loc, scale], is_elementwise=True,
        ),
    )
    