import polars as pl
from polars.plugins import register_plugin_function

from ._common import _LIB, IntoExpr, _seed_to_i64, doc_from

@doc_from("rustylab.stats.binom.rvs")
def rvs(
    n: IntoExpr,
    p: IntoExpr,
    loc: IntoExpr = 0,
    random_state: int | None = None,
    index: pl.Expr | str | None = None,
) -> pl.Expr:
    return register_plugin_function(
        plugin_path=_LIB,
        function_name="stats_binom_rvs_expr",
        args=[
            n,
            p,
            loc,
            pl.int_range(pl.len(), dtype=pl.UInt64) if index is None else index,
        ],
        kwargs={"random_state": _seed_to_i64(random_state)},
        is_elementwise=True,
    )

@doc_from("rustylab.stats.binom.pmf")
def pmf(k: IntoExpr, n: IntoExpr, p: IntoExpr, loc: IntoExpr = 0) -> pl.Expr:
    return register_plugin_function(
        plugin_path=_LIB,
        function_name="stats_binom_pmf_expr",
        args=[k, n, p, loc],
        is_elementwise=True,
    )

@doc_from("rustylab.stats.binom.cdf")
def cdf(k: IntoExpr, n: IntoExpr, p: IntoExpr, loc: IntoExpr = 0) -> pl.Expr:
    return register_plugin_function(
        plugin_path=_LIB,
        function_name="stats_binom_cdf_expr",
        args=[k, n, p, loc],
        is_elementwise=True,
    )

@doc_from("rustylab.stats.binom.sf")
def sf(k: IntoExpr, n: IntoExpr, p: IntoExpr, loc: IntoExpr = 0) -> pl.Expr:
    return register_plugin_function(
        plugin_path=_LIB,
        function_name="stats_binom_sf_expr",
        args=[k, n, p, loc],
        is_elementwise=True,
    )

@doc_from("rustylab.stats.binom.ppf")
def ppf(q: IntoExpr, n: IntoExpr, p: IntoExpr, loc: IntoExpr = 0) -> pl.Expr:
    return register_plugin_function(
        plugin_path=_LIB,
        function_name="stats_binom_ppf_expr",
        args=[q, n, p, loc],
        is_elementwise=True,
    )

@doc_from("rustylab.stats.binom.isf")
def isf(q: IntoExpr, n: IntoExpr, p: IntoExpr, loc: IntoExpr = 0) -> pl.Expr:
    return register_plugin_function(
        plugin_path=_LIB,
        function_name="stats_binom_isf_expr",
        args=[q, n, p, loc],
        is_elementwise=True,
    )

@doc_from("rustylab.stats.binom.median")
def median(n: IntoExpr, p: IntoExpr, loc: IntoExpr = 0) -> pl.Expr:
    return register_plugin_function(
        plugin_path=_LIB,
        function_name="stats_binom_median_expr",
        args=[n, p, loc],
        is_elementwise=True,
    )

@doc_from("rustylab.stats.binom.mean")
def mean(n: IntoExpr, p: IntoExpr, loc: IntoExpr = 0) -> pl.Expr:
    return register_plugin_function(
        plugin_path=_LIB,
        function_name="stats_binom_mean_expr",
        args=[n, p, loc],
        is_elementwise=True,
    )

@doc_from("rustylab.stats.binom.var")
def var(n: IntoExpr, p: IntoExpr, loc: IntoExpr = 0) -> pl.Expr:
    return register_plugin_function(
        plugin_path=_LIB,
        function_name="stats_binom_var_expr",
        args=[n, p, loc],
        is_elementwise=True,
    )

@doc_from("rustylab.stats.binom.std")
def std(n: IntoExpr, p: IntoExpr, loc: IntoExpr = 0) -> pl.Expr:
    return register_plugin_function(
        plugin_path=_LIB,
        function_name="stats_binom_std_expr",
        args=[n, p, loc],
        is_elementwise=True,
    )

@doc_from("rustylab.stats.binom.interval")
def interval(confidence: IntoExpr, n: IntoExpr, p: IntoExpr, loc: IntoExpr = 0) -> pl.Expr:
    return pl.struct(
        lower=register_plugin_function(
            plugin_path=_LIB,
            function_name="stats_binom_interval_low_expr",
            args=[confidence, n, p, loc],
            is_elementwise=True,
        ),
        upper=register_plugin_function(
            plugin_path=_LIB,
            function_name="stats_binom_interval_high_expr",
            args=[confidence, n, p, loc],
            is_elementwise=True,
        ),
    )