import polars as pl
from polars.plugins import register_plugin_function

from ._common import _LIB, IntoExpr, _seed_to_i64, doc_from

@doc_from("rustylab.stats.randint.rvs")
def rvs(
    low: IntoExpr,
    high: IntoExpr,
    loc: IntoExpr = 0,
    random_state: int | None = None,
    index: pl.Expr | str | None = None,
) -> pl.Expr:
    return register_plugin_function(
        plugin_path=_LIB,
        function_name="stats_randint_rvs_expr",
        args=[
            low,
            high,
            loc,
            pl.int_range(pl.len(), dtype=pl.UInt64) if index is None else index,
        ],
        kwargs={"random_state": _seed_to_i64(random_state)},
        is_elementwise=True,
    )

@doc_from("rustylab.stats.randint.pmf")
def pmf(k: IntoExpr, low: IntoExpr, high: IntoExpr, loc: IntoExpr = 0) -> pl.Expr:
    return register_plugin_function(
        plugin_path=_LIB,
        function_name="stats_randint_pmf_expr",
        args=[k, low, high, loc],
        is_elementwise=True,
    )

@doc_from("rustylab.stats.randint.cdf")
def cdf(k: IntoExpr, low: IntoExpr, high: IntoExpr, loc: IntoExpr = 0) -> pl.Expr:
    return register_plugin_function(
        plugin_path=_LIB,
        function_name="stats_randint_cdf_expr",
        args=[k, low, high, loc],
        is_elementwise=True,
    )

@doc_from("rustylab.stats.randint.sf")
def sf(k: IntoExpr, low: IntoExpr, high: IntoExpr, loc: IntoExpr = 0) -> pl.Expr:
    return register_plugin_function(
        plugin_path=_LIB,
        function_name="stats_randint_sf_expr",
        args=[k, low, high, loc],
        is_elementwise=True,
    )

@doc_from("rustylab.stats.randint.ppf")
def ppf(q: IntoExpr, low: IntoExpr, high: IntoExpr, loc: IntoExpr = 0) -> pl.Expr:
    return register_plugin_function(
        plugin_path=_LIB,
        function_name="stats_randint_ppf_expr",
        args=[q, low, high, loc],
        is_elementwise=True,
    )

@doc_from("rustylab.stats.randint.isf")
def isf(q: IntoExpr, low: IntoExpr, high: IntoExpr, loc: IntoExpr = 0) -> pl.Expr:
    return register_plugin_function(
        plugin_path=_LIB,
        function_name="stats_randint_isf_expr",
        args=[q, low, high, loc],
        is_elementwise=True,
    )

@doc_from("rustylab.stats.randint.median")
def median(low: IntoExpr, high: IntoExpr, loc: IntoExpr = 0) -> pl.Expr:
    return register_plugin_function(
        plugin_path=_LIB,
        function_name="stats_randint_median_expr",
        args=[low, high, loc],
        is_elementwise=True,
    )

@doc_from("rustylab.stats.randint.mean")
def mean(low: IntoExpr, high: IntoExpr, loc: IntoExpr = 0) -> pl.Expr:
    return register_plugin_function(
        plugin_path=_LIB,
        function_name="stats_randint_mean_expr",
        args=[low, high, loc],
        is_elementwise=True,
    )

@doc_from("rustylab.stats.randint.var")
def var(low: IntoExpr, high: IntoExpr, loc: IntoExpr = 0) -> pl.Expr:
    return register_plugin_function(
        plugin_path=_LIB,
        function_name="stats_randint_var_expr",
        args=[low, high, loc],
        is_elementwise=True,
    )

@doc_from("rustylab.stats.randint.std")
def std(low: IntoExpr, high: IntoExpr, loc: IntoExpr = 0) -> pl.Expr:
    return register_plugin_function(
        plugin_path=_LIB,
        function_name="stats_randint_std_expr",
        args=[low, high, loc],
        is_elementwise=True,
    )

@doc_from("rustylab.stats.randint.interval")
def interval(confidence: IntoExpr, low: IntoExpr, high: IntoExpr, loc: IntoExpr = 0) -> pl.Expr:
    return pl.struct(
        lower=register_plugin_function(
            plugin_path=_LIB,
            function_name="stats_randint_interval_low_expr",
            args=[confidence, low, high, loc],
            is_elementwise=True,
        ),
        upper=register_plugin_function(
            plugin_path=_LIB,
            function_name="stats_randint_interval_high_expr",
            args=[confidence, low, high, loc],
            is_elementwise=True,
        ),
    )
