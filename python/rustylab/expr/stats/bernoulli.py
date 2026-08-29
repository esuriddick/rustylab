import polars as pl
from polars.plugins import register_plugin_function

from ._common import _LIB, IntoExpr, _seed_to_i64, doc_from

@doc_from("rustylab.stats.bernoulli.rvs")
def rvs(
    p: IntoExpr,
    loc: IntoExpr = 0,
    random_state: int | None = None,
    index: pl.Expr | str | None = None,
) -> pl.Expr:
    return register_plugin_function(
        plugin_path=_LIB,
        function_name="stats_bernoulli_rvs_expr",
        args=[
            p,
            loc,
            pl.int_range(pl.len(), dtype=pl.UInt64) if index is None else index,
        ],
        kwargs={"random_state": _seed_to_i64(random_state)},
        is_elementwise=True,
    )

@doc_from("rustylab.stats.bernoulli.pmf")
def pmf(k: IntoExpr, p: IntoExpr, loc: IntoExpr = 0) -> pl.Expr:
    return register_plugin_function(
        plugin_path=_LIB,
        function_name="stats_bernoulli_pmf_expr",
        args=[k, p, loc],
        is_elementwise=True,
    )

@doc_from("rustylab.stats.bernoulli.cdf")
def cdf(k: IntoExpr, p: IntoExpr, loc: IntoExpr = 0) -> pl.Expr:
    return register_plugin_function(
        plugin_path=_LIB,
        function_name="stats_bernoulli_cdf_expr",
        args=[k, p, loc],
        is_elementwise=True,
    )

@doc_from("rustylab.stats.bernoulli.sf")
def sf(k: IntoExpr, p: IntoExpr, loc: IntoExpr = 0) -> pl.Expr:
    return register_plugin_function(
        plugin_path=_LIB,
        function_name="stats_bernoulli_sf_expr",
        args=[k, p, loc],
        is_elementwise=True,
    )

@doc_from("rustylab.stats.bernoulli.ppf")
def ppf(q: IntoExpr, p: IntoExpr, loc: IntoExpr = 0) -> pl.Expr:
    return register_plugin_function(
        plugin_path=_LIB,
        function_name="stats_bernoulli_ppf_expr",
        args=[q, p, loc],
        is_elementwise=True,
    )

@doc_from("rustylab.stats.bernoulli.isf")
def isf(q: IntoExpr, p: IntoExpr, loc: IntoExpr = 0) -> pl.Expr:
    return register_plugin_function(
        plugin_path=_LIB,
        function_name="stats_bernoulli_isf_expr",
        args=[q, p, loc],
        is_elementwise=True,
    )

@doc_from("rustylab.stats.bernoulli.median")
def median(p: IntoExpr, loc: IntoExpr = 0) -> pl.Expr:
    return register_plugin_function(
        plugin_path=_LIB,
        function_name="stats_bernoulli_median_expr",
        args=[p, loc],
        is_elementwise=True,
    )

@doc_from("rustylab.stats.bernoulli.mean")
def mean(p: IntoExpr, loc: IntoExpr = 0) -> pl.Expr:
    return register_plugin_function(
        plugin_path=_LIB,
        function_name="stats_bernoulli_mean_expr",
        args=[p, loc],
        is_elementwise=True,
    )

@doc_from("rustylab.stats.bernoulli.var")
def var(p: IntoExpr, loc: IntoExpr = 0) -> pl.Expr:
    return register_plugin_function(
        plugin_path=_LIB,
        function_name="stats_bernoulli_var_expr",
        args=[p, loc],
        is_elementwise=True,
    )

@doc_from("rustylab.stats.bernoulli.std")
def std(p: IntoExpr, loc: IntoExpr = 0) -> pl.Expr:
    return register_plugin_function(
        plugin_path=_LIB,
        function_name="stats_bernoulli_std_expr",
        args=[p, loc],
        is_elementwise=True,
    )

@doc_from("rustylab.stats.bernoulli.interval")
def interval(confidence: IntoExpr, p: IntoExpr, loc: IntoExpr = 0) -> pl.Expr:
    return pl.struct(
        lower=register_plugin_function(
            plugin_path=_LIB,
            function_name="stats_bernoulli_interval_low_expr",
            args=[confidence, p, loc],
            is_elementwise=True,
        ),
        upper=register_plugin_function(
            plugin_path=_LIB,
            function_name="stats_bernoulli_interval_high_expr",
            args=[confidence, p, loc],
            is_elementwise=True,
        ),
    )
