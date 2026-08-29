import polars as pl
from polars.plugins import register_plugin_function

from ._common import _LIB, IntoExpr, _seed_to_i64, doc_from

@doc_from("rustylab.stats.poisson.rvs")
def rvs(
    mu: IntoExpr,
    loc: IntoExpr = 0,
    random_state: int | None = None,
    index: pl.Expr | str | None = None,
) -> pl.Expr:
    return register_plugin_function(
        plugin_path=_LIB,
        function_name="stats_poisson_rvs_expr",
        args=[
            mu,
            loc,
            pl.int_range(pl.len(), dtype=pl.UInt64) if index is None else index,
        ],
        kwargs={"random_state": _seed_to_i64(random_state)},
        is_elementwise=True,
    )

@doc_from("rustylab.stats.poisson.pmf")
def pmf(k: IntoExpr, mu: IntoExpr, loc: IntoExpr = 0) -> pl.Expr:
    return register_plugin_function(
        plugin_path=_LIB,
        function_name="stats_poisson_pmf_expr",
        args=[k, mu, loc],
        is_elementwise=True,
    )

@doc_from("rustylab.stats.poisson.cdf")
def cdf(k: IntoExpr, mu: IntoExpr, loc: IntoExpr = 0) -> pl.Expr:
    return register_plugin_function(
        plugin_path=_LIB,
        function_name="stats_poisson_cdf_expr",
        args=[k, mu, loc],
        is_elementwise=True,
    )

@doc_from("rustylab.stats.poisson.sf")
def sf(k: IntoExpr, mu: IntoExpr, loc: IntoExpr = 0) -> pl.Expr:
    return register_plugin_function(
        plugin_path=_LIB,
        function_name="stats_poisson_sf_expr",
        args=[k, mu, loc],
        is_elementwise=True,
    )

@doc_from("rustylab.stats.poisson.ppf")
def ppf(q: IntoExpr, mu: IntoExpr, loc: IntoExpr = 0) -> pl.Expr:
    return register_plugin_function(
        plugin_path=_LIB,
        function_name="stats_poisson_ppf_expr",
        args=[q, mu, loc],
        is_elementwise=True,
    )

@doc_from("rustylab.stats.poisson.isf")
def isf(q: IntoExpr, mu: IntoExpr, loc: IntoExpr = 0) -> pl.Expr:
    return register_plugin_function(
        plugin_path=_LIB,
        function_name="stats_poisson_isf_expr",
        args=[q, mu, loc],
        is_elementwise=True,
    )

@doc_from("rustylab.stats.poisson.median")
def median(mu: IntoExpr, loc: IntoExpr = 0) -> pl.Expr:
    return register_plugin_function(
        plugin_path=_LIB,
        function_name="stats_poisson_median_expr",
        args=[mu, loc],
        is_elementwise=True,
    )

@doc_from("rustylab.stats.poisson.mean")
def mean(mu: IntoExpr, loc: IntoExpr = 0) -> pl.Expr:
    return register_plugin_function(
        plugin_path=_LIB,
        function_name="stats_poisson_mean_expr",
        args=[mu, loc],
        is_elementwise=True,
    )

@doc_from("rustylab.stats.poisson.var")
def var(mu: IntoExpr, loc: IntoExpr = 0) -> pl.Expr:
    return register_plugin_function(
        plugin_path=_LIB,
        function_name="stats_poisson_var_expr",
        args=[mu, loc],
        is_elementwise=True,
    )

@doc_from("rustylab.stats.poisson.std")
def std(mu: IntoExpr, loc: IntoExpr = 0) -> pl.Expr:
    return register_plugin_function(
        plugin_path=_LIB,
        function_name="stats_poisson_std_expr",
        args=[mu, loc],
        is_elementwise=True,
    )

@doc_from("rustylab.stats.poisson.interval")
def interval(confidence: IntoExpr, mu: IntoExpr, loc: IntoExpr = 0) -> pl.Expr:
    return pl.struct(
        lower=register_plugin_function(
            plugin_path=_LIB,
            function_name="stats_poisson_interval_low_expr",
            args=[confidence, mu, loc],
            is_elementwise=True,
        ),
        upper=register_plugin_function(
            plugin_path=_LIB,
            function_name="stats_poisson_interval_high_expr",
            args=[confidence, mu, loc],
            is_elementwise=True,
        ),
    )
