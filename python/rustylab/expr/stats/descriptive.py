import polars as pl
from polars.plugins import register_plugin_function

from ._common import _LIB, IntoExpr, doc_from

# `sum`, `len`, `min` and `max` shadow the builtins inside this module, the way `pl.sum`,
# `pl.len`, `pl.min` and `pl.max` do; nothing below calls any of them.

@doc_from("rustylab.stats.descriptive.len")
def len(a: IntoExpr, nan_policy: str = "propagate") -> pl.Expr:
    return register_plugin_function(
        plugin_path=_LIB,
        function_name="stats_descriptive_len_expr",
        args=[a],
        kwargs={"nan_policy": nan_policy},
        is_elementwise=False,
        returns_scalar=True,
    )

@doc_from("rustylab.stats.descriptive.sum")
def sum(a: IntoExpr, nan_policy: str = "propagate") -> pl.Expr:
    return register_plugin_function(
        plugin_path=_LIB,
        function_name="stats_descriptive_sum_expr",
        args=[a],
        kwargs={"nan_policy": nan_policy},
        is_elementwise=False,
        returns_scalar=True,
    )

@doc_from("rustylab.stats.descriptive.mean")
def mean(a: IntoExpr, nan_policy: str = "propagate") -> pl.Expr:
    return register_plugin_function(
        plugin_path=_LIB,
        function_name="stats_descriptive_mean_expr",
        args=[a],
        kwargs={"nan_policy": nan_policy},
        is_elementwise=False,
        returns_scalar=True,
    )

@doc_from("rustylab.stats.descriptive.var")
def var(a: IntoExpr, ddof: int = 0, nan_policy: str = "propagate") -> pl.Expr:
    return register_plugin_function(
        plugin_path=_LIB,
        function_name="stats_descriptive_var_expr",
        args=[a],
        kwargs={"ddof": ddof, "nan_policy": nan_policy},
        is_elementwise=False,
        returns_scalar=True,
    )

@doc_from("rustylab.stats.descriptive.std")
def std(a: IntoExpr, ddof: int = 0, nan_policy: str = "propagate") -> pl.Expr:
    return register_plugin_function(
        plugin_path=_LIB,
        function_name="stats_descriptive_std_expr",
        args=[a],
        kwargs={"ddof": ddof, "nan_policy": nan_policy},
        is_elementwise=False,
        returns_scalar=True,
    )

@doc_from("rustylab.stats.descriptive.quantile")
def quantile(
    a: IntoExpr,
    q: float,
    method: str = "linear",
    nan_policy: str = "propagate",
) -> pl.Expr:
    return register_plugin_function(
        plugin_path=_LIB,
        function_name="stats_descriptive_quantile_expr",
        args=[a],
        kwargs={"q": q, "method": method, "nan_policy": nan_policy},
        is_elementwise=False,
        returns_scalar=True,
    )

@doc_from("rustylab.stats.descriptive.median")
def median(a: IntoExpr, nan_policy: str = "propagate") -> pl.Expr:
    return register_plugin_function(
        plugin_path=_LIB,
        function_name="stats_descriptive_median_expr",
        args=[a],
        kwargs={"nan_policy": nan_policy},
        is_elementwise=False,
        returns_scalar=True,
    )

@doc_from("rustylab.stats.descriptive.min")
def min(a: IntoExpr, nan_policy: str = "propagate") -> pl.Expr:
    return register_plugin_function(
        plugin_path=_LIB,
        function_name="stats_descriptive_min_expr",
        args=[a],
        kwargs={"nan_policy": nan_policy},
        is_elementwise=False,
        returns_scalar=True,
    )

@doc_from("rustylab.stats.descriptive.max")
def max(a: IntoExpr, nan_policy: str = "propagate") -> pl.Expr:
    return register_plugin_function(
        plugin_path=_LIB,
        function_name="stats_descriptive_max_expr",
        args=[a],
        kwargs={"nan_policy": nan_policy},
        is_elementwise=False,
        returns_scalar=True,
    )
