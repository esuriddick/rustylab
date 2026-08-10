import polars as pl
from polars.plugins import register_plugin_function

from ._common import _LIB, IntoExpr, _seed_to_i64

def rvs(
    low: IntoExpr,
    high: IntoExpr,
    loc: IntoExpr = 0,
    random_state: int | None = None,
    index: pl.Expr | str | None = None,
) -> pl.Expr:
    """One discrete uniform draw per row, with per-row `low`, `high` and `loc`.

    Each draw is keyed by `index` - by default the row's position in the frame - so the
    result is identical under the in-memory and streaming engines and stable under
    slicing. It is *not* equal to `stats.randint.rvs` with the same `random_state`: the
    eager form walks a sequential stream instead.

    Inside `group_by(...).agg(...)` the default index restarts at 0 for each group; pass
    a global id (`with_row_index()` before grouping) as `index` there.

    With `random_state=None`, two identical `rvs` expressions in one query are the same
    node and may be collapsed by common-subexpression elimination; give them different
    `random_state` values to get independent columns.
    """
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

def pmf(k: IntoExpr, low: IntoExpr, high: IntoExpr, loc: IntoExpr = 0) -> pl.Expr:
    return register_plugin_function(
        plugin_path=_LIB,
        function_name="stats_randint_pmf_expr",
        args=[k, low, high, loc],
        is_elementwise=True,
    )

def cdf(k: IntoExpr, low: IntoExpr, high: IntoExpr, loc: IntoExpr = 0) -> pl.Expr:
    return register_plugin_function(
        plugin_path=_LIB,
        function_name="stats_randint_cdf_expr",
        args=[k, low, high, loc],
        is_elementwise=True,
    )

def sf(k: IntoExpr, low: IntoExpr, high: IntoExpr, loc: IntoExpr = 0) -> pl.Expr:
    return register_plugin_function(
        plugin_path=_LIB,
        function_name="stats_randint_sf_expr",
        args=[k, low, high, loc],
        is_elementwise=True,
    )

def ppf(q: IntoExpr, low: IntoExpr, high: IntoExpr, loc: IntoExpr = 0) -> pl.Expr:
    return register_plugin_function(
        plugin_path=_LIB,
        function_name="stats_randint_ppf_expr",
        args=[q, low, high, loc],
        is_elementwise=True,
    )

def isf(q: IntoExpr, low: IntoExpr, high: IntoExpr, loc: IntoExpr = 0) -> pl.Expr:
    return register_plugin_function(
        plugin_path=_LIB,
        function_name="stats_randint_isf_expr",
        args=[q, low, high, loc],
        is_elementwise=True,
    )

def median(low: IntoExpr, high: IntoExpr, loc: IntoExpr = 0) -> pl.Expr:
    return register_plugin_function(
        plugin_path=_LIB,
        function_name="stats_randint_median_expr",
        args=[low, high, loc],
        is_elementwise=True,
    )

def mean(low: IntoExpr, high: IntoExpr, loc: IntoExpr = 0) -> pl.Expr:
    return register_plugin_function(
        plugin_path=_LIB,
        function_name="stats_randint_mean_expr",
        args=[low, high, loc],
        is_elementwise=True,
    )

def var(low: IntoExpr, high: IntoExpr, loc: IntoExpr = 0) -> pl.Expr:
    return register_plugin_function(
        plugin_path=_LIB,
        function_name="stats_randint_var_expr",
        args=[low, high, loc],
        is_elementwise=True,
    )

def std(low: IntoExpr, high: IntoExpr, loc: IntoExpr = 0) -> pl.Expr:
    return register_plugin_function(
        plugin_path=_LIB,
        function_name="stats_randint_std_expr",
        args=[low, high, loc],
        is_elementwise=True,
    )

def interval(confidence: IntoExpr, low: IntoExpr, high: IntoExpr, loc: IntoExpr = 0) -> pl.Expr:
    """A struct column with fields `lower` and `upper`."""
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
