import polars as pl
from polars.plugins import register_plugin_function

from ._common import _LIB, IntoExpr, _seed_to_i64

def rvs(
    loc: IntoExpr = 0.0,
    scale: IntoExpr = 1.0,
    random_state: int | None = None,
    index: pl.Expr | str | None = None,
) -> pl.Expr:
    """One uniform draw per row, with per-row `loc` and `scale`.

    Each draw is keyed by `index` - by default the row's position in the frame - so the
    result is identical under the in-memory and streaming engines and stable under
    slicing. It is *not* equal to `stats.uniform.rvs` with the same `random_state`: the
    eager form walks a sequential stream instead.

    Inside `group_by(...).agg(...)` the default index restarts at 0 for each group; pass
    a global id (`with_row_index()` before grouping) as `index` there.

    With `random_state=None`, two identical `rvs` expressions in one query are the same
    node and may be collapsed by common-subexpression elimination; give them different
    `random_state` values to get independent columns.
    """
    return register_plugin_function(
        plugin_path=_LIB,
        function_name="stats_uniform_rvs_expr",
        args=[
            loc,
            scale,
            pl.int_range(pl.len(), dtype=pl.UInt64) if index is None else index,
        ],
        kwargs={"random_state": _seed_to_i64(random_state)},
        is_elementwise=True,
    )

def pdf(x: IntoExpr, loc: IntoExpr = 0.0, scale: IntoExpr = 1.0) -> pl.Expr:
    return register_plugin_function(
        plugin_path=_LIB,
        function_name="stats_uniform_pdf_expr",
        args=[x, loc, scale],
        is_elementwise=True,
    )

def cdf(x: IntoExpr, loc: IntoExpr = 0.0, scale: IntoExpr = 1.0) -> pl.Expr:
    return register_plugin_function(
        plugin_path=_LIB,
        function_name="stats_uniform_cdf_expr",
        args=[x, loc, scale],
        is_elementwise=True,
    )

def sf(x: IntoExpr, loc: IntoExpr = 0.0, scale: IntoExpr = 1.0) -> pl.Expr:
    return register_plugin_function(
        plugin_path=_LIB,
        function_name="stats_uniform_sf_expr",
        args=[x, loc, scale],
        is_elementwise=True,
    )

def ppf(q: IntoExpr, loc: IntoExpr = 0.0, scale: IntoExpr = 1.0) -> pl.Expr:
    return register_plugin_function(
        plugin_path=_LIB,
        function_name="stats_uniform_ppf_expr",
        args=[q, loc, scale],
        is_elementwise=True,
    )

def isf(q: IntoExpr, loc: IntoExpr = 0.0, scale: IntoExpr = 1.0) -> pl.Expr:
    return register_plugin_function(
        plugin_path=_LIB,
        function_name="stats_uniform_isf_expr",
        args=[q, loc, scale],
        is_elementwise=True,
    )

def median(loc: IntoExpr = 0.0, scale: IntoExpr = 1.0) -> pl.Expr:
    return register_plugin_function(
        plugin_path=_LIB,
        function_name="stats_uniform_median_expr",
        args=[loc, scale],
        is_elementwise=True,
    )

def mean(loc: IntoExpr = 0.0, scale: IntoExpr = 1.0) -> pl.Expr:
    return register_plugin_function(
        plugin_path=_LIB,
        function_name="stats_uniform_mean_expr",
        args=[loc, scale],
        is_elementwise=True,
    )

def var(loc: IntoExpr = 0.0, scale: IntoExpr = 1.0) -> pl.Expr:
    return register_plugin_function(
        plugin_path=_LIB,
        function_name="stats_uniform_var_expr",
        args=[loc, scale],
        is_elementwise=True,
    )

def std(loc: IntoExpr = 0.0, scale: IntoExpr = 1.0) -> pl.Expr:
    return register_plugin_function(
        plugin_path=_LIB,
        function_name="stats_uniform_std_expr",
        args=[loc, scale],
        is_elementwise=True,
    )

def interval(confidence: IntoExpr, loc: IntoExpr = 0.0, scale: IntoExpr = 1.0) -> pl.Expr:
    """A struct column with fields `lower` and `upper`."""
    return pl.struct(
        lower=register_plugin_function(
            plugin_path=_LIB,
            function_name="stats_uniform_interval_low_expr",
            args=[confidence, loc, scale],
            is_elementwise=True,
        ),
        upper=register_plugin_function(
            plugin_path=_LIB,
            function_name="stats_uniform_interval_high_expr",
            args=[confidence, loc, scale],
            is_elementwise=True,
        ),
    )
