import polars as pl
from polars.plugins import register_plugin_function

from ._common import _LIB, IntoExpr, _seed_to_i64

def rvs(
    a: IntoExpr,
    loc: IntoExpr = 0.0,
    scale: IntoExpr = 1.0,
    random_state: int | None = None,
    index: pl.Expr | str | None = None,
) -> pl.Expr:
    """One gamma draw per row, with per-row `a`, `loc` and `scale`.

    Each draw is keyed by `index` - by default the row's position in the frame - so the
    result is identical under the in-memory and streaming engines and stable under
    slicing. It is *not* equal to `stats.gamma.rvs` with the same `random_state`: the
    eager form walks a sequential stream instead.

    Inside `group_by(...).agg(...)` the default index restarts at 0 for each group; pass
    a global id (`with_row_index()` before grouping) as `index` there.

    With `random_state=None`, two identical `rvs` expressions in one query are the same
    node and may be collapsed by common-subexpression elimination; give them different
    `random_state` values to get independent columns.
    """
    return register_plugin_function(
        plugin_path=_LIB,
        function_name="stats_gamma_rvs_expr",
        args=[
            a,
            loc,
            scale,
            pl.int_range(pl.len(), dtype=pl.UInt64) if index is None else index,
        ],
        kwargs={"random_state": _seed_to_i64(random_state)},
        is_elementwise=True,
    )

def pdf(x: IntoExpr, a: IntoExpr, loc: IntoExpr = 0.0, scale: IntoExpr = 1.0) -> pl.Expr:
    return register_plugin_function(
        plugin_path=_LIB,
        function_name="stats_gamma_pdf_expr",
        args=[x, a, loc, scale],
        is_elementwise=True,
    )

def cdf(x: IntoExpr, a: IntoExpr, loc: IntoExpr = 0.0, scale: IntoExpr = 1.0) -> pl.Expr:
    return register_plugin_function(
        plugin_path=_LIB,
        function_name="stats_gamma_cdf_expr",
        args=[x, a, loc, scale],
        is_elementwise=True,
    )

def sf(x: IntoExpr, a: IntoExpr, loc: IntoExpr = 0.0, scale: IntoExpr = 1.0) -> pl.Expr:
    return register_plugin_function(
        plugin_path=_LIB,
        function_name="stats_gamma_sf_expr",
        args=[x, a, loc, scale],
        is_elementwise=True,
    )

def ppf(q: IntoExpr, a: IntoExpr, loc: IntoExpr = 0.0, scale: IntoExpr = 1.0) -> pl.Expr:
    return register_plugin_function(
        plugin_path=_LIB,
        function_name="stats_gamma_ppf_expr",
        args=[q, a, loc, scale],
        is_elementwise=True,
    )

def isf(q: IntoExpr, a: IntoExpr, loc: IntoExpr = 0.0, scale: IntoExpr = 1.0) -> pl.Expr:
    return register_plugin_function(
        plugin_path=_LIB,
        function_name="stats_gamma_isf_expr",
        args=[q, a, loc, scale],
        is_elementwise=True,
    )

def median(a: IntoExpr, loc: IntoExpr = 0.0, scale: IntoExpr = 1.0) -> pl.Expr:
    return register_plugin_function(
        plugin_path=_LIB,
        function_name="stats_gamma_median_expr",
        args=[a, loc, scale],
        is_elementwise=True,
    )

def mean(a: IntoExpr, loc: IntoExpr = 0.0, scale: IntoExpr = 1.0) -> pl.Expr:
    return register_plugin_function(
        plugin_path=_LIB,
        function_name="stats_gamma_mean_expr",
        args=[a, loc, scale],
        is_elementwise=True,
    )

def var(a: IntoExpr, loc: IntoExpr = 0.0, scale: IntoExpr = 1.0) -> pl.Expr:
    return register_plugin_function(
        plugin_path=_LIB,
        function_name="stats_gamma_var_expr",
        args=[a, loc, scale],
        is_elementwise=True,
    )

def std(a: IntoExpr, loc: IntoExpr = 0.0, scale: IntoExpr = 1.0) -> pl.Expr:
    return register_plugin_function(
        plugin_path=_LIB,
        function_name="stats_gamma_std_expr",
        args=[a, loc, scale],
        is_elementwise=True,
    )

def interval(confidence: IntoExpr, a: IntoExpr, loc: IntoExpr = 0.0, scale: IntoExpr = 1.0) -> pl.Expr:
    """A struct column with fields `lower` and `upper`."""
    return pl.struct(
        lower=register_plugin_function(
            plugin_path=_LIB,
            function_name="stats_gamma_interval_low_expr",
            args=[confidence, a, loc, scale],
            is_elementwise=True,
        ),
        upper=register_plugin_function(
            plugin_path=_LIB,
            function_name="stats_gamma_interval_high_expr",
            args=[confidence, a, loc, scale],
            is_elementwise=True,
        ),
    )
