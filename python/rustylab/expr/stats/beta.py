import polars as pl
from polars.plugins import register_plugin_function

from ._common import _LIB, IntoExpr, _seed_to_i64

def rvs(
    a: IntoExpr,
    b: IntoExpr,
    loc: IntoExpr = 0.0,
    scale: IntoExpr = 1.0,
    random_state: int | None = None,
    index: pl.Expr | str | None = None,
) -> pl.Expr:
    """One beta draw per row, with per-row `a`, `b`, `loc` and `scale`.

    The draw is keyed by row index, not by position in a stream, so it survives
    however Polars splits, reorders or slices the column - and it therefore does
    *not* agree with the eager `beta.rvs` for the same `random_state`.

    Inside `group_by(...).agg(...)` or `.over(...)` the default index restarts at
    0 in every group, so every group receives the same draws; pass a global
    column (e.g. one added by `with_row_index()`) as `index` to avoid that.

    With `random_state=None` the base seed is drawn once per call, so two
    identical unseeded expressions in one query may be collapsed by CSE into a
    single column.
    """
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

def pdf(x: IntoExpr, a: IntoExpr, b: IntoExpr, loc: IntoExpr = 0.0, scale: IntoExpr = 1.0) -> pl.Expr:
    return register_plugin_function(
        plugin_path=_LIB,
        function_name="stats_beta_pdf_expr",
        args=[x, a, b, loc, scale],
        is_elementwise=True,
    )

def cdf(x: IntoExpr, a: IntoExpr, b: IntoExpr, loc: IntoExpr = 0.0, scale: IntoExpr = 1.0) -> pl.Expr:
    return register_plugin_function(
        plugin_path=_LIB,
        function_name="stats_beta_cdf_expr",
        args=[x, a, b, loc, scale],
        is_elementwise=True,
    )

def sf(x: IntoExpr, a: IntoExpr, b: IntoExpr, loc: IntoExpr = 0.0, scale: IntoExpr = 1.0) -> pl.Expr:
    return register_plugin_function(
        plugin_path=_LIB,
        function_name="stats_beta_sf_expr",
        args=[x, a, b, loc, scale],
        is_elementwise=True,
    )

def ppf(q: IntoExpr, a: IntoExpr, b: IntoExpr, loc: IntoExpr = 0.0, scale: IntoExpr = 1.0) -> pl.Expr:
    return register_plugin_function(
        plugin_path=_LIB,
        function_name="stats_beta_ppf_expr",
        args=[q, a, b, loc, scale],
        is_elementwise=True,
    )

def isf(q: IntoExpr, a: IntoExpr, b: IntoExpr, loc: IntoExpr = 0.0, scale: IntoExpr = 1.0) -> pl.Expr:
    return register_plugin_function(
        plugin_path=_LIB,
        function_name="stats_beta_isf_expr",
        args=[q, a, b, loc, scale],
        is_elementwise=True,
    )

def median(a: IntoExpr, b: IntoExpr, loc: IntoExpr = 0.0, scale: IntoExpr = 1.0) -> pl.Expr:
    return register_plugin_function(
        plugin_path=_LIB,
        function_name="stats_beta_median_expr",
        args=[a, b, loc, scale],
        is_elementwise=True,
    )

def mean(a: IntoExpr, b: IntoExpr, loc: IntoExpr = 0.0, scale: IntoExpr = 1.0) -> pl.Expr:
    return register_plugin_function(
        plugin_path=_LIB,
        function_name="stats_beta_mean_expr",
        args=[a, b, loc, scale],
        is_elementwise=True,
    )

def var(a: IntoExpr, b: IntoExpr, loc: IntoExpr = 0.0, scale: IntoExpr = 1.0) -> pl.Expr:
    return register_plugin_function(
        plugin_path=_LIB,
        function_name="stats_beta_var_expr",
        args=[a, b, loc, scale],
        is_elementwise=True,
    )

def std(a: IntoExpr, b: IntoExpr, loc: IntoExpr = 0.0, scale: IntoExpr = 1.0) -> pl.Expr:
    return register_plugin_function(
        plugin_path=_LIB,
        function_name="stats_beta_std_expr",
        args=[a, b, loc, scale],
        is_elementwise=True,
    )

def interval(confidence: IntoExpr, a: IntoExpr, b: IntoExpr, loc: IntoExpr = 0.0, scale: IntoExpr = 1.0) -> pl.Expr:
    """A struct column with fields `lower` and `upper`."""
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
    