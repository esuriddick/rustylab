import polars as pl
from polars.plugins import register_plugin_function

from ._common import _LIB, IntoExpr, _seed_to_i64

def rvs(
    dfn: IntoExpr,
    dfd: IntoExpr,
    loc: IntoExpr = 0.0,
    scale: IntoExpr = 1.0,
    random_state: int | None = None,
    index: pl.Expr | str | None = None,
) -> pl.Expr:
    """One F draw per row, with per-row `dfn`, `dfd`, `loc` and `scale`.

    The draw is keyed by row index, not by position in a stream, so it survives
    however Polars splits, reorders or slices the column - and it therefore does
    *not* agree with the eager `f.rvs` for the same `random_state`.

    Inside `group_by(...).agg(...)` or `.over(...)` the default index restarts at
    0 in every group, so every group receives the same draws; pass a global
    column (e.g. one added by `with_row_index()`) as `index` to avoid that.

    With `random_state=None` the base seed is drawn once per call, so two
    identical unseeded expressions in one query may be collapsed by CSE into a
    single column.
    """
    return register_plugin_function(
        plugin_path=_LIB,
        function_name="stats_f_rvs_expr",
        args=[
            dfn,
            dfd,
            loc,
            scale,
            pl.int_range(pl.len(), dtype=pl.UInt64) if index is None else index,
        ],
        kwargs={"random_state": _seed_to_i64(random_state)},
        is_elementwise=True,
    )

def pdf(x: IntoExpr, dfn: IntoExpr, dfd: IntoExpr, loc: IntoExpr = 0.0, scale: IntoExpr = 1.0) -> pl.Expr:
    return register_plugin_function(
        plugin_path=_LIB,
        function_name="stats_f_pdf_expr",
        args=[x, dfn, dfd, loc, scale],
        is_elementwise=True,
    )

def cdf(x: IntoExpr, dfn: IntoExpr, dfd: IntoExpr, loc: IntoExpr = 0.0, scale: IntoExpr = 1.0) -> pl.Expr:
    return register_plugin_function(
        plugin_path=_LIB,
        function_name="stats_f_cdf_expr",
        args=[x, dfn, dfd, loc, scale],
        is_elementwise=True,
    )

def sf(x: IntoExpr, dfn: IntoExpr, dfd: IntoExpr, loc: IntoExpr = 0.0, scale: IntoExpr = 1.0) -> pl.Expr:
    return register_plugin_function(
        plugin_path=_LIB,
        function_name="stats_f_sf_expr",
        args=[x, dfn, dfd, loc, scale],
        is_elementwise=True,
    )

def ppf(q: IntoExpr, dfn: IntoExpr, dfd: IntoExpr, loc: IntoExpr = 0.0, scale: IntoExpr = 1.0) -> pl.Expr:
    return register_plugin_function(
        plugin_path=_LIB,
        function_name="stats_f_ppf_expr",
        args=[q, dfn, dfd, loc, scale],
        is_elementwise=True,
    )

def isf(q: IntoExpr, dfn: IntoExpr, dfd: IntoExpr, loc: IntoExpr = 0.0, scale: IntoExpr = 1.0) -> pl.Expr:
    return register_plugin_function(
        plugin_path=_LIB,
        function_name="stats_f_isf_expr",
        args=[q, dfn, dfd, loc, scale],
        is_elementwise=True,
    )

def median(dfn: IntoExpr, dfd: IntoExpr, loc: IntoExpr = 0.0, scale: IntoExpr = 1.0) -> pl.Expr:
    return register_plugin_function(
        plugin_path=_LIB,
        function_name="stats_f_median_expr",
        args=[dfn, dfd, loc, scale],
        is_elementwise=True,
    )

def mean(dfn: IntoExpr, dfd: IntoExpr, loc: IntoExpr = 0.0, scale: IntoExpr = 1.0) -> pl.Expr:
    return register_plugin_function(
        plugin_path=_LIB,
        function_name="stats_f_mean_expr",
        args=[dfn, dfd, loc, scale],
        is_elementwise=True,
    )

def var(dfn: IntoExpr, dfd: IntoExpr, loc: IntoExpr = 0.0, scale: IntoExpr = 1.0) -> pl.Expr:
    return register_plugin_function(
        plugin_path=_LIB,
        function_name="stats_f_var_expr",
        args=[dfn, dfd, loc, scale],
        is_elementwise=True,
    )

def std(dfn: IntoExpr, dfd: IntoExpr, loc: IntoExpr = 0.0, scale: IntoExpr = 1.0) -> pl.Expr:
    return register_plugin_function(
        plugin_path=_LIB,
        function_name="stats_f_std_expr",
        args=[dfn, dfd, loc, scale],
        is_elementwise=True,
    )

def interval(confidence: IntoExpr, dfn: IntoExpr, dfd: IntoExpr, loc: IntoExpr = 0.0, scale: IntoExpr = 1.0) -> pl.Expr:
    """A struct column with fields `lower` and `upper`."""
    return pl.struct(
        lower=register_plugin_function(
            plugin_path=_LIB, function_name="stats_f_interval_low_expr",
            args=[confidence, dfn, dfd, loc, scale], is_elementwise=True,
        ),
        upper=register_plugin_function(
            plugin_path=_LIB, function_name="stats_f_interval_high_expr",
            args=[confidence, dfn, dfd, loc, scale], is_elementwise=True,
        ),
    )
    