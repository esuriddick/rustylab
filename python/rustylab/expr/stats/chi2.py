import polars as pl
from polars.plugins import register_plugin_function

from ._common import _LIB, IntoExpr, _seed_to_i64

def rvs(
    df: IntoExpr,
    loc: IntoExpr = 0.0,
    scale: IntoExpr = 1.0,
    random_state: int | None = None,
    index: pl.Expr | str | None = None,
) -> pl.Expr:
    """One chi-squared draw per row, with per-row `df`, `loc` and `scale`.
    …  (same three caveats as randint: index-keyed determinism, group_by/over index
       restart, CSE collapse when random_state is None)
    """
    return register_plugin_function(
        plugin_path=_LIB,
        function_name="stats_chi2_rvs_expr",
        args=[
            df,
            loc,
            scale,
            pl.int_range(pl.len(), dtype=pl.UInt64) if index is None else index,
        ],
        kwargs={"random_state": _seed_to_i64(random_state)},
        is_elementwise=True,
    )

def pdf(x: IntoExpr, df: IntoExpr, loc: IntoExpr = 0.0, scale: IntoExpr = 1.0) -> pl.Expr:
    return register_plugin_function(
        plugin_path=_LIB,
        function_name="stats_chi2_pdf_expr",
        args=[x, df, loc, scale],
        is_elementwise=True,
    )

def cdf(x: IntoExpr, df: IntoExpr, loc: IntoExpr = 0.0, scale: IntoExpr = 1.0) -> pl.Expr:
    return register_plugin_function(
        plugin_path=_LIB,
        function_name="stats_chi2_cdf_expr",
        args=[x, df, loc, scale],
        is_elementwise=True,
    )

def sf(x: IntoExpr, df: IntoExpr, loc: IntoExpr = 0.0, scale: IntoExpr = 1.0) -> pl.Expr:
    return register_plugin_function(
        plugin_path=_LIB,
        function_name="stats_chi2_sf_expr",
        args=[x, df, loc, scale],
        is_elementwise=True,
    )

def ppf(q: IntoExpr, df: IntoExpr, loc: IntoExpr = 0.0, scale: IntoExpr = 1.0) -> pl.Expr:
    return register_plugin_function(
        plugin_path=_LIB,
        function_name="stats_chi2_ppf_expr",
        args=[q, df, loc, scale],
        is_elementwise=True,
    )

def isf(q: IntoExpr, df: IntoExpr, loc: IntoExpr = 0.0, scale: IntoExpr = 1.0) -> pl.Expr:
    return register_plugin_function(
        plugin_path=_LIB,
        function_name="stats_chi2_isf_expr",
        args=[q, df, loc, scale],
        is_elementwise=True,
    )

def median(df: IntoExpr, loc: IntoExpr = 0.0, scale: IntoExpr = 1.0) -> pl.Expr:
    return register_plugin_function(
        plugin_path=_LIB,
        function_name="stats_chi2_median_expr",
        args=[df, loc, scale],
        is_elementwise=True,
    )

def mean(df: IntoExpr, loc: IntoExpr = 0.0, scale: IntoExpr = 1.0) -> pl.Expr:
    return register_plugin_function(
        plugin_path=_LIB,
        function_name="stats_chi2_mean_expr",
        args=[df, loc, scale],
        is_elementwise=True,
    )

def var(df: IntoExpr, loc: IntoExpr = 0.0, scale: IntoExpr = 1.0) -> pl.Expr:
    return register_plugin_function(
        plugin_path=_LIB,
        function_name="stats_chi2_var_expr",
        args=[df, loc, scale],
        is_elementwise=True,
    )

def std(df: IntoExpr, loc: IntoExpr = 0.0, scale: IntoExpr = 1.0) -> pl.Expr:
    return register_plugin_function(
        plugin_path=_LIB,
        function_name="stats_chi2_std_expr",
        args=[df, loc, scale],
        is_elementwise=True,
    )

def interval(confidence: IntoExpr, df: IntoExpr, loc: IntoExpr = 0.0, scale: IntoExpr = 1.0) -> pl.Expr:
    """A struct column with fields `lower` and `upper`."""
    return pl.struct(
        lower=register_plugin_function(
            plugin_path=_LIB, function_name="stats_chi2_interval_low_expr",
            args=[confidence, df, loc, scale], is_elementwise=True,
        ),
        upper=register_plugin_function(
            plugin_path=_LIB, function_name="stats_chi2_interval_high_expr",
            args=[confidence, df, loc, scale], is_elementwise=True,
        ),
    )
