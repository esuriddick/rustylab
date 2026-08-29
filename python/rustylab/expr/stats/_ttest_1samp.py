import polars as pl
from polars.plugins import register_plugin_function

from ._common import _LIB, IntoExpr, doc_from

@doc_from("rustylab.stats.ttest_1samp")
def ttest_1samp(
    a: IntoExpr,
    popmean: IntoExpr,
    confidence_level: IntoExpr | None = None,
    alternative: str = "two-sided",
    nan_policy: str = "propagate",
) -> pl.Expr:
    level = pl.lit(None, dtype=pl.Float64) if confidence_level is None else confidence_level
    args = [a, popmean, level]
    kwargs = {"alternative": alternative, "nan_policy": nan_policy}

    return pl.struct(
        statistic=register_plugin_function(
            plugin_path=_LIB,
            function_name="stats_ttest_1samp_statistic_expr",
            args=args,
            kwargs=kwargs,
            is_elementwise=False,
            returns_scalar=True,
        ),
        pvalue=register_plugin_function(
            plugin_path=_LIB,
            function_name="stats_ttest_1samp_pvalue_expr",
            args=args,
            kwargs=kwargs,
            is_elementwise=False,
            returns_scalar=True,
        ),
        df=register_plugin_function(
            plugin_path=_LIB,
            function_name="stats_ttest_1samp_df_expr",
            args=args,
            kwargs=kwargs,
            is_elementwise=False,
            returns_scalar=True,
        ),
        ci_lower=register_plugin_function(
            plugin_path=_LIB,
            function_name="stats_ttest_1samp_ci_low_expr",
            args=args,
            kwargs=kwargs,
            is_elementwise=False,
            returns_scalar=True,
        ),
        ci_upper=register_plugin_function(
            plugin_path=_LIB,
            function_name="stats_ttest_1samp_ci_high_expr",
            args=args,
            kwargs=kwargs,
            is_elementwise=False,
            returns_scalar=True,
        ),
    )
