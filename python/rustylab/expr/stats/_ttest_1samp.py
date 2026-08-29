import polars as pl
from polars.plugins import register_plugin_function

from ._common import _LIB, IntoExpr


def ttest_1samp(
    a: IntoExpr,
    popmean: IntoExpr,
    confidence_level: IntoExpr | None = None,
    alternative: str = "two-sided",
    nan_policy: str = "propagate",
) -> pl.Expr:
    """One-sample t-test as a reduction.

    Returns a struct column with the fields `statistic`, `pvalue`, `df`, `ci_lower` and
    `ci_upper`. The two interval fields are `NaN` unless `confidence_level` is given.

    `popmean` and `confidence_level` are read once per group, from the first row, so
    within a group they must be a literal or a constant column. A Polars `null` and a
    float `NaN` are both missing observations, and `nan_policy` governs both;
    `nan_policy="raise"` fails the query rather than nulling the result.

    This walks the column once per reported field. For a single large column prefer the
    eager `rustylab.stats.ttest_1samp`, which walks it once; this form exists for
    `group_by(...).agg(...)`, where each group is small.
    """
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
