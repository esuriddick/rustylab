import polars as pl
from polars.plugins import register_plugin_function

from ._common import _LIB, IntoExpr, doc_from

def _number(v: object) -> bool:
    """Whether a parameter can travel to the plugin as a plain number rather than a column.

    A float, or an int that converts to one exactly - the value a literal column would carry
    after the plugin's cast to Float64. Anything else (an expression, a column name, a bool,
    a larger int, a NumPy float32) stays an input column and is read as before. Under
    `group_by` this matters: a literal column costs the struct-returning plugin ~10 us a group.
    """
    if isinstance(v, bool):
        return False
    return isinstance(v, float) or (isinstance(v, int) and -(2**53) <= v <= 2**53)

@doc_from("rustylab.stats.ttest_1samp")
def ttest_1samp(
    a: IntoExpr,
    popmean: IntoExpr,
    confidence_level: IntoExpr | None = None,
    alternative: str = "two-sided",
    nan_policy: str = "propagate",
) -> pl.Expr:
    args: list[IntoExpr] = [a]
    kwargs: dict[str, object] = {"alternative": alternative, "nan_policy": nan_policy}
    if _number(popmean):
        kwargs["popmean"] = float(popmean)
    else:
        args.append(popmean)
    if confidence_level is None or _number(confidence_level):
        kwargs["confidence_level"] = None if confidence_level is None else float(confidence_level)
        kwargs["level_is_value"] = True
    else:
        args.append(confidence_level)
    return register_plugin_function(
        plugin_path=_LIB,
        function_name="stats_ttest_1samp_expr",
        args=args,
        kwargs=kwargs,
        is_elementwise=False,
        returns_scalar=True,
    ).alias("statistic")
