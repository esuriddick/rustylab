import operator
from pathlib import Path

import polars as pl
from polars.plugins import register_plugin_function

_LIB = Path(__file__).parents[2]   # the dir holding rustylab.abi3.so

IntoExpr = pl.Expr | str | int | float

def _seed_to_i64(random_state: int | None) -> int | None:
    """Wrap a `random_state` into signed 64-bit range for the kwargs boundary.

    Plugin keyword arguments cross as pickle, which decodes a Python int into an
    `i64`, so a seed above `i64::MAX` cannot cross unsigned - even though the eager
    `stats.binom.rvs` accepts the full `u64` range. Wrapping preserves the bit pattern
    and the plugin casts it back, so both forms take exactly the same seeds.
    """
    if random_state is None:
        return None
    # `operator.index` accepts ints and numpy integers and rejects floats and strings,
    # which is what pyo3 does for the eager `random_state`.
    seed = operator.index(random_state)
    if not 0 <= seed <= 0xFFFF_FFFF_FFFF_FFFF:
        raise ValueError("'random_state' must fit in an unsigned 64-bit integer.")
    return seed - (1 << 64) if seed >= (1 << 63) else seed

def rvs(
    n: IntoExpr,
    p: IntoExpr,
    loc: IntoExpr = 0,
    random_state: int | None = None,
    index: pl.Expr | str | None = None,
) -> pl.Expr:
    """One Binomial draw per row, with per-row `n`, `p` and `loc`.

    Each draw is keyed by `index` - by default the row's position in the frame - so the
    result is identical under the in-memory and streaming engines and stable under
    slicing. It is *not* equal to `stats.binom.rvs` with the same `random_state`: the
    eager form walks a sequential stream instead.

    Inside `group_by(...).agg(...)` the default index restarts at 0 for each group; pass
    a global id (`with_row_index()` before grouping) as `index` there.

    With `random_state=None`, two identical `rvs` expressions in one query are the same
    node and may be collapsed by common-subexpression elimination; give them different
    `random_state` values to get independent columns.
    """
    return register_plugin_function(
        plugin_path=_LIB,
        function_name="stats_binom_rvs_expr",
        args=[
            n,
            p,
            loc,
            pl.int_range(pl.len(), dtype=pl.UInt64) if index is None else index,
        ],
        kwargs={"random_state": _seed_to_i64(random_state)},
        is_elementwise=True,
    )

def pmf(k: IntoExpr, n: IntoExpr, p: IntoExpr, loc: IntoExpr = 0) -> pl.Expr:
    return register_plugin_function(
        plugin_path=_LIB,
        function_name="stats_binom_pmf_expr",
        args=[k, n, p, loc],
        is_elementwise=True,
    )

def cdf(k: IntoExpr, n: IntoExpr, p: IntoExpr, loc: IntoExpr = 0) -> pl.Expr:
    return register_plugin_function(
        plugin_path=_LIB,
        function_name="stats_binom_cdf_expr",
        args=[k, n, p, loc],
        is_elementwise=True,
    )

def sf(k: IntoExpr, n: IntoExpr, p: IntoExpr, loc: IntoExpr = 0) -> pl.Expr:
    return register_plugin_function(
        plugin_path=_LIB,
        function_name="stats_binom_sf_expr",
        args=[k, n, p, loc],
        is_elementwise=True,
    )

def ppf(q: IntoExpr, n: IntoExpr, p: IntoExpr, loc: IntoExpr = 0) -> pl.Expr:
    return register_plugin_function(
        plugin_path=_LIB,
        function_name="stats_binom_ppf_expr",
        args=[q, n, p, loc],
        is_elementwise=True,
    )

def isf(q: IntoExpr, n: IntoExpr, p: IntoExpr, loc: IntoExpr = 0) -> pl.Expr:
    return register_plugin_function(
        plugin_path=_LIB,
        function_name="stats_binom_isf_expr",
        args=[q, n, p, loc],
        is_elementwise=True,
    )

def median(n: IntoExpr, p: IntoExpr, loc: IntoExpr = 0) -> pl.Expr:
    return register_plugin_function(
        plugin_path=_LIB,
        function_name="stats_binom_median_expr",
        args=[n, p, loc],
        is_elementwise=True,
    )

def mean(n: IntoExpr, p: IntoExpr, loc: IntoExpr = 0) -> pl.Expr:
    return register_plugin_function(
        plugin_path=_LIB,
        function_name="stats_binom_mean_expr",
        args=[n, p, loc],
        is_elementwise=True,
    )

def var(n: IntoExpr, p: IntoExpr, loc: IntoExpr = 0) -> pl.Expr:
    return register_plugin_function(
        plugin_path=_LIB,
        function_name="stats_binom_var_expr",
        args=[n, p, loc],
        is_elementwise=True,
    )

def std(n: IntoExpr, p: IntoExpr, loc: IntoExpr = 0) -> pl.Expr:
    return register_plugin_function(
        plugin_path=_LIB,
        function_name="stats_binom_std_expr",
        args=[n, p, loc],
        is_elementwise=True,
    )

def interval(confidence: IntoExpr, n: IntoExpr, p: IntoExpr, loc: IntoExpr = 0) -> pl.Expr:
    """A struct column with fields `lower` and `upper`."""
    return pl.struct(
        lower=register_plugin_function(
            plugin_path=_LIB,
            function_name="stats_binom_interval_low_expr",
            args=[confidence, n, p, loc],
            is_elementwise=True,
        ),
        upper=register_plugin_function(
            plugin_path=_LIB,
            function_name="stats_binom_interval_high_expr",
            args=[confidence, n, p, loc],
            is_elementwise=True,
        ),
    )