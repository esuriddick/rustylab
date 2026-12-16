import operator
from pathlib import Path

from .._doc import doc_from

import polars as pl

_LIB = Path(__file__).parents[2]   # the dir holding rustylab.abi3.so

IntoExpr = pl.Expr | str | int | float

def _seed_to_i64(random_state: int | None) -> int | None:
    """Wrap a `random_state` into signed 64-bit range for the kwargs boundary.

    Plugin keyword arguments cross as pickle, which decodes a Python int into an
    `i64`, so a seed above `i64::MAX` cannot cross unsigned - even though the eager
    `rvs` functions accept the full `u64` range. Wrapping preserves the bit pattern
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