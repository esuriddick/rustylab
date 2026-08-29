from pathlib import Path
from ._doc import doc_from

import polars as pl
from polars.plugins import register_plugin_function

_LIB = Path(__file__).parents[1]   # the dir holding rustylab.abi3.so

@doc_from("rustylab.misc.fsum")
def fsum(x: pl.Expr | str) -> pl.Expr:
    return register_plugin_function(
        plugin_path=_LIB,
        function_name="misc_fsum_expr",
        args=[x],
        is_elementwise=False,
        returns_scalar=True,
    )