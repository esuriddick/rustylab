#-----------------------------------------------------------------------------#
# ---- INSTALLED MODULES
#-----------------------------------------------------------------------------#
import pytest
import math
import polars as pl
from rustylab import expr, misc as rl

#-----------------------------------------------------------------------------#
# ---- CONFIGURATION
#-----------------------------------------------------------------------------#
abs_thresh = 1e-15
rel_thresh = 1e-12
default_abs_thresh = 1e-12
default_rel_thresh = 1e-6

# --------------------------------------------------------------------------- #
# ---- EXAMPLES
# --------------------------------------------------------------------------- #
class TestExamples:
    def test_fsum(self):
        assert rl.fsum([0.1, 0.2, 0.3]) == 0.6
        assert rl.fsum([1e100, -1e100, 1.0]) == 1.0
        assert rl.fsum([1, float('inf'), 2]) == float('inf')

#-----------------------------------------------------------------------------#
# ---- FSUM([x_1, x_2, ..., x_n])
#-----------------------------------------------------------------------------#
class Testfsum:
    def test_01(self):
        assert rl.fsum([0.1, 0.2, 0.3]) == math.fsum([0.1, 0.2, 0.3])

    def test_02(self):
        assert rl.fsum([]) == math.fsum([])

    def test_03(self):
        assert rl.fsum([42]) == math.fsum([42])

    def test_04(self):
        assert rl.fsum([1, 2, 3, 4]) == math.fsum([1, 2, 3, 4])

    def test_05(self):
        assert rl.fsum([1.0, -1.0]) == math.fsum([1.0, -1.0])

    def test_06(self):
        assert rl.fsum([1e100, -1e100, 1.0]) == math.fsum([1e100, -1e100, 1.0])

    def test_07(self):
        assert rl.fsum([1e100, 1.0, -1e100 + 2**-52]) == math.fsum([1e100, 1.0, -1e100 + 2**-52])

    def test_08(self):
        assert rl.fsum([-1.0]) == math.fsum([-1.0])

    def test_09(self):
        assert rl.fsum([-0.1, -0.2, -0.3]) == math.fsum([-0.1, -0.2, -0.3])

    def test_10(self):
        assert rl.fsum([-0.0]) == math.fsum([-0.0])

    def test_11(self):
        assert rl.fsum([1e200, -1e200]) == math.fsum([1e200, -1e200])

    def test_12(self):
        assert rl.fsum([5e-324, 5e-324]) == math.fsum([5e-324, 5e-324])

    def test_13(self):
        assert math.isnan(rl.fsum([1, float('inf'), -float('inf'), 2, 3]))

    def test_14(self):
        assert math.isnan(rl.fsum([1, float('nan'), 2, 3]))

    def test_15(self):
        assert rl.fsum([1, float('inf'), 2, 3]) == float('inf')

    def test_16(self):
        assert rl.fsum([1, -float('inf'), 2, 3]) == -float('inf')

    def test_17(self):
        assert rl.fsum([2.0**(-60*k) for k in range(200)]) == math.fsum([2.0**(-60*k) for k in range(200)])

    def test_18(self):
        with pytest.raises(Exception):
            rl.fsum([1, 2, 'string', 3])

    def test_19(self):
        with pytest.raises(Exception):
            rl.fsum(1.0)

    def test_20(self):
        with pytest.raises(Exception):
            rl.fsum([1e308, 1e308, -1e308])

    def test_21(self):
        with pytest.raises(Exception):
            rl.fsum([1e308, 1e308, -1e308, 1e-308, -1e-308])

    def test_22(self):
        # Polars Series
        assert rl.fsum(pl.Series([0.1, 0.2, 0.3])) == math.fsum([0.1, 0.2, 0.3])
        assert rl.fsum(pl.Series([1, 2, 3, 4])) == math.fsum([1, 2, 3, 4])
        assert rl.fsum(pl.Series([], dtype=pl.Float64)) == 0.0

        # Nulls are skipped
        assert rl.fsum(pl.Series([0.1, None, 0.2, 0.3])) == math.fsum([0.1, 0.2, 0.3])
        assert rl.fsum(pl.Series([None, None], dtype=pl.Float64)) == 0.0

        # Non-numeric dtype raises
        with pytest.raises(ValueError):
            rl.fsum(pl.Series(["a", "b"]))
        with pytest.raises(ValueError):
            rl.fsum(pl.Series(["1.0", "2.0"]))     # must NOT be parsed and summed

        # A scalar result still raises on overflow
        with pytest.raises(OverflowError):
            rl.fsum(pl.Series([1e308, 1e308, -1e308]))

    def test_23(self):
        # Polars DataFrame -> one row, one column per input column
        out = rl.fsum(pl.DataFrame({"a": [0.1, 0.2, 0.3], "b": [1e100, -1e100, 1.0]}))
        assert out.shape == (1, 2)
        assert out.columns == ["a", "b"]
        assert out["a"].to_list() == [math.fsum([0.1, 0.2, 0.3])]
        assert out["b"].to_list() == [1.0]

        # A DataFrame result nulls the bad cell instead of failing the frame
        out = rl.fsum(pl.DataFrame({"a": [1e308, 1e308, -1e308], "b": [1.0, 2.0, 3.0]}))
        assert out["a"].to_list() == [None]
        assert out["b"].to_list() == [6.0]

        # One non-numeric column still raises
        with pytest.raises(ValueError):
            rl.fsum(pl.DataFrame({"a": [1.0, 2.0], "b": ["x", "y"]}))

    def test_24(self):
        # Polars LazyFrame is collected, then reduced like a DataFrame
        lf = pl.LazyFrame({"a": [0.1, 0.2, 0.3], "b": [1.0, 2.0, 3.0]})
        assert rl.fsum(lf).equals(rl.fsum(lf.collect()))

    def test_25(self):
        # Expressions
        assert (pl.LazyFrame({"a": [0.1, 0.2, 0.3]})
            .select(result = expr.misc.fsum(pl.col("a")))
            .collect())["result"].to_list() == [math.fsum([0.1, 0.2, 0.3])]

        # One row out, not one per input row
        assert (pl.DataFrame({"a": [0.1, 0.2, 0.3]})
            .select(result = expr.misc.fsum("a"))).shape == (1, 1)

        # Called once per group
        out = (pl.DataFrame({"g": ["x", "x", "y"], "a": [0.1, 0.2, 0.3]})
            .group_by("g").agg(expr.misc.fsum(pl.col("a"))).sort("g"))
        assert out["a"].to_list() == [math.fsum([0.1, 0.2]), 0.3]

        # A column result nulls on overflow rather than raising
        assert (pl.LazyFrame({"a": [1e308, 1e308, -1e308]})
            .select(result = expr.misc.fsum("a"))
            .collect())["result"].to_list() == [None]
