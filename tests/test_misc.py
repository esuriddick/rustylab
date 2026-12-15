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

    def test_26(self):
        # The accumulator agrees with the one-shot function and with math.fsum
        acc = rl.Fsum()
        acc.extend([0.1, 0.2, 0.3])
        assert acc.value() == math.fsum([0.1, 0.2, 0.3])
        assert float(acc) == rl.fsum([0.1, 0.2, 0.3])

    def test_27(self):
        # Chunking is exact - rounding each chunk first is not
        a, b = [1e100, 1.0], [-1e100, 1.0]
        acc = rl.Fsum()
        acc.extend(a)
        acc.extend(b)
        assert acc.value() == math.fsum(a + b) == 2.0
        assert math.fsum([math.fsum(a), math.fsum(b)]) == 0.0

    def test_28(self):
        # merge() equals feeding one accumulator both halves
        left, right = rl.Fsum(), rl.Fsum()
        left.extend([1e100, 1.0])
        right.extend([-1e100, 1.0])
        left.merge(right)
        assert left.value() == 2.0

    def test_29(self):
        # update(), reset(), and the sticky NaN / infinity flags
        acc = rl.Fsum()
        for x in (0.1, 0.2, 0.3):
            acc.update(x)
        assert acc.value() == math.fsum([0.1, 0.2, 0.3])
        acc.reset()
        assert acc.value() == 0.0

        acc = rl.Fsum()
        acc.extend([1.0, float("inf"), 2.0])
        assert acc.value() == float("inf")
        acc.update(float("-inf"))
        assert math.isnan(acc.value())

        acc = rl.Fsum()
        acc.extend([1.0, float("nan")])
        acc.update(2.0)
        assert math.isnan(acc.value())

    def test_30(self):
        # Overflow raises from value(), exactly as it does from fsum()
        acc = rl.Fsum()
        acc.extend([1e308, 1e308, -1e308])
        with pytest.raises(OverflowError):
            acc.value()

        # A Series is a stream; a frame is not
        acc = rl.Fsum()
        acc.extend(pl.Series("a", [0.1, 0.2, 0.3]))
        assert acc.value() == math.fsum([0.1, 0.2, 0.3])
        with pytest.raises(TypeError):
            rl.Fsum().extend(pl.DataFrame({"a": [1.0]}))

    def test_31(self):
        # The batched LazyFrame path still matches the eager one, exactly
        lf = pl.LazyFrame({"a": [1e100, 1.0, -1e100, 1.0], "b": [1.0, 2.0, 3.0, 4.0]})
        assert rl.fsum(lf).equals(rl.fsum(lf.collect()))
        assert rl.fsum(lf)["a"].to_list() == [2.0]

        # Zero rows out of the query still gives one row, one cell per column
        out = rl.fsum(lf.filter(pl.col("b") > 1e9))
        assert out.shape == (1, 2)
        assert out["a"].to_list() == [0.0]

        # Overflow nulls the cell. Order-sensitive on purpose: the exact total (1e308)
        # is representable, but reaching it via 1e308 + 1e308 is not. A column this short
        # is summed value by value, like math.fsum, so this holds because the batches
        # arrive in row order (test_39 covers the longer, bucketed columns).
        assert rl.fsum(pl.LazyFrame({"a": [1e308, 1e308, -1e308]}))["a"].to_list() == [None]
        with pytest.raises(ValueError):
            rl.fsum(pl.LazyFrame({"a": [1.0], "b": ["x"]}))

    def test_32(self):
        # Above the parallel grain the answer is unchanged, and still exact
        s = (pl.select(pl.int_range(0, 1_000_000, dtype=pl.Int64).alias("i") * 1e-7)
               .to_series().rename("a"))
        assert rl.fsum(s) == math.fsum(s.to_list())

        # ... and independent of where the input is split
        acc = rl.Fsum()
        for i in range(0, len(s), 137_000):
            acc.extend(s.slice(i, 137_000))
        assert acc.value() == rl.fsum(s)

    def test_33(self):
        # Cancellation only exact summation survives, long enough to be chunked, with
        # the pairs deliberately straddling the chunk boundaries
        s = pl.Series("a", [1e100, -1e100] * 500_000 + [1.0])
        assert rl.fsum(s) == 1.0

        # Infinity and NaN still win over a parallel pass
        assert rl.fsum(pl.Series("a", [1.0] * 1_000_000 + [float("inf")])) == float("inf")
        assert math.isnan(rl.fsum(pl.Series("a", [1.0] * 1_000_000 + [float("nan")])))

    def test_34(self):
        # Integers beyond 2^53 are summed exactly, not after a cast to f64, which would
        # round 2^53 + 1 down to 2^53 and answer 2^53
        big, exact = 2**53 + 1, 9007199254740994.0
        s = pl.Series("a", [big, 1], dtype=pl.Int64)
        assert rl.fsum(s) == exact
        assert rl.fsum(s.cast(pl.UInt64)) == exact
        assert rl.fsum(pl.Series("a", [big, None, 1], dtype=pl.Int64)) == exact

        # Every value rounds the same way, so the cast's error builds past half an ulp
        for vals, dtype in (([2**62 + 2**9 - 1] * 3, pl.UInt64),
                            ([2**63 - 1] * 3, pl.Int64),
                            ([-(2**63)] * 3, pl.Int64),
                            ([2**64 - 1] * 3, pl.UInt64)):
            assert rl.fsum(pl.Series("a", vals, dtype=dtype)) == float(sum(vals))

        # Frame, LazyFrame and expression paths
        df = pl.DataFrame({"i": s, "u": s.cast(pl.UInt64), "f": [0.1, 0.2]})
        out = rl.fsum(df)
        assert out.row(0) == (exact, exact, 0.30000000000000004)
        assert rl.fsum(df.lazy()).equals(out)
        assert df.select(expr.misc.fsum("i")).item() == exact
        assert (pl.DataFrame({"g": [1, 1, 2], "a": [big, 1, big]}, schema_overrides={"a": pl.Int64})
                  .group_by("g").agg(expr.misc.fsum("a")).sort("g")["a"].to_list()
                == [exact, float(big)])

        # Python ints, in a list or any iterable, and wider than 64 bits
        assert rl.fsum([big, 1]) == exact
        assert rl.fsum(iter([big, 1])) == exact
        assert rl.fsum([2**80 + 1, -(2**80)]) == 1.0
        assert rl.fsum([2**64 + 1, 0.5, -(2**64)]) == 1.5

        # The online form, fed by value, by list and by Series
        acc = rl.Fsum()
        acc.update(big)
        acc.update(1)
        assert acc.value() == exact
        acc = rl.Fsum()
        acc.extend([big])
        acc.extend(pl.Series([1], dtype=pl.Int64))
        assert acc.value() == exact

    def test_35(self):
        # Above the parallel grain, across chunks, and on 128-bit columns: still exact
        s = pl.Series("a", [2**53 + 1] * 1_000_000 + [-(2**53)] * 1_000_000, dtype=pl.Int64)
        assert rl.fsum(s) == 1_000_000.0
        chunked = pl.concat([s.slice(0, 700_000), s.slice(700_000)], rechunk=False)
        assert chunked.n_chunks() == 2 and rl.fsum(chunked) == 1_000_000.0
        assert rl.fsum(pl.LazyFrame({"a": s}))["a"].to_list() == [1_000_000.0]

        assert rl.fsum(pl.Series([2**100 + 1, -(2**100)], dtype=pl.Int128)) == 1.0
        assert rl.fsum(pl.Series([2**120 + 1, -(2**120)], dtype=pl.Int128)) == 1.0
        u = [2**64 + 2**11 - 1] * 3
        assert rl.fsum(pl.Series(u, dtype=pl.UInt128)) == float(sum(u))

    def test_36(self):
        # Columns with nulls are summed exactly in parallel: above the grain, from a sliced
        # bitmap whose offset is not a multiple of 8, across chunks and streamed batches
        ints = [(2**62 + k) * (-1) ** k if k % 3 else None for k in range(100_000)]
        for dt, vals in ((pl.Int64, ints),
                         (pl.UInt64, [None if v is None else abs(v) for v in ints]),
                         (pl.Int128, [None if v is None else v * 2**50 for v in ints])):
            s = pl.Series("a", vals, dtype = dt)
            want = float(sum(v for v in vals if v is not None))
            assert rl.fsum(s) == want
            assert rl.fsum(s.slice(7, 60_000)) == float(sum(v for v in vals[7:60_007] if v is not None))
            chunked = pl.concat([s.slice(0, 33_333), s.slice(33_333)], rechunk = False)
            assert chunked.n_chunks() == 2 and rl.fsum(chunked) == want
            assert rl.fsum(pl.LazyFrame({"a": s}))["a"][0] == want

        # The float path: nulls skipped, the sum still correctly rounded
        floats = [math.ldexp(1.0 + k / 7, (k * 37) % 200 - 100) * (-1) ** k if k % 5 else None
                  for k in range(200_000)]
        s = pl.Series("a", floats, dtype = pl.Float64)
        want = math.fsum(v for v in floats if v is not None)
        assert rl.fsum(s) == want
        assert rl.fsum(s.slice(3, 150_000)) == math.fsum(v for v in floats[3:150_003] if v is not None)
        assert rl.fsum(pl.LazyFrame({"a": s}))["a"][0] == want
        assert rl.fsum(pl.Series([None, 3] * 20_000, dtype = pl.Int32)) == 60_000.0

        # An infinity or a NaN beside the nulls still decides the total
        assert rl.fsum(pl.Series([None, 1.0] * 20_000 + [math.inf])) == math.inf
        assert math.isnan(rl.fsum(pl.Series([None, 1.0] * 20_000 + [math.inf, -math.inf])))
        assert math.isnan(rl.fsum(pl.Series([None, 1.0] * 20_000 + [math.nan])))

    def test_37(self):
        # 40 columns crosses ONE_ROW_TRANSPOSE_MIN_COLS, so the one-row frame is built by transposing
        df = pl.DataFrame({f"c{i}": [float(i), 0.5, None] for i in range(40)})
        df = df.with_columns(pl.Series("c0", [1e308, 1e308, None]),       # overflow -> null cell
                             pl.lit(None, dtype = pl.Float64).alias("c39"))
        out = rl.fsum(df)
        assert out.columns == df.columns and out.height == 1
        assert out.schema == {c: pl.Float64 for c in df.columns}
        assert out["c0"][0] is None
        assert out.row(0)[1:3] == (1.5, 2.5)
        assert out["c39"][0] == 0.0
        assert rl.fsum(df.lazy()).equals(out)

        # UInt128 through the Arrow stream, and Fsum.update on a non-number
        u = [2**64 + 2**11 - 1] * 3
        assert rl.fsum(pl.LazyFrame({"a": pl.Series(u, dtype = pl.UInt128)}))["a"][0] == float(sum(u))
        with pytest.raises(TypeError):
            rl.Fsum().update("1.0")

    def test_38(self):
        # Integers are summed as themselves, so beyond 2^53 fsum differs from math.fsum,
        # which rounds each int to a float first; converting first reproduces math.fsum
        xs = [2**53 + 1, 1]
        assert math.fsum(xs) == 9007199254740992.0
        assert rl.fsum(xs) == 9007199254740994.0
        assert rl.fsum(map(float, xs)) == math.fsum(xs)
        s = pl.Series("a", xs, dtype = pl.Int64)
        assert rl.fsum(s) == 9007199254740994.0
        assert rl.fsum(s.cast(pl.Float64)) == math.fsum(xs)
        acc = rl.Fsum()
        acc.update(2**53 + 1)
        acc.update(1)
        assert acc.value() == rl.fsum(xs)

        # Floats and small integers: the two always agree
        ys = [0.1, 2, 0.2, -3, 1e100, -1e100]
        assert rl.fsum(ys) == math.fsum(ys)

    def test_39(self):
        # A column of 128 rows or more is summed by binary exponent: still exactly
        # math.fsum's value, but whether it overflows no longer depends on row order
        head = [1e308, 1e308, -1e308]
        with pytest.raises(OverflowError):
            rl.fsum(head + [0.0] * 125)                       # a list: value by value
        with pytest.raises(OverflowError):
            rl.fsum(pl.Series(head + [0.0] * 124))            # 127 rows: value by value
        assert rl.fsum([1e308, -1e308, 1e308]) == 1e308       # the order math.fsum needs

        s = pl.Series("a", head + [0.0] * 125)                # 128 rows: by exponent
        assert rl.fsum(s) == 1e308
        assert rl.fsum(pl.DataFrame({"a": s}))["a"][0] == 1e308
        assert rl.fsum(pl.LazyFrame({"a": s}))["a"][0] == 1e308
        assert pl.DataFrame({"a": s}).select(expr.misc.fsum("a")).item() == 1e308
        acc = rl.Fsum()
        acc.extend(s)
        assert acc.value() == 1e308

        # Any order of the same rows gives the same answer, nulls skipped or not
        vals = [1.7e308, -1.7e308, 8.5e307, -8.5e307] * 250 + [1.0]
        for k in range(1, 6):
            assert rl.fsum(pl.Series(vals[k:] + vals[:k])) == 1.0
            assert rl.fsum(pl.Series(sorted(vals, key = lambda v: (v * k) % 7))) == 1.0
        assert rl.fsum(pl.Series(sorted(vals, reverse = True))) == 1.0
        assert rl.fsum(pl.Series(sorted(vals) + [None] * 10)) == 1.0

        # One exponent's total may pass f64::MAX while a lower one brings the sum back: the
        # totals are carried across exponents before any is checked, so these do not raise
        for head in ([-6e307, -6e307, 1.7e308, -6e307, 1.7e308], [-8.5e307, 1.7e308, -8.5e307, 1.7e308]):
            total = math.fsum(head)                             # an order that never overflows
            for v in (head, sorted(head), sorted(head, reverse = True)):
                s = pl.Series("a", v + [0.0] * 200)
                assert rl.fsum(s) == total
                assert pl.DataFrame({"a": s}).select(expr.misc.fsum("a")).item() == total

        # A total that does not fit still raises, or nulls the cell
        with pytest.raises(OverflowError):
            rl.fsum(pl.Series([1.7e308] * 200))
        assert rl.fsum(pl.DataFrame({"a": [1.7e308] * 200}))["a"][0] is None

        # And every other total is still exactly math.fsum's, at and around the threshold,
        # across the whole exponent range, subnormals and infinities included
        wide = [math.ldexp(1.0 + k / 11, (k * 97) % 2090 - 1074) * (-1) ** k for k in range(1_000)]
        for n in (127, 128, 129, 1_000):
            assert rl.fsum(pl.Series(wide[:n])) == math.fsum(wide[:n])
            assert rl.fsum(pl.Series(wide[:n] + [None])) == math.fsum(wide[:n])
        assert rl.fsum(pl.Series(wide + [math.inf])) == math.inf
        assert math.isnan(rl.fsum(pl.Series(wide + [math.inf, -math.inf])))
        assert math.isnan(rl.fsum(pl.Series(wide + [math.nan])))

    def test_40(self):
        # A long column whose total overflows raises; its chunks' overflowed partials must
        # not be merged as values, which once answered NaN
        for vals in ([1.7e308] * 20_000, [1.7e308, 8.5e307] * 10_000):
            with pytest.raises(OverflowError):
                rl.fsum(pl.Series(vals))
            assert rl.fsum(pl.DataFrame({"a": vals}))["a"][0] is None
            assert rl.fsum(pl.LazyFrame({"a": vals}))["a"][0] is None
            assert pl.DataFrame({"a": vals}).select(expr.misc.fsum("a")).item() is None

        # The same through merge()
        a, b = rl.Fsum(), rl.Fsum()
        a.extend([1.7e308, 1.7e308])
        b.merge(a)
        with pytest.raises(OverflowError):
            b.value()

        # An infinity still decides the total over an overflow
        a.update(math.inf)
        b.merge(a)
        assert b.value() == math.inf
