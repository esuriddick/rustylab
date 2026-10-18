#-----------------------------------------------------------------------------#
# ---- INSTALLED MODULES
#-----------------------------------------------------------------------------#
import math
import random
from fractions import Fraction
from decimal import Decimal, localcontext

import polars as pl
import pytest
from rustylab import expr
from rustylab import stats
from rustylab.stats import descriptive as rl

#-----------------------------------------------------------------------------#
# ---- CONFIGURATION
#-----------------------------------------------------------------------------#
_rng = random.Random(7)
# Long enough for the parallel split (> 16 384 rows) and badly conditioned for a naive formula
VALS = [1e9 + _rng.uniform(-1e3, 1e3) for _ in range(50_000)]
EXACT_MEAN = sum(map(Fraction, VALS)) / len(VALS)
EXACT_M2 = sum((Fraction(v) - EXACT_MEAN) ** 2 for v in VALS)

def ulps(a, b):
    return abs(a - b) / math.ulp(b)

#-----------------------------------------------------------------------------#
# ---- DESCRIPTIVE
#-----------------------------------------------------------------------------#
class TestDescriptive:
    def test_01(self):
        # Exact against rational arithmetic
        assert rl.sum(VALS) == math.fsum(VALS)
        assert ulps(rl.mean(VALS), float(EXACT_MEAN)) <= 1
        assert ulps(rl.var(VALS, ddof = 1), float(EXACT_M2 / (len(VALS) - 1))) <= 2
        assert ulps(rl.var(VALS), float(EXACT_M2 / len(VALS))) <= 2
        assert rl.len(VALS) == len(VALS)

    def test_02(self):
        # Bit-identical whatever the input shape, the chunking, the streaming split or the row order
        s = pl.Series("v", VALS)
        chunked = pl.concat([pl.Series("v", VALS[:1_000]), pl.Series("v", VALS[1_000:])], rechunk = False)
        lf = pl.LazyFrame({"v": VALS})
        for f in (rl.sum, rl.mean, rl.var, rl.std):
            want = f(VALS)
            assert f(s) == want
            assert f(chunked) == want
            assert f(pl.DataFrame({"v": VALS})).row(0) == (want,)
            assert f(lf).row(0) == (want,)
            assert f(lf.reverse()).row(0) == (want,)

    def test_03(self):
        # nan_policy, with null and NaN treated alike
        a = [1.0, None, 3.0, float("nan")]
        for f in (rl.sum, rl.mean, rl.var, rl.std):
            assert math.isnan(f(a))
            with pytest.raises(ValueError):
                f(a, nan_policy = "raise")
        assert rl.sum(a, nan_policy = "omit") == 4.0
        assert rl.mean(a, nan_policy = "omit") == 2.0
        assert rl.var(a, nan_policy = "omit") == 1.0
        assert rl.len(a) == 4
        assert rl.len(a, nan_policy = "omit") == 2
        with pytest.raises(ValueError):
            rl.len(a, nan_policy = "raise")

    def test_04(self):
        # Degenerate samples
        assert rl.sum([]) == 0.0
        assert rl.len([]) == 0
        assert math.isnan(rl.mean([]))
        assert math.isnan(rl.var([]))
        assert math.isnan(rl.var([3.0], ddof = 1))
        assert rl.var([3.0]) == 0.0
        assert rl.var([0.7] * 100_000) == 0.0
        assert rl.mean([0.7] * 100_000) == 0.7
        assert rl.mean([1.0, float("inf")]) == float("inf")
        assert math.isnan(rl.var([1.0, float("inf")]))
        assert math.isnan(rl.sum([float("inf"), float("-inf")]))

    def test_05(self):
        # Overflow: an exception for one column, a null cell in a frame
        with pytest.raises(OverflowError):
            rl.sum([1.7e308, 1.7e308])
        assert rl.sum(pl.DataFrame({"a": [1.7e308, 1.7e308], "b": [1.0, 2.0]})).row(0) == (None, 3.0)

    def test_06(self):
        # Caller errors
        with pytest.raises(ValueError):
            rl.var([1.0, 2.0], ddof = -1)
        with pytest.raises(ValueError):
            rl.mean([1.0, 2.0], nan_policy = "drop")
        with pytest.raises(ValueError):
            rl.mean(pl.Series(["a", "b"]))
        with pytest.raises(ValueError):
            rl.mean(pl.LazyFrame({"s": ["a"]}))
        with pytest.raises(Exception):
            rl.mean([1.0, "two"])

    def test_07(self):
        # Integers are cast; frames keep names and reduce per column
        assert rl.mean(pl.Series([1, 2, 3, 4])) == 2.5
        out = rl.mean(pl.DataFrame({"x": [1.0, 2.0, 3.0], "y": [10, 20, 60]}))
        assert out.columns == ["x", "y"] and out.row(0) == (2.0, 30.0)
        assert rl.len(pl.LazyFrame({"x": [1.0, None], "y": [1, 2]}), nan_policy = "omit").row(0) == (1, 2)

    def test_08(self):
        # The expression form agrees with the eager one, per group
        df = pl.DataFrame({"g": ["x", "x", "y", "y", "y"], "v": [1.0, 3.0, 10.0, None, 14.0]})
        d = expr.stats.descriptive
        out = df.group_by("g", maintain_order = True).agg(
            d.len("v").alias("n"),
            d.sum("v", nan_policy = "omit").alias("s"),
            d.mean("v", nan_policy = "omit").alias("m"),
            d.var("v", nan_policy = "omit").alias("v2"),
            d.std("v", ddof = 0, nan_policy = "omit").alias("sd"),
        )
        assert out["n"].to_list() == [2, 3]
        assert out["s"].to_list() == [4.0, 24.0]
        assert out["m"].to_list() == [2.0, 12.0]
        assert out["v2"].to_list() == [1.0, 4.0]
        assert out["sd"].to_list() == [1.0, 2.0]

        propagated = df.group_by("g", maintain_order = True).agg(d.mean("v"))["v"].to_list()
        assert propagated[0] == 2.0 and math.isnan(propagated[1])
        assert df.select(d.var("v", nan_policy = "omit")).item() == rl.var(df["v"], nan_policy = "omit")
        with pytest.raises(Exception):
            df.select(d.mean("v", nan_policy = "raise"))

    def test_09(self):
        # ttest_1samp still matches the textbook statistic built from these reductions
        a = [5.1, 4.9, 6.2, 5.7, 5.5, 5.0, 6.1, 5.8]
        t = (rl.mean(a) - 5.0) / math.sqrt(rl.var(a, ddof = 1) / rl.len(a))
        assert stats.ttest_1samp(a, 5.0)["statistic"][0] == pytest.approx(t, rel = 1e-14)

    def test_10(self):
        # Correctly rounded far past |mean| / std = 1e8, where the double-double formula gave out
        rng = random.Random(11)
        v = [1e12 + rng.gauss(0.0, 1.0) for _ in range(50_000)]
        s1 = sum(map(Fraction, v))
        s2 = sum(Fraction(x) ** 2 for x in v)
        for ddof in (0, 1):
            exact = (s2 - s1 * s1 / len(v)) / (len(v) - ddof)
            assert ulps(rl.var(v, ddof = ddof), float(exact)) <= 1
            assert ulps(rl.std(v, ddof = ddof), math.sqrt(float(exact))) <= 1

    def test_11(self):
        # 64-bit integers beyond 2^53 are reduced exactly, not after a cast to f64
        assert rl.sum([2**53 + 1, 1]) == 2**53 + 2
        assert rl.sum(pl.Series([2**53 + 1, 1], dtype = pl.Int64)) == 2**53 + 2
        r = random.Random(11)
        ts = [1_700_000_000_000_000_000 + r.randrange(1000) for _ in range(20_000)]
        m = Fraction(sum(ts), len(ts))
        m2 = sum((Fraction(t) - m) ** 2 for t in ts)
        for a in (ts, pl.Series(ts, dtype = pl.Int64), pl.Series(ts, dtype = pl.UInt64)):
            assert rl.mean(a) == float(m)
            assert ulps(rl.var(a), float(m2 / len(ts))) <= 1

    def test_12(self):
        r = random.Random(5)
        for _ in range(2_000):
            v = [r.uniform(0, 10) for _ in range(7)]
            m = sum(map(Fraction, v)) / len(v)
            var = sum((Fraction(a) - m) ** 2 for a in v) / len(v)
            with localcontext() as ctx:
                ctx.prec = 60
                exact = float((Decimal(var.numerator) / Decimal(var.denominator)).sqrt())
            assert rl.std(v) == exact

    def test_13(self):
        # A list that mixes integers beyond 2^53 with floats, or holds integers wider than
        # 64 bits, is reduced from the numbers themselves
        def exact_sum(v):
            return float(sum(Fraction(x) for x in v if x is not None))
        for v in ([2**53 + 1, 0.75], [0.75, 2**53 + 1], [2**80 + 1, 2**80 + 1, -2**81],
                  [10**30 + 1, -10**30], [2**63 + 1, None, 0.5]):
            assert rl.sum(v, nan_policy = "omit") == exact_sum(v)
        assert rl.var([2**63 + 1, 2**63 + 3]) == 1.0
        assert rl.var([2**80 + 1, 2**80 + 3]) == 1.0
        assert rl.var([2**63 + 1] * 5) == 0.0
        assert rl.len([2**63 + 1, None, float("nan"), 1]) == 4
        assert rl.len([2**63 + 1, None, float("nan"), 1], nan_policy = "omit") == 2
        r = random.Random(9)
        big = [2**64 * r.randrange(1, 1000) + r.randrange(10**6) for _ in range(40_000)]
        big += [0.25, -3.5]
        m = sum(map(Fraction, big)) / len(big)
        assert rl.var(big) == float(sum((Fraction(x) - m) ** 2 for x in big) / len(big))

    def test_14(self):
        # Int128 and UInt128 columns are accepted, and reduced from the integers themselves
        for dt, v in ((pl.Int128, [2**127 - 1, 2**127 - 3000, 2**100 + 1, -2**90 + 1, None]),
                      (pl.UInt128, [2**128 - 1, 2**128 - 5000, 2**127 + 3, 5, None])):
            s = pl.Series("x", v, dtype = dt)
            kept = [x for x in v if x is not None]
            m = Fraction(sum(kept), len(kept))
            var = float(sum((Fraction(x) - m) ** 2 for x in kept) / len(kept))
            assert rl.len(s) == len(v)
            assert rl.len(s, nan_policy = "omit") == len(kept)
            assert rl.sum(s, nan_policy = "omit") == float(sum(kept))
            assert rl.mean(s, nan_policy = "omit") == float(m)
            assert ulps(rl.var(s, nan_policy = "omit"), var) <= 1
            df = pl.DataFrame({"x": s})
            got = rl.var(s, nan_policy = "omit")
            assert rl.var(df.lazy(), nan_policy = "omit")["x"][0] == got
            assert df.select(expr.stats.descriptive.var("x", nan_policy = "omit"))["x"][0] == got
        # Below 2^106 the tail is the integer itself, so a difference of near-equal values survives
        assert rl.sum(pl.Series([2**105 + 1, -2**105], dtype = pl.Int128)) == 1.0

    def test_15(self):
        # sum and mean agree with misc.fsum on every integer column, 128-bit ones beyond
        # 2^106 included, where splitting each value into two doubles would round its tail
        from rustylab import misc
        big = 2**120 + 2**66 + 1
        for dt, v in ((pl.Int128, [big, -(big - 1)]),
                      (pl.Int128, [-(2**127), 2**127 - 1, 2**120 + 3, None]),
                      (pl.UInt128, [2**128 - 1, 2**127 + 2**66 + 1, 2**64 + 2**11 - 1])):
            s = pl.Series("x", v, dtype = dt)
            kept = [x for x in v if x is not None]
            assert rl.sum(s, nan_policy = "omit") == misc.fsum(s) == float(sum(kept))
            assert rl.mean(s, nan_policy = "omit") == float(Fraction(sum(kept), len(kept)))
            df = pl.DataFrame({"x": s})
            assert rl.sum(df.lazy(), nan_policy = "omit")["x"][0] == misc.fsum(s)
            assert df.select(expr.stats.descriptive.sum("x", nan_policy = "omit"))["x"][0] == misc.fsum(s)
        assert rl.sum(pl.Series([big, -(big - 1)], dtype = pl.Int128)) == 1.0
        assert rl.mean(pl.Series([big, -(big - 1)], dtype = pl.Int128)) == 0.5

        # Above the parallel grain and across chunks, Int64 included
        s = pl.Series("x", [2**53 + 1] * 1_000_000 + [-(2**53)] * 1_000_000, dtype = pl.Int64)
        chunked = pl.concat([s.slice(0, 700_000), s.slice(700_000)], rechunk = False)
        assert rl.sum(s) == rl.sum(chunked) == misc.fsum(s) == 1_000_000.0
        assert rl.mean(s) == 0.5

        # A constant column's mean is its value exactly, even where that value is not a double
        for dt, x in ((pl.Int64, 2**53 + 1), (pl.Int128, big), (pl.UInt64, 2**64 - 1)):
            assert rl.mean(pl.Series([x] * 5, dtype = dt)) == float(x)

        # Python lists split each item the same way in both functions, so they agree too
        assert rl.sum([big, -(big - 1)]) == misc.fsum([big, -(big - 1)])

    def test_16(self):
        # A constant integer column's mean is its value exactly, read off the exact sum alone:
        # above the parallel grain, with nulls in the middle, across chunks and streamed batches
        from rustylab import misc
        n = 2_500_000
        for dt, x in ((pl.Int64, 2**53), (pl.Int64, -(2**62) + 1), (pl.UInt64, 2**64 - 2**11),
                      (pl.Int128, 2**100 + 1), (pl.UInt128, 2**127)):
            s = pl.repeat(x, n, dtype = dt, eager = True)
            holes = pl.concat([s.slice(0, n // 2), pl.Series([None] * 1_000, dtype = dt),
                               s.slice(n // 2)], rechunk = False)
            assert rl.mean(s) == float(x)
            assert rl.mean(holes, nan_policy = "omit") == float(x)
            assert rl.mean(pl.LazyFrame({"x": holes}), nan_policy = "omit")["x"][0] == float(x)
            assert rl.sum(holes, nan_policy = "omit") == misc.fsum(holes) == float(x * n)
            assert rl.len(holes) == n + 1_000
            assert rl.len(holes, nan_policy = "omit") == n

    def test_17(self):
        # A None in a list is a missing observation exactly like a NaN or a Polars null - on the
        # float path and on the exact-pair path, wherever it sits relative to the first wide int
        floats = [None, 1.5, float("nan"), 2.5, None, 4.0]
        series = pl.Series("x", floats, dtype = pl.Float64)
        for pol in ("propagate", "omit"):
            for f in (rl.len, rl.sum, rl.mean, rl.var, rl.std):
                a, b = f(floats, nan_policy = pol), f(series, nan_policy = pol)
                assert a == b or (math.isnan(a) and math.isnan(b))
        with pytest.raises(ValueError, match = "3 null or nan"):
            rl.var(floats, nan_policy = "raise")

        big = 2**60 + 1
        kept = [1, big, 3]
        m = Fraction(sum(kept), len(kept))
        var = float(sum((Fraction(x) - m) ** 2 for x in kept) / len(kept))
        for items in ([None, 1, big, float("nan"), 3],
                      [1, big, None, 3, float("nan")],
                      [big, None, 1, float("nan"), 3]):
            assert rl.len(items) == 5
            assert rl.len(items, nan_policy = "omit") == 3
            assert math.isnan(rl.mean(items))
            assert rl.sum(items, nan_policy = "omit") == float(sum(kept))
            assert rl.mean(items, nan_policy = "omit") == float(m)
            assert rl.mean(iter(items), nan_policy = "omit") == float(m)
            assert ulps(rl.var(items, nan_policy = "omit"), var) <= 1
            with pytest.raises(ValueError, match = "2 null or nan"):
                rl.mean(items, nan_policy = "raise")

        # The test reads the same missing values through the same engine
        a = stats.ttest_1samp([None, 1.0, float("nan"), 2.0, 4.0], 1.0, nan_policy = "omit")
        assert a["statistic"][0] == stats.ttest_1samp([1.0, 2.0, 4.0], 1.0)["statistic"][0]

    def test_18(self):
        # Wide frames take the transpose path, and keep each function's dtype
        df = pl.DataFrame({f"c{i}": [float(i), 2.0, None] for i in range(40)})
        assert rl.len(df).schema == {c: pl.UInt64 for c in df.columns}
        out = rl.mean(df, nan_policy = "omit")
        assert out.schema == {c: pl.Float64 for c in df.columns}
        assert out.row(0)[:3] == (1.0, 1.5, 2.0)
        assert rl.mean(df.lazy(), nan_policy = "omit").equals(out)
