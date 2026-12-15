#-----------------------------------------------------------------------------#
# ---- INSTALLED MODULES
#-----------------------------------------------------------------------------#
import math
import random
import statistics
from fractions import Fraction
from decimal import Decimal, localcontext

import numpy as np
import polars as pl
import pytest
from rustylab import expr
from rustylab import stats
from rustylab import stats as rl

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

        # Long enough to be split across chunks, with two exponents: the chunks' overflowed
        # totals must still read as an overflow when merged, not as NaN
        long = pl.Series("a", [1.7e308, 8.5e307] * 10_000)
        with pytest.raises(OverflowError):
            rl.sum(long)
        with pytest.raises(OverflowError):
            rl.mean(long)
        assert rl.sum(pl.DataFrame({"a": long, "b": [1.0] * 20_000})).row(0) == (None, 20_000.0)

        # One exponent's total passes f64::MAX, a lower one brings the sum back in range
        back = pl.Series("a", [1.7e308, 1.7e308, -6e307, -6e307, -6e307] + [0.0] * 200)
        assert rl.sum(back) == math.fsum([-6e307, -6e307, 1.7e308, -6e307, 1.7e308])
        assert rl.mean(back) == float(sum(map(Fraction, back), Fraction(0)) / 205)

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
        d = expr.stats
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
            assert df.select(expr.stats.var("x", nan_policy = "omit"))["x"][0] == got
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
            assert df.select(expr.stats.sum("x", nan_policy = "omit"))["x"][0] == misc.fsum(s)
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

    def test_19(self):
        # quantile against numpy, every method
        qs = [0.0, 0.01, 0.25, 1 / 3, 0.5, 0.75, 0.99, 1.0]
        for m in ("linear", "lower", "higher", "nearest", "midpoint"):
            # VALS sits near 1e9, so nothing cancels and every method is bit-identical: the
            # same virtual index, the same order statistic, the same interpolated value
            want = [float(np.quantile(VALS, q, method = m)) for q in qs]
            assert rl.quantile(VALS, qs, method = m) == want
            for q, w in zip(qs, want):
                assert rl.quantile(VALS, q, method = m) == w

    def test_20(self):
        # Across the sign, 'linear' and 'midpoint' may part from numpy by a rounding of the
        # data: numpy switches between a + t(b - a) and b - (1 - t)(b - a) at t = 0.5. The
        # methods that read one order statistic still agree with it exactly.
        import numpy as np
        qs = [0.0, 0.01, 0.25, 1 / 3, 0.5, 0.75, 0.99, 1.0]
        a = [v - 1e9 for v in VALS[:5_000]]
        srt = sorted(a)
        for m in ("lower", "higher", "nearest"):
            assert rl.quantile(a, qs, method = m) == \
                   [float(np.quantile(a, q, method = m)) for q in qs]
        # scaled by the endpoints, never by the result, which may sit in the gap between them
        scale = max(math.ulp(srt[0]), math.ulp(srt[-1]))
        for m in ("linear", "midpoint"):
            for q in qs:
                assert abs(rl.quantile(a, q, method = m)
                           - float(np.quantile(a, q, method = m))) <= scale

    def test_21(self):
        # 'linear' is the once-rounded interpolation of the two neighbours, against rational
        # arithmetic, on the virtual index numpy defines
        a = [1e9 + 0.1, 1e9 + 0.2, 1e9 + 0.3, 1e9 + 0.4]
        for q in (0.1, 1 / 3, 0.5, 0.77, 1.0):
            h = q * (len(a) - 1)
            lo = int(min(max(math.floor(h), 0), len(a) - 1))
            frac = Fraction(h - lo)
            hi = min(lo + 1, len(a) - 1) if frac > 0 else lo
            exact = Fraction(a[lo]) + frac * (Fraction(a[hi]) - Fraction(a[lo]))
            assert ulps(rl.quantile(a, q), float(exact)) <= 1

    def test_22(self):
        # Bit-identical whatever the input shape, the chunking, the streaming split or the row order
        s = pl.Series("v", VALS)
        chunked = pl.concat([pl.Series("v", VALS[:1_000]), pl.Series("v", VALS[1_000:])], rechunk = False)
        lf = pl.LazyFrame({"v": VALS})
        for f in (rl.median, rl.min, rl.max):
            want = f(VALS)
            assert f(s) == want
            assert f(chunked) == want
            assert f(pl.DataFrame({"v": VALS})).row(0) == (want,)
            assert f(lf).row(0) == (want,)
            assert f(lf.reverse()).row(0) == (want,)
        qs = [0.1, 0.5, 0.9]
        want = rl.quantile(VALS, qs)
        assert rl.quantile(s, qs) == want
        assert rl.quantile(chunked, qs) == want
        assert rl.quantile(lf, qs)["v"].to_list() == want
        assert rl.quantile(lf.reverse(), qs)["v"].to_list() == want

    def test_23(self):
        # Integer columns select on the integers themselves, not on their nearest doubles
        base = 2 ** 53
        ints = [base + 1, base + 7, base + 11, base + 15, base + 19]
        for dt in (pl.Int64, pl.UInt64, pl.Int128, pl.UInt128):
            s = pl.Series("v", ints, dtype = dt)
            assert rl.median(s) == float(statistics.median(ints))
            assert rl.min(s) == float(min(ints))
            assert rl.max(s) == float(max(ints))
            # 0.25 of (n - 1) is exactly 1, so this reads one observation and no interpolation
            assert rl.quantile(s, 0.25) == float(ints[1])
            assert rl.median(pl.LazyFrame({"v": s})).row(0) == (float(statistics.median(ints)),)
        # negatives sort below the positives, whatever the sign bit does to the raw bits
        s = pl.Series("v", [-(base + 5), -1, 0, base + 5], dtype = pl.Int64)
        assert rl.min(s) == float(-(base + 5))
        assert rl.max(s) == float(base + 5)
        assert rl.median(s) == -0.5
        # a list of Python integers takes the exact-pairs path to the same answers
        assert rl.median(ints) == float(statistics.median(ints))
        assert rl.max([base + 1, 2 ** 80 + 1]) == float(2 ** 80 + 1)

    def test_24(self):
        # The sort key orders the whole f64 line: signed zeros, subnormals and infinities
        a = [math.inf, -math.inf, 0.0, -0.0, 1.0, -1.0, 5e-324, -5e-324]
        assert rl.min(a) == -math.inf
        assert rl.max(a) == math.inf
        assert rl.quantile(a, [0.0, 1.0]) == [-math.inf, math.inf]
        # -0.0 and 0.0 are one observation, reported as +0.0
        assert math.copysign(1.0, rl.min([-0.0, 0.0])) == 1.0
        assert rl.median([1.0, math.inf]) == math.inf
        assert math.isnan(rl.median([-math.inf, math.inf]))
        assert rl.median(pl.LazyFrame({"v": a})).row(0) == (0.0,)

    def test_25(self):
        # nan_policy, with null and NaN treated alike
        a = [1.0, None, 3.0, float("nan")]
        for f in (rl.median, rl.min, rl.max):
            assert math.isnan(f(a))
            with pytest.raises(ValueError):
                f(a, nan_policy = "raise")
        assert math.isnan(rl.quantile(a, 0.5))
        with pytest.raises(ValueError):
            rl.quantile(a, 0.5, nan_policy = "raise")
        assert rl.median(a, nan_policy = "omit") == 2.0
        assert rl.min(a, nan_policy = "omit") == 1.0
        assert rl.max(a, nan_policy = "omit") == 3.0
        assert rl.quantile(a, [0.0, 1.0], nan_policy = "omit") == [1.0, 3.0]
        # the LazyFrame path answers NaN after the counting pass, without narrowing
        lf = pl.LazyFrame({"v": a})
        assert math.isnan(rl.median(lf).row(0)[0])
        assert rl.median(lf, nan_policy = "omit").row(0) == (2.0,)
        with pytest.raises(ValueError):
            rl.median(lf, nan_policy = "raise")

    def test_26(self):
        # Degenerate samples and caller errors
        for f in (rl.median, rl.min, rl.max):
            assert math.isnan(f([]))
            assert f([7.5]) == 7.5
        assert math.isnan(rl.quantile([], 0.5))
        assert all(math.isnan(v) for v in rl.quantile([], [0.25, 0.75]))
        # a constant sample narrows to the last level and still answers its own value
        assert rl.median([4.0] * 1_000) == 4.0
        assert rl.median(pl.LazyFrame({"v": [4.0] * 5_000})).row(0) == (4.0,)
        # q = 0 and q = 1 are min and max
        assert rl.quantile(VALS, 0.0) == rl.min(VALS)
        assert rl.quantile(VALS, 1.0) == rl.max(VALS)
        for bad in (-0.1, 1.1, float("nan")):
            with pytest.raises(ValueError):
                rl.quantile(VALS, bad)
        with pytest.raises(ValueError):
            rl.quantile(VALS, [])
        with pytest.raises(ValueError):
            rl.quantile(VALS, 0.5, method = "cubic")
        with pytest.raises(ValueError):
            rl.median(VALS, nan_policy = "sometimes")
        with pytest.raises(ValueError):
            rl.median(pl.DataFrame({"s": ["a", "b"]}))
        with pytest.raises(ValueError):
            rl.median(pl.LazyFrame({"s": ["a", "b"]}))

    def test_27(self):
        # A sequence of levels matches the same levels one at a time, in the order given
        qs = [0.9, 0.1, 0.5, 0.1]
        assert rl.quantile(VALS, qs) == [rl.quantile(VALS, q) for q in qs]
        # a scalar answers with a number, a sequence of one with a list
        assert rl.quantile(VALS, 0.5) == rl.quantile(VALS, [0.5])[0]
        assert isinstance(rl.quantile(VALS, [0.5]), list)
        df = pl.DataFrame({"x": [1.0, 2.0, 3.0, 4.0], "y": [10.0, 20.0, 30.0, 40.0]})
        out = rl.quantile(df, [0.0, 0.5, 1.0])
        assert out.columns == ["x", "y"]
        assert out.height == 3
        assert out["x"].to_list() == [1.0, 2.5, 4.0]
        assert out["y"].to_list() == [10.0, 25.0, 40.0]
        assert rl.quantile(df, 0.5).height == 1
        assert rl.quantile(df.lazy(), [0.0, 0.5, 1.0]).rows() == out.rows()

    def test_28(self):
        # Bounded memory over a LazyFrame: what the narrowing passes exist for
        import resource
        n = 20_000_000
        # Allocated before the baseline: a lazy `int_range` builds the whole column inside
        # Polars on every pass, which would measure the source rather than the selection.
        lf = pl.DataFrame({"v": pl.int_range(0, n, dtype = pl.Int64, eager = True)}).lazy()
        before = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        got = rl.median(lf).row(0)[0]
        after = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        assert got == (n - 1) / 2
        assert rl.min(lf).row(0) == (0.0,)
        assert rl.max(lf).row(0) == (float(n - 1),)
        # The source is already in memory, so what rises here is the engine's own memory: a
        # few batches plus one counter table. ru_maxrss is a high-water mark in KiB on Linux,
        # so this is a smoke test.
        assert after - before < 64 * 1024

    def test_29(self):
        # The expression form agrees with the eager one, per group, under both engines
        df = pl.DataFrame({
            "g": ["x"] * 5 + ["y"] * 5,
            "v": [1.0, 3.0, 2.0, 5.0, 4.0, 10.0, 30.0, 20.0, 50.0, 40.0],
        })
        cases = (
            (expr.stats.median("v"), rl.median),
            (expr.stats.min("v"), rl.min),
            (expr.stats.max("v"), rl.max),
            (expr.stats.quantile("v", 0.25),
             lambda s: rl.quantile(s, 0.25)),
            (expr.stats.quantile("v", 0.25, method = "nearest"),
             lambda s: rl.quantile(s, 0.25, method = "nearest")),
        )
        for e, f in cases:
            want = [f(df.filter(pl.col("g") == g)["v"]) for g in ("x", "y")]
            for engine in ("in-memory", "streaming"):
                out = (df.lazy().group_by("g").agg(e).sort("g")
                       .collect(engine = engine)["v"].to_list())
                assert out == want
        holed = pl.DataFrame({"g": ["x", "x"], "v": [1.0, None]})
        with pytest.raises(pl.exceptions.ComputeError):
            (holed.lazy().group_by("g")
                  .agg(expr.stats.median("v", nan_policy = "raise"))
                  .collect())

    def test_30(self):
        # A wide frame keeps each function's shape and column names (the transpose path)
        wide = pl.DataFrame({f"c{i}": [float(i), float(i) + 2.0, float(i) + 4.0]
                             for i in range(40)})
        for f in (rl.median, rl.min, rl.max):
            out = f(wide)
            assert out.columns == wide.columns
            assert out.height == 1
            assert out.dtypes == [pl.Float64] * 40
        assert rl.median(wide).row(0) == tuple(float(i) + 2.0 for i in range(40))
        out = rl.quantile(wide, [0.0, 1.0])
        assert out.columns == wide.columns
        assert out.height == 2
        assert out["c7"].to_list() == [7.0, 11.0]
        # the streamed path answers the same, on the same digit width
        assert rl.median(wide.lazy()).row(0) == rl.median(wide).row(0)

    def test_31(self):
        # 'linear' and 'midpoint' are exact and rounded once, even when the two sides cancel
        rng = random.Random(0)
        for _ in range(20_000):
            q = rng.uniform(0.1, 0.9)
            hi = rng.uniform(1.0, 2.0)
            lo = -q * hi / (1.0 - q)
            exact = Fraction(lo) + Fraction(q) * (Fraction(hi) - Fraction(lo))
            assert rl.quantile([lo, hi], q) == float(exact)

    def test_32(self):
        # Two finite neighbours never overflow between them, and an infinity pulls an
        # interpolation onto itself
        assert rl.median([-1e308, 1e308]) == 0.0
        assert rl.quantile([-1.7e308, 1.7e308], 0.5, method = "midpoint") == 0.0
        assert rl.quantile([-1.5e308, 1.7e308], 0.25) == float(
            Fraction(-1.5e308) + (Fraction(1.7e308) - Fraction(-1.5e308)) / 4)
        assert rl.median([1.7e308, 1.79e308]) == float(
            (Fraction(1.7e308) + Fraction(1.79e308)) / 2)
        assert rl.median([1.0, math.inf]) == math.inf
        assert rl.median([-math.inf, 1.0]) == -math.inf
        assert rl.median([1.0, math.inf, math.inf, math.inf]) == math.inf
        assert rl.quantile([math.inf] * 3, 0.3) == math.inf
        assert math.isnan(rl.median([-math.inf, math.inf]))

    def test_33(self):
        # Many levels, in any order, agree with a full sort on every route
        rng = random.Random(1)
        vals = [rng.gauss(0.0, 1.0) for _ in range(5_000)]
        qs = [rng.random() for _ in range(2_000)]
        srt = sorted(vals)
        want = []
        for q in qs:
            h = q * (len(srt) - 1)
            lo = math.floor(h)
            frac = Fraction(h - lo)
            hi = min(lo + 1, len(srt) - 1) if frac > 0 else lo
            want.append(float(Fraction(srt[lo]) + frac * (Fraction(srt[hi]) - Fraction(srt[lo]))))
        assert rl.quantile(vals, qs) == want
        assert rl.quantile(pl.LazyFrame({"v": vals}), qs)["v"].to_list() == want

    def test_34(self):
        # A narrow key range skips digits without losing a rank, a constant column included
        ints = [i % 1_000 for i in range(200_000)]
        lf = pl.LazyFrame({"v": ints})
        qs = [0.0, 0.1, 0.5, 0.999, 1.0]
        assert rl.quantile(lf, qs)["v"].to_list() == rl.quantile(ints, qs)
        big = pl.LazyFrame({"v": pl.Series([7] * 2_000_000, dtype = pl.Int64)})
        assert rl.median(big).row(0) == (7.0,)

    def test_35(self):
        # A column flagged as sorted answers exactly as the same values without the flag
        nan = float("nan")
        rng = random.Random(2)
        vals = [None if i % 11 == 0 else nan if i % 13 == 0 else rng.uniform(-5.0, 5.0)
                for i in range(2_001)]
        plain = pl.Series("v", vals)
        qs = [0.0, 0.1, 1 / 3, 0.5, 0.9, 1.0]
        for descending in (False, True):
            for nulls_last in (False, True):
                flagged = plain.sort(descending = descending, nulls_last = nulls_last)
                assert flagged.flags["SORTED_DESC"] == descending
                for m in ("linear", "lower", "higher", "nearest", "midpoint"):
                    assert rl.quantile(flagged, qs, method = m, nan_policy = "omit") == \
                           rl.quantile(plain, qs, method = m, nan_policy = "omit")
                assert rl.median(flagged, nan_policy = "omit") == rl.median(plain, nan_policy = "omit")
                assert rl.min(flagged, nan_policy = "omit") == rl.min(plain, nan_policy = "omit")
                assert rl.max(flagged, nan_policy = "omit") == rl.max(plain, nan_policy = "omit")
                assert math.isnan(rl.median(flagged))
                with pytest.raises(ValueError):
                    rl.median(flagged, nan_policy = "raise")

        # the flag survives slicing and chunking, and the cast for the narrower dtypes
        clean = pl.Series("v", [rng.uniform(-5.0, 5.0) for _ in range(1_000)])
        ordered = clean.sort()
        assert rl.quantile(ordered.slice(100, 700), qs) == \
               rl.quantile(pl.Series("v", ordered.slice(100, 700).to_list()), qs)
        chunked = pl.concat([ordered.slice(0, 400), ordered.slice(400)], rechunk = False)
        assert rl.quantile(chunked, qs) == rl.quantile(clean, qs)
        for dt in (pl.Int32, pl.UInt16, pl.Int64, pl.Int128):
            ints = pl.Series("v", [(i * 37) % 1_009 for i in range(1_000)], dtype = dt)
            for descending in (False, True):
                flagged = ints.sort(descending = descending)
                assert rl.quantile(flagged, qs) == rl.quantile(ints, qs)
                assert rl.min(flagged) == rl.min(ints)
                assert rl.max(flagged) == rl.max(ints)

        # layouts only `set_sorted` can flag fall back to the ordinary route
        assert rl.median(pl.Series("v", [nan, 1.0, 2.0]).set_sorted(), nan_policy = "omit") == 1.5
        assert rl.median(pl.Series("v", [1.0, None, 2.0]).set_sorted(), nan_policy = "omit") == 1.5

        # nothing to select
        assert math.isnan(rl.median(pl.Series("v", [None, None], dtype = pl.Float64).sort(),
                                    nan_policy = "omit"))
        assert math.isnan(rl.median(pl.Series("v", [nan, nan]).sort(), nan_policy = "omit"))
        assert math.isnan(rl.quantile(pl.Series("v", [nan]).sort(), 0.5, nan_policy = "omit"))

    def test_36(self):
        # The flag reaches the engine: a false one is taken at its word, which no scan would do
        false_flag = pl.Series("v", [3.0, 1.0, 2.0]).set_sorted()
        assert rl.median(false_flag) == 1.0
        assert rl.min(false_flag) == 3.0
        assert rl.max(false_flag) == 2.0
        # through the cast to Float64 as well
        assert rl.median(pl.Series("v", [3, 1, 2], dtype = pl.Int32).set_sorted()) == 1.0
        # and on a frame past the row floor, but not below it, where the column is scanned
        rows = 1 << 16
        tall = pl.DataFrame({"v": [float(rows - i) for i in range(rows)]})
        flagged = tall.with_columns(pl.col("v").set_sorted())
        assert rl.min(flagged).row(0) == (float(rows),)
        short = flagged.head(1_000)
        assert rl.min(short).row(0) == (float(rows - 999),)
        # the same values without a flag are scanned, so the answer is the true one
        assert rl.median(pl.Series("v", [3.0, 1.0, 2.0])) == 2.0
        assert rl.median([3.0, 1.0, 2.0]) == 2.0

    def test_37(self):
        # Every numeric dtype answers the same with and without the flag, nulls at either end
        for dt in (pl.Int8, pl.UInt8, pl.Int16, pl.UInt16, pl.Float16,
                   pl.Int32, pl.UInt32, pl.Int64, pl.UInt64, pl.Int128, pl.UInt128,
                   pl.Float32, pl.Float64):
            for vals in ([22, None, None], [22, None], [9, 11, None, None],
                         [3, 1, 2, None, None, None], [1, 2, 3]):
                for descending in (False, True):
                    for nulls_last in (False, True):
                        flagged = pl.Series("v", vals, dtype = dt).sort(
                            descending = descending, nulls_last = nulls_last)
                        plain = pl.Series("v", flagged.to_list(), dtype = dt)
                        for f in (rl.median, rl.min, rl.max):
                            assert f(flagged, nan_policy = "omit") == f(plain, nan_policy = "omit")

    def test_38(self):
        # A flag that does not describe where the NaNs sit is not trusted
        nan = float("nan")
        omit = {"nan_policy": "omit"}
        assert rl.median(pl.Series("v", [22.0, nan, nan]).set_sorted(descending = True), **omit) == 22.0
        assert rl.median(pl.Series("v", [nan, nan, 22.0]).set_sorted(), **omit) == 22.0
        assert rl.median(pl.Series("v", [nan, 5.0, nan, nan]).set_sorted(descending = True), **omit) == 5.0
        assert rl.median(pl.Series("v", [nan, 5.0, nan, nan]).set_sorted(), **omit) == 5.0
        assert math.isnan(rl.median(pl.Series("v", [nan, nan]).set_sorted(), **omit))
        # the layouts `sort` produces keep the fast route: a false flag is still believed
        assert rl.min(pl.Series("v", [3.0, 1.0, 2.0, nan]).set_sorted(), **omit) == 3.0

    def test_39(self):
        # The 8- and 16-bit dtypes reach every route as themselves, not through Python iteration
        for dt in (pl.Int8, pl.UInt8, pl.Int16, pl.UInt16, pl.Float16):
            df = pl.Series("v", [1, 2, 3, None], dtype = dt).to_frame()
            assert rl.median(df, nan_policy = "omit").row(0) == (2.0,)
            assert rl.sum(df, nan_policy = "omit").row(0) == (6.0,)
            assert rl.median(df.lazy(), nan_policy = "omit").row(0) == (2.0,)
            assert df.select(expr.stats.median("v", nan_policy = "omit")).item() == 2.0

    def test_40(self):
        # A non-numeric dtype is refused with a ValueError on every eager route, never a panic
        columns = (
            pl.Series("v", [Decimal("2.5"), None]),
            pl.Series("v", ["a", "b"], dtype = pl.Categorical),
            pl.Series("v", ["a"], dtype = pl.Enum(["a"])),
        )
        for s in columns:
            for a in (s, s.to_frame(), s.to_frame().lazy()):
                with pytest.raises(ValueError):
                    rl.median(a)
                with pytest.raises(ValueError):
                    rl.sum(a)

    def test_41(self):
        # A column that finishes early leaves the others to the remaining passes
        nan = float("nan")
        n = 1_000
        frame = pl.DataFrame({
            "hole": [1.0, None] + [2.0] * (n - 2),
            "flag": [1.0, nan] + [2.0] * (n - 2),
            "clean": [float(i) for i in range(n)],
            "empty": pl.Series([None] * n, dtype = pl.Float64),
        })
        same = lambda a, b: all(x == y or (x != x and y != y) for x, y in zip(a, b))
        for policy in ("propagate", "omit"):
            eager = rl.median(frame, nan_policy = policy)
            lazy = rl.median(frame.lazy(), nan_policy = policy)
            assert lazy.columns == frame.columns
            assert same(lazy.row(0), eager.row(0))
            many = rl.quantile(frame.lazy(), [0.25, 0.75], nan_policy = policy)
            for got, want in zip(many.rows(), rl.quantile(frame, [0.25, 0.75], nan_policy = policy).rows()):
                assert same(got, want)
        assert rl.median(frame.lazy(), nan_policy = "omit").row(0)[2] == 499.5
        # a column named like a regex is reached by position
        odd = frame.rename({"clean": "^clean$"})
        assert rl.median(odd.lazy(), nan_policy = "omit").row(0)[2] == 499.5

    def test_42(self):
        # Past the parallel floor, many levels still read the true order statistics
        rng = random.Random(3)
        vals = [rng.gauss(0.0, 1.0) for _ in range(100_000)]
        qs = [rng.random() for _ in range(500)]
        srt = sorted(vals)
        want = [srt[math.floor(q * (len(srt) - 1))] for q in qs]
        assert rl.quantile(pl.Series("v", vals), qs, method = "lower") == want
        assert rl.quantile(pl.LazyFrame({"v": vals}), qs, method = "lower")["v"].to_list() == want

    def test_43(self):
        # The narrow integers answer as the same values held as floats, on every route
        qs = [0.0, 0.1, 1 / 3, 0.5, 0.9, 1.0]
        vals = [None if i % 11 == 0 else (i * 37) % 101 for i in range(1_000)]
        floats = pl.Series("v", vals, dtype = pl.Float64)
        for dt in (pl.Int8, pl.Int16, pl.Int32, pl.UInt8, pl.UInt16, pl.UInt32):
            s = pl.Series("v", vals, dtype = dt)
            for m in ("linear", "lower", "higher", "nearest", "midpoint"):
                want = rl.quantile(floats, qs, method = m, nan_policy = "omit")
                assert rl.quantile(s, qs, method = m, nan_policy = "omit") == want
                assert rl.quantile(s.sort(), qs, method = m, nan_policy = "omit") == want
                assert rl.quantile(s.to_frame().lazy(), qs, method = m,
                                   nan_policy = "omit")["v"].to_list() == want
            assert rl.min(s, nan_policy = "omit") == rl.min(floats, nan_policy = "omit")
            assert rl.max(s.to_frame().lazy(), nan_policy = "omit").row(0)[0] == \
                   rl.max(floats, nan_policy = "omit")

    def test_44(self):
        # Past the parallel grain, an extreme is the same whatever the split
        nan = float("nan")
        omit = {"nan_policy": "omit"}
        rng = random.Random(4)
        vals = [None if i % 17 == 0 else nan if i % 19 == 0 else rng.uniform(-5.0, 5.0)
                for i in range(100_000)]
        kept = lambda v: [x for x in v if x is not None and x == x]
        s = pl.Series("v", vals)
        assert rl.min(s, **omit) == min(kept(vals))
        assert rl.max(s, **omit) == max(kept(vals))
        assert math.isnan(rl.min(s))
        with pytest.raises(ValueError):
            rl.max(s, nan_policy = "raise")

        # a slice starts mid-byte in the validity bitmap, and chunks each carry their own
        cut = s.slice(37, 90_000)
        assert rl.min(cut, **omit) == min(kept(vals[37:90_037]))
        assert rl.max(cut, **omit) == max(kept(vals[37:90_037]))
        chunked = pl.concat([s.slice(i, 1_000) for i in range(0, 100_000, 1_000)], rechunk = False)
        assert rl.min(chunked, **omit) == min(kept(vals))
        lazy = pl.LazyFrame({"v": vals})
        assert rl.min(lazy, **omit).row(0) == (min(kept(vals)),)
        assert rl.max(lazy, **omit).row(0) == (max(kept(vals)),)
        assert math.isnan(rl.max(lazy).row(0)[0])

        # the keys stay exact past 2**53, and a signed zero is still reported as +0.0
        big = pl.Series("v", [2 ** 60 + i for i in range(100_000)], dtype = pl.Int64)
        assert rl.max(big) == float(2 ** 60 + 99_999)
        assert rl.min(pl.LazyFrame({"v": big})).row(0) == (float(2 ** 60),)
        assert math.copysign(1.0, rl.min(pl.Series("v", [-0.0] * 100_000))) == 1.0

        # nothing to report
        assert math.isnan(rl.min(pl.Series("v", [nan] * 100_000), **omit))
        assert math.isnan(rl.max(pl.Series("v", [None] * 100_000, dtype = pl.Float64), **omit))

    def test_45(self):
        # A query that cannot be collected has no rows to count, under any policy: an error in
        # a column is raised, even beside a healthy one or past the first batch
        lf = pl.LazyFrame({"s": ["a", "1"], "x": [1.0, 2.0]})
        bad = lf.with_columns(n = pl.col("s").cast(pl.Int64))
        late = pl.LazyFrame({"s": ["1"] * 2_000_000 + ["a"]}).select(pl.col("s").cast(pl.Int64))
        for q in (bad.select("n"), bad.select("n", "x"), late):
            for policy in ("propagate", "omit", "raise"):
                with pytest.raises(ValueError, match = "conversion"):
                    rl.len(q, nan_policy = policy)

    def test_46(self):
        # `len` rejects a non-numeric column under every policy, whichever way it counts
        df = pl.DataFrame({"x": [1.0, None], "s": ["a", "b"]})
        for policy in ("propagate", "omit", "raise"):
            for bad in (pl.Series(["a", "b"]), df, df.lazy()):
                with pytest.raises(ValueError, match = "expected a numeric column"):
                    rl.len(bad, nan_policy = policy)
            with pytest.raises(pl.exceptions.ComputeError, match = "expected a numeric column"):
                df.select(expr.stats.len("s", nan_policy = policy))

    def test_47(self):
        # 'propagate' counts every row in each input form and inside each group; 'omit' does not
        nan = float("nan")
        df = pl.DataFrame({"x": [1.0, None, nan, 4.0], "y": [1, None, 3, 4],
                           "z": [1.5, 2.5, 3.5, 4.5]})
        assert rl.len(df).row(0) == (4, 4, 4)
        assert rl.len(df, nan_policy = "omit").row(0) == (2, 3, 4)
        assert rl.len(df.lazy()).row(0) == (4, 4, 4)
        assert rl.len(df.lazy()).schema == {c: pl.UInt64 for c in df.columns}
        assert rl.len(pl.LazyFrame(schema = {"x": pl.Float64})).row(0) == (0,)
        g = pl.DataFrame({"g": ["a", "a", "b"], "v": [1.0, None, nan]})
        out = g.group_by("g", maintain_order = True).agg(expr.stats.len("v"))
        assert out["v"].to_list() == [2, 1] and out.schema["v"] == pl.UInt64

    def test_48(self):
        # A LazyFrame's rows are counted after everything in the query that changes them
        lf = pl.LazyFrame({"k": [1, 1, 2, 3], "v": [1.0, None, float("nan"), 4.0]})
        for q in (lf.filter(pl.col("k") > 1), lf.filter(pl.col("k") > 9), lf.head(2),
                  lf.unique("k", keep = "first"), lf.select("v").drop_nulls()):
            want = q.collect()
            assert rl.len(q).row(0) == (want.height,) * want.width

    def test_49(self):
        # NaNs are counted among the valid slots only: at any slice offset, at lengths around
        # the 64-row block and the parallel split, across chunks, and never under a null
        nan = float("nan")
        rng = random.Random(11)
        vals = [rng.choice((1.0, nan, None)) for _ in range(50_000)]
        s = pl.Series("x", vals, dtype = pl.Float64)
        for dt in (pl.Float64, pl.Float32):
            c = s.cast(dt)
            for offset in (0, 1, 3, 8, 63, 64, 67):
                for length in (0, 1, 63, 64, 65, 127, 128, 129, 1_000, 16_384, 16_385, 40_000):
                    want = sum(v is not None and v == v for v in vals[offset:offset + length])
                    assert rl.len(c.slice(offset, length), nan_policy = "omit") == want
        chunks = pl.concat([s.slice(0, 100), s.slice(100)], rechunk = False)
        assert rl.len(chunks, nan_policy = "omit") == sum(v is not None and v == v for v in vals)

        # `_from_buffers` is the one way to put a NaN under a null on purpose
        data = pl.Series([1.0, nan, 2.0, nan], dtype = pl.Float64)
        holes = pl.Series._from_buffers(pl.Float64, data, pl.Series([True, False, True, False]))
        assert rl.len(holes, nan_policy = "omit") == 2
        assert rl.len(holes) == 4
