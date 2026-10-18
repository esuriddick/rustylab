#-----------------------------------------------------------------------------#
# ---- INSTALLED MODULES
#-----------------------------------------------------------------------------#
import pytest
import polars as pl
from rustylab import expr, stats as rl
import math
import numpy as np
from fractions import Fraction
from decimal import Decimal, localcontext
from scipy import stats as sc

#-----------------------------------------------------------------------------#
# ---- CONFIGURATION
#-----------------------------------------------------------------------------#
abs_thresh = 1e-15
rel_thresh = 1e-12
default_abs_thresh = 1e-12
default_rel_thresh = 1e-6

#-----------------------------------------------------------------------------#
# ---- ORACLE
#-----------------------------------------------------------------------------#
def exact_t(vals, popmean):
    """The t-statistic in exact rational arithmetic - an oracle SciPy itself misses."""
    fr = [Fraction(v) for v in vals]
    n = len(fr)
    mean = sum(fr) / n
    var = sum((x - mean) ** 2 for x in fr) / (n - 1)
    return float(mean - Fraction(popmean)) / math.sqrt(float(var) / n)

def exact_t_rounded(vals, popmean):
    """The t-statistic rounded once, to the nearest double: `exact_t` rounds the mean and the
    variance on the way, so it can sit an ulp or two away from it."""
    d = [Fraction(v) - Fraction(popmean) for v in vals]
    n = len(d)
    s = sum(d)
    t2 = s * s * (n - 1) / (n * sum(x * x for x in d) - s * s)
    with localcontext() as ctx:
        ctx.prec = 60
        t = (Decimal(t2.numerator) / Decimal(t2.denominator)).sqrt()
    return math.copysign(float(t), s)

def row(res, i = 0, ci = False):
    """One row of a result frame, in the order SciPy's result object reports."""
    names = ["statistic", "pvalue", "df"] + (["ci_lower", "ci_upper"] if ci else [])
    return [res[name][i] for name in names]

#-----------------------------------------------------------------------------#
# ---- POLARS CONTRACT
#-----------------------------------------------------------------------------#
class TestTtest1sampPolarsContract:
    def test_01(self):
        lf = pl.LazyFrame({"x": [1.0, 2.0, 3.0, 4.0]})
        out = lf.select(result = expr.stats.ttest_1samp("x", 2.0, 0.95)).collect()
        assert out.height == 1
        assert out["result"].dtype == pl.Struct({
            "statistic": pl.Float64,
            "pvalue":    pl.Float64,
            "df":        pl.Float64,
            "ci_lower":  pl.Float64,
            "ci_upper":  pl.Float64,
        })

#-----------------------------------------------------------------------------#
# ---- TTEST_1SAMP(a, popmean, confidence_level = None, alternative = 'two-sided', nan_policy = 'propagate')
#-----------------------------------------------------------------------------#
class TestTtest1samp:
    def test_01(self):
        # Hand-picked, well-conditioned samples against SciPy
        samples = [
            [5.1, 4.9, 6.2, 5.7, 5.5, 5.0, 6.1, 5.8],
            [1.0, 2.0, 3.0, 4.0, 5.0],
            [-3.0, -1.0, 0.5, 2.0],
            [1e-8, 2e-8, 3e-8, 4e-8],
            [0.0, 0.0, 0.0, 1.0],
        ]
        popmeans = [5.0, 3.0, 0.0, 2.5e-8, 0.25]
        outs, refs = [], []
        for a, popmean in zip(samples, popmeans):
            ref   = sc.ttest_1samp(a, popmean)
            outs += row(rl.ttest_1samp(a, popmean))
            refs += [ref.statistic, ref.pvalue, ref.df]
        assert outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh)

    def test_02(self):
        # Randomized sweep
        rng = np.random.RandomState(42)
        outs, refs = [], []
        for _ in range(200):
            n = int(rng.randint(2, 300))
            a = rng.uniform(-1000.0, 1000.0, n)
            popmean = float(rng.uniform(-100.0, 100.0))
            ref   = sc.ttest_1samp(a, popmean)
            outs += row(rl.ttest_1samp(pl.Series(a), popmean))
            refs += [ref.statistic, ref.pvalue, ref.df]
        assert outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh)

    def test_03(self):
        # One-sided alternatives
        rng = np.random.RandomState(43)
        outs, refs = [], []
        for _ in range(100):
            a = rng.normal(0.0, 1.0, int(rng.randint(2, 120)))
            popmean = float(rng.uniform(-1.0, 1.0))
            for alternative in ["two-sided", "less", "greater"]:
                ref   = sc.ttest_1samp(a, popmean, alternative = alternative)
                outs += row(rl.ttest_1samp(pl.Series(a), popmean, alternative = alternative))
                refs += [ref.statistic, ref.pvalue, ref.df]
        assert outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh)

    def test_04(self):
        # Confidence intervals, including the half-infinite one-sided ones
        rng = np.random.RandomState(44)
        outs, refs = [], []
        for _ in range(100):
            a = rng.normal(5.0, 2.0, int(rng.randint(2, 120)))
            popmean = float(rng.uniform(4.0, 6.0))
            level = float(rng.uniform(0.5, 0.999))
            for alternative in ["two-sided", "less", "greater"]:
                ref   = sc.ttest_1samp(a, popmean, alternative = alternative)
                ci    = ref.confidence_interval(level)
                outs += row(rl.ttest_1samp(pl.Series(a), popmean,
                                           confidence_level = level,
                                           alternative = alternative), ci = True)
                refs += [ref.statistic, ref.pvalue, ref.df, ci.low, ci.high]
        assert outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh)

        # The one-sided bounds really are infinite, not merely large
        res = rl.ttest_1samp([1.0, 2.0, 3.0], 2.0, confidence_level = 0.95, alternative = "greater")
        assert res["ci_upper"][0] == float("inf")
        res = rl.ttest_1samp([1.0, 2.0, 3.0], 2.0, confidence_level = 0.95, alternative = "less")
        assert res["ci_lower"][0] == float("-inf")

    def test_05(self):
        # nan_policy against SciPy
        a = [5.1, 4.9, float("nan"), 5.7, 6.0]
        outs, refs = [], []
        for policy in ["propagate", "omit"]:
            ref   = sc.ttest_1samp(a, 5.0, nan_policy = policy)
            outs += row(rl.ttest_1samp(a, 5.0, nan_policy = policy))
            refs += [ref.statistic, ref.pvalue, ref.df]
        assert outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh, nan_ok=True)

        # 'propagate' takes the interval down with it
        res = rl.ttest_1samp(a, 5.0, confidence_level = 0.95)
        assert all(math.isnan(v) for v in row(res, ci = True))

        # 'raise' raises
        with pytest.raises(ValueError):
            rl.ttest_1samp(a, 5.0, nan_policy = "raise")

        # ... and does not, when there is nothing missing
        assert not math.isnan(rl.ttest_1samp([1.0, 2.0, 3.0], 2.0, nan_policy = "raise")["df"][0])

    def test_06(self):
        # A Polars null is a missing observation, exactly like a NaN
        with_null = pl.Series([5.1, 4.9, None, 5.7, 6.0])
        with_nan  = pl.Series([5.1, 4.9, float("nan"), 5.7, 6.0])
        outs, refs = [], []
        for policy in ["propagate", "omit"]:
            outs += row(rl.ttest_1samp(with_null, 5.0, nan_policy = policy))
            refs += row(rl.ttest_1samp(with_nan,  5.0, nan_policy = policy))
        assert outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh, nan_ok=True)

        with pytest.raises(ValueError):
            rl.ttest_1samp(with_null, 5.0, nan_policy = "raise")

        # A list carries None the same way, and reduces through the same kernel
        assert row(rl.ttest_1samp([5.1, 4.9, None, 5.7, 6.0], 5.0, nan_policy = "omit")) == \
            pytest.approx(row(rl.ttest_1samp(with_null, 5.0, nan_policy = "omit")),
                          abs=abs_thresh, rel=rel_thresh)

    @pytest.mark.filterwarnings("ignore: Precision loss occurred in moment calculation")
    def test_07(self):
        # Zero variance: infinite statistic away from the mean, NaN on it, and an
        # interval that has collapsed onto the mean
        for popmean in [0.0, 1.0]:
            res = rl.ttest_1samp([1.0, 1.0, 1.0], popmean, confidence_level = 0.95)
            ref = sc.ttest_1samp([1.0, 1.0, 1.0], popmean)
            assert row(res) == pytest.approx([ref.statistic, ref.pvalue, ref.df],
                                             abs=abs_thresh, rel=rel_thresh, nan_ok=True)
            assert (res["ci_lower"][0], res["ci_upper"][0]) == (1.0, 1.0)

        # n = 1 keeps df = 0; n = 0 has no df at all
        res = rl.ttest_1samp([5.0], 0.0)
        assert math.isnan(res["statistic"][0]) and res["df"][0] == 0.0
        res = rl.ttest_1samp(pl.Series([], dtype = pl.Float64), 0.0)
        assert math.isnan(res["statistic"][0]) and math.isnan(res["df"][0])

        # An infinity is a value, not a missing observation: df still counts it
        res = rl.ttest_1samp([1.0, 2.0, float("inf")], 0.0)
        assert math.isnan(res["statistic"][0]) and res["df"][0] == 2.0

        # Identical values whose shift is inexact still degenerate cleanly, on every path
        vals = [0.001] * 50
        for res in [
            rl.ttest_1samp(vals, 1.0, confidence_level = 0.95),
            rl.ttest_1samp(pl.Series(vals), 1.0, confidence_level = 0.95),
            rl.ttest_1samp(pl.LazyFrame({"a": vals}), 1.0, confidence_level = 0.95),
        ]:
            assert (res["statistic"][0], res["pvalue"][0]) == (float("-inf"), 0.0)
            assert (res["ci_lower"][0], res["ci_upper"][0]) == (0.001, 0.001)
        out = (pl.DataFrame({"g": ["x"] * 50, "v": vals})
               .group_by("g").agg(expr.stats.ttest_1samp("v", 1.0, 0.95).alias("r")).unnest("r"))
        assert (out["statistic"][0], out["ci_lower"][0], out["ci_upper"][0]) == (float("-inf"), 0.001, 0.001)

        # Long enough to take the parallel branch, and the interval lands on the value exactly
        res = rl.ttest_1samp(pl.Series([0.7] * 1_000_000), -5.0, confidence_level = 0.95)
        assert res["statistic"][0] == float("inf")
        assert (res["ci_lower"][0], res["ci_upper"][0]) == (0.7, 0.7)

        # A shift that overflows keeps every output NaN, the interval included
        res = rl.ttest_1samp([1.7e308] * 3, -1.7e308, confidence_level = 0.95)
        assert all(math.isnan(v) for v in row(res, ci = True)[:2] + row(res, ci = True)[3:])

    def test_08(self):
        # Unknown option strings
        for alternative in ["twosided", "two_sided", "TWO-SIDED", "", "both"]:
            with pytest.raises(ValueError):
                rl.ttest_1samp([1.0, 2.0, 3.0], 2.0, alternative = alternative)
        for policy in ["ignore", "drop", "PROPAGATE", ""]:
            with pytest.raises(ValueError):
                rl.ttest_1samp([1.0, 2.0, 3.0], 2.0, nan_policy = policy)

    def test_09(self):
        # Parameter violations raise; they are the caller's mistake, not one column's
        for popmean in [float("inf"), float("-inf"), float("nan"), "abc", complex(1, 1)]:
            with pytest.raises(Exception):
                rl.ttest_1samp([1.0, 2.0, 3.0], popmean)
        for level in [-0.1, 1.1, float("nan"), float("inf"), "abc"]:
            with pytest.raises(Exception):
                rl.ttest_1samp([1.0, 2.0, 3.0], 2.0, confidence_level = level)

    def test_10(self):
        # A Python list is reported under the parameter's name
        res  = rl.ttest_1samp([1.0, 2.0, 3.0, 4.0], 2.0)
        want = row(res)
        assert res["column"].to_list() == ["a"]
        assert res.columns == ["column", "statistic", "pvalue", "df"]

        # Integers are cast, not rejected
        assert row(rl.ttest_1samp([1, 2, 3, 4], 2.0)) == \
            pytest.approx(want, abs=abs_thresh, rel=rel_thresh)

        # Any other iterable still works, like `misc.fsum`
        assert row(rl.ttest_1samp((1.0, 2.0, 3.0, 4.0), 2.0)) == \
            pytest.approx(want, abs=abs_thresh, rel=rel_thresh)
        assert row(rl.ttest_1samp((x for x in [1.0, 2.0, 3.0, 4.0]), 2.0)) == \
            pytest.approx(want, abs=abs_thresh, rel=rel_thresh)

        # A non-numeric element raises
        with pytest.raises(Exception):
            rl.ttest_1samp([1.0, "two", 3.0], 2.0)

    def test_11(self):
        # A Series keeps its own name; an unnamed one falls back to the parameter's
        assert rl.ttest_1samp(pl.Series("x", [1.0, 2.0, 3.0]), 2.0)["column"].to_list() == ["x"]
        assert rl.ttest_1samp(pl.Series([1.0, 2.0, 3.0]), 2.0)["column"].to_list() == ["a"]

        # An integer column is cast to Float64, it is not rejected
        assert row(rl.ttest_1samp(pl.Series([1, 2, 3]), 2.0)) == \
            pytest.approx(row(rl.ttest_1samp(pl.Series([1.0, 2.0, 3.0]), 2.0)),
                          abs=abs_thresh, rel=rel_thresh)

        # A non-numeric dtype raises, and a Utf8 column is never parsed into floats
        with pytest.raises(ValueError):
            rl.ttest_1samp(pl.Series(["a", "b"]), 2.0)
        with pytest.raises(ValueError):
            rl.ttest_1samp(pl.Series(["1.0", "2.0"]), 2.0)

    def test_12(self):
        # A DataFrame is one row per column, in column order
        df = pl.DataFrame({"a": [1.0, 2.0, 3.0, 4.0], "b": [10.0, 12.0, 11.0, 13.0]})
        res = rl.ttest_1samp(df, 2.0)
        assert res.height == 2
        assert res["column"].to_list() == ["a", "b"]
        outs, refs = [], []
        for i, col in enumerate(["a", "b"]):
            ref   = sc.ttest_1samp(df[col].to_list(), 2.0)
            outs += row(res, i)
            refs += [ref.statistic, ref.pvalue, ref.df]
        assert outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh)

        # One popmean per column
        res = rl.ttest_1samp(df, [2.0, 11.0])
        outs, refs = [], []
        for i, (col, popmean) in enumerate(zip(["a", "b"], [2.0, 11.0])):
            ref   = sc.ttest_1samp(df[col].to_list(), popmean)
            outs += row(res, i)
            refs += [ref.statistic, ref.pvalue, ref.df]
        assert outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh)

        # popmean may arrive as a Series, a DataFrame or a LazyFrame
        ref = sc.ttest_1samp([10.0, 12.0, 11.0, 13.0], 11.0)
        for popmean in [pl.Series([2.0, 11.0]),
                        pl.DataFrame({"p": [2.0, 11.0]}),
                        pl.LazyFrame({"p": [2.0, 11.0]}),
                        pl.DataFrame({"x": [2.0], "y": [11.0]})]:
            assert row(rl.ttest_1samp(df, popmean), 1) == \
                pytest.approx([ref.statistic, ref.pvalue, ref.df],
                              abs=abs_thresh, rel=rel_thresh,)

        # A length that is neither 1 nor the number of columns cannot broadcast
        with pytest.raises(ValueError):
            rl.ttest_1samp(df, [1.0, 2.0, 3.0])

        # One non-numeric column still raises
        with pytest.raises(ValueError):
            rl.ttest_1samp(pl.DataFrame({"a": [1.0, 2.0], "b": ["x", "y"]}), 1.0)

    def test_13(self):
        # A LazyFrame pushes the aggregation into the query and is never materialised.
        # The eager and streaming paths run the same VarState kernel but are free to
        # partition the work differently.
        data = {"a": [float(i) for i in range(1000)], "b": [float(i) * 0.5 for i in range(1000)]}
        lf = pl.LazyFrame(data)
        got  = rl.ttest_1samp(lf, 400.0, confidence_level = 0.95)
        want = rl.ttest_1samp(pl.DataFrame(data), 400.0, confidence_level = 0.95)
        assert got["column"].to_list() == want["column"].to_list()
        outs, refs = [], []
        for i, name in enumerate(["a", "b"]):
            ref   = sc.ttest_1samp(data[name], 400.0)
            outs += row(got, i, ci = True) + row(got, i)
            refs += row(want, i, ci = True) + [ref.statistic, ref.pvalue, ref.df]
        assert outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh)

        # A predicate that removes every row still gives one row per column
        res = rl.ttest_1samp(lf.filter(pl.col("a") > 1e9), 400.0)
        assert res.height == 2
        assert all(math.isnan(v) for v in row(res, 0))

        # Nulls and NaNs survive the round trip through the query
        lf2 = pl.LazyFrame({"a": [1.0, None, 3.0, float("nan"), 5.0]})
        assert math.isnan(rl.ttest_1samp(lf2, 2.0)["statistic"][0])
        assert rl.ttest_1samp(lf2, 2.0, nan_policy = "omit")["df"][0] == 2.0
        with pytest.raises(ValueError):
            rl.ttest_1samp(lf2, 2.0, nan_policy = "raise")

        # A non-numeric column raises before any data is read
        with pytest.raises(ValueError):
            rl.ttest_1samp(pl.LazyFrame({"a": [1.0], "b": ["x"]}), 1.0)

    def test_14(self):
        # confidence_level = None omits the columns entirely
        res = rl.ttest_1samp([1.0, 2.0, 3.0], 2.0)
        assert res.columns == ["column", "statistic", "pvalue", "df"]

        res = rl.ttest_1samp([1.0, 2.0, 3.0], 2.0, confidence_level = 0.95)
        assert res.columns == ["column", "statistic", "pvalue", "df", "ci_lower", "ci_upper"]
        assert res.schema["column"] == pl.String
        for name in ["statistic", "pvalue", "df", "ci_lower", "ci_upper"]:
            assert res.schema[name] == pl.Float64

        # ... and broadcasts per column, just like popmean
        df = pl.DataFrame({"a": [1.0, 2.0, 3.0, 4.0], "b": [1.0, 2.0, 3.0, 4.0]})
        res = rl.ttest_1samp(df, 2.0, confidence_level = [0.90, 0.99])
        assert res["ci_lower"][0] > res["ci_lower"][1]
        outs, refs = [], []
        for i, level in enumerate([0.90, 0.99]):
            ref   = sc.ttest_1samp([1.0, 2.0, 3.0, 4.0], 2.0)
            ci    = ref.confidence_interval(level)
            outs += row(res, i, ci = True)
            refs += [ref.statistic, ref.pvalue, ref.df, ci.low, ci.high]
        assert outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh)

    def test_15(self):
        # The expression form agrees with the eager one
        data = {"x": [5.1, 4.9, 6.2, 5.7, 5.5, 5.0, 6.1, 5.8]}
        want = rl.ttest_1samp(data["x"], 5.0, confidence_level = 0.95)
        out = pl.DataFrame(data).select(
            result = expr.stats.ttest_1samp("x", 5.0, 0.95)).unnest("result")
        assert out.shape == (1, 5)
        names = ["statistic", "pvalue", "df", "ci_lower", "ci_upper"]
        assert [out[c][0] for c in names] == \
            pytest.approx(row(want, ci = True), abs=abs_thresh, rel=rel_thresh)

        # Without a confidence level the two interval fields are NaN
        out = pl.DataFrame(data).select(
            result = expr.stats.ttest_1samp("x", 5.0)).unnest("result")
        assert math.isnan(out["ci_lower"][0]) and math.isnan(out["ci_upper"][0])

        # 'raise' fails the query rather than nulling the cell
        with pytest.raises(Exception):
            (pl.DataFrame({"x": [1.0, None, 3.0]})
                .select(result = expr.stats.ttest_1samp("x", 1.0, nan_policy = "raise")))

        # Name of the column is statistic
        assert pl.DataFrame({"x": [1.0, 2.0, 3.0]}).select(expr.stats.ttest_1samp("x", 2.0)).columns == ["statistic"]

    def test_16(self):
        # Called once per group
        df = pl.DataFrame({
            "g": ["x"] * 5 + ["y"] * 5,
            "v": [1.0, 2.0, 3.0, 4.0, 5.0, 10.0, 12.0, 11.0, 13.0, 14.0],
        })
        out = (df.group_by("g")
                 .agg(expr.stats.ttest_1samp("v", 3.0).alias("r"))
                 .sort("g")
                 .unnest("r"))
        assert out.height == 2
        outs, refs = [], []
        for i, vals in enumerate([[1.0, 2.0, 3.0, 4.0, 5.0], [10.0, 12.0, 11.0, 13.0, 14.0]]):
            ref   = sc.ttest_1samp(vals, 3.0)
            outs += [out["statistic"][i], out["pvalue"][i], out["df"][i]]
            refs += [ref.statistic, ref.pvalue, ref.df]
        assert outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh)

    def test_17(self):
        # The streaming engine agrees with the in-memory one
        lf = (pl.LazyFrame({"x": [float(i) % 97.0 for i in range(50_000)]})
                .select(result = expr.stats.ttest_1samp("x", 48.0, 0.95)))
        a = lf.collect(engine = "streaming").unnest("result")
        b = lf.collect(engine = "in-memory").unnest("result")
        names = ["statistic", "pvalue", "df", "ci_lower", "ci_upper"]
        assert [a[c][0] for c in names] == \
            pytest.approx([b[c][0] for c in names],
                          abs=abs_thresh, rel=rel_thresh)

    def test_18(self):
        # A long, badly-shifted column: the sample sits at 100 and popmean is 100, so
        # x̄ - μ₀ ≈ 5e-3 against values of ~1e2 - four digits of cancellation. SciPy
        # averages first and subtracts after, which costs it ~2.5e-12 relative here, so
        # the t-statistic and its p-value have to be exact rational arithmetic
        # rather than SciPy; the shifted exact sums land within 1 ulp. The result must
        # also not depend on the input arriving as a Series, a frame or a query.
        rng = np.random.RandomState(45)
        a   = rng.normal(100.0, 15.0, 100_000)
        ref = sc.ttest_1samp(a, 100.0)
        ref_exact = exact_t(a, 100.0)
        got = row(rl.ttest_1samp(pl.Series(a), 100.0))
        assert got == pytest.approx([ref_exact, 2.0 * sc.t.sf(abs(ref_exact), ref.df), ref.df],
                                    abs=abs_thresh, rel=rel_thresh)
        assert row(rl.ttest_1samp(pl.DataFrame({"a": a}), 100.0)) == \
            pytest.approx(got, abs=abs_thresh, rel=rel_thresh)
        assert row(rl.ttest_1samp(pl.LazyFrame({"a": a}), 100.0)) == \
            pytest.approx(got, abs=abs_thresh, rel=rel_thresh)

    def test_19(self):
        # Absolute accuracy floor on well-conditioned data, against exact rational
        # arithmetic rather than against SciPy.
        rng = np.random.RandomState(47)
        for popmean in [0.0, 1.0, -2.5]:
            a = [float(v) for v in rng.normal(1.0, 3.0, 200)]
            got = rl.ttest_1samp(pl.Series(a), popmean)["statistic"][0]
            assert got == pytest.approx(exact_t(a, popmean), abs=abs_thresh, rel=rel_thresh)

    def test_20(self):
        # The statistic is the nearest double to the exact t, and integers beyond 2^53 are
        # tested as themselves rather than as their nearest doubles
        rng = np.random.RandomState(53)
        for _ in range(500):
            a = [float(v) for v in rng.uniform(0.0, 10.0, 9)]
            popmean = float(rng.uniform(0.0, 10.0))
            assert rl.ttest_1samp(a, popmean)["statistic"][0] == exact_t_rounded(a, popmean)
        big = [2**53 + 1, 2**53 + 3, 2**53 + 4]
        want = exact_t_rounded(big, 2**53)
        for a in (big, pl.Series(big, dtype = pl.Int64), pl.Series(big, dtype = pl.UInt64)):
            assert rl.ttest_1samp(a, 2**53)["statistic"][0] == want

    def test_21(self):
        # A near-constant sample far from popmean: the shift's rounding error dl is wide enough
        # that dl² needs its own error term, or n·M2 cancels to a wrong or zero spread
        rng = np.random.RandomState(59)
        for _ in range(200):
            base = float(rng.uniform(0.5, 2.0))
            n = int(rng.choice([3, 5, 50, 2000]))
            a = [base + int(k) * math.ulp(base) for k in rng.randint(-2, 3, n)]
            if len(set(a)) < 2:
                continue
            popmean = -float(rng.uniform(0.5, 1.0)) * 1e9
            assert rl.ttest_1samp(a, popmean)["statistic"][0] == exact_t_rounded(a, popmean)

    def test_22(self):
        # The mean - the centre of the interval, so both bounds at level 0 - is the nearest
        # double to the exact mean even when it sits near zero far from popmean, where adding
        # popmean back onto Σ(x − popmean)/n would cancel to a few correct digits
        a = [6.322527182400628e-11, -0.0007938885751128173, 2.778269378523681e-08,
             -0.08051388480105333, -8.744220500533537e-13, 2.3801918634710773e-06]
        want = float(sum(map(Fraction, a)) / len(a))
        res = rl.ttest_1samp(a, 1e25, confidence_level = 0.0)
        assert res["ci_lower"][0] == res["ci_upper"][0] == want
        assert rl.ttest_1samp(pl.LazyFrame({"x": a}), 1e25, confidence_level = 0.0)["ci_lower"][0] == want
        out = (pl.DataFrame({"x": a})
                 .select(r = expr.stats.ttest_1samp("x", 1e25, 0.0))
                 .unnest("r"))
        assert out["ci_lower"][0] == want

        rng = np.random.RandomState(61)
        for _ in range(300):
            n = int(rng.randint(2, 10))
            popmean = 10.0 ** int(rng.randint(8, 31))
            a = [float(rng.uniform(-1.0, 1.0)) * 10.0 ** int(rng.randint(-12, 1)) for _ in range(n)]
            want = float(sum(map(Fraction, a)) / n)
            assert rl.ttest_1samp(a, popmean, confidence_level = 0.0)["ci_lower"][0] == want
