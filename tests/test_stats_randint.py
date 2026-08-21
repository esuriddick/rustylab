#-----------------------------------------------------------------------------#
# ---- INSTALLED MODULES
#-----------------------------------------------------------------------------#
import pytest
import polars as pl
from rustylab import expr, stats as rl
import numpy as np
from scipy import stats as sc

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
class TestRandintExamples:
    def test_rvs(self):
        assert rl.randint.rvs(1, 6, 0, 5, 123).to_list() == [3, 3, 2, 1, 5]
        assert rl.randint.rvs(10, 10, 5, 3).to_list() == [15, 15, 15]
        assert rl.randint.rvs(-3, 0, -2, 4, 101).to_list() == [-2, -5, -3, -2]

    def test_pmf(self):
        assert rl.randint.pmf(3, 1, 5, 0) == 0.2
        assert rl.randint.pmf(10, 10, 10, 0) == 1.0
        assert rl.randint.pmf(7, 0, 4, 3) == 0.2
 
    def test_cdf(self):
        assert rl.randint.cdf(2, 0, 4) == 0.6
        assert rl.randint.cdf(-5, 0, 4) == 0.0
        assert rl.randint.cdf(10, 3, 7, loc = 5) == 0.6
 
    def test_sf(self):
        assert rl.randint.sf(-1, 0, 4) == 1.0
        assert rl.randint.sf(1, 0, 4) == 0.6
        assert rl.randint.sf(4, 0, 4) == 0.0
 
    def test_ppf(self):
        assert rl.randint.ppf(0.0, 1, 6) == 1
        assert rl.randint.ppf(0.5, 1, 6) == 3
        assert rl.randint.ppf(0.9, 1, 6, loc = 10) == 16

    def test_isf(self):
        assert rl.randint.isf(0.3, 2, 9) == 7
        assert rl.randint.isf(0.5, 0, 100) == 50
        assert rl.randint.isf(0.0, 2, 9) == 9
 
    def test_median(self):
        assert rl.randint.median(0, 4) == 2
        assert rl.randint.median(0, 3) == 1
        assert rl.randint.median(10, 20, loc = 5) == 20
 
    def test_mean(self):
        assert rl.randint.mean(0, 0) == 0.0
        assert rl.randint.mean(2, 4) == 3.0
        assert rl.randint.mean(2, 4, loc = 10) == 13.0
 
    def test_var(self):
        assert rl.randint.var(0, 0) == 0.0
        assert rl.randint.var(2, 4) == 0.6666666666666666
        assert rl.randint.var(2, 4, loc = 10) == 0.6666666666666666
 
    def test_std(self):
        assert rl.randint.std(0, 0) == 0.0
        assert rl.randint.std(2, 4) == 0.816496580927726
        assert rl.randint.std(2, 4, loc = 10) == 0.816496580927726
 
    def test_interval(self):
        assert rl.randint.interval(0.95, 0, 10) == (0, 10)
        assert rl.randint.interval(0.90, 2, 6) == (2, 6)
        assert rl.randint.interval(0.80, 0, 3, 5) == (5, 8)

#-----------------------------------------------------------------------------#
# ---- POLARS EXPRESSION CONTRACT
#-----------------------------------------------------------------------------#
class TestRandintPolarsContract:
    def test_01(self):
        lf = pl.LazyFrame({"k": [1, 2, 3], "low": [0, 0, 2], "high": [4, 9, 6]})
        out = lf.with_columns(
            pmf      = expr.stats.randint.pmf("k", "low", "high"),
            cdf      = expr.stats.randint.cdf("k", "low", "high"),
            sf       = expr.stats.randint.sf("k", "low", "high"),
            ppf      = expr.stats.randint.ppf(pl.lit(0.5), "low", "high"),
            isf      = expr.stats.randint.isf(pl.lit(0.5), "low", "high"),
            median   = expr.stats.randint.median("low", "high"),
            mean     = expr.stats.randint.mean("low", "high"),
            var      = expr.stats.randint.var("low", "high"),
            std      = expr.stats.randint.std("low", "high"),
            rvs      = expr.stats.randint.rvs("low", "high", random_state=1),
            interval = expr.stats.randint.interval(pl.lit(0.95), "low", "high"),
        ).collect()
        assert out.height == 3
        assert out["interval"].dtype == pl.Struct({"lower": pl.Int64, "upper": pl.Int64})
        for name in ["ppf", "isf", "median", "rvs"]:
            assert out[name].dtype == pl.Int64
        for name in ["pmf", "cdf", "sf", "mean", "var", "std"]:
            assert out[name].dtype == pl.Float64

#-----------------------------------------------------------------------------#
# ---- RANDINT.RVS(low, high, loc, size, random_state)
#-----------------------------------------------------------------------------#
class TestRandintRVS:
    def test_01(self):
        out = rl.randint.rvs(1, 6, 0, 3, 123)
        assert len(out) == 3
        assert all(1 <= x <= 6 for x in out)

    def test_02(self):
        out1 = rl.randint.rvs(10, 20, 0, 5, 999)
        out2 = rl.randint.rvs(10, 20, 0, 5, 999)
        assert np.array_equal(out1, out2)

    def test_03(self):
        out = rl.randint.rvs(0, 10, 5, 100, 42)
        assert all(5 <= x <= 15 for x in out)

    def test_04(self):
        out = rl.randint.rvs(5, 5, 0, 10, 123)
        assert np.array_equal(out, np.array([5] * 10))

    def test_05(self):
        out = rl.randint.rvs(5, 5, 10, 10, 123)
        assert np.array_equal(out, np.array([15] * 10))

    def test_06(self):
        out = rl.randint.rvs(0, 0, 0, 10, 123)
        assert np.array_equal(out, np.array([0] * 10))

    def test_07(self):
        low, high = 0, 100
        samples = np.array(rl.randint.rvs(low, high, 0, 100000, 123))
        expected_mean = (low + high) / 2
        assert samples.mean() == pytest.approx(expected_mean, abs=1e-2, rel=1e-2)

    def test_08(self):
        low, high = 0, 100
        samples = np.array(rl.randint.rvs(low, high, 0, 100000, 123))
        expected_var = ((high - low + 1)**2 - 1) / 12
        assert samples.var() == pytest.approx(expected_var, abs=1e-2, rel=1e-2)

    def test_09(self):
        out = rl.randint.rvs(-10, 10, 0, 5000, 123)
        assert all(x >= -10 for x in out)

    def test_10(self):
        out = rl.randint.rvs(-10, 10, 0, 5000, 123)
        assert all(x <= 10 for x in out)

    def test_11(self):
        out = rl.randint.rvs(0, 10, 10, 5000, 123)
        assert all(10 <= x <= 20 for x in out)

    def test_12(self):
        low, high = -5, 5
        out = rl.randint.rvs(low, high, 0, 2000, 123)
        assert all(low <= x <= high for x in out)

    def test_13(self):
        low, high = 100, 200
        out = rl.randint.rvs(low, high, 0, 2000, 123)
        assert all(low <= x <= high for x in out)

    def test_14(self):
        for low in [-0.5, 1.5, 15, float('inf'), float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.randint.rvs(low, 10, 0, 5)
 
    def test_15(self):
        for high in [-0.5, 1.5, float('inf'), float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.randint.rvs(0, high, 0, 5)
 
    def test_16(self):
        for loc in [-0.1, 1.5, float('inf'), float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.randint.rvs(0, 10, loc, 5)
 
    def test_17(self):
        for size in [0, -1, -5, 1.5, float('inf'), float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.randint.rvs(0, 10, 0, size)
 
    def test_18(self):
        for random_state in [-1, 1.5, float('inf'), float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.randint.rvs(0, 10, 0, 5, random_state)

    def test_19(self):
        # The eager function is unchanged: scalar parameters, `size` draws. These are
        # the documented values, so they double as the guard on the `rvs_at` refactor.
        assert rl.randint.rvs(1, 6, 0, 5, 123).to_list() == [3, 3, 2, 1, 5]
        assert rl.randint.rvs(10, 10, 5, 3).to_list() == [15, 15, 15]
        assert rl.randint.rvs(-3, 0, -2, 4, 101).to_list() == [-2, -5, -3, -2]

        # ... and it does not take a Series, because `size` already fixes the length
        with pytest.raises(Exception):
            rl.randint.rvs(pl.Series([1, 2]), 6)
        with pytest.raises(Exception):
            rl.randint.rvs(1, pl.Series([6, 9]))

        # The expression draws once per row, so the frame supplies the size
        out = (pl.LazyFrame({"low": [1] * 7, "high": [6] * 7})
            .select(d = expr.stats.randint.rvs("low", "high", random_state=123))
            .collect())
        assert out.height == 7
        assert out["d"].dtype == pl.Int64
        assert all(1 <= v <= 6 for v in out["d"].to_list())

        # Same seed, same values
        again = (pl.LazyFrame({"low": [1] * 7, "high": [6] * 7})
            .select(d = expr.stats.randint.rvs("low", "high", random_state=123))
            .collect())
        assert again["d"].to_list() == out["d"].to_list()

        # Documented divergence: the expression is keyed by row index and the eager
        # form walks a sequential stream, so the same seed gives different values
        assert (pl.LazyFrame({"low": [1] * 200, "high": [6] * 200})
            .select(d = expr.stats.randint.rvs("low", "high", random_state=123))
            .collect())["d"].to_list() != rl.randint.rvs(1, 6, 0, 200, 123).to_list()

    def test_20(self):
        # Engine invariance - the reason the draw is keyed by row index
        lf = pl.LazyFrame({"low": [0] * 100_000, "high": [100] * 100_000})
        e = expr.stats.randint.rvs("low", "high", random_state=123)
        a = lf.select(d = e).collect(engine="in-memory")["d"].to_list()
        b = lf.select(d = e).collect(engine="streaming")["d"].to_list()
        assert a == b

        # A per-call stream would emit identical morsels
        assert a[:62_500] != a[62_500:]

        # Slicing is stable
        assert lf.select(d = e).head(3).collect()["d"].to_list() == a[:3]

        # A row's draw travels with the row: reversing the frame permutes the
        # results, it does not redraw them
        df = pl.DataFrame({"low": [0] * 50, "high": [100] * 50}).with_row_index("i")
        f = df.with_columns(d = expr.stats.randint.rvs("low", "high", random_state=7, index="i"))
        g = df.reverse().with_columns(d = expr.stats.randint.rvs("low", "high", random_state=7, index="i"))
        assert g.sort("i")["d"].to_list() == f["d"].to_list()

        # A wide range exercises `fastrand`'s rejection path, which consumes a variable
        # number of words per draw - the row keying has to survive that too
        lf = pl.LazyFrame({"low": [-(2**40)] * 100_000, "high": [2**40] * 100_000})
        e = expr.stats.randint.rvs("low", "high", random_state=321)
        assert lf.select(d = e).collect(engine="in-memory")["d"].to_list() == \
               lf.select(d = e).collect(engine="streaming")["d"].to_list()

    def test_21(self):
        # Per-row parameters, including `loc`
        out = (pl.LazyFrame({"low": [0, 0], "high": [10, 10], "loc": [0, 100]})
            .select(d = expr.stats.randint.rvs("low", "high", "loc", random_state=99))
            .collect())["d"].to_list()
        assert 0 <= out[0] <= 10
        assert 100 <= out[1] <= 110

        # A per-row range: each row must respect its own bounds
        out = (pl.LazyFrame({"low": [0, -50, 7], "high": [1, -40, 7]})
            .select(d = expr.stats.randint.rvs("low", "high", random_state=17))
            .collect())["d"].to_list()
        assert 0 <= out[0] <= 1
        assert -50 <= out[1] <= -40
        assert out[2] == 7

        # `low == high` is degenerate and `rvs_at` short-circuits it without touching
        # the generator, so every row is `low + loc` for any seed
        assert (pl.LazyFrame({"low": [3] * 32, "high": [3] * 32})
            .select(d = expr.stats.randint.rvs("low", "high", 7, random_state=5))
            .collect())["d"].to_list() == [10] * 32
        assert (pl.LazyFrame({"low": [3] * 32, "high": [3] * 32})
            .select(d = expr.stats.randint.rvs("low", "high", 7))
            .collect())["d"].to_list() == [10] * 32

        # Nulls and domain violations null the row. The `low` column is Float64 so the
        # non-integral and non-finite cases can share it with the integral ones - a
        # mixed int/float list is rejected by the Polars constructor, not by rustylab.
        out = (pl.LazyFrame({"low": [0.0, None, 20.0, 0.5, float("inf")],
                             "high": [10, 10, 10, 10, 10]})
            .select(d = expr.stats.randint.rvs("low", "high", random_state=1))
            .collect())["d"].to_list()
        assert out[0] is not None
        assert out[1] is None                      # null in
        assert out[2] is None                      # low > high
        assert out[3] is None                      # low not integral
        assert out[4] is None                      # low not finite

        # All-literal parameters still produce one draw per row, because the default
        # index supplies the length
        assert (pl.LazyFrame({"anything": [0] * 4})
            .select(d = expr.stats.randint.rvs(1, 6, random_state=1))
            .collect()).height == 4

        # Distributional sanity, mirroring the eager test_07 / test_08
        n_draws   = 100_000
        low, high = 0, 100
        vals = (pl.LazyFrame({"low": [low] * n_draws, "high": [high] * n_draws})
            .select(d = expr.stats.randint.rvs("low", "high", random_state=2024))
            .collect())["d"]
        n        = high - low + 1
        var_true = (n ** 2 - 1) / 12
        mu4      = (n ** 2 - 1) * (3 * n ** 2 - 7) / 240
        se_mean  = (var_true / n_draws) ** 0.5
        se_var   = ((mu4 - var_true ** 2) / n_draws) ** 0.5
        assert abs(vals.mean() - (low + high) / 2) < 6 * se_mean
        assert abs(vals.var() - var_true) < 6 * se_var

        # Uniform means every value in the support is hit and none outside it
        assert vals.min() == low and vals.max() == high
        assert vals.n_unique() == n

    def test_22(self):
        # Documented caveat: `pl.int_range(pl.len())` restarts at 0 inside each group,
        # so a fixed seed repeats the same draws in every group
        df = pl.DataFrame({"g": ["a"] * 50 + ["b"] * 50,
                           "low": [0] * 100, "high": [100] * 100})
        d = df.with_columns(
            d = expr.stats.randint.rvs("low", "high", random_state=5).over("g"))["d"].to_list()
        assert d[:50] == d[50:]

        d = (df.group_by("g", maintain_order=True)
            .agg(expr.stats.randint.rvs("low", "high", random_state=5)))["low"].to_list()
        assert d[0] == d[1]

        # ... and it is not a property of the seed: an unseeded expression draws one
        # base seed per call, and the call is flat, so the groups still coincide
        d = df.with_columns(
            d = expr.stats.randint.rvs("low", "high").over("g"))["d"].to_list()
        assert d[:50] == d[50:]

        # ... and a global row index is the documented fix
        d = (df.with_row_index("i")
            .with_columns(d = expr.stats.randint.rvs("low", "high", random_state=5, index="i").over("g"))
            )["d"].to_list()
        assert d[:50] != d[50:]

        # Documented caveat: independent columns need distinct seeds
        out = pl.DataFrame({"low": [0] * 100, "high": [100] * 100}).with_columns(
            x = expr.stats.randint.rvs("low", "high", random_state=1),
            y = expr.stats.randint.rvs("low", "high", random_state=2),
        )
        assert out["x"].to_list() != out["y"].to_list()

    def test_23(self):
        # The expression must accept the same seeds the eager form does, which means
        # the whole u64 range has to survive the pickled kwargs boundary
        for random_state in [0, 2**53, 2**63 - 1, 2**63, 2**64 - 1]:
            out = (pl.LazyFrame({"low": [1] * 4, "high": [6] * 4})
                .select(d = expr.stats.randint.rvs("low", "high", random_state=random_state))
                .collect())
            assert out.height == 4
            assert all(1 <= v <= 6 for v in out["d"].to_list())

        # Seeds either side of the signed boundary stay distinct
        def draw(random_state):
            return (pl.LazyFrame({"low": [0] * 50, "high": [100] * 50})
                .select(d = expr.stats.randint.rvs("low", "high", random_state=random_state))
                .collect())["d"].to_list()
        assert draw(2**63 - 1) != draw(2**63)

        # Rejected the same way the eager form rejects them, and on the Python side
        for random_state in ["abc", -1, 1.5, 2**64]:
            with pytest.raises(Exception):
                expr.stats.randint.rvs("low", "high", random_state=random_state)

#-----------------------------------------------------------------------------#
# ---- RANDINT.PMF(k, low, high, loc)
#-----------------------------------------------------------------------------#
class TestRandintPMF:
    def test_01(self):
        ks   = np.array([ 3,   0,   5,  -1,   6,  10,  50,  -3, 1000000,   7,   2,  20])
        lows = np.array([ 0,   0,   0,   0,   0,  10,   0, -10,       0,   0,   0,   0])
        highs= np.array([ 5,   5,   5,   5,   5,  10, 100,  -1, 2000000,   5,   5,   5])
        locs = np.array([ 0,   0,   0,   0,   0,   0,   0,   0,       0,   2,   2,  10])
        outs = np.array([rl.randint.pmf(int(k), int(low), int(high), int(loc))
                         for (k, low, high, loc) in zip(ks, lows, highs, locs)])
        refs = sc.randint.pmf(ks, lows, highs + 1, locs)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
 
    def test_02(self):
        rng  = np.random.RandomState(123)
        lows = rng.randint(-1000, 1000, 1000)
        highs= lows + rng.randint(0, 1000, 1000)
        locs = rng.randint(-1000, 1000, 1000)
        ks   = np.array([rng.randint(low + loc, high + loc + 1)
                         for (low, high, loc) in zip(lows, highs, locs)])
        outs = np.array([rl.randint.pmf(int(k), int(low), int(high), int(loc))
                         for (k, low, high, loc) in zip(ks, lows, highs, locs)])
        refs = sc.randint.pmf(ks, lows, highs + 1, locs)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
 
    def test_03(self):
        ks   = np.array([      0,  1000000,        500,  -1000001,  1000001,       10,      10])
        lows = np.array([      0,        0,          0,  -1000000,        0,       10,      10])
        highs= np.array([1000000,  1000000,    1000000,         0,  1000000,       10,      10])
        locs = np.array([      0,        0,          0,         0,        0,        0,       5])
        outs = np.array([rl.randint.pmf(int(k), int(low), int(high), int(loc))
                         for (k, low, high, loc) in zip(ks, lows, highs, locs)])
        refs = sc.randint.pmf(ks, lows, highs + 1, locs)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
 
    def test_04(self):
        for k in [-0.1, 1.5, float('inf'), float('nan')]:
            with pytest.raises(Exception):
                rl.randint.pmf(k, 0, 10)
 
    def test_05(self):
        for low in [-0.5, 1.5, 15, float('inf'), float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.randint.pmf(5, low, 10)
 
    def test_06(self):
        for high in [-0.5, 1.5, float('inf'), float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.randint.pmf(5, 0, high)
 
    def test_07(self):
        for loc in [-0.1, 1.5, float('inf'), float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.randint.pmf(5, 0, 10, loc)

    def test_08(self):
        # Multiple Polars Series
        assert rl.randint.pmf(pl.Series([2, 3]), 1, 5).to_list() == [
            rl.randint.pmf(2, 1, 5), rl.randint.pmf(3, 1, 5)
        ]
        assert rl.randint.pmf(3, pl.Series([1, 0]), 5).to_list() == [
            rl.randint.pmf(3, 1, 5), rl.randint.pmf(3, 0, 5)
        ]
        assert rl.randint.pmf(3, 1, pl.Series([5, 9])).to_list() == [
            rl.randint.pmf(3, 1, 5), rl.randint.pmf(3, 1, 9)
        ]
        assert rl.randint.pmf(pl.Series([2, 3]), pl.Series([1, 0]),
                              pl.Series([5, 9]), pl.Series([0, 2])).to_list() == [
            rl.randint.pmf(2, 1, 5, 0), rl.randint.pmf(3, 0, 9, 2)
        ]

        # A length-1 Series broadcasts like a scalar
        assert rl.randint.pmf(pl.Series([2, 3]), pl.Series([1]), 5).to_list() == [
            rl.randint.pmf(2, 1, 5), rl.randint.pmf(3, 1, 5)
        ]

        # Float64 out, named after the first Series argument
        out = rl.randint.pmf(pl.Series("k", [2, 3]), 1, 5)
        assert out.dtype == pl.Float64
        assert out.name == "k"
        assert rl.randint.pmf(3, pl.Series("low", [1, 0]), 5).name == "low"
        assert rl.randint.pmf(3, 1, pl.Series("high", [5, 9])).name == "high"

        # A DataFrame column is just a Series
        df = pl.DataFrame({"k": [2, 3], "low": [1, 0], "high": [5, 9]})
        assert rl.randint.pmf(df["k"], df["low"], df["high"]).to_list() == [
            rl.randint.pmf(2, 1, 5), rl.randint.pmf(3, 0, 9)
        ]

        # The support is bounded on both sides, so a `k` outside it is a value (0.0)
        # and not a violation
        assert rl.randint.pmf(pl.Series([-1000, 0, 6, 1000]), 1, 5).to_list() == [
            0.0, 0.0, 0.0, 0.0
        ]
        assert rl.randint.pmf(pl.Series([3, 4]), 1, 5, 10).to_list() == [0.0, 0.0]

        # `low == high` is degenerate, not a violation
        assert rl.randint.pmf(pl.Series([5, 6]), 5, 5).to_list() == [1.0, 0.0]

        # Input Violations
        assert rl.randint.pmf(pl.Series([3, None]), 1, 5).to_list()[1] is None
        assert rl.randint.pmf(3, pl.Series([1, None]), 5).to_list()[1] is None
        assert rl.randint.pmf(3, 1, pl.Series([5, None])).to_list()[1] is None
        assert rl.randint.pmf(3, 1, 5, pl.Series([0, None])).to_list()[1] is None
        assert all(x is None for x in rl.randint.pmf(pl.Series([None, None]), 1, 5).to_list())
        assert rl.randint.pmf(3, pl.Series([1, 9]), 5).to_list()[1] is None            # low > high
        assert rl.randint.pmf(3, 1, pl.Series([5, 0])).to_list()[1] is None            # low > high
        assert rl.randint.pmf(pl.Series([3.0, 3.5]), 1, 5).to_list()[1] is None        # k not integral
        assert rl.randint.pmf(3, pl.Series([1.0, 1.5]), 5).to_list()[1] is None        # low not integral
        assert rl.randint.pmf(3, 1, pl.Series([5.0, float("inf")])).to_list()[1] is None
        assert rl.randint.pmf(3, 1, pl.Series([5.0, float("nan")])).to_list()[1] is None
        assert rl.randint.pmf(3, 1, 5, pl.Series([0.0, 0.5])).to_list()[1] is None     # loc not integral

        # A whole float inside a Series is a valid integer parameter, it is not
        # truncated away - that is `screen_integral`, and it applies to the Series path
        assert rl.randint.pmf(pl.Series([3.0]), 1, 5).to_list() == [rl.randint.pmf(3, 1, 5)]
        assert rl.randint.pmf(3, pl.Series([1.0]), pl.Series([5.0])).to_list() == [
            rl.randint.pmf(3, 1, 5)
        ]

        # ... and only to the Series path: a float scalar in an integer position is
        # still a TypeError, exactly as it was before Polars support was added
        for bad in [(3, 1.0, 5), (3, 1, 5.0), (3.0, 1, 5)]:
            with pytest.raises(Exception):
                rl.randint.pmf(*bad)

        # The scalar path stays strict where the Series path nulls
        with pytest.raises(Exception):
            rl.randint.pmf(3, 9, 5)

        # Length of inputs mismatch
        with pytest.raises(ValueError, match="lengths don't match"):
            rl.randint.pmf(pl.Series([1, 2, 3]), pl.Series([0, 0]), 5)

    def test_09(self):
        data = {"k": [2, 3], "low": [1, 0], "high": [5, 9]}
        want = [rl.randint.pmf(2, 1, 5), rl.randint.pmf(3, 0, 9)]

        # Polars DataFrame
        out = pl.DataFrame(data).with_columns(result = expr.stats.randint.pmf("k", "low", "high"))
        assert out.columns == ["k", "low", "high", "result"]
        assert out["result"].dtype == pl.Float64
        assert out["result"].to_list() == want

        # Polars LazyFrame
        assert (pl.LazyFrame(data)
            .select(result = expr.stats.randint.pmf(pl.col("k"), pl.col("low"), pl.col("high")))
            .collect())["result"].to_list() == want

        # Literals broadcast against columns
        assert (pl.LazyFrame({"k": [2, 3]})
            .select(result = expr.stats.randint.pmf("k", 1, 5))
            .collect())["result"].to_list() == [rl.randint.pmf(2, 1, 5), rl.randint.pmf(3, 1, 5)]

        # `loc` defaults to 0 and is broadcastable per row
        assert (pl.LazyFrame({"k": [2, 3], "loc": [0, 1]})
            .select(result = expr.stats.randint.pmf("k", 1, 5, "loc"))
            .collect())["result"].to_list() == [rl.randint.pmf(2, 1, 5), rl.randint.pmf(3, 1, 5, 1)]

        # A bad row nulls that row rather than aborting the query
        assert (pl.LazyFrame({"low": [1, 9, None]})
            .select(result = expr.stats.randint.pmf(3, "low", 5))
            .collect())["result"].to_list() == [rl.randint.pmf(3, 1, 5), None, None]

        # The PMF sums to 1 over its own support, inside a single query
        assert (pl.LazyFrame({"k": list(range(1, 6))})
            .select(result = expr.stats.randint.pmf("k", 1, 5))
            .collect())["result"].sum() == pytest.approx(1.0, abs=abs_thresh, rel=rel_thresh)

        # The streaming engine agrees with the in-memory one
        lf = pl.LazyFrame({"k": list(range(50))}).select(result = expr.stats.randint.pmf("k", 0, 49))
        assert lf.collect(engine="streaming")["result"].to_list() == \
               lf.collect(engine="in-memory")["result"].to_list()

#-----------------------------------------------------------------------------#
# ---- RANDINT.CDF(k, low, high, loc)
#-----------------------------------------------------------------------------#
class TestRandintCDF:
    def test_01(self):
        ks   = np.array([  0,   2,   4,  10,  -5, 100, 101,  50,  -1,   5,  10, 999999,   5,  20, 170])
        lows = np.array([  0,   0,   0,   3,   0, 100, 100, -10,   5,   5,   0,      0,   0,  10, 100])
        highs= np.array([  4,   4,   4,   7,   4, 100, 100,  10,   5,   5, 1000000, 1000000, 4,  20, 300])
        locs = np.array([  0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,      0,   2,   5, 100])
        outs = np.array([rl.randint.cdf(int(k), int(low), int(high), int(loc))
                         for (k, low, high, loc) in zip(ks, lows, highs, locs)])
        refs = sc.randint.cdf(ks, lows, highs + 1, locs)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
 
    def test_02(self):
        rng  = np.random.RandomState(101)
        lows = rng.randint(-1000, 1000, 1000)
        highs= lows + rng.randint(0, 1000, 1000)
        locs = rng.randint(-1000, 1000, 1000)
        ks   = np.array([rng.randint(low + loc - 10, high + loc + 11)
                         for (low, high, loc) in zip(lows, highs, locs)])
        outs = np.array([rl.randint.cdf(int(k), int(low), int(high), int(loc))
                         for (k, low, high, loc) in zip(ks, lows, highs, locs)])
        refs = sc.randint.cdf(ks, lows, highs + 1, locs)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
 
    def test_03(self):
        ks   = np.array([      0,  1000000,  -1000001,   1000001,    500000,       10,       10])
        lows = np.array([      0,        0,  -1000000,         0,         0,       10,       10])
        highs= np.array([1000000,  1000000,         0,   1000000,   1000000,       10,       10])
        locs = np.array([      0,        0,         0,         0,         0,        0,        5])
        outs = np.array([rl.randint.cdf(int(k), int(low), int(high), int(loc))
                         for (k, low, high, loc) in zip(ks, lows, highs, locs)])
        refs = sc.randint.cdf(ks, lows, highs + 1, locs)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
 
    def test_04(self):
        for k in [-0.5, 1.5, float('inf'), float('nan'), "x"]:
            with pytest.raises(Exception):
                rl.randint.cdf(k, 0, 4)
 
    def test_05(self):
        for low in [-0.5, 1.5, 15, float('inf'), float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.randint.cdf(5, low, 10)
 
    def test_06(self):
        for high in [-0.5, 1.5, float('inf'), float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.randint.cdf(5, 0, high)
 
    def test_07(self):
        for loc in [-0.1, 1.5, float('inf'), float('nan'), "bad"]:
            with pytest.raises(Exception):
                rl.randint.cdf(5, 0, 4, loc)

    def test_08(self):
        # Multiple Polars Series
        assert rl.randint.cdf(pl.Series([1, 2]), 0, 4).to_list() == [
            rl.randint.cdf(1, 0, 4), rl.randint.cdf(2, 0, 4)
        ]
        assert rl.randint.cdf(2, pl.Series([0, 1]), 4).to_list() == [
            rl.randint.cdf(2, 0, 4), rl.randint.cdf(2, 1, 4)
        ]
        assert rl.randint.cdf(2, 0, pl.Series([4, 9])).to_list() == [
            rl.randint.cdf(2, 0, 4), rl.randint.cdf(2, 0, 9)
        ]
        assert rl.randint.cdf(pl.Series([1, 2]), pl.Series([0, 1]),
                              pl.Series([4, 9]), pl.Series([0, 2])).to_list() == [
            rl.randint.cdf(1, 0, 4, 0), rl.randint.cdf(2, 1, 9, 2)
        ]

        # Float64 out, named after the first Series argument, length-1 broadcasts
        out = rl.randint.cdf(pl.Series("k", [1, 2]), 0, 4)
        assert out.dtype == pl.Float64 and out.name == "k"
        assert rl.randint.cdf(pl.Series([1, 2]), pl.Series([0]), 4).to_list() == [
            rl.randint.cdf(1, 0, 4), rl.randint.cdf(2, 0, 4)
        ]

        # Both tails are values, not violations, and the CDF is monotone across them
        assert rl.randint.cdf(pl.Series([-1000, 0, 4, 1000]), 0, 4).to_list() == [
            0.0, rl.randint.cdf(0, 0, 4), 1.0, 1.0
        ]

        # Input Violations
        assert rl.randint.cdf(pl.Series([2, None]), 0, 4).to_list()[1] is None
        assert rl.randint.cdf(2, pl.Series([0, None]), 4).to_list()[1] is None
        assert rl.randint.cdf(2, 0, pl.Series([4, None])).to_list()[1] is None
        assert rl.randint.cdf(2, 0, 4, pl.Series([0, None])).to_list()[1] is None
        assert rl.randint.cdf(2, pl.Series([0, 9]), 4).to_list()[1] is None            # low > high
        assert rl.randint.cdf(pl.Series([2.0, 2.5]), 0, 4).to_list()[1] is None        # k not integral
        assert rl.randint.cdf(2, 0, pl.Series([4.0, float("inf")])).to_list()[1] is None

        # The scalar path stays strict where the Series path nulls
        with pytest.raises(Exception):
            rl.randint.cdf(2, 9, 4)

        # Length of inputs mismatch
        with pytest.raises(ValueError, match="lengths don't match"):
            rl.randint.cdf(pl.Series([1, 2, 3]), pl.Series([0, 0]), 4)

    def test_09(self):
        data = {"k": [1, 2], "low": [0, 1], "high": [4, 9]}
        want = [rl.randint.cdf(1, 0, 4), rl.randint.cdf(2, 1, 9)]

        out = pl.DataFrame(data).with_columns(result = expr.stats.randint.cdf("k", "low", "high"))
        assert out["result"].dtype == pl.Float64
        assert out["result"].to_list() == want

        assert (pl.LazyFrame(data)
            .select(result = expr.stats.randint.cdf("k", "low", "high"))
            .collect())["result"].to_list() == want

        # `loc` defaults to 0 and is broadcastable per row
        assert (pl.LazyFrame({"k": [1, 2], "loc": [0, 1]})
            .select(result = expr.stats.randint.cdf("k", 0, 4, "loc"))
            .collect())["result"].to_list() == [rl.randint.cdf(1, 0, 4), rl.randint.cdf(2, 0, 4, 1)]

        # cdf + sf == 1 inside a single query
        out = (pl.LazyFrame({"k": list(range(-2, 8))})
            .select(c = expr.stats.randint.cdf("k", 0, 4), s = expr.stats.randint.sf("k", 0, 4))
            .collect())
        assert [c + s for c, s in zip(out["c"].to_list(), out["s"].to_list())] == \
               pytest.approx([1.0] * out.height, abs=abs_thresh, rel=rel_thresh)

        # A bad row nulls that row rather than aborting the query
        assert (pl.LazyFrame({"low": [0, 9, None]})
            .select(result = expr.stats.randint.cdf(2, "low", 4))
            .collect())["result"].to_list() == [rl.randint.cdf(2, 0, 4), None, None]

        lf = pl.LazyFrame({"k": list(range(50))}).select(result = expr.stats.randint.cdf("k", 0, 49))
        assert lf.collect(engine="streaming")["result"].to_list() == \
               lf.collect(engine="in-memory")["result"].to_list()

#-----------------------------------------------------------------------------#
# ---- RANDINT.SF(k, low, high, loc)
#-----------------------------------------------------------------------------#
class TestRandintSF:
    def test_01(self):
        ks   = np.array([ -1,   0,   1,   4,   5,   3,   0,  10, -100,  10,  11, 500, 999,   5, 100, 200])
        lows = np.array([  0,   0,   0,   0,   0,  -2,  -5,   5,   0,  10,  10,   0,   0,   0,  50, 100])
        highs= np.array([  4,   4,   4,   4,   4,   2,   5,  15,  10,  10,  10, 1000, 1000,  4, 150, 300])
        locs = np.array([  0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   2,  20,  50])
        outs = np.array([rl.randint.sf(int(k), int(low), int(high), int(loc))
                         for (k, low, high, loc) in zip(ks, lows, highs, locs)])
        refs = sc.randint.sf(ks, lows, highs + 1, locs)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
 
    def test_02(self):
        rng  = np.random.RandomState(202)
        lows = rng.randint(-1000, 1000, 1000)
        highs= lows + rng.randint(0, 1000, 1000)
        locs = rng.randint(-1000, 1000, 1000)
        ks   = np.array([rng.randint(low + loc - 10, high + loc + 11)
                         for (low, high, loc) in zip(lows, highs, locs)])
        outs = np.array([rl.randint.sf(int(k), int(low), int(high), int(loc))
                         for (k, low, high, loc) in zip(ks, lows, highs, locs)])
        refs = sc.randint.sf(ks, lows, highs + 1, locs)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
 
    def test_03(self):
        ks   = np.array([      0,  1000000,  -1000001,   1000001,    500000,      10,      10])
        lows = np.array([      0,        0,  -1000000,         0,         0,      10,      10])
        highs= np.array([1000000,  1000000,         0,   1000000,   1000000,      10,      10])
        locs = np.array([      0,        0,         0,         0,         0,       0,       5])
        outs = np.array([rl.randint.sf(int(k), int(low), int(high), int(loc))
                         for (k, low, high, loc) in zip(ks, lows, highs, locs)])
        refs = sc.randint.sf(ks, lows, highs + 1, locs)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
 
    def test_04(self):
        for k in [-0.5, 1.5, float('inf'), float('nan'), "x"]:
            with pytest.raises(Exception):
                rl.randint.sf(k, 0, 4)
 
    def test_05(self):
        for low in [-0.5, 1.5, 15, float('inf'), float('nan'), "a"]:
            with pytest.raises(Exception):
                rl.randint.sf(5, low, 10)
 
    def test_06(self):
        for high in [-0.5, 1.5, float('inf'), float('nan'), "b"]:
            with pytest.raises(Exception):
                rl.randint.sf(5, 0, high)
 
    def test_07(self):
        for loc in [-0.1, 1.5, float('inf'), float('nan'), "bad"]:
            with pytest.raises(Exception):
                rl.randint.sf(0, 0, 10, loc)

    def test_08(self):
        # Multiple Polars Series
        assert rl.randint.sf(pl.Series([1, 2]), 0, 4).to_list() == [
            rl.randint.sf(1, 0, 4), rl.randint.sf(2, 0, 4)
        ]
        assert rl.randint.sf(2, pl.Series([0, 1]), 4).to_list() == [
            rl.randint.sf(2, 0, 4), rl.randint.sf(2, 1, 4)
        ]
        assert rl.randint.sf(2, 0, pl.Series([4, 9])).to_list() == [
            rl.randint.sf(2, 0, 4), rl.randint.sf(2, 0, 9)
        ]
        assert rl.randint.sf(pl.Series([1, 2]), pl.Series([0, 1]),
                             pl.Series([4, 9]), pl.Series([0, 2])).to_list() == [
            rl.randint.sf(1, 0, 4, 0), rl.randint.sf(2, 1, 9, 2)
        ]

        # Float64 out, named after the first Series argument, length-1 broadcasts
        out = rl.randint.sf(pl.Series("k", [1, 2]), 0, 4)
        assert out.dtype == pl.Float64 and out.name == "k"
        assert rl.randint.sf(pl.Series([1, 2]), pl.Series([0]), 4).to_list() == [
            rl.randint.sf(1, 0, 4), rl.randint.sf(2, 0, 4)
        ]

        # Both tails are values, not violations
        assert rl.randint.sf(pl.Series([-1000, 4, 1000]), 0, 4).to_list() == [1.0, 0.0, 0.0]

        # Input Violations
        assert rl.randint.sf(pl.Series([2, None]), 0, 4).to_list()[1] is None
        assert rl.randint.sf(2, pl.Series([0, None]), 4).to_list()[1] is None
        assert rl.randint.sf(2, 0, pl.Series([4, None])).to_list()[1] is None
        assert rl.randint.sf(2, 0, 4, pl.Series([0, None])).to_list()[1] is None
        assert rl.randint.sf(2, pl.Series([0, 9]), 4).to_list()[1] is None             # low > high
        assert rl.randint.sf(pl.Series([2.0, 2.5]), 0, 4).to_list()[1] is None         # k not integral
        assert rl.randint.sf(2, 0, pl.Series([4.0, float("nan")])).to_list()[1] is None

        # The scalar path stays strict where the Series path nulls
        with pytest.raises(Exception):
            rl.randint.sf(2, 9, 4)

        # Length of inputs mismatch
        with pytest.raises(ValueError, match="lengths don't match"):
            rl.randint.sf(pl.Series([1, 2, 3]), pl.Series([0, 0]), 4)

    def test_09(self):
        data = {"k": [1, 2], "low": [0, 1], "high": [4, 9]}
        want = [rl.randint.sf(1, 0, 4), rl.randint.sf(2, 1, 9)]

        out = pl.DataFrame(data).with_columns(result = expr.stats.randint.sf("k", "low", "high"))
        assert out["result"].dtype == pl.Float64
        assert out["result"].to_list() == want

        assert (pl.LazyFrame(data)
            .select(result = expr.stats.randint.sf("k", "low", "high"))
            .collect())["result"].to_list() == want

        assert (pl.LazyFrame({"k": [1, 2], "loc": [0, 1]})
            .select(result = expr.stats.randint.sf("k", 0, 4, "loc"))
            .collect())["result"].to_list() == [rl.randint.sf(1, 0, 4), rl.randint.sf(2, 0, 4, 1)]

        assert (pl.LazyFrame({"low": [0, 9, None]})
            .select(result = expr.stats.randint.sf(2, "low", 4))
            .collect())["result"].to_list() == [rl.randint.sf(2, 0, 4), None, None]

        lf = pl.LazyFrame({"k": list(range(50))}).select(result = expr.stats.randint.sf("k", 0, 49))
        assert lf.collect(engine="streaming")["result"].to_list() == \
               lf.collect(engine="in-memory")["result"].to_list()

#-----------------------------------------------------------------------------#
# ---- RANDINT.PPF(q, low, high, loc)
#-----------------------------------------------------------------------------#
class TestRandintPPF:
    def test_01(self):
        qs   = np.array([1.0, 0.5, 0.25, 0.75, 0.999999999, 0.000000001, 0.5, 0.5, 0.5, 0.28, 0.56, 0.28, 7/29, 29/35])
        lows = np.array([  1,   1,    1,    1,          10,          10,   0,  -10, -20, 0, 0, 3, 0, 0])
        highs= np.array([  6,   6,    6,    6,          20,          20,  10,   -1,  50, 24, 24, 27, 28, 34])
        locs = np.array([  0,   0,    2,   -3,           0,           0,  10,    5,   0, 0, 0, 0, 0, 0])
        outs = np.array([rl.randint.ppf(float(q), int(low), int(high), int(loc))
                         for (q, low, high, loc) in zip(qs, lows, highs, locs)])
        refs = sc.randint.ppf(qs, lows, highs + 1, locs)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
 
    def test_02(self):
        rng  = np.random.RandomState(303)
        lows = rng.randint(-1000, 1000, 500)
        highs= lows + rng.randint(1, 1000, 500)
        locs = rng.randint(-1000, 1000, 500)
        qs   = rng.rand(500)
        mask = qs > 0
        qs, lows, highs, locs = qs[mask], lows[mask], highs[mask], locs[mask]
        outs = np.array([rl.randint.ppf(float(q), int(low), int(high), int(loc))
                         for (q, low, high, loc) in zip(qs, lows, highs, locs)])
        refs = sc.randint.ppf(qs, lows, highs + 1, locs)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
 
    def test_03(self):
        qs   = np.array([ 0,  1,  1,     0.5, 0.999999999, .000000001])
        lows = np.array([-5, -5, 10,       0,          10,         10])
        highs= np.array([ 5,  5, 20, 1000000,          20,         20])
        locs = np.array([ 0,  0,  0,       0,           0,          0])
        outs = np.array([rl.randint.ppf(q, int(low), int(high), int(loc))
                         for (q, low, high, loc) in zip(qs, lows, highs, locs)])
        refs = np.array([                             -5,                                   5,         sc.randint.ppf(1.0, 10, 21),
                         sc.randint.ppf(0.5, 0, 1000001), sc.randint.ppf(0.999999999, 10, 21), sc.randint.ppf(0.000000001, 10, 21),])
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))

    def test_04(self):
        for q in [-0.1, 1.1, float('inf'), float('nan')]:
            with pytest.raises(Exception):
                rl.randint.ppf(q, 0, 10, 0)
 
    def test_05(self):
        for low in [-0.5, 1.5, 15, float('inf'), float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.randint.ppf(0.5, low, 10, 0)
 
    def test_06(self):
        for high in [-0.5, 1.5, float('inf'), float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.randint.ppf(0.5, 0, high, 0)
 
    def test_07(self):
        for loc in [-0.1, 1.5, float('inf'), float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.randint.ppf(0.5, 0, 10, loc)

    def test_08(self):
        # Multiple Polars Series - and the dtype is Int64, unlike Poisson's Float64,
        # because the randint support is bounded and every quantile is integral
        out = rl.randint.ppf(pl.Series([0.5, 0.9]), 1, 6)
        assert out.dtype == pl.Int64
        assert out.to_list() == [rl.randint.ppf(0.5, 1, 6), rl.randint.ppf(0.9, 1, 6)]
        assert rl.randint.ppf(0.5, pl.Series([1, 0]), 6).to_list() == [
            rl.randint.ppf(0.5, 1, 6), rl.randint.ppf(0.5, 0, 6)
        ]
        assert rl.randint.ppf(0.5, 1, pl.Series([6, 9])).to_list() == [
            rl.randint.ppf(0.5, 1, 6), rl.randint.ppf(0.5, 1, 9)
        ]
        assert rl.randint.ppf(0.5, 1, 6, pl.Series([0, 10])).to_list() == [
            rl.randint.ppf(0.5, 1, 6, 0), rl.randint.ppf(0.5, 1, 6, 10)
        ]

        # Named after the first Series argument, length-1 broadcasts
        assert rl.randint.ppf(pl.Series("q", [0.5, 0.9]), 1, 6).name == "q"
        assert rl.randint.ppf(pl.Series([0.5, 0.9]), pl.Series([1]), 6).to_list() == [
            rl.randint.ppf(0.5, 1, 6), rl.randint.ppf(0.9, 1, 6)
        ]

        # Both endpoints are exact and finite - the reason an Int64 column suffices
        assert rl.randint.ppf(pl.Series([0.0, 1.0]), 1, 6).to_list() == [1, 6]

        # ppf is the inverse of cdf across the whole support
        ks = list(range(1, 7))
        cs = pl.Series([rl.randint.cdf(k, 1, 6) for k in ks])
        assert rl.randint.ppf(cs, 1, 6).to_list() == ks

        # Input Violations
        assert rl.randint.ppf(pl.Series([0.5, None]), 1, 6).to_list()[1] is None
        assert rl.randint.ppf(pl.Series([0.5, 1.1]), 1, 6).to_list()[1] is None
        assert rl.randint.ppf(pl.Series([0.5, -0.1]), 1, 6).to_list()[1] is None
        assert rl.randint.ppf(pl.Series([0.5, float("nan")]), 1, 6).to_list()[1] is None
        assert rl.randint.ppf(pl.Series([0.5, float("inf")]), 1, 6).to_list()[1] is None
        assert rl.randint.ppf(0.5, pl.Series([1, 9]), 6).to_list()[1] is None          # low > high
        assert rl.randint.ppf(0.5, pl.Series([1, None]), 6).to_list()[1] is None
        assert rl.randint.ppf(0.5, 1, pl.Series([6.0, 6.5])).to_list()[1] is None      # high not integral
        assert rl.randint.ppf(0.5, 1, 6, pl.Series([0.0, 0.5])).to_list()[1] is None   # loc not integral

        # The scalar path stays strict where the Series path nulls
        with pytest.raises(Exception):
            rl.randint.ppf(1.1, 1, 6)

        # Length of inputs mismatch
        with pytest.raises(ValueError, match="lengths don't match"):
            rl.randint.ppf(pl.Series([0.1, 0.5, 0.9]), pl.Series([1, 1]), 6)

    def test_09(self):
        data = {"q": [0.5, 0.9], "low": [1, 0], "high": [6, 9]}
        want = [rl.randint.ppf(0.5, 1, 6), rl.randint.ppf(0.9, 0, 9)]

        out = pl.DataFrame(data).with_columns(result = expr.stats.randint.ppf("q", "low", "high"))
        assert out["result"].dtype == pl.Int64
        assert out["result"].to_list() == want

        assert (pl.LazyFrame(data)
            .select(result = expr.stats.randint.ppf("q", "low", "high"))
            .collect())["result"].to_list() == want

        # Both endpoints are values, a bad `q` is a null
        out = (pl.LazyFrame({"q": [0.0, 1.0, 1.1, None]})
            .select(result = expr.stats.randint.ppf("q", 1, 6))
            .collect())["result"].to_list()
        assert out == [1, 6, None, None]

        # `ppf` inverts `cdf` inside a single query
        out = (pl.LazyFrame({"k": list(range(1, 7))})
            .select(k = pl.col("k"), c = expr.stats.randint.cdf("k", 1, 6))
            .select(k = pl.col("k"), back = expr.stats.randint.ppf("c", 1, 6))
            .collect())
        assert out["back"].to_list() == out["k"].to_list()

        lf = pl.LazyFrame({"q": [i / 100 for i in range(1, 100)]}) \
            .select(result = expr.stats.randint.ppf("q", 0, 49))
        assert lf.collect(engine="streaming")["result"].to_list() == \
               lf.collect(engine="in-memory")["result"].to_list()

#-----------------------------------------------------------------------------#
# ---- RANDINT.ISF(q, low, high, loc)
#-----------------------------------------------------------------------------#
class TestRandintISF:
    def test_01(self):
        qs   = np.array([0.0, 0.5, 0.25, 0.75, 0.999999999, 0.000000001, 0.5, 0.5, 0.5, 0.28, 0.56, 0.28, 7/29, 29/35, 0.3, 0.5, 0.25, 0.5, 0.75, 0.1, 0.05])
        lows = np.array([  1,   1,    1,    1,          10,          10,   0,  -10, -20,    0,    0,    3,    0,     0,   2,   0,    0,   0,    0,   0,    0])
        highs= np.array([  6,   6,    6,    6,          20,          20,  10,   -1,  50,   24,   24,   27,   28,    34,   9, 100,    3,   3,    3,   9,   19])
        locs = np.array([  0,   0,    2,   -3,           0,           0,  10,    5,   0,    0,    0,    0,    0,     0,   0,   0,    0,   0,    0,   0,    0])
        outs = np.array([rl.randint.isf(float(q), int(low), int(high), int(loc))
                         for (q, low, high, loc) in zip(qs, lows, highs, locs)])
        refs = sc.randint.isf(qs, lows, highs + 1, locs)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
 
    def test_02(self):
        rng  = np.random.RandomState(404)
        lows = rng.randint(-1000, 1000, 500)
        highs= lows + rng.randint(1, 1000, 500)
        locs = rng.randint(-1000, 1000, 500)
        qs   = rng.rand(500)
        mask = qs < 1
        qs, lows, highs, locs = qs[mask], lows[mask], highs[mask], locs[mask]
        outs = np.array([rl.randint.isf(float(q), int(low), int(high), int(loc))
                         for (q, low, high, loc) in zip(qs, lows, highs, locs)])
        refs = sc.randint.isf(qs, lows, highs + 1, locs)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
 
    def test_03(self):
        qs   = np.array([  0,   1,   1,   0,   0.5,   0,   1,  1e-300,  5e-324, 1 - 1e-15, 0.9999999999,                             0.5,          0.5,      0,      1])
        lows = np.array([ -5,  -5,  10,  10,     5,   5,  -3,       0,       2,         0,            1,                               0,            0,      0,      0])
        highs= np.array([  5,   5,  20,  20,     5,   5,  -3,     100,       9,       100,            6,                         1000000,       10**12, 10**12, 10**12])
        locs = np.array([  0,   0,   7,   7,     0,  10,   2,       0,       0,         0,            0,                               0,            0,      0,      0])
        outs = np.array([rl.randint.isf(q, int(low), int(high), int(loc))
                         for (q, low, high, loc) in zip(qs, lows, highs, locs)])
        refs = np.array([  5,  -5,  17,  27,     5,  15,  -1,     100,       9,         0,            1, sc.randint.isf(0.5, 0, 1000001), 500000000000, 10**12,      0])
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
 
    def test_04(self):
        for q in [-0.1, 1.1, float('inf'), float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.randint.isf(q, 0, 10, 0)
 
    def test_05(self):
        for low in [-0.5, 1.5, 15, float('inf'), float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.randint.isf(0.5, low, 10, 0)
 
    def test_06(self):
        for high in [-0.5, 1.5, float('inf'), float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.randint.isf(0.5, 0, high, 0)
 
    def test_07(self):
        for loc in [-0.1, 1.5, float('inf'), float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.randint.isf(0.5, 0, 10, loc)

    def test_08(self):
        # Multiple Polars Series - Int64, like ppf
        out = rl.randint.isf(pl.Series([0.3, 0.5]), 2, 9)
        assert out.dtype == pl.Int64
        assert out.to_list() == [rl.randint.isf(0.3, 2, 9), rl.randint.isf(0.5, 2, 9)]
        assert rl.randint.isf(0.5, pl.Series([2, 0]), 9).to_list() == [
            rl.randint.isf(0.5, 2, 9), rl.randint.isf(0.5, 0, 9)
        ]
        assert rl.randint.isf(0.5, 2, pl.Series([9, 100])).to_list() == [
            rl.randint.isf(0.5, 2, 9), rl.randint.isf(0.5, 2, 100)
        ]
        assert rl.randint.isf(0.5, 2, 9, pl.Series([0, 10])).to_list() == [
            rl.randint.isf(0.5, 2, 9, 0), rl.randint.isf(0.5, 2, 9, 10)
        ]

        # Named after the first Series argument, length-1 broadcasts
        assert rl.randint.isf(pl.Series("q", [0.3, 0.5]), 2, 9).name == "q"
        assert rl.randint.isf(pl.Series([0.3, 0.5]), pl.Series([2]), 9).to_list() == [
            rl.randint.isf(0.3, 2, 9), rl.randint.isf(0.5, 2, 9)
        ]

        # Both endpoints are exact and finite
        assert rl.randint.isf(pl.Series([0.0, 1.0]), 2, 9).to_list() == [9, 2]

        # isf is the mirror of ppf on the same grid
        qs = pl.Series([0.1, 0.25, 0.5, 0.75, 0.9])
        assert rl.randint.isf(qs, 2, 9).to_list() == [
            rl.randint.isf(q, 2, 9) for q in qs.to_list()
        ]

        # Input Violations
        assert rl.randint.isf(pl.Series([0.5, None]), 2, 9).to_list()[1] is None
        assert rl.randint.isf(pl.Series([0.5, 1.1]), 2, 9).to_list()[1] is None
        assert rl.randint.isf(pl.Series([0.5, -0.1]), 2, 9).to_list()[1] is None
        assert rl.randint.isf(pl.Series([0.5, float("nan")]), 2, 9).to_list()[1] is None
        assert rl.randint.isf(0.5, pl.Series([2, 20]), 9).to_list()[1] is None         # low > high
        assert rl.randint.isf(0.5, 2, pl.Series([9, None])).to_list()[1] is None
        assert rl.randint.isf(0.5, 2, 9, pl.Series([0.0, 0.5])).to_list()[1] is None   # loc not integral

        # The scalar path stays strict where the Series path nulls
        with pytest.raises(Exception):
            rl.randint.isf(1.1, 2, 9)

        # Length of inputs mismatch
        with pytest.raises(ValueError, match="lengths don't match"):
            rl.randint.isf(pl.Series([0.1, 0.5, 0.9]), pl.Series([2, 2]), 9)

    def test_09(self):
        data = {"q": [0.3, 0.5], "low": [2, 0], "high": [9, 100]}
        want = [rl.randint.isf(0.3, 2, 9), rl.randint.isf(0.5, 0, 100)]

        out = pl.DataFrame(data).with_columns(result = expr.stats.randint.isf("q", "low", "high"))
        assert out["result"].dtype == pl.Int64
        assert out["result"].to_list() == want

        assert (pl.LazyFrame(data)
            .select(result = expr.stats.randint.isf("q", "low", "high"))
            .collect())["result"].to_list() == want

        out = (pl.LazyFrame({"q": [0.0, 1.0, 1.1, None]})
            .select(result = expr.stats.randint.isf("q", 2, 9))
            .collect())["result"].to_list()
        assert out == [9, 2, None, None]

        # `isf` inverts `sf` inside a single query
        out = (pl.LazyFrame({"k": list(range(2, 10))})
            .select(k = pl.col("k"), s = expr.stats.randint.sf("k", 2, 9))
            .select(k = pl.col("k"), back = expr.stats.randint.isf("s", 2, 9))
            .collect())
        assert out["back"].to_list() == out["k"].to_list()

        lf = pl.LazyFrame({"q": [i / 100 for i in range(1, 100)]}) \
            .select(result = expr.stats.randint.isf("q", 0, 49))
        assert lf.collect(engine="streaming")["result"].to_list() == \
               lf.collect(engine="in-memory")["result"].to_list()

#-----------------------------------------------------------------------------#
# ---- RANDINT.MEDIAN(low, high, loc)
#-----------------------------------------------------------------------------#
class TestRandintMedian:
    def test_01(self):
        lows = np.array([  0,   0,   0,   0,  -5,   7,   7, -100,  10,  10,   1,   1,  10])
        highs= np.array([  4,   3,   4,   3,   5,   7,   7,  100,  20,  20,   2,   2,  20])
        locs = np.array([  0,   0,   5,  10,   0,   0,   3,    0,   0,   5,   0,  10,  -5])
        outs = np.array([rl.randint.median(int(low), int(high), int(loc))
                         for (low, high, loc) in zip(lows, highs, locs)])
        refs = sc.randint.median(lows, highs + 1, locs)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
 
    def test_02(self):
        rng  = np.random.RandomState(404)
        lows = rng.randint(-1000, 1000, 1000)
        highs= lows + rng.randint(0, 1000, 1000)
        locs = rng.randint(-1000, 1000, 1000)
        outs = np.array([rl.randint.median(int(low), int(high), int(loc))
                         for (low, high, loc) in zip(lows, highs, locs)])
        refs = sc.randint.median(lows, highs + 1, locs)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
 
    def test_03(self):
        lows = np.array([      5,       0,  -1000000,     0])
        highs= np.array([      5, 1000000,         0,     1])
        locs = np.array([      0,       0,         0, -1000])
        outs = np.array([rl.randint.median(int(low), int(high), int(loc))
                         for (low, high, loc) in zip(lows, highs, locs)])
        refs = sc.randint.median(lows, highs + 1, locs)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
 
    def test_04(self):
        with pytest.raises(Exception):
            rl.randint.median(5, 3, 0)
 
    def test_05(self):
        for low in [1.5, float('inf'), float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.randint.median(low, 3, 0)
 
    def test_06(self):
        for high in [1.5, float('inf'), float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.randint.median(1, high, 0)
 
    def test_07(self):
        for loc in [-0.1, 1.5, float('inf'), float('nan'), "xyz"]:
            with pytest.raises(Exception):
                rl.randint.median(1, 3, loc)

    def test_08(self):
        # Multiple Polars Series
        assert rl.randint.median(pl.Series([0, 2]), 4).to_list() == [
            rl.randint.median(0, 4), rl.randint.median(2, 4)
        ]
        assert rl.randint.median(0, pl.Series([3, 4])).to_list() == [
            rl.randint.median(0, 3), rl.randint.median(0, 4)
        ]
        assert rl.randint.median(0, 4, pl.Series([0, 5])).to_list() == [
            rl.randint.median(0, 4, 0), rl.randint.median(0, 4, 5)
        ]
        assert rl.randint.median(pl.Series([0, 2]), pl.Series([3, 4]),
                                 pl.Series([0, 5])).to_list() == [
            rl.randint.median(0, 3, 0), rl.randint.median(2, 4, 5)
        ]

        # Int64 out, and named after the first Series argument
        out = rl.randint.median(pl.Series("low", [0, 2]), 4)
        assert out.dtype == pl.Int64
        assert out.name == "low"
        assert rl.randint.median(0, pl.Series("high", [3, 4])).name == "high"

        # A length-1 Series broadcasts like a scalar
        assert rl.randint.median(pl.Series([0]), pl.Series([3, 4])).to_list() == [
            rl.randint.median(0, 3), rl.randint.median(0, 4)
        ]

        # An even-sized support takes the lower of the two central integers
        assert rl.randint.median(pl.Series([0, 0]), pl.Series([3, 4])).to_list() == [1, 2]

        # Input Violations
        assert rl.randint.median(pl.Series([0, None]), 4).to_list()[1] is None
        assert rl.randint.median(0, pl.Series([4, None])).to_list()[1] is None
        assert rl.randint.median(0, 4, pl.Series([0, None])).to_list()[1] is None
        assert rl.randint.median(pl.Series([0, 9]), 4).to_list()[1] is None            # low > high
        assert rl.randint.median(pl.Series([0.0, 0.5]), 4).to_list()[1] is None        # low not integral
        assert rl.randint.median(0, pl.Series([4.0, float("inf")])).to_list()[1] is None
        assert rl.randint.median(0, 4, pl.Series([0.0, 0.5])).to_list()[1] is None     # loc not integral

        # The scalar path stays strict where the Series path nulls
        with pytest.raises(Exception):
            rl.randint.median(9, 4)

        # Length of inputs mismatch
        with pytest.raises(ValueError, match="lengths don't match"):
            rl.randint.median(pl.Series([0, 1, 2]), pl.Series([4, 4]))

    def test_09(self):
        data = {"low": [0, 2], "high": [4, 9], "loc": [0, 5]}
        want = [rl.randint.median(0, 4, 0), rl.randint.median(2, 9, 5)]

        out = pl.DataFrame(data).with_columns(
            result = expr.stats.randint.median("low", "high", "loc"))
        assert out["result"].dtype == pl.Int64
        assert out["result"].to_list() == want

        assert (pl.LazyFrame(data)
            .select(result = expr.stats.randint.median("low", "high", "loc"))
            .collect())["result"].to_list() == want

        # `loc` defaults to 0
        assert (pl.LazyFrame({"low": [0, 2], "high": [4, 9]})
            .select(result = expr.stats.randint.median("low", "high"))
            .collect())["result"].to_list() == [rl.randint.median(0, 4), rl.randint.median(2, 9)]

        # A bad row nulls that row rather than aborting the query
        assert (pl.LazyFrame({"low": [0, 9, None]})
            .select(result = expr.stats.randint.median("low", 4))
            .collect())["result"].to_list() == [rl.randint.median(0, 4), None, None]

        lf = pl.LazyFrame({"high": list(range(50))}) \
            .select(result = expr.stats.randint.median(0, "high"))
        assert lf.collect(engine="streaming")["result"].to_list() == \
               lf.collect(engine="in-memory")["result"].to_list()

#-----------------------------------------------------------------------------#
# ---- RANDINT.MEAN(low, high, loc)
#-----------------------------------------------------------------------------#
class TestRandintMean:
    def test_01(self):
        lows = np.array([  0,   2,   2,  -5,  -5,  10,  10, -10,  -10,   0,   5, 100,  5])
        highs= np.array([  2,   4,   4,   5,   5,  11,  11,  -5,   -5,  10,  15, 200,  7])
        locs = np.array([  0,   0,   5,   0,  10,   0,   5,   0,    5,   0,   0,   0, 10])
        outs = np.array([rl.randint.mean(int(low), int(high), int(loc))
                         for (low, high, loc) in zip(lows, highs, locs)])
        refs = sc.randint.mean(lows, highs + 1, locs)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
 
    def test_02(self):
        rng  = np.random.RandomState(123)
        lows = rng.randint(-1000, 1000, 1000)
        highs= lows + rng.randint(1, 1000, 1000)
        locs = rng.randint(-1000, 1000, 1000)
        outs = np.array([rl.randint.mean(int(low), int(high), int(loc))
                         for (low, high, loc) in zip(lows, highs, locs)])
        refs = sc.randint.mean(lows, highs + 1, locs)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
 
    def test_03(self):
        lows = np.array([      0,  -1000000,     0])
        highs= np.array([1000000,         0,     1])
        locs = np.array([      0,         0, -1000])
        outs = np.array([rl.randint.mean(int(low), int(high), int(loc))
                         for (low, high, loc) in zip(lows, highs, locs)])
        refs = sc.randint.mean(lows, highs + 1, locs)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
 
    def test_03b(self):
        assert rl.randint.mean(10, 10, 0) == 10.0
        assert rl.randint.mean(10, 10, 5) == 15.0
        assert rl.randint.mean(-7, -7, 3) == -4.0
 
    def test_04(self):
        with pytest.raises(Exception):
            rl.randint.mean(10, 5, 0)
 
    def test_05(self):
        for low in [-0.5, 1.5, float('inf'), float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.randint.mean(low, 10, 0)
 
    def test_06(self):
        for high in [-0.5, 1.5, float('inf'), float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.randint.mean(0, high, 0)
 
    def test_07(self):
        for loc in [-0.1, 1.5, float('inf'), float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.randint.mean(0, 10, loc)

    def test_08(self):
        # Multiple Polars Series
        assert rl.randint.mean(pl.Series([2, 0]), 4).to_list() == [
            rl.randint.mean(2, 4), rl.randint.mean(0, 4)
        ]
        assert rl.randint.mean(2, pl.Series([4, 9])).to_list() == [
            rl.randint.mean(2, 4), rl.randint.mean(2, 9)
        ]
        assert rl.randint.mean(2, 4, pl.Series([0, 10])).to_list() == [
            rl.randint.mean(2, 4, 0), rl.randint.mean(2, 4, 10)
        ]
        assert rl.randint.mean(pl.Series([2, 0]), pl.Series([4, 9]),
                               pl.Series([0, 10])).to_list() == [
            rl.randint.mean(2, 4, 0), rl.randint.mean(0, 9, 10)
        ]

        # Float64 out, and named after the first Series argument
        out = rl.randint.mean(pl.Series("low", [2, 0]), 4)
        assert out.dtype == pl.Float64
        assert out.name == "low"

        # A length-1 Series broadcasts like a scalar
        assert rl.randint.mean(pl.Series([2]), pl.Series([4, 9])).to_list() == [
            rl.randint.mean(2, 4), rl.randint.mean(2, 9)
        ]

        # An even-sized support gives a half-integer mean, which Float64 carries
        assert rl.randint.mean(pl.Series([0]), pl.Series([3])).to_list() == [1.5]

        # Input Violations
        assert rl.randint.mean(pl.Series([2, None]), 4).to_list()[1] is None
        assert rl.randint.mean(2, pl.Series([4, None])).to_list()[1] is None
        assert rl.randint.mean(2, 4, pl.Series([0, None])).to_list()[1] is None
        assert rl.randint.mean(pl.Series([2, 9]), 4).to_list()[1] is None              # low > high
        assert rl.randint.mean(pl.Series([2.0, 2.5]), 4).to_list()[1] is None          # low not integral
        assert rl.randint.mean(2, pl.Series([4.0, float("nan")])).to_list()[1] is None
        assert rl.randint.mean(2, 4, pl.Series([0.0, 0.5])).to_list()[1] is None       # loc not integral

        # The scalar path stays strict where the Series path nulls
        with pytest.raises(Exception):
            rl.randint.mean(9, 4)

        # Length of inputs mismatch
        with pytest.raises(ValueError, match="lengths don't match"):
            rl.randint.mean(pl.Series([0, 1, 2]), pl.Series([4, 4]))

    def test_09(self):
        data = {"low": [2, 0], "high": [4, 9], "loc": [0, 10]}
        want = [rl.randint.mean(2, 4, 0), rl.randint.mean(0, 9, 10)]

        out = pl.DataFrame(data).with_columns(
            result = expr.stats.randint.mean("low", "high", "loc"))
        assert out["result"].dtype == pl.Float64
        assert out["result"].to_list() == want

        assert (pl.LazyFrame(data)
            .select(result = expr.stats.randint.mean("low", "high", "loc"))
            .collect())["result"].to_list() == want

        assert (pl.LazyFrame({"low": [2, 9, None]})
            .select(result = expr.stats.randint.mean("low", 4))
            .collect())["result"].to_list() == [rl.randint.mean(2, 4), None, None]

        # The theoretical mean matches the empirical one of the matching `rvs` column
        n_draws = 100_000
        vals = (pl.LazyFrame({"low": [0] * n_draws, "high": [100] * n_draws})
            .select(d = expr.stats.randint.rvs("low", "high", random_state=11))
            .collect())["d"]
        se = (rl.randint.var(0, 100) / n_draws) ** 0.5
        assert abs(vals.mean() - rl.randint.mean(0, 100)) < 6 * se

        lf = pl.LazyFrame({"high": list(range(50))}) \
            .select(result = expr.stats.randint.mean(0, "high"))
        assert lf.collect(engine="streaming")["result"].to_list() == \
               lf.collect(engine="in-memory")["result"].to_list()

#-----------------------------------------------------------------------------#
# ---- RANDINT.VAR(low, high, loc)
#-----------------------------------------------------------------------------#
class TestRandintVar:
    def test_01(self):
        lows = np.array([  0,   2,   2,  -3,  -3,  10,  10, 100, 100, -50, -100,   5,   5])
        highs= np.array([  1,   4,   4,   3,   4,  11,  11, 200, 200,  50,  100,  15,  15])
        locs = np.array([  0,   0,   5,   0,  10,   0,   5,   0,  -5,   0,    0,   0,  10])
        outs = np.array([rl.randint.var(int(low), int(high), int(loc))
                         for (low, high, loc) in zip(lows, highs, locs)])
        refs = sc.randint.var(lows, highs + 1, locs)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
 
    def test_02(self):
        rng  = np.random.RandomState(123)
        lows = rng.randint(-1000, 1000, 1000)
        highs= lows + rng.randint(1, 1000, 1000)
        locs = rng.randint(-1000, 1000, 1000)
        outs = np.array([rl.randint.var(int(low), int(high), int(loc))
                         for (low, high, loc) in zip(lows, highs, locs)])
        refs = sc.randint.var(lows, highs + 1, locs)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
 
    def test_03(self):
        lows = np.array([      0,  -1000000,     0])
        highs= np.array([1000000,         0,     1])
        locs = np.array([      0,         0, -1000])
        outs = np.array([rl.randint.var(int(low), int(high), int(loc))
                         for (low, high, loc) in zip(lows, highs, locs)])
        refs = sc.randint.var(lows, highs + 1, locs)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
 
    def test_03b(self):
        assert rl.randint.var(10, 10, 0) == 0.0
        assert rl.randint.var(10, 10, 5) == 0.0
        assert rl.randint.var(-7, -7, 3) == 0.0
 
    def test_04(self):
        with pytest.raises(Exception):
            rl.randint.var(5, 4, 0)
 
    def test_05(self):
        for low in [-0.5, float('inf'), float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.randint.var(low, 10, 0)
 
    def test_06(self):
        for high in [-0.5, float('inf'), float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.randint.var(0, high, 0)
 
    def test_07(self):
        for loc in [-0.1, 1.5, float('inf'), float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.randint.var(0, 10, loc)

    def test_08(self):
        # Multiple Polars Series
        assert rl.randint.var(pl.Series([2, 0]), 4).to_list() == [
            rl.randint.var(2, 4), rl.randint.var(0, 4)
        ]
        assert rl.randint.var(2, pl.Series([4, 9])).to_list() == [
            rl.randint.var(2, 4), rl.randint.var(2, 9)
        ]
        assert rl.randint.var(pl.Series([2, 0]), pl.Series([4, 9])).to_list() == [
            rl.randint.var(2, 4), rl.randint.var(0, 9)
        ]

        # Float64 out, and named after the first Series argument
        out = rl.randint.var(pl.Series("low", [2, 0]), 4)
        assert out.dtype == pl.Float64
        assert out.name == "low"

        # A length-1 Series broadcasts like a scalar
        assert rl.randint.var(pl.Series([2]), pl.Series([4, 9])).to_list() == [
            rl.randint.var(2, 4), rl.randint.var(2, 9)
        ]

        # `loc` does not affect the variance ...
        assert rl.randint.var(2, 4, pl.Series([0, 1_000_000])).to_list() == [
            rl.randint.var(2, 4), rl.randint.var(2, 4)
        ]

        # ... but it is still an input column, so a null or a non-integral value in it
        # nulls the row rather than being ignored
        assert rl.randint.var(2, 4, pl.Series([0, None])).to_list()[1] is None
        assert rl.randint.var(2, 4, pl.Series([0.0, 0.5])).to_list()[1] is None

        # A single-point support has zero variance
        assert rl.randint.var(pl.Series([5]), 5).to_list() == [0.0]

        # Input Violations
        assert rl.randint.var(pl.Series([2, None]), 4).to_list()[1] is None
        assert rl.randint.var(2, pl.Series([4, None])).to_list()[1] is None
        assert rl.randint.var(pl.Series([2, 9]), 4).to_list()[1] is None               # low > high
        assert rl.randint.var(pl.Series([2.0, 2.5]), 4).to_list()[1] is None           # low not integral
        assert rl.randint.var(2, pl.Series([4.0, float("inf")])).to_list()[1] is None

        # The scalar path stays strict where the Series path nulls
        with pytest.raises(Exception):
            rl.randint.var(9, 4)

        # Length of inputs mismatch
        with pytest.raises(ValueError, match="lengths don't match"):
            rl.randint.var(pl.Series([0, 1, 2]), pl.Series([4, 4]))

    def test_09(self):
        data = {"low": [2, 0], "high": [4, 9]}
        want = [rl.randint.var(2, 4), rl.randint.var(0, 9)]

        out = pl.DataFrame(data).with_columns(result = expr.stats.randint.var("low", "high"))
        assert out["result"].dtype == pl.Float64
        assert out["result"].to_list() == want

        assert (pl.LazyFrame(data)
            .select(result = expr.stats.randint.var("low", "high"))
            .collect())["result"].to_list() == want

        # `loc` is accepted and ignored, per row
        assert (pl.LazyFrame({"loc": [0, 1_000_000]})
            .select(result = expr.stats.randint.var(2, 4, "loc"))
            .collect())["result"].to_list() == [rl.randint.var(2, 4)] * 2

        assert (pl.LazyFrame({"low": [2, 9, None]})
            .select(result = expr.stats.randint.var("low", 4))
            .collect())["result"].to_list() == [rl.randint.var(2, 4), None, None]

        # var == std ** 2 inside a single query
        out = (pl.LazyFrame({"high": list(range(1, 50))})
            .select(v = expr.stats.randint.var(0, "high"), s = expr.stats.randint.std(0, "high"))
            .collect())
        assert [s ** 2 for s in out["s"].to_list()] == \
               pytest.approx(out["v"].to_list(), abs=abs_thresh, rel=rel_thresh)

        lf = pl.LazyFrame({"high": list(range(50))}) \
            .select(result = expr.stats.randint.var(0, "high"))
        assert lf.collect(engine="streaming")["result"].to_list() == \
               lf.collect(engine="in-memory")["result"].to_list()

#-----------------------------------------------------------------------------#
# ---- RANDINT.STD(low, high, loc)
#-----------------------------------------------------------------------------#
class TestRandintStd:
    def test_01(self):
        lows = np.array([  0,   2,   2,  -3,  -3,  10,  10, 100, 100, -50, -100,   5,   5])
        highs= np.array([  1,   4,   4,   3,   4,  11,  11, 200, 200,  50,  100,  15,  15])
        locs = np.array([  0,   0,   5,   0,  10,   0,   5,   0,  -5,   0,    0,   0,  10])
        outs = np.array([rl.randint.std(int(low), int(high), int(loc))
                         for (low, high, loc) in zip(lows, highs, locs)])
        refs = sc.randint.std(lows, highs + 1, locs)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
 
    def test_02(self):
        rng  = np.random.RandomState(123)
        lows = rng.randint(-1000, 1000, 1000)
        highs= lows + rng.randint(1, 1000, 1000)
        locs = rng.randint(-1000, 1000, 1000)
        outs = np.array([rl.randint.std(int(low), int(high), int(loc))
                         for (low, high, loc) in zip(lows, highs, locs)])
        refs = sc.randint.std(lows, highs + 1, locs)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
 
    def test_03(self):
        lows = np.array([      0,  -1000000,     0])
        highs= np.array([1000000,         0,     1])
        locs = np.array([      0,         0, -1000])
        outs = np.array([rl.randint.std(int(low), int(high), int(loc))
                         for (low, high, loc) in zip(lows, highs, locs)])
        refs = sc.randint.std(lows, highs + 1, locs)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
 
    def test_03b(self):
        assert rl.randint.std(10, 10, 0) == 0.0
        assert rl.randint.std(10, 10, 5) == 0.0
        assert rl.randint.std(-7, -7, 3) == 0.0
 
    def test_04(self):
        with pytest.raises(Exception):
            rl.randint.std(5, 4, 0)
 
    def test_05(self):
        for low in [-0.5, float('inf'), float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.randint.std(low, 10, 0)
 
    def test_06(self):
        for high in [-0.5, float('inf'), float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.randint.std(0, high, 0)
 
    def test_07(self):
        for loc in [-0.1, 1.5, float('inf'), float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.randint.std(0, 10, loc)

    def test_08(self):
        # Multiple Polars Series
        assert rl.randint.std(pl.Series([2, 0]), 4).to_list() == [
            rl.randint.std(2, 4), rl.randint.std(0, 4)
        ]
        assert rl.randint.std(2, pl.Series([4, 9])).to_list() == [
            rl.randint.std(2, 4), rl.randint.std(2, 9)
        ]
        assert rl.randint.std(pl.Series([2, 0]), pl.Series([4, 9])).to_list() == [
            rl.randint.std(2, 4), rl.randint.std(0, 9)
        ]

        # Float64 out, and named after the first Series argument
        out = rl.randint.std(pl.Series("low", [2, 0]), 4)
        assert out.dtype == pl.Float64
        assert out.name == "low"

        # A length-1 Series broadcasts like a scalar
        assert rl.randint.std(pl.Series([2]), pl.Series([4, 9])).to_list() == [
            rl.randint.std(2, 4), rl.randint.std(2, 9)
        ]

        # `loc` does not affect the standard deviation, but still nulls the row when bad
        assert rl.randint.std(2, 4, pl.Series([0, 1_000_000])).to_list() == [
            rl.randint.std(2, 4), rl.randint.std(2, 4)
        ]
        assert rl.randint.std(2, 4, pl.Series([0, None])).to_list()[1] is None
        assert rl.randint.std(2, 4, pl.Series([0.0, 0.5])).to_list()[1] is None

        # A single-point support has zero spread
        assert rl.randint.std(pl.Series([5]), 5).to_list() == [0.0]

        # Input Violations
        assert rl.randint.std(pl.Series([2, None]), 4).to_list()[1] is None
        assert rl.randint.std(2, pl.Series([4, None])).to_list()[1] is None
        assert rl.randint.std(pl.Series([2, 9]), 4).to_list()[1] is None               # low > high
        assert rl.randint.std(pl.Series([2.0, 2.5]), 4).to_list()[1] is None           # low not integral
        assert rl.randint.std(2, pl.Series([4.0, float("nan")])).to_list()[1] is None

        # The scalar path stays strict where the Series path nulls
        with pytest.raises(Exception):
            rl.randint.std(9, 4)

        # Length of inputs mismatch
        with pytest.raises(ValueError, match="lengths don't match"):
            rl.randint.std(pl.Series([0, 1, 2]), pl.Series([4, 4]))

    def test_09(self):
        data = {"low": [2, 0], "high": [4, 9]}
        want = [rl.randint.std(2, 4), rl.randint.std(0, 9)]

        out = pl.DataFrame(data).with_columns(result = expr.stats.randint.std("low", "high"))
        assert out["result"].dtype == pl.Float64
        assert out["result"].to_list() == want

        assert (pl.LazyFrame(data)
            .select(result = expr.stats.randint.std("low", "high"))
            .collect())["result"].to_list() == want

        assert (pl.LazyFrame({"loc": [0, 1_000_000]})
            .select(result = expr.stats.randint.std(2, 4, "loc"))
            .collect())["result"].to_list() == [rl.randint.std(2, 4)] * 2

        assert (pl.LazyFrame({"low": [2, 9, None]})
            .select(result = expr.stats.randint.std("low", 4))
            .collect())["result"].to_list() == [rl.randint.std(2, 4), None, None]

        # The theoretical spread matches the empirical one of the matching `rvs` column
        n_draws = 100_000
        vals = (pl.LazyFrame({"low": [0] * n_draws, "high": [100] * n_draws})
            .select(d = expr.stats.randint.rvs("low", "high", random_state=13))
            .collect())["d"]
        assert vals.std() == pytest.approx(rl.randint.std(0, 100), rel=0.05)

        lf = pl.LazyFrame({"high": list(range(50))}) \
            .select(result = expr.stats.randint.std(0, "high"))
        assert lf.collect(engine="streaming")["result"].to_list() == \
               lf.collect(engine="in-memory")["result"].to_list()

#-----------------------------------------------------------------------------#
# ---- RANDINT.INTERVAL(confidence, low, high, loc)
#-----------------------------------------------------------------------------#
class TestRandintInterval:
    def test_01(self):
        confs= np.array([0.95, 0.90, 0.80, 0.99, 0.75, 0.50, 0.50, 0.95, 0.95, 0.90, 0.99, 0.80, 0.80])
        lows = np.array([   0,    2,    2,   -3,   -3,   10,   10,  100,  100,  -50, -100,    5,    5])
        highs= np.array([   1,    4,    4,    3,    4,   11,   11,  200,  200,   50,  100,   15,   15])
        locs = np.array([   0,    0,    5,    0,   10,    0,    5,    0,   -5,    0,    0,    0,   10])
        assert all(
            rl.randint.interval(float(c), int(low), int(high), int(loc))
            == sc.randint.interval(c, low, high + 1, loc)
            for (c, low, high, loc) in zip(confs, lows, highs, locs)
        )
 
    def test_02(self):
        rng  = np.random.RandomState(123)
        confs= rng.uniform(0.00001, 0.99999, 1000)
        lows = rng.randint(-1000, 1000, 1000)
        highs= lows + rng.randint(1, 1000, 1000)
        locs = rng.randint(-1000, 1000, 1000)
        assert all(
            rl.randint.interval(float(c), int(low), int(high), int(loc))
            == sc.randint.interval(c, low, high + 1, loc)
            for (c, low, high, loc) in zip(confs, lows, highs, locs)
        )
 
    def test_03(self):
        confs= np.array([0.80, 0.99, 0.95, 0.90])
        lows = np.array([   0,   10,     0, -1000000])
        highs= np.array([1000000, 10, 1000000,        0])
        locs = np.array([   0,    5,     0,        0])
        assert all(
            rl.randint.interval(float(c), int(low), int(high), int(loc))
            == sc.randint.interval(c, low, high + 1, loc)
            for (c, low, high, loc) in zip(confs, lows, highs, locs)
        )
 
    def test_04(self):
        for conf in [-0.1, 1.1, float('inf'), float('nan')]:
            with pytest.raises(Exception):
                rl.randint.interval(conf, 0, 10, 0)
 
    def test_05(self):
        with pytest.raises(Exception):
            rl.randint.interval(0.95, 5, 4, 0)
 
    def test_06(self):
        for low in [-0.5, float('inf'), float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.randint.interval(0.95, low, 10, 0)
 
    def test_07(self):
        for high in [-0.5, float('inf'), float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.randint.interval(0.95, 0, high, 0)
 
    def test_08(self):
        for loc in [-0.1, 1.5, float('inf'), float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.randint.interval(0.95, 0, 10, loc)

    def test_09(self):
        # All-scalar still returns a plain tuple of two ints
        assert rl.randint.interval(0.95, 0, 10) == (0, 10)
        assert rl.randint.interval(0.80, 0, 3, 5) == (5, 8)

        # A Series argument turns it into a tuple of two Series
        lower, upper = rl.randint.interval(0.95, pl.Series([0, 2]), 10)
        assert isinstance(lower, pl.Series) and isinstance(upper, pl.Series)
        assert lower.dtype == pl.Int64 and upper.dtype == pl.Int64
        assert (lower[0], upper[0]) == rl.randint.interval(0.95, 0, 10)
        assert (lower[1], upper[1]) == rl.randint.interval(0.95, 2, 10)

        # Both halves carry the broadcast name
        lower, upper = rl.randint.interval(0.95, pl.Series("low", [0, 2]), 10)
        assert lower.name == "low" and upper.name == "low"
        lower, upper = rl.randint.interval(pl.Series("c", [0.95, 0.5]), 0, 10)
        assert lower.name == "c" and upper.name == "c"

        # `high` and `loc` broadcast too
        lower, upper = rl.randint.interval(0.95, 0, pl.Series([10, 100]))
        assert (lower[1], upper[1]) == rl.randint.interval(0.95, 0, 100)
        lower, upper = rl.randint.interval(0.95, 0, 10, pl.Series([0, 100]))
        assert (lower[1], upper[1]) == rl.randint.interval(0.95, 0, 10, 100)

        # A length-1 Series broadcasts like a scalar
        lower, upper = rl.randint.interval(pl.Series([0.95]), pl.Series([0, 2]), 10)
        assert (lower[1], upper[1]) == rl.randint.interval(0.95, 2, 10)

        # confidence == 1.0 is the degenerate case, and unlike Poisson it is finite:
        # the support is bounded, which is why both halves are Int64
        lower, upper = rl.randint.interval(pl.Series([0.95, 1.0]), 0, 10)
        assert (lower[1], upper[1]) == rl.randint.interval(1.0, 0, 10) == (0, 10)
        lower, upper = rl.randint.interval(pl.Series([0.0]), 0, 10)
        assert (lower[0], upper[0]) == rl.randint.interval(0.0, 0, 10)

        # A null or a domain violation nulls both halves of that row
        lower, upper = rl.randint.interval(pl.Series([0.95, 1.5]), 0, 10)
        assert lower.to_list()[1] is None and upper.to_list()[1] is None
        lower, upper = rl.randint.interval(pl.Series([0.95, float("nan")]), 0, 10)
        assert lower.to_list()[1] is None and upper.to_list()[1] is None
        lower, upper = rl.randint.interval(0.95, pl.Series([0, None]), 10)
        assert lower.to_list()[1] is None and upper.to_list()[1] is None
        lower, upper = rl.randint.interval(0.95, pl.Series([0, 20]), 10)   # low > high
        assert lower.to_list()[1] is None and upper.to_list()[1] is None
        lower, upper = rl.randint.interval(0.95, 0, 10, pl.Series([0.0, 0.5]))
        assert lower.to_list()[1] is None and upper.to_list()[1] is None

        # The scalar path stays strict
        with pytest.raises(Exception):
            rl.randint.interval(1.5, 0, 10)

        # Length of inputs mismatch
        with pytest.raises(ValueError, match="lengths don't match"):
            rl.randint.interval(0.95, pl.Series([0, 2, 4]), pl.Series([10, 10]))

    def test_10(self):
        data = {"low": [0, 2], "high": [10, 6]}
        lo_want = [rl.randint.interval(0.95, 0, 10)[0], rl.randint.interval(0.95, 2, 6)[0]]
        hi_want = [rl.randint.interval(0.95, 0, 10)[1], rl.randint.interval(0.95, 2, 6)[1]]

        # The expression is one struct column with `lower` / `upper`
        out = (pl.LazyFrame(data)
            .select(ci = expr.stats.randint.interval(0.95, "low", "high"))
            .collect())
        assert out["ci"].dtype == pl.Struct({"lower": pl.Int64, "upper": pl.Int64})
        assert out["ci"].struct.field("lower").to_list() == lo_want
        assert out["ci"].struct.field("upper").to_list() == hi_want

        # `unnest` gives two plain columns on a DataFrame
        out = (pl.DataFrame(data)
            .with_columns(ci = expr.stats.randint.interval(0.95, "low", "high"))
            .unnest("ci"))
        assert out.columns == ["low", "high", "lower", "upper"]
        assert out["lower"].to_list() == lo_want and out["upper"].to_list() == hi_want

        # Either bound can be taken on its own
        assert (pl.LazyFrame(data)
            .select(lo = expr.stats.randint.interval(0.95, "low", "high").struct.field("lower"))
            .collect())["lo"].to_list() == lo_want

        # `confidence` is per-row, and both halves agree with the eager tuple
        out = (pl.LazyFrame({"c": [0.5, 0.8, 0.95, 1.0]})
            .select(ci = expr.stats.randint.interval("c", 0, 10))
            .collect())
        assert list(zip(out["ci"].struct.field("lower").to_list(),
                        out["ci"].struct.field("upper").to_list())) == [
            rl.randint.interval(c, 0, 10) for c in [0.5, 0.8, 0.95, 1.0]
        ]

        # `loc` shifts both halves, per row
        out = (pl.LazyFrame({"loc": [0, 5]})
            .select(ci = expr.stats.randint.interval(0.80, 0, 3, "loc"))
            .collect())
        assert list(zip(out["ci"].struct.field("lower").to_list(),
                        out["ci"].struct.field("upper").to_list())) == [
            rl.randint.interval(0.80, 0, 3, 0), rl.randint.interval(0.80, 0, 3, 5)
        ]

        # Both halves of a bad row are null, and the query does not abort. The
        # `confidence` guard lives in the plugin, not in `ppf` / `isf`, because
        # (1 - confidence) / 2 stays inside [0; 1] for confidence down to -1.
        out = (pl.LazyFrame({"c": [0.95, 1.5, -0.5, float("nan"), None]})
            .select(ci = expr.stats.randint.interval("c", 0, 10))
            .collect())
        assert out["ci"].struct.field("lower").to_list() == [
            rl.randint.interval(0.95, 0, 10)[0], None, None, None, None
        ]
        assert out["ci"].struct.field("upper").to_list() == [
            rl.randint.interval(0.95, 0, 10)[1], None, None, None, None
        ]

        # `low > high` nulls both halves too
        out = (pl.LazyFrame({"low": [0, 20]})
            .select(ci = expr.stats.randint.interval(0.95, "low", 10))
            .collect())
        assert out["ci"].struct.field("lower").to_list()[1] is None
        assert out["ci"].struct.field("upper").to_list()[1] is None

        # The interval brackets the median, and the streaming engine agrees
        lf = (pl.LazyFrame({"high": list(range(1, 50))})
            .select(ci = expr.stats.randint.interval(0.95, 0, "high"),
                    m  = expr.stats.randint.median(0, "high")))
        got = lf.collect()
        assert all(lo <= m <= hi for lo, m, hi in zip(
            got["ci"].struct.field("lower").to_list(),
            got["m"].to_list(),
            got["ci"].struct.field("upper").to_list(),
        ))
        assert lf.collect(engine="streaming")["m"].to_list() == got["m"].to_list()
