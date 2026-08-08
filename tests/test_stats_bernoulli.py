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
class TestBernoulliExamples:
    def test_rvs(self):
        assert rl.bernoulli.rvs(0.3, 0, 5, 123).to_list() == [0, 0, 1, 1, 0]
        assert rl.bernoulli.rvs(1.0, 5, 3).to_list() == [6, 6, 6]
        assert rl.bernoulli.rvs(0.0, -2, 4).to_list() == [-2, -2, -2, -2]

    def test_pmf(self):
        assert rl.bernoulli.pmf(0, 0.3, 0) == 0.7
        assert rl.bernoulli.pmf(1, 0.3, 0) == 0.3
        assert rl.bernoulli.pmf(5, 0.8, 5) == 0.19999999999999996

    def test_cdf(self):
        assert rl.bernoulli.cdf(0, 0.3) == 0.7
        assert rl.bernoulli.cdf(-1, 0.3) == 0.0
        assert rl.bernoulli.cdf(5, 0.3, 5) == 0.7

    def test_sf(self):
        assert rl.bernoulli.sf(-1, 0.3) == 1.0
        assert rl.bernoulli.sf(0, 0.3) == 0.3
        assert rl.bernoulli.sf(1, 0.3) == 0.0

    def test_ppf(self):
        assert rl.bernoulli.ppf(0.2, 0.3) == 0
        assert rl.bernoulli.ppf(0.8, 0.3) == 1
        assert rl.bernoulli.ppf(0.5, 0.7, loc = 5) == 6
        
    def test_isf(self):
        assert rl.bernoulli.isf(0.2, 0.3) == 1
        assert rl.bernoulli.isf(0.8, 0.3) == 0
        assert rl.bernoulli.isf(0.5, 0.7, loc = 5) == 6

    def test_median(self):
        assert rl.bernoulli.median(0.25) == 0
        assert rl.bernoulli.median(0.75) == 1
        assert rl.bernoulli.median(0.75, 10) == 11

    def test_mean(self):
        assert rl.bernoulli.mean(0.0) == 0.0
        assert rl.bernoulli.mean(0.7) == 0.7
        assert rl.bernoulli.mean(0.7, loc = 2) == 2.7

    def test_var(self):
        assert rl.bernoulli.var(0.5) == 0.25
        assert rl.bernoulli.var(0.8) == 0.15999999999999998
        assert rl.bernoulli.var(0.8, loc = 3) == 0.15999999999999998

    def test_std(self):
        assert rl.bernoulli.std(0.5) == 0.5
        assert rl.bernoulli.std(0.75) == 0.4330127018922193
        assert rl.bernoulli.std(0.75, loc = 3) == 0.4330127018922193

    def test_interval(self):
        assert rl.bernoulli.interval(0.95, 0.1) == (0, 1)
        assert rl.bernoulli.interval(0.90, 0.75) == (0, 1)
        assert rl.bernoulli.interval(0.80, 0.5, 5) == (5, 6)

# --------------------------------------------------------------------------- #
# ---- POLARS CONFIGURATION
# --------------------------------------------------------------------------- #
class TestBernoulliPolarsContract:
    def test_01(self):
        lf = pl.LazyFrame({"k": [0, 1, 0], "q": [0.1, 0.5, 0.9], "p": [0.1, 0.2, 0.3]})
        out = lf.with_columns(
            pmf      = expr.stats.bernoulli.pmf("k", "p"),
            cdf      = expr.stats.bernoulli.cdf("k", "p"),
            sf       = expr.stats.bernoulli.sf("k", "p"),
            ppf      = expr.stats.bernoulli.ppf("q", "p"),
            isf      = expr.stats.bernoulli.isf("q", "p"),
            median   = expr.stats.bernoulli.median("p"),
            mean     = expr.stats.bernoulli.mean("p"),
            var      = expr.stats.bernoulli.var("p"),
            std      = expr.stats.bernoulli.std("p"),
            rvs      = expr.stats.bernoulli.rvs("p", random_state = 1),
            interval = expr.stats.bernoulli.interval(pl.lit(0.95), "p"),
        ).collect()
        assert out.height == 3
        assert out["interval"].dtype == pl.Struct({"lower": pl.Int64, "upper": pl.Int64})
        for name in ["ppf", "isf", "median", "rvs"]:
            assert out[name].dtype == pl.Int64
        for name in ["pmf", "cdf", "sf", "mean", "var", "std"]:
            assert out[name].dtype == pl.Float64

# --------------------------------------------------------------------------- #
# ---- BERNOULLI.RVS(p, loc, size, random_state)
# --------------------------------------------------------------------------- #
class TestBernoulliRVS:
    def test_01(self):
        params = [
            (0.3, 0,   5,      123),
            (0.7, 0,   10,     999),
            (0.5, 5,   20,     42),
            (0.5, -5,  20,     42),
            (0.3, 0,   100000, 123),
            (0.0, 0,   10,     123),
            (1.0, 0,   10,     123),
            (0.0, 5,   10,     123),
            (1.0, 5,   10,     123),
        ]
        for p, loc, size, seed in params:
            out = rl.bernoulli.rvs(p, loc, size, seed).to_numpy()
            assert len(out) == size
            assert all(isinstance(x, np.integer) for x in out)
            assert all(x in (loc, loc + 1) for x in out)
            if p == 0.0:
                assert np.array_equal(out, np.full(size, loc))
            if p == 1.0:
                assert np.array_equal(out, np.full(size, loc + 1))
 
    def test_02(self):
        rng   = np.random.RandomState(11)
        ps    = rng.uniform(0.01, 0.99, 10)
        locs  = rng.randint(-100, 100, 10)
        seeds = rng.randint(0, 1_000_000, 10)
        n = 100000
 
        for p, loc, seed in zip(ps, locs, seeds):
            out1 = rl.bernoulli.rvs(p, int(loc), 50, int(seed)).to_numpy()
            out2 = rl.bernoulli.rvs(p, int(loc), 50, int(seed)).to_numpy()
            assert np.array_equal(out1, out2)

        for p, loc, seed in zip(ps, locs, seeds):
            samples = rl.bernoulli.rvs(p, int(loc), n, int(seed)).to_numpy()
            assert abs(samples.mean() - (loc + p)) < 2e-2
            assert abs(samples.var() - p * (1 - p)) < 2e-2
 
    def test_03(self):
        params = [
            (1e-12,     0,        1000,   123),
            (1 - 1e-12, 0,        1000,   123),
            (0.5,       10**9,    1000,   123),
            (0.5,       -10**9,   1000,   123),
            (0.0,       10**9,    100,    123),
            (1.0,       10**9,    100,    123),
            (0.5,       0,        500000, 123),
        ]
        for p, loc, size, seed in params:
            out = rl.bernoulli.rvs(p, loc, size, seed).to_numpy()
            assert len(out) == size
            assert all(x in (loc, loc + 1) for x in out)
            if p == 0.0:
                assert np.array_equal(out, np.full(size, loc))
            if p == 1.0:
                assert np.array_equal(out, np.full(size, loc + 1))
 
    def test_04(self):
        for p in [-0.1, -1.0, 1.1, 2.0, float('inf'), float('-inf'), float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.bernoulli.rvs(p, 0, 5)
 
    def test_05(self):
        for loc in ["abc"]:
            with pytest.raises(Exception):
                rl.bernoulli.rvs(0.5, loc, 5)
 
    def test_06(self):
        for size in [0, -1, -5, "abc"]:
            with pytest.raises(Exception):
                rl.bernoulli.rvs(0.5, 0, size)
 
    def test_07(self):
        for random_state in ["abc", -1, 1.5]:
            with pytest.raises(Exception):
                rl.bernoulli.rvs(0.5, 0, 5, random_state)

    def test_08(self):
        # The eager function is unchanged: scalar parameters, `size` draws
        assert rl.bernoulli.rvs(0.3, 0, 5, 123).to_list() == [0, 0, 1, 1, 0]
        with pytest.raises(Exception):
            rl.bernoulli.rvs(pl.Series([0.3, 0.5]))
        with pytest.raises(Exception):
            rl.bernoulli.rvs(0.3, pl.Series([0, 1]))

        # The expression draws once per row, so the frame supplies the size
        out = (pl.LazyFrame({"p": [0.3] * 7})
            .select(d = expr.stats.bernoulli.rvs("p", random_state=123))
            .collect())
        assert out.height == 7
        assert out["d"].dtype == pl.Int64
        assert all(v in (0, 1) for v in out["d"].to_list())

        # Same seed, same values
        again = (pl.LazyFrame({"p": [0.3] * 7})
            .select(d = expr.stats.bernoulli.rvs("p", random_state=123))
            .collect())
        assert again["d"].to_list() == out["d"].to_list()

        # Documented divergence: the expression is keyed by row index and the eager
        # form walks a sequential stream, so the same seed gives different values
        assert (pl.LazyFrame({"p": [0.3] * 200})
            .select(d = expr.stats.bernoulli.rvs("p", random_state=123))
            .collect())["d"].to_list() != rl.bernoulli.rvs(0.3, 0, 200, 123).to_list()

    def test_09(self):
        # Engine invariance - the reason the draw is keyed by row index
        lf = pl.LazyFrame({"p": [0.3] * 100_000})
        e = expr.stats.bernoulli.rvs("p", random_state=123)
        a = lf.select(d = e).collect(engine="in-memory")["d"].to_list()
        b = lf.select(d = e).collect(engine="streaming")["d"].to_list()
        assert a == b

        # A per-call stream would emit 16 identical 62 500-row morsels
        assert a[:62_500] != a[62_500:125_000]

        # Slicing is stable
        assert lf.select(d = e).head(3).collect()["d"].to_list() == a[:3]

        # A row's draw travels with the row: reversing the frame permutes the
        # results, it does not redraw them
        df = pl.DataFrame({"p": [0.3] * 50}).with_row_index("i")
        f = df.with_columns(d = expr.stats.bernoulli.rvs("p", random_state=7, index="i"))
        g = df.reverse().with_columns(d = expr.stats.bernoulli.rvs("p", random_state=7, index="i"))
        assert g.sort("i")["d"].to_list() == f["d"].to_list()

    def test_10(self):
        # Per-row parameters, including `loc`
        out = (pl.LazyFrame({"p": [0.5, 0.5], "loc": [0, 100]})
            .select(d = expr.stats.bernoulli.rvs("p", "loc", random_state=99))
            .collect())["d"].to_list()
        assert out[0] in (0, 1)
        assert out[1] in (100, 101)

        # The two degenerate cases hold per row, without a branch of their own
        assert (pl.LazyFrame({"p": [0.0, 1.0, 0.0, 1.0], "loc": [0, 0, 5, 5]})
            .select(d = expr.stats.bernoulli.rvs("p", "loc", random_state=1))
            .collect())["d"].to_list() == [0, 1, 5, 6]

        # Nulls and domain violations null the row
        out = (pl.LazyFrame({"p": [0.3, None, 1.5]})
            .select(d = expr.stats.bernoulli.rvs("p", random_state=1))
            .collect())["d"].to_list()
        assert out[0] is not None
        assert out[1] is None
        assert out[2] is None

        # All-literal parameters still produce one draw per row, because the default
        # index supplies the length
        assert (pl.LazyFrame({"anything": [0] * 4})
            .select(d = expr.stats.bernoulli.rvs(0.3, random_state=1))
            .collect()).height == 4

        # Distributional sanity, mirroring test_02
        n_draws = 100_000
        vals = (pl.LazyFrame({"p": [0.25] * n_draws})
            .select(d = expr.stats.bernoulli.rvs("p", random_state=2024))
            .collect())["d"]
        se = (0.25 * 0.75 / n_draws) ** 0.5
        assert abs(vals.mean() - 0.25) < 6 * se

    def test_11(self):
        # Documented caveat: `pl.int_range(pl.len())` restarts at 0 inside each group,
        # so a fixed seed repeats the same draws in every group
        df = pl.DataFrame({"g": ["a"] * 50 + ["b"] * 50, "p": [0.5] * 100})
        d = df.with_columns(
            d = expr.stats.bernoulli.rvs("p", random_state=5).over("g"))["d"].to_list()
        assert d[:50] == d[50:]

        d = (df.group_by("g", maintain_order=True)
            .agg(expr.stats.bernoulli.rvs("p", random_state=5)))["p"].to_list()
        assert d[0] == d[1]

        # ... and it is not a property of the seed: an unseeded expression draws one
        # base seed per call, and the call is flat, so the groups still coincide
        d = df.with_columns(
            d = expr.stats.bernoulli.rvs("p").over("g"))["d"].to_list()
        assert d[:50] == d[50:]

        # ... and a global row index is the documented fix
        d = (df.with_row_index("i")
            .with_columns(d = expr.stats.bernoulli.rvs("p", random_state=5, index="i").over("g"))
            )["d"].to_list()
        assert d[:50] != d[50:]

        # Documented caveat: independent columns need distinct seeds
        out = pl.DataFrame({"p": [0.5] * 100}).with_columns(
            x = expr.stats.bernoulli.rvs("p", random_state=1),
            y = expr.stats.bernoulli.rvs("p", random_state=2),
        )
        assert out["x"].to_list() != out["y"].to_list()

    def test_12(self):
        # The expression must accept the same seeds the eager form does, which means
        # the whole u64 range has to survive the pickled kwargs boundary
        for random_state in [0, 2**53, 2**63 - 1, 2**63, 2**64 - 1]:
            out = (pl.LazyFrame({"p": [0.5] * 4})
                .select(d = expr.stats.bernoulli.rvs("p", random_state=random_state))
                .collect())
            assert out.height == 4
            assert all(v in (0, 1) for v in out["d"].to_list())

        # Seeds either side of the signed boundary stay distinct
        def draw(random_state):
            return (pl.LazyFrame({"p": [0.5] * 50})
                .select(d = expr.stats.bernoulli.rvs("p", random_state=random_state))
                .collect())["d"].to_list()
        assert draw(2**63 - 1) != draw(2**63)

        # Rejected the same way the eager form rejects them, and on the Python side
        for random_state in ["abc", -1, 1.5, 2**64]:
            with pytest.raises(Exception):
                expr.stats.bernoulli.rvs("p", 0, random_state=random_state)

# --------------------------------------------------------------------------- #
# ---- BERNOULLI.PMF(k, p, loc)
# --------------------------------------------------------------------------- #
class TestBernoulliPMF:
    def test_01(self):
        ks = np.array([0, 1, 5])
        ps = np.array([0.5, 0.5, 0.3])
        locs = np.array([0, 0, 5])
        outs = np.array([rl.bernoulli.pmf(k, p, loc) for (k, p, loc) in zip(ks, ps, locs)])
        refs = sc.bernoulli.pmf(ks, ps, locs)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))

    def test_02(self):
        ks = np.random.RandomState(42).randint(0, 1000, 1000)
        ps = np.random.RandomState(101).uniform(0.000001, 0.999999, 1000)
        locs = np.random.RandomState(404).randint(-1000, 1000, 1000)
        outs = np.array([rl.bernoulli.pmf(k, p, loc) for (k, p, loc) in zip(ks, ps, locs)])
        refs = sc.bernoulli.pmf(ks, ps, locs)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))

    def test_03(self):
        ks = np.array([0, 1, 0, 1, 0, 1, 1, 0, 2])
        ps = np.array([0, 0, 1, 1, 0.5, 0.5, 0.0001, 0.9999, 0.1234])
        locs = np.random.RandomState(404).randint(-1000, 1000, 100)
        outs = np.array([])
        refs = np.array([])
        for k in ks:
            for p in ps:
                for loc in locs:
                    outs = np.append(outs, rl.bernoulli.pmf(k, p, loc))
                    refs = np.append(refs, sc.bernoulli.pmf(k, p, loc))
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))

    def test_04(self):
        for k in [-0.1, 1.5, 0.02, float('inf'), float('nan')]:
            with pytest.raises(Exception):
                assert rl.bernoulli.pmf(k, 0.5)

    def test_05(self):
        for p in [-0.1, float('inf'), float('nan')]:
            with pytest.raises(Exception):
                assert rl.bernoulli.pmf(0, p)

    def test_06(self):
        for loc in [-0.1, 1.5, 0.02, float('inf'), float('nan')]:
            with pytest.raises(Exception):
                assert rl.bernoulli.pmf(0, 0.5, loc)

    def test_07(self):
        # Multiple Polars Series
        assert rl.bernoulli.pmf(pl.Series([0, 1]), 0.3).to_list() == [
            rl.bernoulli.pmf(0, 0.3), rl.bernoulli.pmf(1, 0.3)
        ]
        assert rl.bernoulli.pmf(1, pl.Series([0.1, 0.3])).to_list() == [
            rl.bernoulli.pmf(1, 0.1), rl.bernoulli.pmf(1, 0.3)
        ]
        assert rl.bernoulli.pmf(pl.Series([0, 1]), pl.Series([0.1, 0.3]), pl.Series([0, 1])).to_list() == [
            rl.bernoulli.pmf(0, 0.1, 0), rl.bernoulli.pmf(1, 0.3, 1)
        ]

        # A length-1 Series broadcasts like a scalar
        assert rl.bernoulli.pmf(pl.Series([0, 1]), pl.Series([0.3])).to_list() == [
            rl.bernoulli.pmf(0, 0.3), rl.bernoulli.pmf(1, 0.3)
        ]

        # The result is named after the first Series argument
        assert rl.bernoulli.pmf(pl.Series("k", [0, 1]), 0.3).name == "k"
        assert rl.bernoulli.pmf(0, pl.Series("p", [0.1, 0.3])).name == "p"
        assert rl.bernoulli.pmf(0, 0.3, pl.Series("loc", [0, 1])).name == "loc"

        # A DataFrame column is just a Series
        df = pl.DataFrame({"k": [0, 1, 5], "p": [0.3, 0.3, 0.8], "loc": [0, 0, 5]})
        assert rl.bernoulli.pmf(df["k"], df["p"], df["loc"]).to_list() == [
            rl.bernoulli.pmf(0, 0.3, 0), rl.bernoulli.pmf(1, 0.3, 0), rl.bernoulli.pmf(5, 0.8, 5)
        ]

        # Input Violations
        assert rl.bernoulli.pmf(pl.Series([0, None]), 0.3).to_list()[1] is None
        assert rl.bernoulli.pmf(0, pl.Series([0.3, None])).to_list()[1] is None
        assert rl.bernoulli.pmf(0, 0.3, pl.Series([0, None])).to_list()[1] is None
        assert all(x is None for x in rl.bernoulli.pmf(pl.Series([None, None]), 0.3).to_list())
        assert rl.bernoulli.pmf(0, pl.Series([0.3, 1.1])).to_list()[1] is None            # p outside [0; 1]
        assert rl.bernoulli.pmf(0, pl.Series([0.3, float('nan')])).to_list()[1] is None   # p not finite
        assert rl.bernoulli.pmf(pl.Series([0.0, 0.5]), 0.3).to_list()[1] is None          # k not integral
        assert rl.bernoulli.pmf(pl.Series([float('inf'), 1]), 0.3).to_list()[0] is None   # k not finite
        assert rl.bernoulli.pmf(0, 0.3, pl.Series([0.0, 0.5])).to_list()[1] is None       # loc not integral

        # A whole float is a valid integer parameter, it is not truncated away
        assert rl.bernoulli.pmf(pl.Series([1.0]), 0.3).to_list() == [rl.bernoulli.pmf(1, 0.3)]

        # Outside the support is a value, not a violation
        assert rl.bernoulli.pmf(pl.Series([-1, 2]), 0.3).to_list() == [0.0, 0.0]

        # The scalar path stays strict where the Series path nulls
        with pytest.raises(Exception):
            rl.bernoulli.pmf(0, 1.1)

        # Length of inputs mismatch
        with pytest.raises(ValueError, match="lengths don't match"):
            rl.bernoulli.pmf(pl.Series([0, 1, 0]), pl.Series([0.1, 0.2]), 0)

    def test_08(self):
        data = {"k": [0, 1, 5], "p": [0.3, 0.3, 0.8], "loc": [0, 0, 5]}
        want = [rl.bernoulli.pmf(0, 0.3, 0), rl.bernoulli.pmf(1, 0.3, 0), rl.bernoulli.pmf(5, 0.8, 5)]

        # Polars DataFrame
        out = pl.DataFrame(data).with_columns(result = expr.stats.bernoulli.pmf("k", "p", "loc"))
        assert out.columns == ["k", "p", "loc", "result"]
        assert out["result"].to_list() == want

        # Polars LazyFrame
        assert (pl.LazyFrame(data)
            .select(result = expr.stats.bernoulli.pmf(pl.col("k"), pl.col("p"), pl.col("loc")))
            .collect())["result"].to_list() == want

        # An unnamed expression takes the name of its first argument
        assert pl.DataFrame(data).select(expr.stats.bernoulli.pmf("k", "p", "loc")).columns == ["k"]

        # Literals broadcast against columns
        assert (pl.LazyFrame({"k": [0, 1]})
            .select(result = expr.stats.bernoulli.pmf("k", 0.3))
            .collect())["result"].to_list() == [rl.bernoulli.pmf(0, 0.3), rl.bernoulli.pmf(1, 0.3)]

        # `loc` defaults to 0 and is broadcastable per row
        assert (pl.LazyFrame({"k": [0, 1], "loc": [0, 1]})
            .select(result = expr.stats.bernoulli.pmf("k", 0.3, "loc"))
            .collect())["result"].to_list() == [rl.bernoulli.pmf(0, 0.3, 0), rl.bernoulli.pmf(1, 0.3, 1)]

        # A bad row nulls that row rather than aborting the query
        assert (pl.LazyFrame({"k": [0, 1, None], "p": [0.3, 1.5, 0.3]})
            .select(result = expr.stats.bernoulli.pmf("k", "p"))
            .collect())["result"].to_list() == [rl.bernoulli.pmf(0, 0.3), None, None]

        # The expression and the eager Series path agree
        assert (pl.LazyFrame(data)
            .select(result = expr.stats.bernoulli.pmf("k", "p", "loc"))
            .collect())["result"].to_list() == rl.bernoulli.pmf(
                pl.Series(data["k"]), pl.Series(data["p"]), pl.Series(data["loc"])).to_list()

        # The streaming engine agrees with the in-memory one
        lf = pl.LazyFrame({"k": list(range(-2, 4))}).select(result = expr.stats.bernoulli.pmf("k", 0.3))
        assert lf.collect(engine="streaming")["result"].to_list() == \
               lf.collect(engine="in-memory")["result"].to_list()

# --------------------------------------------------------------------------- #
# ---- BERNOULLI.CDF(k, p, loc)
# --------------------------------------------------------------------------- #
class TestBernoulliCDF:
    def test_01(self):
        ks = np.array([0, 1, 5])
        ps = np.array([0.5, 0.5, 0.3])
        locs = np.array([0, 0, 5])
        outs = np.array([rl.bernoulli.cdf(k, p, loc) for (k, p, loc) in zip(ks, ps, locs)])
        refs = sc.bernoulli.cdf(ks, ps, locs)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
 
    def test_02(self):
        ks = np.random.RandomState(42).randint(0, 1000, 1000)
        ps = np.random.RandomState(101).uniform(0.000001, 0.999999, 1000)
        locs = np.random.RandomState(404).randint(-1000, 1000, 1000)
        outs = np.array([rl.bernoulli.cdf(k, p, loc) for (k, p, loc) in zip(ks, ps, locs)])
        refs = sc.bernoulli.cdf(ks, ps, locs)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
 
    def test_03(self):
        ks = np.array([0, 1, 0, 1, 0, 1, 1, 0, 2])
        ps = np.array([0, 0, 1, 1, 0.5, 0.5, 0.0001, 0.9999, 0.1234])
        locs = np.random.RandomState(404).randint(-1000, 1000, 100)
        outs = np.array([])
        refs = np.array([])
        for k in ks:
            for p in ps:
                for loc in locs:
                    outs = np.append(outs, rl.bernoulli.cdf(k, p, loc))
                    refs = np.append(refs, sc.bernoulli.cdf(k, p, loc))
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
 
    def test_04(self):
        for k in [-0.1, 1.5, 0.02, float('inf'), float('nan')]:
            with pytest.raises(Exception):
                assert rl.bernoulli.cdf(k, 0.5)
 
    def test_05(self):
        for p in [-0.1, 1.1, float('inf'), float('nan')]:
            with pytest.raises(Exception):
                assert rl.bernoulli.cdf(0, p)
 
    def test_06(self):
        for loc in [-0.1, 1.5, 0.02, float('inf'), float('nan')]:
            with pytest.raises(Exception):
                assert rl.bernoulli.cdf(0, 0.5, loc)

    def test_07(self):
        # Multiple Polars Series
        assert rl.bernoulli.cdf(pl.Series([-1, 0, 1]), 0.3).to_list() == [
            rl.bernoulli.cdf(-1, 0.3), rl.bernoulli.cdf(0, 0.3), rl.bernoulli.cdf(1, 0.3)
        ]
        assert rl.bernoulli.cdf(0, pl.Series([0.1, 0.3])).to_list() == [
            rl.bernoulli.cdf(0, 0.1), rl.bernoulli.cdf(0, 0.3)
        ]
        assert rl.bernoulli.cdf(pl.Series([0, 5]), pl.Series([0.3, 0.3]), pl.Series([0, 5])).to_list() == [
            rl.bernoulli.cdf(0, 0.3, 0), rl.bernoulli.cdf(5, 0.3, 5)
        ]

        # A length-1 Series broadcasts like a scalar
        assert rl.bernoulli.cdf(pl.Series([0, 1]), pl.Series([0.3])).to_list() == [
            rl.bernoulli.cdf(0, 0.3), rl.bernoulli.cdf(1, 0.3)
        ]

        # The result is named after the first Series argument
        assert rl.bernoulli.cdf(pl.Series("k", [0, 1]), 0.3).name == "k"
        assert rl.bernoulli.cdf(0, pl.Series("p", [0.1, 0.3])).name == "p"

        # A DataFrame column is just a Series
        df = pl.DataFrame({"k": [0, 1], "p": [0.3, 0.8], "loc": [0, 0]})
        assert rl.bernoulli.cdf(df["k"], df["p"], df["loc"]).to_list() == [
            rl.bernoulli.cdf(0, 0.3, 0), rl.bernoulli.cdf(1, 0.8, 0)
        ]

        # Input Violations
        assert rl.bernoulli.cdf(pl.Series([0, None]), 0.3).to_list()[1] is None
        assert rl.bernoulli.cdf(0, pl.Series([0.3, None])).to_list()[1] is None
        assert rl.bernoulli.cdf(0, 0.3, pl.Series([0, None])).to_list()[1] is None
        assert all(x is None for x in rl.bernoulli.cdf(pl.Series([None, None]), 0.3).to_list())
        assert rl.bernoulli.cdf(0, pl.Series([0.3, 1.1])).to_list()[1] is None          # p outside [0; 1]
        assert rl.bernoulli.cdf(pl.Series([0.0, 0.5]), 0.3).to_list()[1] is None        # k not integral
        assert rl.bernoulli.cdf(0, 0.3, pl.Series([0.0, 0.5])).to_list()[1] is None     # loc not integral

        # A whole float is a valid integer parameter, it is not truncated away
        assert rl.bernoulli.cdf(pl.Series([1.0]), 0.3).to_list() == [rl.bernoulli.cdf(1, 0.3)]

        # The CDF saturates outside the support, it does not flag a violation
        assert rl.bernoulli.cdf(pl.Series([-1, 2]), 0.3).to_list() == [0.0, 1.0]

        # The scalar path stays strict where the Series path nulls
        with pytest.raises(Exception):
            rl.bernoulli.cdf(0, 1.1)

        # Length of inputs mismatch
        with pytest.raises(ValueError, match="lengths don't match"):
            rl.bernoulli.cdf(pl.Series([0, 1, 0]), pl.Series([0.1, 0.2]), 0)

    def test_08(self):
        data = {"k": [0, 1, 5], "p": [0.3, 0.3, 0.3], "loc": [0, 0, 5]}
        want = [rl.bernoulli.cdf(0, 0.3, 0), rl.bernoulli.cdf(1, 0.3, 0), rl.bernoulli.cdf(5, 0.3, 5)]

        # Polars DataFrame
        out = pl.DataFrame(data).with_columns(result = expr.stats.bernoulli.cdf("k", "p", "loc"))
        assert out.columns == ["k", "p", "loc", "result"]
        assert out["result"].to_list() == want

        # Polars LazyFrame
        assert (pl.LazyFrame(data)
            .select(result = expr.stats.bernoulli.cdf(pl.col("k"), pl.col("p"), pl.col("loc")))
            .collect())["result"].to_list() == want

        # Literals broadcast against columns
        assert (pl.LazyFrame({"k": [0, 1]})
            .select(result = expr.stats.bernoulli.cdf("k", 0.3))
            .collect())["result"].to_list() == [rl.bernoulli.cdf(0, 0.3), rl.bernoulli.cdf(1, 0.3)]

        # `loc` defaults to 0 and is broadcastable per row
        assert (pl.LazyFrame({"k": [0, 1], "loc": [0, 1]})
            .select(result = expr.stats.bernoulli.cdf("k", 0.3, "loc"))
            .collect())["result"].to_list() == [rl.bernoulli.cdf(0, 0.3, 0), rl.bernoulli.cdf(1, 0.3, 1)]

        # A bad row nulls that row rather than aborting the query
        assert (pl.LazyFrame({"k": [0, 1, None], "p": [0.3, 1.5, 0.3]})
            .select(result = expr.stats.bernoulli.cdf("k", "p"))
            .collect())["result"].to_list() == [rl.bernoulli.cdf(0, 0.3), None, None]

        # The expression and the eager Series path agree
        assert (pl.LazyFrame(data)
            .select(result = expr.stats.bernoulli.cdf("k", "p", "loc"))
            .collect())["result"].to_list() == rl.bernoulli.cdf(
                pl.Series(data["k"]), pl.Series(data["p"]), pl.Series(data["loc"])).to_list()

        # The streaming engine agrees with the in-memory one
        lf = pl.LazyFrame({"k": list(range(-2, 4))}).select(result = expr.stats.bernoulli.cdf("k", 0.3))
        assert lf.collect(engine="streaming")["result"].to_list() == \
               lf.collect(engine="in-memory")["result"].to_list()

# --------------------------------------------------------------------------- #
# ---- BERNOULLI.SF(k, p, loc)
# --------------------------------------------------------------------------- #
class TestBernoulliSF:
    def test_01(self):
        ks = np.array([0, 1, 5])
        ps = np.array([0.5, 0.5, 0.3])
        locs = np.array([0, 0, 5])
        outs = np.array([rl.bernoulli.sf(k, p, loc) for (k, p, loc) in zip(ks, ps, locs)])
        refs = sc.bernoulli.sf(ks, ps, locs)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
 
    def test_02(self):
        ks = np.random.RandomState(42).randint(0, 1000, 1000)
        ps = np.random.RandomState(101).uniform(0.000001, 0.999999, 1000)
        locs = np.random.RandomState(404).randint(-1000, 1000, 1000)
        outs = np.array([rl.bernoulli.sf(k, p, loc) for (k, p, loc) in zip(ks, ps, locs)])
        refs = sc.bernoulli.sf(ks, ps, locs)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
 
    def test_03(self):
        ks = np.array([0, 1, 0, 1, 0, 1, 1, 0, 2])
        ps = np.array([0, 0, 1, 1, 0.5, 0.5, 0.0001, 0.9999, 0.1234])
        locs = np.random.RandomState(404).randint(-1000, 1000, 100)
        outs = np.array([])
        refs = np.array([])
        for k in ks:
            for p in ps:
                for loc in locs:
                    outs = np.append(outs, rl.bernoulli.sf(k, p, loc))
                    refs = np.append(refs, sc.bernoulli.sf(k, p, loc))
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
 
    def test_04(self):
        for k in [-0.1, 1.5, 0.02, float('inf'), float('nan')]:
            with pytest.raises(Exception):
                assert rl.bernoulli.sf(k, 0.5)
 
    def test_05(self):
        for p in [-0.1, 1.1, float('inf'), float('nan')]:
            with pytest.raises(Exception):
                assert rl.bernoulli.sf(0, p)
 
    def test_06(self):
        for loc in [-0.1, 1.5, 0.02, float('inf'), float('nan')]:
            with pytest.raises(Exception):
                assert rl.bernoulli.sf(0, 0.5, loc)

    def test_07(self):
        # Multiple Polars Series
        assert rl.bernoulli.sf(pl.Series([-1, 0, 1]), 0.3).to_list() == [
            rl.bernoulli.sf(-1, 0.3), rl.bernoulli.sf(0, 0.3), rl.bernoulli.sf(1, 0.3)
        ]
        assert rl.bernoulli.sf(0, pl.Series([0.1, 0.3])).to_list() == [
            rl.bernoulli.sf(0, 0.1), rl.bernoulli.sf(0, 0.3)
        ]
        assert rl.bernoulli.sf(pl.Series([0, 5]), pl.Series([0.3, 0.3]), pl.Series([0, 5])).to_list() == [
            rl.bernoulli.sf(0, 0.3, 0), rl.bernoulli.sf(5, 0.3, 5)
        ]

        # A length-1 Series broadcasts like a scalar
        assert rl.bernoulli.sf(pl.Series([0, 1]), pl.Series([0.3])).to_list() == [
            rl.bernoulli.sf(0, 0.3), rl.bernoulli.sf(1, 0.3)
        ]

        # The result is named after the first Series argument
        assert rl.bernoulli.sf(pl.Series("k", [0, 1]), 0.3).name == "k"
        assert rl.bernoulli.sf(0, pl.Series("p", [0.1, 0.3])).name == "p"

        # A DataFrame column is just a Series
        df = pl.DataFrame({"k": [0, 1], "p": [0.3, 0.8], "loc": [0, 0]})
        assert rl.bernoulli.sf(df["k"], df["p"], df["loc"]).to_list() == [
            rl.bernoulli.sf(0, 0.3, 0), rl.bernoulli.sf(1, 0.8, 0)
        ]

        # Input Violations
        assert rl.bernoulli.sf(pl.Series([0, None]), 0.3).to_list()[1] is None
        assert rl.bernoulli.sf(0, pl.Series([0.3, None])).to_list()[1] is None
        assert rl.bernoulli.sf(0, 0.3, pl.Series([0, None])).to_list()[1] is None
        assert all(x is None for x in rl.bernoulli.sf(pl.Series([None, None]), 0.3).to_list())
        assert rl.bernoulli.sf(0, pl.Series([0.3, 1.1])).to_list()[1] is None          # p outside [0; 1]
        assert rl.bernoulli.sf(pl.Series([0.0, 0.5]), 0.3).to_list()[1] is None        # k not integral
        assert rl.bernoulli.sf(0, 0.3, pl.Series([0.0, 0.5])).to_list()[1] is None     # loc not integral

        # A whole float is a valid integer parameter, it is not truncated away
        assert rl.bernoulli.sf(pl.Series([1.0]), 0.3).to_list() == [rl.bernoulli.sf(1, 0.3)]

        # The SF saturates outside the support, it does not flag a violation
        assert rl.bernoulli.sf(pl.Series([-1, 2]), 0.3).to_list() == [1.0, 0.0]

        # CDF and SF still sum to one, row by row
        ks = pl.Series([-1, 0, 1, 2])
        assert all(c + s == 1.0 for c, s in zip(
            rl.bernoulli.cdf(ks, 0.3).to_list(), rl.bernoulli.sf(ks, 0.3).to_list()))

        # The scalar path stays strict where the Series path nulls
        with pytest.raises(Exception):
            rl.bernoulli.sf(0, 1.1)

        # Length of inputs mismatch
        with pytest.raises(ValueError, match="lengths don't match"):
            rl.bernoulli.sf(pl.Series([0, 1, 0]), pl.Series([0.1, 0.2]), 0)

    def test_08(self):
        data = {"k": [0, 1, 5], "p": [0.3, 0.3, 0.3], "loc": [0, 0, 5]}
        want = [rl.bernoulli.sf(0, 0.3, 0), rl.bernoulli.sf(1, 0.3, 0), rl.bernoulli.sf(5, 0.3, 5)]

        # Polars DataFrame
        out = pl.DataFrame(data).with_columns(result = expr.stats.bernoulli.sf("k", "p", "loc"))
        assert out.columns == ["k", "p", "loc", "result"]
        assert out["result"].to_list() == want

        # Polars LazyFrame
        assert (pl.LazyFrame(data)
            .select(result = expr.stats.bernoulli.sf(pl.col("k"), pl.col("p"), pl.col("loc")))
            .collect())["result"].to_list() == want

        # Literals broadcast against columns
        assert (pl.LazyFrame({"k": [0, 1]})
            .select(result = expr.stats.bernoulli.sf("k", 0.3))
            .collect())["result"].to_list() == [rl.bernoulli.sf(0, 0.3), rl.bernoulli.sf(1, 0.3)]

        # `loc` defaults to 0 and is broadcastable per row
        assert (pl.LazyFrame({"k": [0, 1], "loc": [0, 1]})
            .select(result = expr.stats.bernoulli.sf("k", 0.3, "loc"))
            .collect())["result"].to_list() == [rl.bernoulli.sf(0, 0.3, 0), rl.bernoulli.sf(1, 0.3, 1)]

        # A bad row nulls that row rather than aborting the query
        assert (pl.LazyFrame({"k": [0, 1, None], "p": [0.3, 1.5, 0.3]})
            .select(result = expr.stats.bernoulli.sf("k", "p"))
            .collect())["result"].to_list() == [rl.bernoulli.sf(0, 0.3), None, None]

        # `cdf` and `sf` remain complementary inside one query
        out = (pl.LazyFrame({"k": [-1, 0, 1, 2]}).select(
            cdf = expr.stats.bernoulli.cdf("k", 0.3),
            sf  = expr.stats.bernoulli.sf("k", 0.3),
        ).collect())
        assert [c + s for c, s in zip(out["cdf"].to_list(), out["sf"].to_list())] == [1.0] * 4

        # The streaming engine agrees with the in-memory one
        lf = pl.LazyFrame({"k": list(range(-2, 4))}).select(result = expr.stats.bernoulli.sf("k", 0.3))
        assert lf.collect(engine="streaming")["result"].to_list() == \
               lf.collect(engine="in-memory")["result"].to_list()

# --------------------------------------------------------------------------- #
# ---- BERNOULLI.PPF(q, p, loc)
# --------------------------------------------------------------------------- #
class TestBernoulliPPF:
    def test_01(self):
        qs = np.array([0.25, 0.75, 0.75])
        ps = np.array([0.5, 0.5, 0.5])
        locs = np.array([0, 0, 5])
        outs = np.array([rl.bernoulli.ppf(q, p, loc) for (q, p, loc) in zip(qs, ps, locs)])
        refs = sc.bernoulli.ppf(qs, ps, locs)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
 
    def test_02(self):
        qs = np.random.RandomState(7).uniform(0.000001, 0.999999, 1000)
        ps = np.random.RandomState(101).uniform(0.000001, 0.999999, 1000)
        locs = np.random.RandomState(404).randint(-1000, 1000, 1000)
        outs = np.array([rl.bernoulli.ppf(q, p, loc) for (q, p, loc) in zip(qs, ps, locs)])
        refs = sc.bernoulli.ppf(qs, ps, locs)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
 
    def test_03(self):
        qs = np.array([1e-12, 0.3, 0.7, 1 - 1e-12, 0.5])
        ps = np.array([0.0001, 0.5, 0.9999])
        locs = np.random.RandomState(404).randint(-1000, 1000, 100)
        outs = np.array([])
        refs = np.array([])
        for q in qs:
            for p in ps:
                for loc in locs:
                    outs = np.append(outs, rl.bernoulli.ppf(q, p, loc))
                    refs = np.append(refs, sc.bernoulli.ppf(q, p, loc))
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
        assert rl.bernoulli.ppf(1.0, 0.0) == 0
        assert rl.bernoulli.ppf(1.0, 0.0, -5) == -5
 
    def test_04(self):
        for q in [-0.1, 1.1, float('inf'), float('nan')]:
            with pytest.raises(Exception):
                assert rl.bernoulli.ppf(q, 0.5)
 
    def test_05(self):
        for p in [-0.1, 1.1, float('inf'), float('nan')]:
            with pytest.raises(Exception):
                assert rl.bernoulli.ppf(0.5, p)
 
    def test_06(self):
        for loc in ["abc", -0.1, 1.5, float('inf'), float('nan')]:
            with pytest.raises(Exception):
                assert rl.bernoulli.ppf(0.5, 0.5, loc)

    def test_07(self):
        # Multiple Polars Series, and the quantile stays an integer column
        out = rl.bernoulli.ppf(pl.Series([0.2, 0.8]), 0.3)
        assert out.dtype == pl.Int64
        assert out.to_list() == [rl.bernoulli.ppf(0.2, 0.3), rl.bernoulli.ppf(0.8, 0.3)]
        assert rl.bernoulli.ppf(0.5, pl.Series([0.3, 0.7])).to_list() == [
            rl.bernoulli.ppf(0.5, 0.3), rl.bernoulli.ppf(0.5, 0.7)
        ]
        assert rl.bernoulli.ppf(pl.Series([0.2, 0.8]), pl.Series([0.3, 0.3]), pl.Series([0, 5])).to_list() == [
            rl.bernoulli.ppf(0.2, 0.3, 0), rl.bernoulli.ppf(0.8, 0.3, 5)
        ]

        # A length-1 Series broadcasts like a scalar
        assert rl.bernoulli.ppf(pl.Series([0.2, 0.8]), pl.Series([0.3])).to_list() == [
            rl.bernoulli.ppf(0.2, 0.3), rl.bernoulli.ppf(0.8, 0.3)
        ]

        # The result is named after the first Series argument
        assert rl.bernoulli.ppf(pl.Series("q", [0.2, 0.8]), 0.3).name == "q"
        assert rl.bernoulli.ppf(0.5, pl.Series("p", [0.3, 0.7])).name == "p"

        # A DataFrame column is just a Series
        df = pl.DataFrame({"q": [0.2, 0.8], "p": [0.3, 0.3], "loc": [0, 5]})
        assert rl.bernoulli.ppf(df["q"], df["p"], df["loc"]).to_list() == [
            rl.bernoulli.ppf(0.2, 0.3, 0), rl.bernoulli.ppf(0.8, 0.3, 5)
        ]

        # Input Violations
        assert rl.bernoulli.ppf(pl.Series([0.5, None]), 0.3).to_list()[1] is None
        assert rl.bernoulli.ppf(pl.Series([0.5, 1.1]), 0.3).to_list()[1] is None
        assert rl.bernoulli.ppf(pl.Series([0.5, -0.1]), 0.3).to_list()[1] is None
        assert rl.bernoulli.ppf(pl.Series([0.5, float('nan')]), 0.3).to_list()[1] is None
        assert rl.bernoulli.ppf(0.5, pl.Series([0.3, 1.1])).to_list()[1] is None
        assert rl.bernoulli.ppf(0.5, 0.3, pl.Series([0, None])).to_list()[1] is None
        assert rl.bernoulli.ppf(0.5, 0.3, pl.Series([0.0, 0.5])).to_list()[1] is None   # loc not integral

        # Both ends of the interval are valid quantiles
        assert rl.bernoulli.ppf(pl.Series([0.0, 1.0]), 0.3).to_list() == [
            rl.bernoulli.ppf(0.0, 0.3), rl.bernoulli.ppf(1.0, 0.3)
        ]

        # The scalar path stays strict where the Series path nulls
        with pytest.raises(Exception):
            rl.bernoulli.ppf(1.1, 0.3)

        # Length of inputs mismatch
        with pytest.raises(ValueError, match="lengths don't match"):
            rl.bernoulli.ppf(pl.Series([0.1, 0.5, 0.9]), pl.Series([0.3, 0.3]), 0)

    def test_08(self):
        data = {"q": [0.2, 0.8], "p": [0.3, 0.3], "loc": [0, 5]}
        want = [rl.bernoulli.ppf(0.2, 0.3, 0), rl.bernoulli.ppf(0.8, 0.3, 5)]

        # Polars DataFrame
        out = pl.DataFrame(data).with_columns(result = expr.stats.bernoulli.ppf("q", "p", "loc"))
        assert out["result"].dtype == pl.Int64
        assert out["result"].to_list() == want

        # Polars LazyFrame
        assert (pl.LazyFrame(data)
            .select(result = expr.stats.bernoulli.ppf(pl.col("q"), pl.col("p"), pl.col("loc")))
            .collect())["result"].to_list() == want

        # Literals broadcast against columns
        assert (pl.LazyFrame({"q": [0.2, 0.8]})
            .select(result = expr.stats.bernoulli.ppf("q", 0.3))
            .collect())["result"].to_list() == [rl.bernoulli.ppf(0.2, 0.3), rl.bernoulli.ppf(0.8, 0.3)]

        # A bad row nulls that row rather than aborting the query
        assert (pl.LazyFrame({"q": [0.5, 1.1, None]})
            .select(result = expr.stats.bernoulli.ppf("q", 0.3))
            .collect())["result"].to_list() == [rl.bernoulli.ppf(0.5, 0.3), None, None]

        # `ppf` inverts `cdf` on the support, inside one query
        out = (pl.LazyFrame({"k": [0, 1]}).select(
            k   = pl.col("k"),
            ppf = expr.stats.bernoulli.ppf(expr.stats.bernoulli.cdf("k", 0.3), 0.3),
        ).collect())
        assert out["ppf"].to_list() == out["k"].to_list()

        # The streaming engine agrees with the in-memory one
        lf = pl.LazyFrame({"q": [0.0, 0.2, 0.5, 0.8, 1.0]}).select(
            result = expr.stats.bernoulli.ppf("q", 0.3))
        assert lf.collect(engine="streaming")["result"].to_list() == \
               lf.collect(engine="in-memory")["result"].to_list()

# --------------------------------------------------------------------------- #
# ---- BERNOULLI.ISF(q, p, loc)
# --------------------------------------------------------------------------- #
class TestBernoulliISF:
    def test_01(self):
        qs = np.array([0.25, 0.75, 0.25])
        ps = np.array([0.5, 0.5, 0.5])
        locs = np.array([0, 0, 5])
        outs = np.array([rl.bernoulli.isf(q, p, loc) for (q, p, loc) in zip(qs, ps, locs)])
        refs = sc.bernoulli.isf(qs, ps, locs)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
 
    def test_02(self):
        qs = np.random.RandomState(7).uniform(0.000001, 0.999999, 1000)
        ps = np.random.RandomState(101).uniform(0.000001, 0.999999, 1000)
        locs = np.random.RandomState(404).randint(-1000, 1000, 1000)
        outs = np.array([rl.bernoulli.isf(q, p, loc) for (q, p, loc) in zip(qs, ps, locs)])
        refs = sc.bernoulli.isf(qs, ps, locs)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
 
    def test_03(self):
        qs = np.array([0.0, 1e-12, 0.3, 0.7, 1 - 1e-12, 1e-12, 0.5])
        ps = np.array([1e-12, 0.0001, 0.5, 0.9999, 1.0])
        locs = np.random.RandomState(404).randint(-1000, 1000, 100)
        outs = np.array([])
        refs = np.array([])
        for q in qs:
            for p in ps:
                for loc in locs:
                    outs = np.append(outs, rl.bernoulli.isf(q, p, loc))
                    refs = np.append(refs, sc.bernoulli.isf(q, p, loc))
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
        for q in [1e-12, 0.5, 1 - 1e-12]:
            for loc in locs:
                assert rl.bernoulli.isf(q, 0.0, loc) == sc.bernoulli.isf(q, 0.0, loc)
 
    def test_04(self):
        for q in [-0.1, -1.0, 1.1, 2.0, float('inf'), float('-inf'), float('nan')]:
            with pytest.raises(Exception):
                assert rl.bernoulli.isf(q, 0.5)
 
    def test_05(self):
        for p in [-0.1, -1.0, 1.1, 2.0, float('inf'), float('-inf'), float('nan')]:
            with pytest.raises(Exception):
                assert rl.bernoulli.isf(0.5, p)
 
    def test_06(self):
        for loc in ["abc", -0.1, 1.5, float('inf'), float('nan')]:
            with pytest.raises(Exception):
                assert rl.bernoulli.isf(0.5, 0.5, loc)

    def test_07(self):
        # Multiple Polars Series, and the quantile stays an integer column
        out = rl.bernoulli.isf(pl.Series([0.2, 0.8]), 0.3)
        assert out.dtype == pl.Int64
        assert out.to_list() == [rl.bernoulli.isf(0.2, 0.3), rl.bernoulli.isf(0.8, 0.3)]
        assert rl.bernoulli.isf(0.5, pl.Series([0.3, 0.7])).to_list() == [
            rl.bernoulli.isf(0.5, 0.3), rl.bernoulli.isf(0.5, 0.7)
        ]
        assert rl.bernoulli.isf(pl.Series([0.2, 0.8]), pl.Series([0.3, 0.3]), pl.Series([0, 5])).to_list() == [
            rl.bernoulli.isf(0.2, 0.3, 0), rl.bernoulli.isf(0.8, 0.3, 5)
        ]

        # A length-1 Series broadcasts like a scalar
        assert rl.bernoulli.isf(pl.Series([0.2, 0.8]), pl.Series([0.3])).to_list() == [
            rl.bernoulli.isf(0.2, 0.3), rl.bernoulli.isf(0.8, 0.3)
        ]

        # The result is named after the first Series argument
        assert rl.bernoulli.isf(pl.Series("q", [0.2, 0.8]), 0.3).name == "q"
        assert rl.bernoulli.isf(0.5, pl.Series("p", [0.3, 0.7])).name == "p"

        # A DataFrame column is just a Series
        df = pl.DataFrame({"q": [0.2, 0.8], "p": [0.3, 0.3], "loc": [0, 5]})
        assert rl.bernoulli.isf(df["q"], df["p"], df["loc"]).to_list() == [
            rl.bernoulli.isf(0.2, 0.3, 0), rl.bernoulli.isf(0.8, 0.3, 5)
        ]

        # Input Violations
        assert rl.bernoulli.isf(pl.Series([0.5, None]), 0.3).to_list()[1] is None
        assert rl.bernoulli.isf(pl.Series([0.5, 1.1]), 0.3).to_list()[1] is None
        assert rl.bernoulli.isf(pl.Series([0.5, -0.1]), 0.3).to_list()[1] is None
        assert rl.bernoulli.isf(pl.Series([0.5, float('nan')]), 0.3).to_list()[1] is None
        assert rl.bernoulli.isf(0.5, pl.Series([0.3, 1.1])).to_list()[1] is None
        assert rl.bernoulli.isf(0.5, 0.3, pl.Series([0, None])).to_list()[1] is None
        assert rl.bernoulli.isf(0.5, 0.3, pl.Series([0.0, 0.5])).to_list()[1] is None   # loc not integral

        # Both ends of the interval are valid quantiles
        assert rl.bernoulli.isf(pl.Series([0.0, 1.0]), 0.3).to_list() == [
            rl.bernoulli.isf(0.0, 0.3), rl.bernoulli.isf(1.0, 0.3)
        ]

        # `isf(q)` and `ppf(1 - q)` agree row by row
        qs = [0.1, 0.3, 0.5, 0.7, 0.9]
        assert rl.bernoulli.isf(pl.Series(qs), 0.3).to_list() == \
               rl.bernoulli.ppf(pl.Series([1 - q for q in qs]), 0.3).to_list()

        # The scalar path stays strict where the Series path nulls
        with pytest.raises(Exception):
            rl.bernoulli.isf(1.1, 0.3)

        # Length of inputs mismatch
        with pytest.raises(ValueError, match="lengths don't match"):
            rl.bernoulli.isf(pl.Series([0.1, 0.5, 0.9]), pl.Series([0.3, 0.3]), 0)

# --------------------------------------------------------------------------- #
# ---- BERNOULLI.MEDIAN(p, loc)
# --------------------------------------------------------------------------- #
class TestBernoulliMedian:
    def test_01(self):
        ps = np.array([0.3, 0.3])
        locs = np.array([0, 5])
        outs = np.array([rl.bernoulli.median(p, loc) for (p, loc) in zip(ps, locs)])
        refs = sc.bernoulli.median(ps, locs)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
 
    def test_02(self):
        ps = np.random.RandomState(202).uniform(0.000001, 0.999999, 1000)
        locs = np.random.RandomState(404).randint(-1000, 1000, 1000)
        outs = np.array([rl.bernoulli.median(p, loc) for (p, loc) in zip(ps, locs)])
        refs = sc.bernoulli.median(ps, locs)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
 
    def test_03(self):
        ps = np.array([0, 1, 0.0001, 0.9999, 0.5, 0.1234])
        locs = np.random.RandomState(404).randint(-1000, 1000, 100)
        outs = np.array([])
        refs = np.array([])
        for p in ps:
            for loc in locs:
                outs = np.append(outs, rl.bernoulli.median(p, loc))
                refs = np.append(refs, sc.bernoulli.median(p, loc))
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
 
    def test_04(self):
        for p in [-0.1, 1.1, float('inf'), float('nan')]:
            with pytest.raises(Exception):
                assert rl.bernoulli.median(p)
 
    def test_05(self):
        for loc in ["abc", -0.1, 1.5, float('inf'), float('nan')]:
            with pytest.raises(Exception):
                assert rl.bernoulli.median(0.5, loc)

    def test_06(self):
        # Multiple Polars Series, and the median stays an integer column
        out = rl.bernoulli.median(pl.Series([0.25, 0.75]))
        assert out.dtype == pl.Int64
        assert out.to_list() == [rl.bernoulli.median(0.25), rl.bernoulli.median(0.75)]
        assert rl.bernoulli.median(0.75, pl.Series([0, 10])).to_list() == [
            rl.bernoulli.median(0.75, 0), rl.bernoulli.median(0.75, 10)
        ]
        assert rl.bernoulli.median(pl.Series([0.25, 0.75]), pl.Series([0, 10])).to_list() == [
            rl.bernoulli.median(0.25, 0), rl.bernoulli.median(0.75, 10)
        ]

        # A length-1 Series broadcasts like a scalar
        assert rl.bernoulli.median(pl.Series([0.25, 0.75]), pl.Series([10])).to_list() == [
            rl.bernoulli.median(0.25, 10), rl.bernoulli.median(0.75, 10)
        ]

        # The result is named after the first Series argument
        assert rl.bernoulli.median(pl.Series("p", [0.25, 0.75])).name == "p"
        assert rl.bernoulli.median(0.75, pl.Series("loc", [0, 10])).name == "loc"

        # A DataFrame column is just a Series
        df = pl.DataFrame({"p": [0.25, 0.75], "loc": [0, 10]})
        assert rl.bernoulli.median(df["p"], df["loc"]).to_list() == [
            rl.bernoulli.median(0.25, 0), rl.bernoulli.median(0.75, 10)
        ]

        # Input Violations
        assert rl.bernoulli.median(pl.Series([0.5, None])).to_list()[1] is None
        assert rl.bernoulli.median(pl.Series([0.5, 1.1])).to_list()[1] is None
        assert rl.bernoulli.median(pl.Series([0.5, -0.1])).to_list()[1] is None
        assert rl.bernoulli.median(pl.Series([0.5, float('nan')])).to_list()[1] is None
        assert rl.bernoulli.median(0.5, pl.Series([0, None])).to_list()[1] is None
        assert rl.bernoulli.median(0.5, pl.Series([0.0, 0.5])).to_list()[1] is None   # loc not integral

        # The scalar path stays strict where the Series path nulls
        with pytest.raises(Exception):
            rl.bernoulli.median(1.1)

        # Length of inputs mismatch
        with pytest.raises(ValueError, match="lengths don't match"):
            rl.bernoulli.median(pl.Series([0.25, 0.5, 0.75]), pl.Series([0, 1]))

    def test_07(self):
        data = {"p": [0.25, 0.75], "loc": [0, 10]}
        want = [rl.bernoulli.median(0.25, 0), rl.bernoulli.median(0.75, 10)]

        # Polars DataFrame
        out = pl.DataFrame(data).with_columns(result = expr.stats.bernoulli.median("p", "loc"))
        assert out.columns == ["p", "loc", "result"]
        assert out["result"].dtype == pl.Int64
        assert out["result"].to_list() == want

        # Polars LazyFrame
        assert (pl.LazyFrame(data)
            .select(result = expr.stats.bernoulli.median(pl.col("p"), pl.col("loc")))
            .collect())["result"].to_list() == want

        # `loc` defaults to 0
        assert (pl.LazyFrame({"p": [0.25, 0.75]})
            .select(result = expr.stats.bernoulli.median("p"))
            .collect())["result"].to_list() == [rl.bernoulli.median(0.25), rl.bernoulli.median(0.75)]

        # A bad row nulls that row rather than aborting the query
        assert (pl.LazyFrame({"p": [0.75, 1.5, None]})
            .select(result = expr.stats.bernoulli.median("p"))
            .collect())["result"].to_list() == [rl.bernoulli.median(0.75), None, None]

        # The expression and the eager Series path agree
        assert (pl.LazyFrame(data)
            .select(result = expr.stats.bernoulli.median("p", "loc"))
            .collect())["result"].to_list() == rl.bernoulli.median(
                pl.Series(data["p"]), pl.Series(data["loc"])).to_list()

        # The streaming engine agrees with the in-memory one
        lf = pl.LazyFrame({"p": [0.0, 0.25, 0.5, 0.75, 1.0]}).select(
            result = expr.stats.bernoulli.median("p"))
        assert lf.collect(engine="streaming")["result"].to_list() == \
               lf.collect(engine="in-memory")["result"].to_list()

# --------------------------------------------------------------------------- #
# ---- BERNOULLI.MEAN(p, loc)
# --------------------------------------------------------------------------- #
class TestBernoulliMean:
    def test_01(self):
        ps = np.array([0.3, 0.3])
        locs = np.array([0, 5])
        outs = np.array([rl.bernoulli.mean(p, loc) for (p, loc) in zip(ps, locs)])
        refs = sc.bernoulli.mean(ps, locs)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
 
    def test_02(self):
        ps = np.random.RandomState(303).uniform(0.000001, 0.999999, 1000)
        locs = np.random.RandomState(404).randint(-1000, 1000, 1000)
        outs = np.array([rl.bernoulli.mean(p, loc) for (p, loc) in zip(ps, locs)])
        refs = sc.bernoulli.mean(ps, locs)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
 
    def test_03(self):
        ps = np.array([0, 1, 0.0001, 0.9999, 0.5, 0.1234])
        locs = np.random.RandomState(404).randint(-1000, 1000, 100)
        outs = np.array([])
        refs = np.array([])
        for p in ps:
            for loc in locs:
                outs = np.append(outs, rl.bernoulli.mean(p, loc))
                refs = np.append(refs, sc.bernoulli.mean(p, loc))
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
 
    def test_04(self):
        for p in [-0.1, 1.1, float('inf'), float('nan')]:
            with pytest.raises(Exception):
                assert rl.bernoulli.mean(p)
 
    def test_05(self):
        for loc in ["abc", -0.1, 1.5, float('inf'), float('nan')]:
            with pytest.raises(Exception):
                assert rl.bernoulli.mean(0.5, loc)

    def test_06(self):
        # Multiple Polars Series
        out = rl.bernoulli.mean(pl.Series([0.1, 0.7]))
        assert out.dtype == pl.Float64
        assert out.to_list() == [rl.bernoulli.mean(0.1), rl.bernoulli.mean(0.7)]
        assert rl.bernoulli.mean(0.7, pl.Series([0, 2])).to_list() == [
            rl.bernoulli.mean(0.7, 0), rl.bernoulli.mean(0.7, 2)
        ]
        assert rl.bernoulli.mean(pl.Series([0.1, 0.7]), pl.Series([0, 2])).to_list() == [
            rl.bernoulli.mean(0.1, 0), rl.bernoulli.mean(0.7, 2)
        ]

        # A length-1 Series broadcasts like a scalar
        assert rl.bernoulli.mean(pl.Series([0.1, 0.7]), pl.Series([2])).to_list() == [
            rl.bernoulli.mean(0.1, 2), rl.bernoulli.mean(0.7, 2)
        ]

        # The result is named after the first Series argument
        assert rl.bernoulli.mean(pl.Series("p", [0.1, 0.7])).name == "p"
        assert rl.bernoulli.mean(0.7, pl.Series("loc", [0, 2])).name == "loc"

        # A DataFrame column is just a Series
        df = pl.DataFrame({"p": [0.1, 0.7], "loc": [0, 2]})
        assert rl.bernoulli.mean(df["p"], df["loc"]).to_list() == [
            rl.bernoulli.mean(0.1, 0), rl.bernoulli.mean(0.7, 2)
        ]

        # Input Violations
        assert rl.bernoulli.mean(pl.Series([0.5, None])).to_list()[1] is None
        assert rl.bernoulli.mean(pl.Series([0.5, 1.1])).to_list()[1] is None
        assert rl.bernoulli.mean(pl.Series([0.5, -0.1])).to_list()[1] is None
        assert rl.bernoulli.mean(pl.Series([0.5, float('inf')])).to_list()[1] is None
        assert rl.bernoulli.mean(0.5, pl.Series([0, None])).to_list()[1] is None
        assert rl.bernoulli.mean(0.5, pl.Series([0.0, 0.5])).to_list()[1] is None   # loc not integral

        # The scalar path stays strict where the Series path nulls
        with pytest.raises(Exception):
            rl.bernoulli.mean(1.1)

        # Length of inputs mismatch
        with pytest.raises(ValueError, match="lengths don't match"):
            rl.bernoulli.mean(pl.Series([0.25, 0.5, 0.75]), pl.Series([0, 1]))

    def test_07(self):
        data = {"p": [0.1, 0.7], "loc": [0, 2]}
        want = [rl.bernoulli.mean(0.1, 0), rl.bernoulli.mean(0.7, 2)]

        # Polars DataFrame
        out = pl.DataFrame(data).with_columns(result = expr.stats.bernoulli.mean("p", "loc"))
        assert out.columns == ["p", "loc", "result"]
        assert out["result"].dtype == pl.Float64
        assert out["result"].to_list() == want

        # Polars LazyFrame
        assert (pl.LazyFrame(data)
            .select(result = expr.stats.bernoulli.mean(pl.col("p"), pl.col("loc")))
            .collect())["result"].to_list() == want

        # `loc` defaults to 0
        assert (pl.LazyFrame({"p": [0.1, 0.7]})
            .select(result = expr.stats.bernoulli.mean("p"))
            .collect())["result"].to_list() == [rl.bernoulli.mean(0.1), rl.bernoulli.mean(0.7)]

        # A bad row nulls that row rather than aborting the query
        assert (pl.LazyFrame({"p": [0.7, 1.5, None]})
            .select(result = expr.stats.bernoulli.mean("p"))
            .collect())["result"].to_list() == [rl.bernoulli.mean(0.7), None, None]

        # The expression and the eager Series path agree
        assert (pl.LazyFrame(data)
            .select(result = expr.stats.bernoulli.mean("p", "loc"))
            .collect())["result"].to_list() == rl.bernoulli.mean(
                pl.Series(data["p"]), pl.Series(data["loc"])).to_list()

        # The streaming engine agrees with the in-memory one
        lf = pl.LazyFrame({"p": [0.0, 0.25, 0.5, 0.75, 1.0]}).select(
            result = expr.stats.bernoulli.mean("p"))
        assert lf.collect(engine="streaming")["result"].to_list() == \
               lf.collect(engine="in-memory")["result"].to_list()

# --------------------------------------------------------------------------- #
# ---- BERNOULLI.VAR(p, loc)
# --------------------------------------------------------------------------- #
class TestBernoulliVar:
    def test_01(self):
        ps = np.array([0.3, 0.3])
        locs = np.array([0, 5])
        outs = np.array([rl.bernoulli.var(p, loc) for (p, loc) in zip(ps, locs)])
        refs = sc.bernoulli.var(ps, locs)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
 
    def test_02(self):
        ps = np.random.RandomState(404).uniform(0.000001, 0.999999, 1000)
        locs = np.random.RandomState(505).randint(-1000, 1000, 1000)
        outs = np.array([rl.bernoulli.var(p, loc) for (p, loc) in zip(ps, locs)])
        refs = sc.bernoulli.var(ps, locs)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
 
    def test_03(self):
        ps = np.array([0, 1, 0.0001, 0.9999, 0.5, 0.1234])
        locs = np.random.RandomState(404).randint(-1000, 1000, 100)
        outs = np.array([])
        refs = np.array([])
        for p in ps:
            for loc in locs:
                outs = np.append(outs, rl.bernoulli.var(p, loc))
                refs = np.append(refs, sc.bernoulli.var(p, loc))
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
 
    def test_04(self):
        for p in [-0.1, 1.1, float('inf'), float('nan')]:
            with pytest.raises(Exception):
                assert rl.bernoulli.var(p)
 
    def test_05(self):
        for loc in ["abc", -0.1, 1.5, float('inf'), float('nan')]:
            with pytest.raises(Exception):
                assert rl.bernoulli.var(0.5, loc)

    def test_06(self):
        # Multiple Polars Series
        out = rl.bernoulli.var(pl.Series([0.5, 0.8]))
        assert out.dtype == pl.Float64
        assert out.to_list() == [rl.bernoulli.var(0.5), rl.bernoulli.var(0.8)]
        assert rl.bernoulli.var(pl.Series([0.5, 0.8]), pl.Series([0, 3])).to_list() == [
            rl.bernoulli.var(0.5, 0), rl.bernoulli.var(0.8, 3)
        ]

        # `loc` shifts the support, it does not change the spread
        assert rl.bernoulli.var(0.8, pl.Series([0, 3, -7])).to_list() == [rl.bernoulli.var(0.8)] * 3

        # A length-1 Series broadcasts like a scalar
        assert rl.bernoulli.var(pl.Series([0.5, 0.8]), pl.Series([3])).to_list() == [
            rl.bernoulli.var(0.5, 3), rl.bernoulli.var(0.8, 3)
        ]

        # The result is named after the first Series argument
        assert rl.bernoulli.var(pl.Series("p", [0.5, 0.8])).name == "p"
        assert rl.bernoulli.var(0.8, pl.Series("loc", [0, 3])).name == "loc"

        # A DataFrame column is just a Series
        df = pl.DataFrame({"p": [0.5, 0.8], "loc": [0, 3]})
        assert rl.bernoulli.var(df["p"], df["loc"]).to_list() == [
            rl.bernoulli.var(0.5, 0), rl.bernoulli.var(0.8, 3)
        ]

        # Input Violations
        assert rl.bernoulli.var(pl.Series([0.5, None])).to_list()[1] is None
        assert rl.bernoulli.var(pl.Series([0.5, 1.1])).to_list()[1] is None
        assert rl.bernoulli.var(pl.Series([0.5, float('nan')])).to_list()[1] is None
        assert rl.bernoulli.var(0.5, pl.Series([0, None])).to_list()[1] is None
        assert rl.bernoulli.var(0.5, pl.Series([0.0, 0.5])).to_list()[1] is None   # loc not integral

        # The scalar path stays strict where the Series path nulls
        with pytest.raises(Exception):
            rl.bernoulli.var(1.1)

        # Length of inputs mismatch
        with pytest.raises(ValueError, match="lengths don't match"):
            rl.bernoulli.var(pl.Series([0.25, 0.5, 0.75]), pl.Series([0, 1]))

    def test_07(self):
        data = {"p": [0.5, 0.8], "loc": [0, 3]}
        want = [rl.bernoulli.var(0.5, 0), rl.bernoulli.var(0.8, 3)]

        # Polars DataFrame
        out = pl.DataFrame(data).with_columns(result = expr.stats.bernoulli.var("p", "loc"))
        assert out.columns == ["p", "loc", "result"]
        assert out["result"].dtype == pl.Float64
        assert out["result"].to_list() == want

        # Polars LazyFrame
        assert (pl.LazyFrame(data)
            .select(result = expr.stats.bernoulli.var(pl.col("p"), pl.col("loc")))
            .collect())["result"].to_list() == want

        # `loc` defaults to 0
        assert (pl.LazyFrame({"p": [0.5, 0.8]})
            .select(result = expr.stats.bernoulli.var("p"))
            .collect())["result"].to_list() == [rl.bernoulli.var(0.5), rl.bernoulli.var(0.8)]

        # `loc` leaves the variance untouched here too
        assert (pl.LazyFrame({"loc": [0, 3, -7]})
            .select(result = expr.stats.bernoulli.var(0.8, "loc"))
            .collect())["result"].to_list() == [rl.bernoulli.var(0.8)] * 3

        # A bad row nulls that row rather than aborting the query
        assert (pl.LazyFrame({"p": [0.8, 1.5, None]})
            .select(result = expr.stats.bernoulli.var("p"))
            .collect())["result"].to_list() == [rl.bernoulli.var(0.8), None, None]

        # The expression and the eager Series path agree
        assert (pl.LazyFrame(data)
            .select(result = expr.stats.bernoulli.var("p", "loc"))
            .collect())["result"].to_list() == rl.bernoulli.var(
                pl.Series(data["p"]), pl.Series(data["loc"])).to_list()

        # The streaming engine agrees with the in-memory one
        lf = pl.LazyFrame({"p": [0.0, 0.25, 0.5, 0.75, 1.0]}).select(
            result = expr.stats.bernoulli.var("p"))
        assert lf.collect(engine="streaming")["result"].to_list() == \
               lf.collect(engine="in-memory")["result"].to_list()

# --------------------------------------------------------------------------- #
# ---- BERNOULLI.STD(p, loc)
# --------------------------------------------------------------------------- #
class TestBernoulliStd:
    def test_01(self):
        ps = np.array([0.3, 0.3])
        locs = np.array([0, 5])
        outs = np.array([rl.bernoulli.std(p, loc) for (p, loc) in zip(ps, locs)])
        refs = sc.bernoulli.std(ps, locs)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
 
    def test_02(self):
        ps = np.random.RandomState(606).uniform(0.000001, 0.999999, 1000)
        locs = np.random.RandomState(707).randint(-1000, 1000, 1000)
        outs = np.array([rl.bernoulli.std(p, loc) for (p, loc) in zip(ps, locs)])
        refs = sc.bernoulli.std(ps, locs)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
 
    def test_03(self):
        ps = np.array([0, 1, 0.0001, 0.9999, 0.5, 0.1234])
        locs = np.random.RandomState(404).randint(-1000, 1000, 100)
        outs = np.array([])
        refs = np.array([])
        for p in ps:
            for loc in locs:
                outs = np.append(outs, rl.bernoulli.std(p, loc))
                refs = np.append(refs, sc.bernoulli.std(p, loc))
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
 
    def test_04(self):
        for p in [-0.1, 1.1, float('inf'), float('nan')]:
            with pytest.raises(Exception):
                assert rl.bernoulli.std(p)
 
    def test_05(self):
        for loc in ["abc", -0.1, 1.5, float('inf'), float('nan')]:
            with pytest.raises(Exception):
                assert rl.bernoulli.std(0.5, loc)

    def test_06(self):
        # Multiple Polars Series
        out = rl.bernoulli.std(pl.Series([0.5, 0.75]))
        assert out.dtype == pl.Float64
        assert out.to_list() == [rl.bernoulli.std(0.5), rl.bernoulli.std(0.75)]
        assert rl.bernoulli.std(pl.Series([0.5, 0.75]), pl.Series([0, 3])).to_list() == [
            rl.bernoulli.std(0.5, 0), rl.bernoulli.std(0.75, 3)
        ]

        # `loc` shifts the support, it does not change the spread
        assert rl.bernoulli.std(0.75, pl.Series([0, 3, -7])).to_list() == [rl.bernoulli.std(0.75)] * 3

        # `std` is the square root of `var`, row by row
        ps = pl.Series([0.1, 0.5, 0.9])
        assert rl.bernoulli.std(ps).to_list() == [v ** 0.5 for v in rl.bernoulli.var(ps).to_list()]

        # The result is named after the first Series argument
        assert rl.bernoulli.std(pl.Series("p", [0.5, 0.75])).name == "p"
        assert rl.bernoulli.std(0.75, pl.Series("loc", [0, 3])).name == "loc"

        # A DataFrame column is just a Series
        df = pl.DataFrame({"p": [0.5, 0.75], "loc": [0, 3]})
        assert rl.bernoulli.std(df["p"], df["loc"]).to_list() == [
            rl.bernoulli.std(0.5, 0), rl.bernoulli.std(0.75, 3)
        ]

        # Input Violations
        assert rl.bernoulli.std(pl.Series([0.5, None])).to_list()[1] is None
        assert rl.bernoulli.std(pl.Series([0.5, 1.1])).to_list()[1] is None
        assert rl.bernoulli.std(pl.Series([0.5, float('nan')])).to_list()[1] is None
        assert rl.bernoulli.std(0.5, pl.Series([0, None])).to_list()[1] is None
        assert rl.bernoulli.std(0.5, pl.Series([0.0, 0.5])).to_list()[1] is None   # loc not integral

        # The scalar path stays strict where the Series path nulls
        with pytest.raises(Exception):
            rl.bernoulli.std(1.1)

        # Length of inputs mismatch
        with pytest.raises(ValueError, match="lengths don't match"):
            rl.bernoulli.std(pl.Series([0.25, 0.5, 0.75]), pl.Series([0, 1]))

    def test_07(self):
        data = {"p": [0.5, 0.75], "loc": [0, 3]}
        want = [rl.bernoulli.std(0.5, 0), rl.bernoulli.std(0.75, 3)]

        # Polars DataFrame
        out = pl.DataFrame(data).with_columns(result = expr.stats.bernoulli.std("p", "loc"))
        assert out.columns == ["p", "loc", "result"]
        assert out["result"].dtype == pl.Float64
        assert out["result"].to_list() == want

        # Polars LazyFrame
        assert (pl.LazyFrame(data)
            .select(result = expr.stats.bernoulli.std(pl.col("p"), pl.col("loc")))
            .collect())["result"].to_list() == want

        # `loc` defaults to 0, and still leaves the spread untouched
        assert (pl.LazyFrame({"p": [0.5, 0.75]})
            .select(result = expr.stats.bernoulli.std("p"))
            .collect())["result"].to_list() == [rl.bernoulli.std(0.5), rl.bernoulli.std(0.75)]
        assert (pl.LazyFrame({"loc": [0, 3, -7]})
            .select(result = expr.stats.bernoulli.std(0.75, "loc"))
            .collect())["result"].to_list() == [rl.bernoulli.std(0.75)] * 3

        # `std` is the square root of `var` inside one query too
        out = (pl.LazyFrame({"p": [0.1, 0.5, 0.9]}).select(
            var = expr.stats.bernoulli.var("p"),
            std = expr.stats.bernoulli.std("p"),
        ).collect())
        assert out["std"].to_list() == [v ** 0.5 for v in out["var"].to_list()]

        # A bad row nulls that row rather than aborting the query
        assert (pl.LazyFrame({"p": [0.75, 1.5, None]})
            .select(result = expr.stats.bernoulli.std("p"))
            .collect())["result"].to_list() == [rl.bernoulli.std(0.75), None, None]

        # The streaming engine agrees with the in-memory one
        lf = pl.LazyFrame({"p": [0.0, 0.25, 0.5, 0.75, 1.0]}).select(
            result = expr.stats.bernoulli.std("p"))
        assert lf.collect(engine="streaming")["result"].to_list() == \
               lf.collect(engine="in-memory")["result"].to_list()

# --------------------------------------------------------------------------- #
# ---- BERNOULLI.INTERVAL(confidence, p, loc)
# --------------------------------------------------------------------------- #
class TestBernoulliInterval:
    def test_01(self):
        confs = np.array([0.95, 0.95])
        ps = np.array([0.3, 0.3])
        locs = np.array([0, 5])
        assert all(
            rl.bernoulli.interval(conf, p, loc) == sc.bernoulli.interval(conf, p, loc)
            for (conf, p, loc) in zip(confs, ps, locs)
        )
 
    def test_02(self):
        confs = np.random.RandomState(808).uniform(0.00001, 0.99999, 1000)
        ps = np.random.RandomState(909).uniform(0.00001, 0.99999, 1000)
        locs = np.random.RandomState(404).randint(-1000, 1000, 1000)
        assert all(
            rl.bernoulli.interval(conf, p, loc) == sc.bernoulli.interval(conf, p, loc)
            for (conf, p, loc) in zip(confs, ps, locs)
        )
 
    def test_03(self):
        confs = np.array([0.80, 0.90, 0.95, 0.99])
        ps = np.array([0.0001, 0.5, 0.9999])
        locs = np.random.RandomState(404).randint(-1000, 1000, 100)
        assert all(
            rl.bernoulli.interval(conf, p, loc) == sc.bernoulli.interval(conf, p, loc)
            for conf in confs
            for p in ps
            for loc in locs
        )
 
    def test_04(self):
        for conf in [-0.1, 1.1, float('inf'), float('nan')]:
            with pytest.raises(Exception):
                assert rl.bernoulli.interval(conf, 0.5)
 
    def test_05(self):
        for p in [-0.1, 1.1, float('inf'), float('nan')]:
            with pytest.raises(Exception):
                assert rl.bernoulli.interval(0.95, p)
 
    def test_06(self):
        for loc in ["abc", -0.1, 1.5, float('inf'), float('nan')]:
            with pytest.raises(Exception):
                assert rl.bernoulli.interval(0.95, 0.5, loc)

    def test_07(self):
        # All-scalar still returns a plain tuple of two ints
        assert rl.bernoulli.interval(0.95, 0.1) == (0, 1)

        # A Series argument turns it into a tuple of two Series
        lower, upper = rl.bernoulli.interval(0.95, pl.Series([0.1, 0.75]))
        assert isinstance(lower, pl.Series) and isinstance(upper, pl.Series)
        assert lower.dtype == pl.Int64 and upper.dtype == pl.Int64
        assert (lower[0], upper[0]) == rl.bernoulli.interval(0.95, 0.1)
        assert (lower[1], upper[1]) == rl.bernoulli.interval(0.95, 0.75)

        # Every argument broadcasts, `loc` included
        lower, upper = rl.bernoulli.interval(pl.Series([0.95, 0.80]), 0.5, pl.Series([0, 5]))
        assert (lower.to_list(), upper.to_list()) == (
            [rl.bernoulli.interval(0.95, 0.5, 0)[0], rl.bernoulli.interval(0.80, 0.5, 5)[0]],
            [rl.bernoulli.interval(0.95, 0.5, 0)[1], rl.bernoulli.interval(0.80, 0.5, 5)[1]],
        )

        # A length-1 Series broadcasts like a scalar
        lower, upper = rl.bernoulli.interval(pl.Series([0.95]), pl.Series([0.1, 0.75]))
        assert lower.len() == 2 and upper.len() == 2

        # Both halves carry the broadcast name
        lower, upper = rl.bernoulli.interval(0.95, pl.Series("p", [0.1, 0.75]))
        assert lower.name == "p" and upper.name == "p"

        # A DataFrame column is just a Series
        df = pl.DataFrame({"c": [0.95, 0.80], "p": [0.1, 0.5], "loc": [0, 5]})
        lower, upper = rl.bernoulli.interval(df["c"], df["p"], df["loc"])
        assert list(zip(lower.to_list(), upper.to_list())) == [
            rl.bernoulli.interval(0.95, 0.1, 0), rl.bernoulli.interval(0.80, 0.5, 5)
        ]

        # A null or a domain violation nulls both halves of that row
        for args in [
            (pl.Series([0.95, 1.5]), 0.1),
            (pl.Series([0.95, None]), 0.1),
            (0.95, pl.Series([0.1, 1.1])),
            (0.95, pl.Series([0.1, None])),
            (0.95, 0.1, pl.Series([0, None])),
            (0.95, 0.1, pl.Series([0.0, 0.5])),
        ]:
            lower, upper = rl.bernoulli.interval(*args)
            assert lower.to_list()[1] is None and upper.to_list()[1] is None

        # The bounds are `ppf(alpha / 2)` and `isf(alpha / 2)`
        cs = [0.80, 0.90, 0.95, 0.99]
        lower, upper = rl.bernoulli.interval(pl.Series(cs), 0.3)
        assert lower.to_list() == rl.bernoulli.ppf(pl.Series([(1 - c) / 2 for c in cs]), 0.3).to_list()
        assert upper.to_list() == rl.bernoulli.isf(pl.Series([(1 - c) / 2 for c in cs]), 0.3).to_list()

        # The scalar path stays strict where the Series path nulls
        with pytest.raises(Exception):
            rl.bernoulli.interval(1.5, 0.1)

        # Length of inputs mismatch
        with pytest.raises(ValueError, match="lengths don't match"):
            rl.bernoulli.interval(0.95, pl.Series([0.1, 0.2, 0.3]), pl.Series([0, 1]))

    def test_08(self):
        data = {"c": [0.95, 0.80], "p": [0.1, 0.5], "loc": [0, 5]}
        lo_want = [rl.bernoulli.interval(0.95, 0.1, 0)[0], rl.bernoulli.interval(0.80, 0.5, 5)[0]]
        hi_want = [rl.bernoulli.interval(0.95, 0.1, 0)[1], rl.bernoulli.interval(0.80, 0.5, 5)[1]]

        # The expression is one struct column with `lower` / `upper`
        out = (pl.LazyFrame(data)
            .select(ci = expr.stats.bernoulli.interval("c", "p", "loc"))
            .collect())
        assert out["ci"].dtype == pl.Struct({"lower": pl.Int64, "upper": pl.Int64})
        assert out["ci"].struct.field("lower").to_list() == lo_want
        assert out["ci"].struct.field("upper").to_list() == hi_want

        # `unnest` gives two plain columns on a DataFrame
        out = (pl.DataFrame(data)
            .with_columns(ci = expr.stats.bernoulli.interval("c", "p", "loc"))
            .unnest("ci"))
        assert out.columns == ["c", "p", "loc", "lower", "upper"]
        assert out["lower"].to_list() == lo_want and out["upper"].to_list() == hi_want

        # Either bound can be taken on its own
        assert (pl.LazyFrame(data)
            .select(lo = expr.stats.bernoulli.interval("c", "p", "loc").struct.field("lower"))
            .collect())["lo"].to_list() == lo_want

        # Literals broadcast against columns, and `loc` defaults to 0
        assert (pl.LazyFrame({"p": [0.1, 0.75]})
            .select(ci = expr.stats.bernoulli.interval(0.95, "p"))
            .collect())["ci"].to_list() == [
                {"lower": rl.bernoulli.interval(0.95, 0.1)[0], "upper": rl.bernoulli.interval(0.95, 0.1)[1]},
                {"lower": rl.bernoulli.interval(0.95, 0.75)[0], "upper": rl.bernoulli.interval(0.95, 0.75)[1]},
            ]

        # A bad confidence nulls both fields of that row
        out = (pl.LazyFrame({"c": [0.95, 1.5, None]})
            .select(ci = expr.stats.bernoulli.interval("c", 0.1))
            .collect())
        assert out["ci"].struct.field("lower").to_list() == [rl.bernoulli.interval(0.95, 0.1)[0], None, None]
        assert out["ci"].struct.field("upper").to_list() == [rl.bernoulli.interval(0.95, 0.1)[1], None, None]

        # The expression and the eager Series path agree
        lower, upper = rl.bernoulli.interval(pl.Series(data["c"]), pl.Series(data["p"]), pl.Series(data["loc"]))
        assert lower.to_list() == lo_want and upper.to_list() == hi_want

        # The streaming engine agrees with the in-memory one
        lf = (pl.LazyFrame({"c": [0.80, 0.90, 0.95, 0.99]})
            .select(ci = expr.stats.bernoulli.interval("c", 0.3)))
        assert lf.collect(engine="streaming")["ci"].to_list() == \
               lf.collect(engine="in-memory")["ci"].to_list()
