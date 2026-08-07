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
class TestBinomExamples:
    def test_rvs(self):
        assert rl.binom.rvs(20, 0.1, 0, 3, 123).to_list() == [1, 2, 1]
        assert rl.binom.rvs(20, 0, 0, 1).to_list() == [0]
        assert rl.binom.rvs(500, 0.5, 0, 3, 123).to_list() == [253, 259, 245]

    def test_pmf(self):
        assert rl.binom.pmf(3, 20, 0.1) == 0.1901198713761989
        assert rl.binom.pmf(0, 20, 0) == 1.0
        assert rl.binom.pmf(300, 500, 0.5) == 1.544255011223464e-06
 
    def test_cdf(self):
        assert rl.binom.cdf(3, 20, 0.1) == 0.8670466765656649
        assert rl.binom.cdf(0, 20, 0) == 1.0
        assert rl.binom.cdf(300, 500, 0.5) == 0.9999970742217401
 
    def test_sf(self):
        assert rl.binom.sf(3, 20, 0.1) == 0.1329533234343351
        assert rl.binom.sf(0, 20, 0) == 0.0
        assert rl.binom.sf(300, 500, 0.5) == 2.9257782599031375e-06
 
    def test_ppf(self):
        assert rl.binom.ppf(0.86704667656566, 20, 0.1) == 3
        assert rl.binom.ppf(0.75, 20, 0.75) == 16
        assert rl.binom.ppf(0.8125, 5, 0.5) == 3

    def test_isf(self):
        assert rl.binom.isf(0.25, 20, 0.75) == 16
        assert rl.binom.isf(0.1875, 5, 0.5) == 3
        assert rl.binom.isf(0.132953323434335, 20, 0.1) == 4
 
    def test_median(self):
        assert rl.binom.median(20, 0.5) == 10
        assert rl.binom.median(20, 0.75) == 15
        assert rl.binom.median(20, 0.725) == 15
 
    def test_mean(self):
        assert rl.binom.mean(20, 0.5) == 10.0
        assert rl.binom.mean(20, 0.75) == 15.0
        assert rl.binom.mean(20, 0.75, 3) == 18.0
 
    def test_var(self):
        assert rl.binom.var(20, 0.5) == 5.0
        assert rl.binom.var(20, 0.75) == 3.75
        assert rl.binom.var(20, 0.75, 3) == 3.75
 
    def test_std(self):
        assert rl.binom.std(100, 0.5) == 5.0
        assert rl.binom.std(100, 0.75) == 4.330127018922194
        assert rl.binom.std(100, 0.75, 3) == 4.330127018922194
 
    def test_interval(self):
        assert rl.binom.interval(0.95, 20, 0.1) == (0, 5)
        assert rl.binom.interval(0.90, 20, 0.75) == (12, 18)
        assert rl.binom.interval(0.80, 5, 0.5) == (1, 4)

# --------------------------------------------------------------------------- #
# ---- POLARS CONFIGURATION
# --------------------------------------------------------------------------- #
class TestBinomPolarsContract:
    def test_01(self):
        lf = pl.LazyFrame({"k": [1, 2, 3], "n": [20, 20, 20], "p": [0.1, 0.2, 0.3]})
        out = lf.with_columns(
            pmf      = expr.stats.binom.pmf("k", "n", "p"),
            cdf      = expr.stats.binom.cdf("k", "n", "p"),
            sf       = expr.stats.binom.sf("k", "n", "p"),
            ppf      = expr.stats.binom.ppf(pl.lit(0.5), "n", "p"),
            isf      = expr.stats.binom.isf(pl.lit(0.5), "n", "p"),
            median   = expr.stats.binom.median("n", "p"),
            mean     = expr.stats.binom.mean("n", "p"),
            var      = expr.stats.binom.var("n", "p"),
            std      = expr.stats.binom.std("n", "p"),
            rvs      = expr.stats.binom.rvs("n", "p", random_state=1),
            interval = expr.stats.binom.interval(pl.lit(0.95), "n", "p"),
        ).collect()
        assert out.height == 3
        assert out["interval"].dtype == pl.Struct({"lower": pl.Int64, "upper": pl.Int64})
        for name in ["ppf", "isf", "median", "rvs"]:
            assert out[name].dtype == pl.Int64
        for name in ["pmf", "cdf", "sf", "mean", "var", "std"]:
            assert out[name].dtype == pl.Float64

#-----------------------------------------------------------------------------#
# ---- BINOM.RVS(n, p, loc, size, random_state)
#-----------------------------------------------------------------------------#
class TestBinomRVS:
    def test_01(self):
        params = [
            (20,  0.1, 0,  3,      123),
            (50,  0.3, 0,  5,      999),
            (10,  0.5, 5,  100,    42),
            (100, 0.2, 0,  5000,   123),
            (100, 0.2, 10, 5000,   123),
            (20,  0.1, 0,  2000,   123),
            (200, 0.3, 0,  2000,   123),
            (20,  0.0, 0,  10,     123),
            (20,  1.0, 0,  10,     123),
            (0,   0.5, 0,  10,     123),
        ]
        for nt, p, loc, size, seed in params:
            out = rl.binom.rvs(nt, p, loc, size, seed).to_numpy()
            assert len(out) == size
            assert all(isinstance(x, np.integer) for x in out)
            assert np.all((out >= loc) & (out <= loc + nt))
            if p == 0.0 or nt == 0:
                assert np.array_equal(out, np.full(size, loc))
            if p == 1.0:
                assert np.array_equal(out, np.full(size, loc + nt))
 
    def test_02(self):
        rng      = np.random.RandomState(11)
        n_trials = rng.randint(5, 300, 10)
        ps       = rng.uniform(0.05, 0.95, 10)
        locs     = rng.randint(-100, 100, 10)
        seeds    = rng.randint(0, 1_000_000, 10)
        n = 100000
 
        for nt, p, loc, seed in zip(n_trials, ps, locs, seeds):
            out1 = rl.binom.rvs(int(nt), p, int(loc), 50, int(seed)).to_numpy()
            out2 = rl.binom.rvs(int(nt), p, int(loc), 50, int(seed)).to_numpy()
            assert np.array_equal(out1, out2)
 
        for nt, p, loc, seed in zip(n_trials, ps, locs, seeds):
            samples = rl.binom.rvs(int(nt), p, int(loc), n, int(seed)).to_numpy()
            q       = 1.0 - p
            var     = nt * p * q
            mu4     = nt * p * q * (1 + (3 * nt - 6) * p * q)
            se_mean = np.sqrt(var / n)
            se_var  = np.sqrt(max(mu4 - var ** 2, 0.0) / n)
            assert abs(samples.mean() - (loc + nt * p)) < 6 * se_mean
            assert abs(samples.var() - var) < 6 * se_var
 
    def test_03(self):
        params = [
            (1000,  1e-12,     0,       1000,   123),
            (1000,  1 - 1e-12, 0,       1000,   123),
            (10**6, 0.5,       0,       1000,   123),
            (10,    0.5,       10**9,   1000,   123),
            (10,    0.0,       10**9,   100,    123),
            (10,    1.0,       10**9,   100,    123),
            (50,    0.3,       0,       500000, 123),
        ]
        for nt, p, loc, size, seed in params:
            out = rl.binom.rvs(nt, p, loc, size, seed).to_numpy()
            assert len(out) == size
            assert np.all((out >= loc) & (out <= loc + nt))
            if p == 0.0:
                assert np.array_equal(out, np.full(size, loc))
            if p == 1.0:
                assert np.array_equal(out, np.full(size, loc + nt))
 
    def test_04(self):
        for p in [-0.1, -1.0, 1.1, 2.0, float('inf'), float('-inf'), float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.binom.rvs(10, p, 0, 5)
 
    def test_05(self):
        for n in [-1, "abc"]:
            with pytest.raises(Exception):
                rl.binom.rvs(n, 0.5, 0, 5)
 
    def test_06(self):
        for loc in ["abc"]:
            with pytest.raises(Exception):
                rl.binom.rvs(10, 0.5, loc, 5)
 
    def test_07(self):
        for size in [0, -1, -5, "abc"]:
            with pytest.raises(Exception):
                rl.binom.rvs(10, 0.5, 0, size)
 
    def test_08(self):
        for random_state in ["abc", -1, 1.5]:
            with pytest.raises(Exception):
                rl.binom.rvs(10, 0.5, 0, 5, random_state)

    def test_09(self):
        # The eager function is unchanged: scalar parameters, `size` draws
        assert rl.binom.rvs(20, 0.1, 0, 3, 123).to_list() == [1, 2, 1]
        with pytest.raises(Exception):
            rl.binom.rvs(pl.Series([20, 50]), 0.1)

        # The expression draws once per row, so the frame supplies the size
        out = (pl.LazyFrame({"n": [20] * 7})
            .select(d = expr.stats.binom.rvs("n", 0.1, random_state=123))
            .collect())
        assert out.height == 7
        assert out["d"].dtype == pl.Int64
        assert all(0 <= v <= 20 for v in out["d"].to_list())

        # Same seed, same values
        again = (pl.LazyFrame({"n": [20] * 7})
            .select(d = expr.stats.binom.rvs("n", 0.1, random_state=123))
            .collect())
        assert again["d"].to_list() == out["d"].to_list()

        # Documented divergence: the expression is keyed by row index and the eager
        # form walks a sequential stream, so the same seed gives different values
        assert (pl.LazyFrame({"n": [20] * 200})
            .select(d = expr.stats.binom.rvs("n", 0.1, random_state=123))
            .collect())["d"].to_list() != rl.binom.rvs(20, 0.1, 0, 200, 123).to_list()

    def test_10(self):
        # Engine invariance - the reason the draw is keyed by row index
        lf = pl.LazyFrame({"n": [20] * 100_000})
        e = expr.stats.binom.rvs("n", 0.1, random_state=123)
        a = lf.select(d = e).collect(engine="in-memory")["d"].to_list()
        b = lf.select(d = e).collect(engine="streaming")["d"].to_list()
        assert a == b

        # A per-call stream would emit 16 identical 62 500-row morsels
        assert a[:62_500] != a[62_500:125_000]

        # Slicing is stable
        assert lf.select(d = e).head(3).collect()["d"].to_list() == a[:3]

        # A row's draw travels with the row: reversing the frame permutes the
        # results, it does not redraw them
        df = pl.DataFrame({"n": [20] * 50}).with_row_index("i")
        f = df.with_columns(d = expr.stats.binom.rvs("n", 0.1, random_state=7, index="i"))
        g = df.reverse().with_columns(d = expr.stats.binom.rvs("n", 0.1, random_state=7, index="i"))
        assert g.sort("i")["d"].to_list() == f["d"].to_list()

    def test_11(self):
        # Per-row parameters, including `loc`
        out = (pl.LazyFrame({"n": [5, 500], "p": [0.5, 0.5], "loc": [0, 100]})
            .select(d = expr.stats.binom.rvs("n", "p", "loc", random_state=99))
            .collect())["d"].to_list()
        assert 0 <= out[0] <= 5
        assert 100 <= out[1] <= 600

        # Nulls and domain violations null the row
        out = (pl.LazyFrame({"n": [20, None, 20], "p": [0.1, 0.1, 1.5]})
            .select(d = expr.stats.binom.rvs("n", "p", random_state=1))
            .collect())["d"].to_list()
        assert out[0] is not None
        assert out[1] is None
        assert out[2] is None

        # All-literal parameters still produce one draw per row, because the default
        # index supplies the length
        assert (pl.LazyFrame({"anything": [0] * 4})
            .select(d = expr.stats.binom.rvs(20, 0.1, random_state=1))
            .collect()).height == 4

        # Distributional sanity, mirroring test_02
        n_draws = 100_000
        vals = (pl.LazyFrame({"n": [20] * n_draws})
            .select(d = expr.stats.binom.rvs("n", 0.25, random_state=2024))
            .collect())["d"]
        se = (20 * 0.25 * 0.75 / n_draws) ** 0.5
        assert abs(vals.mean() - 5.0) < 6 * se

    def test_12(self):
        # Documented caveat: `pl.int_range(pl.len())` restarts at 0 inside each group,
        # so a fixed seed repeats the same draws in every group
        df = pl.DataFrame({"g": ["a"] * 50 + ["b"] * 50, "n": [20] * 100})
        d = df.with_columns(
            d = expr.stats.binom.rvs("n", 0.5, random_state=5).over("g"))["d"].to_list()
        assert d[:50] == d[50:]

        d = (df.group_by("g", maintain_order=True)
            .agg(expr.stats.binom.rvs("n", 0.5, random_state=5)))["n"].to_list()
        assert d[0] == d[1]

        # ... and it is not a property of the seed: an unseeded expression draws one
        # base seed per call, and the call is flat, so the groups still coincide
        d = df.with_columns(
            d = expr.stats.binom.rvs("n", 0.5).over("g"))["d"].to_list()
        assert d[:50] == d[50:]

        # ... and a global row index is the documented fix
        d = (df.with_row_index("i")
            .with_columns(d = expr.stats.binom.rvs("n", 0.5, random_state=5, index="i").over("g"))
            )["d"].to_list()
        assert d[:50] != d[50:]

        # Documented caveat: independent columns need distinct seeds
        out = pl.DataFrame({"n": [20] * 100}).with_columns(
            x = expr.stats.binom.rvs("n", 0.5, random_state=1),
            y = expr.stats.binom.rvs("n", 0.5, random_state=2),
        )
        assert out["x"].to_list() != out["y"].to_list()

    def test_13(self):
        # The expression must accept the same seeds the eager form does, which means
        # the whole u64 range has to survive the pickled kwargs boundary
        for random_state in [0, 2**53, 2**63 - 1, 2**63, 2**64 - 1]:
            out = (pl.LazyFrame({"n": [20] * 4})
                .select(d = expr.stats.binom.rvs("n", 0.5, random_state=random_state))
                .collect())
            assert out.height == 4
            assert all(0 <= v <= 20 for v in out["d"].to_list())

        # Seeds either side of the signed boundary stay distinct
        def draw(random_state):
            return (pl.LazyFrame({"n": [20] * 50})
                .select(d = expr.stats.binom.rvs("n", 0.5, random_state=random_state))
                .collect())["d"].to_list()
        assert draw(2**63 - 1) != draw(2**63)

        # Rejected the same way the eager form rejects them, and on the Python side
        for random_state in ["abc", -1, 1.5, 2**64]:
            with pytest.raises(Exception):
                expr.stats.binom.rvs("n", 0.5, random_state=random_state)

#-----------------------------------------------------------------------------#
# ---- BINOM.PMF(k, n, p, loc)
#-----------------------------------------------------------------------------#
class TestBinomPMF:
    def test_01(self):
        ks = np.array([0, 0, 1, 2, 3, 170, 171, 50, 0, 20, 10, 10, 300, 5, 900, 171, 171, 5, 100, 170])
        ns = np.array([0, 1, 1, 5, 10, 170, 200, 200, 20, 20, 20, 20, 500, 1000, 1000, 200, 200, 10, 200, 300])
        ps = np.array([0.5, 0.5, 0.5, 0.3, 0.1, 0.5, 0.5, 0.2, 0.0, 1.0, 1e-12, 1 - 1e-12, 0.5, 0.01, 0.9, 0.8, 0.9, 0.5, 0.3, 0.4])
        locs = np.array([0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 2, 50, 100])
        outs = np.array([rl.binom.pmf(int(k), int(n), p, int(loc)) for (k, n, p, loc) in zip(ks, ns, ps, locs)])
        refs = sc.binom.pmf(ks, ns, ps, locs)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
 
    def test_02(self):
        rng = np.random.RandomState(123)
        ns = rng.randint(1, 1000, 1000)
        ps = rng.uniform(0.0001, 0.9999, 1000)
        locs = rng.randint(-500, 500, 1000)
        ks = np.array([rng.randint(loc, loc + n + 1) for (n, loc) in zip(ns, locs)])
        outs = np.array([rl.binom.pmf(int(k), int(n), p, int(loc)) for (k, n, p, loc) in zip(ks, ns, ps, locs)])
        refs = sc.binom.pmf(ks, ns, ps, locs)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
 
    def test_03(self):
        ks = np.array([0, 1000, 0, 1000, 500, 170, 171, 300, 900, 5, 50, 105])
        ns = np.array([1000, 1000, 1000, 1000, 1000, 170, 200, 500, 1000, 1000, 200, 200])
        ps = np.array([1e-12, 1 - 1e-12, 0.9999, 0.0001, 0.5, 0.5, 0.5, 0.5, 0.9, 0.01, 0.2, 0.3])
        locs = np.array([0, 0, 0, 0, 0, 0, 0, 0, 0, 0, -30, 50])
        outs = np.array([rl.binom.pmf(int(k), int(n), p, int(loc)) for (k, n, p, loc) in zip(ks, ns, ps, locs)])
        refs = sc.binom.pmf(ks, ns, ps, locs)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
 
    def test_04(self):
        for k in [-0.1, 1.5, 0.02, float('inf'), float('nan')]:
            with pytest.raises(Exception):
                rl.binom.pmf(k, 10, 0.5)
 
    def test_05(self):
        for p in [-0.1, 1.1, float('inf'), float('nan')]:
            with pytest.raises(Exception):
                rl.binom.pmf(5, 10, p)
 
    def test_06(self):
        for loc in [-0.1, 1.5, 0.02, "abc", float('inf'), float('nan')]:
            with pytest.raises(Exception):
                rl.binom.pmf(5, 10, 0.5, loc)
 
    def test_07(self):
        for n in [-1, -0.1, 1.5, "abc", float('inf'), float('nan')]:
            with pytest.raises(Exception):
                rl.binom.pmf(0, n, 0.5)
 
    def test_08(self):
        with pytest.raises(Exception):
            rl.binom.pmf(20, 10, 0.5, loc=5)

    def test_09(self):
        # Multiple Polars Series
        assert rl.binom.pmf(pl.Series([3, 4]), 20, 0.1).to_list() == [
            rl.binom.pmf(3, 20, 0.1), rl.binom.pmf(4, 20, 0.1)
        ]
        assert rl.binom.pmf(3, pl.Series([20, 50]), 0.1).to_list() == [
            rl.binom.pmf(3, 20, 0.1), rl.binom.pmf(3, 50, 0.1)
        ]
        assert rl.binom.pmf(pl.Series([3, 4]), pl.Series([20, 50]), pl.Series([0.1, 0.2])).to_list() == [
            rl.binom.pmf(3, 20, 0.1), rl.binom.pmf(4, 50, 0.2)
        ]
        assert rl.binom.pmf(pl.Series([3, 4]), 20, 0.1, pl.Series([0, 1])).to_list() == [
            rl.binom.pmf(3, 20, 0.1, 0), rl.binom.pmf(4, 20, 0.1, 1)
        ]

        # A length-1 Series broadcasts like a scalar
        assert rl.binom.pmf(pl.Series([3, 4]), pl.Series([20]), 0.1).to_list() == [
            rl.binom.pmf(3, 20, 0.1), rl.binom.pmf(4, 20, 0.1)
        ]

        # The result is named after the first Series argument
        assert rl.binom.pmf(pl.Series("k", [3, 4]), 20, 0.1).name == "k"
        assert rl.binom.pmf(3, pl.Series("n", [20, 50]), 0.1).name == "n"

        # A DataFrame column is just a Series
        df = pl.DataFrame({"k": [3, 4], "n": [20, 50], "p": [0.1, 0.2]})
        assert rl.binom.pmf(df["k"], df["n"], df["p"]).to_list() == [
            rl.binom.pmf(3, 20, 0.1), rl.binom.pmf(4, 50, 0.2)
        ]

        # Input Violations
        assert rl.binom.pmf(pl.Series([3, None]), 20, 0.1).to_list()[1] is None
        assert rl.binom.pmf(3, pl.Series([20, None]), 0.1).to_list()[1] is None
        assert rl.binom.pmf(3, 20, pl.Series([0.1, None])).to_list()[1] is None
        assert all(x is None for x in rl.binom.pmf(pl.Series([None, None]), 20, 0.1).to_list())
        assert rl.binom.pmf(pl.Series([3, 21]), 20, 0.1).to_list()[1] is None      # k > loc + n
        assert rl.binom.pmf(3, 20, pl.Series([0.1, 1.1])).to_list()[1] is None     # p outside [0; 1]
        assert rl.binom.pmf(3, pl.Series([20, -1]), 0.1).to_list()[1] is None      # n negative
        assert rl.binom.pmf(3, pl.Series([20.0, 20.5]), 0.1).to_list()[1] is None  # n not integral

        # A whole float is a valid integer parameter, it is not truncated away
        assert rl.binom.pmf(3, pl.Series([20.0]), 0.1).to_list() == [rl.binom.pmf(3, 20, 0.1)]

        # Below the support is a value, not a violation
        assert rl.binom.pmf(pl.Series([-1, 3]), 20, 0.1).to_list()[0] == 0.0

        # The scalar path stays strict where the Series path nulls
        with pytest.raises(Exception):
            rl.binom.pmf(21, 20, 0.1)

        # Length of inputs mismatch
        with pytest.raises(ValueError, match="lengths don't match"):
            rl.binom.pmf(pl.Series([1, 2, 3]), pl.Series([20, 20]), 0.1)

    def test_10(self):
        data = {"k": [3, 4], "n": [20, 50], "p": [0.1, 0.2]}
        want = [rl.binom.pmf(3, 20, 0.1), rl.binom.pmf(4, 50, 0.2)]

        # Polars DataFrame
        out = pl.DataFrame(data).with_columns(result = expr.stats.binom.pmf("k", "n", "p"))
        assert out.columns == ["k", "n", "p", "result"]
        assert out["result"].to_list() == want

        # Polars LazyFrame
        assert (pl.LazyFrame(data)
            .select(result = expr.stats.binom.pmf(pl.col("k"), pl.col("n"), pl.col("p")))
            .collect())["result"].to_list() == want

        # Literals broadcast against columns
        assert (pl.LazyFrame({"k": [3, 4]})
            .select(result = expr.stats.binom.pmf("k", 20, 0.1))
            .collect())["result"].to_list() == [rl.binom.pmf(3, 20, 0.1), rl.binom.pmf(4, 20, 0.1)]

        # `loc` defaults to 0 and is broadcastable per row
        assert (pl.LazyFrame({"k": [3, 4], "loc": [0, 1]})
            .select(result = expr.stats.binom.pmf("k", 20, 0.1, "loc"))
            .collect())["result"].to_list() == [rl.binom.pmf(3, 20, 0.1), rl.binom.pmf(4, 20, 0.1, 1)]

        # A bad row nulls that row rather than aborting the query
        assert (pl.LazyFrame({"k": [3, 21, None]})
            .select(result = expr.stats.binom.pmf("k", 20, 0.1))
            .collect())["result"].to_list() == [rl.binom.pmf(3, 20, 0.1), None, None]

        # The streaming engine agrees with the in-memory one
        lf = pl.LazyFrame({"k": list(range(21))}).select(result = expr.stats.binom.pmf("k", 20, 0.1))
        assert lf.collect(engine="streaming")["result"].to_list() == \
               lf.collect(engine="in-memory")["result"].to_list()

#-----------------------------------------------------------------------------#
# ---- BINOM.CDF(k, n, p, loc)
#-----------------------------------------------------------------------------#
class TestBinomCDF:
    def test_01(self):
        ks = np.array([0, 0, 1, 2, 3, 170, 171, 50, 0, 20, 10, 10, 300, 5, 900, 171, 171, 5, 100, 170])
        ns = np.array([0, 1, 1, 5, 10, 170, 200, 200, 20, 20, 20, 20, 500, 1000, 1000, 200, 200, 10, 200, 300])
        ps = np.array([0.5, 0.5, 0.5, 0.3, 0.1, 0.5, 0.5, 0.2, 0.0, 1.0, 1e-12, 1 - 1e-12, 0.5, 0.01, 0.9, 0.8, 0.9, 0.5, 0.3, 0.4])
        locs = np.array([0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 2, 50, 100])
        outs = np.array([rl.binom.cdf(int(k), int(n), p, int(loc)) for (k, n, p, loc) in zip(ks, ns, ps, locs)])
        refs = sc.binom.cdf(ks, ns, ps, locs)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
 
    def test_02(self):
        rng = np.random.RandomState(123)
        ns = rng.randint(1, 1000, 1000)
        ps = rng.uniform(0.0001, 0.9999, 1000)
        locs = rng.randint(-500, 500, 1000)
        ks = np.array([rng.randint(loc, loc + n + 1) for (n, loc) in zip(ns, locs)])
        outs = np.array([rl.binom.cdf(int(k), int(n), p, int(loc)) for (k, n, p, loc) in zip(ks, ns, ps, locs)])
        refs = sc.binom.cdf(ks, ns, ps, locs)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
 
    def test_03(self):
        ks = np.array([0, 1000, 0, 999, 500, 170, 171, 300, 900, 5, 50, 105, 0, 20])
        ns = np.array([1000, 1000, 1000, 1000, 1000, 170, 200, 500, 1000, 1000, 200, 200, 20, 20])
        ps = np.array([1e-6, 1 - 1e-6, 0.9999, 0.0001, 0.5, 0.5, 0.5, 0.5, 0.9, 0.01, 0.2, 0.3, 0.0, 1.0])
        locs = np.array([0, 0, 0, 0, 0, 0, 0, 0, 0, 0, -30, 50, 0, 0])
        outs = np.array([rl.binom.cdf(int(k), int(n), p, int(loc)) for (k, n, p, loc) in zip(ks, ns, ps, locs)])
        refs = sc.binom.cdf(ks, ns, ps, locs)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
 
    def test_04(self):
        for k in [-0.1, 1.5, 0.02, float('inf'), float('nan')]:
            with pytest.raises(Exception):
                rl.binom.cdf(k, 10, 0.5)
 
    def test_05(self):
        for p in [-0.1, 1.1, float('inf'), float('nan')]:
            with pytest.raises(Exception):
                rl.binom.cdf(5, 10, p)
 
    def test_06(self):
        for loc in [-0.1, 1.5, 0.02, "abc", float('inf'), float('nan')]:
            with pytest.raises(Exception):
                rl.binom.cdf(5, 10, 0.5, loc)
 
    def test_07(self):
        for n in [-1, -0.1, 1.5, "abc", float('inf'), float('nan')]:
            with pytest.raises(Exception):
                rl.binom.cdf(0, n, 0.5)
 
    def test_08(self):
        with pytest.raises(Exception):
            rl.binom.cdf(20, 10, 0.5, loc=5)

    def test_09(self):
        # Multiple Polars Series
        assert rl.binom.cdf(pl.Series([3, 4]), 20, 0.1).to_list() == [
            rl.binom.cdf(3, 20, 0.1), rl.binom.cdf(4, 20, 0.1)
        ]
        assert rl.binom.cdf(3, pl.Series([20, 50]), 0.1).to_list() == [
            rl.binom.cdf(3, 20, 0.1), rl.binom.cdf(3, 50, 0.1)
        ]
        assert rl.binom.cdf(pl.Series([3, 4]), pl.Series([20, 50]), pl.Series([0.1, 0.2])).to_list() == [
            rl.binom.cdf(3, 20, 0.1), rl.binom.cdf(4, 50, 0.2)
        ]
        assert rl.binom.cdf(pl.Series([3, 4]), 20, 0.1, pl.Series([0, 1])).to_list() == [
            rl.binom.cdf(3, 20, 0.1, 0), rl.binom.cdf(4, 20, 0.1, 1)
        ]

        # A length-1 Series broadcasts like a scalar
        assert rl.binom.cdf(pl.Series([3, 4]), pl.Series([20]), 0.1).to_list() == [
            rl.binom.cdf(3, 20, 0.1), rl.binom.cdf(4, 20, 0.1)
        ]

        # The result is named after the first Series argument
        assert rl.binom.cdf(pl.Series("k", [3, 4]), 20, 0.1).name == "k"
        assert rl.binom.cdf(3, pl.Series("n", [20, 50]), 0.1).name == "n"

        # A DataFrame column is just a Series
        df = pl.DataFrame({"k": [3, 4], "n": [20, 50], "p": [0.1, 0.2]})
        assert rl.binom.cdf(df["k"], df["n"], df["p"]).to_list() == [
            rl.binom.cdf(3, 20, 0.1), rl.binom.cdf(4, 50, 0.2)
        ]

        # Input Violations
        assert rl.binom.cdf(pl.Series([3, None]), 20, 0.1).to_list()[1] is None
        assert rl.binom.cdf(3, pl.Series([20, None]), 0.1).to_list()[1] is None
        assert rl.binom.cdf(3, 20, pl.Series([0.1, None])).to_list()[1] is None
        assert all(x is None for x in rl.binom.cdf(pl.Series([None, None]), 20, 0.1).to_list())
        assert rl.binom.cdf(pl.Series([3, 21]), 20, 0.1).to_list()[1] is None      # k > loc + n
        assert rl.binom.cdf(3, 20, pl.Series([0.1, 1.1])).to_list()[1] is None     # p outside [0; 1]
        assert rl.binom.cdf(3, pl.Series([20, -1]), 0.1).to_list()[1] is None      # n negative
        assert rl.binom.cdf(3, pl.Series([20.0, 20.5]), 0.1).to_list()[1] is None  # n not integral

        # A whole float is a valid integer parameter, it is not truncated away
        assert rl.binom.cdf(3, pl.Series([20.0]), 0.1).to_list() == [rl.binom.cdf(3, 20, 0.1)]

        # Below the support is a value, not a violation
        assert rl.binom.cdf(pl.Series([-1, 3]), 20, 0.1).to_list()[0] == 0.0

        # The scalar path stays strict where the Series path nulls
        with pytest.raises(Exception):
            rl.binom.cdf(21, 20, 0.1)

        # Length of inputs mismatch
        with pytest.raises(ValueError, match="lengths don't match"):
            rl.binom.cdf(pl.Series([1, 2, 3]), pl.Series([20, 20]), 0.1)

    def test_10(self):
        data = {"k": [3, 4], "n": [20, 50], "p": [0.1, 0.2]}
        want = [rl.binom.cdf(3, 20, 0.1), rl.binom.cdf(4, 50, 0.2)]

        # Polars DataFrame
        out = pl.DataFrame(data).with_columns(result = expr.stats.binom.cdf("k", "n", "p"))
        assert out.columns == ["k", "n", "p", "result"]
        assert out["result"].to_list() == want

        # Polars LazyFrame
        assert (pl.LazyFrame(data)
            .select(result = expr.stats.binom.cdf(pl.col("k"), pl.col("n"), pl.col("p")))
            .collect())["result"].to_list() == want

        # Literals broadcast against columns
        assert (pl.LazyFrame({"k": [3, 4]})
            .select(result = expr.stats.binom.cdf("k", 20, 0.1))
            .collect())["result"].to_list() == [rl.binom.cdf(3, 20, 0.1), rl.binom.cdf(4, 20, 0.1)]

        # `loc` defaults to 0 and is broadcastable per row
        assert (pl.LazyFrame({"k": [3, 4], "loc": [0, 1]})
            .select(result = expr.stats.binom.cdf("k", 20, 0.1, "loc"))
            .collect())["result"].to_list() == [rl.binom.cdf(3, 20, 0.1), rl.binom.cdf(4, 20, 0.1, 1)]

        # A bad row nulls that row rather than aborting the query
        assert (pl.LazyFrame({"k": [3, 21, None]})
            .select(result = expr.stats.binom.cdf("k", 20, 0.1))
            .collect())["result"].to_list() == [rl.binom.cdf(3, 20, 0.1), None, None]

        # The streaming engine agrees with the in-memory one
        lf = pl.LazyFrame({"k": list(range(21))}).select(result = expr.stats.binom.cdf("k", 20, 0.1))
        assert lf.collect(engine="streaming")["result"].to_list() == \
               lf.collect(engine="in-memory")["result"].to_list()

#-----------------------------------------------------------------------------#
# ---- BINOM.SF(k, n, p, loc)
#-----------------------------------------------------------------------------#
class TestBinomSF:
    def test_01(self):
        ks = np.array([0, 0, 1, 2, 3, 170, 171, 50, 0, 20, 10, 10, 300, 5, 900, 171, 171, 5, 100, 170])
        ns = np.array([0, 1, 1, 5, 10, 170, 200, 200, 20, 20, 20, 20, 500, 1000, 1000, 200, 200, 10, 200, 300])
        ps = np.array([0.5, 0.5, 0.5, 0.3, 0.1, 0.5, 0.5, 0.2, 0.0, 1.0, 1e-12, 1 - 1e-12, 0.5, 0.01, 0.9, 0.8, 0.9, 0.5, 0.3, 0.4])
        locs = np.array([0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 2, 50, 100])
        outs = np.array([rl.binom.sf(int(k), int(n), p, int(loc)) for (k, n, p, loc) in zip(ks, ns, ps, locs)])
        refs = sc.binom.sf(ks, ns, ps, locs)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
 
    def test_02(self):
        rng = np.random.RandomState(123)
        ns = rng.randint(1, 1000, 1000)
        ps = rng.uniform(0.0001, 0.9999, 1000)
        locs = rng.randint(-500, 500, 1000)
        ks = np.array([rng.randint(loc, loc + n + 1) for (n, loc) in zip(ns, locs)])
        outs = np.array([rl.binom.sf(int(k), int(n), p, int(loc)) for (k, n, p, loc) in zip(ks, ns, ps, locs)])
        refs = sc.binom.sf(ks, ns, ps, locs)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
 
    def test_03(self):
        ks = np.array([0, 1, 1000, 0, 999, 500, 170, 171, 300, 900, 5, 50, 105, 0, 20])
        ns = np.array([1000, 1000, 1000, 1000, 1000, 1000, 170, 200, 500, 1000, 1000, 200, 200, 20, 20])
        ps = np.array([0.5, 1e-4, 1 - 1e-6, 0.9999, 0.0001, 0.5, 0.5, 0.5, 0.5, 0.9, 0.01, 0.2, 0.3, 0.0, 1.0])
        locs = np.array([0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, -30, 50, 0, 0])
        outs = np.array([rl.binom.sf(int(k), int(n), p, int(loc)) for (k, n, p, loc) in zip(ks, ns, ps, locs)])
        refs = sc.binom.sf(ks, ns, ps, locs)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
 
    def test_04(self):
        for k in [-0.1, 1.5, 0.02, float('inf'), float('nan')]:
            with pytest.raises(Exception):
                rl.binom.sf(k, 10, 0.5)
 
    def test_05(self):
        for p in [-0.1, 1.1, float('inf'), float('nan')]:
            with pytest.raises(Exception):
                rl.binom.sf(5, 10, p)
 
    def test_06(self):
        for loc in [-0.1, 1.5, 0.02, "abc", float('inf'), float('nan')]:
            with pytest.raises(Exception):
                rl.binom.sf(5, 10, 0.5, loc)
 
    def test_07(self):
        for n in [-1, -0.1, 1.5, "abc", float('inf'), float('nan')]:
            with pytest.raises(Exception):
                rl.binom.sf(0, n, 0.5)
 
    def test_08(self):
        with pytest.raises(Exception):
            rl.binom.sf(20, 10, 0.5, loc=5)

    def test_09(self):
        # Multiple Polars Series
        assert rl.binom.sf(pl.Series([3, 4]), 20, 0.1).to_list() == [
            rl.binom.sf(3, 20, 0.1), rl.binom.sf(4, 20, 0.1)
        ]
        assert rl.binom.sf(3, pl.Series([20, 50]), 0.1).to_list() == [
            rl.binom.sf(3, 20, 0.1), rl.binom.sf(3, 50, 0.1)
        ]
        assert rl.binom.sf(pl.Series([3, 4]), pl.Series([20, 50]), pl.Series([0.1, 0.2])).to_list() == [
            rl.binom.sf(3, 20, 0.1), rl.binom.sf(4, 50, 0.2)
        ]
        assert rl.binom.sf(pl.Series([3, 4]), 20, 0.1, pl.Series([0, 1])).to_list() == [
            rl.binom.sf(3, 20, 0.1, 0), rl.binom.sf(4, 20, 0.1, 1)
        ]

        # A length-1 Series broadcasts like a scalar
        assert rl.binom.sf(pl.Series([3, 4]), pl.Series([20]), 0.1).to_list() == [
            rl.binom.sf(3, 20, 0.1), rl.binom.sf(4, 20, 0.1)
        ]

        # The result is named after the first Series argument
        assert rl.binom.sf(pl.Series("k", [3, 4]), 20, 0.1).name == "k"
        assert rl.binom.sf(3, pl.Series("n", [20, 50]), 0.1).name == "n"

        # A DataFrame column is just a Series
        df = pl.DataFrame({"k": [3, 4], "n": [20, 50], "p": [0.1, 0.2]})
        assert rl.binom.sf(df["k"], df["n"], df["p"]).to_list() == [
            rl.binom.sf(3, 20, 0.1), rl.binom.sf(4, 50, 0.2)
        ]

        # Input Violations
        assert rl.binom.sf(pl.Series([3, None]), 20, 0.1).to_list()[1] is None
        assert rl.binom.sf(3, pl.Series([20, None]), 0.1).to_list()[1] is None
        assert rl.binom.sf(3, 20, pl.Series([0.1, None])).to_list()[1] is None
        assert all(x is None for x in rl.binom.sf(pl.Series([None, None]), 20, 0.1).to_list())
        assert rl.binom.sf(pl.Series([3, 21]), 20, 0.1).to_list()[1] is None      # k > loc + n
        assert rl.binom.sf(3, 20, pl.Series([0.1, 1.1])).to_list()[1] is None     # p outside [0; 1]
        assert rl.binom.sf(3, pl.Series([20, -1]), 0.1).to_list()[1] is None      # n negative
        assert rl.binom.sf(3, pl.Series([20.0, 20.5]), 0.1).to_list()[1] is None  # n not integral

        # A whole float is a valid integer parameter, it is not truncated away
        assert rl.binom.sf(3, pl.Series([20.0]), 0.1).to_list() == [rl.binom.sf(3, 20, 0.1)]

        # Below the support is a value, not a violation
        assert rl.binom.sf(pl.Series([-1, 3]), 20, 0.1).to_list()[0] == 1.0

        # The scalar path stays strict where the Series path nulls
        with pytest.raises(Exception):
            rl.binom.sf(21, 20, 0.1)

        # Length of inputs mismatch
        with pytest.raises(ValueError, match="lengths don't match"):
            rl.binom.sf(pl.Series([1, 2, 3]), pl.Series([20, 20]), 0.1)

    def test_10(self):
        data = {"k": [3, 4], "n": [20, 50], "p": [0.1, 0.2]}
        want = [rl.binom.sf(3, 20, 0.1), rl.binom.sf(4, 50, 0.2)]

        # Polars DataFrame
        out = pl.DataFrame(data).with_columns(result = expr.stats.binom.sf("k", "n", "p"))
        assert out.columns == ["k", "n", "p", "result"]
        assert out["result"].to_list() == want

        # Polars LazyFrame
        assert (pl.LazyFrame(data)
            .select(result = expr.stats.binom.sf(pl.col("k"), pl.col("n"), pl.col("p")))
            .collect())["result"].to_list() == want

        # Literals broadcast against columns
        assert (pl.LazyFrame({"k": [3, 4]})
            .select(result = expr.stats.binom.sf("k", 20, 0.1))
            .collect())["result"].to_list() == [rl.binom.sf(3, 20, 0.1), rl.binom.sf(4, 20, 0.1)]

        # `loc` defaults to 0 and is broadcastable per row
        assert (pl.LazyFrame({"k": [3, 4], "loc": [0, 1]})
            .select(result = expr.stats.binom.sf("k", 20, 0.1, "loc"))
            .collect())["result"].to_list() == [rl.binom.sf(3, 20, 0.1), rl.binom.sf(4, 20, 0.1, 1)]

        # A bad row nulls that row rather than aborting the query
        assert (pl.LazyFrame({"k": [3, 21, None]})
            .select(result = expr.stats.binom.sf("k", 20, 0.1))
            .collect())["result"].to_list() == [rl.binom.sf(3, 20, 0.1), None, None]

        # The streaming engine agrees with the in-memory one
        lf = pl.LazyFrame({"k": list(range(21))}).select(result = expr.stats.binom.sf("k", 20, 0.1))
        assert lf.collect(engine="streaming")["result"].to_list() == \
               lf.collect(engine="in-memory")["result"].to_list()

#-----------------------------------------------------------------------------#
# ---- BINOM.PPF(q, n, p, loc)
#-----------------------------------------------------------------------------#
class TestBinomPPF:
    def test_01(self):
        qs = np.array([0.8125, 0.8125, 1.0, 0.5, 0.5, 0.5, 0.5, 0.75, 0.123456789, 0.999999, 0.000001, 0.8125])
        ns = np.array([5, 5, 20, 20, 20, 20, 20, 20, 50, 100, 100, 5])
        ps = np.array([0.5, 0.5, 0.3, 0.0, 1.0, 0.0, 1.0, 0.75, 0.33, 0.2, 0.2, 0.5])
        locs = np.array([0, 1, 0, 0, 0, 5, 5, 0, 0, 0, 0, 10])
        outs = np.array([rl.binom.ppf(q, int(n), p, int(loc)) for (q, n, p, loc) in zip(qs, ns, ps, locs)])
        refs = sc.binom.ppf(qs, ns, ps, locs)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
 
    def test_02(self):
        rng = np.random.RandomState(123)
        qs = rng.uniform(0.000001, 0.999999, 1000)
        ns = rng.randint(1, 300, 1000)
        ps = rng.uniform(0.05, 0.95, 1000)
        locs = rng.randint(-100, 100, 1000)
        outs = np.array([rl.binom.ppf(q, int(n), p, int(loc)) for (q, n, p, loc) in zip(qs, ns, ps, locs)])
        refs = sc.binom.ppf(qs, ns, ps, locs)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
 
    def test_03(self):
        qs = np.array([1e-12, 1 - 1e-12, 0.5, 0.999999, 0.000001, 0.123456789, 1.0, 0.75])
        ns = np.array([1000, 1000, 1000, 100, 100, 500, 20, 1000])
        ps = np.array([1e-6, 1 - 1e-6, 0.5, 0.2, 0.2, 0.33, 0.3, 0.9])
        locs = np.array([0, 0, 0, 0, 0, 0, 0, -50])
        outs = np.array([rl.binom.ppf(q, int(n), p, int(loc)) for (q, n, p, loc) in zip(qs, ns, ps, locs)])
        refs = sc.binom.ppf(qs, ns, ps, locs)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
        assert rl.binom.ppf(0.0, 20, 0.3, 0) == 0
        assert rl.binom.ppf(0.0, 20, 0.3, 7) == 7
 
    def test_04(self):
        for q in [-0.1, 1.1, float('inf'), float('nan')]:
            with pytest.raises(Exception):
                rl.binom.ppf(q, 10, 0.5)
 
    def test_05(self):
        for p in [-0.1, 1.1, float('inf'), float('nan')]:
            with pytest.raises(Exception):
                rl.binom.ppf(0.5, 10, p)
 
    def test_06(self):
        for loc in ["abc", -0.1, 1.5, float('inf'), float('nan')]:
            with pytest.raises(Exception):
                rl.binom.ppf(0.5, 10, 0.5, loc)
 
    def test_07(self):
        for n in [-1, -0.1, 1.5, "abc", float('inf'), float('nan')]:
            with pytest.raises(Exception):
                rl.binom.ppf(0.5, n, 0.5)

    def test_08(self):
        # Multiple Polars Series
        out = rl.binom.ppf(pl.Series([0.5, 0.9]), 20, 0.1)
        assert out.dtype == pl.Int64
        assert out.to_list() == [rl.binom.ppf(0.5, 20, 0.1), rl.binom.ppf(0.9, 20, 0.1)]
        assert rl.binom.ppf(0.5, pl.Series([20, 50]), pl.Series([0.1, 0.2])).to_list() == [
            rl.binom.ppf(0.5, 20, 0.1), rl.binom.ppf(0.5, 50, 0.2)
        ]

        # Input Violations
        assert rl.binom.ppf(pl.Series([0.5, None]), 20, 0.1).to_list()[1] is None
        assert rl.binom.ppf(pl.Series([0.5, 1.1]), 20, 0.1).to_list()[1] is None
        assert rl.binom.ppf(pl.Series([0.5, -0.1]), 20, 0.1).to_list()[1] is None
        assert rl.binom.ppf(0.5, pl.Series([20, -1]), 0.1).to_list()[1] is None
        with pytest.raises(Exception):
            rl.binom.ppf(1.1, 20, 0.1)

        # Length of inputs mismatch
        with pytest.raises(ValueError, match="lengths don't match"):
            rl.binom.ppf(pl.Series([0.1, 0.5, 0.9]), pl.Series([20, 20]), 0.1)

    def test_09(self):
        data = {"q": [0.5, 0.9], "n": [20, 50]}
        want = [rl.binom.ppf(0.5, 20, 0.1), rl.binom.ppf(0.9, 50, 0.1)]

        out = pl.DataFrame(data).with_columns(result = expr.stats.binom.ppf("q", "n", 0.1))
        assert out["result"].dtype == pl.Int64
        assert out["result"].to_list() == want

        assert (pl.LazyFrame(data)
            .select(result = expr.stats.binom.ppf("q", "n", 0.1))
            .collect())["result"].to_list() == want

        assert (pl.LazyFrame({"q": [0.5, 1.1, None]})
            .select(result = expr.stats.binom.ppf("q", 20, 0.1))
            .collect())["result"].to_list() == [rl.binom.ppf(0.5, 20, 0.1), None, None]

class TestBinomISF:
    def test_01(self):
        qs = np.array([0.8125, 0.8125, 0.5, 0.5, 0.5, 0.5, 0.75, 0.123456789, 0.999999, 0.000001, 0.8125])
        ns = np.array([5, 5, 20, 20, 20, 20, 20, 50, 100, 100, 5])
        ps = np.array([0.5, 0.5, 0.0, 1.0, 0.0, 1.0, 0.75, 0.33, 0.2, 0.2, 0.5])
        locs = np.array([0, 1, 0, 0, 5, 5, 0, 0, 0, 0, 10])
        outs = np.array([rl.binom.isf(q, int(n), p, int(loc)) for (q, n, p, loc) in zip(qs, ns, ps, locs)])
        refs = sc.binom.isf(qs, ns, ps, locs)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
        assert rl.binom.isf(1.0, 20, 0.3, 0) == 0.0
 
    def test_02(self):
        rng = np.random.RandomState(123)
        qs = rng.uniform(0.000001, 0.999999, 1000)
        ns = rng.randint(1, 300, 1000)
        ps = rng.uniform(0.05, 0.95, 1000)
        locs = rng.randint(-100, 100, 1000)
        outs = np.array([rl.binom.isf(q, int(n), p, int(loc)) for (q, n, p, loc) in zip(qs, ns, ps, locs)])
        refs = sc.binom.isf(qs, ns, ps, locs)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
 
    def test_03(self):
        qs = np.array([1e-12, 1 - 1e-12, 0.5, 0.999999, 0.000001, 0.123456789, 0.75, 0.0, 0.0])
        ns = np.array([1000, 1000, 1000, 100, 100, 500, 1000, 20, 20])
        ps = np.array([1e-6, 1 - 1e-6, 0.5, 0.2, 0.2, 0.33, 0.9, 0.3, 0.3])
        locs = np.array([0, 0, 0, 0, 0, 0, -50, 0, 7])
        outs = np.array([rl.binom.isf(q, int(n), p, int(loc)) for (q, n, p, loc) in zip(qs, ns, ps, locs)])
        refs = sc.binom.isf(qs, ns, ps, locs)
        assert np.all(outs == refs)
        assert rl.binom.isf(1.0, 20, 0.3, 0) == 0
 
    def test_04(self):
        for q in [-0.1, 1.1, float('inf'), float('nan')]:
            with pytest.raises(Exception):
                rl.binom.isf(q, 10, 0.5)
 
    def test_05(self):
        for p in [-0.1, 1.1, float('inf'), float('nan')]:
            with pytest.raises(Exception):
                rl.binom.isf(0.5, 10, p)
 
    def test_06(self):
        for loc in ["abc", -0.1, 1.5, float('inf'), float('nan')]:
            with pytest.raises(Exception):
                rl.binom.isf(0.5, 10, 0.5, loc)
 
    def test_07(self):
        for n in [-1, -0.1, 1.5, "abc", float('inf'), float('nan')]:
            with pytest.raises(Exception):
                rl.binom.isf(0.5, n, 0.5)

    def test_08(self):
        # Multiple Polars Series
        out = rl.binom.isf(pl.Series([0.5, 0.9]), 20, 0.1)
        assert out.dtype == pl.Int64
        assert out.to_list() == [rl.binom.isf(0.5, 20, 0.1), rl.binom.isf(0.9, 20, 0.1)]
        assert rl.binom.isf(0.5, pl.Series([20, 50]), pl.Series([0.1, 0.2])).to_list() == [
            rl.binom.isf(0.5, 20, 0.1), rl.binom.isf(0.5, 50, 0.2)
        ]

        # Input Violations
        assert rl.binom.isf(pl.Series([0.5, None]), 20, 0.1).to_list()[1] is None
        assert rl.binom.isf(pl.Series([0.5, 1.1]), 20, 0.1).to_list()[1] is None
        assert rl.binom.isf(pl.Series([0.5, -0.1]), 20, 0.1).to_list()[1] is None
        assert rl.binom.isf(0.5, pl.Series([20, -1]), 0.1).to_list()[1] is None
        with pytest.raises(Exception):
            rl.binom.isf(1.1, 20, 0.1)

        # Length of inputs mismatch
        with pytest.raises(ValueError, match="lengths don't match"):
            rl.binom.isf(pl.Series([0.1, 0.5, 0.9]), pl.Series([20, 20]), 0.1)

    def test_09(self):
        data = {"q": [0.5, 0.9], "n": [20, 50]}
        want = [rl.binom.isf(0.5, 20, 0.1), rl.binom.isf(0.9, 50, 0.1)]

        out = pl.DataFrame(data).with_columns(result = expr.stats.binom.isf("q", "n", 0.1))
        assert out["result"].dtype == pl.Int64
        assert out["result"].to_list() == want

        assert (pl.LazyFrame(data)
            .select(result = expr.stats.binom.isf("q", "n", 0.1))
            .collect())["result"].to_list() == want

        assert (pl.LazyFrame({"q": [0.5, 1.1, None]})
            .select(result = expr.stats.binom.isf("q", 20, 0.1))
            .collect())["result"].to_list() == [rl.binom.isf(0.5, 20, 0.1), None, None]

#-----------------------------------------------------------------------------#
# ---- BINOM.MEDIAN(n, p, loc)
#-----------------------------------------------------------------------------#
class TestBinomMedian:
    def test_01(self):
        ns = np.array([21, 20, 21, 20, 20, 20, 20, 20, 20, 20, 50, 100, 5])
        ps = np.array([0.5, 0.5, 0.5, 0.25, 0.25, 0.0, 1.0, 0.0, 1.0, 0.3, 0.33, 0.2, 0.5])
        locs = np.array([0, 0, 5, 0, 10, 0, 0, 5, 5, 0, 0, 0, 10])
        outs = np.array([rl.binom.median(int(n), p, int(loc)) for (n, p, loc) in zip(ns, ps, locs)])
        refs = sc.binom.median(ns, ps, locs)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
 
    def test_02(self):
        rng = np.random.RandomState(123)
        ns = rng.randint(1, 500, 1000)
        ps = rng.uniform(0.001, 0.999, 1000)
        locs = rng.randint(-100, 100, 1000)
        outs = np.array([rl.binom.median(int(n), p, int(loc)) for (n, p, loc) in zip(ns, ps, locs)])
        refs = sc.binom.median(ns, ps, locs)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
 
    def test_03(self):
        ns = np.array([1000, 1000, 1000, 1000, 1000, 500, 3, 7, 9, 11, 14])
        ps = np.array([0.0, 1.0, 1e-6, 1 - 1e-6, 0.5, 0.333, 0.25, 0.25, 0.1, 0.25, 0.2])
        locs = np.array([0, 0, 0, 0, 0, 7, 0, 0, 0, -4, 9])
        outs = np.array([rl.binom.median(int(n), p, int(loc)) for (n, p, loc) in zip(ns, ps, locs)])
        refs = sc.binom.median(ns, ps, locs)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
 
    def test_04(self):
        for p in [-0.1, 1.1, float('inf'), float('nan')]:
            with pytest.raises(Exception):
                rl.binom.median(10, p)
 
    def test_05(self):
        for loc in ["abc", -0.1, 1.5, float('inf'), float('nan')]:
            with pytest.raises(Exception):
                rl.binom.median(10, 0.5, loc)
 
    def test_06(self):
        for n in [-1, -0.1, 1.5, "abc", float('inf'), float('nan')]:
            with pytest.raises(Exception):
                rl.binom.median(n, 0.5)

    def test_07(self):
        # Multiple Polars Series
        assert rl.binom.median(pl.Series([20, 50]), 0.5).to_list() == [
            rl.binom.median(20, 0.5), rl.binom.median(50, 0.5)
        ]
        assert rl.binom.median(20, pl.Series([0.1, 0.5])).to_list() == [
            rl.binom.median(20, 0.1), rl.binom.median(20, 0.5)
        ]
        assert rl.binom.median(20, 0.5, pl.Series([0, 3])).to_list() == [
            rl.binom.median(20, 0.5, 0), rl.binom.median(20, 0.5, 3)
        ]

        # Input Violations
        assert rl.binom.median(pl.Series([20, None]), 0.5).to_list()[1] is None
        assert rl.binom.median(20, pl.Series([0.5, 1.1])).to_list()[1] is None
        assert rl.binom.median(pl.Series([20, -1]), 0.5).to_list()[1] is None
        assert rl.binom.median(20, 0.5, pl.Series([0, None])).to_list()[1] is None
        with pytest.raises(ValueError, match="lengths don't match"):
            rl.binom.median(pl.Series([20, 50, 5]), 0.5, pl.Series([0, 1]))

    def test_08(self):
        data = {"n": [20, 50], "p": [0.1, 0.5]}
        want = [rl.binom.median(20, 0.1), rl.binom.median(50, 0.5)]

        assert pl.DataFrame(data).with_columns(
            result = expr.stats.binom.median("n", "p"))["result"].to_list() == want

        assert (pl.LazyFrame(data)
            .select(result = expr.stats.binom.median("n", "p"))
            .collect())["result"].to_list() == want

        assert (pl.LazyFrame({"n": [20, None]})
            .select(result = expr.stats.binom.median("n", 0.1))
            .collect())["result"].to_list() == [rl.binom.median(20, 0.1), None]

#-----------------------------------------------------------------------------#
# ---- BINOM.MEAN(n, p, loc)
#-----------------------------------------------------------------------------#
class TestBinomMean:
    def test_01(self):
        ns = np.array([21, 20, 21, 20, 20, 20, 20, 20, 20, 20, 50, 100, 5])
        ps = np.array([0.5, 0.5, 0.5, 0.25, 0.25, 0.0, 1.0, 0.0, 1.0, 0.3, 0.33, 0.2, 0.5])
        locs = np.array([0, 0, 5, 0, 10, 0, 0, 5, 5, 0, 0, 0, 10])
        outs = np.array([rl.binom.mean(int(n), p, int(loc)) for (n, p, loc) in zip(ns, ps, locs)])
        refs = sc.binom.mean(ns, ps, locs)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
 
    def test_02(self):
        rng = np.random.RandomState(123)
        ns = rng.randint(1, 1000, 1000)
        ps = rng.uniform(0.0001, 0.9999, 1000)
        locs = rng.randint(-100, 100, 1000)
        outs = np.array([rl.binom.mean(int(n), p, int(loc)) for (n, p, loc) in zip(ns, ps, locs)])
        refs = sc.binom.mean(ns, ps, locs)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
 
    def test_03(self):
        ns = np.array([1000, 1000, 1000, 1000, 1000, 500, 1])
        ps = np.array([0.0, 1.0, 1e-6, 0.9999, 0.5, 0.333, 0.5])
        locs = np.array([0, 0, 0, 0, 0, -30, 7])
        outs = np.array([rl.binom.mean(int(n), p, int(loc)) for (n, p, loc) in zip(ns, ps, locs)])
        refs = sc.binom.mean(ns, ps, locs)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
 
    def test_04(self):
        for p in [-0.1, 1.1, float('inf'), float('nan')]:
            with pytest.raises(Exception):
                rl.binom.mean(10, p)
 
    def test_05(self):
        for loc in ["abc", -0.1, 1.5, float('inf'), float('nan')]:
            with pytest.raises(Exception):
                rl.binom.mean(10, 0.5, loc)
 
    def test_06(self):
        for n in [-1, -0.1, 1.5, "abc", float('inf'), float('nan')]:
            with pytest.raises(Exception):
                rl.binom.mean(n, 0.5)

    def test_07(self):
        # Multiple Polars Series
        assert rl.binom.mean(pl.Series([20, 50]), 0.5).to_list() == [
            rl.binom.mean(20, 0.5), rl.binom.mean(50, 0.5)
        ]
        assert rl.binom.mean(20, pl.Series([0.1, 0.5])).to_list() == [
            rl.binom.mean(20, 0.1), rl.binom.mean(20, 0.5)
        ]
        assert rl.binom.mean(20, 0.5, pl.Series([0, 3])).to_list() == [
            rl.binom.mean(20, 0.5, 0), rl.binom.mean(20, 0.5, 3)
        ]

        # Input Violations
        assert rl.binom.mean(pl.Series([20, None]), 0.5).to_list()[1] is None
        assert rl.binom.mean(20, pl.Series([0.5, 1.1])).to_list()[1] is None
        assert rl.binom.mean(pl.Series([20, -1]), 0.5).to_list()[1] is None
        assert rl.binom.mean(20, 0.5, pl.Series([0, None])).to_list()[1] is None
        with pytest.raises(ValueError, match="lengths don't match"):
            rl.binom.mean(pl.Series([20, 50, 5]), 0.5, pl.Series([0, 1]))

    def test_08(self):
        data = {"n": [20, 50], "p": [0.1, 0.5]}
        want = [rl.binom.mean(20, 0.1), rl.binom.mean(50, 0.5)]

        assert pl.DataFrame(data).with_columns(
            result = expr.stats.binom.mean("n", "p"))["result"].to_list() == want

        assert (pl.LazyFrame(data)
            .select(result = expr.stats.binom.mean("n", "p"))
            .collect())["result"].to_list() == want

        assert (pl.LazyFrame({"n": [20, None]})
            .select(result = expr.stats.binom.mean("n", 0.1))
            .collect())["result"].to_list() == [rl.binom.mean(20, 0.1), None]

#-----------------------------------------------------------------------------#
# ---- BINOM.VAR(n, p, loc)
#-----------------------------------------------------------------------------#
class TestBinomVar:
    def test_01(self):
        ns = np.array([21, 20, 21, 20, 20, 20, 20, 20, 20, 20, 50, 100, 5])
        ps = np.array([0.5, 0.5, 0.5, 0.25, 0.25, 0.0, 1.0, 0.0, 1.0, 0.3, 0.33, 0.2, 0.5])
        locs = np.array([0, 0, 5, 0, 10, 0, 0, 5, 5, 0, 0, 0, 10])
        outs = np.array([rl.binom.var(int(n), p, int(loc)) for (n, p, loc) in zip(ns, ps, locs)])
        refs = sc.binom.var(ns, ps, locs)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
 
    def test_02(self):
        rng = np.random.RandomState(123)
        ns = rng.randint(1, 1000, 1000)
        ps = rng.uniform(0.0001, 0.9999, 1000)
        locs = rng.randint(-100, 100, 1000)
        outs = np.array([rl.binom.var(int(n), p, int(loc)) for (n, p, loc) in zip(ns, ps, locs)])
        refs = sc.binom.var(ns, ps, locs)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
 
    def test_03(self):
        ns = np.array([1000, 1000, 1000, 1000, 1000, 500, 1])
        ps = np.array([0.0, 1.0, 1e-6, 0.9999, 0.5, 0.333, 0.5])
        locs = np.array([0, 0, 0, 0, 0, -30, 7])
        outs = np.array([rl.binom.var(int(n), p, int(loc)) for (n, p, loc) in zip(ns, ps, locs)])
        refs = sc.binom.var(ns, ps, locs)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
 
    def test_04(self):
        for p in [-0.1, 1.1, float('inf'), float('nan')]:
            with pytest.raises(Exception):
                rl.binom.var(10, p)
 
    def test_05(self):
        for loc in ["abc", -0.1, 1.5, float('inf'), float('nan')]:
            with pytest.raises(Exception):
                rl.binom.var(10, 0.5, loc)
 
    def test_06(self):
        for n in [-1, -0.1, 1.5, "abc", float('inf'), float('nan')]:
            with pytest.raises(Exception):
                rl.binom.var(n, 0.5)

    def test_07(self):
        # Multiple Polars Series
        assert rl.binom.var(pl.Series([20, 50]), 0.5).to_list() == [
            rl.binom.var(20, 0.5), rl.binom.var(50, 0.5)
        ]
        assert rl.binom.var(20, pl.Series([0.1, 0.5])).to_list() == [
            rl.binom.var(20, 0.1), rl.binom.var(20, 0.5)
        ]
        assert rl.binom.var(20, 0.5, pl.Series([0, 3])).to_list() == [
            rl.binom.var(20, 0.5, 0), rl.binom.var(20, 0.5, 3)
        ]

        # Input Violations
        assert rl.binom.var(pl.Series([20, None]), 0.5).to_list()[1] is None
        assert rl.binom.var(20, pl.Series([0.5, 1.1])).to_list()[1] is None
        assert rl.binom.var(pl.Series([20, -1]), 0.5).to_list()[1] is None
        assert rl.binom.var(20, 0.5, pl.Series([0, None])).to_list()[1] is None
        with pytest.raises(ValueError, match="lengths don't match"):
            rl.binom.var(pl.Series([20, 50, 5]), 0.5, pl.Series([0, 1]))

    def test_08(self):
        data = {"n": [20, 50], "p": [0.1, 0.5]}
        want = [rl.binom.var(20, 0.1), rl.binom.var(50, 0.5)]

        assert pl.DataFrame(data).with_columns(
            result = expr.stats.binom.var("n", "p"))["result"].to_list() == want

        assert (pl.LazyFrame(data)
            .select(result = expr.stats.binom.var("n", "p"))
            .collect())["result"].to_list() == want

        assert (pl.LazyFrame({"n": [20, None]})
            .select(result = expr.stats.binom.var("n", 0.1))
            .collect())["result"].to_list() == [rl.binom.var(20, 0.1), None]

#-----------------------------------------------------------------------------#
# ---- BINOM.STD(n, p, loc)
#-----------------------------------------------------------------------------#
class TestBinomStd:
    def test_01(self):
        ns = np.array([21, 20, 21, 20, 20, 20, 20, 20, 20, 20, 50, 100, 5])
        ps = np.array([0.5, 0.5, 0.5, 0.25, 0.25, 0.0, 1.0, 0.0, 1.0, 0.3, 0.33, 0.2, 0.5])
        locs = np.array([0, 0, 5, 0, 10, 0, 0, 5, 5, 0, 0, 0, 10])
        outs = np.array([rl.binom.std(int(n), p, int(loc)) for (n, p, loc) in zip(ns, ps, locs)])
        refs = sc.binom.std(ns, ps, locs)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
 
    def test_02(self):
        rng = np.random.RandomState(123)
        ns = rng.randint(1, 1000, 1000)
        ps = rng.uniform(0.0001, 0.9999, 1000)
        locs = rng.randint(-100, 100, 1000)
        outs = np.array([rl.binom.std(int(n), p, int(loc)) for (n, p, loc) in zip(ns, ps, locs)])
        refs = sc.binom.std(ns, ps, locs)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
 
    def test_03(self):
        ns = np.array([1000, 1000, 1000, 1000, 1000, 500, 1])
        ps = np.array([0.0, 1.0, 1e-6, 0.9999, 0.5, 0.333, 0.5])
        locs = np.array([0, 0, 0, 0, 0, -30, 7])
        outs = np.array([rl.binom.std(int(n), p, int(loc)) for (n, p, loc) in zip(ns, ps, locs)])
        refs = sc.binom.std(ns, ps, locs)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
 
    def test_04(self):
        for p in [-0.1, 1.1, float('inf'), float('nan')]:
            with pytest.raises(Exception):
                rl.binom.std(10, p)
 
    def test_05(self):
        for loc in ["abc", -0.1, 1.5, float('inf'), float('nan')]:
            with pytest.raises(Exception):
                rl.binom.std(10, 0.5, loc)
 
    def test_06(self):
        for n in [-1, -0.1, 1.5, "abc", float('inf'), float('nan')]:
            with pytest.raises(Exception):
                rl.binom.std(n, 0.5)

    def test_07(self):
        # Multiple Polars Series
        assert rl.binom.std(pl.Series([20, 50]), 0.5).to_list() == [
            rl.binom.std(20, 0.5), rl.binom.std(50, 0.5)
        ]
        assert rl.binom.std(20, pl.Series([0.1, 0.5])).to_list() == [
            rl.binom.std(20, 0.1), rl.binom.std(20, 0.5)
        ]
        assert rl.binom.std(20, 0.5, pl.Series([0, 3])).to_list() == [
            rl.binom.std(20, 0.5, 0), rl.binom.std(20, 0.5, 3)
        ]

        # Input Violations
        assert rl.binom.std(pl.Series([20, None]), 0.5).to_list()[1] is None
        assert rl.binom.std(20, pl.Series([0.5, 1.1])).to_list()[1] is None
        assert rl.binom.std(pl.Series([20, -1]), 0.5).to_list()[1] is None
        assert rl.binom.std(20, 0.5, pl.Series([0, None])).to_list()[1] is None
        with pytest.raises(ValueError, match="lengths don't match"):
            rl.binom.std(pl.Series([20, 50, 5]), 0.5, pl.Series([0, 1]))

    def test_08(self):
        data = {"n": [20, 50], "p": [0.1, 0.5]}
        want = [rl.binom.std(20, 0.1), rl.binom.std(50, 0.5)]

        assert pl.DataFrame(data).with_columns(
            result = expr.stats.binom.std("n", "p"))["result"].to_list() == want

        assert (pl.LazyFrame(data)
            .select(result = expr.stats.binom.std("n", "p"))
            .collect())["result"].to_list() == want

        assert (pl.LazyFrame({"n": [20, None]})
            .select(result = expr.stats.binom.std("n", 0.1))
            .collect())["result"].to_list() == [rl.binom.std(20, 0.1), None]

#-----------------------------------------------------------------------------#
# ---- BINOM.INTERVAL(confidence, n, p, loc)
#-----------------------------------------------------------------------------#
class TestBinomInterval:
    def test_01(self):
        confs = np.array([0.95, 0.90, 0.80, 0.95, 0.90, 0.99, 0.99, 0.95, 0.95, 0.90, 0.95, 0.95, 0.95])
        ns = np.array([20, 20, 5, 20, 20, 20, 20, 20, 20, 20, 50, 100, 5])
        ps = np.array([0.1, 0.75, 0.5, 0.1, 0.75, 0.0, 1.0, 0.0, 1.0, 0.3, 0.33, 0.2, 0.5])
        locs = np.array([0, 0, 0, 5, 10, 0, 0, 5, 5, 0, 0, 0, 10])
        assert all(
            rl.binom.interval(float(c), int(n), p, int(loc)) == sc.binom.interval(c, n, p, loc)
            for (c, n, p, loc) in zip(confs, ns, ps, locs)
        )
 
    def test_02(self):
        rng = np.random.RandomState(123)
        confs = rng.uniform(0.00001, 0.99999, 1000)
        ns = rng.randint(1, 1000, 1000)
        ps = rng.uniform(0.00001, 0.99999, 1000)
        locs = rng.randint(-100, 100, 1000)
        assert all(
            rl.binom.interval(float(c), int(n), p, int(loc)) == sc.binom.interval(c, n, p, loc)
            for (c, n, p, loc) in zip(confs, ns, ps, locs)
        )
 
    def test_03(self):
        confs = np.array([0.80, 0.99, 0.95, 0.90, 0.80, 0.99, 0.95])
        ns = np.array([1000, 1000, 1000, 500, 20, 20, 5])
        ps = np.array([1e-6, 1 - 1e-6, 0.5, 0.333, 0.0, 1.0, 0.5])
        locs = np.array([0, 0, 0, -30, 5, 5, 10])
        assert all(
            rl.binom.interval(float(c), int(n), p, int(loc)) == sc.binom.interval(c, n, p, loc)
            for (c, n, p, loc) in zip(confs, ns, ps, locs)
        )
 
    def test_04(self):
        for conf in [-0.1, 1.1, float('inf'), float('nan')]:
            with pytest.raises(Exception):
                rl.binom.interval(conf, 10, 0.5)
 
    def test_05(self):
        for p in [-0.1, 1.1, float('inf'), float('nan')]:
            with pytest.raises(Exception):
                rl.binom.interval(0.95, 10, p)
 
    def test_06(self):
        for loc in ["abc", -0.1, 1.5, float('inf'), float('nan')]:
            with pytest.raises(Exception):
                rl.binom.interval(0.95, 10, 0.5, loc)
 
    def test_07(self):
        for n in [-1, -0.1, 1.5, "abc", float('inf'), float('nan')]:
            with pytest.raises(Exception):
                rl.binom.interval(0.95, n, 0.5)

    def test_08(self):
        # All-scalar still returns a plain tuple of two ints
        assert rl.binom.interval(0.95, 20, 0.1) == (0, 5)

        # A Series argument turns it into a tuple of two Series
        lower, upper = rl.binom.interval(0.95, pl.Series([20, 5]), 0.1)
        assert isinstance(lower, pl.Series) and isinstance(upper, pl.Series)
        assert lower.dtype == pl.Int64 and upper.dtype == pl.Int64
        assert (lower[0], upper[0]) == rl.binom.interval(0.95, 20, 0.1)
        assert (lower[1], upper[1]) == rl.binom.interval(0.95, 5, 0.1)

        # Both halves carry the broadcast name
        lower, upper = rl.binom.interval(0.95, pl.Series("n", [20, 5]), 0.1)
        assert lower.name == "n" and upper.name == "n"

        # A null or a domain violation nulls both halves of that row
        lower, upper = rl.binom.interval(pl.Series([0.95, 1.5]), 20, 0.1)
        assert lower.to_list()[1] is None and upper.to_list()[1] is None
        lower, upper = rl.binom.interval(0.95, pl.Series([20, None]), 0.1)
        assert lower.to_list()[1] is None and upper.to_list()[1] is None

        # The scalar path stays strict
        with pytest.raises(Exception):
            rl.binom.interval(1.5, 20, 0.1)

        # Length of inputs mismatch
        with pytest.raises(ValueError, match="lengths don't match"):
            rl.binom.interval(0.95, pl.Series([20, 50, 5]), pl.Series([0.1, 0.2]))

    def test_09(self):
        data = {"n": [20, 5], "p": [0.1, 0.1]}
        lo_want = [rl.binom.interval(0.95, 20, 0.1)[0], rl.binom.interval(0.95, 5, 0.1)[0]]
        hi_want = [rl.binom.interval(0.95, 20, 0.1)[1], rl.binom.interval(0.95, 5, 0.1)[1]]

        # The expression is one struct column with `lower` / `upper`
        out = (pl.LazyFrame(data)
            .select(ci = expr.stats.binom.interval(0.95, "n", "p"))
            .collect())
        assert out["ci"].dtype == pl.Struct({"lower": pl.Int64, "upper": pl.Int64})
        assert out["ci"].struct.field("lower").to_list() == lo_want
        assert out["ci"].struct.field("upper").to_list() == hi_want

        # `unnest` gives two plain columns on a DataFrame
        out = (pl.DataFrame(data)
            .with_columns(ci = expr.stats.binom.interval(0.95, "n", "p"))
            .unnest("ci"))
        assert out.columns == ["n", "p", "lower", "upper"]
        assert out["lower"].to_list() == lo_want and out["upper"].to_list() == hi_want

        # Either bound can be taken on its own
        assert (pl.LazyFrame(data)
            .select(lo = expr.stats.binom.interval(0.95, "n", "p").struct.field("lower"))
            .collect())["lo"].to_list() == lo_want

        # A bad confidence nulls both fields of that row
        out = (pl.LazyFrame({"c": [0.95, 1.5]})
            .select(ci = expr.stats.binom.interval("c", 20, 0.1))
            .collect())
        assert out["ci"].struct.field("lower").to_list()[1] is None
        assert out["ci"].struct.field("upper").to_list()[1] is None
