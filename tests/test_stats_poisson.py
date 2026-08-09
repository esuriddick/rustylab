#-----------------------------------------------------------------------------#
# ---- INSTALLED MODULES
#-----------------------------------------------------------------------------#
import pytest
import polars as pl
from rustylab import expr, stats as rl
import numpy as np
import mpmath as mp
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
class TestPoissonExamples:
    def test_rvs(self):
        assert rl.poisson.rvs(3.5, 0, 5, 123).to_list() == [3, 3, 2, 1, 5]
        assert rl.poisson.rvs(0, 10, 3).to_list() == [10, 10, 10]
        assert rl.poisson.rvs(25, 0, 3, 123).to_list() == [18, 26, 30]

    def test_pmf(self):
        assert rl.poisson.pmf(3, 2, 0) == 0.1804470443154836
        assert rl.poisson.pmf(5, 4, 1) == 0.19536681481316456
        assert rl.poisson.pmf(0, 0, 0) == 1.0

    def test_cdf(self):
        assert rl.poisson.cdf(0, 1, 0) == 0.36787944117144245
        assert rl.poisson.cdf(-1, 1, 0) == 0.0
        assert rl.poisson.cdf(2, 1, 1) == 0.7357588823428846

    def test_sf(self):
        assert rl.poisson.sf(0, 1, 0) == 0.6321205588285577
        assert rl.poisson.sf(-1, 1, 0) == 1.0
        assert rl.poisson.sf(2, 1, 1) == 0.26424111765711533

    def test_ppf(self):
        assert rl.poisson.ppf(0.5, 1, 0) == 1.0
        assert rl.poisson.ppf(0.0, 1, 0) == 0.0
        assert rl.poisson.ppf(0.5, 1, 2) == 3.0

    def test_isf(self):
        assert rl.poisson.isf(0.5, 3.0) == 3.0
        assert rl.poisson.isf(0.1, 10.0) == 14.0
        assert rl.poisson.isf(0.01, 10.0, 5) == 23.0

    def test_median(self):
        assert rl.poisson.median(1) == 1
        assert rl.poisson.median(2) == 2
        assert rl.poisson.median(0, 5) == 5

    def test_mean(self):
        assert rl.poisson.mean(1.0, 0) == 1.0
        assert rl.poisson.mean(2.5, 3) == 5.5
        assert rl.poisson.mean(0.0, 5) == 5.0

    def test_var(self):
        assert rl.poisson.var(1.0, 0) == 1.0
        assert rl.poisson.var(2.5, 3) == 2.5
        assert rl.poisson.var(0.0, 5) == 0.0

    def test_std(self):
        assert rl.poisson.std(1.0, 0) == 1.0
        assert rl.poisson.std(2.5, 3) == 1.5811388300841898
        assert rl.poisson.std(0.0, 5) == 0.0

    def test_interval(self):
        assert rl.poisson.interval(0.95, 5.0) == (1.0, 10.0)
        assert rl.poisson.interval(0.99, 2.0, 1) == (1.0, 7.0)
        assert rl.poisson.interval(0.27, 6.0) == (5.0, 7.0)

#-----------------------------------------------------------------------------#
# ---- POLARS EXPRESSION CONTRACT
#-----------------------------------------------------------------------------#
class TestPoissonPolarsContract:
    def test_01(self):
        lf = pl.LazyFrame({"k": [1, 2, 3], "mu": [1.0, 5.0, 20.0]})
        out = lf.with_columns(
            pmf      = expr.stats.poisson.pmf("k", "mu"),
            cdf      = expr.stats.poisson.cdf("k", "mu"),
            sf       = expr.stats.poisson.sf("k", "mu"),
            ppf      = expr.stats.poisson.ppf(pl.lit(0.5), "mu"),
            isf      = expr.stats.poisson.isf(pl.lit(0.5), "mu"),
            median   = expr.stats.poisson.median("mu"),
            mean     = expr.stats.poisson.mean("mu"),
            var      = expr.stats.poisson.var("mu"),
            std      = expr.stats.poisson.std("mu"),
            rvs      = expr.stats.poisson.rvs("mu", random_state=1),
            interval = expr.stats.poisson.interval(pl.lit(0.95), "mu"),
        ).collect()
        assert out.height == 3

        # Unlike binom and bernoulli, Poisson's quantiles are Float64: `ppf` returns
        # +inf at q == 1 and `interval` rounds a float pair outwards, neither of
        # which an Int64 column could carry.
        assert out["interval"].dtype == pl.Struct({"lower": pl.Float64, "upper": pl.Float64})
        for name in ["median", "rvs"]:
            assert out[name].dtype == pl.Int64
        for name in ["pmf", "cdf", "sf", "ppf", "isf", "mean", "var", "std"]:
            assert out[name].dtype == pl.Float64

        # `loc` defaults to 0 everywhere and is broadcastable per row everywhere
        out = (pl.LazyFrame({"k": [1, 2], "mu": [5.0, 5.0], "loc": [0, 7]})
            .with_columns(
                pmf      = expr.stats.poisson.pmf("k", "mu", "loc"),
                ppf      = expr.stats.poisson.ppf(pl.lit(0.5), "mu", "loc"),
                median   = expr.stats.poisson.median("mu", "loc"),
                interval = expr.stats.poisson.interval(pl.lit(0.95), "mu", "loc"),
            ).collect())
        assert out["pmf"].to_list()      == [rl.poisson.pmf(1, 5.0, 0), rl.poisson.pmf(2, 5.0, 7)]
        assert out["ppf"].to_list()      == [rl.poisson.ppf(0.5, 5.0, 0), rl.poisson.ppf(0.5, 5.0, 7)]
        assert out["median"].to_list()   == [rl.poisson.median(5.0, 0), rl.poisson.median(5.0, 7)]
        assert out["interval"].struct.field("lower").to_list() == [
            rl.poisson.interval(0.95, 5.0, 0)[0], rl.poisson.interval(0.95, 5.0, 7)[0]
        ]

#-----------------------------------------------------------------------------#
# ---- POISSON.RVS(mu, loc, size, random_state)
#-----------------------------------------------------------------------------#
class TestPoissonRVS:
    def test_01(self):
        params = [
            (2,    0,  3,      123),
            (5,    0,  5,      999),
            (3,    5,  100,    42),
            (10.0, 0,  10,     123),
            (3.0,  0,  5000,   123),
            (1000, 0,  5000,   123),
            (20,   0,  2000,   123),
            (0.0,  0,  10,     123),
            (0.0,  5,  10,     123),
        ]
        for mu, loc, size, seed in params:
            out = rl.poisson.rvs(mu, loc, size, seed).to_numpy()
            assert len(out) == size
            assert all(isinstance(x, np.integer) for x in out)
            assert np.all(out >= loc)
            if mu == 0.0:
                assert np.array_equal(out, np.full(size, loc))
 
    def test_02(self):
        rng   = np.random.RandomState(11)
        mus   = rng.uniform(1.0, 100.0, 10)
        locs  = rng.randint(-100, 100, 10)
        seeds = rng.randint(0, 1_000_000, 10)
        n = 100000
 
        for mu, loc, seed in zip(mus, locs, seeds):
            out1 = rl.poisson.rvs(mu, int(loc), 50, int(seed)).to_numpy()
            out2 = rl.poisson.rvs(mu, int(loc), 50, int(seed)).to_numpy()
            assert np.array_equal(out1, out2)
 
        for mu, loc, seed in zip(mus, locs, seeds):
            samples = np.array(rl.poisson.rvs(mu, int(loc), n, int(seed)))
            se_mean = np.sqrt(mu / n)
            se_var  = np.sqrt((mu + 2 * mu ** 2) / n)
            assert abs(samples.mean() - (loc + mu)) < 6 * se_mean
            assert abs(samples.var() - mu) < 6 * se_var
 
    def test_03(self):
        params = [
            (1e-12, 0,       1000,   123),
            (1e6,   0,       1000,   123),
            (50.0,  10**9,   1000,   123),
            (50.0,  -10**9,  1000,   123),
            (0.0,   10**9,   100,    123),
            (10.0,  0,       500000, 123),
        ]
        for mu, loc, size, seed in params:
            out = rl.poisson.rvs(mu, loc, size, seed).to_numpy()
            assert len(out) == size
            assert np.all(out >= loc)
            if mu == 0.0:
                assert np.array_equal(out, np.full(size, loc))
 
    def test_04(self):
        for mu in [-0.1, -1.0, float('inf'), float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.poisson.rvs(mu, 0, 5)
 
    def test_05(self):
        for loc in ["abc"]:
            with pytest.raises(Exception):
                rl.poisson.rvs(5.0, loc, 5)
 
    def test_06(self):
        for size in [0, -1, -5, "abc"]:
            with pytest.raises(Exception):
                rl.poisson.rvs(5.0, 0, size)
 
    def test_07(self):
        for random_state in ["abc", -1, 1.5]:
            with pytest.raises(Exception):
                rl.poisson.rvs(5.0, 0, 5, random_state)

    def test_08(self):
        # The eager function is unchanged: scalar parameters, `size` draws. These are
        # the documented values, so they double as the guard on the sampler refactor
        # that lifted the draw out of the `par_chunks_mut` closure.
        assert rl.poisson.rvs(3.5, 0, 5, 123).to_list() == [3, 3, 2, 1, 5]
        assert rl.poisson.rvs(25, 0, 3, 123).to_list() == [18, 26, 30]
        assert rl.poisson.rvs(0, 10, 3).to_list() == [10, 10, 10]
        with pytest.raises(Exception):
            rl.poisson.rvs(pl.Series([1.0, 5.0]), 0)

        # The expression draws once per row, so the frame supplies the size
        out = (pl.LazyFrame({"mu": [5.0] * 7})
            .select(d = expr.stats.poisson.rvs("mu", random_state=123))
            .collect())
        assert out.height == 7
        assert out["d"].dtype == pl.Int64
        assert all(v >= 0 for v in out["d"].to_list())

        # Same seed, same values
        again = (pl.LazyFrame({"mu": [5.0] * 7})
            .select(d = expr.stats.poisson.rvs("mu", random_state=123))
            .collect())
        assert again["d"].to_list() == out["d"].to_list()

        # Documented divergence: the expression is keyed by row index and the eager
        # form walks a sequential stream, so the same seed gives different values
        assert (pl.LazyFrame({"mu": [5.0] * 200})
            .select(d = expr.stats.poisson.rvs("mu", random_state=123))
            .collect())["d"].to_list() != rl.poisson.rvs(5.0, 0, 200, 123).to_list()

    def test_09(self):
        # Engine invariance - the reason the draw is keyed by row index
        lf = pl.LazyFrame({"mu": [5.0] * 100_000})
        e = expr.stats.poisson.rvs("mu", random_state=123)
        a = lf.select(d = e).collect(engine="in-memory")["d"].to_list()
        b = lf.select(d = e).collect(engine="streaming")["d"].to_list()
        assert a == b

        # A per-call stream would emit identical morsels
        assert a[:62_500] != a[62_500:]

        # Slicing is stable
        assert lf.select(d = e).head(3).collect()["d"].to_list() == a[:3]

        # A row's draw travels with the row: reversing the frame permutes the
        # results, it does not redraw them
        df = pl.DataFrame({"mu": [5.0] * 50}).with_row_index("i")
        f = df.with_columns(d = expr.stats.poisson.rvs("mu", random_state=7, index="i"))
        g = df.reverse().with_columns(d = expr.stats.poisson.rvs("mu", random_state=7, index="i"))
        assert g.sort("i")["d"].to_list() == f["d"].to_list()

        # Case A (mu >= 10) is a rejection sampler with an unbounded inner loop, so it
        # gets the same invariance check as Case B above
        lf = pl.LazyFrame({"mu": [50.0] * 100_000})
        e = expr.stats.poisson.rvs("mu", random_state=321)
        assert lf.select(d = e).collect(engine="in-memory")["d"].to_list() == \
               lf.select(d = e).collect(engine="streaming")["d"].to_list()

    def test_10(self):
        # Per-row parameters, including `loc`, and both sampler branches in one column
        out = (pl.LazyFrame({"mu": [2.0, 50.0], "loc": [0, 100]})
            .select(d = expr.stats.poisson.rvs("mu", "loc", random_state=99))
            .collect())["d"].to_list()
        assert out[0] >= 0
        assert out[1] >= 100

        # The Case A / Case B boundary is mu == 10.0; a column straddling it must not
        # leak one branch's constants into the other row
        out = (pl.LazyFrame({"mu": [9.999999, 10.0, 10.000001]})
            .select(d = expr.stats.poisson.rvs("mu", random_state=17))
            .collect())["d"].to_list()
        assert all(v >= 0 for v in out)

        # mu == 0.0 is degenerate and `rvs_at` has no branch for it: Case B's p0 is
        # exactly 1.0 and rng.f64() is drawn from [0; 1), so every row must be `loc`
        assert (pl.LazyFrame({"mu": [0.0] * 32})
            .select(d = expr.stats.poisson.rvs("mu", 7, random_state=5))
            .collect())["d"].to_list() == [7] * 32

        # Nulls and domain violations null the row
        out = (pl.LazyFrame({"mu": [5.0, None, -1.0, float("inf"), float("nan")]})
            .select(d = expr.stats.poisson.rvs("mu", random_state=1))
            .collect())["d"].to_list()
        assert out[0] is not None
        assert out[1] is None
        assert out[2] is None
        assert out[3] is None
        assert out[4] is None

        # All-literal parameters still produce one draw per row, because the default
        # index supplies the length
        assert (pl.LazyFrame({"anything": [0] * 4})
            .select(d = expr.stats.poisson.rvs(5.0, random_state=1))
            .collect()).height == 4

        # Distributional sanity, mirroring test_02, on both branches
        n_draws = 100_000
        for mu in [3.0, 25.0]:
            vals = (pl.LazyFrame({"mu": [mu] * n_draws})
                .select(d = expr.stats.poisson.rvs("mu", random_state=2024))
                .collect())["d"]
            se_mean = (mu / n_draws) ** 0.5
            se_var  = ((mu + 2 * mu ** 2) / n_draws) ** 0.5
            assert abs(vals.mean() - mu) < 6 * se_mean
            assert abs(vals.var() - mu) < 6 * se_var

    def test_11(self):
        # Documented caveat: `pl.int_range(pl.len())` restarts at 0 inside each group,
        # so a fixed seed repeats the same draws in every group
        df = pl.DataFrame({"g": ["a"] * 50 + ["b"] * 50, "mu": [5.0] * 100})
        d = df.with_columns(
            d = expr.stats.poisson.rvs("mu", random_state=5).over("g"))["d"].to_list()
        assert d[:50] == d[50:]

        d = (df.group_by("g", maintain_order=True)
            .agg(expr.stats.poisson.rvs("mu", random_state=5)))["mu"].to_list()
        assert d[0] == d[1]

        # ... and it is not a property of the seed: an unseeded expression draws one
        # base seed per call, and the call is flat, so the groups still coincide
        d = df.with_columns(
            d = expr.stats.poisson.rvs("mu").over("g"))["d"].to_list()
        assert d[:50] == d[50:]

        # ... and a global row index is the documented fix
        d = (df.with_row_index("i")
            .with_columns(d = expr.stats.poisson.rvs("mu", random_state=5, index="i").over("g"))
            )["d"].to_list()
        assert d[:50] != d[50:]

        # Documented caveat: independent columns need distinct seeds
        out = pl.DataFrame({"mu": [5.0] * 100}).with_columns(
            x = expr.stats.poisson.rvs("mu", random_state=1),
            y = expr.stats.poisson.rvs("mu", random_state=2),
        )
        assert out["x"].to_list() != out["y"].to_list()

    def test_12(self):
        # The expression must accept the same seeds the eager form does, which means
        # the whole u64 range has to survive the pickled kwargs boundary
        for random_state in [0, 2**53, 2**63 - 1, 2**63, 2**64 - 1]:
            out = (pl.LazyFrame({"mu": [5.0] * 4})
                .select(d = expr.stats.poisson.rvs("mu", random_state=random_state))
                .collect())
            assert out.height == 4
            assert all(v >= 0 for v in out["d"].to_list())

        # Seeds either side of the signed boundary stay distinct
        def draw(random_state):
            return (pl.LazyFrame({"mu": [5.0] * 50})
                .select(d = expr.stats.poisson.rvs("mu", random_state=random_state))
                .collect())["d"].to_list()
        assert draw(2**63 - 1) != draw(2**63)

        # Rejected the same way the eager form rejects them, and on the Python side
        for random_state in ["abc", -1, 1.5, 2**64]:
            with pytest.raises(Exception):
                expr.stats.poisson.rvs("mu", random_state=random_state)

#-----------------------------------------------------------------------------#
# ---- POISSON.PMF(k, mu, loc)
#-----------------------------------------------------------------------------#
def poisson_pmf_exact(k, mu, loc=0):
        ks = k - loc
        if ks < 0:
            return 0.0
        mu = mp.mpf(mu)
        if mu == 0:
            return 1.0 if ks == 0 else 0.0
        return float(mu ** ks * mp.e ** (-mu) / mp.factorial(ks))

class TestPoissonPMF:
    def test_01(self):
        ks   = np.array([0,   0,   1,   3,   10,  20,  50,  100, 0,    5,    300,  5,    900,  171,  171,  5,   100,  170])
        mus  = np.array([0.0, 1.0, 0.0, 2.0, 5.0, 20., 30., 80., 0.0,  0.1,  250., 1e-12,900., 200., 300., 3.0, 50.,  70.])
        locs = np.array([0,   0,   0,   0,   0,   0,   0,   0,   0,    0,    0,    0,    0,    0,    0,    2,   50,   100])
        outs = np.array([rl.poisson.pmf(int(k), mu, int(loc)) for (k, mu, loc) in zip(ks, mus, locs)])
        refs = sc.poisson.pmf(ks, mus, locs)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
 
    def test_02(self):
        rng  = np.random.RandomState(123)
        mus  = rng.uniform(0.1, 500.0, 1000)
        locs = rng.randint(-500, 500, 1000)
        ks   = np.array([rng.randint(loc, loc + int(mu) + 50) for (mu, loc) in zip(mus, locs)])
        outs = np.array([rl.poisson.pmf(int(k), mu, int(loc)) for (k, mu, loc) in zip(ks, mus, locs)])
        refs = sc.poisson.pmf(ks, mus, locs)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
 
    def test_03(self):
        ks   = np.array([0,    1000, 500,  0,    5,    100,  900,  171,  300])
        mus  = np.array([1e-12,1e3,  500., 1e6,  1e-6, 1e-12,900., 200., 250.])
        locs = np.array([0,    0,    0,    0,    0,    0,    0,    0,    0])
        outs = np.array([rl.poisson.pmf(int(k), mu, int(loc)) for (k, mu, loc) in zip(ks, mus, locs)])
        refs = np.array([poisson_pmf_exact(int(k), mu, int(loc)) for (k, mu, loc) in zip(ks, mus, locs)])
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
 
    def test_04(self):
        for mu in [-0.1, -1.0, float('inf'), float('nan')]:
            with pytest.raises(Exception):
                rl.poisson.pmf(5, mu)
 
    def test_05(self):
        for loc in [-0.1, 1.5, 0.02, "abc", float('inf'), float('nan')]:
            with pytest.raises(Exception):
                rl.poisson.pmf(5, 1.0, loc)
 
    def test_06(self):
        for k in [-0.1, 1.5, 0.02, float('inf'), float('nan')]:
            with pytest.raises(Exception):
                rl.poisson.pmf(k, 1.0)

    def test_07(self):
        # Multiple Polars Series
        assert rl.poisson.pmf(pl.Series([3, 4]), 2.0).to_list() == [
            rl.poisson.pmf(3, 2.0), rl.poisson.pmf(4, 2.0)
        ]
        assert rl.poisson.pmf(3, pl.Series([2.0, 5.0])).to_list() == [
            rl.poisson.pmf(3, 2.0), rl.poisson.pmf(3, 5.0)
        ]
        assert rl.poisson.pmf(pl.Series([3, 4]), pl.Series([2.0, 5.0]), pl.Series([0, 1])).to_list() == [
            rl.poisson.pmf(3, 2.0, 0), rl.poisson.pmf(4, 5.0, 1)
        ]
        assert rl.poisson.pmf(pl.Series([3, 4]), 2.0, pl.Series([0, 1])).to_list() == [
            rl.poisson.pmf(3, 2.0, 0), rl.poisson.pmf(4, 2.0, 1)
        ]

        # A length-1 Series broadcasts like a scalar
        assert rl.poisson.pmf(pl.Series([3, 4]), pl.Series([2.0])).to_list() == [
            rl.poisson.pmf(3, 2.0), rl.poisson.pmf(4, 2.0)
        ]

        # The result is named after the first Series argument
        assert rl.poisson.pmf(pl.Series("k", [3, 4]), 2.0).name == "k"
        assert rl.poisson.pmf(3, pl.Series("mu", [2.0, 5.0])).name == "mu"

        # A DataFrame column is just a Series
        df = pl.DataFrame({"k": [3, 4], "mu": [2.0, 5.0]})
        assert rl.poisson.pmf(df["k"], df["mu"]).to_list() == [
            rl.poisson.pmf(3, 2.0), rl.poisson.pmf(4, 5.0)
        ]

        # Input Violations
        assert rl.poisson.pmf(pl.Series([3, None]), 2.0).to_list()[1] is None
        assert rl.poisson.pmf(3, pl.Series([2.0, None])).to_list()[1] is None
        assert rl.poisson.pmf(3, 2.0, pl.Series([0, None])).to_list()[1] is None
        assert all(x is None for x in rl.poisson.pmf(pl.Series([None, None]), 2.0).to_list())
        assert rl.poisson.pmf(3, pl.Series([2.0, -1.0])).to_list()[1] is None          # mu negative
        assert rl.poisson.pmf(3, pl.Series([2.0, float("inf")])).to_list()[1] is None  # mu not finite
        assert rl.poisson.pmf(3, pl.Series([2.0, float("nan")])).to_list()[1] is None
        assert rl.poisson.pmf(pl.Series([3.0, 3.5]), 2.0).to_list()[1] is None         # k not integral
        assert rl.poisson.pmf(3, 2.0, pl.Series([0.0, 0.5])).to_list()[1] is None      # loc not integral

        # A whole float is a valid integer parameter, it is not truncated away
        assert rl.poisson.pmf(pl.Series([3.0]), 2.0).to_list() == [rl.poisson.pmf(3, 2.0)]

        # The Poisson support has no upper edge, so a large `k` is a value and not a
        # violation - and below `loc` the PMF is 0.0, also a value
        assert rl.poisson.pmf(pl.Series([-1, 3]), 2.0).to_list()[0] == 0.0
        assert rl.poisson.pmf(pl.Series([3, 4]), 2.0, 10).to_list() == [0.0, 0.0]
        assert rl.poisson.pmf(pl.Series([1000]), 2.0).to_list() == [rl.poisson.pmf(1000, 2.0)]

        # The scalar path stays strict where the Series path nulls
        with pytest.raises(Exception):
            rl.poisson.pmf(3, -1.0)

        # Length of inputs mismatch
        with pytest.raises(ValueError, match="lengths don't match"):
            rl.poisson.pmf(pl.Series([1, 2, 3]), pl.Series([2.0, 5.0]))

    def test_08(self):
        data = {"k": [3, 4], "mu": [2.0, 5.0]}
        want = [rl.poisson.pmf(3, 2.0), rl.poisson.pmf(4, 5.0)]

        # Polars DataFrame
        out = pl.DataFrame(data).with_columns(result = expr.stats.poisson.pmf("k", "mu"))
        assert out.columns == ["k", "mu", "result"]
        assert out["result"].to_list() == want

        # Polars LazyFrame
        assert (pl.LazyFrame(data)
            .select(result = expr.stats.poisson.pmf(pl.col("k"), pl.col("mu")))
            .collect())["result"].to_list() == want

        # Literals broadcast against columns
        assert (pl.LazyFrame({"k": [3, 4]})
            .select(result = expr.stats.poisson.pmf("k", 2.0))
            .collect())["result"].to_list() == [rl.poisson.pmf(3, 2.0), rl.poisson.pmf(4, 2.0)]

        # `loc` defaults to 0 and is broadcastable per row
        assert (pl.LazyFrame({"k": [3, 4], "loc": [0, 1]})
            .select(result = expr.stats.poisson.pmf("k", 2.0, "loc"))
            .collect())["result"].to_list() == [rl.poisson.pmf(3, 2.0), rl.poisson.pmf(4, 2.0, 1)]

        # A bad row nulls that row rather than aborting the query
        assert (pl.LazyFrame({"mu": [2.0, -1.0, None]})
            .select(result = expr.stats.poisson.pmf(3, "mu"))
            .collect())["result"].to_list() == [rl.poisson.pmf(3, 2.0), None, None]

        # The streaming engine agrees with the in-memory one
        lf = pl.LazyFrame({"k": list(range(50))}).select(result = expr.stats.poisson.pmf("k", 20.0))
        assert lf.collect(engine="streaming")["result"].to_list() == \
               lf.collect(engine="in-memory")["result"].to_list()

#-----------------------------------------------------------------------------#
# ---- POISSON.CDF(k, mu, loc)
#-----------------------------------------------------------------------------#
class TestPoissonCDF:
    def test_01(self):
        ks   = np.array([0,   0,   1,   2,   5,   10,  100, 0,    1,   10,   300,  5,    900,  171,  171,  5,   100,  170])
        mus  = np.array([0.0, 1.0, 0.0, 2.0, 5.0, 10., 100.,0.0,  0.0, 1e-12,300., 1000.,1000.,200., 300., 3.0, 200., 300.])
        locs = np.array([0,   0,   0,   0,   0,   0,   0,   0,    0,   0,    0,    0,    0,    0,    0,    2,   50,   100])
        outs = np.array([rl.poisson.cdf(int(k), mu, int(loc)) for (k, mu, loc) in zip(ks, mus, locs)])
        refs = sc.poisson.cdf(ks, mus, locs)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
 
    def test_02(self):
        rng  = np.random.RandomState(123)
        mus  = rng.uniform(0.1, 500.0, 1000)
        locs = rng.randint(-500, 500, 1000)
        ks   = np.array([rng.randint(loc, loc + int(mu) + 50) for (mu, loc) in zip(mus, locs)])
        outs = np.array([rl.poisson.cdf(int(k), mu, int(loc)) for (k, mu, loc) in zip(ks, mus, locs)])
        refs = sc.poisson.cdf(ks, mus, locs)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
 
    def test_03(self):
        ks   = np.array([0,    1000, 500,  0,    5,    10,   900,  171,  300,  0,   20])
        mus  = np.array([1e-12,1e3,  500., 1e6,  1e-6, 1e-12,900., 200., 300., 0.0, 20.])
        locs = np.array([0,    0,    0,    0,    0,    0,    0,    0,    0,    0,   0])
        outs = np.array([rl.poisson.cdf(int(k), mu, int(loc)) for (k, mu, loc) in zip(ks, mus, locs)])
        refs = sc.poisson.cdf(ks, mus, locs)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
 
    def test_04(self):
        for mu in [-0.1, -1.0, float('inf'), float('nan')]:
            with pytest.raises(Exception):
                rl.poisson.cdf(5, mu)
 
    def test_05(self):
        for loc in [-0.1, 1.5, 0.02, "abc", float('inf'), float('nan')]:
            with pytest.raises(Exception):
                rl.poisson.cdf(5, 1.0, loc)
 
    def test_06(self):
        for k in [-0.1, 1.5, 0.02, float('inf'), float('nan')]:
            with pytest.raises(Exception):
                rl.poisson.cdf(k, 1.0)

    def test_07(self):
        # Multiple Polars Series
        assert rl.poisson.cdf(pl.Series([3, 4]), 2.0).to_list() == [
            rl.poisson.cdf(3, 2.0), rl.poisson.cdf(4, 2.0)
        ]
        assert rl.poisson.cdf(3, pl.Series([2.0, 5.0])).to_list() == [
            rl.poisson.cdf(3, 2.0), rl.poisson.cdf(3, 5.0)
        ]
        assert rl.poisson.cdf(pl.Series([3, 4]), pl.Series([2.0, 5.0]), pl.Series([0, 1])).to_list() == [
            rl.poisson.cdf(3, 2.0, 0), rl.poisson.cdf(4, 5.0, 1)
        ]

        # A length-1 Series broadcasts like a scalar, and the result is named after
        # the first Series argument
        assert rl.poisson.cdf(pl.Series([3, 4]), pl.Series([2.0])).to_list() == [
            rl.poisson.cdf(3, 2.0), rl.poisson.cdf(4, 2.0)
        ]
        assert rl.poisson.cdf(pl.Series("k", [3, 4]), 2.0).name == "k"

        # A DataFrame column is just a Series
        df = pl.DataFrame({"k": [3, 4], "mu": [2.0, 5.0]})
        assert rl.poisson.cdf(df["k"], df["mu"]).to_list() == [
            rl.poisson.cdf(3, 2.0), rl.poisson.cdf(4, 5.0)
        ]

        # Input Violations
        assert rl.poisson.cdf(pl.Series([3, None]), 2.0).to_list()[1] is None
        assert rl.poisson.cdf(3, pl.Series([2.0, None])).to_list()[1] is None
        assert rl.poisson.cdf(3, pl.Series([2.0, -1.0])).to_list()[1] is None
        assert rl.poisson.cdf(3, pl.Series([2.0, float("inf")])).to_list()[1] is None
        assert rl.poisson.cdf(pl.Series([3.0, 3.5]), 2.0).to_list()[1] is None

        # Both edges of the support are values, not violations
        assert rl.poisson.cdf(pl.Series([-1, 3]), 2.0).to_list()[0] == 0.0
        assert rl.poisson.cdf(pl.Series([1000]), 2.0).to_list() == [1.0]

        # The scalar path stays strict where the Series path nulls
        with pytest.raises(Exception):
            rl.poisson.cdf(3, -1.0)

        # Length of inputs mismatch
        with pytest.raises(ValueError, match="lengths don't match"):
            rl.poisson.cdf(pl.Series([1, 2, 3]), pl.Series([2.0, 5.0]))

    def test_08(self):
        data = {"k": [3, 4], "mu": [2.0, 5.0]}
        want = [rl.poisson.cdf(3, 2.0), rl.poisson.cdf(4, 5.0)]

        out = pl.DataFrame(data).with_columns(result = expr.stats.poisson.cdf("k", "mu"))
        assert out["result"].dtype == pl.Float64
        assert out["result"].to_list() == want

        assert (pl.LazyFrame(data)
            .select(result = expr.stats.poisson.cdf("k", "mu"))
            .collect())["result"].to_list() == want

        assert (pl.LazyFrame({"k": [3, 4], "loc": [0, 1]})
            .select(result = expr.stats.poisson.cdf("k", 2.0, "loc"))
            .collect())["result"].to_list() == [rl.poisson.cdf(3, 2.0), rl.poisson.cdf(4, 2.0, 1)]

        assert (pl.LazyFrame({"mu": [2.0, -1.0, None]})
            .select(result = expr.stats.poisson.cdf(3, "mu"))
            .collect())["result"].to_list() == [rl.poisson.cdf(3, 2.0), None, None]

        # CDF and SF must still sum to 1 row-by-row when evaluated as two plugins
        out = (pl.LazyFrame({"k": list(range(50))})
            .select(
                c = expr.stats.poisson.cdf("k", 20.0),
                s = expr.stats.poisson.sf("k", 20.0),
            ).collect())
        assert all(abs(c + s - 1.0) < 1e-12 for c, s in zip(out["c"], out["s"]))

        lf = pl.LazyFrame({"k": list(range(50))}).select(result = expr.stats.poisson.cdf("k", 20.0))
        assert lf.collect(engine="streaming")["result"].to_list() == \
               lf.collect(engine="in-memory")["result"].to_list()

#-----------------------------------------------------------------------------#
# ---- POISSON.SF(k, mu, loc)
#-----------------------------------------------------------------------------#
class TestPoissonSF:
    def test_01(self):
        ks   = np.array([0,   0,   1,   2,   5,   10,  100, 0,    1,   10,   300,  5,    900,  171,  171,  5,   100,  170])
        mus  = np.array([0.0, 1.0, 0.0, 2.0, 5.0, 10., 100.,0.0,  0.0, 1e-12,300., 1000.,1000.,200., 300., 3.0, 200., 300.])
        locs = np.array([0,   0,   0,   0,   0,   0,   0,   0,    0,   0,    0,    0,    0,    0,    0,    2,   50,   100])
        outs = np.array([rl.poisson.sf(int(k), mu, int(loc)) for (k, mu, loc) in zip(ks, mus, locs)])
        refs = sc.poisson.sf(ks, mus, locs)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
 
    def test_02(self):
        rng  = np.random.RandomState(123)
        mus  = rng.uniform(0.1, 500.0, 1000)
        locs = rng.randint(-500, 500, 1000)
        ks   = np.array([rng.randint(loc, loc + int(mu) + 50) for (mu, loc) in zip(mus, locs)])
        outs = np.array([rl.poisson.sf(int(k), mu, int(loc)) for (k, mu, loc) in zip(ks, mus, locs)])
        refs = sc.poisson.sf(ks, mus, locs)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
 
    def test_03(self):
        ks   = np.array([0,    1,    1000, 500,  0,    5,    10,   900,  171,  300,  0,   20])
        mus  = np.array([1e-12,1e-4, 1e3,  500., 1e6,  1e-6, 1e-12,900., 200., 300., 0.0, 20.])
        locs = np.array([0,    0,    0,    0,    0,    0,    0,    0,    0,    0,    0,   0])
        outs = np.array([rl.poisson.sf(int(k), mu, int(loc)) for (k, mu, loc) in zip(ks, mus, locs)])
        refs = sc.poisson.sf(ks, mus, locs)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
 
    def test_04(self):
        for mu in [-0.1, -1.0, float('inf'), float('nan')]:
            with pytest.raises(Exception):
                rl.poisson.sf(5, mu)
 
    def test_05(self):
        for loc in [-0.1, 1.5, 0.02, "abc", float('inf'), float('nan')]:
            with pytest.raises(Exception):
                rl.poisson.sf(5, 1.0, loc)
 
    def test_06(self):
        for k in [-0.1, 1.5, 0.02, float('inf'), float('nan')]:
            with pytest.raises(Exception):
                rl.poisson.sf(k, 1.0)

    def test_07(self):
        # Multiple Polars Series
        assert rl.poisson.sf(pl.Series([3, 4]), 2.0).to_list() == [
            rl.poisson.sf(3, 2.0), rl.poisson.sf(4, 2.0)
        ]
        assert rl.poisson.sf(3, pl.Series([2.0, 5.0])).to_list() == [
            rl.poisson.sf(3, 2.0), rl.poisson.sf(3, 5.0)
        ]
        assert rl.poisson.sf(pl.Series([3, 4]), pl.Series([2.0, 5.0]), pl.Series([0, 1])).to_list() == [
            rl.poisson.sf(3, 2.0, 0), rl.poisson.sf(4, 5.0, 1)
        ]

        # A length-1 Series broadcasts like a scalar, and the result is named after
        # the first Series argument
        assert rl.poisson.sf(pl.Series([3, 4]), pl.Series([2.0])).to_list() == [
            rl.poisson.sf(3, 2.0), rl.poisson.sf(4, 2.0)
        ]
        assert rl.poisson.sf(pl.Series("k", [3, 4]), 2.0).name == "k"

        # A DataFrame column is just a Series
        df = pl.DataFrame({"k": [3, 4], "mu": [2.0, 5.0]})
        assert rl.poisson.sf(df["k"], df["mu"]).to_list() == [
            rl.poisson.sf(3, 2.0), rl.poisson.sf(4, 5.0)
        ]

        # Input Violations
        assert rl.poisson.sf(pl.Series([3, None]), 2.0).to_list()[1] is None
        assert rl.poisson.sf(3, pl.Series([2.0, None])).to_list()[1] is None
        assert rl.poisson.sf(3, pl.Series([2.0, -1.0])).to_list()[1] is None
        assert rl.poisson.sf(3, pl.Series([2.0, float("inf")])).to_list()[1] is None
        assert rl.poisson.sf(pl.Series([3.0, 3.5]), 2.0).to_list()[1] is None

        # Both edges of the support are values, not violations
        assert rl.poisson.sf(pl.Series([-1, 3]), 2.0).to_list()[0] == 1.0
        assert rl.poisson.sf(pl.Series([1000]), 2.0).to_list() == [rl.poisson.sf(1000, 2.0)]

        # The scalar path stays strict where the Series path nulls
        with pytest.raises(Exception):
            rl.poisson.sf(3, -1.0)

        # Length of inputs mismatch
        with pytest.raises(ValueError, match="lengths don't match"):
            rl.poisson.sf(pl.Series([1, 2, 3]), pl.Series([2.0, 5.0]))

    def test_08(self):
        data = {"k": [3, 4], "mu": [2.0, 5.0]}
        want = [rl.poisson.sf(3, 2.0), rl.poisson.sf(4, 5.0)]

        out = pl.DataFrame(data).with_columns(result = expr.stats.poisson.sf("k", "mu"))
        assert out["result"].dtype == pl.Float64
        assert out["result"].to_list() == want

        assert (pl.LazyFrame(data)
            .select(result = expr.stats.poisson.sf("k", "mu"))
            .collect())["result"].to_list() == want

        assert (pl.LazyFrame({"k": [3, 4], "loc": [0, 1]})
            .select(result = expr.stats.poisson.sf("k", 2.0, "loc"))
            .collect())["result"].to_list() == [rl.poisson.sf(3, 2.0), rl.poisson.sf(4, 2.0, 1)]

        assert (pl.LazyFrame({"mu": [2.0, -1.0, None]})
            .select(result = expr.stats.poisson.sf(3, "mu"))
            .collect())["result"].to_list() == [rl.poisson.sf(3, 2.0), None, None]

#-----------------------------------------------------------------------------#
# ---- POISSON.PPF(q, mu, loc)
#-----------------------------------------------------------------------------#
class TestPoissonPPF:
    def test_01(self):
        qs   = np.array([0.5,  0.5,  0.5,  0.75, 0.123456789, 0.999999, 0.000001, 0.95, 0.99, 0.01, 0.5])
        mus  = np.array([1.0,  5.0,  0.0,  1.0,  5.0,         100.,     100.,      1.0,  1.0,  1.0,  300.])
        locs = np.array([0,    0,    0,    0,    0,            0,        0,         0,    0,    0,    100])
        outs = np.array([rl.poisson.ppf(q, mu, int(loc)) for (q, mu, loc) in zip(qs, mus, locs)])
        refs = sc.poisson.ppf(qs, mus, locs)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
        assert rl.poisson.ppf(0.0, 1.0, 0) == 0
        assert rl.poisson.ppf(0.0, 10.0, 5) == 5
 
    def test_02(self):
        rng  = np.random.RandomState(123)
        qs   = rng.uniform(0.000001, 0.999999, 1000)
        mus  = rng.uniform(0.1, 500.0, 1000)
        locs = rng.randint(-100, 100, 1000)
        outs = np.array([rl.poisson.ppf(float(q), mu, int(loc)) for (q, mu, loc) in zip(qs, mus, locs)])
        refs = sc.poisson.ppf(qs, mus, locs)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
 
    def test_03(self):
        qs   = np.array([1e-12, 1 - 1e-12, 0.5,  0.999999, 0.000001, 0.123456789, 0.75,  0.5])
        mus  = np.array([1e3,   1e3,        1e3,  100.,     100.,     500.,        1e6,   1e-12])
        locs = np.array([0,     0,          0,    0,        0,        0,           -50,   0])
        outs = np.array([rl.poisson.ppf(float(q), mu, int(loc)) for (q, mu, loc) in zip(qs, mus, locs)])
        refs = sc.poisson.ppf(qs, mus, locs)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
        assert np.isinf(rl.poisson.ppf(1.0, 20., 0))
 
    def test_04(self):
        for q in [-0.1, 1.1, float('inf'), float('nan')]:
            with pytest.raises(Exception):
                rl.poisson.ppf(q, 1.0, 0)
 
    def test_05(self):
        for mu in [-0.1, -1.0, float('inf'), float('nan')]:
            with pytest.raises(Exception):
                rl.poisson.ppf(0.5, mu, 0)
 
    def test_06(self):
        for loc in ["abc", -0.1, 1.5, float('inf'), float('nan')]:
            with pytest.raises(Exception):
                rl.poisson.ppf(0.5, 1.0, loc)

    def test_07(self):
        # Multiple Polars Series - and the dtype is Float64, not Int64 as in binom
        out = rl.poisson.ppf(pl.Series([0.5, 0.9]), 5.0)
        assert out.dtype == pl.Float64
        assert out.to_list() == [rl.poisson.ppf(0.5, 5.0), rl.poisson.ppf(0.9, 5.0)]
        assert rl.poisson.ppf(0.5, pl.Series([1.0, 5.0])).to_list() == [
            rl.poisson.ppf(0.5, 1.0), rl.poisson.ppf(0.5, 5.0)
        ]
        assert rl.poisson.ppf(0.5, 5.0, pl.Series([0, 7])).to_list() == [
            rl.poisson.ppf(0.5, 5.0, 0), rl.poisson.ppf(0.5, 5.0, 7)
        ]

        # The result is named after the first Series argument
        assert rl.poisson.ppf(pl.Series("q", [0.5, 0.9]), 5.0).name == "q"

        # q == 1.0 is +inf, which a Float64 column carries and an Int64 one could not
        assert np.isinf(rl.poisson.ppf(pl.Series([0.5, 1.0]), 5.0).to_list()[1])

        # Input Violations
        assert rl.poisson.ppf(pl.Series([0.5, None]), 5.0).to_list()[1] is None
        assert rl.poisson.ppf(pl.Series([0.5, 1.1]), 5.0).to_list()[1] is None
        assert rl.poisson.ppf(pl.Series([0.5, -0.1]), 5.0).to_list()[1] is None
        assert rl.poisson.ppf(pl.Series([0.5, float("nan")]), 5.0).to_list()[1] is None
        assert rl.poisson.ppf(0.5, pl.Series([5.0, -1.0])).to_list()[1] is None
        assert rl.poisson.ppf(0.5, pl.Series([5.0, float("inf")])).to_list()[1] is None
        with pytest.raises(Exception):
            rl.poisson.ppf(1.1, 5.0)

        # Length of inputs mismatch
        with pytest.raises(ValueError, match="lengths don't match"):
            rl.poisson.ppf(pl.Series([0.1, 0.5, 0.9]), pl.Series([5.0, 5.0]))

    def test_08(self):
        data = {"q": [0.5, 0.9], "mu": [5.0, 20.0]}
        want = [rl.poisson.ppf(0.5, 5.0), rl.poisson.ppf(0.9, 20.0)]

        out = pl.DataFrame(data).with_columns(result = expr.stats.poisson.ppf("q", "mu"))
        assert out["result"].dtype == pl.Float64
        assert out["result"].to_list() == want

        assert (pl.LazyFrame(data)
            .select(result = expr.stats.poisson.ppf("q", "mu"))
            .collect())["result"].to_list() == want

        # +inf survives the plugin boundary as a value, it is not turned into a null
        out = (pl.LazyFrame({"q": [0.5, 1.0, 1.1, None]})
            .select(result = expr.stats.poisson.ppf("q", 5.0))
            .collect())["result"].to_list()
        assert out[0] == rl.poisson.ppf(0.5, 5.0)
        assert np.isinf(out[1])
        assert out[2] is None
        assert out[3] is None

        # `ppf` inverts `cdf` inside a single query
        out = (pl.LazyFrame({"k": list(range(1, 40))})
            .select(k = pl.col("k"), c = expr.stats.poisson.cdf("k", 20.0))
            .select(k = pl.col("k"), back = expr.stats.poisson.ppf("c", 20.0))
            .collect())
        assert out["back"].to_list() == [float(k) for k in out["k"].to_list()]

        lf = pl.LazyFrame({"q": [i / 100 for i in range(1, 100)]}) \
            .select(result = expr.stats.poisson.ppf("q", 20.0))
        assert lf.collect(engine="streaming")["result"].to_list() == \
               lf.collect(engine="in-memory")["result"].to_list()

#-----------------------------------------------------------------------------#
# ---- POISSON.ISF(q, mu, loc)
#-----------------------------------------------------------------------------#
class TestPoissonISF:
    def test_01(self):
        qs   = np.array([0.5,  0.5,  0.5,  0.75, 0.123456789, 0.999999, 0.000001, 0.95, 0.99, 0.01, 0.5,  0.25])
        mus  = np.array([1.0,  5.0,  0.0,  1.0,  5.0,         100.,     100.,     1.0,  1.0,  1.0,  300., 20.])
        locs = np.array([0,    0,    0,    0,    0,           0,        0,        0,    0,    0,    100,  5])
        outs = np.array([rl.poisson.isf(float(q), mu, int(loc)) for (q, mu, loc) in zip(qs, mus, locs)])
        refs = sc.poisson.isf(qs, mus, locs)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
        assert rl.poisson.isf(1.0, 1.0, 0) == 0
        assert rl.poisson.isf(1.0, 10.0, 5) == 5
 
    def test_02(self):
        rng  = np.random.RandomState(123)
        qs   = rng.uniform(0.000001, 0.999999, 1000)
        mus  = rng.uniform(0.1, 500.0, 1000)
        locs = rng.randint(-100, 100, 1000)
        outs = np.array([rl.poisson.isf(float(q), mu, int(loc)) for (q, mu, loc) in zip(qs, mus, locs)])
        refs = sc.poisson.isf(qs, mus, locs)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
 
    def test_03(self):
        qs   = np.array([1e-12, 1 - 1e-12, 0.5,  0.999999, 0.000001, 0.123456789, 0.75,  0.5,    1e-12, 0.5])
        mus  = np.array([1e3,   1e3,       1e3,  100.,     100.,     500.,        1e6,   1e-12,  1e-6,  0.0])
        locs = np.array([0,     0,         0,    0,        0,        0,           -50,   0,      0,     7])
        outs = np.array([rl.poisson.isf(float(q), mu, int(loc)) for (q, mu, loc) in zip(qs, mus, locs)])
        refs = sc.poisson.isf(qs, mus, locs)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
        assert np.isinf(rl.poisson.isf(0.0, 20., 0))
        assert rl.poisson.isf(0.0, 0.0, 3) == 3
 
    def test_04(self):
        for q in [-0.1, 1.1, float('inf'), float('nan')]:
            with pytest.raises(Exception):
                rl.poisson.isf(q, 1.0, 0)
 
    def test_05(self):
        for mu in [-0.1, -1.0, float('inf'), float('nan')]:
            with pytest.raises(Exception):
                rl.poisson.isf(0.5, mu, 0)
 
    def test_06(self):
        for loc in ["abc", -0.1, 1.5, float('inf'), float('nan')]:
            with pytest.raises(Exception):
                rl.poisson.isf(0.5, 1.0, loc)

    def test_07(self):
        # Multiple Polars Series - and the dtype is Float64, not Int64 as in binom
        out = rl.poisson.isf(pl.Series([0.5, 0.9]), 5.0)
        assert out.dtype == pl.Float64
        assert out.to_list() == [rl.poisson.isf(0.5, 5.0), rl.poisson.isf(0.9, 5.0)]
        assert rl.poisson.isf(0.5, pl.Series([1.0, 5.0])).to_list() == [
            rl.poisson.isf(0.5, 1.0), rl.poisson.isf(0.5, 5.0)
        ]
        assert rl.poisson.isf(0.5, 5.0, pl.Series([0, 7])).to_list() == [
            rl.poisson.isf(0.5, 5.0, 0), rl.poisson.isf(0.5, 5.0, 7)
        ]

        # The result is named after the first Series argument
        assert rl.poisson.isf(pl.Series("q", [0.5, 0.9]), 5.0).name == "q"

        # q == 0.0 is +inf, which a Float64 column carries and an Int64 one could not
        assert np.isinf(rl.poisson.isf(pl.Series([0.5, 0.0]), 5.0).to_list()[1])

        # Input Violations
        assert rl.poisson.isf(pl.Series([0.5, None]), 5.0).to_list()[1] is None
        assert rl.poisson.isf(pl.Series([0.5, 1.1]), 5.0).to_list()[1] is None
        assert rl.poisson.isf(pl.Series([0.5, -0.1]), 5.0).to_list()[1] is None
        assert rl.poisson.isf(pl.Series([0.5, float("nan")]), 5.0).to_list()[1] is None
        assert rl.poisson.isf(0.5, pl.Series([5.0, -1.0])).to_list()[1] is None
        assert rl.poisson.isf(0.5, pl.Series([5.0, float("inf")])).to_list()[1] is None
        with pytest.raises(Exception):
            rl.poisson.isf(1.1, 5.0)

        # Length of inputs mismatch
        with pytest.raises(ValueError, match="lengths don't match"):
            rl.poisson.isf(pl.Series([0.1, 0.5, 0.9]), pl.Series([5.0, 5.0]))

    def test_08(self):
        data = {"q": [0.5, 0.9], "mu": [5.0, 20.0]}
        want = [rl.poisson.isf(0.5, 5.0), rl.poisson.isf(0.9, 20.0)]

        out = pl.DataFrame(data).with_columns(result = expr.stats.poisson.isf("q", "mu"))
        assert out["result"].dtype == pl.Float64
        assert out["result"].to_list() == want

        assert (pl.LazyFrame(data)
            .select(result = expr.stats.poisson.isf("q", "mu"))
            .collect())["result"].to_list() == want

        # +inf survives the plugin boundary as a value, it is not turned into a null
        out = (pl.LazyFrame({"q": [0.5, 0.0, 1.1, None]})
            .select(result = expr.stats.poisson.isf("q", 5.0))
            .collect())["result"].to_list()
        assert out[0] == rl.poisson.isf(0.5, 5.0)
        assert np.isinf(out[1])
        assert out[2] is None
        assert out[3] is None

        # `isf` inverts `sf` inside a single query
        out = (pl.LazyFrame({"k": list(range(1, 40))})
            .select(k = pl.col("k"), c = expr.stats.poisson.sf("k", 20.0))
            .select(k = pl.col("k"), back = expr.stats.poisson.isf("c", 20.0))
            .collect())
        assert out["back"].to_list() == [float(k) for k in out["k"].to_list()]

        lf = pl.LazyFrame({"q": [i / 100 for i in range(1, 100)]}) \
            .select(result = expr.stats.poisson.isf("q", 20.0))
        assert lf.collect(engine="streaming")["result"].to_list() == \
               lf.collect(engine="in-memory")["result"].to_list()

#-----------------------------------------------------------------------------#
# ---- POISSON.MEDIAN(mu, loc)
#-----------------------------------------------------------------------------#
class TestPoissonMedian:
    def test_01(self):
        mus  = np.array([1.0,  2.0,  10.0, 0.0,  0.0001, 100.0, 1.0,  0.000001, 1e6,  2.0,  0.5,  1.5,  9.9,  1e6])
        locs = np.array([0,    0,    0,    0,    0,      0,     5,    0,        0,    -3,   0,    0,    0,    -5])
        outs = np.array([rl.poisson.median(mu, int(loc)) for (mu, loc) in zip(mus, locs)])
        refs = sc.poisson.median(mus, locs)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
 
    def test_02(self):
        rng  = np.random.RandomState(123)
        mus  = rng.uniform(0.1, 500.0, 1000)
        locs = rng.randint(-100, 100, 1000)
        outs = np.array([rl.poisson.median(mu, int(loc)) for (mu, loc) in zip(mus, locs)])
        refs = sc.poisson.median(mus, locs)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
 
    def test_03(self):
        mus  = np.array([1e-6, 1e6,  1e3,  1.,   0.0,  500., 1.9999, 2.0001, 1.999999, 2.000001])
        locs = np.array([0,    0,    0,    0,    0,    7,    0,      0,      0,        0])
        outs = np.array([rl.poisson.median(mu, int(loc)) for (mu, loc) in zip(mus, locs)])
        refs = sc.poisson.median(mus, locs)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
 
    def test_04(self):
        for mu in [-0.1, -1.0, float('inf'), float('nan')]:
            with pytest.raises(Exception):
                rl.poisson.median(mu, 0)
 
    def test_05(self):
        for loc in ["abc", -0.1, 1.5, float('inf'), float('nan')]:
            with pytest.raises(Exception):
                rl.poisson.median(1.0, loc)

    def test_06(self):
        # Multiple Polars Series
        assert rl.poisson.median(pl.Series([1.0, 5.0])).to_list() == [
            rl.poisson.median(1.0), rl.poisson.median(5.0)
        ]
        assert rl.poisson.median(5.0, pl.Series([0, 3])).to_list() == [
            rl.poisson.median(5.0, 0), rl.poisson.median(5.0, 3)
        ]
        assert rl.poisson.median(pl.Series([1.0, 5.0]), pl.Series([0, 3])).to_list() == [
            rl.poisson.median(1.0, 0), rl.poisson.median(5.0, 3)
        ]

        # Int64 out, and named after the first Series argument
        out = rl.poisson.median(pl.Series("mu", [1.0, 5.0]))
        assert out.dtype == pl.Int64
        assert out.name == "mu"

        # A length-1 Series broadcasts like a scalar
        assert rl.poisson.median(pl.Series([1.0]), pl.Series([0, 3])).to_list() == [
            rl.poisson.median(1.0, 0), rl.poisson.median(1.0, 3)
        ]

        # Input Violations
        assert rl.poisson.median(pl.Series([5.0, None])).to_list()[1] is None
        assert rl.poisson.median(pl.Series([5.0, -1.0])).to_list()[1] is None
        assert rl.poisson.median(pl.Series([5.0, float("inf")])).to_list()[1] is None
        assert rl.poisson.median(pl.Series([5.0, float("nan")])).to_list()[1] is None
        assert rl.poisson.median(5.0, pl.Series([0, None])).to_list()[1] is None
        assert rl.poisson.median(5.0, pl.Series([0.0, 0.5])).to_list()[1] is None

        # The scalar path stays strict where the Series path nulls
        with pytest.raises(Exception):
            rl.poisson.median(-1.0)

        # Length of inputs mismatch
        with pytest.raises(ValueError, match="lengths don't match"):
            rl.poisson.median(pl.Series([1.0, 5.0, 9.0]), pl.Series([0, 1]))

    def test_07(self):
        data = {"mu": [1.0, 5.0], "loc": [0, 3]}
        want = [rl.poisson.median(1.0, 0), rl.poisson.median(5.0, 3)]

        out = pl.DataFrame(data).with_columns(result = expr.stats.poisson.median("mu", "loc"))
        assert out["result"].dtype == pl.Int64
        assert out["result"].to_list() == want

        assert (pl.LazyFrame(data)
            .select(result = expr.stats.poisson.median("mu", "loc"))
            .collect())["result"].to_list() == want

        assert (pl.LazyFrame({"mu": [5.0, -1.0, None]})
            .select(result = expr.stats.poisson.median("mu"))
            .collect())["result"].to_list() == [rl.poisson.median(5.0), None, None]

#-----------------------------------------------------------------------------#
# ---- POISSON.MEAN(mu, loc)
#-----------------------------------------------------------------------------#
class TestPoissonMean:
    def test_01(self):
        mus  = np.array([1.0,  2.0,  10.0, 0.0,  0.0001, 100.0, 1.0,  0.000001, 1e6,  2.0,  0.5,  1.5,  9.9,  1e6])
        locs = np.array([0,    0,    0,    0,    0,      0,     5,    0,        0,    -3,   0,    0,    0,    -5])
        outs = np.array([rl.poisson.mean(mu, int(loc)) for (mu, loc) in zip(mus, locs)])
        refs = sc.poisson.mean(mus, locs)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
 
    def test_02(self):
        rng  = np.random.RandomState(123)
        mus  = rng.uniform(0.1, 500.0, 1000)
        locs = rng.randint(-100, 100, 1000)
        outs = np.array([rl.poisson.mean(mu, int(loc)) for (mu, loc) in zip(mus, locs)])
        refs = sc.poisson.mean(mus, locs)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
 
    def test_03(self):
        mus  = np.array([1e-6, 1e6,  1e3,  1.,   0.0,  500., 1e9])
        locs = np.array([0,    0,    0,    0,    0,    7,    -3])
        outs = np.array([rl.poisson.mean(mu, int(loc)) for (mu, loc) in zip(mus, locs)])
        refs = sc.poisson.mean(mus, locs)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
 
    def test_04(self):
        for mu in [-0.1, -1.0, float('inf'), float('nan')]:
            with pytest.raises(Exception):
                rl.poisson.mean(mu, 0)
 
    def test_05(self):
        for loc in ["abc", -0.1, 1.5, float('inf'), float('nan')]:
            with pytest.raises(Exception):
                rl.poisson.mean(1.0, loc)

    def test_06(self):
        # Multiple Polars Series
        assert rl.poisson.mean(pl.Series([1.0, 5.0])).to_list() == [
            rl.poisson.mean(1.0), rl.poisson.mean(5.0)
        ]
        assert rl.poisson.mean(5.0, pl.Series([0, 3])).to_list() == [
            rl.poisson.mean(5.0, 0), rl.poisson.mean(5.0, 3)
        ]
        assert rl.poisson.mean(pl.Series([1.0, 5.0]), pl.Series([0, 3])).to_list() == [
            rl.poisson.mean(1.0, 0), rl.poisson.mean(5.0, 3)
        ]

        # Float64 out, and named after the first Series argument
        out = rl.poisson.mean(pl.Series("mu", [1.0, 5.0]))
        assert out.dtype == pl.Float64
        assert out.name == "mu"

        # A length-1 Series broadcasts like a scalar
        assert rl.poisson.mean(pl.Series([1.0]), pl.Series([0, 3])).to_list() == [
            rl.poisson.mean(1.0, 0), rl.poisson.mean(1.0, 3)
        ]

        # Input Violations
        assert rl.poisson.mean(pl.Series([5.0, None])).to_list()[1] is None
        assert rl.poisson.mean(pl.Series([5.0, -1.0])).to_list()[1] is None
        assert rl.poisson.mean(pl.Series([5.0, float("inf")])).to_list()[1] is None
        assert rl.poisson.mean(pl.Series([5.0, float("nan")])).to_list()[1] is None
        assert rl.poisson.mean(5.0, pl.Series([0, None])).to_list()[1] is None
        assert rl.poisson.mean(5.0, pl.Series([0.0, 0.5])).to_list()[1] is None

        # The scalar path stays strict where the Series path nulls
        with pytest.raises(Exception):
            rl.poisson.mean(-1.0)

        # Length of inputs mismatch
        with pytest.raises(ValueError, match="lengths don't match"):
            rl.poisson.mean(pl.Series([1.0, 5.0, 9.0]), pl.Series([0, 1]))

    def test_07(self):
        data = {"mu": [1.0, 5.0], "loc": [0, 3]}
        want = [rl.poisson.mean(1.0, 0), rl.poisson.mean(5.0, 3)]

        out = pl.DataFrame(data).with_columns(result = expr.stats.poisson.mean("mu", "loc"))
        assert out["result"].dtype == pl.Float64
        assert out["result"].to_list() == want

        assert (pl.LazyFrame(data)
            .select(result = expr.stats.poisson.mean("mu", "loc"))
            .collect())["result"].to_list() == want

        assert (pl.LazyFrame({"mu": [5.0, -1.0, None]})
            .select(result = expr.stats.poisson.mean("mu"))
            .collect())["result"].to_list() == [rl.poisson.mean(5.0), None, None]

#-----------------------------------------------------------------------------#
# ---- POISSON.VAR(mu, loc)
#-----------------------------------------------------------------------------#
class TestPoissonVar:
    def test_01(self):
        mus  = np.array([1.0,  2.0,  10.0, 0.0,  0.0001, 100.0, 1.0,  0.000001, 1e6,  2.0,  0.5,  1.5,  9.9])
        locs = np.array([0,    0,    0,    0,    0,      0,     5,    0,        0,    -3,   0,    0,    0])
        outs = np.array([rl.poisson.var(mu, int(loc)) for (mu, loc) in zip(mus, locs)])
        refs = sc.poisson.var(mus, locs)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
 
    def test_02(self):
        rng  = np.random.RandomState(123)
        mus  = rng.uniform(0.1, 500.0, 1000)
        locs = rng.randint(-100, 100, 1000)
        outs = np.array([rl.poisson.var(mu, int(loc)) for (mu, loc) in zip(mus, locs)])
        refs = sc.poisson.var(mus, locs)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
 
    def test_03(self):
        mus  = np.array([1e-6, 1e6,  1e3,  1.,   0.0,  500., 1e9,  1.9999, 2.0001, 1.999999, 2.000001])
        locs = np.array([0,    0,    0,    0,    0,    7,    -3,   0,      0,      0,        0])
        outs = np.array([rl.poisson.var(mu, int(loc)) for (mu, loc) in zip(mus, locs)])
        refs = sc.poisson.var(mus, locs)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
 
    def test_04(self):
        for mu in [-0.1, -1.0, float('inf'), float('nan')]:
            with pytest.raises(Exception):
                rl.poisson.var(mu)
 
    def test_05(self):
        for loc in ["abc", -0.1, 1.5, float('inf'), float('nan')]:
            with pytest.raises(Exception):
                rl.poisson.var(1.0, loc)

    def test_06(self):
        # Multiple Polars Series
        assert rl.poisson.var(pl.Series([1.0, 5.0])).to_list() == [
            rl.poisson.var(1.0), rl.poisson.var(5.0)
        ]
        assert rl.poisson.var(5.0, pl.Series([0, 3])).to_list() == [
            rl.poisson.var(5.0, 0), rl.poisson.var(5.0, 3)
        ]
        assert rl.poisson.var(pl.Series([1.0, 5.0]), pl.Series([0, 3])).to_list() == [
            rl.poisson.var(1.0, 0), rl.poisson.var(5.0, 3)
        ]

        # Float64 out, and named after the first Series argument
        out = rl.poisson.var(pl.Series("mu", [1.0, 5.0]))
        assert out.dtype == pl.Float64
        assert out.name == "mu"

        # A length-1 Series broadcasts like a scalar
        assert rl.poisson.var(pl.Series([1.0]), pl.Series([0, 3])).to_list() == [
            rl.poisson.var(1.0, 0), rl.poisson.var(1.0, 3)
        ]

        # Input Violations
        assert rl.poisson.var(pl.Series([5.0, None])).to_list()[1] is None
        assert rl.poisson.var(pl.Series([5.0, -1.0])).to_list()[1] is None
        assert rl.poisson.var(pl.Series([5.0, float("inf")])).to_list()[1] is None
        assert rl.poisson.var(pl.Series([5.0, float("nan")])).to_list()[1] is None
        assert rl.poisson.var(5.0, pl.Series([0, None])).to_list()[1] is None
        assert rl.poisson.var(5.0, pl.Series([0.0, 0.5])).to_list()[1] is None

        # The scalar path stays strict where the Series path nulls
        with pytest.raises(Exception):
            rl.poisson.var(-1.0)

        # Length of inputs mismatch
        with pytest.raises(ValueError, match="lengths don't match"):
            rl.poisson.var(pl.Series([1.0, 5.0, 9.0]), pl.Series([0, 1]))

    def test_07(self):
        data = {"mu": [1.0, 5.0], "loc": [0, 3]}
        want = [rl.poisson.var(1.0, 0), rl.poisson.var(5.0, 3)]

        out = pl.DataFrame(data).with_columns(result = expr.stats.poisson.var("mu", "loc"))
        assert out["result"].dtype == pl.Float64
        assert out["result"].to_list() == want

        assert (pl.LazyFrame(data)
            .select(result = expr.stats.poisson.var("mu", "loc"))
            .collect())["result"].to_list() == want

        assert (pl.LazyFrame({"mu": [5.0, -1.0, None]})
            .select(result = expr.stats.poisson.var("mu"))
            .collect())["result"].to_list() == [rl.poisson.var(5.0), None, None]

#-----------------------------------------------------------------------------#
# ---- POISSON.STD(mu, loc)
#-----------------------------------------------------------------------------#
class TestPoissonStd:
    def test_01(self):
        mus  = np.array([1.0,  2.0,  10.0, 0.0,  0.0001, 100.0, 1.0,  0.000001, 1e6,  2.0,  0.5,  1.5,  9.9])
        locs = np.array([0,    0,    0,    0,    0,      0,     5,    0,        0,    -3,   0,    0,    0])
        outs = np.array([rl.poisson.std(mu, int(loc)) for (mu, loc) in zip(mus, locs)])
        refs = sc.poisson.std(mus, locs)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
 
    def test_02(self):
        rng  = np.random.RandomState(123)
        mus  = rng.uniform(0.1, 500.0, 1000)
        locs = rng.randint(-100, 100, 1000)
        outs = np.array([rl.poisson.std(mu, int(loc)) for (mu, loc) in zip(mus, locs)])
        refs = sc.poisson.std(mus, locs)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
 
    def test_03(self):
        mus  = np.array([1e-6, 1e6,  1e3,  1.,   0.0,  500., 1e9,  1.9999, 2.0001, 1.999999, 2.000001])
        locs = np.array([0,    0,    0,    0,    0,    7,    -3,   0,      0,      0,        0])
        outs = np.array([rl.poisson.std(mu, int(loc)) for (mu, loc) in zip(mus, locs)])
        refs = sc.poisson.std(mus, locs)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
 
    def test_04(self):
        for mu in [-0.1, -1.0, float('inf'), float('nan')]:
            with pytest.raises(Exception):
                rl.poisson.std(mu)
 
    def test_05(self):
        for loc in ["abc", -0.1, 1.5, float('inf'), float('nan')]:
            with pytest.raises(Exception):
                rl.poisson.std(1.0, loc)

    def test_06(self):
        # Multiple Polars Series
        assert rl.poisson.std(pl.Series([1.0, 5.0])).to_list() == [
            rl.poisson.std(1.0), rl.poisson.std(5.0)
        ]
        assert rl.poisson.std(5.0, pl.Series([0, 3])).to_list() == [
            rl.poisson.std(5.0, 0), rl.poisson.std(5.0, 3)
        ]
        assert rl.poisson.std(pl.Series([1.0, 5.0]), pl.Series([0, 3])).to_list() == [
            rl.poisson.std(1.0, 0), rl.poisson.std(5.0, 3)
        ]

        # Float64 out, and named after the first Series argument
        out = rl.poisson.std(pl.Series("mu", [1.0, 5.0]))
        assert out.dtype == pl.Float64
        assert out.name == "mu"

        # A length-1 Series broadcasts like a scalar
        assert rl.poisson.std(pl.Series([1.0]), pl.Series([0, 3])).to_list() == [
            rl.poisson.std(1.0, 0), rl.poisson.std(1.0, 3)
        ]

        # Input Violations
        assert rl.poisson.std(pl.Series([5.0, None])).to_list()[1] is None
        assert rl.poisson.std(pl.Series([5.0, -1.0])).to_list()[1] is None
        assert rl.poisson.std(pl.Series([5.0, float("inf")])).to_list()[1] is None
        assert rl.poisson.std(pl.Series([5.0, float("nan")])).to_list()[1] is None
        assert rl.poisson.std(5.0, pl.Series([0, None])).to_list()[1] is None
        assert rl.poisson.std(5.0, pl.Series([0.0, 0.5])).to_list()[1] is None

        # The scalar path stays strict where the Series path nulls
        with pytest.raises(Exception):
            rl.poisson.std(-1.0)

        # Length of inputs mismatch
        with pytest.raises(ValueError, match="lengths don't match"):
            rl.poisson.std(pl.Series([1.0, 5.0, 9.0]), pl.Series([0, 1]))

    def test_07(self):
        data = {"mu": [1.0, 5.0], "loc": [0, 3]}
        want = [rl.poisson.std(1.0, 0), rl.poisson.std(5.0, 3)]

        out = pl.DataFrame(data).with_columns(result = expr.stats.poisson.std("mu", "loc"))
        assert out["result"].dtype == pl.Float64
        assert out["result"].to_list() == want

        assert (pl.LazyFrame(data)
            .select(result = expr.stats.poisson.std("mu", "loc"))
            .collect())["result"].to_list() == want

        assert (pl.LazyFrame({"mu": [5.0, -1.0, None]})
            .select(result = expr.stats.poisson.std("mu"))
            .collect())["result"].to_list() == [rl.poisson.std(5.0), None, None]

#-----------------------------------------------------------------------------#
# ---- POISSON.INTERVAL(confidence, mu, loc)
#-----------------------------------------------------------------------------#
class TestPoissonInterval:
    def test_01(self):
        confs = np.array([0.95, 0.90, 0.80, 0.95, 0.90, 0.99, 0.99, 0.75, 0.50, 0.95, 0.90, 0.95, 0.80])
        mus   = np.array([5.0,  2.0,  2.0,  0.1,  3.5,  10.0, 10.0, 1.0,  1.0,  100., 50.,  20.,  15.])
        locs  = np.array([0,    0,    5,    0,    10,   0,    5,    0,    0,    0,    0,    0,    10])
        assert all(
            rl.poisson.interval(float(c), mu, int(loc)) == sc.poisson.interval(c, mu, loc)
            for (c, mu, loc) in zip(confs, mus, locs)
        )
 
    def test_02(self):
        rng   = np.random.RandomState(123)
        confs = rng.uniform(0.00001, 0.99999, 1000)
        mus   = rng.uniform(0.1, 500.0, 1000)
        locs  = rng.randint(-100, 100, 1000)
        assert all(
            rl.poisson.interval(float(c), mu, int(loc)) == sc.poisson.interval(c, mu, loc)
            for (c, mu, loc) in zip(confs, mus, locs)
        )
 
    def test_03(self):
        confs = np.array([0.80, 0.99, 0.95, 0.90, 0.80, 0.99, 0.95])
        mus   = np.array([1e-6, 1e6,  1e3,  500., 0.0,  20.,  5.])
        locs  = np.array([0,    0,    0,    7,    0,    5,    -3])
        assert all(
            rl.poisson.interval(float(c), mu, int(loc)) == sc.poisson.interval(c, mu, loc)
            for (c, mu, loc) in zip(confs, mus, locs)
        )
 
    def test_04(self):
        for conf in [-0.1, 1.1, float('inf'), float('nan')]:
            with pytest.raises(Exception):
                rl.poisson.interval(conf, 5.0, 0)
 
    def test_05(self):
        for mu in [-0.1, -1.0, float('inf'), float('nan')]:
            with pytest.raises(Exception):
                rl.poisson.interval(0.95, mu, 0)
 
    def test_06(self):
        for loc in ["abc", -0.1, 1.5, float('inf'), float('nan')]:
            with pytest.raises(Exception):
                rl.poisson.interval(0.95, 5.0, loc)

    def test_07(self):
        # All-scalar still returns a plain tuple of two floats
        assert rl.poisson.interval(0.27, 6.0) == (5.0, 7.0)

        # A Series argument turns it into a tuple of two Series
        lower, upper = rl.poisson.interval(0.95, pl.Series([5.0, 20.0]))
        assert isinstance(lower, pl.Series) and isinstance(upper, pl.Series)
        assert lower.dtype == pl.Float64 and upper.dtype == pl.Float64
        assert (lower[0], upper[0]) == rl.poisson.interval(0.95, 5.0)
        assert (lower[1], upper[1]) == rl.poisson.interval(0.95, 20.0)

        # Both halves carry the broadcast name
        lower, upper = rl.poisson.interval(0.95, pl.Series("mu", [5.0, 20.0]))
        assert lower.name == "mu" and upper.name == "mu"

        # `loc` shifts both halves
        lower, upper = rl.poisson.interval(0.95, 5.0, pl.Series([0, 100]))
        assert (lower[1], upper[1]) == rl.poisson.interval(0.95, 5.0, 100)

        # confidence == 1.0 is the degenerate case: the upper bound is +inf, which is
        # why both halves are Float64
        lower, upper = rl.poisson.interval(pl.Series([0.95, 1.0]), 5.0)
        assert np.isinf(upper.to_list()[1])
        assert lower.to_list()[1] == 0.0

        # A null or a domain violation nulls both halves of that row
        lower, upper = rl.poisson.interval(pl.Series([0.95, 1.5]), 5.0)
        assert lower.to_list()[1] is None and upper.to_list()[1] is None
        lower, upper = rl.poisson.interval(0.95, pl.Series([5.0, None]))
        assert lower.to_list()[1] is None and upper.to_list()[1] is None
        lower, upper = rl.poisson.interval(0.95, pl.Series([5.0, -1.0]))
        assert lower.to_list()[1] is None and upper.to_list()[1] is None

        # The scalar path stays strict
        with pytest.raises(Exception):
            rl.poisson.interval(1.5, 5.0)

        # Length of inputs mismatch
        with pytest.raises(ValueError, match="lengths don't match"):
            rl.poisson.interval(0.95, pl.Series([5.0, 20.0, 1.0]), pl.Series([0, 1]))

    def test_08(self):
        data = {"mu": [5.0, 20.0]}
        lo_want = [rl.poisson.interval(0.95, 5.0)[0], rl.poisson.interval(0.95, 20.0)[0]]
        hi_want = [rl.poisson.interval(0.95, 5.0)[1], rl.poisson.interval(0.95, 20.0)[1]]

        # The expression is one struct column with `lower` / `upper`
        out = (pl.LazyFrame(data)
            .select(ci = expr.stats.poisson.interval(0.95, "mu"))
            .collect())
        assert out["ci"].dtype == pl.Struct({"lower": pl.Float64, "upper": pl.Float64})
        assert out["ci"].struct.field("lower").to_list() == lo_want
        assert out["ci"].struct.field("upper").to_list() == hi_want

        # `unnest` gives two plain columns on a DataFrame
        out = (pl.DataFrame(data)
            .with_columns(ci = expr.stats.poisson.interval(0.95, "mu"))
            .unnest("ci"))
        assert out.columns == ["mu", "lower", "upper"]
        assert out["lower"].to_list() == lo_want and out["upper"].to_list() == hi_want

        # Either bound can be taken on its own
        assert (pl.LazyFrame(data)
            .select(lo = expr.stats.poisson.interval(0.95, "mu").struct.field("lower"))
            .collect())["lo"].to_list() == lo_want

        # The two halves must reproduce `interval`'s outward rounding - `.floor()` on
        # the low side and `.ceil()` on the high side - across the whole range, not
        # just the two rows above
        confs = [i / 20 for i in range(1, 20)]
        out = (pl.LazyFrame({"c": confs})
            .select(ci = expr.stats.poisson.interval("c", 7.3))
            .collect())
        assert out["ci"].struct.field("lower").to_list() == [rl.poisson.interval(c, 7.3)[0] for c in confs]
        assert out["ci"].struct.field("upper").to_list() == [rl.poisson.interval(c, 7.3)[1] for c in confs]

        # confidence == 1.0 gives (loc, +inf), the case an Int64 plugin would break on
        out = (pl.LazyFrame({"c": [1.0]})
            .select(ci = expr.stats.poisson.interval("c", 5.0, 4))
            .collect())
        assert out["ci"].struct.field("lower").to_list() == [4.0]
        assert np.isinf(out["ci"].struct.field("upper").to_list()[0])

        # A bad confidence nulls both fields of that row
        out = (pl.LazyFrame({"c": [0.95, 1.5, None]})
            .select(ci = expr.stats.poisson.interval("c", 5.0))
            .collect())
        assert out["ci"].struct.field("lower").to_list()[1:] == [None, None]
        assert out["ci"].struct.field("upper").to_list()[1:] == [None, None]

        # The streaming engine agrees with the in-memory one
        lf = pl.LazyFrame({"mu": [float(i) for i in range(1, 200)]}) \
            .select(ci = expr.stats.poisson.interval(0.95, "mu"))
        assert lf.collect(engine="streaming")["ci"].to_list() == \
               lf.collect(engine="in-memory")["ci"].to_list()
