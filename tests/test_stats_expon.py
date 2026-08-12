#-----------------------------------------------------------------------------#
# ---- INSTALLED MODULES
#-----------------------------------------------------------------------------#
import pytest
import polars as pl
from rustylab import expr, stats as rl
import math
from mpmath import mp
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
class TestExponExamples:
    def test_rvs(self):
        assert rl.expon.rvs(0, 1, 5, 123).to_list() == [2.7938613732359556, 0.813505434786042, 0.5854391226485987, 0.09099264060173368, 1.6999775197620859]
        assert rl.expon.rvs(1, random_state = 123).to_list() == [3.7938613732359556]
        assert rl.expon.rvs(0, 2, random_state = 123).to_list() == [5.587722746471911]

    def test_pdf(self):
        assert rl.expon.pdf(1.0) == 0.36787944117144233
        assert rl.expon.pdf(2.0, 0.0, 3.0) == 0.17113903967753066
        assert rl.expon.pdf(7.5, 2.5, 4.0) == 0.07162619921504752

    def test_cdf(self):
        assert rl.expon.cdf(1.0) == 0.6321205588285577
        assert rl.expon.cdf(2.0, 0.0, 3.0) == 0.486582880967408
        assert rl.expon.cdf(7.5, 2.5, 4.0) == 0.7134952031398099

    def test_sf(self):
        assert rl.expon.sf(1.0) == 0.36787944117144233
        assert rl.expon.sf(2.0, 0.0, 3.0) == 0.513417119032592
        assert rl.expon.sf(7.5, 2.5, 4.0) == 0.2865047968601901

    def test_ppf(self):
        assert rl.expon.ppf(0.5) == 0.6931471805599453
        assert rl.expon.ppf(0.486582880967408, 0.0, 3.0) == 2.0
        assert rl.expon.ppf(0.95, 2.5, 4.0) == 14.48292909421596

    def test_isf(self):
        assert rl.expon.isf(0.5) == 0.6931471805599453
        assert rl.expon.isf(0.513417119032592, 0.0, 3.0) == 2.0
        assert rl.expon.isf(0.05, 2.5, 4.0) == 14.482929094215963

    def test_median(self):
        assert rl.expon.median(0.0, 1.0) == 0.6931471805599453
        assert rl.expon.median(0.0, 3.0) == 2.0794415416798357
        assert rl.expon.median(2.5, 4.0) == 5.272588722239782

    def test_mean(self):
        assert rl.expon.mean(0.0, 1.0) == 1.0
        assert rl.expon.mean(0.0, 3.0) == 3.0
        assert rl.expon.mean(2.5, 4.0) == 6.5

    def test_var(self):
        assert rl.expon.var(0.0, 1.0) == 1.0
        assert rl.expon.var(0.0, 3.0) == 9.0
        assert rl.expon.var(2.5, 4.0) == 16.0

    def test_std(self):
        assert rl.expon.std(0.0, 1.0) == 1.0
        assert rl.expon.std(0.0, 3.0) == 3.0
        assert rl.expon.std(2.5, 4.0) == 4.0

    def test_interval(self):
        assert rl.expon.interval(0.95, 0.0, 1.0) == (0.025317807984289897, 3.6888794541139354)
        assert rl.expon.interval(0.99, 0.0, 3.0) == (0.01503762547063286, 15.894952099644108)
        assert rl.expon.interval(0.9, 2.5, 4.0) == (2.705173177550202, 14.482929094215965)

#-----------------------------------------------------------------------------#
# ---- POLARS EXPRESSION CONTRACT
#-----------------------------------------------------------------------------#
class TestExponPolarsContract:
    def test_01(self):
        lf = pl.LazyFrame({"x": [0.5, 2.0, 7.0], "scale": [1.0, 3.0, 5.0]})
        out = lf.with_columns(
            pdf      = expr.stats.expon.pdf("x", 0.0, "scale"),
            cdf      = expr.stats.expon.cdf("x", 0.0, "scale"),
            sf       = expr.stats.expon.sf("x", 0.0, "scale"),
            ppf      = expr.stats.expon.ppf(pl.lit(0.5), 0.0, "scale"),
            isf      = expr.stats.expon.isf(pl.lit(0.5), 0.0, "scale"),
            median   = expr.stats.expon.median(0.0, "scale"),
            mean     = expr.stats.expon.mean(0.0, "scale"),
            var      = expr.stats.expon.var(0.0, "scale"),
            std      = expr.stats.expon.std(0.0, "scale"),
            rvs      = expr.stats.expon.rvs(0.0, "scale", random_state=1),
            interval = expr.stats.expon.interval(pl.lit(0.95), 0.0, "scale"),
        ).collect()
        assert out.height == 3
        assert out["interval"].dtype == pl.Struct({"lower": pl.Float64, "upper": pl.Float64})
        for name in ["pdf", "cdf", "sf", "ppf", "isf", "median", "mean", "var", "std", "rvs"]:
            assert out[name].dtype == pl.Float64

#-----------------------------------------------------------------------------#
# ---- EXPON.RVS(loc, scale, size, random_state)
#-----------------------------------------------------------------------------#
class TestExponRVS:
    def test_01(self):
        params = [
            (0.0,    1.0,  3,    123),
            (5.0,    2.0,  100,  42),
            (-2.0,   1.0,  5000, 123),
            (3.0,    2.0,  5000, 123),
            (1000.0, 10.0, 5000, 123),
            (20.0,   4.0,  2000, 123),
            (0.0,    0.0,  10,   123),
            (10.0,   0.0,  10,   123),
            (2.0,    0.0,  10,   123),
        ]
        for loc, scale, size, seed in params:
            out = rl.expon.rvs(loc, scale, size, seed).to_numpy()
            assert len(out) == size
            assert all(isinstance(x, float) for x in out)
            if scale == 0.0:
                assert np.array_equal(out, np.full(size, loc))
            else:
                assert np.all(out >= loc)
 
    def test_02(self):
        rng    = np.random.RandomState(11)
        locs   = rng.uniform(-50.0, 50.0, 10)
        scales = rng.uniform(0.5,  20.0, 10)
        seeds  = rng.randint(0, 1_000_000, 10)
        n = 50000
 
        for loc, scale, seed in zip(locs, scales, seeds):
            out1 = rl.expon.rvs(loc, scale, 50, int(seed)).to_numpy()
            out2 = rl.expon.rvs(loc, scale, 50, int(seed)).to_numpy()
            assert np.array_equal(out1, out2)
 
        for loc, scale, seed in zip(locs, scales, seeds):
            samples = np.array(rl.expon.rvs(loc, scale, n, int(seed)))
            var     = scale ** 2
            mu4     = 9 * var ** 2
            se_mean = scale / np.sqrt(n)
            se_var  = np.sqrt(max(mu4 - var ** 2, 0.0) / n)
            assert abs(samples.mean() - (loc + scale)) < 6 * se_mean
            assert abs(samples.var() - var) < 6 * se_var
 
    def test_03(self):
        params = [
            (1e10,  1.0,     1000,   123),
            (-1e10, 1.0,     1000,   123),
            (0.0,   1e-6,    1000,   123),
            (0.0,   1e6,     1000,   123),
            (1e6,   1e3,     1000,   123),
            (1e10,  0.0,     100,    123),
            (0.0,   1.0,     200000, 123),
        ]
        for loc, scale, size, seed in params:
            out = rl.expon.rvs(loc, scale, size, seed).to_numpy()
            assert len(out) == size
            assert np.all(np.isfinite(out))
            if scale == 0.0:
                assert np.array_equal(out, np.full(size, loc))
 
    def test_04(self):
        for loc in [float('inf'), float('-inf'), float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.expon.rvs(loc, 1, 5)
 
    def test_05(self):
        for scale in [-1.0, -0.5, float('inf'), float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.expon.rvs(0, scale, 5)
 
    def test_06(self):
        for size in [0, -1, -5, "abc"]:
            with pytest.raises(Exception):
                rl.expon.rvs(0, 1, size)
 
    def test_07(self):
        for random_state in ["abc", -1, 1.5]:
            with pytest.raises(Exception):
                rl.expon.rvs(0, 1, 5, random_state)

    def test_08(self):
        # The eager form takes scalars only, because `size` already fixes the length
        with pytest.raises(Exception):
            rl.expon.rvs(pl.Series([0.0, 1.0]))
        with pytest.raises(Exception):
            rl.expon.rvs(0.0, pl.Series([1.0, 2.0]))

        # The expression draws once per row, so the frame supplies the size
        out = (pl.LazyFrame({"loc": [0.0] * 7})
            .select(d = expr.stats.expon.rvs("loc", 1.0, random_state=123))
            .collect())
        assert out.height == 7
        assert out["d"].dtype == pl.Float64
        assert all(v > 0.0 for v in out["d"].to_list())

        # Same seed, same values
        again = (pl.LazyFrame({"loc": [0.0] * 7})
            .select(d = expr.stats.expon.rvs("loc", 1.0, random_state=123))
            .collect())
        assert again["d"].to_list() == out["d"].to_list()

        # Documented divergence: the expression is keyed by row index and the eager
        # form walks a sequential ziggurat stream, so the same seed gives different
        # values. Neither is wrong; reproducibility holds within a form, not across.
        assert (pl.LazyFrame({"loc": [0.0] * 200})
            .select(d = expr.stats.expon.rvs("loc", 1.0, random_state=123))
            .collect())["d"].to_list() != rl.expon.rvs(0.0, 1.0, 200, 123).to_list()

    def test_09(self):
        # Engine invariance - the reason the draw is keyed by row index
        lf = pl.LazyFrame({"loc": [0.0] * 100_000})
        e = expr.stats.expon.rvs("loc", 1.0, random_state=123)
        a = lf.select(d = e).collect(engine="in-memory")["d"].to_list()
        b = lf.select(d = e).collect(engine="streaming")["d"].to_list()
        assert a == b

        # A per-call stream restarted per morsel would repeat itself down the column
        assert a[:50_000] != a[50_000:]

        # Slicing is stable
        assert lf.select(d = e).head(3).collect()["d"].to_list() == a[:3]

        # 100 000 draws reach past EXP_X_0 = 7.56927469415 (P ~= 5.2e-4 per draw), so
        # this run does exercise the ziggurat tail - the branch that recurses and
        # consumes a variable number of RNG words. The row keying has to survive that.
        assert max(a) > 7.56927469415

        # A row's draw travels with the row: reversing the frame permutes the results,
        # it does not redraw them
        frame = pl.DataFrame({"loc": [0.0] * 50}).with_row_index("i")
        f = frame.with_columns(d = expr.stats.expon.rvs("loc", 1.0, random_state=7, index="i"))
        g = frame.reverse().with_columns(d = expr.stats.expon.rvs("loc", 1.0, random_state=7, index="i"))
        assert g.sort("i")["d"].to_list() == f["d"].to_list()

    def test_10(self):
        # Per-row parameters
        out = (pl.LazyFrame({"loc": [0.0, 100.0], "scale": [1.0, 2.0]})
            .select(d = expr.stats.expon.rvs("loc", "scale", random_state=99))
            .collect())["d"].to_list()
        assert out[0] > 0.0
        assert out[1] > 100.0

        # `scale == 0` is degenerate and `rvs_at` short-circuits it without touching the
        # generator, so every row is `loc` for any seed - and for no seed at all
        assert (pl.LazyFrame({"loc": [7.0] * 32})
            .select(d = expr.stats.expon.rvs("loc", 0.0, random_state=5))
            .collect())["d"].to_list() == [7.0] * 32
        assert (pl.LazyFrame({"loc": [7.0] * 32})
            .select(d = expr.stats.expon.rvs("loc", 0.0))
            .collect())["d"].to_list() == [7.0] * 32

        # Nulls and domain violations null the row, they do not abort the query
        out = (pl.LazyFrame({"loc": [0.0, None, float("inf"), float("-inf"), float("nan")]})
            .select(d = expr.stats.expon.rvs("loc", 1.0, random_state=1))
            .collect())["d"].to_list()
        assert out[0] is not None
        assert out[1] is None                      # null in
        assert out[2] is None                      # loc not finite
        assert out[3] is None                      # loc not finite
        assert out[4] is None                      # loc not finite

        out = (pl.LazyFrame({"scale": [1.0, 0.0, -1.0, float("inf"), float("nan"), None]})
            .select(d = expr.stats.expon.rvs(0.0, "scale", random_state=1))
            .collect())["d"].to_list()
        assert out[0] is not None
        assert out[1] == 0.0                       # scale == 0 is degenerate, not a violation
        assert out[2] is None                      # scale < 0
        assert out[3] is None                      # scale not finite - unlike pdf/cdf, `rvs` rejects +inf
        assert out[4] is None                      # scale not finite
        assert out[5] is None                      # null in

        # All-literal parameters still produce one draw per row, because the default
        # index supplies the length. `rvs` is the only expression here whose first
        # argument has a default, so `rvs()` with no arguments is a legal call.
        assert (pl.LazyFrame({"anything": [0] * 4})
            .select(d = expr.stats.expon.rvs(0.0, 1.0, random_state=1))
            .collect()).height == 4
        assert (pl.LazyFrame({"anything": [0] * 4})
            .select(d = expr.stats.expon.rvs(random_state=1))
            .collect()).height == 4

        # Distributional sanity, mirroring test_02
        n_draws = 100_000
        loc, scale = 5.0, 2.0
        vals = (pl.LazyFrame({"loc": [loc] * n_draws})
            .select(d = expr.stats.expon.rvs("loc", scale, random_state=2024))
            .collect())["d"]
        var     = scale ** 2
        mu4     = 9 * var ** 2
        se_mean = scale / n_draws ** 0.5
        se_var  = (max(mu4 - var ** 2, 0.0) / n_draws) ** 0.5
        assert abs(vals.mean() - (loc + scale)) < 6 * se_mean
        assert abs(vals.var() - var) < 6 * se_var
        assert vals.min() > loc

    def test_11(self):
        # Documented caveat: `pl.int_range(pl.len())` restarts at 0 inside each group,
        # so a fixed seed repeats the same draws in every group
        frame = pl.DataFrame({"g": ["a"] * 50 + ["b"] * 50, "loc": [0.0] * 100})
        d = frame.with_columns(
            d = expr.stats.expon.rvs("loc", 1.0, random_state=5).over("g"))["d"].to_list()
        assert d[:50] == d[50:]

        d = (frame.group_by("g", maintain_order=True)
            .agg(expr.stats.expon.rvs("loc", 1.0, random_state=5)))["loc"].to_list()
        assert d[0] == d[1]

        # ... and it is not a property of the seed: an unseeded expression draws one
        # base seed per call, and the call is flat, so the groups still coincide
        d = frame.with_columns(
            d = expr.stats.expon.rvs("loc", 1.0).over("g"))["d"].to_list()
        assert d[:50] == d[50:]

        # ... and a global row index is the documented fix
        d = (frame.with_row_index("i")
            .with_columns(d = expr.stats.expon.rvs("loc", 1.0, random_state=5, index="i").over("g"))
            )["d"].to_list()
        assert d[:50] != d[50:]

        # Documented caveat: independent columns need distinct seeds
        out = pl.DataFrame({"loc": [0.0] * 100}).with_columns(
            x = expr.stats.expon.rvs("loc", 1.0, random_state=1),
            y = expr.stats.expon.rvs("loc", 1.0, random_state=2),
        )
        assert out["x"].to_list() != out["y"].to_list()

    def test_12(self):
        # The expression must accept the same seeds the eager form does, which means
        # the whole u64 range has to survive the pickled kwargs boundary
        for random_state in [0, 2**53, 2**63 - 1, 2**63, 2**64 - 1]:
            out = (pl.LazyFrame({"loc": [0.0] * 4})
                .select(d = expr.stats.expon.rvs("loc", 1.0, random_state=random_state))
                .collect())
            assert out.height == 4
            assert all(v > 0.0 for v in out["d"].to_list())

        # Seeds either side of the signed boundary stay distinct
        def draw(random_state):
            return (pl.LazyFrame({"loc": [0.0] * 50})
                .select(d = expr.stats.expon.rvs("loc", 1.0, random_state=random_state))
                .collect())["d"].to_list()
        assert draw(2**63 - 1) != draw(2**63)

        # Rejected the same way the eager form rejects them, and on the Python side -
        # `_seed_to_i64` raises while the expression is being built, not at collect
        for random_state in ["abc", -1, 1.5, 2**64]:
            with pytest.raises(Exception):
                expr.stats.expon.rvs("loc", 1.0, random_state=random_state)

#-----------------------------------------------------------------------------#
# ---- EXPON.PDF(x, loc, scale)
#-----------------------------------------------------------------------------#
class TestExponPDF:
    def test_01(self):
        xs     = np.array([0.0, 1.0, 2.0, 7.5, 0.5, 3.0, -1.0, 0.0, 5.0, 5.0, 10.0, 0.0,   0.0,  0.0, 100.0, 2.5e-98, 1.0])
        locs   = np.array([0.0, 0.0, 0.0, 2.5, 0.0, 0.0,  0.0, 5.0, 5.0, 5.0, -5.0, 0.0,   0.0,  0.0,   0.0, 0.0, 0.0])
        scales = np.array([1.0, 1.0, 3.0, 4.0, 0.5, 2.0,  1.0, 1.0, 1.0, 2.0,  3.0, 100.0, 0.01, 1e6,   1.0, 1e-100, float('inf')])
        outs = np.array([rl.expon.pdf(x, loc, scale) for (x, loc, scale) in zip(xs, locs, scales)])
        refs = sc.expon.pdf(xs, locs, scales)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
        assert rl.expon.pdf(7.367e-321, 0.0, 1e-323) == pytest.approx(0.1732403644032788, abs=abs_thresh, rel=rel_thresh) # Value returned from mpmath
        assert rl.expon.pdf(7.46e-318, 0, 1e-320) == pytest.approx(0.0001029612021848786, abs=abs_thresh, rel=rel_thresh) # Value returned from mpmath
        assert rl.expon.pdf(7.45e-298, 0, 1e-300) == pytest.approx(2.8223507304719374e-24, abs=abs_thresh, rel=rel_thresh) # Value returned from mpmath
        assert rl.expon.pdf(7.5, 2.5, 4.0) == pytest.approx(0.07162619921504752, abs=abs_thresh, rel=rel_thresh) # Value returned from mpmath
 
    def test_02(self):
        rng    = np.random.RandomState(42)
        xs     = rng.uniform(-1000.0, 1000.0, 1000)
        locs   = rng.uniform(-1000.0, 1000.0, 1000)
        scales = rng.uniform(0.00001, 1000.0, 1000)
        outs = np.array([rl.expon.pdf(x, loc, scale) for (x, loc, scale) in zip(xs, locs, scales)])
        refs = sc.expon.pdf(xs, locs, scales)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
 
    def test_03(self):
        rng    = np.random.RandomState(2024)
        locs   = rng.uniform(-1000.0, 1000.0, 1000)
        scales = rng.uniform(0.00001, 100.0, 1000)
        xs     = locs + rng.uniform(0.0, 50.0, 1000) * scales
        outs = np.array([rl.expon.pdf(x, loc, scale) for (x, loc, scale) in zip(xs, locs, scales)])
        refs = np.array([sc.expon.pdf(x, loc, scale) for (x, loc, scale) in zip(xs, locs, scales)])
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
        assert np.all(outs > 0.0)

    def test_04(self):
        for x in [float('inf'), float('-inf'), float('nan'), "abc", None, [1.0], complex(1, 1)]:
            with pytest.raises(Exception):
                rl.expon.pdf(x, 0.0, 1.0)

    def test_05(self):
        for loc in [float('inf'), float('-inf'), float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.expon.pdf(0.0, loc, 1.0)
 
    def test_06(self):
        for scale in [0.0, -1.0, -0.5, float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.expon.pdf(0.0, 0.0, scale)

    def test_07(self):
        # Multiple Polars Series
        assert rl.expon.pdf(pl.Series([0.5, 2.0])).to_list() == [
            rl.expon.pdf(0.5), rl.expon.pdf(2.0)
        ]
        assert rl.expon.pdf(2.0, pl.Series([0.0, 1.0])).to_list() == [
            rl.expon.pdf(2.0, 0.0), rl.expon.pdf(2.0, 1.0)
        ]
        assert rl.expon.pdf(pl.Series([0.5, 7.5]), pl.Series([0.0, 2.5]),
                            pl.Series([1.0, 4.0])).to_list() == [
            rl.expon.pdf(0.5, 0.0, 1.0), rl.expon.pdf(7.5, 2.5, 4.0)
        ]

        # A length-1 Series broadcasts like a scalar
        assert rl.expon.pdf(pl.Series([0.5, 2.0]), pl.Series([0.0])).to_list() == [
            rl.expon.pdf(0.5), rl.expon.pdf(2.0)
        ]

        # The result is Float64 and named after the first Series argument
        assert rl.expon.pdf(pl.Series("x", [0.5, 2.0])).name == "x"
        assert rl.expon.pdf(2.0, pl.Series("loc", [0.0, 1.0])).name == "loc"
        assert rl.expon.pdf(2.0, 0.0, pl.Series("scale", [1.0, 2.0])).name == "scale"
        assert rl.expon.pdf(pl.Series([0.5, 2.0])).dtype == pl.Float64

        # An integer column is cast to Float64, it is not rejected
        assert rl.expon.pdf(pl.Series([1, 2])).to_list() == [
            rl.expon.pdf(1.0), rl.expon.pdf(2.0)
        ]

        # A DataFrame column is just a Series
        frame = pl.DataFrame({"x": [0.5, 7.5], "loc": [0.0, 2.5], "scale": [1.0, 4.0]})
        assert rl.expon.pdf(frame["x"], frame["loc"], frame["scale"]).to_list() == [
            rl.expon.pdf(0.5, 0.0, 1.0), rl.expon.pdf(7.5, 2.5, 4.0)
        ]

        # Input Violations
        assert rl.expon.pdf(pl.Series([2.0, None])).to_list()[1] is None
        assert rl.expon.pdf(2.0, pl.Series([0.0, None])).to_list()[1] is None
        assert rl.expon.pdf(2.0, 0.0, pl.Series([1.0, None])).to_list()[1] is None
        assert all(x is None for x in rl.expon.pdf(pl.Series([None, None])).to_list())
        assert rl.expon.pdf(pl.Series([2.0, float("inf")])).to_list()[1] is None       # x not finite
        assert rl.expon.pdf(pl.Series([2.0, float("-inf")])).to_list()[1] is None      # x not finite
        assert rl.expon.pdf(pl.Series([2.0, float("nan")])).to_list()[1] is None       # x not finite
        assert rl.expon.pdf(2.0, pl.Series([0.0, float("inf")])).to_list()[1] is None  # loc not finite
        assert rl.expon.pdf(2.0, pl.Series([0.0, float("nan")])).to_list()[1] is None  # loc not finite
        assert rl.expon.pdf(2.0, 0.0, pl.Series([1.0, 0.0])).to_list()[1] is None      # scale <= 0
        assert rl.expon.pdf(2.0, 0.0, pl.Series([1.0, -1.0])).to_list()[1] is None     # scale <= 0
        assert rl.expon.pdf(2.0, 0.0, pl.Series([1.0, float("nan")])).to_list()[1] is None

        # `scale = +inf` is a value, not a violation: the density flattens onto 0
        assert rl.expon.pdf(2.0, 0.0, pl.Series([float("inf")])).to_list() == [0.0]

        # Below the support is a value, not a violation
        assert rl.expon.pdf(pl.Series([-1.0, 2.0])).to_list()[0] == 0.0
        assert rl.expon.pdf(pl.Series([1.0, 6.0]), 5.0).to_list()[0] == 0.0

        # The scalar path stays strict where the Series path nulls
        with pytest.raises(Exception):
            rl.expon.pdf(2.0, 0.0, 0.0)

        # Length of inputs mismatch
        with pytest.raises(ValueError, match="lengths don't match"):
            rl.expon.pdf(pl.Series([0.5, 2.0, 7.0]), pl.Series([0.0, 1.0]))

    def test_08(self):
        data = {"x": [0.5, 7.5], "loc": [0.0, 2.5], "scale": [1.0, 4.0]}
        want = [rl.expon.pdf(0.5, 0.0, 1.0), rl.expon.pdf(7.5, 2.5, 4.0)]

        # Polars DataFrame
        out = pl.DataFrame(data).with_columns(
            result = expr.stats.expon.pdf("x", "loc", "scale"))
        assert out.columns == ["x", "loc", "scale", "result"]
        assert out["result"].dtype == pl.Float64
        assert out["result"].to_list() == want

        # Polars LazyFrame
        assert (pl.LazyFrame(data)
            .select(result = expr.stats.expon.pdf(pl.col("x"), pl.col("loc"), pl.col("scale")))
            .collect())["result"].to_list() == want

        # Literals broadcast against columns
        assert (pl.LazyFrame({"x": [0.5, 2.0]})
            .select(result = expr.stats.expon.pdf("x", 0.0, 3.0))
            .collect())["result"].to_list() == [
                rl.expon.pdf(0.5, 0.0, 3.0), rl.expon.pdf(2.0, 0.0, 3.0)]

        # `loc` and `scale` default to 0 and 1 and are broadcastable per row
        assert (pl.LazyFrame({"x": [0.5, 2.0], "loc": [0.0, 1.0]})
            .select(result = expr.stats.expon.pdf("x", "loc"))
            .collect())["result"].to_list() == [
                rl.expon.pdf(0.5), rl.expon.pdf(2.0, 1.0)]

        # A bad row nulls that row rather than aborting the query
        assert (pl.LazyFrame({"x": [0.5, float("inf"), float("nan"), None]})
            .select(result = expr.stats.expon.pdf("x"))
            .collect())["result"].to_list() == [rl.expon.pdf(0.5), None, None, None]
        assert (pl.LazyFrame({"loc": [0.0, float("inf"), None]})
            .select(result = expr.stats.expon.pdf(2.0, "loc"))
            .collect())["result"].to_list() == [rl.expon.pdf(2.0), None, None]
        assert (pl.LazyFrame({"scale": [1.0, 0.0, -1.0, float("nan"), None]})
            .select(result = expr.stats.expon.pdf(2.0, 0.0, "scale"))
            .collect())["result"].to_list() == [rl.expon.pdf(2.0), None, None, None, None]

        # The streaming engine agrees with the in-memory one
        lf = pl.LazyFrame({"x": [i / 10 for i in range(200)]}) \
            .select(result = expr.stats.expon.pdf("x", 0.0, 2.0))
        assert lf.collect(engine="streaming")["result"].to_list() == \
               lf.collect(engine="in-memory")["result"].to_list()

#-----------------------------------------------------------------------------#
# ---- EXPON.CDF(x, loc, scale)
#-----------------------------------------------------------------------------#
class TestExponCDF:
    def test_01(self):
        xs     = np.array([0.0, 1.0, 2.0, 7.5, 0.5, 3.0, -1.0, 0.0, 5.0, 5.0, 10.0, 0.0,   0.0,  0.0, 100.0, 2.5e-98, 1.0])
        locs   = np.array([0.0, 0.0, 0.0, 2.5, 0.0, 0.0,  0.0, 5.0, 5.0, 5.0, -5.0, 0.0,   0.0,  0.0,   0.0, 0.0, 0.0])
        scales = np.array([1.0, 1.0, 3.0, 4.0, 0.5, 2.0,  1.0, 1.0, 1.0, 2.0,  3.0, 100.0, 0.01, 1e6,   1.0, 1e-100, float('inf')])
        outs = np.array([rl.expon.cdf(x, loc, scale) for (x, loc, scale) in zip(xs, locs, scales)])
        refs = sc.expon.cdf(xs, locs, scales)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
        assert rl.expon.cdf(1.0) == pytest.approx(0.6321205588285577, abs=abs_thresh, rel=rel_thresh) # Value returned from mpmath
        assert rl.expon.cdf(2.0, 0.0, 3.0) == pytest.approx(0.486582880967408, abs=abs_thresh, rel=rel_thresh) # Value returned from mpmath
        assert rl.expon.cdf(7.5, 2.5, 4.0) == pytest.approx(0.7134952031398099, abs=abs_thresh, rel=rel_thresh) # Value returned from mpmath
 
    def test_02(self):
        rng    = np.random.RandomState(101)
        xs     = rng.uniform(-1000.0, 1000.0, 1000)
        locs   = rng.uniform(-1000.0, 1000.0, 1000)
        scales = rng.uniform(0.00001, 1000.0, 1000)
        outs = np.array([rl.expon.cdf(x, loc, scale) for (x, loc, scale) in zip(xs, locs, scales)])
        refs = sc.expon.cdf(xs, locs, scales)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
 
    def test_03(self):
        xs     = np.array([1e-17, 1e-10, 1e-5, 1e-300, 700.0, 40.0, 1e-8, 2.5e-98, 1e-320, 0.0, -1e10, 0.0, -5.0, 2.0,          1.0])
        locs   = np.array([  0.0,   0.0,  0.0,    0.0,   0.0,  0.0,  0.0,     0.0,    0.0, 0.0,   0.0, 0.0,  0.0, 5.0,          0.0])
        scales = np.array([  1.0,   1.0,  1.0,    1.0,   1.0,  1.0, 1e-8,  1e-100, 1e-323, 1e6,   1.0, 1.0,  1.0, 1.0, float('inf')])
        outs = np.array([rl.expon.cdf(x, loc, scale) for (x, loc, scale) in zip(xs, locs, scales)])
        refs = sc.expon.cdf(xs, locs, scales)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
        assert rl.expon.cdf(1e300, 0.0, 1e-300) == 1.0
        assert rl.expon.cdf(5e-324) == pytest.approx(4.940656458412465e-324, abs=abs_thresh, rel=rel_thresh)
 
    def test_04(self):
        for x in [float('inf'), float('-inf'), float('nan'), "abc", None, [1.0], complex(1, 1)]:
            with pytest.raises(Exception):
                rl.expon.cdf(x, 0.0, 1.0)
 
    def test_05(self):
        for loc in [float('inf'), float('-inf'), float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.expon.cdf(0.0, loc, 1.0)
 
    def test_06(self):
        for scale in [0.0, -1.0, -0.5, float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.expon.cdf(0.0, 0.0, scale)

    def test_07(self):
        # Multiple Polars Series
        assert rl.expon.cdf(pl.Series([0.5, 2.0])).to_list() == [
            rl.expon.cdf(0.5), rl.expon.cdf(2.0)
        ]
        assert rl.expon.cdf(2.0, pl.Series([0.0, 1.0])).to_list() == [
            rl.expon.cdf(2.0, 0.0), rl.expon.cdf(2.0, 1.0)
        ]
        assert rl.expon.cdf(pl.Series([0.5, 7.5]), pl.Series([0.0, 2.5]),
                            pl.Series([1.0, 4.0])).to_list() == [
            rl.expon.cdf(0.5, 0.0, 1.0), rl.expon.cdf(7.5, 2.5, 4.0)
        ]

        # A length-1 Series broadcasts like a scalar
        assert rl.expon.cdf(pl.Series([0.5, 2.0]), pl.Series([0.0])).to_list() == [
            rl.expon.cdf(0.5), rl.expon.cdf(2.0)
        ]

        # The result is Float64 and named after the first Series argument
        assert rl.expon.cdf(pl.Series("x", [0.5, 2.0])).name == "x"
        assert rl.expon.cdf(2.0, pl.Series("loc", [0.0, 1.0])).name == "loc"
        assert rl.expon.cdf(2.0, 0.0, pl.Series("scale", [1.0, 2.0])).name == "scale"
        assert rl.expon.cdf(pl.Series([0.5, 2.0])).dtype == pl.Float64

        # An integer column is cast to Float64, it is not rejected
        assert rl.expon.cdf(pl.Series([1, 2])).to_list() == [
            rl.expon.cdf(1.0), rl.expon.cdf(2.0)
        ]

        # A DataFrame column is just a Series
        frame = pl.DataFrame({"x": [0.5, 7.5], "loc": [0.0, 2.5], "scale": [1.0, 4.0]})
        assert rl.expon.cdf(frame["x"], frame["loc"], frame["scale"]).to_list() == [
            rl.expon.cdf(0.5, 0.0, 1.0), rl.expon.cdf(7.5, 2.5, 4.0)
        ]

        # Input Violations
        assert rl.expon.cdf(pl.Series([2.0, None])).to_list()[1] is None
        assert rl.expon.cdf(2.0, pl.Series([0.0, None])).to_list()[1] is None
        assert rl.expon.cdf(2.0, 0.0, pl.Series([1.0, None])).to_list()[1] is None
        assert all(x is None for x in rl.expon.cdf(pl.Series([None, None])).to_list())
        assert rl.expon.cdf(pl.Series([2.0, float("inf")])).to_list()[1] is None       # x not finite
        assert rl.expon.cdf(pl.Series([2.0, float("-inf")])).to_list()[1] is None      # x not finite
        assert rl.expon.cdf(pl.Series([2.0, float("nan")])).to_list()[1] is None       # x not finite
        assert rl.expon.cdf(2.0, pl.Series([0.0, float("inf")])).to_list()[1] is None  # loc not finite
        assert rl.expon.cdf(2.0, pl.Series([0.0, float("nan")])).to_list()[1] is None  # loc not finite
        assert rl.expon.cdf(2.0, 0.0, pl.Series([1.0, 0.0])).to_list()[1] is None      # scale <= 0
        assert rl.expon.cdf(2.0, 0.0, pl.Series([1.0, -1.0])).to_list()[1] is None     # scale <= 0
        assert rl.expon.cdf(2.0, 0.0, pl.Series([1.0, float("nan")])).to_list()[1] is None

        # `scale = +inf` is a value, not a violation: z collapses to 0, so F(x) = 0
        assert rl.expon.cdf(2.0, 0.0, pl.Series([float("inf")])).to_list() == [0.0]

        # Below the support is a value, not a violation
        assert rl.expon.cdf(pl.Series([-1.0, 2.0])).to_list()[0] == 0.0
        assert rl.expon.cdf(pl.Series([1.0, 6.0]), 5.0).to_list()[0] == 0.0

        # The scalar path stays strict where the Series path nulls
        with pytest.raises(Exception):
            rl.expon.cdf(2.0, 0.0, 0.0)

        # Length of inputs mismatch
        with pytest.raises(ValueError, match="lengths don't match"):
            rl.expon.cdf(pl.Series([0.5, 2.0, 7.0]), pl.Series([0.0, 1.0]))

    def test_08(self):
        data = {"x": [0.5, 7.5], "loc": [0.0, 2.5], "scale": [1.0, 4.0]}
        want = [rl.expon.cdf(0.5, 0.0, 1.0), rl.expon.cdf(7.5, 2.5, 4.0)]

        # Polars DataFrame
        out = pl.DataFrame(data).with_columns(
            result = expr.stats.expon.cdf("x", "loc", "scale"))
        assert out.columns == ["x", "loc", "scale", "result"]
        assert out["result"].dtype == pl.Float64
        assert out["result"].to_list() == want

        # Polars LazyFrame
        assert (pl.LazyFrame(data)
            .select(result = expr.stats.expon.cdf(pl.col("x"), pl.col("loc"), pl.col("scale")))
            .collect())["result"].to_list() == want

        # Literals broadcast against columns
        assert (pl.LazyFrame({"x": [0.5, 2.0]})
            .select(result = expr.stats.expon.cdf("x", 0.0, 3.0))
            .collect())["result"].to_list() == [
                rl.expon.cdf(0.5, 0.0, 3.0), rl.expon.cdf(2.0, 0.0, 3.0)]

        # `loc` and `scale` default to 0 and 1 and are broadcastable per row
        assert (pl.LazyFrame({"x": [0.5, 2.0], "loc": [0.0, 1.0]})
            .select(result = expr.stats.expon.cdf("x", "loc"))
            .collect())["result"].to_list() == [
                rl.expon.cdf(0.5), rl.expon.cdf(2.0, 1.0)]

        # A bad row nulls that row rather than aborting the query
        assert (pl.LazyFrame({"x": [0.5, float("inf"), float("nan"), None]})
            .select(result = expr.stats.expon.cdf("x"))
            .collect())["result"].to_list() == [rl.expon.cdf(0.5), None, None, None]
        assert (pl.LazyFrame({"loc": [0.0, float("inf"), None]})
            .select(result = expr.stats.expon.cdf(2.0, "loc"))
            .collect())["result"].to_list() == [rl.expon.cdf(2.0), None, None]
        assert (pl.LazyFrame({"scale": [1.0, 0.0, -1.0, float("nan"), None]})
            .select(result = expr.stats.expon.cdf(2.0, 0.0, "scale"))
            .collect())["result"].to_list() == [rl.expon.cdf(2.0), None, None, None, None]

        # The streaming engine agrees with the in-memory one
        lf = pl.LazyFrame({"x": [i / 10 for i in range(200)]}) \
            .select(result = expr.stats.expon.cdf("x", 0.0, 2.0))
        assert lf.collect(engine="streaming")["result"].to_list() == \
               lf.collect(engine="in-memory")["result"].to_list()

        # cdf + sf == 1 row by row, inside a single query
        out = (pl.LazyFrame({"x": [0.1, 0.5, 1.0, 4.0, 20.0]})
            .select(c = expr.stats.expon.cdf("x", 0.0, 2.0),
                    s = expr.stats.expon.sf("x", 0.0, 2.0))
            .collect())
        assert [c + s for c, s in zip(out["c"].to_list(), out["s"].to_list())] == \
               pytest.approx([1.0] * 5, abs=abs_thresh, rel=rel_thresh)

#-----------------------------------------------------------------------------#
# ---- EXPON.SF(x, loc, scale)
#-----------------------------------------------------------------------------#
class TestExponSF:
    def test_01(self):
        xs     = np.array([0.0, 1.0, 2.0, 7.5, 0.5, 3.0, -1.0, 0.0, 5.0, 5.0, 10.0, 0.0,   0.0,  0.0, 100.0, 2.5e-98, 1.0])
        locs   = np.array([0.0, 0.0, 0.0, 2.5, 0.0, 0.0,  0.0, 5.0, 5.0, 5.0, -5.0, 0.0,   0.0,  0.0,   0.0, 0.0, 0.0])
        scales = np.array([1.0, 1.0, 3.0, 4.0, 0.5, 2.0,  1.0, 1.0, 1.0, 2.0,  3.0, 100.0, 0.01, 1e6,   1.0, 1e-100, float('inf')])
        outs = np.array([rl.expon.sf(x, loc, scale) for (x, loc, scale) in zip(xs, locs, scales)])
        refs = sc.expon.sf(xs, locs, scales)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))

    def test_02(self):
        rng    = np.random.RandomState(202)
        xs     = rng.uniform(-1000.0, 1000.0, 1000)
        locs   = rng.uniform(-1000.0, 1000.0, 1000)
        scales = rng.uniform(0.00001, 1000.0, 1000)
        outs = np.array([rl.expon.sf(x, loc, scale) for (x, loc, scale) in zip(xs, locs, scales)])
        refs = sc.expon.sf(xs, locs, scales)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))

    def test_03(self):
        xs     = np.array([1e-17, 1e-10, 1e-5, 1e-300, 700.0, 40.0, 1e-8, 2.5e-98, 1e-320, 0.0, -1e10, 0.0, -5.0, 2.0,          1.0, 100, 5e-324])
        locs   = np.array([  0.0,   0.0,  0.0,    0.0,   0.0,  0.0,  0.0,     0.0,    0.0, 0.0,   0.0, 0.0,  0.0, 5.0,          0.0, 0.0,    0.0])
        scales = np.array([  1.0,   1.0,  1.0,    1.0,   1.0,  1.0, 1e-8,  1e-100, 1e-323, 1e6,   1.0, 1.0,  1.0, 1.0, float('inf'), 1.0,    1.0])
        outs = np.array([rl.expon.sf(x, loc, scale) for (x, loc, scale) in zip(xs, locs, scales)])
        refs = sc.expon.sf(xs, locs, scales)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
        assert rl.expon.sf(1e300, 0.0, 1e-300) == 0.0

    def test_04(self):
        for x in [float('inf'), float('-inf'), float('nan'), "abc", None, [1.0], complex(1, 1)]:
            with pytest.raises(Exception):
                rl.expon.sf(x, 0.0, 1.0)

    def test_05(self):
        for loc in [float('inf'), float('-inf'), float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.expon.sf(0.0, loc, 1.0)

    def test_06(self):
        for scale in [0.0, -1.0, -0.5, float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.expon.sf(0.0, 0.0, scale)

    def test_07(self):
        # Multiple Polars Series
        assert rl.expon.sf(pl.Series([0.5, 2.0])).to_list() == [
            rl.expon.sf(0.5), rl.expon.sf(2.0)
        ]
        assert rl.expon.sf(2.0, pl.Series([0.0, 1.0])).to_list() == [
            rl.expon.sf(2.0, 0.0), rl.expon.sf(2.0, 1.0)
        ]
        assert rl.expon.sf(pl.Series([0.5, 7.5]), pl.Series([0.0, 2.5]),
                            pl.Series([1.0, 4.0])).to_list() == [
            rl.expon.sf(0.5, 0.0, 1.0), rl.expon.sf(7.5, 2.5, 4.0)
        ]

        # A length-1 Series broadcasts like a scalar
        assert rl.expon.sf(pl.Series([0.5, 2.0]), pl.Series([0.0])).to_list() == [
            rl.expon.sf(0.5), rl.expon.sf(2.0)
        ]

        # The result is Float64 and named after the first Series argument
        assert rl.expon.sf(pl.Series("x", [0.5, 2.0])).name == "x"
        assert rl.expon.sf(2.0, pl.Series("loc", [0.0, 1.0])).name == "loc"
        assert rl.expon.sf(2.0, 0.0, pl.Series("scale", [1.0, 2.0])).name == "scale"
        assert rl.expon.sf(pl.Series([0.5, 2.0])).dtype == pl.Float64

        # An integer column is cast to Float64, it is not rejected
        assert rl.expon.sf(pl.Series([1, 2])).to_list() == [
            rl.expon.sf(1.0), rl.expon.sf(2.0)
        ]

        # A DataFrame column is just a Series
        frame = pl.DataFrame({"x": [0.5, 7.5], "loc": [0.0, 2.5], "scale": [1.0, 4.0]})
        assert rl.expon.sf(frame["x"], frame["loc"], frame["scale"]).to_list() == [
            rl.expon.sf(0.5, 0.0, 1.0), rl.expon.sf(7.5, 2.5, 4.0)
        ]

        # Input Violations
        assert rl.expon.sf(pl.Series([2.0, None])).to_list()[1] is None
        assert rl.expon.sf(2.0, pl.Series([0.0, None])).to_list()[1] is None
        assert rl.expon.sf(2.0, 0.0, pl.Series([1.0, None])).to_list()[1] is None
        assert all(x is None for x in rl.expon.sf(pl.Series([None, None])).to_list())
        assert rl.expon.sf(pl.Series([2.0, float("inf")])).to_list()[1] is None       # x not finite
        assert rl.expon.sf(pl.Series([2.0, float("-inf")])).to_list()[1] is None      # x not finite
        assert rl.expon.sf(pl.Series([2.0, float("nan")])).to_list()[1] is None       # x not finite
        assert rl.expon.sf(2.0, pl.Series([0.0, float("inf")])).to_list()[1] is None  # loc not finite
        assert rl.expon.sf(2.0, pl.Series([0.0, float("nan")])).to_list()[1] is None  # loc not finite
        assert rl.expon.sf(2.0, 0.0, pl.Series([1.0, 0.0])).to_list()[1] is None      # scale <= 0
        assert rl.expon.sf(2.0, 0.0, pl.Series([1.0, -1.0])).to_list()[1] is None     # scale <= 0
        assert rl.expon.sf(2.0, 0.0, pl.Series([1.0, float("nan")])).to_list()[1] is None

        # `scale = +inf` is a value, not a violation: z collapses to 0, so S(x) = 1
        assert rl.expon.sf(2.0, 0.0, pl.Series([float("inf")])).to_list() == [1.0]

        # Below the support is a value, not a violation
        assert rl.expon.sf(pl.Series([-1.0, 2.0])).to_list()[0] == 1.0
        assert rl.expon.sf(pl.Series([1.0, 6.0]), 5.0).to_list()[0] == 1.0

        # The scalar path stays strict where the Series path nulls
        with pytest.raises(Exception):
            rl.expon.sf(2.0, 0.0, 0.0)

        # Length of inputs mismatch
        with pytest.raises(ValueError, match="lengths don't match"):
            rl.expon.sf(pl.Series([0.5, 2.0, 7.0]), pl.Series([0.0, 1.0]))

    def test_08(self):
        data = {"x": [0.5, 7.5], "loc": [0.0, 2.5], "scale": [1.0, 4.0]}
        want = [rl.expon.sf(0.5, 0.0, 1.0), rl.expon.sf(7.5, 2.5, 4.0)]

        # Polars DataFrame
        out = pl.DataFrame(data).with_columns(
            result = expr.stats.expon.sf("x", "loc", "scale"))
        assert out.columns == ["x", "loc", "scale", "result"]
        assert out["result"].dtype == pl.Float64
        assert out["result"].to_list() == want

        # Polars LazyFrame
        assert (pl.LazyFrame(data)
            .select(result = expr.stats.expon.sf(pl.col("x"), pl.col("loc"), pl.col("scale")))
            .collect())["result"].to_list() == want

        # Literals broadcast against columns
        assert (pl.LazyFrame({"x": [0.5, 2.0]})
            .select(result = expr.stats.expon.sf("x", 0.0, 3.0))
            .collect())["result"].to_list() == [
                rl.expon.sf(0.5, 0.0, 3.0), rl.expon.sf(2.0, 0.0, 3.0)]

        # `loc` and `scale` default to 0 and 1 and are broadcastable per row
        assert (pl.LazyFrame({"x": [0.5, 2.0], "loc": [0.0, 1.0]})
            .select(result = expr.stats.expon.sf("x", "loc"))
            .collect())["result"].to_list() == [
                rl.expon.sf(0.5), rl.expon.sf(2.0, 1.0)]

        # A bad row nulls that row rather than aborting the query
        assert (pl.LazyFrame({"x": [0.5, float("inf"), float("nan"), None]})
            .select(result = expr.stats.expon.sf("x"))
            .collect())["result"].to_list() == [rl.expon.sf(0.5), None, None, None]
        assert (pl.LazyFrame({"loc": [0.0, float("inf"), None]})
            .select(result = expr.stats.expon.sf(2.0, "loc"))
            .collect())["result"].to_list() == [rl.expon.sf(2.0), None, None]
        assert (pl.LazyFrame({"scale": [1.0, 0.0, -1.0, float("nan"), None]})
            .select(result = expr.stats.expon.sf(2.0, 0.0, "scale"))
            .collect())["result"].to_list() == [rl.expon.sf(2.0), None, None, None, None]

        # The streaming engine agrees with the in-memory one
        lf = pl.LazyFrame({"x": [i / 10 for i in range(200)]}) \
            .select(result = expr.stats.expon.sf("x", 0.0, 2.0))
        assert lf.collect(engine="streaming")["result"].to_list() == \
               lf.collect(engine="in-memory")["result"].to_list()

#-----------------------------------------------------------------------------#
# ---- EXPON.PPF(q, loc, scale)
#-----------------------------------------------------------------------------#
class TestExponPPF:
    def test_01(self):
        qs     = np.array([0.5, 0.6321205588285577, 0.486582880967408, 0.7134952031398099, 0.25, 0.75, 0.95, 0.99, 0.5,  0.5, 0.5, 0.001, 0.9999, 0.0001,   0.5,  0.5,     0.5, 0.95])
        locs   = np.array([0.0,                0.0,              0.0,                 2.5,  0.0,  0.0,  0.0,  0.0, 5.0, -5.0, 0.0,   0.0,    0.0,    0.0, 100.0,  0.0, -1000.0,  2.5])
        scales = np.array([1.0,                1.0,              3.0,                 4.0,  1.0,  1.0,  1.0,  1.0, 1.0,  2.0, 3.0,   1.0,    1.0,    1.0,  10.0, 1e-6,     1e6,  4.0])
        outs = np.array([rl.expon.ppf(q, loc, scale) for (q, loc, scale) in zip(qs, locs, scales)])
        refs = sc.expon.ppf(qs, locs, scales)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
        
    def test_02(self):
        rng    = np.random.RandomState(303)
        qs     = rng.uniform(0.00001, 0.99999, 1000)
        locs   = rng.uniform(-1000.0, 1000.0, 1000)
        scales = rng.uniform(0.00001, 1000.0, 1000)
        outs = np.array([rl.expon.ppf(q, loc, scale) for (q, loc, scale) in zip(qs, locs, scales)])
        refs = sc.expon.ppf(qs, locs, scales)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
        assert np.all(outs >= locs)
 
    def test_03(self):
        qs     = np.array([0.0, 1.0, 1e-17, 1e-10, 1e-300, 0.99999, 0.00001,  0.5,  0.5,    0.5, 5e-324, 1e-300, 0.9999999999999999, 0.0])
        locs   = np.array([0.0, 0.0,   0.0,   0.0,    0.0,     0.0,     0.0,  1e6, -1e6,    0.0,    0.0,    0.0,                0.0, 7.0])
        scales = np.array([1.0, 1.0,   1.0,   1.0,    1.0,     1.0,     1.0, 1e-6,  1e6, 1e-300,    1.0,  1e300,                1.0, 2.0])
        outs = np.array([rl.expon.ppf(q, loc, scale) for (q, loc, scale) in zip(qs, locs, scales)])
        refs = sc.expon.ppf(qs, locs, scales)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
        assert rl.expon.ppf(0.5, 0.0, float('inf')) == float('inf')
        assert rl.expon.ppf(0.0, 7.0, float('inf')) == 7.0
 
    def test_04(self):
        for q in [-0.1, -1.0, 1.1, 2.0, float('inf'), float('-inf'), float('nan'), "abc", None, [1.0], complex(1, 1)]:
            with pytest.raises(Exception):
                rl.expon.ppf(q, 0.0, 1.0)
 
    def test_05(self):
        for loc in [float('inf'), float('-inf'), float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.expon.ppf(0.5, loc, 1.0)
 
    def test_06(self):
        for scale in [0.0, -1.0, -0.5, float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.expon.ppf(0.5, 0.0, scale)

    def test_07(self):
        # Multiple Polars Series
        assert rl.expon.ppf(pl.Series([0.25, 0.75])).to_list() == [
            rl.expon.ppf(0.25), rl.expon.ppf(0.75)
        ]
        assert rl.expon.ppf(pl.Series([0.5, 0.95]), pl.Series([0.0, 2.5]),
                            pl.Series([1.0, 4.0])).to_list() == [
            rl.expon.ppf(0.5, 0.0, 1.0), rl.expon.ppf(0.95, 2.5, 4.0)
        ]

        # A length-1 Series broadcasts like a scalar
        assert rl.expon.ppf(pl.Series([0.25, 0.75]), pl.Series([2.0])).to_list() == [
            rl.expon.ppf(0.25, 2.0), rl.expon.ppf(0.75, 2.0)
        ]

        # The result is Float64 and named after the first Series argument
        assert rl.expon.ppf(pl.Series("q", [0.25, 0.75])).name == "q"
        assert rl.expon.ppf(0.5, pl.Series("loc", [0.0, 1.0])).name == "loc"
        assert rl.expon.ppf(pl.Series([0.25, 0.75])).dtype == pl.Float64

        # An integer column is cast to Float64, it is not rejected
        assert rl.expon.ppf(pl.Series([0, 1])).to_list() == [
            rl.expon.ppf(0.0), rl.expon.ppf(1.0)
        ]

        # `ppf` inverts `cdf` row by row
        qs = pl.Series([0.05, 0.25, 0.5, 0.75, 0.95])
        assert rl.expon.cdf(rl.expon.ppf(qs, 1.0, 2.0), 1.0, 2.0).to_list() == \
               pytest.approx(qs.to_list(), abs=abs_thresh, rel=rel_thresh)

        # Documented boundaries: q == 0 is the support boundary `loc`, even when the
        # scale is infinite; q == 1 and scale == +inf are both +inf
        assert rl.expon.ppf(pl.Series([0.0, 1.0]), 7.0).to_list()[0] == 7.0
        assert math.isinf(rl.expon.ppf(pl.Series([0.0, 1.0]), 7.0).to_list()[1])
        assert rl.expon.ppf(pl.Series([0.0]), 7.0, float("inf")).to_list() == [7.0]
        assert math.isinf(rl.expon.ppf(0.5, 0.0, pl.Series([float("inf")])).to_list()[0])

        # Input Violations
        assert rl.expon.ppf(pl.Series([0.5, None])).to_list()[1] is None
        assert rl.expon.ppf(0.5, pl.Series([0.0, None])).to_list()[1] is None
        assert rl.expon.ppf(0.5, 0.0, pl.Series([1.0, None])).to_list()[1] is None
        assert all(x is None for x in rl.expon.ppf(pl.Series([None, None])).to_list())
        assert rl.expon.ppf(pl.Series([0.5, -0.1])).to_list()[1] is None               # q outside [0; 1]
        assert rl.expon.ppf(pl.Series([0.5, 1.1])).to_list()[1] is None                # q outside [0; 1]
        assert rl.expon.ppf(pl.Series([0.5, float("nan")])).to_list()[1] is None       # q not finite
        assert rl.expon.ppf(pl.Series([0.5, float("inf")])).to_list()[1] is None       # q not finite
        assert rl.expon.ppf(0.5, pl.Series([0.0, float("inf")])).to_list()[1] is None  # loc not finite
        assert rl.expon.ppf(0.5, 0.0, pl.Series([1.0, 0.0])).to_list()[1] is None      # scale <= 0
        assert rl.expon.ppf(0.5, 0.0, pl.Series([1.0, float("nan")])).to_list()[1] is None

        # The scalar path stays strict where the Series path nulls
        with pytest.raises(Exception):
            rl.expon.ppf(1.5)

        # Length of inputs mismatch
        with pytest.raises(ValueError, match="lengths don't match"):
            rl.expon.ppf(pl.Series([0.25, 0.5, 0.75]), pl.Series([0.0, 1.0]))

    def test_08(self):
        data = {"q": [0.5, 0.95], "loc": [0.0, 2.5], "scale": [1.0, 4.0]}
        want = [rl.expon.ppf(0.5, 0.0, 1.0), rl.expon.ppf(0.95, 2.5, 4.0)]

        out = pl.DataFrame(data).with_columns(
            result = expr.stats.expon.ppf("q", "loc", "scale"))
        assert out["result"].dtype == pl.Float64
        assert out["result"].to_list() == want

        assert (pl.LazyFrame(data)
            .select(result = expr.stats.expon.ppf(pl.col("q"), pl.col("loc"), pl.col("scale")))
            .collect())["result"].to_list() == want

        # `ppf` and `cdf` are inverse inside a single query
        out = (pl.LazyFrame({"q": [0.05, 0.25, 0.5, 0.75, 0.95]})
            .select(back = expr.stats.expon.cdf(
                expr.stats.expon.ppf("q", 1.0, 2.0), 1.0, 2.0))
            .collect())
        assert out["back"].to_list() == pytest.approx(
            [0.05, 0.25, 0.5, 0.75, 0.95], abs=abs_thresh, rel=rel_thresh)

        # `ppf(q)` and `isf(1 - q)` agree
        out = (pl.LazyFrame({"q": [0.05, 0.25, 0.5, 0.75, 0.95]})
            .select(p = expr.stats.expon.ppf("q", 1.0, 2.0),
                    i = expr.stats.expon.isf(1.0 - pl.col("q"), 1.0, 2.0))
            .collect())
        assert out["p"].to_list() == pytest.approx(
            out["i"].to_list(), abs=abs_thresh, rel=rel_thresh)

        # A bad row nulls that row rather than aborting the query
        assert (pl.LazyFrame({"q": [0.5, -0.1, 1.1, float("nan"), None]})
            .select(result = expr.stats.expon.ppf("q"))
            .collect())["result"].to_list() == [rl.expon.ppf(0.5), None, None, None, None]
        assert (pl.LazyFrame({"scale": [1.0, 0.0, None]})
            .select(result = expr.stats.expon.ppf(0.5, 0.0, "scale"))
            .collect())["result"].to_list() == [rl.expon.ppf(0.5), None, None]

        # The streaming engine agrees with the in-memory one
        lf = pl.LazyFrame({"q": [i / 200 for i in range(200)]}) \
            .select(result = expr.stats.expon.ppf("q", 0.0, 2.0))
        assert lf.collect(engine="streaming")["result"].to_list() == \
               lf.collect(engine="in-memory")["result"].to_list()

#-----------------------------------------------------------------------------#
# ---- EXPON.ISF(q, loc, scale)
#-----------------------------------------------------------------------------#
class TestExponISF:
    def test_01(self):
        qs     = np.array([0.5, 0.36787944117144233, 0.513417119032592, 0.2865047968601901, 0.25, 0.75, 0.05, 0.01, 0.5,  0.5, 0.5, 0.999, 0.0001, 0.9999,   0.5,  0.5,     0.5, 0.05])
        locs   = np.array([0.0,                 0.0,              0.0,                 2.5,  0.0,  0.0,  0.0,  0.0, 5.0, -5.0, 0.0,   0.0,    0.0,    0.0, 100.0,  0.0, -1000.0,  2.5])
        scales = np.array([1.0,                 1.0,              3.0,                 4.0,  1.0,  1.0,  1.0,  1.0, 1.0,  2.0, 3.0,   1.0,    1.0,    1.0,  10.0, 1e-6,     1e6,  4.0])
        outs = np.array([rl.expon.isf(q, loc, scale) for (q, loc, scale) in zip(qs, locs, scales)])
        refs = sc.expon.isf(qs, locs, scales)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))

    def test_02(self):
        rng    = np.random.RandomState(404)
        qs     = rng.uniform(0.00001, 0.99999, 1000)
        locs   = rng.uniform(-1000.0, 1000.0, 1000)
        scales = rng.uniform(0.00001, 1000.0, 1000)
        outs = np.array([rl.expon.isf(q, loc, scale) for (q, loc, scale) in zip(qs, locs, scales)])
        refs = sc.expon.isf(qs, locs, scales)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
        assert np.all(outs >= locs)

    def test_03(self):
        qs     = np.array([1e-17, 1e-10, 1e-300, 0.99999, 0.00001,  0.5,  0.5,    0.5, 5e-324, 1e-300, 0.9999999999999999, 1e-12, 1.0, 1.0])
        locs   = np.array([  0.0,   0.0,    0.0,     0.0,     0.0,  1e6, -1e6,    0.0,    0.0,    0.0,                0.0,   7.0, 0.0, 7.0])
        scales = np.array([  1.0,   1.0,    1.0,     1.0,     1.0, 1e-6,  1e6, 1e-300,    1.0,  1e300,                1.0,   2.0, 1.0, 2.0])
        outs = np.array([rl.expon.isf(q, loc, scale) for (q, loc, scale) in zip(qs, locs, scales)])
        refs = sc.expon.isf(qs, locs, scales)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
        assert rl.expon.isf(0.0) == float('inf')
        assert rl.expon.isf(0.5, 0.0, float('inf')) == float('inf')
        assert rl.expon.isf(1.0, 7.0, float('inf')) == 7.0

    def test_04(self):
        for q in [-0.1, -1.0, 1.1, 2.0, float('inf'), float('-inf'), float('nan'), "abc", None, [1.0], complex(1, 1)]:
            with pytest.raises(Exception):
                rl.expon.isf(q, 0.0, 1.0)

    def test_05(self):
        for loc in [float('inf'), float('-inf'), float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.expon.isf(0.5, loc, 1.0)

    def test_06(self):
        for scale in [0.0, -1.0, -0.5, float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.expon.isf(0.5, 0.0, scale)

    def test_07(self):
        # Multiple Polars Series
        assert rl.expon.isf(pl.Series([0.25, 0.75])).to_list() == [
            rl.expon.isf(0.25), rl.expon.isf(0.75)
        ]
        assert rl.expon.isf(pl.Series([0.5, 0.95]), pl.Series([0.0, 2.5]),
                            pl.Series([1.0, 4.0])).to_list() == [
            rl.expon.isf(0.5, 0.0, 1.0), rl.expon.isf(0.95, 2.5, 4.0)
        ]

        # A length-1 Series broadcasts like a scalar
        assert rl.expon.isf(pl.Series([0.25, 0.75]), pl.Series([2.0])).to_list() == [
            rl.expon.isf(0.25, 2.0), rl.expon.isf(0.75, 2.0)
        ]

        # The result is Float64 and named after the first Series argument
        assert rl.expon.isf(pl.Series("q", [0.25, 0.75])).name == "q"
        assert rl.expon.isf(0.5, pl.Series("loc", [0.0, 1.0])).name == "loc"
        assert rl.expon.isf(pl.Series([0.25, 0.75])).dtype == pl.Float64

        # An integer column is cast to Float64, it is not rejected
        assert rl.expon.isf(pl.Series([0, 1])).to_list() == [
            rl.expon.isf(0.0), rl.expon.isf(1.0)
        ]

        # `isf` inverts `sf` row by row
        qs = pl.Series([0.05, 0.25, 0.5, 0.75, 0.95])
        assert rl.expon.sf(rl.expon.isf(qs, 1.0, 2.0), 1.0, 2.0).to_list() == \
               pytest.approx(qs.to_list(), abs=abs_thresh, rel=rel_thresh)

        # Documented boundaries: q == 1 is the support boundary `loc`, q == 0 and
        # scale == +inf are both +inf
        assert rl.expon.isf(pl.Series([1.0, 0.0]), 7.0).to_list()[0] == 7.0
        assert math.isinf(rl.expon.isf(pl.Series([1.0, 0.0]), 7.0).to_list()[1])
        assert rl.expon.isf(pl.Series([1.0]), 7.0, float("inf")).to_list() == [7.0]

        # Input Violations
        assert rl.expon.isf(pl.Series([0.5, None])).to_list()[1] is None
        assert rl.expon.isf(0.5, pl.Series([0.0, None])).to_list()[1] is None
        assert rl.expon.isf(0.5, 0.0, pl.Series([1.0, None])).to_list()[1] is None
        assert all(x is None for x in rl.expon.isf(pl.Series([None, None])).to_list())
        assert rl.expon.isf(pl.Series([0.5, -0.1])).to_list()[1] is None               # q outside [0; 1]
        assert rl.expon.isf(pl.Series([0.5, 1.1])).to_list()[1] is None                # q outside [0; 1]
        assert rl.expon.isf(pl.Series([0.5, float("nan")])).to_list()[1] is None       # q not finite
        assert rl.expon.isf(pl.Series([0.5, float("inf")])).to_list()[1] is None       # q not finite
        assert rl.expon.isf(0.5, pl.Series([0.0, float("inf")])).to_list()[1] is None  # loc not finite
        assert rl.expon.isf(0.5, 0.0, pl.Series([1.0, 0.0])).to_list()[1] is None      # scale <= 0
        assert rl.expon.isf(0.5, 0.0, pl.Series([1.0, float("nan")])).to_list()[1] is None

        # The scalar path stays strict where the Series path nulls
        with pytest.raises(Exception):
            rl.expon.isf(1.5)

        # Length of inputs mismatch
        with pytest.raises(ValueError, match="lengths don't match"):
            rl.expon.isf(pl.Series([0.25, 0.5, 0.75]), pl.Series([0.0, 1.0]))

    def test_08(self):
        data = {"q": [0.5, 0.95], "loc": [0.0, 2.5], "scale": [1.0, 4.0]}
        want = [rl.expon.isf(0.5, 0.0, 1.0), rl.expon.isf(0.95, 2.5, 4.0)]

        out = pl.DataFrame(data).with_columns(
            result = expr.stats.expon.isf("q", "loc", "scale"))
        assert out["result"].dtype == pl.Float64
        assert out["result"].to_list() == want

        assert (pl.LazyFrame(data)
            .select(result = expr.stats.expon.isf(pl.col("q"), pl.col("loc"), pl.col("scale")))
            .collect())["result"].to_list() == want

        # `isf` and `sf` are inverse inside a single query
        out = (pl.LazyFrame({"q": [0.05, 0.25, 0.5, 0.75, 0.95]})
            .select(back = expr.stats.expon.sf(
                expr.stats.expon.isf("q", 1.0, 2.0), 1.0, 2.0))
            .collect())
        assert out["back"].to_list() == pytest.approx(
            [0.05, 0.25, 0.5, 0.75, 0.95], abs=abs_thresh, rel=rel_thresh)

        # A bad row nulls that row rather than aborting the query
        assert (pl.LazyFrame({"q": [0.5, -0.1, 1.1, float("nan"), None]})
            .select(result = expr.stats.expon.isf("q"))
            .collect())["result"].to_list() == [rl.expon.isf(0.5), None, None, None, None]
        assert (pl.LazyFrame({"scale": [1.0, 0.0, None]})
            .select(result = expr.stats.expon.isf(0.5, 0.0, "scale"))
            .collect())["result"].to_list() == [rl.expon.isf(0.5), None, None]

        # The streaming engine agrees with the in-memory one
        lf = pl.LazyFrame({"q": [i / 200 for i in range(200)]}) \
            .select(result = expr.stats.expon.isf("q", 0.0, 2.0))
        assert lf.collect(engine="streaming")["result"].to_list() == \
               lf.collect(engine="in-memory")["result"].to_list()

#-----------------------------------------------------------------------------#
# ---- EXPON.MEDIAN(loc, scale)
#-----------------------------------------------------------------------------#
class TestExponMedian:
    def test_01(self):
        locs   = np.array([0.0, 1.0, 0.0, 5.0, -10.0, 1000.0,  0.0, 0.0, 2.5])
        scales = np.array([1.0, 1.0, 3.0, 0.5,   1.0,   10.0, 1e-6, 1e6, 4.0])
        outs = np.array([rl.expon.median(loc, scale) for (loc, scale) in zip(locs, scales)])
        refs = sc.expon.median(locs, scales)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))

    def test_02(self):
        rng    = np.random.RandomState(505)
        locs   = rng.uniform(-1000.0, 1000.0, 1000)
        scales = rng.uniform(0.00001, 1000.0, 1000)
        outs = np.array([rl.expon.median(loc, scale) for (loc, scale) in zip(locs, scales)])
        refs = sc.expon.median(locs, scales)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
        assert np.all(outs >= locs)

    def test_03(self):
        locs   = np.array([1e10, -1e10,   0.0,  0.0, 1e-300, -1e-300])
        scales = np.array([ 1.0,   1.0, 1e-10, 1e10,    1.0,     1.0])
        outs = np.array([rl.expon.median(loc, scale) for (loc, scale) in zip(locs, scales)])
        refs = sc.expon.median(locs, scales)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
        assert rl.expon.median(0.0, float('inf')) == float('inf')

    def test_04(self):
        for loc in [float('inf'), float('-inf'), float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.expon.median(loc, 1.0)

    def test_05(self):
        for scale in [0.0, -1.0, -0.5, float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.expon.median(0.0, scale)

    def test_06(self):
        # Multiple Polars Series
        assert rl.expon.median(pl.Series([0.0, 2.5])).to_list() == [
            rl.expon.median(0.0), rl.expon.median(2.5)
        ]
        assert rl.expon.median(pl.Series([0.0, 2.5]), pl.Series([1.0, 4.0])).to_list() == [
            rl.expon.median(0.0, 1.0), rl.expon.median(2.5, 4.0)
        ]

        # A length-1 Series broadcasts like a scalar
        assert rl.expon.median(pl.Series([0.0, 2.5]), pl.Series([3.0])).to_list() == [
            rl.expon.median(0.0, 3.0), rl.expon.median(2.5, 3.0)
        ]

        # The result is Float64 and named after the first Series argument
        assert rl.expon.median(pl.Series("loc", [0.0, 2.5])).name == "loc"
        assert rl.expon.median(0.0, pl.Series("scale", [1.0, 4.0])).name == "scale"
        assert rl.expon.median(pl.Series([0.0, 2.5])).dtype == pl.Float64

        # An integer column is cast to Float64, it is not rejected
        assert rl.expon.median(pl.Series([0, 2])).to_list() == [
            rl.expon.median(0.0), rl.expon.median(2.0)
        ]

        # The median is `ppf(0.5)` row by row
        assert rl.expon.median(pl.Series([0.0, 2.5]), 3.0).to_list() == pytest.approx(
            rl.expon.ppf(0.5, pl.Series([0.0, 2.5]), 3.0).to_list(),
            abs=abs_thresh, rel=rel_thresh)

        # `scale = +inf` is a value, not a violation
        assert math.isinf(rl.expon.median(0.0, pl.Series([float("inf")])).to_list()[0])

        # Input Violations
        assert rl.expon.median(pl.Series([0.0, None])).to_list()[1] is None
        assert rl.expon.median(0.0, pl.Series([1.0, None])).to_list()[1] is None
        assert all(x is None for x in rl.expon.median(pl.Series([None, None])).to_list())
        assert rl.expon.median(pl.Series([0.0, float("inf")])).to_list()[1] is None    # loc not finite
        assert rl.expon.median(pl.Series([0.0, float("nan")])).to_list()[1] is None    # loc not finite
        assert rl.expon.median(0.0, pl.Series([1.0, 0.0])).to_list()[1] is None        # scale <= 0
        assert rl.expon.median(0.0, pl.Series([1.0, -1.0])).to_list()[1] is None       # scale <= 0
        assert rl.expon.median(0.0, pl.Series([1.0, float("nan")])).to_list()[1] is None

        # The scalar path stays strict where the Series path nulls
        with pytest.raises(Exception):
            rl.expon.median(0.0, 0.0)

        # Length of inputs mismatch
        with pytest.raises(ValueError, match="lengths don't match"):
            rl.expon.median(pl.Series([0.0, 1.0, 2.0]), pl.Series([1.0, 2.0]))

    def test_07(self):
        data = {"loc": [0.0, 2.5], "scale": [1.0, 4.0]}
        want = [rl.expon.median(0.0, 1.0), rl.expon.median(2.5, 4.0)]

        out = pl.DataFrame(data).with_columns(
            result = expr.stats.expon.median("loc", "scale"))
        assert out["result"].dtype == pl.Float64
        assert out["result"].to_list() == want

        assert (pl.LazyFrame(data)
            .select(result = expr.stats.expon.median(pl.col("loc"), pl.col("scale")))
            .collect())["result"].to_list() == want

        # The expression agrees with `ppf(0.5)` inside a single query
        out = (pl.LazyFrame({"scale": [1.0, 3.0, 10.0]})
            .select(m = expr.stats.expon.median(0.0, "scale"),
                    p = expr.stats.expon.ppf(0.5, 0.0, "scale"))
            .collect())
        assert out["m"].to_list() == pytest.approx(
            out["p"].to_list(), abs=abs_thresh, rel=rel_thresh)

        # A bad row nulls that row rather than aborting the query
        assert (pl.LazyFrame({"loc": [0.0, float("inf"), None]})
            .select(result = expr.stats.expon.median("loc"))
            .collect())["result"].to_list() == [rl.expon.median(0.0), None, None]
        assert (pl.LazyFrame({"scale": [1.0, 0.0, -1.0, None]})
            .select(result = expr.stats.expon.median(0.0, "scale"))
            .collect())["result"].to_list() == [rl.expon.median(0.0), None, None, None]

        # The streaming engine agrees with the in-memory one
        lf = pl.LazyFrame({"scale": [i / 10 + 0.1 for i in range(200)]}) \
            .select(result = expr.stats.expon.median(0.0, "scale"))
        assert lf.collect(engine="streaming")["result"].to_list() == \
               lf.collect(engine="in-memory")["result"].to_list()

#-----------------------------------------------------------------------------#
# ---- EXPON.MEAN(loc, scale)
#-----------------------------------------------------------------------------#
class TestExponMean:
    def test_01(self):
        locs   = np.array([0.0, 1.0, 0.0, 5.0, -10.0, 1000.0,  0.0, 0.0, 2.5])
        scales = np.array([1.0, 1.0, 3.0, 0.5,   1.0,   10.0, 1e-6, 1e6, 4.0])
        outs = np.array([rl.expon.mean(loc, scale) for (loc, scale) in zip(locs, scales)])
        refs = sc.expon.mean(locs, scales)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))

    def test_02(self):
        rng    = np.random.RandomState(606)
        locs   = rng.uniform(-1000.0, 1000.0, 1000)
        scales = rng.uniform(0.00001, 1000.0, 1000)
        outs = np.array([rl.expon.mean(loc, scale) for (loc, scale) in zip(locs, scales)])
        refs = sc.expon.mean(locs, scales)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
        assert np.all(outs > locs)

    def test_03(self):
        locs   = np.array([1e10, -1e10,   0.0,  0.0, 1e-300, -1e-300])
        scales = np.array([ 1.0,   1.0, 1e-10, 1e10,    1.0,     1.0])
        outs = np.array([rl.expon.mean(loc, scale) for (loc, scale) in zip(locs, scales)])
        refs = sc.expon.mean(locs, scales)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
        assert rl.expon.mean(0.0, float('inf')) == float('inf')

    def test_04(self):
        for loc in [float('inf'), float('-inf'), float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.expon.mean(loc, 1.0)

    def test_05(self):
        for scale in [0.0, -1.0, -0.5, float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.expon.mean(0.0, scale)

    def test_06(self):
        # Multiple Polars Series
        assert rl.expon.mean(pl.Series([0.0, 2.5])).to_list() == [
            rl.expon.mean(0.0), rl.expon.mean(2.5)
        ]
        assert rl.expon.mean(pl.Series([0.0, 2.5]), pl.Series([1.0, 4.0])).to_list() == [
            rl.expon.mean(0.0, 1.0), rl.expon.mean(2.5, 4.0)
        ]

        # A length-1 Series broadcasts like a scalar
        assert rl.expon.mean(pl.Series([0.0, 2.5]), pl.Series([3.0])).to_list() == [
            rl.expon.mean(0.0, 3.0), rl.expon.mean(2.5, 3.0)
        ]

        # The result is Float64 and named after the first Series argument
        assert rl.expon.mean(pl.Series("loc", [0.0, 2.5])).name == "loc"
        assert rl.expon.mean(0.0, pl.Series("scale", [1.0, 4.0])).name == "scale"
        assert rl.expon.mean(pl.Series([0.0, 2.5])).dtype == pl.Float64

        # An integer column is cast to Float64, it is not rejected
        assert rl.expon.mean(pl.Series([0, 2])).to_list() == [
            rl.expon.mean(0.0), rl.expon.mean(2.0)
        ]

        # `scale = +inf` is a value, not a violation
        assert math.isinf(rl.expon.mean(0.0, pl.Series([float("inf")])).to_list()[0])

        # Input Violations
        assert rl.expon.mean(pl.Series([0.0, None])).to_list()[1] is None
        assert rl.expon.mean(0.0, pl.Series([1.0, None])).to_list()[1] is None
        assert all(x is None for x in rl.expon.mean(pl.Series([None, None])).to_list())
        assert rl.expon.mean(pl.Series([0.0, float("inf")])).to_list()[1] is None    # loc not finite
        assert rl.expon.mean(pl.Series([0.0, float("nan")])).to_list()[1] is None    # loc not finite
        assert rl.expon.mean(0.0, pl.Series([1.0, 0.0])).to_list()[1] is None        # scale <= 0
        assert rl.expon.mean(0.0, pl.Series([1.0, -1.0])).to_list()[1] is None       # scale <= 0
        assert rl.expon.mean(0.0, pl.Series([1.0, float("nan")])).to_list()[1] is None

        # The scalar path stays strict where the Series path nulls
        with pytest.raises(Exception):
            rl.expon.mean(0.0, 0.0)

        # Length of inputs mismatch
        with pytest.raises(ValueError, match="lengths don't match"):
            rl.expon.mean(pl.Series([0.0, 1.0, 2.0]), pl.Series([1.0, 2.0]))

    def test_07(self):
        data = {"loc": [0.0, 2.5], "scale": [1.0, 4.0]}
        want = [rl.expon.mean(0.0, 1.0), rl.expon.mean(2.5, 4.0)]

        out = pl.DataFrame(data).with_columns(
            result = expr.stats.expon.mean("loc", "scale"))
        assert out["result"].dtype == pl.Float64
        assert out["result"].to_list() == want

        assert (pl.LazyFrame(data)
            .select(result = expr.stats.expon.mean(pl.col("loc"), pl.col("scale")))
            .collect())["result"].to_list() == want

        # Closed form row by row: E[X] = loc + scale
        assert rl.expon.mean(pl.Series([0.0, 2.5]), 4.0).to_list() == [4.0, 6.5]

        # `mean - median == scale * (1 - ln 2)` inside a single query
        out = (pl.LazyFrame({"scale": [1.0, 3.0, 10.0]})
            .select(m = expr.stats.expon.mean(0.0, "scale"),
                    d = expr.stats.expon.median(0.0, "scale"),
                    s = pl.col("scale"))
            .collect())
        assert [m - d for m, d in zip(out["m"].to_list(), out["d"].to_list())] == \
               pytest.approx([s * (1.0 - math.log(2.0)) for s in out["s"].to_list()],
                             abs=abs_thresh, rel=rel_thresh)

        # A bad row nulls that row rather than aborting the query
        assert (pl.LazyFrame({"loc": [0.0, float("inf"), None]})
            .select(result = expr.stats.expon.mean("loc"))
            .collect())["result"].to_list() == [rl.expon.mean(0.0), None, None]
        assert (pl.LazyFrame({"scale": [1.0, 0.0, -1.0, None]})
            .select(result = expr.stats.expon.mean(0.0, "scale"))
            .collect())["result"].to_list() == [rl.expon.mean(0.0), None, None, None]

        # The streaming engine agrees with the in-memory one
        lf = pl.LazyFrame({"scale": [i / 10 + 0.1 for i in range(200)]}) \
            .select(result = expr.stats.expon.mean(0.0, "scale"))
        assert lf.collect(engine="streaming")["result"].to_list() == \
               lf.collect(engine="in-memory")["result"].to_list()

#-----------------------------------------------------------------------------#
# ---- EXPON.VAR(loc, scale)
#-----------------------------------------------------------------------------#
class TestExponVar:
    def test_01(self):
        locs   = np.array([0.0, 1.0, 0.0, 5.0, -10.0, 1000.0,  0.0, 0.0, 2.5])
        scales = np.array([1.0, 1.0, 3.0, 0.5,   1.0,   10.0, 1e-6, 1e6, 4.0])
        outs = np.array([rl.expon.var(loc, scale) for (loc, scale) in zip(locs, scales)])
        refs = sc.expon.var(locs, scales)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))

    def test_02(self):
        rng    = np.random.RandomState(707)
        locs   = rng.uniform(-1000.0, 1000.0, 1000)
        scales = rng.uniform(0.00001, 1000.0, 1000)
        outs = np.array([rl.expon.var(loc, scale) for (loc, scale) in zip(locs, scales)])
        refs = sc.expon.var(locs, scales)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))

    def test_03(self):
        locs   = np.array([0.0,    0.0,   1e10, -1e10, float('nan'), float('inf')])
        scales = np.array([1e-150, 1e150,  1.0,   1.0,          1.0,          1.0])
        outs = np.array([rl.expon.var(loc, scale) for (loc, scale) in zip(locs, scales)])
        refs = np.array([scale ** 2 for scale in scales])
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
        assert rl.expon.var(0.0, float('inf')) == float('inf')

    def test_04(self):
        for scale in [0.0, -1.0, -0.5, float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.expon.var(0.0, scale)

    def test_05(self):
        # Multiple Polars Series
        assert rl.expon.var(0.0, pl.Series([1.0, 3.0])).to_list() == [
            rl.expon.var(0.0, 1.0), rl.expon.var(0.0, 3.0)
        ]
        assert rl.expon.var(pl.Series([0.0, 2.5]), pl.Series([1.0, 4.0])).to_list() == [
            rl.expon.var(0.0, 1.0), rl.expon.var(2.5, 4.0)
        ]

        # A length-1 Series broadcasts like a scalar
        assert rl.expon.var(pl.Series([0.0, 2.5]), pl.Series([3.0])).to_list() == [
            rl.expon.var(0.0, 3.0), rl.expon.var(2.5, 3.0)
        ]

        # The result is Float64 and named after the first Series argument
        assert rl.expon.var(pl.Series("loc", [0.0, 2.5])).name == "loc"
        assert rl.expon.var(0.0, pl.Series("scale", [1.0, 4.0])).name == "scale"
        assert rl.expon.var(0.0, pl.Series([1.0, 4.0])).dtype == pl.Float64

        # Closed form row by row: Var[X] = scale**2
        assert rl.expon.var(0.0, pl.Series([1.0, 3.0])).to_list() == pytest.approx(
            [1.0, 9.0], abs=abs_thresh, rel=rel_thresh)

        # `loc` is not part of the variance and is not validated either, so a non-finite
        # `loc` is a value on both paths - unlike `mean`, which rejects it
        assert rl.expon.var(pl.Series([0.0, float("inf")]), 3.0).to_list() == [
            rl.expon.var(0.0, 3.0), rl.expon.var(0.0, 3.0)
        ]
        assert rl.expon.var(pl.Series([0.0, float("nan")]), 3.0).to_list() == [
            rl.expon.var(0.0, 3.0), rl.expon.var(0.0, 3.0)
        ]

        # ... but a *null* `loc` still nulls the row: null-in/null-out is a broadcast
        # rule, applied before the function ever sees the value
        assert rl.expon.var(pl.Series([0.0, None]), 3.0).to_list()[1] is None

        # Input Violations
        assert rl.expon.var(0.0, pl.Series([1.0, None])).to_list()[1] is None
        assert all(x is None for x in rl.expon.var(0.0, pl.Series([None, None])).to_list())
        assert rl.expon.var(0.0, pl.Series([1.0, 0.0])).to_list()[1] is None      # scale <= 0
        assert rl.expon.var(0.0, pl.Series([1.0, -1.0])).to_list()[1] is None     # scale <= 0
        assert rl.expon.var(0.0, pl.Series([1.0, float("nan")])).to_list()[1] is None

        # `scale = +inf` is a value, not a violation
        assert math.isinf(rl.expon.var(0.0, pl.Series([float("inf")])).to_list()[0])

        # The scalar path stays strict where the Series path nulls
        with pytest.raises(Exception):
            rl.expon.var(0.0, 0.0)

        # Length of inputs mismatch
        with pytest.raises(ValueError, match="lengths don't match"):
            rl.expon.var(pl.Series([0.0, 1.0, 2.0]), pl.Series([1.0, 2.0]))

    def test_06(self):
        data = {"loc": [0.0, 2.5], "scale": [1.0, 4.0]}
        want = [rl.expon.var(0.0, 1.0), rl.expon.var(2.5, 4.0)]

        out = pl.DataFrame(data).with_columns(
            result = expr.stats.expon.var("loc", "scale"))
        assert out["result"].dtype == pl.Float64
        assert out["result"].to_list() == want

        assert (pl.LazyFrame(data)
            .select(result = expr.stats.expon.var(pl.col("loc"), pl.col("scale")))
            .collect())["result"].to_list() == want

        # `loc` is ignored by the plugin exactly as it is by the eager form
        assert (pl.LazyFrame({"loc": [0.0, 1000.0, float("inf")]})
            .select(result = expr.stats.expon.var("loc", 3.0))
            .collect())["result"].to_list() == [rl.expon.var(0.0, 3.0)] * 3

        # `std` is the square root of `var` inside a single query
        out = (pl.LazyFrame({"scale": [1.0, 3.0, 10.0]})
            .select(v = expr.stats.expon.var(0.0, "scale"),
                    s = expr.stats.expon.std(0.0, "scale"))
            .collect())
        assert out["v"].to_list() == pytest.approx(
            [s ** 2 for s in out["s"].to_list()], abs=abs_thresh, rel=rel_thresh)

        # A bad row nulls that row rather than aborting the query
        assert (pl.LazyFrame({"scale": [1.0, 0.0, -1.0, None]})
            .select(result = expr.stats.expon.var(0.0, "scale"))
            .collect())["result"].to_list() == [rl.expon.var(0.0, 1.0), None, None, None]

        # ... including a null `loc`, even though its value is never read
        assert (pl.LazyFrame({"loc": [0.0, None]})
            .select(result = expr.stats.expon.var("loc", 3.0))
            .collect())["result"].to_list() == [rl.expon.var(0.0, 3.0), None]

        # The streaming engine agrees with the in-memory one
        lf = pl.LazyFrame({"scale": [i / 10 + 0.1 for i in range(200)]}) \
            .select(result = expr.stats.expon.var(0.0, "scale"))
        assert lf.collect(engine="streaming")["result"].to_list() == \
               lf.collect(engine="in-memory")["result"].to_list()

#-----------------------------------------------------------------------------#
# ---- EXPON.STD(loc, scale)
#-----------------------------------------------------------------------------#
class TestExponStd:
    def test_01(self):
        locs   = np.array([0.0, 1.0, 0.0, 5.0, -10.0, 1000.0,  0.0, 0.0, 2.5])
        scales = np.array([1.0, 1.0, 3.0, 0.5,   1.0,   10.0, 1e-6, 1e6, 4.0])
        outs = np.array([rl.expon.std(loc, scale) for (loc, scale) in zip(locs, scales)])
        refs = sc.expon.std(locs, scales)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))

    def test_02(self):
        rng    = np.random.RandomState(808)
        locs   = rng.uniform(-1000.0, 1000.0, 1000)
        scales = rng.uniform(0.00001, 1000.0, 1000)
        outs = np.array([rl.expon.std(loc, scale) for (loc, scale) in zip(locs, scales)])
        refs = sc.expon.std(locs, scales)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))

    def test_03(self):
        locs   = np.array([0.0,    0.0,   1e10, -1e10, float('nan'), float('inf')])
        scales = np.array([1e-300, 1e300,  1.0,   1.0,          1.0,          1.0])
        outs = np.array([rl.expon.std(loc, scale) for (loc, scale) in zip(locs, scales)])
        refs = scales
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
        assert rl.expon.std(0.0, float('inf')) == float('inf')

    def test_04(self):
        for scale in [0.0, -1.0, -0.5, float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.expon.std(0.0, scale)

    def test_05(self):
        # Multiple Polars Series
        assert rl.expon.std(0.0, pl.Series([1.0, 3.0])).to_list() == [
            rl.expon.std(0.0, 1.0), rl.expon.std(0.0, 3.0)
        ]
        assert rl.expon.std(pl.Series([0.0, 2.5]), pl.Series([1.0, 4.0])).to_list() == [
            rl.expon.std(0.0, 1.0), rl.expon.std(2.5, 4.0)
        ]

        # A length-1 Series broadcasts like a scalar
        assert rl.expon.std(pl.Series([0.0, 2.5]), pl.Series([3.0])).to_list() == [
            rl.expon.std(0.0, 3.0), rl.expon.std(2.5, 3.0)
        ]

        # The result is Float64 and named after the first Series argument
        assert rl.expon.std(pl.Series("loc", [0.0, 2.5])).name == "loc"
        assert rl.expon.std(0.0, pl.Series("scale", [1.0, 4.0])).name == "scale"
        assert rl.expon.std(0.0, pl.Series([1.0, 4.0])).dtype == pl.Float64

        # Closed form row by row: SD[X] = scale
        assert rl.expon.std(0.0, pl.Series([1.0, 3.0])).to_list() == [1.0, 3.0]

        # `loc` is not part of the standard deviation and is not validated either, so a non-finite
        # `loc` is a value on both paths - unlike `mean`, which rejects it
        assert rl.expon.std(pl.Series([0.0, float("inf")]), 3.0).to_list() == [
            rl.expon.std(0.0, 3.0), rl.expon.std(0.0, 3.0)
        ]
        assert rl.expon.std(pl.Series([0.0, float("nan")]), 3.0).to_list() == [
            rl.expon.std(0.0, 3.0), rl.expon.std(0.0, 3.0)
        ]

        # ... but a *null* `loc` still nulls the row: null-in/null-out is a broadcast
        # rule, applied before the function ever sees the value
        assert rl.expon.std(pl.Series([0.0, None]), 3.0).to_list()[1] is None

        # Input Violations
        assert rl.expon.std(0.0, pl.Series([1.0, None])).to_list()[1] is None
        assert all(x is None for x in rl.expon.std(0.0, pl.Series([None, None])).to_list())
        assert rl.expon.std(0.0, pl.Series([1.0, 0.0])).to_list()[1] is None      # scale <= 0
        assert rl.expon.std(0.0, pl.Series([1.0, -1.0])).to_list()[1] is None     # scale <= 0
        assert rl.expon.std(0.0, pl.Series([1.0, float("nan")])).to_list()[1] is None

        # `scale = +inf` is a value, not a violation
        assert math.isinf(rl.expon.std(0.0, pl.Series([float("inf")])).to_list()[0])

        # The scalar path stays strict where the Series path nulls
        with pytest.raises(Exception):
            rl.expon.std(0.0, 0.0)

        # Length of inputs mismatch
        with pytest.raises(ValueError, match="lengths don't match"):
            rl.expon.std(pl.Series([0.0, 1.0, 2.0]), pl.Series([1.0, 2.0]))

    def test_06(self):
        data = {"loc": [0.0, 2.5], "scale": [1.0, 4.0]}
        want = [rl.expon.std(0.0, 1.0), rl.expon.std(2.5, 4.0)]

        out = pl.DataFrame(data).with_columns(
            result = expr.stats.expon.std("loc", "scale"))
        assert out["result"].dtype == pl.Float64
        assert out["result"].to_list() == want

        assert (pl.LazyFrame(data)
            .select(result = expr.stats.expon.std(pl.col("loc"), pl.col("scale")))
            .collect())["result"].to_list() == want

        # `loc` is ignored by the plugin exactly as it is by the eager form
        assert (pl.LazyFrame({"loc": [0.0, 1000.0, float("inf")]})
            .select(result = expr.stats.expon.std("loc", 3.0))
            .collect())["result"].to_list() == [rl.expon.std(0.0, 3.0)] * 3

        # A bad row nulls that row rather than aborting the query
        assert (pl.LazyFrame({"scale": [1.0, 0.0, -1.0, None]})
            .select(result = expr.stats.expon.std(0.0, "scale"))
            .collect())["result"].to_list() == [rl.expon.std(0.0, 1.0), None, None, None]

        # ... including a null `loc`, even though its value is never read
        assert (pl.LazyFrame({"loc": [0.0, None]})
            .select(result = expr.stats.expon.std("loc", 3.0))
            .collect())["result"].to_list() == [rl.expon.std(0.0, 3.0), None]

        # The streaming engine agrees with the in-memory one
        lf = pl.LazyFrame({"scale": [i / 10 + 0.1 for i in range(200)]}) \
            .select(result = expr.stats.expon.std(0.0, "scale"))
        assert lf.collect(engine="streaming")["result"].to_list() == \
               lf.collect(engine="in-memory")["result"].to_list()

#-----------------------------------------------------------------------------#
# ---- EXPON.INTERVAL(confidence, loc, scale)
#-----------------------------------------------------------------------------#
GUARD_DPS = 50
def _min_dps(q):
    # Working precision must hold 1 - q exactly: q carries 53 significant bits at exponent
    # frexp(q)[1], so 1 - q needs 53 + max(0, -frexp(q)[1]) bits. Without this, a tiny q would
    # round 1 - q to 1 and the lower bound would silently lose the scale*q term.
    bits = 53 + max(0, -math.frexp(q)[1])
    return max(GUARD_DPS, int(bits * 0.30103) + 2)


def _quantile(q, loc, scale, tail):
    # Exact loc - scale*ln(q) ("upper") or loc - scale*ln(1 - q) ("lower").
    #
    # q, loc and scale are f64 values and mp.mpf() converts them losslessly, so the only
    # approximation is the working precision. It is raised until at least GUARD_DPS
    # significant digits survive the loc + scale*(-ln q) cancellation.
    dps = _min_dps(q)
    for _ in range(8):
        with mp.workdps(dps):
            arg = mp.mpf(q) if tail == "upper" else mp.mpf(1) - mp.mpf(q)
            a = mp.mpf(loc)
            b = mp.mpf(scale) * (-mp.log(arg))
            val = a + b
            big = max(abs(a), abs(b))
            if val == 0 or big == 0:
                return +val
            lost = int(mp.log(big / abs(val), 10)) + 1
            if dps >= lost + GUARD_DPS:
                return +val
        dps = lost + GUARD_DPS
    raise RuntimeError("oracle did not converge for q=%r, loc=%r, scale=%r" % (q, loc, scale))

def ppf(q, loc = 0.0, scale = 1.0):
    # Mirrors expon::ppf, including the order of its edge cases: q == 0 returns the support
    # boundary `loc` even when scale is infinite.
    if q == 0.0:
        return mp.mpf(loc)
    if q == 1.0 or math.isinf(scale):
        return mp.inf
    return _quantile(q, loc, scale, "lower")


def isf(q, loc = 0.0, scale = 1.0):
    # Mirrors expon::isf: q == 1 returns `loc`, q == 0 returns +inf.
    if q == 1.0:
        return mp.mpf(loc)
    if q == 0.0 or math.isinf(scale):
        return mp.inf
    return _quantile(q, loc, scale, "upper")


def interval(confidence, loc = 0.0, scale = 1.0):
    # `confidence` is reduced to `q` in f64 exactly as expon::interval does. This line is the
    # one that must not be "improved" to arbitrary precision: the implementation sees the
    # rounded q, so an oracle that used an unrounded one would answer a different question and
    # report phantom errors of ~eps*scale.
    q = (1.0 - confidence) / 2.0
    return ppf(q, loc, scale), isf(q, loc, scale)

class TestExponInterval:
    def test_01(self):
        confs  = np.array([0.95, 0.90, 0.80, 0.99, 0.50, 0.95, 0.95,  0.80, 0.95, 0.95,  0.95, 0.95, 0.75, 0.99, 0.0, 1.0])
        locs   = np.array([ 0.0,  0.0,  0.0,  0.0,  0.0,  5.0, -3.0, 100.0,  0.0,  0.0,   0.0, 10.0, -5.0, 50.0, 0.0, 0.0])
        scales = np.array([ 1.0,  1.0,  1.0,  1.0,  1.0,  1.0,  1.0,   1.0,  2.5,  0.1, 100.0,  3.0,  2.0, 10.0, 1.0, 1.0])
        outs = np.array([rl.expon.interval(conf, loc, scale) for (conf, loc, scale) in zip(confs, locs, scales)])
        refs = np.array([[float(bound) for bound in interval(conf, loc, scale)]
                         for (conf, loc, scale) in zip(confs, locs, scales)])
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))

    def test_02(self):
        rng    = np.random.RandomState(909)
        confs  = rng.uniform(0.00001, 0.99999, 1000)
        locs   = rng.uniform(-1000.0, 1000.0, 1000)
        scales = rng.uniform(0.00001, 1000.0, 1000)
        outs = np.array([rl.expon.interval(conf, loc, scale) for (conf, loc, scale) in zip(confs, locs, scales)])
        refs = np.array([[float(bound) for bound in interval(conf, loc, scale)]
                         for (conf, loc, scale) in zip(confs, locs, scales)])
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
        assert np.all(outs[:, 0] >= locs)
        assert np.all(outs[:, 1] >= outs[:, 0])

    def test_03(self):
        confs  = np.array([1e-10, 1 - 1e-10, 0.999999, 0.000001, 0.95,  0.95, 0.95])
        locs   = np.array([  0.0,       0.0,      0.0,      0.0,  1e6, -1e6,  0.0])
        scales = np.array([  1.0,       1.0,      1.0,      1.0, 1e-6,  1e6,  1e6])
        outs = np.array([rl.expon.interval(conf, loc, scale) for (conf, loc, scale) in zip(confs, locs, scales)])
        refs = np.array([[float(bound) for bound in interval(conf, loc, scale)]
                         for (conf, loc, scale) in zip(confs, locs, scales)])
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
        assert rl.expon.interval(0.95, 0.0, float('inf')) == (float('inf'), float('inf'))

    def test_04(self):
        for conf in [-0.1, -1.0, 1.1, 2.0, float('inf'), float('-inf'), float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.expon.interval(conf, 0.0, 1.0)

    def test_05(self):
        for loc in [float('inf'), float('-inf'), float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.expon.interval(0.95, loc, 1.0)

    def test_06(self):
        for scale in [0.0, -1.0, -0.5, float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.expon.interval(0.95, 0.0, scale)

    def test_07(self):
        # All-scalar still returns a plain tuple of two floats
        lo, hi = rl.expon.interval(0.95, 0.0, 1.0)
        assert isinstance(lo, float) and isinstance(hi, float)

        # A Series argument turns it into a tuple of two Series
        lower, upper = rl.expon.interval(0.95, pl.Series([0.0, 2.5]))
        assert isinstance(lower, pl.Series) and isinstance(upper, pl.Series)
        assert lower.dtype == pl.Float64 and upper.dtype == pl.Float64
        assert (lower[0], upper[0]) == rl.expon.interval(0.95, 0.0)
        assert (lower[1], upper[1]) == rl.expon.interval(0.95, 2.5)

        # Both halves carry the broadcast name
        lower, upper = rl.expon.interval(0.95, pl.Series("loc", [0.0, 2.5]))
        assert lower.name == "loc" and upper.name == "loc"

        # A length-1 Series broadcasts like a scalar
        lower, upper = rl.expon.interval(pl.Series([0.90, 0.95]), pl.Series([2.5]))
        assert (lower[1], upper[1]) == rl.expon.interval(0.95, 2.5)

        # `loc` shifts both halves, `scale` stretches them
        lower, upper = rl.expon.interval(0.95, pl.Series([0.0, 100.0]))
        assert (lower[1], upper[1]) == rl.expon.interval(0.95, 100.0)
        lower, upper = rl.expon.interval(0.95, 0.0, pl.Series([1.0, 4.0]))
        assert (lower[1], upper[1]) == rl.expon.interval(0.95, 0.0, 4.0)

        # The bounds are the symmetric-probability quantiles, row by row
        confs = pl.Series([0.50, 0.90, 0.99])
        lower, upper = rl.expon.interval(confs, 1.0, 2.0)
        qs = (1.0 - confs) / 2.0
        assert lower.to_list() == rl.expon.ppf(qs, 1.0, 2.0).to_list()
        assert upper.to_list() == rl.expon.isf(qs, 1.0, 2.0).to_list()

        # confidence == 1.0 is the degenerate case: [loc, +inf), which is why both
        # halves are Float64
        lower, upper = rl.expon.interval(pl.Series([0.95, 1.0]), 3.0)
        assert lower.to_list()[1] == 3.0
        assert np.isinf(upper.to_list()[1])

        # confidence == 0.0 collapses both halves onto the median
        lower, upper = rl.expon.interval(pl.Series([0.0]), 3.0, 2.0)
        assert lower.to_list()[0] == pytest.approx(
            rl.expon.median(3.0, 2.0), abs=abs_thresh, rel=rel_thresh)
        assert upper.to_list()[0] == pytest.approx(
            rl.expon.median(3.0, 2.0), abs=abs_thresh, rel=rel_thresh)

        # `scale = +inf` is a value, not a violation: the interval is (+inf, +inf)
        lower, upper = rl.expon.interval(0.95, 0.0, pl.Series([float("inf")]))
        assert np.isinf(lower.to_list()[0]) and np.isinf(upper.to_list()[0])

        # A null or a domain violation nulls both halves of that row
        for lower, upper in [
            rl.expon.interval(pl.Series([0.95, None])),
            rl.expon.interval(pl.Series([0.95, 1.5])),                    # confidence outside [0; 1]
            rl.expon.interval(pl.Series([0.95, -0.5])),                   # confidence outside [0; 1]
            rl.expon.interval(pl.Series([0.95, float("nan")])),           # confidence not finite
            rl.expon.interval(pl.Series([0.95, float("inf")])),           # confidence not finite
            rl.expon.interval(0.95, pl.Series([0.0, None])),
            rl.expon.interval(0.95, pl.Series([0.0, float("inf")])),      # loc not finite
            rl.expon.interval(0.95, 0.0, pl.Series([1.0, None])),
            rl.expon.interval(0.95, 0.0, pl.Series([1.0, 0.0])),          # scale <= 0
            rl.expon.interval(0.95, 0.0, pl.Series([1.0, -1.0])),         # scale <= 0
            rl.expon.interval(0.95, 0.0, pl.Series([1.0, float("nan")])),
        ]:
            assert lower.to_list()[1] is None and upper.to_list()[1] is None

        # The scalar path stays strict
        with pytest.raises(Exception):
            rl.expon.interval(1.5)

        # Length of inputs mismatch
        with pytest.raises(ValueError, match="lengths don't match"):
            rl.expon.interval(0.95, pl.Series([0.0, 1.0, 2.0]), pl.Series([1.0, 2.0]))

    def test_08(self):
        data = {"loc": [0.0, 2.5]}
        lo_want = [rl.expon.interval(0.95, 0.0)[0], rl.expon.interval(0.95, 2.5)[0]]
        hi_want = [rl.expon.interval(0.95, 0.0)[1], rl.expon.interval(0.95, 2.5)[1]]

        # The expression is one struct column with `lower` / `upper`
        out = (pl.LazyFrame(data)
            .select(ci = expr.stats.expon.interval(0.95, "loc"))
            .collect())
        assert out["ci"].dtype == pl.Struct({"lower": pl.Float64, "upper": pl.Float64})
        assert out["ci"].struct.field("lower").to_list() == lo_want
        assert out["ci"].struct.field("upper").to_list() == hi_want

        # `unnest` gives two plain columns on a DataFrame
        out = (pl.DataFrame(data)
            .with_columns(ci = expr.stats.expon.interval(0.95, "loc"))
            .unnest("ci"))
        assert out.columns == ["loc", "lower", "upper"]
        assert out["lower"].to_list() == lo_want and out["upper"].to_list() == hi_want

        # Either bound can be taken on its own
        assert (pl.LazyFrame(data)
            .select(lo = expr.stats.expon.interval(0.95, "loc").struct.field("lower"))
            .collect())["lo"].to_list() == lo_want

        # The two halves must reproduce `interval`'s quantiles - `ppf((1-c)/2)` on the
        # low side and `isf((1-c)/2)` on the high side - across the whole range, not
        # just the two rows above
        confs = [i / 20 for i in range(1, 20)]
        out = (pl.LazyFrame({"c": confs})
            .select(ci = expr.stats.expon.interval("c", 1.0, 2.0))
            .collect())
        assert out["ci"].struct.field("lower").to_list() == \
               [rl.expon.interval(c, 1.0, 2.0)[0] for c in confs]
        assert out["ci"].struct.field("upper").to_list() == \
               [rl.expon.interval(c, 1.0, 2.0)[1] for c in confs]

        # confidence == 1.0 gives (loc, +inf), the case a bounded output dtype would
        # break on; confidence == 0.0 collapses both halves onto the median
        out = (pl.LazyFrame({"c": [1.0, 0.0]})
            .select(ci = expr.stats.expon.interval("c", 4.0, 2.0))
            .collect())
        assert out["ci"].struct.field("lower").to_list()[0] == 4.0
        assert np.isinf(out["ci"].struct.field("upper").to_list()[0])
        assert out["ci"].struct.field("lower").to_list()[1] == pytest.approx(
            rl.expon.median(4.0, 2.0), abs=abs_thresh, rel=rel_thresh)
        assert out["ci"].struct.field("upper").to_list()[1] == pytest.approx(
            rl.expon.median(4.0, 2.0), abs=abs_thresh, rel=rel_thresh)

        # Both halves of a bad row are null, and the query does not abort. The
        # `confidence` guard lives in the plugin, not in `ppf` / `isf`, because
        # (1 - confidence) / 2 stays inside [0; 1] for confidence down to -1.
        out = (pl.LazyFrame({"c": [0.95, 1.5, -0.5, float("nan"), None]})
            .select(ci = expr.stats.expon.interval("c"))
            .collect())
        assert out["ci"].struct.field("lower").to_list() == [
            rl.expon.interval(0.95)[0], None, None, None, None
        ]
        assert out["ci"].struct.field("upper").to_list() == [
            rl.expon.interval(0.95)[1], None, None, None, None
        ]

        # ... and the same for a bad parameter
        out = (pl.LazyFrame({"scale": [1.0, 0.0, None]})
            .select(ci = expr.stats.expon.interval(0.95, 0.0, "scale"))
            .collect())
        assert out["ci"].struct.field("lower").to_list() == [
            rl.expon.interval(0.95)[0], None, None]
        assert out["ci"].struct.field("upper").to_list() == [
            rl.expon.interval(0.95)[1], None, None]

        # The streaming engine agrees with the in-memory one
        lf = pl.LazyFrame({"c": [i / 100 for i in range(1, 100)]}) \
            .select(ci = expr.stats.expon.interval("c", 0.0, 2.0))
        assert lf.collect(engine="streaming")["ci"].struct.field("lower").to_list() == \
               lf.collect(engine="in-memory")["ci"].struct.field("lower").to_list()
        assert lf.collect(engine="streaming")["ci"].struct.field("upper").to_list() == \
               lf.collect(engine="in-memory")["ci"].struct.field("upper").to_list()
