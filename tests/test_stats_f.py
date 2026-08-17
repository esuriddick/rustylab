#-----------------------------------------------------------------------------#
# ---- INSTALLED MODULES
#-----------------------------------------------------------------------------#
import math
import pytest
import polars as pl
from rustylab import expr, stats as rl
import numpy as np
from scipy import stats as sc
from mpmath import mp, mpf, beta, log, exp
mp.dps = 50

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
class TestFExamples:
    def test_rvs(self):
        assert rl.f.rvs(5, 2, 0, 1, 5, 123).to_list() == [1.8975658071905934, 0.4536127392806251, 0.6288726973710396, 5.002901087613868, 0.25709988275024237]
        assert rl.f.rvs(10, 20, random_state = 123).to_list() == [1.6879990502896347]
        assert rl.f.rvs(4, 6, 1, 2, random_state = 123).to_list() == [5.212102544386362]

    def test_pdf(self):
        assert rl.f.pdf(1.0, 5, 2) == 0.3080008216940658
        assert rl.f.pdf(2.0, 10, 20) == 0.152740478515625
        assert rl.f.pdf(3.0, 4.0, 6.0, 1.0, 2.0) == 0.20736

    def test_cdf(self):
        assert rl.f.cdf(1.0, 5, 2) == 0.4312011503716914
        assert rl.f.cdf(2.0, 10, 20) == 0.9102172851562499
        assert rl.f.cdf(3.0, 4.0, 6.0, 1.0, 2.0) == 0.5248

    def test_sf(self):
        assert rl.f.sf(1.0, 5, 2) == 0.5687988496283086
        assert rl.f.sf(2.0, 10, 20) == 0.0897827148437501
        assert rl.f.sf(3.0, 4.0, 6.0, 1.0, 2.0) == 0.47519999999999996

    def test_ppf(self):
        assert rl.f.ppf(0.5, 5, 2) == 1.251925184050668
        assert rl.f.ppf(0.95, 10, 20) == 2.347877566998313
        assert rl.f.ppf(0.5, 4.0, 6.0, 1.0, 2.0) == 2.8838265309724456

    def test_isf(self):
        assert rl.f.isf(0.05, 10, 20) == 2.347877566998313
        assert rl.f.isf(1e-12, 5, 5) == 124163.66879164989
        assert rl.f.isf(0.5, 4.0, 6.0, 1.0, 2.0) == 2.8838265309724456

    def test_median(self):
        assert rl.f.median(5.0, 2.0) == 1.251925184050668
        assert rl.f.median(10.0, 20.0) == 0.9662638885929162
        assert rl.f.median(4.0, 6.0, 1.0, 2.0) == 2.8838265309724456

    def test_mean(self):
        assert rl.f.mean(10.0, 20.0) == 1.1111111111111112
        assert rl.f.mean(5.0, 2.0) == float('inf')
        assert rl.f.mean(4.0, 6.0, 1.0, 2.0) == 4.0

    def test_var(self):
        assert rl.f.var(10.0, 20.0) == 0.4320987654320988
        assert rl.f.var(5.0, 4.0) == float('inf')
        assert rl.f.var(4.0, 6.0, 1.0, 2.0) == 18.0

    def test_std(self):
        assert rl.f.std(10.0, 20.0) == 0.6573421981221795
        assert rl.f.std(5.0, 4.0) == float('inf')
        assert rl.f.std(4.0, 6.0, 1.0, 2.0) == 4.242640687119286

    def test_interval(self):
        assert rl.f.interval(0.95, 10.0, 20.0) == (0.2925222379839592, 2.773671375199082)
        assert rl.f.interval(0.99, 5.0, 5.0, 2.0, 1.0) == (2.066936171954696, 16.939605459912222)
        assert rl.f.interval(0.90, 4.0, 6.0, 0.0, 2.0) == (0.3245103152528003, 9.06735390055049)

#-----------------------------------------------------------------------------#
# ---- POLARS EXPRESSION CONTRACT
#-----------------------------------------------------------------------------#
class TestFPolarsContract:
    def test_01(self):
        lf = pl.LazyFrame({"x": [0.5, 1.0, 3.0], "dfn": [1.0, 5.0, 10.0], "dfd": [1.0, 10.0, 20.0]})
        out = lf.with_columns(
            pdf      = expr.stats.f.pdf("x", "dfn", "dfd"),
            cdf      = expr.stats.f.cdf("x", "dfn", "dfd"),
            sf       = expr.stats.f.sf("x", "dfn", "dfd"),
            ppf      = expr.stats.f.ppf(pl.lit(0.5), "dfn", "dfd"),
            isf      = expr.stats.f.isf(pl.lit(0.5), "dfn", "dfd"),
            median   = expr.stats.f.median("dfn", "dfd"),
            mean     = expr.stats.f.mean("dfn", "dfd"),
            var      = expr.stats.f.var("dfn", "dfd"),
            std      = expr.stats.f.std("dfn", "dfd"),
            rvs      = expr.stats.f.rvs("dfn", "dfd", random_state=1),
            interval = expr.stats.f.interval(pl.lit(0.95), "dfn", "dfd"),
        ).collect()
        assert out.height == 3
        assert out["interval"].dtype == pl.Struct({"lower": pl.Float64, "upper": pl.Float64})
        for name in ["pdf", "cdf", "sf", "ppf", "isf", "median", "mean", "var", "std", "rvs"]:
            assert out[name].dtype == pl.Float64

#-----------------------------------------------------------------------------#
# ---- F.RVS(dfn, dfd, loc, scale, size, random_state)
#-----------------------------------------------------------------------------#
class TestFRVS:
    def test_01(self):
        params = [
            (5.0,    2.0,    0.0,   1.0,  3,      123),
            (1.0,    1.0,    0.0,   1.0,  100,    42),
            (10.0,   20.0,   5.0,   2.0,  5000,   123),
            (2.0,    50.0,  -2.0,   1.0,  5000,   123),
            (1000.0, 1000.0, 0.0,   1.0,  5000,   123),
            (20.0,   7.0,    0.0,   4.0,  2000,   123),
            (3.0,    3.0,   10.0,   0.0,  10,     123),
            (7.0,    0.25,   2.0,   0.0,  10,     123),
            (2.5,    0.75,   0.0,   1.0,  5000,   123),
            (0.5,    0.5,    1.0,   2.0,  5000,   123),
        ]
        for dfn, dfd, loc, scale, size, seed in params:
            out = np.array(rl.f.rvs(dfn, dfd, loc, scale, size, seed))
            assert len(out) == size
            assert all(isinstance(x, float) for x in out)
            if scale == 0.0:
                assert np.array_equal(out, np.full(size, loc))
            else:
                # The support is [loc, +inf): every draw is at or above `loc`, and the
                # upper end is unbounded, so there is nothing to assert on that side.
                assert np.all(out >= loc)

    def test_02(self):
        rng    = np.random.RandomState(11)
        dfns   = rng.uniform(0.5, 50.0, 10)
        dfds   = rng.uniform(10.0, 50.0, 10)
        locs   = rng.uniform(-50.0, 50.0, 10)
        scales = rng.uniform(0.5,  20.0, 10)
        seeds  = rng.randint(0, 1_000_000, 10)
        n = 50000

        for dfn, dfd, loc, scale, seed in zip(dfns, dfds, locs, scales, seeds):
            out1 = rl.f.rvs(dfn, dfd, loc, scale, 50, int(seed))
            out2 = rl.f.rvs(dfn, dfd, loc, scale, 50, int(seed))
            assert np.array_equal(out1, out2)

        for dfn, dfd, loc, scale, seed in zip(dfns, dfds, locs, scales, seeds):
            samples = np.sort(np.array(rl.f.rvs(dfn, dfd, loc, scale, n, int(seed))))
            # The F distribution has no fourth moment below dfd = 8, so a sample-variance
            # envelope is not an envelope. The empirical CDF is distribution-free: at any
            # fixed quantile it is Binomial(n, q)/n, so 5/sqrt(n) is well past 6 sigma.
            band = 5.0 / math.sqrt(n)
            for q in [0.1, 0.25, 0.5, 0.75, 0.9]:
                x_q = rl.f.ppf(q, dfn, dfd, loc, scale)
                assert abs(np.searchsorted(samples, x_q, side="right") / n - q) < band
            # dfd >= 10 here, so the mean is finite and its own standard error is usable
            mean    = loc + scale * dfd / (dfd - 2.0)
            var     = scale ** 2 * 2.0 * dfd ** 2 * (dfn + dfd - 2.0) / (dfn * (dfd - 2.0) ** 2 * (dfd - 4.0))
            assert abs(samples.mean() - mean) < 6 * math.sqrt(var / n)

    def test_03(self):
        params = [
            (5.0,   2.0,   1e10,  1.0,   1000,   123),
            (5.0,   2.0,  -1e10,  1.0,   1000,   123),
            (5.0,   5.0,   0.0,   1e-6,  1000,   123),
            (5.0,   5.0,   0.0,   1e6,   1000,   123),
            (10.0,  2.0,   1e6,   1e3,   1000,   123),
            (3.0,   3.0,   1e10,  0.0,   100,    123),
            (2.0,   2.0,   0.0,   1.0,   200000, 123),
            (0.25,  0.25,  0.0,   1.0,   1000,   123),
            (1e-3,  1e-3,  0.0,   1.0,   1000,   123),
            (1e-3,  50.0,  0.0,   1.0,   1000,   123),
            (50.0,  1e-3,  0.0,   1.0,   1000,   123),
        ]
        for dfn, dfd, loc, scale, size, seed in params:
            out = np.array(rl.f.rvs(dfn, dfd, loc, scale, size, seed))
            assert len(out) == size
            assert not np.any(np.isnan(out))
            if scale == 0.0:
                assert np.array_equal(out, np.full(size, loc))
            else:
                assert np.all(out >= loc)

    def test_04(self):
        for dfn in [0.0, -1.0, -5.0, float('inf'), float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.f.rvs(dfn, 10.0, 0, 1, 5)

    def test_05(self):
        for dfd in [0.0, -1.0, -5.0, float('inf'), float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.f.rvs(5.0, dfd, 0, 1, 5)

    def test_06(self):
        for loc in [float('inf'), float('-inf'), float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.f.rvs(5.0, 10.0, loc, 1, 5)

    def test_07(self):
        for scale in [-1.0, -0.5, float('inf'), float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.f.rvs(5.0, 10.0, 0, scale, 5)

    def test_08(self):
        for size in [0, -1, -5, "abc"]:
            with pytest.raises(Exception):
                rl.f.rvs(5.0, 10.0, 0, 1, size)

    def test_09(self):
        for random_state in ["abc", -1, 1.5]:
            with pytest.raises(Exception):
                rl.f.rvs(5.0, 10.0, 0, 1, 5, random_state)

    def test_10(self):
        # The eager form takes scalars only, because `size` already fixes the length
        with pytest.raises(Exception):
            rl.f.rvs(pl.Series([1.0, 2.0]), 10.0)
        with pytest.raises(Exception):
            rl.f.rvs(5.0, pl.Series([1.0, 3.0]))
        with pytest.raises(Exception):
            rl.f.rvs(5.0, 10.0, pl.Series([0.0, 5.0]))
        with pytest.raises(Exception):
            rl.f.rvs(5.0, 10.0, 0.0, pl.Series([1.0, 2.0]))

        # The expression draws once per row, so the frame supplies the size
        out = (pl.LazyFrame({"dfn": [5.0] * 7})
            .select(d = expr.stats.f.rvs("dfn", 10.0, random_state=123))
            .collect())
        assert out.height == 7
        assert out["d"].dtype == pl.Float64
        assert all(v > 0.0 for v in out["d"].to_list())

        # Same seed, same values
        again = (pl.LazyFrame({"dfn": [5.0] * 7})
            .select(d = expr.stats.f.rvs("dfn", 10.0, random_state=123))
            .collect())
        assert again["d"].to_list() == out["d"].to_list()

        # Documented divergence: the expression is keyed by row index and the eager
        # form walks a sequential stream, so the same seed gives different values
        assert (pl.LazyFrame({"dfn": [5.0] * 200})
            .select(d = expr.stats.f.rvs("dfn", 10.0, random_state=123))
            .collect())["d"].to_list() != rl.f.rvs(5.0, 10.0, 0.0, 1.0, 200, 123).to_list()

    def test_11(self):
        # Engine invariance - the reason the draw is keyed by row index
        lf = pl.LazyFrame({"dfn": [5.0] * 100_000})
        e = expr.stats.f.rvs("dfn", 10.0, random_state=123)
        a = lf.select(d = e).collect(engine="in-memory")["d"].to_list()
        b = lf.select(d = e).collect(engine="streaming")["d"].to_list()
        assert a == b

        # A per-call stream would emit 16 identical 62 500-row morsels
        assert a[:62_500] != a[62_500:]

        # Slicing is stable
        assert lf.select(d = e).head(3).collect()["d"].to_list() == a[:3]

        # A row's draw travels with the row: reversing the frame permutes the
        # results, it does not redraw them
        frame = pl.DataFrame({"dfn": [5.0] * 50}).with_row_index("i")
        f1 = frame.with_columns(d = expr.stats.f.rvs("dfn", 10.0, random_state=7, index="i"))
        g1 = frame.reverse().with_columns(d = expr.stats.f.rvs("dfn", 10.0, random_state=7, index="i"))
        assert g1.sort("i")["d"].to_list() == f1["d"].to_list()

        # Shapes below 1 take the boosted branch of `ln_gamma_std`, which consumes a
        # variable number of words per draw - the row keying has to survive that too
        lf = pl.LazyFrame({"dfn": [0.5] * 100_000})
        e = expr.stats.f.rvs("dfn", 0.5, random_state=321)
        assert lf.select(d = e).collect(engine="in-memory")["d"].to_list() == \
               lf.select(d = e).collect(engine="streaming")["d"].to_list()

    def test_12(self):
        # Per-row parameters, including `loc` and `scale`
        out = (pl.LazyFrame({"dfn": [5.0, 5.0], "dfd": [10.0, 10.0], "loc": [0.0, 100.0], "scale": [1.0, 2.0]})
            .select(d = expr.stats.f.rvs("dfn", "dfd", "loc", "scale", random_state=99))
            .collect())["d"].to_list()
        assert out[0] > 0.0
        assert out[1] > 100.0

        # `scale == 0` is degenerate and `rvs_at` short-circuits it without touching the
        # generator, so every row is `loc` for any seed - and for no seed at all
        assert (pl.LazyFrame({"dfn": [5.0] * 32})
            .select(d = expr.stats.f.rvs("dfn", 10.0, 7.0, 0.0, random_state=5))
            .collect())["d"].to_list() == [7.0] * 32
        assert (pl.LazyFrame({"dfn": [5.0] * 32})
            .select(d = expr.stats.f.rvs("dfn", 10.0, 7.0, 0.0))
            .collect())["d"].to_list() == [7.0] * 32

        # Nulls and domain violations null the row, they do not abort the query
        out = (pl.LazyFrame({"dfn": [5.0, None, 0.0, -1.0, float("inf"), float("nan")]})
            .select(d = expr.stats.f.rvs("dfn", 10.0, random_state=1))
            .collect())["d"].to_list()
        assert out[0] is not None
        assert out[1] is None                      # null in
        assert out[2] is None                      # dfn <= 0
        assert out[3] is None                      # dfn <= 0
        assert out[4] is None                      # dfn not finite
        assert out[5] is None                      # dfn not finite

        out = (pl.LazyFrame({"dfd": [10.0, None, 0.0, float("inf")]})
            .select(d = expr.stats.f.rvs(5.0, "dfd", random_state=1))
            .collect())["d"].to_list()
        assert out[0] is not None
        assert out[1] is None and out[2] is None and out[3] is None

        out = (pl.LazyFrame({"scale": [1.0, -1.0, float("inf"), None]})
            .select(d = expr.stats.f.rvs(5.0, 10.0, 0.0, "scale", random_state=1))
            .collect())["d"].to_list()
        assert out[0] is not None
        assert out[1] is None                      # scale < 0
        assert out[2] is None                      # scale not finite
        assert out[3] is None                      # null in

        assert (pl.LazyFrame({"loc": [0.0, float("inf")]})
            .select(d = expr.stats.f.rvs(5.0, 10.0, "loc", random_state=1))
            .collect())["d"].to_list()[1] is None  # loc not finite

        # All-literal parameters still produce one draw per row, because the default
        # index supplies the length
        assert (pl.LazyFrame({"anything": [0] * 4})
            .select(d = expr.stats.f.rvs(5.0, 10.0, random_state=1))
            .collect()).height == 4

        # Distributional sanity, mirroring test_02
        n_draws = 100_000
        vals = np.sort(np.array((pl.LazyFrame({"dfn": [5.0] * n_draws})
            .select(d = expr.stats.f.rvs("dfn", 20.0, 0.0, 2.0, random_state=2024))
            .collect())["d"]))
        band = 5.0 / math.sqrt(n_draws)
        for q in [0.1, 0.5, 0.9]:
            x_q = rl.f.ppf(q, 5.0, 20.0, 0.0, 2.0)
            assert abs(np.searchsorted(vals, x_q, side="right") / n_draws - q) < band

    def test_13(self):
        # Documented caveat: `pl.int_range(pl.len())` restarts at 0 inside each group,
        # so a fixed seed repeats the same draws in every group
        frame = pl.DataFrame({"g": ["a"] * 50 + ["b"] * 50, "dfn": [5.0] * 100})
        d = frame.with_columns(
            d = expr.stats.f.rvs("dfn", 10.0, random_state=5).over("g"))["d"].to_list()
        assert d[:50] == d[50:]

        d = (frame.group_by("g", maintain_order=True)
            .agg(expr.stats.f.rvs("dfn", 10.0, random_state=5)))["dfn"].to_list()
        assert d[0] == d[1]

        # ... and it is not a property of the seed: an unseeded expression draws one
        # base seed per call, and the call is flat, so the groups still coincide
        d = frame.with_columns(
            d = expr.stats.f.rvs("dfn", 10.0).over("g"))["d"].to_list()
        assert d[:50] == d[50:]

        # ... and a global row index is the documented fix
        d = (frame.with_row_index("i")
            .with_columns(d = expr.stats.f.rvs("dfn", 10.0, random_state=5, index="i").over("g"))
            )["d"].to_list()
        assert d[:50] != d[50:]

        # Documented caveat: independent columns need distinct seeds
        out = pl.DataFrame({"dfn": [5.0] * 100}).with_columns(
            x = expr.stats.f.rvs("dfn", 10.0, random_state=1),
            y = expr.stats.f.rvs("dfn", 10.0, random_state=2),
        )
        assert out["x"].to_list() != out["y"].to_list()

    def test_14(self):
        # The expression must accept the same seeds the eager form does, which means
        # the whole u64 range has to survive the pickled kwargs boundary
        for random_state in [0, 2**53, 2**63 - 1, 2**63, 2**64 - 1]:
            out = (pl.LazyFrame({"dfn": [5.0] * 4})
                .select(d = expr.stats.f.rvs("dfn", 10.0, random_state=random_state))
                .collect())
            assert out.height == 4
            assert all(v > 0.0 for v in out["d"].to_list())

        # Seeds either side of the signed boundary stay distinct
        def draw(random_state):
            return (pl.LazyFrame({"dfn": [5.0] * 50})
                .select(d = expr.stats.f.rvs("dfn", 10.0, random_state=random_state))
                .collect())["d"].to_list()
        assert draw(2**63 - 1) != draw(2**63)

        # Rejected the same way the eager form rejects them, and on the Python side
        for random_state in ["abc", -1, 1.5, 2**64]:
            with pytest.raises(Exception):
                expr.stats.f.rvs("dfn", 10.0, random_state=random_state)

#-----------------------------------------------------------------------------#
# ---- F.PDF(x, dfn, dfd, loc, scale)
#-----------------------------------------------------------------------------#
def f_pdf_exact(x, dfn, dfd, loc, scale):
      y = (mpf(x) - mpf(loc)) / mpf(scale)
      if y < 0:
          return mpf(0)
      a, b = mpf(dfn) / 2, mpf(dfd) / 2
      u = dfn * y / (dfn * y + dfd)
      v = mpf(dfd) / (dfn * y + dfd)
      return exp(a * log(u) + b * log(v) - log(y) - log(beta(a, b))) / mpf(scale)

class TestFPDF:
    def test_01(self):
        xs     = np.array([1.0,  0.5,  3.0,  2.0,  0.25,  1.0,  4.0,  0.02, 10.0,  -0.5,  0.0,   1.0,   3.3,  1.0,    0.2])
        dfns   = np.array([5.0,  1.0,  4.0,  10.0, 2.0,   1.0,  3.0,  0.25, 2.0,   5.0,   2.0,   0.5,   4.0,  100.0,  3.0])
        dfds   = np.array([2.0,  1.0,  6.0,  20.0, 3.0,   3.0,  3.0,  7.7,  5.0,   3.0,   1.0,   0.5,   2.5,  100.0,  1.0])
        locs   = np.array([0.0,  0.0,  1.0,  0.0,  0.0,   0.0,  0.0,  0.0,  0.0,  -1.0,   0.0,   0.0,   0.5,  0.0,    0.0])
        scales = np.array([1.0,  1.0,  2.0,  1.0,  1.0,   1.0,  1.0,  1.0,  1.0,   4.0,   1.0,   1.0,   7.0,  1.0,    1.0])
        outs = np.array([rl.f.pdf(x, dfn, dfd, loc, scale) for (x, dfn, dfd, loc, scale) in zip(xs, dfns, dfds, locs, scales)])
        refs = sc.f.pdf(xs, dfns, dfds, locs, scales)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))

    def test_02(self):
        rng    = np.random.RandomState(42)
        dfns   = rng.uniform(0.00001, 1000.0, 1000)
        dfds   = rng.uniform(0.00001, 1000.0, 1000)
        locs   = rng.uniform(-1000.0, 1000.0, 1000)
        scales = rng.uniform(0.00001, 1000.0, 1000)
        xs     = locs + scales * rng.uniform(0.0, 10.0, 1000)
        outs = np.array([rl.f.pdf(x, dfn, dfd, loc, scale) for (x, dfn, dfd, loc, scale) in zip(xs, dfns, dfds, locs, scales)])
        refs = np.array([float(f_pdf_exact(x, dfn, dfd, loc, scale)) for (x, dfn, dfd, loc, scale) in zip(xs, dfns, dfds, locs, scales)])
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))

    def test_03(self):
        xs     = np.array([1e-300, 1e-300, 1.0,  1.0,  1e12,  1e-12, 1.0,   1.0,    1.0, -1.0,  0.5,  0.0,  1.0,  0.0,  1.0,  0.0,  1.0, 3.0,  1.0,          1.0])
        dfns   = np.array([1.0,    5.0,    1e-3, 2e4,  5.0,   5.0,   1e-4,  500.0, 1e-6,  5.0,  5.0,  1.0,  0.5,  2.0,  2.0,  5.0,  5.0, 5.0, 32.0,          5.0])
        dfds   = np.array([1.0,    5.0,    1e-3, 2e4,  5.0,   5.0,   1e-4,  500.0, 1e-6, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 8.0, 32.0,         10.0])
        locs   = np.array([0.0,    0.0,    0.0,  0.0,  0.0,   0.0,   0.0,   0.0,    0.0,  1.0,  1.0,  1.0,  1.0,  0.0,  1.0,  0.0,  1.0, 0.0,  0.0,          0.0])
        scales = np.array([1.0,    1.0,    1.0,  1.0,  1.0,   1.0,   1.0,   1.0,    1.0,  1.0,  1.0,  1.0,  2.0,  1.0,  2.0,  1.0,  2.0, 1.0,  1.0, float('inf')])
        outs = np.array([rl.f.pdf(x, dfn, dfd, loc, scale) for (x, dfn, dfd, loc, scale) in zip(xs, dfns, dfds, locs, scales)])
        refs = sc.f.pdf(xs, dfns, dfds, loc=locs, scale=scales)
        keep = np.setdiff1d(np.arange(len(xs)), [3])
        assert np.all(outs[keep] == pytest.approx(refs[keep], abs=abs_thresh, rel=rel_thresh))
        assert outs[3] == pytest.approx(f_pdf_exact(1.0, 2e4, 2e4, 0.0, 1.0), abs=abs_thresh, rel=rel_thresh)
        assert rl.f.pdf(1.0, 2e5, 2e5) == pytest.approx(f_pdf_exact(1.0, 2e5, 2e5, 0.0, 1.0), abs=abs_thresh, rel=rel_thresh)

    def test_04(self):
        for x in [float('inf'), float('-inf'), float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.f.pdf(x, 5.0, 10.0, 0.0, 1.0)

    def test_05(self):
        for dfn in [0.0, -1.0, -5.0, float('inf'), float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.f.pdf(1.0, dfn, 10.0, 0.0, 1.0)

    def test_06(self):
        for dfd in [0.0, -1.0, -5.0, float('inf'), float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.f.pdf(1.0, 5.0, dfd, 0.0, 1.0)

    def test_07(self):
        for loc in [float('inf'), float('-inf'), float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.f.pdf(1.0, 5.0, 10.0, loc, 1.0)

    def test_08(self):
        for scale in [0.0, -1.0, -0.5, float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.f.pdf(1.0, 5.0, 10.0, 0.0, scale)

    def test_09(self):
        # Multiple Polars Series
        assert rl.f.pdf(pl.Series([0.5, 2.0]), 5.0, 10.0).to_list() == [
            rl.f.pdf(0.5, 5.0, 10.0), rl.f.pdf(2.0, 5.0, 10.0)
        ]
        assert rl.f.pdf(1.0, pl.Series([1.0, 5.0]), 10.0).to_list() == [
            rl.f.pdf(1.0, 1.0, 10.0), rl.f.pdf(1.0, 5.0, 10.0)
        ]
        assert rl.f.pdf(1.0, 5.0, pl.Series([1.0, 20.0])).to_list() == [
            rl.f.pdf(1.0, 5.0, 1.0), rl.f.pdf(1.0, 5.0, 20.0)
        ]
        assert rl.f.pdf(pl.Series([0.5, 2.0]), pl.Series([1.0, 5.0]), pl.Series([2.0, 10.0]),
                        pl.Series([0.0, 0.0]), pl.Series([1.0, 1.0])).to_list() == [
            rl.f.pdf(0.5, 1.0, 2.0, 0.0, 1.0), rl.f.pdf(2.0, 5.0, 10.0, 0.0, 1.0)
        ]

        # A length-1 Series broadcasts like a scalar
        assert rl.f.pdf(pl.Series([0.5, 2.0]), pl.Series([5.0]), 10.0).to_list() == [
            rl.f.pdf(0.5, 5.0, 10.0), rl.f.pdf(2.0, 5.0, 10.0)
        ]

        # The result is Float64 and named after the first Series argument
        assert rl.f.pdf(pl.Series("x", [0.5, 2.0]), 5.0, 10.0).name == "x"
        assert rl.f.pdf(1.0, pl.Series("dfn", [1.0, 5.0]), 10.0).name == "dfn"
        assert rl.f.pdf(1.0, 5.0, pl.Series("dfd", [1.0, 20.0])).name == "dfd"
        assert rl.f.pdf(pl.Series([0.5, 2.0]), 5.0, 10.0).dtype == pl.Float64

        # An integer column is cast to Float64, it is not rejected
        assert rl.f.pdf(1.0, pl.Series([1, 5]), 10.0).to_list() == [
            rl.f.pdf(1.0, 1.0, 10.0), rl.f.pdf(1.0, 5.0, 10.0)
        ]

        # A DataFrame column is just a Series
        frame = pl.DataFrame({"x": [0.5, 2.0], "dfn": [1.0, 5.0], "dfd": [2.0, 10.0]})
        assert rl.f.pdf(frame["x"], frame["dfn"], frame["dfd"]).to_list() == [
            rl.f.pdf(0.5, 1.0, 2.0), rl.f.pdf(2.0, 5.0, 10.0)
        ]

        # Input Violations
        assert rl.f.pdf(pl.Series([1.0, None]), 5.0, 10.0).to_list()[1] is None
        assert rl.f.pdf(1.0, pl.Series([5.0, None]), 10.0).to_list()[1] is None
        assert rl.f.pdf(1.0, 5.0, pl.Series([10.0, None])).to_list()[1] is None
        assert rl.f.pdf(1.0, 5.0, 10.0, pl.Series([0.0, None])).to_list()[1] is None
        assert rl.f.pdf(1.0, 5.0, 10.0, 0.0, pl.Series([1.0, None])).to_list()[1] is None
        assert all(x is None for x in rl.f.pdf(pl.Series([None, None]), 5.0, 10.0).to_list())
        assert rl.f.pdf(pl.Series([1.0, float("inf")]), 5.0, 10.0).to_list()[1] is None      # x not finite
        assert rl.f.pdf(pl.Series([1.0, float("nan")]), 5.0, 10.0).to_list()[1] is None      # x not finite
        assert rl.f.pdf(1.0, pl.Series([5.0, 0.0]), 10.0).to_list()[1] is None               # dfn <= 0
        assert rl.f.pdf(1.0, pl.Series([5.0, -1.0]), 10.0).to_list()[1] is None              # dfn <= 0
        assert rl.f.pdf(1.0, pl.Series([5.0, float("inf")]), 10.0).to_list()[1] is None      # dfn not finite
        assert rl.f.pdf(1.0, 5.0, pl.Series([10.0, 0.0])).to_list()[1] is None               # dfd <= 0
        assert rl.f.pdf(1.0, 5.0, pl.Series([10.0, float("inf")])).to_list()[1] is None      # dfd not finite
        assert rl.f.pdf(1.0, 5.0, 10.0, pl.Series([0.0, float("inf")])).to_list()[1] is None # loc not finite
        assert rl.f.pdf(1.0, 5.0, 10.0, 0.0, pl.Series([1.0, 0.0])).to_list()[1] is None     # scale <= 0
        assert rl.f.pdf(1.0, 5.0, 10.0, 0.0, pl.Series([1.0, float("nan")])).to_list()[1] is None

        # `scale = +inf` is a value, not a violation: the density flattens onto 0
        assert rl.f.pdf(1.0, 5.0, 10.0, 0.0, pl.Series([float("inf")])).to_list() == [0.0]

        # Outside the support is a value, not a violation
        assert rl.f.pdf(pl.Series([-1.0, 1.0]), 5.0, 10.0).to_list()[0] == 0.0

        # The scalar path stays strict where the Series path nulls
        with pytest.raises(Exception):
            rl.f.pdf(1.0, 0.0, 10.0)

        # Length of inputs mismatch
        with pytest.raises(ValueError, match="lengths don't match"):
            rl.f.pdf(pl.Series([0.5, 1.0, 2.0]), pl.Series([1.0, 5.0]), 10.0)

    def test_10(self):
        data = {"x": [0.5, 2.0], "dfn": [1.0, 5.0], "dfd": [2.0, 10.0], "loc": [0.0, -1.0], "scale": [1.0, 2.0]}
        want = [rl.f.pdf(0.5, 1.0, 2.0, 0.0, 1.0), rl.f.pdf(2.0, 5.0, 10.0, -1.0, 2.0)]

        # Polars DataFrame
        out = pl.DataFrame(data).with_columns(
            result = expr.stats.f.pdf("x", "dfn", "dfd", "loc", "scale"))
        assert out.columns == ["x", "dfn", "dfd", "loc", "scale", "result"]
        assert out["result"].dtype == pl.Float64
        assert out["result"].to_list() == want

        # Polars LazyFrame
        assert (pl.LazyFrame(data)
            .select(result = expr.stats.f.pdf(pl.col("x"), pl.col("dfn"), pl.col("dfd"), pl.col("loc"), pl.col("scale")))
            .collect())["result"].to_list() == want

        # Literals broadcast against columns
        assert (pl.LazyFrame({"x": [0.5, 2.0]})
            .select(result = expr.stats.f.pdf("x", 5.0, 10.0))
            .collect())["result"].to_list() == [rl.f.pdf(0.5, 5.0, 10.0), rl.f.pdf(2.0, 5.0, 10.0)]

        # `loc` and `scale` default to 0 and 1 and are broadcastable per row
        assert (pl.LazyFrame({"x": [0.5, 1.5], "loc": [0.0, 1.0]})
            .select(result = expr.stats.f.pdf("x", 5.0, 10.0, "loc"))
            .collect())["result"].to_list() == [rl.f.pdf(0.5, 5.0, 10.0), rl.f.pdf(1.5, 5.0, 10.0, 1.0)]

        # A bad row nulls that row rather than aborting the query
        assert (pl.LazyFrame({"x": [0.5, float("inf"), None]})
            .select(result = expr.stats.f.pdf("x", 5.0, 10.0))
            .collect())["result"].to_list() == [rl.f.pdf(0.5, 5.0, 10.0), None, None]
        assert (pl.LazyFrame({"dfn": [5.0, 0.0, -1.0, None]})
            .select(result = expr.stats.f.pdf(1.0, "dfn", 10.0))
            .collect())["result"].to_list() == [rl.f.pdf(1.0, 5.0, 10.0), None, None, None]
        assert (pl.LazyFrame({"dfd": [10.0, 0.0, None]})
            .select(result = expr.stats.f.pdf(1.0, 5.0, "dfd"))
            .collect())["result"].to_list() == [rl.f.pdf(1.0, 5.0, 10.0), None, None]
        assert (pl.LazyFrame({"scale": [1.0, 0.0, float("nan")]})
            .select(result = expr.stats.f.pdf(1.0, 5.0, 10.0, 0.0, "scale"))
            .collect())["result"].to_list() == [rl.f.pdf(1.0, 5.0, 10.0), None, None]

        # The streaming engine agrees with the in-memory one
        lf = pl.LazyFrame({"x": [i / 20 for i in range(200)]}) \
            .select(result = expr.stats.f.pdf("x", 5.0, 10.0))
        assert lf.collect(engine="streaming")["result"].to_list() == \
               lf.collect(engine="in-memory")["result"].to_list()

#-----------------------------------------------------------------------------#
# ---- F.CDF(x, dfn, dfd, loc, scale)
#-----------------------------------------------------------------------------#
class TestFCDF:
    def test_01(self):
        xs     = np.array([1.0,  0.5,  3.0,  2.0,  0.25,  1.0,  4.0,  0.02, 10.0,  -0.5,  0.0,   1.0,   3.3,  1.0,    0.2])
        dfns   = np.array([5.0,  1.0,  4.0,  10.0, 2.0,   1.0,  3.0,  0.25, 2.0,   5.0,   2.0,   0.5,   4.0,  100.0,  3.0])
        dfds   = np.array([2.0,  1.0,  6.0,  20.0, 3.0,   3.0,  3.0,  7.7,  5.0,   3.0,   1.0,   0.5,   2.5,  100.0,  1.0])
        locs   = np.array([0.0,  0.0,  1.0,  0.0,  0.0,   0.0,  0.0,  0.0,  0.0,  -1.0,   0.0,   0.0,   0.5,  0.0,    0.0])
        scales = np.array([1.0,  1.0,  2.0,  1.0,  1.0,   1.0,  1.0,  1.0,  1.0,   4.0,   1.0,   1.0,   7.0,  1.0,    1.0])
        outs = np.array([rl.f.cdf(x, dfn, dfd, loc, scale) for (x, dfn, dfd, loc, scale) in zip(xs, dfns, dfds, locs, scales)])
        refs = sc.f.cdf(xs, dfns, dfds, loc=locs, scale=scales)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))

    def test_02(self):
        rng    = np.random.RandomState(101)
        dfns   = rng.uniform(0.00001, 1000.0, 1000)
        dfds   = rng.uniform(0.00001, 1000.0, 1000)
        locs   = rng.uniform(-1000.0, 1000.0, 1000)
        scales = rng.uniform(0.00001, 1000.0, 1000)
        xs     = locs + scales * rng.uniform(-0.1, 10.0, 1000)
        outs = np.array([rl.f.cdf(x, dfn, dfd, loc, scale) for (x, dfn, dfd, loc, scale) in zip(xs, dfns, dfds, locs, scales)])
        refs = sc.f.cdf(xs, dfns, dfds, loc=locs, scale=scales)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))

    def test_03(self):
        xs     = np.array([1e-300, 1e-10, 1.0,  1.0,  1e10,  1e-10, 1.0,   1.0,   1.0,    1.0,  0.0, -5.0,  1.0, 3.0, 1.0,          1.0])
        dfns   = np.array([5.0,    5.0,   1e-3, 2e4,  5.0,   5.0,   2e4,   1e-4,  500.0, 1e-6,  5.0,  5.0,  5.0, 5.0, 7.0,          5.0])
        dfds   = np.array([2.0,    2.0,   1e-3, 2e4,  5.0,   5.0,   2e4,   1e-4,  500.0, 1e-6, 10.0, 10.0, 10.0, 8.0, 7.0,         10.0])
        locs   = np.array([0.0,    0.0,   0.0,  0.0,  0.0,   0.0,   0.0,   0.0,   0.0,    0.0,  0.0,  0.0,  1.0, 0.0, 0.0,          0.0])
        scales = np.array([1.0,    1.0,   1.0,  1.0,  1.0,   1.0,   1.0,   1.0,   1.0,    1.0,  1.0,  1.0,  2.0, 1.0, 1.0, float('inf')])
        outs = np.array([rl.f.cdf(x, dfn, dfd, loc, scale) for (x, dfn, dfd, loc, scale) in zip(xs, dfns, dfds, locs, scales)])
        refs = sc.f.cdf(xs, dfns, dfds, loc=locs, scale=scales)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))

    def test_04(self):
        for x in [float('inf'), float('-inf'), float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.f.cdf(x, 5.0, 10.0, 0.0, 1.0)

    def test_05(self):
        for dfn in [0.0, -1.0, -5.0, float('inf'), float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.f.cdf(1.0, dfn, 10.0, 0.0, 1.0)

    def test_06(self):
        for dfd in [0.0, -1.0, -5.0, float('inf'), float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.f.cdf(1.0, 5.0, dfd, 0.0, 1.0)

    def test_07(self):
        for loc in [float('inf'), float('-inf'), float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.f.cdf(1.0, 5.0, 10.0, loc, 1.0)

    def test_08(self):
        for scale in [0.0, -1.0, -0.5, float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.f.cdf(1.0, 5.0, 10.0, 0.0, scale)

    def test_09(self):
        # Multiple Polars Series
        assert rl.f.cdf(pl.Series([0.5, 2.0]), 5.0, 10.0).to_list() == [
            rl.f.cdf(0.5, 5.0, 10.0), rl.f.cdf(2.0, 5.0, 10.0)
        ]
        assert rl.f.cdf(1.0, pl.Series([1.0, 5.0]), 10.0).to_list() == [
            rl.f.cdf(1.0, 1.0, 10.0), rl.f.cdf(1.0, 5.0, 10.0)
        ]
        assert rl.f.cdf(1.0, 5.0, pl.Series([1.0, 20.0])).to_list() == [
            rl.f.cdf(1.0, 5.0, 1.0), rl.f.cdf(1.0, 5.0, 20.0)
        ]
        assert rl.f.cdf(pl.Series([0.5, 2.0]), pl.Series([1.0, 5.0]), pl.Series([2.0, 10.0]),
                        pl.Series([0.0, 0.0]), pl.Series([1.0, 1.0])).to_list() == [
            rl.f.cdf(0.5, 1.0, 2.0, 0.0, 1.0), rl.f.cdf(2.0, 5.0, 10.0, 0.0, 1.0)
        ]

        # A length-1 Series broadcasts like a scalar
        assert rl.f.cdf(pl.Series([0.5, 2.0]), pl.Series([5.0]), 10.0).to_list() == [
            rl.f.cdf(0.5, 5.0, 10.0), rl.f.cdf(2.0, 5.0, 10.0)
        ]

        # The result is Float64 and named after the first Series argument
        assert rl.f.cdf(pl.Series("x", [0.5, 2.0]), 5.0, 10.0).name == "x"
        assert rl.f.cdf(1.0, pl.Series("dfn", [1.0, 5.0]), 10.0).name == "dfn"
        assert rl.f.cdf(pl.Series([0.5, 2.0]), 5.0, 10.0).dtype == pl.Float64

        # `cdf` and `sf` still sum to 1 across a Series
        s = pl.Series([0.25, 1.0, 4.0])
        assert (rl.f.cdf(s, 5.0, 10.0) + rl.f.sf(s, 5.0, 10.0)).to_list() == pytest.approx(
            [1.0, 1.0, 1.0], abs=abs_thresh, rel=rel_thresh)

        # Input Violations
        assert rl.f.cdf(pl.Series([1.0, None]), 5.0, 10.0).to_list()[1] is None
        assert rl.f.cdf(1.0, pl.Series([5.0, None]), 10.0).to_list()[1] is None
        assert rl.f.cdf(1.0, 5.0, pl.Series([10.0, None])).to_list()[1] is None
        assert rl.f.cdf(1.0, 5.0, 10.0, pl.Series([0.0, None])).to_list()[1] is None
        assert rl.f.cdf(1.0, 5.0, 10.0, 0.0, pl.Series([1.0, None])).to_list()[1] is None
        assert all(x is None for x in rl.f.cdf(pl.Series([None, None]), 5.0, 10.0).to_list())
        assert rl.f.cdf(pl.Series([1.0, float("inf")]), 5.0, 10.0).to_list()[1] is None      # x not finite
        assert rl.f.cdf(pl.Series([1.0, float("nan")]), 5.0, 10.0).to_list()[1] is None      # x not finite
        assert rl.f.cdf(1.0, pl.Series([5.0, 0.0]), 10.0).to_list()[1] is None               # dfn <= 0
        assert rl.f.cdf(1.0, pl.Series([5.0, float("inf")]), 10.0).to_list()[1] is None      # dfn not finite
        assert rl.f.cdf(1.0, 5.0, pl.Series([10.0, -1.0])).to_list()[1] is None              # dfd <= 0
        assert rl.f.cdf(1.0, 5.0, 10.0, pl.Series([0.0, float("inf")])).to_list()[1] is None # loc not finite
        assert rl.f.cdf(1.0, 5.0, 10.0, 0.0, pl.Series([1.0, -1.0])).to_list()[1] is None    # scale <= 0
        assert rl.f.cdf(1.0, 5.0, 10.0, 0.0, pl.Series([1.0, float("nan")])).to_list()[1] is None

        # `scale = +inf` is a value, not a violation: the whole mass moves right
        assert rl.f.cdf(1.0, 5.0, 10.0, 0.0, pl.Series([float("inf")])).to_list() == [0.0]

        # Outside the support is a value, not a violation
        assert rl.f.cdf(pl.Series([-1.0, 1.0]), 5.0, 10.0).to_list()[0] == 0.0

        # The scalar path stays strict where the Series path nulls
        with pytest.raises(Exception):
            rl.f.cdf(1.0, 0.0, 10.0)

        # Length of inputs mismatch
        with pytest.raises(ValueError, match="lengths don't match"):
            rl.f.cdf(pl.Series([0.5, 1.0, 2.0]), pl.Series([1.0, 5.0]), 10.0)

    def test_10(self):
        data = {"x": [0.5, 2.0], "dfn": [1.0, 5.0], "dfd": [2.0, 10.0], "loc": [0.0, -1.0], "scale": [1.0, 2.0]}
        want = [rl.f.cdf(0.5, 1.0, 2.0, 0.0, 1.0), rl.f.cdf(2.0, 5.0, 10.0, -1.0, 2.0)]

        # Polars DataFrame
        out = pl.DataFrame(data).with_columns(
            result = expr.stats.f.cdf("x", "dfn", "dfd", "loc", "scale"))
        assert out.columns == ["x", "dfn", "dfd", "loc", "scale", "result"]
        assert out["result"].dtype == pl.Float64
        assert out["result"].to_list() == want

        # Polars LazyFrame
        assert (pl.LazyFrame(data)
            .select(result = expr.stats.f.cdf(pl.col("x"), pl.col("dfn"), pl.col("dfd"), pl.col("loc"), pl.col("scale")))
            .collect())["result"].to_list() == want

        # Literals broadcast against columns
        assert (pl.LazyFrame({"x": [0.5, 2.0]})
            .select(result = expr.stats.f.cdf("x", 5.0, 10.0))
            .collect())["result"].to_list() == [rl.f.cdf(0.5, 5.0, 10.0), rl.f.cdf(2.0, 5.0, 10.0)]

        # `cdf` is non-decreasing along a column
        out = (pl.LazyFrame({"x": [i / 10 for i in range(101)]})
            .select(result = expr.stats.f.cdf("x", 5.0, 10.0))
            .collect())["result"].to_list()
        assert all(b >= a for a, b in zip(out, out[1:]))

        # `cdf + sf == 1` inside a single query
        out = (pl.LazyFrame({"x": [0.25, 1.0, 4.0]})
            .select(total = expr.stats.f.cdf("x", 5.0, 10.0) + expr.stats.f.sf("x", 5.0, 10.0))
            .collect())["total"].to_list()
        assert out == pytest.approx([1.0, 1.0, 1.0], abs=abs_thresh, rel=rel_thresh)

        # A bad row nulls that row rather than aborting the query
        assert (pl.LazyFrame({"x": [0.5, float("inf"), None]})
            .select(result = expr.stats.f.cdf("x", 5.0, 10.0))
            .collect())["result"].to_list() == [rl.f.cdf(0.5, 5.0, 10.0), None, None]

        # The streaming engine agrees with the in-memory one
        lf = pl.LazyFrame({"x": [i / 20 for i in range(200)]}) \
            .select(result = expr.stats.f.cdf("x", 5.0, 10.0))
        assert lf.collect(engine="streaming")["result"].to_list() == \
               lf.collect(engine="in-memory")["result"].to_list()

#-----------------------------------------------------------------------------#
# ---- F.SF(x, dfn, dfd, loc, scale)
#-----------------------------------------------------------------------------#
class TestFSF:
    def test_01(self):
        xs     = np.array([1.0,  0.5,  3.0,  2.0,  0.25,  1.0,  4.0,  0.02, 10.0,  -0.5,  0.0,   1.0,   3.3,  1.0,    0.2])
        dfns   = np.array([5.0,  1.0,  4.0,  10.0, 2.0,   1.0,  3.0,  0.25, 2.0,   5.0,   2.0,   0.5,   4.0,  100.0,  3.0])
        dfds   = np.array([2.0,  1.0,  6.0,  20.0, 3.0,   3.0,  3.0,  7.7,  5.0,   3.0,   1.0,   0.5,   2.5,  100.0,  1.0])
        locs   = np.array([0.0,  0.0,  1.0,  0.0,  0.0,   0.0,  0.0,  0.0,  0.0,  -1.0,   0.0,   0.0,   0.5,  0.0,    0.0])
        scales = np.array([1.0,  1.0,  2.0,  1.0,  1.0,   1.0,  1.0,  1.0,  1.0,   4.0,   1.0,   1.0,   7.0,  1.0,    1.0])
        outs = np.array([rl.f.sf(x, dfn, dfd, loc, scale) for (x, dfn, dfd, loc, scale) in zip(xs, dfns, dfds, locs, scales)])
        refs = sc.f.sf(xs, dfns, dfds, loc=locs, scale=scales)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))

    def test_02(self):
        rng    = np.random.RandomState(202)
        dfns   = rng.uniform(0.00001, 1000.0, 1000)
        dfds   = rng.uniform(0.00001, 1000.0, 1000)
        locs   = rng.uniform(-1000.0, 1000.0, 1000)
        scales = rng.uniform(0.00001, 1000.0, 1000)
        xs     = locs + scales * rng.uniform(-0.1, 10.0, 1000)
        outs = np.array([rl.f.sf(x, dfn, dfd, loc, scale) for (x, dfn, dfd, loc, scale) in zip(xs, dfns, dfds, locs, scales)])
        refs = sc.f.sf(xs, dfns, dfds, loc=locs, scale=scales)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))

    def test_03(self):
        xs     = np.array([1e10,  1e30,  1e100, 1.0,  1.0,  1e-10, 1.0,   1.0,   1.0,    1.0, 1e6, 1e300,  0.0, -5.0,  1.0,          1.0])
        dfns   = np.array([5.0,   5.0,   2.0,   1e-3, 2e4,  5.0,   2e4,   1e-4,  500.0, 1e-6, 5.0,   1.0,  5.0,  5.0,  5.0,          5.0])
        dfds   = np.array([5.0,   5.0,   3.0,   1e-3, 2e4,  5.0,   2e4,   1e-4,  500.0, 1e-6, 5.0,   1.0, 10.0, 10.0, 10.0,         10.0])
        locs   = np.array([0.0,   0.0,   0.0,   0.0,  0.0,  0.0,   0.0,   0.0,   0.0,    0.0, 0.0,   0.0,  0.0,  0.0,  1.0,          0.0])
        scales = np.array([1.0,   1.0,   1.0,   1.0,  1.0,  1.0,   1.0,   1.0,   1.0,    1.0, 1.0,   1.0,  1.0,  1.0,  2.0, float('inf')])
        outs = np.array([rl.f.sf(x, dfn, dfd, loc, scale) for (x, dfn, dfd, loc, scale) in zip(xs, dfns, dfds, locs, scales)])
        refs = sc.f.sf(xs, dfns, dfds, loc=locs, scale=scales)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))

    def test_04(self):
        for x in [float('inf'), float('-inf'), float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.f.sf(x, 5.0, 10.0, 0.0, 1.0)

    def test_05(self):
        for dfn in [0.0, -1.0, -5.0, float('inf'), float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.f.sf(1.0, dfn, 10.0, 0.0, 1.0)

    def test_06(self):
        for dfd in [0.0, -1.0, -5.0, float('inf'), float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.f.sf(1.0, 5.0, dfd, 0.0, 1.0)

    def test_07(self):
        for loc in [float('inf'), float('-inf'), float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.f.sf(1.0, 5.0, 10.0, loc, 1.0)

    def test_08(self):
        for scale in [0.0, -1.0, -0.5, float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.f.sf(1.0, 5.0, 10.0, 0.0, scale)

    def test_09(self):
        # Multiple Polars Series
        assert rl.f.sf(pl.Series([0.5, 2.0]), 5.0, 10.0).to_list() == [
            rl.f.sf(0.5, 5.0, 10.0), rl.f.sf(2.0, 5.0, 10.0)
        ]
        assert rl.f.sf(1.0, pl.Series([1.0, 5.0]), 10.0).to_list() == [
            rl.f.sf(1.0, 1.0, 10.0), rl.f.sf(1.0, 5.0, 10.0)
        ]
        assert rl.f.sf(1.0, 5.0, pl.Series([1.0, 20.0])).to_list() == [
            rl.f.sf(1.0, 5.0, 1.0), rl.f.sf(1.0, 5.0, 20.0)
        ]

        # A length-1 Series broadcasts like a scalar
        assert rl.f.sf(pl.Series([0.5, 2.0]), pl.Series([5.0]), 10.0).to_list() == [
            rl.f.sf(0.5, 5.0, 10.0), rl.f.sf(2.0, 5.0, 10.0)
        ]

        # The result is Float64 and named after the first Series argument
        assert rl.f.sf(pl.Series("x", [0.5, 2.0]), 5.0, 10.0).name == "x"
        assert rl.f.sf(1.0, pl.Series("dfn", [1.0, 5.0]), 10.0).name == "dfn"
        assert rl.f.sf(pl.Series([0.5, 2.0]), 5.0, 10.0).dtype == pl.Float64

        # Input Violations
        assert rl.f.sf(pl.Series([1.0, None]), 5.0, 10.0).to_list()[1] is None
        assert rl.f.sf(1.0, pl.Series([5.0, None]), 10.0).to_list()[1] is None
        assert rl.f.sf(1.0, 5.0, pl.Series([10.0, None])).to_list()[1] is None
        assert rl.f.sf(1.0, 5.0, 10.0, pl.Series([0.0, None])).to_list()[1] is None
        assert rl.f.sf(1.0, 5.0, 10.0, 0.0, pl.Series([1.0, None])).to_list()[1] is None
        assert all(x is None for x in rl.f.sf(pl.Series([None, None]), 5.0, 10.0).to_list())
        assert rl.f.sf(pl.Series([1.0, float("inf")]), 5.0, 10.0).to_list()[1] is None      # x not finite
        assert rl.f.sf(1.0, pl.Series([5.0, 0.0]), 10.0).to_list()[1] is None               # dfn <= 0
        assert rl.f.sf(1.0, 5.0, pl.Series([10.0, 0.0])).to_list()[1] is None               # dfd <= 0
        assert rl.f.sf(1.0, 5.0, 10.0, pl.Series([0.0, float("inf")])).to_list()[1] is None # loc not finite
        assert rl.f.sf(1.0, 5.0, 10.0, 0.0, pl.Series([1.0, 0.0])).to_list()[1] is None     # scale <= 0

        # `scale = +inf` is a value, not a violation
        assert rl.f.sf(1.0, 5.0, 10.0, 0.0, pl.Series([float("inf")])).to_list() == [1.0]

        # Outside the support is a value, not a violation
        assert rl.f.sf(pl.Series([-1.0, 1.0]), 5.0, 10.0).to_list()[0] == 1.0

        # The scalar path stays strict where the Series path nulls
        with pytest.raises(Exception):
            rl.f.sf(1.0, 0.0, 10.0)

        # Length of inputs mismatch
        with pytest.raises(ValueError, match="lengths don't match"):
            rl.f.sf(pl.Series([0.5, 1.0, 2.0]), pl.Series([1.0, 5.0]), 10.0)

    def test_10(self):
        data = {"x": [0.5, 2.0], "dfn": [1.0, 5.0], "dfd": [2.0, 10.0], "loc": [0.0, -1.0], "scale": [1.0, 2.0]}
        want = [rl.f.sf(0.5, 1.0, 2.0, 0.0, 1.0), rl.f.sf(2.0, 5.0, 10.0, -1.0, 2.0)]

        # Polars DataFrame
        out = pl.DataFrame(data).with_columns(
            result = expr.stats.f.sf("x", "dfn", "dfd", "loc", "scale"))
        assert out.columns == ["x", "dfn", "dfd", "loc", "scale", "result"]
        assert out["result"].dtype == pl.Float64
        assert out["result"].to_list() == want

        # Polars LazyFrame
        assert (pl.LazyFrame(data)
            .select(result = expr.stats.f.sf(pl.col("x"), pl.col("dfn"), pl.col("dfd"), pl.col("loc"), pl.col("scale")))
            .collect())["result"].to_list() == want

        # `sf` is non-increasing along a column
        out = (pl.LazyFrame({"x": [i / 10 for i in range(101)]})
            .select(result = expr.stats.f.sf("x", 5.0, 10.0))
            .collect())["result"].to_list()
        assert all(b <= a for a, b in zip(out, out[1:]))

        # A bad row nulls that row rather than aborting the query
        assert (pl.LazyFrame({"x": [0.5, float("inf"), None]})
            .select(result = expr.stats.f.sf("x", 5.0, 10.0))
            .collect())["result"].to_list() == [rl.f.sf(0.5, 5.0, 10.0), None, None]

        # The streaming engine agrees with the in-memory one
        lf = pl.LazyFrame({"x": [i / 20 for i in range(200)]}) \
            .select(result = expr.stats.f.sf("x", 5.0, 10.0))
        assert lf.collect(engine="streaming")["result"].to_list() == \
               lf.collect(engine="in-memory")["result"].to_list()

#-----------------------------------------------------------------------------#
# ---- F.PPF(q, dfn, dfd, loc, scale)
#-----------------------------------------------------------------------------#
class TestFPPF:
    def test_01(self):
        qs     = np.array([0.5,  0.95, 0.05, 0.99, 0.5,  0.975, 0.5,  0.9,  0.1,  0.5,   0.5,   0.025, 0.5,  0.995, 0.5])
        dfns   = np.array([5.0,  1.0,  3.0,  10.0, 2.0,  4.0,   2.5,  7.7,  0.5,  20.0,  100.0, 2.0,   5.0,  15.0,  0.05])
        dfds   = np.array([2.0,  1.0,  2.0,  0.5,  3.0,  4.0,   0.75, 1.0,  0.5,  1.0,   100.0, 3.0,   5.0,  2.0,   0.05])
        locs   = np.array([0.0,  0.0,  0.0,  0.0,  1.0,  0.0,   0.0,  0.0,  0.0,  0.0,   0.0,   5.0,   0.5,  0.0,   1000.0])
        scales = np.array([1.0,  1.0,  1.0,  1.0,  2.0,  0.5,   1.0,  1.0,  3.0,  1.0,   1.0,   2.0,   1.7,  4.0,   100.0])
        outs = np.array([rl.f.ppf(q, dfn, dfd, loc, scale) for (q, dfn, dfd, loc, scale) in zip(qs, dfns, dfds, locs, scales)])
        refs = sc.f.ppf(qs, dfns, dfds, loc=locs, scale=scales)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))

    def test_02(self):
        rng    = np.random.RandomState(303)
        qs     = rng.uniform(0.00001, 0.99999, 1000)
        dfns   = rng.uniform(0.00001, 1000.0, 1000)
        dfds   = rng.uniform(0.00001, 1000.0, 1000)
        locs   = rng.uniform(-1000.0, 1000.0, 1000)
        scales = rng.uniform(0.00001, 1000.0, 1000)
        outs = np.array([rl.f.ppf(q, dfn, dfd, loc, scale) for (q, dfn, dfd, loc, scale) in zip(qs, dfns, dfds, locs, scales)])
        refs = sc.f.ppf(qs, dfns, dfds, loc=locs, scale=scales)
        assert np.all(outs - locs == pytest.approx(refs - locs, abs=abs_thresh, rel=rel_thresh))

    def test_03(self):
        qs     = np.array([1e-15, 1 - 1e-15, 1e-6, 0.99999,  0.5, 1e-6,  0.5,    0.5, 1e-4, 0.999999,    0.5,  0.5,    0.01, 1 - 1e-12, 0.5, 0.95,  0.0,  0.0,  1.0,          0.5,          0.5])
        dfns   = np.array([  5.0,       5.0, 10.0,    10.0,  0.5, 1e-3, 0.05,  100.0,  2.5,   1000.0, 2000.0, 1e-4,     0.5,       3.0, 7.0,  1.0,  5.0,  5.0,  5.0,          5.0,          5.0])
        dfds   = np.array([  2.0,       2.0,  3.0,     3.0,  0.5, 1e-3, 0.05,  100.0,  1.5,   1000.0, 2000.0, 1e-4,     0.5,       3.0, 7.0, 12.0, 10.0, 10.0, 10.0,         10.0,         10.0])
        locs   = np.array([  0.0,       0.0,  0.0,     0.0,  1e6,  1e6, -1e6, 1000.0,  0.0,      0.0,    0.0,  0.0, -1000.0,       0.0, 0.0,  0.0,  0.0,  0.0,  0.0,          0.0,          4.0])
        scales = np.array([  1.0,       1.0,  1.0,     1.0, 1e-6, 1e-6,  1e6,  100.0,  1.0,      1.0,    1.0,  1.0,   100.0,       1.0, 1.0,  1.0,  1.0,  1.0,  1.0, float('inf'), float('inf')])
        outs = np.array([rl.f.ppf(q, dfn, dfd, loc, scale) for (q, dfn, dfd, loc, scale) in zip(qs, dfns, dfds, locs, scales)])
        with np.errstate(over="ignore", invalid="ignore"):
            refs = sc.f.ppf(qs, dfns, dfds, loc=locs, scale=scales)
        assert np.all(outs - locs == pytest.approx(refs - locs, abs=abs_thresh, rel=rel_thresh))

    def test_04(self):
        for q in [-0.1, -1.0, 1.1, 2.0, float('inf'), float('-inf'), float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.f.ppf(q, 5.0, 10.0, 0.0, 1.0)

    def test_05(self):
        for dfn in [0.0, -1.0, -5.0, float('inf'), float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.f.ppf(0.5, dfn, 10.0, 0.0, 1.0)

    def test_06(self):
        for dfd in [0.0, -1.0, -5.0, float('inf'), float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.f.ppf(0.5, 5.0, dfd, 0.0, 1.0)

    def test_07(self):
        for loc in [float('inf'), float('-inf'), float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.f.ppf(0.5, 5.0, 10.0, loc, 1.0)

    def test_08(self):
        for scale in [0.0, -1.0, -0.5, float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.f.ppf(0.5, 5.0, 10.0, 0.0, scale)

    def test_09(self):
        # Multiple Polars Series
        assert rl.f.ppf(pl.Series([0.1, 0.9]), 5.0, 10.0).to_list() == [
            rl.f.ppf(0.1, 5.0, 10.0), rl.f.ppf(0.9, 5.0, 10.0)
        ]
        assert rl.f.ppf(0.5, pl.Series([1.0, 5.0]), 10.0).to_list() == [
            rl.f.ppf(0.5, 1.0, 10.0), rl.f.ppf(0.5, 5.0, 10.0)
        ]
        assert rl.f.ppf(0.5, 5.0, pl.Series([1.0, 20.0])).to_list() == [
            rl.f.ppf(0.5, 5.0, 1.0), rl.f.ppf(0.5, 5.0, 20.0)
        ]
        assert rl.f.ppf(pl.Series([0.1, 0.9]), pl.Series([1.0, 5.0]), pl.Series([2.0, 10.0]),
                        pl.Series([0.0, -1.0]), pl.Series([1.0, 2.0])).to_list() == [
            rl.f.ppf(0.1, 1.0, 2.0, 0.0, 1.0), rl.f.ppf(0.9, 5.0, 10.0, -1.0, 2.0)
        ]

        # A length-1 Series broadcasts like a scalar
        assert rl.f.ppf(pl.Series([0.1, 0.9]), pl.Series([5.0]), 10.0).to_list() == [
            rl.f.ppf(0.1, 5.0, 10.0), rl.f.ppf(0.9, 5.0, 10.0)
        ]

        # The result is Float64 and named after the first Series argument
        assert rl.f.ppf(pl.Series("q", [0.1, 0.9]), 5.0, 10.0).name == "q"
        assert rl.f.ppf(0.5, pl.Series("dfn", [1.0, 5.0]), 10.0).name == "dfn"
        assert rl.f.ppf(pl.Series([0.1, 0.9]), 5.0, 10.0).dtype == pl.Float64

        # `ppf` inverts `cdf` across a Series
        s = pl.Series([0.25, 1.0, 4.0])
        assert rl.f.ppf(rl.f.cdf(s, 4.0, 6.0), 4.0, 6.0).to_list() == pytest.approx(
            s.to_list(), abs=abs_thresh, rel=rel_thresh)

        # The boundaries of [0; 1] are values: q = 0 is `loc`, q = 1 is +inf
        assert rl.f.ppf(pl.Series([0.0]), 5.0, 10.0, 3.0).to_list() == [3.0]
        assert rl.f.ppf(pl.Series([1.0]), 5.0, 10.0, 3.0, 2.0).to_list() == [float('inf')]

        # Input Violations
        assert rl.f.ppf(pl.Series([0.5, None]), 5.0, 10.0).to_list()[1] is None
        assert rl.f.ppf(0.5, pl.Series([5.0, None]), 10.0).to_list()[1] is None
        assert rl.f.ppf(0.5, 5.0, pl.Series([10.0, None])).to_list()[1] is None
        assert rl.f.ppf(0.5, 5.0, 10.0, pl.Series([0.0, None])).to_list()[1] is None
        assert rl.f.ppf(0.5, 5.0, 10.0, 0.0, pl.Series([1.0, None])).to_list()[1] is None
        assert all(x is None for x in rl.f.ppf(pl.Series([None, None]), 5.0, 10.0).to_list())
        assert rl.f.ppf(pl.Series([0.5, 1.1]), 5.0, 10.0).to_list()[1] is None               # q outside [0; 1]
        assert rl.f.ppf(pl.Series([0.5, -0.1]), 5.0, 10.0).to_list()[1] is None              # q outside [0; 1]
        assert rl.f.ppf(pl.Series([0.5, float("nan")]), 5.0, 10.0).to_list()[1] is None      # q not a number
        assert rl.f.ppf(0.5, pl.Series([5.0, 0.0]), 10.0).to_list()[1] is None               # dfn <= 0
        assert rl.f.ppf(0.5, pl.Series([5.0, float("inf")]), 10.0).to_list()[1] is None      # dfn not finite
        assert rl.f.ppf(0.5, 5.0, pl.Series([10.0, 0.0])).to_list()[1] is None               # dfd <= 0
        assert rl.f.ppf(0.5, 5.0, 10.0, pl.Series([0.0, float("inf")])).to_list()[1] is None # loc not finite
        assert rl.f.ppf(0.5, 5.0, 10.0, 0.0, pl.Series([1.0, 0.0])).to_list()[1] is None     # scale <= 0

        # `scale = +inf` is a value, not a violation: every interior quantile is +inf
        assert np.isinf(rl.f.ppf(0.5, 5.0, 10.0, 0.0, pl.Series([float("inf")])).to_list()[0])

        # The scalar path stays strict where the Series path nulls
        with pytest.raises(Exception):
            rl.f.ppf(1.1, 5.0, 10.0)

        # Length of inputs mismatch
        with pytest.raises(ValueError, match="lengths don't match"):
            rl.f.ppf(pl.Series([0.1, 0.5, 0.9]), pl.Series([1.0, 5.0]), 10.0)

    def test_10(self):
        data = {"q": [0.1, 0.9], "dfn": [1.0, 5.0], "dfd": [2.0, 10.0], "loc": [0.0, -1.0], "scale": [1.0, 2.0]}
        want = [rl.f.ppf(0.1, 1.0, 2.0, 0.0, 1.0), rl.f.ppf(0.9, 5.0, 10.0, -1.0, 2.0)]

        # Polars DataFrame
        out = pl.DataFrame(data).with_columns(
            result = expr.stats.f.ppf("q", "dfn", "dfd", "loc", "scale"))
        assert out.columns == ["q", "dfn", "dfd", "loc", "scale", "result"]
        assert out["result"].dtype == pl.Float64
        assert out["result"].to_list() == want

        # Polars LazyFrame
        assert (pl.LazyFrame(data)
            .select(result = expr.stats.f.ppf(pl.col("q"), pl.col("dfn"), pl.col("dfd"), pl.col("loc"), pl.col("scale")))
            .collect())["result"].to_list() == want

        # The support boundaries survive the plugin boundary as values, not nulls
        out = (pl.LazyFrame({"q": [0.5, 1.0, 0.0, 1.1, None]})
            .select(result = expr.stats.f.ppf("q", 5.0, 10.0))
            .collect())["result"].to_list()
        assert out[0] == rl.f.ppf(0.5, 5.0, 10.0)
        assert out[1] == float('inf')
        assert out[2] == 0.0
        assert out[3] is None
        assert out[4] is None

        # `ppf` inverts `cdf` inside a single query
        out = (pl.LazyFrame({"x": [i / 10 for i in range(1, 40)]})
            .select(x = pl.col("x"), c = expr.stats.f.cdf("x", 4.0, 6.0))
            .select(x = pl.col("x"), back = expr.stats.f.ppf("c", 4.0, 6.0))
            .collect())
        assert out["back"].to_list() == pytest.approx(
            out["x"].to_list(), abs=abs_thresh, rel=rel_thresh)

        # `loc` shifts the quantile, row by row
        assert (pl.LazyFrame({"loc": [0.0, 10.0]})
            .select(result = expr.stats.f.ppf(0.5, 4.0, 6.0, "loc"))
            .collect())["result"].to_list() == [rl.f.ppf(0.5, 4.0, 6.0), rl.f.ppf(0.5, 4.0, 6.0, 10.0)]

        # The streaming engine agrees with the in-memory one
        lf = pl.LazyFrame({"q": [i / 100 for i in range(1, 100)]}) \
            .select(result = expr.stats.f.ppf("q", 4.0, 6.0))
        assert lf.collect(engine="streaming")["result"].to_list() == \
               lf.collect(engine="in-memory")["result"].to_list()

#-----------------------------------------------------------------------------#
# ---- F.ISF(q, dfn, dfd, loc, scale)
#-----------------------------------------------------------------------------#
class TestFISF:
    def test_01(self):
        qs     = np.array([0.5,  0.05, 0.95, 0.01, 0.5,  0.025, 0.5,  0.1,  0.9,  0.5,   0.5,   0.975, 0.5,  0.005, 0.5])
        dfns   = np.array([5.0,  1.0,  3.0,  10.0, 2.0,  4.0,   2.5,  7.7,  0.5,  20.0,  100.0, 2.0,   5.0,  15.0,  0.05])
        dfds   = np.array([2.0,  1.0,  2.0,  0.5,  3.0,  4.0,   0.75, 1.0,  0.5,  1.0,   100.0, 3.0,   5.0,  2.0,   0.05])
        locs   = np.array([0.0,  0.0,  0.0,  0.0,  1.0,  0.0,   0.0,  0.0,  0.0,  0.0,   0.0,   5.0,   0.5,  0.0,   1000.0])
        scales = np.array([1.0,  1.0,  1.0,  1.0,  2.0,  0.5,   1.0,  1.0,  3.0,  1.0,   1.0,   2.0,   1.7,  4.0,   100.0])
        outs = np.array([rl.f.isf(q, dfn, dfd, loc, scale) for (q, dfn, dfd, loc, scale) in zip(qs, dfns, dfds, locs, scales)])
        refs = sc.f.isf(qs, dfns, dfds, loc=locs, scale=scales)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))

    def test_02(self):
        rng    = np.random.RandomState(404)
        qs     = rng.uniform(0.00001, 0.99999, 1000)
        dfns   = rng.uniform(0.00001, 1000.0, 1000)
        dfds   = rng.uniform(0.00001, 1000.0, 1000)
        locs   = rng.uniform(-1000.0, 1000.0, 1000)
        scales = rng.uniform(0.00001, 1000.0, 1000)
        outs = np.array([rl.f.isf(q, dfn, dfd, loc, scale) for (q, dfn, dfd, loc, scale) in zip(qs, dfns, dfds, locs, scales)])
        refs = sc.f.isf(qs, dfns, dfds, loc=locs, scale=scales)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))

    def test_03(self):
        qs     = np.array([1e-15, 1 - 1e-15, 1e-6, 0.99999, 0.5,   1e-6,  0.5,   0.5,    1e-4, 1e-12,  0.5,    0.5,    0.99,    1e-13, 1.0,  1.0,  0.0,          0.5,          1.0])
        dfns   = np.array([5.0,   5.0,       10.0, 10.0,    0.5,   1e-3,  0.05,  100.0,  2.5,  1000.0, 2000.0, 1e-4,   0.5,     3.0,   5.0,  5.0,  5.0,          5.0,          5.0])
        dfds   = np.array([2.0,   2.0,       3.0,  3.0,     0.5,   1e-3,  0.05,  100.0,  1.5,  1000.0, 2000.0, 1e-4,   0.5,     3.0,  10.0, 10.0, 10.0,         10.0,         10.0])
        locs   = np.array([0.0,   0.0,       0.0,  0.0,     1e6,   1e6,  -1e6,   1000.0, 0.0,  0.0,    0.0,    0.0,    -1000.0, 0.0,   0.0,  7.0,  0.0,          4.0,          4.0])
        scales = np.array([1.0,   1.0,       1.0,  1.0,     1e-6,  1e-6,  1e6,   100.0,  1.0,  1.0,    1.0,    1.0,    100.0,   1.0,   1.0,  1.0,  1.0, float('inf'), float('inf')])
        outs = np.array([rl.f.isf(q, dfn, dfd, loc, scale) for (q, dfn, dfd, loc, scale) in zip(qs, dfns, dfds, locs, scales)])
        with np.errstate(over="ignore", invalid="ignore"):
            refs = sc.f.isf(qs, dfns, dfds, loc=locs, scale=scales)
        deep = [0, 2, 5, 9, 13]
        # SciPy forms `loc + scale·y` unconditionally, so a boundary quantile under an
        # infinite scale is `inf·0` and comes back NaN. `isf(1) = loc` is what the finite-scale
        # row two places up already returns, and it is the mirror of `ppf(0) = loc`, so the
        # row is pinned instead of compared.
        degenerate = [18]
        keep = np.setdiff1d(np.arange(len(qs)), deep + degenerate)
        assert np.all(outs[keep] - locs[keep] == pytest.approx(refs[keep] - locs[keep], abs=abs_thresh, rel=rel_thresh))
        assert outs[0]  == pytest.approx(999999999999999.22,  abs=abs_thresh, rel=rel_thresh)
        assert outs[2]  == pytest.approx(13001.991502441112,  abs=abs_thresh, rel=rel_thresh)
        assert outs[5]  == float('inf')
        assert outs[9]  == pytest.approx(1.5633779626849313,  abs=abs_thresh, rel=rel_thresh)
        assert outs[13] == pytest.approx(660540173.28514461,  abs=abs_thresh, rel=rel_thresh)
        assert outs[18] == 4.0                       # = locs[18]; SciPy gives NaN from inf·0
        assert rl.f.isf(1e-12, 5.0, 5.0) == pytest.approx(124163.66879164990, abs=abs_thresh, rel=rel_thresh)

    def test_04(self):
        for q in [-0.1, -1.0, 1.1, 2.0, float('inf'), float('-inf'), float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.f.isf(q, 5.0, 10.0, 0.0, 1.0)

    def test_05(self):
        for dfn in [0.0, -1.0, -5.0, float('inf'), float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.f.isf(0.5, dfn, 10.0, 0.0, 1.0)

    def test_06(self):
        for dfd in [0.0, -1.0, -5.0, float('inf'), float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.f.isf(0.5, 5.0, dfd, 0.0, 1.0)

    def test_07(self):
        for loc in [float('inf'), float('-inf'), float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.f.isf(0.5, 5.0, 10.0, loc, 1.0)

    def test_08(self):
        for scale in [0.0, -1.0, -0.5, float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.f.isf(0.5, 5.0, 10.0, 0.0, scale)

    def test_09(self):
        # Multiple Polars Series
        assert rl.f.isf(pl.Series([0.1, 0.9]), 5.0, 10.0).to_list() == [
            rl.f.isf(0.1, 5.0, 10.0), rl.f.isf(0.9, 5.0, 10.0)
        ]
        assert rl.f.isf(0.5, pl.Series([1.0, 5.0]), 10.0).to_list() == [
            rl.f.isf(0.5, 1.0, 10.0), rl.f.isf(0.5, 5.0, 10.0)
        ]
        assert rl.f.isf(0.5, 5.0, pl.Series([1.0, 20.0])).to_list() == [
            rl.f.isf(0.5, 5.0, 1.0), rl.f.isf(0.5, 5.0, 20.0)
        ]

        # A length-1 Series broadcasts like a scalar
        assert rl.f.isf(pl.Series([0.1, 0.9]), pl.Series([5.0]), 10.0).to_list() == [
            rl.f.isf(0.1, 5.0, 10.0), rl.f.isf(0.9, 5.0, 10.0)
        ]

        # The result is Float64 and named after the first Series argument
        assert rl.f.isf(pl.Series("q", [0.1, 0.9]), 5.0, 10.0).name == "q"
        assert rl.f.isf(0.5, pl.Series("dfn", [1.0, 5.0]), 10.0).name == "dfn"
        assert rl.f.isf(pl.Series([0.1, 0.9]), 5.0, 10.0).dtype == pl.Float64

        # `isf` inverts `sf` across a Series, and mirrors `ppf(1 - q)`
        s = pl.Series([0.25, 1.0, 4.0])
        assert rl.f.isf(rl.f.sf(s, 4.0, 6.0), 4.0, 6.0).to_list() == pytest.approx(
            s.to_list(), abs=abs_thresh, rel=rel_thresh)
        assert rl.f.isf(pl.Series([0.1, 0.9]), 4.0, 6.0).to_list() == pytest.approx(
            [rl.f.ppf(0.9, 4.0, 6.0), rl.f.ppf(0.1, 4.0, 6.0)],
            abs=abs_thresh, rel=rel_thresh)

        # The boundaries of [0; 1] are values: q = 1 is `loc`, q = 0 is +inf
        assert rl.f.isf(pl.Series([1.0]), 5.0, 10.0, 3.0).to_list() == [3.0]
        assert rl.f.isf(pl.Series([0.0]), 5.0, 10.0, 3.0, 2.0).to_list() == [float('inf')]

        # Input Violations
        assert rl.f.isf(pl.Series([0.5, None]), 5.0, 10.0).to_list()[1] is None
        assert rl.f.isf(0.5, pl.Series([5.0, None]), 10.0).to_list()[1] is None
        assert rl.f.isf(0.5, 5.0, pl.Series([10.0, None])).to_list()[1] is None
        assert rl.f.isf(0.5, 5.0, 10.0, pl.Series([0.0, None])).to_list()[1] is None
        assert rl.f.isf(0.5, 5.0, 10.0, 0.0, pl.Series([1.0, None])).to_list()[1] is None
        assert all(x is None for x in rl.f.isf(pl.Series([None, None]), 5.0, 10.0).to_list())
        assert rl.f.isf(pl.Series([0.5, 1.1]), 5.0, 10.0).to_list()[1] is None               # q outside [0; 1]
        assert rl.f.isf(pl.Series([0.5, -0.1]), 5.0, 10.0).to_list()[1] is None              # q outside [0; 1]
        assert rl.f.isf(pl.Series([0.5, float("nan")]), 5.0, 10.0).to_list()[1] is None      # q not a number
        assert rl.f.isf(0.5, pl.Series([5.0, 0.0]), 10.0).to_list()[1] is None               # dfn <= 0
        assert rl.f.isf(0.5, 5.0, pl.Series([10.0, 0.0])).to_list()[1] is None               # dfd <= 0
        assert rl.f.isf(0.5, 5.0, 10.0, pl.Series([0.0, float("inf")])).to_list()[1] is None # loc not finite
        assert rl.f.isf(0.5, 5.0, 10.0, 0.0, pl.Series([1.0, 0.0])).to_list()[1] is None     # scale <= 0

        # `scale = +inf` is a value, not a violation: every interior quantile is +inf
        assert np.isinf(rl.f.isf(0.5, 5.0, 10.0, 0.0, pl.Series([float("inf")])).to_list()[0])

        # The scalar path stays strict where the Series path nulls
        with pytest.raises(Exception):
            rl.f.isf(1.1, 5.0, 10.0)

        # Length of inputs mismatch
        with pytest.raises(ValueError, match="lengths don't match"):
            rl.f.isf(pl.Series([0.1, 0.5, 0.9]), pl.Series([1.0, 5.0]), 10.0)

    def test_10(self):
        data = {"q": [0.1, 0.9], "dfn": [1.0, 5.0], "dfd": [2.0, 10.0], "loc": [0.0, -1.0], "scale": [1.0, 2.0]}
        want = [rl.f.isf(0.1, 1.0, 2.0, 0.0, 1.0), rl.f.isf(0.9, 5.0, 10.0, -1.0, 2.0)]

        # Polars DataFrame
        out = pl.DataFrame(data).with_columns(
            result = expr.stats.f.isf("q", "dfn", "dfd", "loc", "scale"))
        assert out.columns == ["q", "dfn", "dfd", "loc", "scale", "result"]
        assert out["result"].dtype == pl.Float64
        assert out["result"].to_list() == want

        # Polars LazyFrame
        assert (pl.LazyFrame(data)
            .select(result = expr.stats.f.isf(pl.col("q"), pl.col("dfn"), pl.col("dfd"), pl.col("loc"), pl.col("scale")))
            .collect())["result"].to_list() == want

        # The support boundaries survive the plugin boundary as values, not nulls
        out = (pl.LazyFrame({"q": [0.5, 0.0, 1.0, -0.1, None]})
            .select(result = expr.stats.f.isf("q", 5.0, 10.0))
            .collect())["result"].to_list()
        assert out[0] == rl.f.isf(0.5, 5.0, 10.0)
        assert out[1] == float('inf')
        assert out[2] == 0.0
        assert out[3] is None
        assert out[4] is None

        # `isf` inverts `sf` inside a single query, deep into the upper tail
        out = (pl.LazyFrame({"x": [i / 10 for i in range(1, 40)]})
            .select(x = pl.col("x"), s = expr.stats.f.sf("x", 4.0, 6.0))
            .select(x = pl.col("x"), back = expr.stats.f.isf("s", 4.0, 6.0))
            .collect())
        assert out["back"].to_list() == pytest.approx(
            out["x"].to_list(), abs=abs_thresh, rel=rel_thresh)

        # The streaming engine agrees with the in-memory one
        lf = pl.LazyFrame({"q": [i / 100 for i in range(1, 100)]}) \
            .select(result = expr.stats.f.isf("q", 4.0, 6.0))
        assert lf.collect(engine="streaming")["result"].to_list() == \
               lf.collect(engine="in-memory")["result"].to_list()

#-----------------------------------------------------------------------------#
# ---- F.MEDIAN(dfn, dfd, loc, scale)
#-----------------------------------------------------------------------------#
class TestFMedian:
    def test_01(self):
        dfns   = np.array([0.5,  1.0, 1.5,  2.0,  2.5,   5.0,    10.0, 30.0, 100.0])
        dfds   = np.array([0.5,  1.0, 3.0,  2.0,  0.75,  1.0,     2.0, 30.0,   0.5])
        locs   = np.array([0.0,  1.0, 0.0,  5.0, -10.0, 1000.0,   0.0,  0.0,   3.7])
        scales = np.array([1.0,  1.0, 2.0,  0.5,   1.0,   10.0,  1e-6,  1e6,   2.1])
        outs = np.array([rl.f.median(dfn, dfd, loc, scale) for (dfn, dfd, loc, scale) in zip(dfns, dfds, locs, scales)])
        refs = sc.f.median(dfns, dfds, locs, scales)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))

    def test_02(self):
        rng    = np.random.RandomState(505)
        dfns   = rng.uniform(0.00001, 1000.0, 1000)
        dfds   = rng.uniform(0.00001, 1000.0, 1000)
        locs   = rng.uniform(-1000.0, 1000.0, 1000)
        scales = rng.uniform(0.00001, 1000.0, 1000)
        outs = np.array([rl.f.median(dfn, dfd, loc, scale) for (dfn, dfd, loc, scale) in zip(dfns, dfds, locs, scales)])
        refs = sc.f.median(dfns, dfds, locs, scales)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))

    def test_03(self):
        dfns   = np.array([5.0,   5.0,  0.5,  100.0, 2.0,     3.0,     1e3, 1e6, 1e-3, 1e-6, 5.0,  5.0, 4.0,          5.0])
        dfds   = np.array([2.0,   2.0,  0.5,    1.0, 2.0,     3.0,     1e3, 1e6, 1e-3, 1e-6, 1.0, 0.01, 6.0,         10.0])
        locs   = np.array([1e10, -1e10, 0.0,    0.0, 1e-300, -1e-300,   10,  10,   10,   10, 0.0,  0.0, 1.0,          0.0])
        scales = np.array([1.0,   1.0,  1e-10, 1e10, 1.0,     1.0,       2,   2,    2,    2, 1.0,  1.0, 2.0, float('inf')])
        outs = np.array([rl.f.median(dfn, dfd, loc, scale) for (dfn, dfd, loc, scale) in zip(dfns, dfds, locs, scales)])
        with np.errstate(over="ignore", invalid="ignore"):
            refs = sc.f.median(dfns, dfds, locs, scales)
        keep = np.setdiff1d(np.arange(len(dfns)), [9])
        assert np.all(outs[keep] - locs[keep] == pytest.approx(refs[keep] - locs[keep], abs=abs_thresh, rel=rel_thresh))
        assert outs[9] == 12.0

    def test_04(self):
        for dfn in [0.0, -1.0, -5.0, float('inf'), float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.f.median(dfn, 10.0, 0.0, 1.0)

    def test_05(self):
        for dfd in [0.0, -1.0, -5.0, float('inf'), float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.f.median(5.0, dfd, 0.0, 1.0)

    def test_06(self):
        for loc in [float('inf'), float('-inf'), float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.f.median(5.0, 10.0, loc, 1.0)

    def test_07(self):
        for scale in [0.0, -1.0, -0.5, float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.f.median(5.0, 10.0, 0.0, scale)

    def test_08(self):
        # Multiple Polars Series
        assert rl.f.median(pl.Series([1.0, 5.0]), 10.0).to_list() == [
            rl.f.median(1.0, 10.0), rl.f.median(5.0, 10.0)
        ]
        assert rl.f.median(pl.Series([1.0, 5.0]), pl.Series([2.0, 10.0]),
                           pl.Series([0.0, -1.0]), pl.Series([1.0, 2.0])).to_list() == [
            rl.f.median(1.0, 2.0, 0.0, 1.0), rl.f.median(5.0, 10.0, -1.0, 2.0)
        ]

        # A length-1 Series broadcasts like a scalar
        assert rl.f.median(pl.Series([1.0, 5.0]), pl.Series([10.0])).to_list() == [
            rl.f.median(1.0, 10.0), rl.f.median(5.0, 10.0)
        ]

        # The result is Float64 and named after the first Series argument
        assert rl.f.median(pl.Series("dfn", [1.0, 5.0]), 10.0).name == "dfn"
        assert rl.f.median(5.0, pl.Series("dfd", [1.0, 10.0])).name == "dfd"
        assert rl.f.median(pl.Series([1.0, 5.0]), 10.0).dtype == pl.Float64

        # The median is `ppf(0.5)` row by row
        s = pl.Series([1.0, 5.0, 20.0])
        assert rl.f.median(s, 10.0).to_list() == rl.f.ppf(0.5, s, 10.0).to_list()

        # Input Violations
        assert rl.f.median(pl.Series([5.0, None]), 10.0).to_list()[1] is None
        assert rl.f.median(5.0, pl.Series([10.0, None])).to_list()[1] is None
        assert rl.f.median(5.0, 10.0, pl.Series([0.0, None])).to_list()[1] is None
        assert rl.f.median(5.0, 10.0, 0.0, pl.Series([1.0, None])).to_list()[1] is None
        assert rl.f.median(pl.Series([5.0, 0.0]), 10.0).to_list()[1] is None               # dfn <= 0
        assert rl.f.median(pl.Series([5.0, float("inf")]), 10.0).to_list()[1] is None      # dfn not finite
        assert rl.f.median(5.0, pl.Series([10.0, -1.0])).to_list()[1] is None              # dfd <= 0
        assert rl.f.median(5.0, 10.0, pl.Series([0.0, float("inf")])).to_list()[1] is None # loc not finite
        assert rl.f.median(5.0, 10.0, 0.0, pl.Series([1.0, 0.0])).to_list()[1] is None     # scale <= 0

        # The scalar path stays strict where the Series path nulls
        with pytest.raises(Exception):
            rl.f.median(0.0, 10.0)

        # Length of inputs mismatch
        with pytest.raises(ValueError, match="lengths don't match"):
            rl.f.median(pl.Series([1.0, 2.0, 5.0]), pl.Series([1.0, 5.0]))

    def test_09(self):
        data = {"dfn": [1.0, 5.0], "dfd": [2.0, 10.0], "loc": [0.0, -1.0], "scale": [1.0, 2.0]}
        want = [rl.f.median(1.0, 2.0, 0.0, 1.0), rl.f.median(5.0, 10.0, -1.0, 2.0)]

        out = pl.DataFrame(data).with_columns(
            result = expr.stats.f.median("dfn", "dfd", "loc", "scale"))
        assert out.columns == ["dfn", "dfd", "loc", "scale", "result"]
        assert out["result"].dtype == pl.Float64
        assert out["result"].to_list() == want

        assert (pl.LazyFrame(data)
            .select(result = expr.stats.f.median(pl.col("dfn"), pl.col("dfd"), pl.col("loc"), pl.col("scale")))
            .collect())["result"].to_list() == want

        # A bad row nulls that row rather than aborting the query
        assert (pl.LazyFrame({"dfn": [5.0, 0.0, None]})
            .select(result = expr.stats.f.median("dfn", 10.0))
            .collect())["result"].to_list() == [rl.f.median(5.0, 10.0), None, None]

        # The streaming engine agrees with the in-memory one
        lf = pl.LazyFrame({"dfn": [i / 10 for i in range(1, 200)]}) \
            .select(result = expr.stats.f.median("dfn", 10.0))
        assert lf.collect(engine="streaming")["result"].to_list() == \
               lf.collect(engine="in-memory")["result"].to_list()

#-----------------------------------------------------------------------------#
# ---- F.MEAN(dfn, dfd, loc, scale)
#-----------------------------------------------------------------------------#
class TestFMean:
    def test_01(self):
        # Only dfd > 2 is compared against SciPy; the divergent region is pinned
        # directly against +inf in test_03, so the suite does not depend on SciPy's
        # fill-value convention for a moment that does not exist.
        dfns   = np.array([0.5,  1.0, 1.5,  2.0,  2.5,   5.0,    10.0, 30.0, 100.0])
        dfds   = np.array([2.5,  4.0, 3.0,  2.5,  6.75,  10.0,    2.5, 30.0,   9.5])
        locs   = np.array([0.0,  1.0, 0.0,  5.0, -10.0, 1000.0,   0.0,  0.0,   3.7])
        scales = np.array([1.0,  1.0, 2.0,  0.5,   1.0,   10.0,  1e-6,  1e6,   2.1])
        outs = np.array([rl.f.mean(dfn, dfd, loc, scale) for (dfn, dfd, loc, scale) in zip(dfns, dfds, locs, scales)])
        refs = sc.f.mean(dfns, dfds, locs, scales)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))

    def test_02(self):
        rng    = np.random.RandomState(606)
        dfns   = rng.uniform(0.00001, 1000.0, 1000)
        dfds   = rng.uniform(2.00001,  1000.0, 1000)   # dfd > 2, so the mean is finite
        locs   = rng.uniform(-1000.0, 1000.0, 1000)
        scales = rng.uniform(0.00001, 1000.0, 1000)
        outs = np.array([rl.f.mean(dfn, dfd, loc, scale) for (dfn, dfd, loc, scale) in zip(dfns, dfds, locs, scales)])
        refs = sc.f.mean(dfns, dfds, locs, scales)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))

    def test_03(self):
        dfns   = np.array([5.0,   5.0,  1e-6,  1e6,   1e-6, 1e6,  1e300,   1.0,  5.0, 5.0,  5.0,   5.0,        5.0,          5.0])
        dfds   = np.array([2.5,   2.5,  1e6,   2.5,   6.0,  1e6,  5.0,   1e300, 1e12, 1.5, 1e-6,  1e-6, 2.0 + 1e-9,         10.0])
        locs   = np.array([1e10, -1e10, 0.0,   0.0,   10.0, 10.0, 0.0,     0.0,  0.0, 0.0,  0.0, 100.0,        0.0,          0.0])
        scales = np.array([1.0,   1.0,  1e10,  1e-10, 2.0,  2.0,  1.0,     1.0,  1.0, 1.0,  1.0,   3.0,        1.0, float('inf')])
        outs = np.array([rl.f.mean(dfn, dfd, loc, scale) for (dfn, dfd, loc, scale) in zip(dfns, dfds, locs, scales)])
        # SciPy computes the variance, skew and kurtosis eagerly, and those overflow at
        # these shapes even though the moment under test does not
        with np.errstate(over="ignore", invalid="ignore"):
            refs = sc.f.mean(dfns, dfds, locs, scales)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))

    def test_04(self):
        for dfn in [0.0, -1.0, -5.0, float('inf'), float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.f.mean(dfn, 10.0, 0.0, 1.0)

    def test_05(self):
        for dfd in [0.0, -1.0, -5.0, float('inf'), float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.f.mean(5.0, dfd, 0.0, 1.0)

    def test_06(self):
        for loc in [float('inf'), float('-inf'), float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.f.mean(5.0, 10.0, loc, 1.0)

    def test_07(self):
        for scale in [0.0, -1.0, -0.5, float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.f.mean(5.0, 10.0, 0.0, scale)

    def test_08(self):
        # Multiple Polars Series
        assert rl.f.mean(pl.Series([1.0, 5.0]), 10.0).to_list() == [
            rl.f.mean(1.0, 10.0), rl.f.mean(5.0, 10.0)
        ]
        assert rl.f.mean(pl.Series([1.0, 5.0]), pl.Series([3.0, 10.0]),
                         pl.Series([0.0, -1.0]), pl.Series([1.0, 2.0])).to_list() == [
            rl.f.mean(1.0, 3.0, 0.0, 1.0), rl.f.mean(5.0, 10.0, -1.0, 2.0)
        ]

        # A length-1 Series broadcasts like a scalar
        assert rl.f.mean(pl.Series([1.0, 5.0]), pl.Series([10.0])).to_list() == [
            rl.f.mean(1.0, 10.0), rl.f.mean(5.0, 10.0)
        ]

        # The result is Float64 and named after the first Series argument
        assert rl.f.mean(pl.Series("dfn", [1.0, 5.0]), 10.0).name == "dfn"
        assert rl.f.mean(5.0, pl.Series("dfd", [3.0, 10.0])).name == "dfd"
        assert rl.f.mean(pl.Series([1.0, 5.0]), 10.0).dtype == pl.Float64

        # A divergent mean is a value, not a violation
        assert rl.f.mean(5.0, pl.Series([10.0, 2.0, 1.0])).to_list() == [
            rl.f.mean(5.0, 10.0), float('inf'), float('inf')
        ]

        # Input Violations
        assert rl.f.mean(pl.Series([5.0, None]), 10.0).to_list()[1] is None
        assert rl.f.mean(5.0, pl.Series([10.0, None])).to_list()[1] is None
        assert rl.f.mean(5.0, 10.0, pl.Series([0.0, None])).to_list()[1] is None
        assert rl.f.mean(5.0, 10.0, 0.0, pl.Series([1.0, None])).to_list()[1] is None
        assert rl.f.mean(pl.Series([5.0, 0.0]), 10.0).to_list()[1] is None               # dfn <= 0
        assert rl.f.mean(pl.Series([5.0, float("inf")]), 10.0).to_list()[1] is None      # dfn not finite
        assert rl.f.mean(5.0, pl.Series([10.0, 0.0])).to_list()[1] is None               # dfd <= 0
        assert rl.f.mean(5.0, 10.0, pl.Series([0.0, float("inf")])).to_list()[1] is None # loc not finite
        assert rl.f.mean(5.0, 10.0, 0.0, pl.Series([1.0, 0.0])).to_list()[1] is None     # scale <= 0

        # The scalar path stays strict where the Series path nulls
        with pytest.raises(Exception):
            rl.f.mean(0.0, 10.0)

        # Length of inputs mismatch
        with pytest.raises(ValueError, match="lengths don't match"):
            rl.f.mean(pl.Series([1.0, 2.0, 5.0]), pl.Series([3.0, 5.0]))

    def test_09(self):
        data = {"dfn": [1.0, 5.0], "dfd": [3.0, 10.0], "loc": [0.0, -1.0], "scale": [1.0, 2.0]}
        want = [rl.f.mean(1.0, 3.0, 0.0, 1.0), rl.f.mean(5.0, 10.0, -1.0, 2.0)]

        out = pl.DataFrame(data).with_columns(
            result = expr.stats.f.mean("dfn", "dfd", "loc", "scale"))
        assert out.columns == ["dfn", "dfd", "loc", "scale", "result"]
        assert out["result"].dtype == pl.Float64
        assert out["result"].to_list() == want

        assert (pl.LazyFrame(data)
            .select(result = expr.stats.f.mean(pl.col("dfn"), pl.col("dfd"), pl.col("loc"), pl.col("scale")))
            .collect())["result"].to_list() == want

        # The divergent region crosses the plugin boundary as +inf, not as a null
        assert (pl.LazyFrame({"dfd": [10.0, 2.0, 0.5, 0.0, None]})
            .select(result = expr.stats.f.mean(5.0, "dfd"))
            .collect())["result"].to_list() == [rl.f.mean(5.0, 10.0), float('inf'), float('inf'), None, None]

        # The streaming engine agrees with the in-memory one
        lf = pl.LazyFrame({"dfd": [i / 10 for i in range(1, 200)]}) \
            .select(result = expr.stats.f.mean(5.0, "dfd"))
        assert lf.collect(engine="streaming")["result"].to_list() == \
               lf.collect(engine="in-memory")["result"].to_list()

#-----------------------------------------------------------------------------#
# ---- F.VAR(dfn, dfd, loc, scale)
#-----------------------------------------------------------------------------#
class TestFVar:
    def test_01(self):
        # Only dfd > 4 is compared against SciPy; see the note on TestFMean.test_01
        dfns   = np.array([0.5,  1.0, 1.5,  2.0,  2.5,   5.0,    10.0, 30.0, 100.0])
        dfds   = np.array([4.5,  6.0, 5.0,  4.5,  6.75,  10.0,    9.0, 30.0,   9.5])
        locs   = np.array([0.0,  1.0, 0.0,  5.0, -10.0, 1000.0,   0.0,  0.0,   3.7])
        scales = np.array([1.0,  1.0, 2.0,  0.5,   1.0,   10.0,  1e-6,  1e6,   2.1])
        outs = np.array([rl.f.var(dfn, dfd, loc, scale) for (dfn, dfd, loc, scale) in zip(dfns, dfds, locs, scales)])
        refs = sc.f.var(dfns, dfds, locs, scales)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))

    def test_02(self):
        rng    = np.random.RandomState(707)
        dfns   = rng.uniform(0.00001, 1000.0, 1000)
        dfds   = rng.uniform(4.00001,  1000.0, 1000)   # dfd > 4, so the variance is finite
        locs   = rng.uniform(-1000.0, 1000.0, 1000)
        scales = rng.uniform(0.00001, 1000.0, 1000)
        outs = np.array([rl.f.var(dfn, dfd, loc, scale) for (dfn, dfd, loc, scale) in zip(dfns, dfds, locs, scales)])
        refs = sc.f.var(dfns, dfds, locs, scales)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))

    def test_03(self):
        dfns   = np.array([5.0,   5.0,  1e-6,  1e6,   1e-6, 1e6,  1e300,   1.0, 4.0,   5.0,  5.0,        5.0,          5.0])
        dfds   = np.array([4.5,   4.5,  1e6,   4.5,   6.0,  1e6,  5.0,   1e100, 5.0,  1e-6, 1e-6, 4.0 + 1e-6,         10.0])
        locs   = np.array([1e10, -1e10, 0.0,   0.0,   10.0, 10.0, 0.0,     0.0, 0.0, 100.0,  0.0,        0.0,          0.0])
        scales = np.array([1.0,   1.0,  1e10,  1e-10, 2.0,  2.0,  1.0,     1.0, 1.0,   3.0,  1.0,        1.0, float('inf')])
        outs = np.array([rl.f.var(dfn, dfd, loc, scale) for (dfn, dfd, loc, scale) in zip(dfns, dfds, locs, scales)])
        with np.errstate(over="ignore", invalid="ignore"):
            refs = sc.f.var(dfns, dfds, locs, scales)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
        # A very large dfd never forms dfd^2, so the grouping survives the overflow band
        assert math.isfinite(rl.f.var(5.0, 1e200))
        assert math.isfinite(rl.f.var(5.0, 1e300))

    def test_04(self):
        for dfn in [0.0, -1.0, -5.0, float('inf'), float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.f.var(dfn, 10.0, 0.0, 1.0)

    def test_05(self):
        for dfd in [0.0, -1.0, -5.0, float('inf'), float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.f.var(5.0, dfd, 0.0, 1.0)

    def test_06(self):
        # `var` ignores `loc`, but the binding still has to accept it
        assert rl.f.var(5.0, 10.0, float('nan'), 1.0) == rl.f.var(5.0, 10.0, 0.0, 1.0)
        with pytest.raises(Exception):
            rl.f.var(5.0, 10.0, "abc", 1.0)

    def test_07(self):
        for scale in [0.0, -1.0, -0.5, float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.f.var(5.0, 10.0, 0.0, scale)

    def test_08(self):
        # Multiple Polars Series
        assert rl.f.var(pl.Series([1.0, 5.0]), 10.0).to_list() == [
            rl.f.var(1.0, 10.0), rl.f.var(5.0, 10.0)
        ]
        assert rl.f.var(pl.Series([1.0, 5.0]), pl.Series([6.0, 10.0]),
                        pl.Series([0.0, -1.0]), pl.Series([1.0, 2.0])).to_list() == [
            rl.f.var(1.0, 6.0, 0.0, 1.0), rl.f.var(5.0, 10.0, -1.0, 2.0)
        ]

        # A length-1 Series broadcasts like a scalar
        assert rl.f.var(pl.Series([1.0, 5.0]), pl.Series([10.0])).to_list() == [
            rl.f.var(1.0, 10.0), rl.f.var(5.0, 10.0)
        ]

        # The result is Float64 and named after the first Series argument
        assert rl.f.var(pl.Series("dfn", [1.0, 5.0]), 10.0).name == "dfn"
        assert rl.f.var(5.0, pl.Series("dfd", [6.0, 10.0])).name == "dfd"
        assert rl.f.var(pl.Series([1.0, 5.0]), 10.0).dtype == pl.Float64

        # A divergent variance is a value, not a violation
        assert rl.f.var(5.0, pl.Series([10.0, 4.0, 1.0])).to_list() == [
            rl.f.var(5.0, 10.0), float('inf'), float('inf')
        ]

        # Input Violations
        assert rl.f.var(pl.Series([5.0, None]), 10.0).to_list()[1] is None
        assert rl.f.var(5.0, pl.Series([10.0, None])).to_list()[1] is None
        assert rl.f.var(5.0, 10.0, 0.0, pl.Series([1.0, None])).to_list()[1] is None
        assert rl.f.var(pl.Series([5.0, 0.0]), 10.0).to_list()[1] is None           # dfn <= 0
        assert rl.f.var(pl.Series([5.0, float("inf")]), 10.0).to_list()[1] is None  # dfn not finite
        assert rl.f.var(5.0, pl.Series([10.0, -1.0])).to_list()[1] is None          # dfd <= 0
        assert rl.f.var(5.0, 10.0, 0.0, pl.Series([1.0, 0.0])).to_list()[1] is None # scale <= 0

        # The scalar path stays strict where the Series path nulls
        with pytest.raises(Exception):
            rl.f.var(0.0, 10.0)

        # Length of inputs mismatch
        with pytest.raises(ValueError, match="lengths don't match"):
            rl.f.var(pl.Series([1.0, 2.0, 5.0]), pl.Series([6.0, 10.0]))

    def test_09(self):
        data = {"dfn": [1.0, 5.0], "dfd": [6.0, 10.0], "loc": [0.0, -1.0], "scale": [1.0, 2.0]}
        want = [rl.f.var(1.0, 6.0, 0.0, 1.0), rl.f.var(5.0, 10.0, -1.0, 2.0)]

        out = pl.DataFrame(data).with_columns(
            result = expr.stats.f.var("dfn", "dfd", "loc", "scale"))
        assert out.columns == ["dfn", "dfd", "loc", "scale", "result"]
        assert out["result"].dtype == pl.Float64
        assert out["result"].to_list() == want

        assert (pl.LazyFrame(data)
            .select(result = expr.stats.f.var(pl.col("dfn"), pl.col("dfd"), pl.col("loc"), pl.col("scale")))
            .collect())["result"].to_list() == want

        # The divergent region crosses the plugin boundary as +inf, not as a null
        assert (pl.LazyFrame({"dfd": [10.0, 4.0, 0.5, 0.0, None]})
            .select(result = expr.stats.f.var(5.0, "dfd"))
            .collect())["result"].to_list() == [rl.f.var(5.0, 10.0), float('inf'), float('inf'), None, None]

        # The streaming engine agrees with the in-memory one
        lf = pl.LazyFrame({"dfd": [i / 10 for i in range(1, 200)]}) \
            .select(result = expr.stats.f.var(5.0, "dfd"))
        assert lf.collect(engine="streaming")["result"].to_list() == \
               lf.collect(engine="in-memory")["result"].to_list()

#-----------------------------------------------------------------------------#
# ---- F.STD(dfn, dfd, loc, scale)
#-----------------------------------------------------------------------------#
class TestFStd:
    def test_01(self):
        dfns   = np.array([0.5,  1.0, 1.5,  2.0,  2.5,   5.0,    10.0, 30.0, 100.0])
        dfds   = np.array([4.5,  6.0, 5.0,  4.5,  6.75,  10.0,    9.0, 30.0,   9.5])
        locs   = np.array([0.0,  1.0, 0.0,  5.0, -10.0, 1000.0,   0.0,  0.0,   3.7])
        scales = np.array([1.0,  1.0, 2.0,  0.5,   1.0,   10.0,  1e-6,  1e6,   2.1])
        outs = np.array([rl.f.std(dfn, dfd, loc, scale) for (dfn, dfd, loc, scale) in zip(dfns, dfds, locs, scales)])
        refs = sc.f.std(dfns, dfds, locs, scales)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))

    def test_02(self):
        rng    = np.random.RandomState(808)
        dfns   = rng.uniform(0.00001, 1000.0, 1000)
        dfds   = rng.uniform(4.00001,  1000.0, 1000)
        locs   = rng.uniform(-1000.0, 1000.0, 1000)
        scales = rng.uniform(0.00001, 1000.0, 1000)
        outs = np.array([rl.f.std(dfn, dfd, loc, scale) for (dfn, dfd, loc, scale) in zip(dfns, dfds, locs, scales)])
        refs = sc.f.std(dfns, dfds, locs, scales)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))

    def test_03(self):
        dfns   = np.array([5.0,   5.0,  1e-6,  1e6,   1e-6, 1e6,  1e300,   1.0, 5.0,  5.0,   5.0,          5.0])
        dfds   = np.array([4.5,   4.5,  1e6,   4.5,   6.0,  1e6,  5.0,   1e100, 4.0, 1e-6,  1e-6,         10.0])
        locs   = np.array([1e10, -1e10, 0.0,   0.0,   10.0, 10.0, 0.0,     0.0, 0.0,  0.0, 100.0,          0.0])
        scales = np.array([1.0,   1.0,  1e10,  1e-10, 2.0,  2.0,  1.0,     1.0, 1.0,  1.0,   1.0, float('inf')])
        outs = np.array([rl.f.std(dfn, dfd, loc, scale) for (dfn, dfd, loc, scale) in zip(dfns, dfds, locs, scales)])
        with np.errstate(over="ignore", invalid="ignore"):
            refs = sc.f.std(dfns, dfds, locs, scales)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))

    def test_04(self):
        for dfn in [0.0, -1.0, -5.0, float('inf'), float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.f.std(dfn, 10.0, 0.0, 1.0)

    def test_05(self):
        for dfd in [0.0, -1.0, -5.0, float('inf'), float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.f.std(5.0, dfd, 0.0, 1.0)

    def test_06(self):
        # `std` ignores `loc`, but the binding still has to accept it
        assert rl.f.std(5.0, 10.0, float('nan'), 1.0) == rl.f.std(5.0, 10.0, 0.0, 1.0)
        with pytest.raises(Exception):
            rl.f.std(5.0, 10.0, "abc", 1.0)

    def test_07(self):
        for scale in [0.0, -1.0, -0.5, float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.f.std(5.0, 10.0, 0.0, scale)

    def test_08(self):
        # Multiple Polars Series
        assert rl.f.std(pl.Series([1.0, 5.0]), 10.0).to_list() == [
            rl.f.std(1.0, 10.0), rl.f.std(5.0, 10.0)
        ]
        assert rl.f.std(pl.Series([1.0, 5.0]), pl.Series([6.0, 10.0]),
                        pl.Series([0.0, -1.0]), pl.Series([1.0, 2.0])).to_list() == [
            rl.f.std(1.0, 6.0, 0.0, 1.0), rl.f.std(5.0, 10.0, -1.0, 2.0)
        ]

        # A length-1 Series broadcasts like a scalar
        assert rl.f.std(pl.Series([1.0, 5.0]), pl.Series([10.0])).to_list() == [
            rl.f.std(1.0, 10.0), rl.f.std(5.0, 10.0)
        ]

        # The result is Float64 and named after the first Series argument
        assert rl.f.std(pl.Series("dfn", [1.0, 5.0]), 10.0).name == "dfn"
        assert rl.f.std(5.0, pl.Series("dfd", [6.0, 10.0])).name == "dfd"
        assert rl.f.std(pl.Series([1.0, 5.0]), 10.0).dtype == pl.Float64

        # A divergent deviation is a value, not a violation
        assert rl.f.std(5.0, pl.Series([10.0, 4.0, 1.0])).to_list() == [
            rl.f.std(5.0, 10.0), float('inf'), float('inf')
        ]

        # Input Violations
        assert rl.f.std(pl.Series([5.0, None]), 10.0).to_list()[1] is None
        assert rl.f.std(5.0, pl.Series([10.0, None])).to_list()[1] is None
        assert rl.f.std(5.0, 10.0, 0.0, pl.Series([1.0, None])).to_list()[1] is None
        assert rl.f.std(pl.Series([5.0, 0.0]), 10.0).to_list()[1] is None           # dfn <= 0
        assert rl.f.std(5.0, pl.Series([10.0, -1.0])).to_list()[1] is None          # dfd <= 0
        assert rl.f.std(5.0, 10.0, 0.0, pl.Series([1.0, 0.0])).to_list()[1] is None # scale <= 0

        # The scalar path stays strict where the Series path nulls
        with pytest.raises(Exception):
            rl.f.std(0.0, 10.0)

        # Length of inputs mismatch
        with pytest.raises(ValueError, match="lengths don't match"):
            rl.f.std(pl.Series([1.0, 2.0, 5.0]), pl.Series([6.0, 10.0]))

    def test_09(self):
        data = {"dfn": [1.0, 5.0], "dfd": [6.0, 10.0], "loc": [0.0, -1.0], "scale": [1.0, 2.0]}
        want = [rl.f.std(1.0, 6.0, 0.0, 1.0), rl.f.std(5.0, 10.0, -1.0, 2.0)]

        out = pl.DataFrame(data).with_columns(
            result = expr.stats.f.std("dfn", "dfd", "loc", "scale"))
        assert out.columns == ["dfn", "dfd", "loc", "scale", "result"]
        assert out["result"].dtype == pl.Float64
        assert out["result"].to_list() == want

        assert (pl.LazyFrame(data)
            .select(result = expr.stats.f.std(pl.col("dfn"), pl.col("dfd"), pl.col("loc"), pl.col("scale")))
            .collect())["result"].to_list() == want

        # The divergent region crosses the plugin boundary as +inf, not as a null
        assert (pl.LazyFrame({"dfd": [10.0, 4.0, 0.5, 0.0, None]})
            .select(result = expr.stats.f.std(5.0, "dfd"))
            .collect())["result"].to_list() == [rl.f.std(5.0, 10.0), float('inf'), float('inf'), None, None]

        # The streaming engine agrees with the in-memory one
        lf = pl.LazyFrame({"dfd": [i / 10 for i in range(1, 200)]}) \
            .select(result = expr.stats.f.std(5.0, "dfd"))
        assert lf.collect(engine="streaming")["result"].to_list() == \
               lf.collect(engine="in-memory")["result"].to_list()

#-----------------------------------------------------------------------------#
# ---- F.INTERVAL(confidence, dfn, dfd, loc, scale)
#-----------------------------------------------------------------------------#
class TestFInterval:
    def test_01(self):
        confs  = np.array([0.95, 0.99, 0.90, 0.5,  0.80,  0.975,  0.95, 0.99,  0.95])
        dfns   = np.array([5.0,  1.0,  4.0,  2.0,  10.0,  3.0,    20.0, 0.5,   100.0])
        dfds   = np.array([2.0,  1.0,  6.0,  3.0,  20.0,  7.0,    1.0,  0.5,   100.0])
        locs   = np.array([0.0,  2.0,  0.0,  5.0, -10.0,  0.0,    0.0,  0.0,   3.7])
        scales = np.array([1.0,  1.0,  2.0,  0.5,  1.0,   10.0,   1e-6, 1e6,   2.1])
        lows  = np.array([rl.f.interval(c, dfn, dfd, loc, scale)[0] for (c, dfn, dfd, loc, scale) in zip(confs, dfns, dfds, locs, scales)])
        highs = np.array([rl.f.interval(c, dfn, dfd, loc, scale)[1] for (c, dfn, dfd, loc, scale) in zip(confs, dfns, dfds, locs, scales)])
        ref_low, ref_high = sc.f.interval(confs, dfns, dfds, loc=locs, scale=scales)
        assert np.all(lows  == pytest.approx(ref_low,  abs=abs_thresh, rel=rel_thresh))
        assert np.all(highs == pytest.approx(ref_high, abs=abs_thresh, rel=rel_thresh))

    def test_02(self):
        rng    = np.random.RandomState(909)
        confs  = rng.uniform(0.00001, 0.99999, 1000)
        dfns   = rng.uniform(0.00001, 1000.0, 1000)
        dfds   = rng.uniform(0.00001, 1000.0, 1000)
        locs   = rng.uniform(-1000.0, 1000.0, 1000)
        scales = rng.uniform(0.00001, 1000.0, 1000)
        lows  = np.array([rl.f.interval(c, dfn, dfd, loc, scale)[0] for (c, dfn, dfd, loc, scale) in zip(confs, dfns, dfds, locs, scales)])
        highs = np.array([rl.f.interval(c, dfn, dfd, loc, scale)[1] for (c, dfn, dfd, loc, scale) in zip(confs, dfns, dfds, locs, scales)])
        ref_low, ref_high = sc.f.interval(confs, dfns, dfds, loc=locs, scale=scales)
        assert np.all(lows - locs  == pytest.approx(ref_low - locs,  abs=abs_thresh, rel=rel_thresh))
        assert np.all(highs - locs == pytest.approx(ref_high - locs, abs=abs_thresh, rel=rel_thresh))

    def test_03(self):
        confs  = np.array([1e-10, 1 - 1e-10, 0.999999, 0.000001, 0.95,  0.95, 0.95, 0.5, 0.5,  0.5,  0.5,     0.9,  0.0,  1.0,         0.95])
        dfns   = np.array([  5.0,       5.0,     10.0,     10.0,  5.0,   5.0,  5.0, 1e3, 2e3, 1e-3, 1e-6,    0.05,  5.0,  5.0,          5.0])
        dfds   = np.array([  2.0,       2.0,      3.0,      3.0, 10.0,  10.0, 10.0, 1e3, 2e3, 1e-3, 1e-6,    0.05, 10.0, 10.0,         10.0])
        locs   = np.array([  0.0,       0.0,      0.0,      0.0,  1e6,  -1e6,  0.0,  10,  10,   10,   10, -1000.0,  3.0,  3.0,          4.0])
        scales = np.array([  1.0,       1.0,      1.0,      1.0, 1e-6,   1e6,  1e6,   2,   2,    2,    2,   100.0,  2.0,  2.0, float('inf')])
        outs = np.array([rl.f.interval(c, dfn, dfd, loc, scale) for (c, dfn, dfd, loc, scale) in zip(confs, dfns, dfds, locs, scales)])
        qs   = (1.0 - confs) / 2.0
        with np.errstate(over="ignore", invalid="ignore"):
            refs = np.array([(sc.f.ppf(q, dfn, dfd, loc, scale), sc.f.isf(q, dfn, dfd, loc, scale))
                            for (q, dfn, dfd, loc, scale) in zip(qs, dfns, dfds, locs, scales)])
        # `sc.f.isf` is the inaccurate side deep in the upper tail, so those rows are
        # pinned instead: rows 9 and 10 saturate it at 2^1023 where the quantile has
        # genuinely left double range, and row 2 costs it ten digits. All three pinned
        # values reproduce `scipy.special.betaincinv` through
        # x = d2 (1 - w) / (d1 w), w = betaincinv(d2/2, d1/2, q).
        deep = [2, 9, 10]
        keep = np.setdiff1d(np.arange(len(confs)), deep)
        assert np.all(outs[keep] == pytest.approx(refs[keep], abs=abs_thresh, rel=rel_thresh))
        assert outs[2] == pytest.approx((0.014195905515118607, 20639.833170927934), abs=abs_thresh, rel=rel_thresh)
        assert tuple(outs[9])  == (10.0, float('inf'))
        assert tuple(outs[10]) == (10.0, float('inf'))

    def test_04(self):
        for confidence in [-0.1, -1.0, 1.1, 2.0, float('inf'), float('-inf'), float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.f.interval(confidence, 5.0, 10.0, 0.0, 1.0)

    def test_05(self):
        for dfn in [0.0, -1.0, -5.0, float('inf'), float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.f.interval(0.95, dfn, 10.0, 0.0, 1.0)

    def test_06(self):
        for dfd in [0.0, -1.0, -5.0, float('inf'), float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.f.interval(0.95, 5.0, dfd, 0.0, 1.0)

    def test_07(self):
        for loc in [float('inf'), float('-inf'), float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.f.interval(0.95, 5.0, 10.0, loc, 1.0)

    def test_08(self):
        for scale in [0.0, -1.0, -0.5, float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.f.interval(0.95, 5.0, 10.0, 0.0, scale)

    def test_09(self):
        # All-scalar still returns a plain tuple of two floats
        lo, hi = rl.f.interval(0.95, 5.0, 10.0)
        assert isinstance(lo, float) and isinstance(hi, float)

        # A Series argument turns it into a tuple of two Series
        lower, upper = rl.f.interval(0.95, pl.Series([5.0, 20.0]), 10.0)
        assert isinstance(lower, pl.Series) and isinstance(upper, pl.Series)
        assert lower.dtype == pl.Float64 and upper.dtype == pl.Float64
        assert (lower[0], upper[0]) == rl.f.interval(0.95, 5.0, 10.0)
        assert (lower[1], upper[1]) == rl.f.interval(0.95, 20.0, 10.0)

        # Both halves carry the broadcast name
        lower, upper = rl.f.interval(0.95, pl.Series("dfn", [5.0, 20.0]), 10.0)
        assert lower.name == "dfn" and upper.name == "dfn"

        # A length-1 Series broadcasts like a scalar
        lower, upper = rl.f.interval(pl.Series([0.90, 0.95]), pl.Series([5.0]), 10.0)
        assert (lower[1], upper[1]) == rl.f.interval(0.95, 5.0, 10.0)

        # `loc` shifts both halves, `scale` stretches them
        lower, upper = rl.f.interval(0.95, 5.0, 10.0, pl.Series([0.0, 100.0]))
        assert (lower[1], upper[1]) == rl.f.interval(0.95, 5.0, 10.0, 100.0)
        lower, upper = rl.f.interval(0.95, 5.0, 10.0, 0.0, pl.Series([1.0, 2.0]))
        assert (lower[1], upper[1]) == rl.f.interval(0.95, 5.0, 10.0, 0.0, 2.0)

        # The bounds are the symmetric-probability quantiles, row by row
        confs = pl.Series([0.50, 0.90, 0.99])
        lower, upper = rl.f.interval(confs, 7.0, 12.0, 1.0, 2.0)
        qs = (1.0 - confs) / 2.0
        assert lower.to_list() == rl.f.ppf(qs, 7.0, 12.0, 1.0, 2.0).to_list()
        assert upper.to_list() == rl.f.isf(qs, 7.0, 12.0, 1.0, 2.0).to_list()

        # confidence == 1.0 is the degenerate case: the whole support
        lower, upper = rl.f.interval(pl.Series([0.95, 1.0]), 5.0, 10.0, 3.0, 2.0)
        assert lower.to_list()[1] == 3.0
        assert upper.to_list()[1] == float('inf')

        # A null or a domain violation nulls both halves of that row
        for lower, upper in [
            rl.f.interval(pl.Series([0.95, None]), 5.0, 10.0),
            rl.f.interval(pl.Series([0.95, 1.5]), 5.0, 10.0),                # confidence outside [0; 1]
            rl.f.interval(pl.Series([0.95, -0.5]), 5.0, 10.0),               # confidence outside [0; 1]
            rl.f.interval(pl.Series([0.95, float("nan")]), 5.0, 10.0),       # confidence not a number
            rl.f.interval(0.95, pl.Series([5.0, None]), 10.0),
            rl.f.interval(0.95, pl.Series([5.0, 0.0]), 10.0),                # dfn <= 0
            rl.f.interval(0.95, pl.Series([5.0, float("inf")]), 10.0),       # dfn not finite
            rl.f.interval(0.95, 5.0, pl.Series([10.0, 0.0])),                # dfd <= 0
            rl.f.interval(0.95, 5.0, 10.0, pl.Series([0.0, float("inf")])),  # loc not finite
            rl.f.interval(0.95, 5.0, 10.0, 0.0, pl.Series([1.0, 0.0])),      # scale <= 0
        ]:
            assert lower.to_list()[1] is None and upper.to_list()[1] is None

        # The scalar path stays strict
        with pytest.raises(Exception):
            rl.f.interval(1.5, 5.0, 10.0)

        # Length of inputs mismatch
        with pytest.raises(ValueError, match="lengths don't match"):
            rl.f.interval(0.95, pl.Series([5.0, 20.0, 1.0]), pl.Series([10.0, 20.0]))

    def test_10(self):
        data = {"dfn": [5.0, 20.0], "dfd": [10.0, 30.0]}
        lo_want = [rl.f.interval(0.95, 5.0, 10.0)[0], rl.f.interval(0.95, 20.0, 30.0)[0]]
        hi_want = [rl.f.interval(0.95, 5.0, 10.0)[1], rl.f.interval(0.95, 20.0, 30.0)[1]]

        # The expression is one struct column with `lower` / `upper`
        out = (pl.LazyFrame(data)
            .select(ci = expr.stats.f.interval(0.95, "dfn", "dfd"))
            .collect())
        assert out["ci"].dtype == pl.Struct({"lower": pl.Float64, "upper": pl.Float64})
        assert out["ci"].struct.field("lower").to_list() == lo_want
        assert out["ci"].struct.field("upper").to_list() == hi_want

        # `unnest` gives two plain columns on a DataFrame
        out = (pl.DataFrame(data)
            .with_columns(ci = expr.stats.f.interval(0.95, "dfn", "dfd"))
            .unnest("ci"))
        assert out.columns == ["dfn", "dfd", "lower", "upper"]
        assert out["lower"].to_list() == lo_want and out["upper"].to_list() == hi_want

        # Either bound can be taken on its own
        assert (pl.LazyFrame(data)
            .select(lo = expr.stats.f.interval(0.95, "dfn", "dfd").struct.field("lower"))
            .collect())["lo"].to_list() == lo_want

        # The two halves must reproduce `interval`'s quantiles across the whole range,
        # not just the two rows above
        confs = [i / 20 for i in range(1, 20)]
        out = (pl.LazyFrame({"c": confs})
            .select(ci = expr.stats.f.interval("c", 7.3, 12.1, 1.0, 2.0))
            .collect())
        assert out["ci"].struct.field("lower").to_list() == [rl.f.interval(c, 7.3, 12.1, 1.0, 2.0)[0] for c in confs]
        assert out["ci"].struct.field("upper").to_list() == [rl.f.interval(c, 7.3, 12.1, 1.0, 2.0)[1] for c in confs]

        # confidence == 1.0 spans the support; confidence == 0.0 collapses both halves
        # onto the median
        out = (pl.LazyFrame({"c": [1.0, 0.0]})
            .select(ci = expr.stats.f.interval("c", 5.0, 10.0, 4.0, 2.0))
            .collect())
        assert out["ci"].struct.field("lower").to_list()[0] == 4.0
        assert out["ci"].struct.field("upper").to_list()[0] == float('inf')
        assert out["ci"].struct.field("lower").to_list()[1] == rl.f.median(5.0, 10.0, 4.0, 2.0)
        assert out["ci"].struct.field("upper").to_list()[1] == pytest.approx(
            rl.f.median(5.0, 10.0, 4.0, 2.0), abs=abs_thresh, rel=rel_thresh
        )

        # Both halves of a bad row are null, and the query does not abort. The
        # `confidence` guard lives in the plugin, not in `ppf` / `isf`, because
        # (1 - confidence) / 2 stays inside [0; 1] for confidence down to -1.
        out = (pl.LazyFrame({"c": [0.95, 1.5, -0.5, float("nan"), None]})
            .select(ci = expr.stats.f.interval("c", 5.0, 10.0))
            .collect())
        assert out["ci"].struct.field("lower").to_list() == [
            rl.f.interval(0.95, 5.0, 10.0)[0], None, None, None, None
        ]
        assert out["ci"].struct.field("upper").to_list() == [
            rl.f.interval(0.95, 5.0, 10.0)[1], None, None, None, None
        ]

        # ... and the same for a bad parameter
        out = (pl.LazyFrame({"dfn": [5.0, 0.0, None]})
            .select(ci = expr.stats.f.interval(0.95, "dfn", 10.0))
            .collect())
        assert out["ci"].struct.field("lower").to_list() == [rl.f.interval(0.95, 5.0, 10.0)[0], None, None]

        # The streaming engine agrees with the in-memory one
        lf = pl.LazyFrame({"c": [i / 100 for i in range(1, 100)]}) \
            .select(ci = expr.stats.f.interval("c", 4.0, 6.0))
        assert lf.collect(engine="streaming")["ci"].struct.field("lower").to_list() == \
               lf.collect(engine="in-memory")["ci"].struct.field("lower").to_list()
