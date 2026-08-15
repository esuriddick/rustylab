#-----------------------------------------------------------------------------#
# ---- INSTALLED MODULES
#-----------------------------------------------------------------------------#
import math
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
class TestBetaExamples:
    def test_rvs(self):
        assert rl.beta.rvs(2, 3, 0, 1, 5, 123).to_list() == [0.5840325367620999, 0.1757645166056008, 0.4696766701180283, 0.08247156062791616, 0.7338493965590681]
        assert rl.beta.rvs(0.5, 0.5, random_state = 123).to_list() == [0.9378493373220834]
        assert rl.beta.rvs(2, 5, 1, 2, random_state = 123).to_list() == [1.9329099294702767]

    def test_pdf(self):
        assert rl.beta.pdf(0.5, 2, 3) == 1.5000000000000004
        assert rl.beta.pdf(0.25, 0.5, 0.5) == 0.7351051938957229
        assert rl.beta.pdf(1.5, 2.0, 3.0, 1.0, 2.0) == 0.8437500000000001

    def test_cdf(self):
        assert rl.beta.cdf(0.5, 2, 3) == 0.6875
        assert rl.beta.cdf(0.25, 0.5, 0.5) == 0.33333333333333326
        assert rl.beta.cdf(1.5, 2.0, 3.0, 1.0, 2.0) == 0.26171875000000006

    def test_sf(self):
        assert rl.beta.sf(0.5, 2, 3) == 0.3125
        assert rl.beta.sf(0.25, 0.5, 0.5) == 0.6666666666666667
        assert rl.beta.sf(1.5, 2.0, 3.0, 1.0, 2.0) == 0.73828125

    def test_ppf(self):
        assert rl.beta.ppf(0.5, 2, 3) == 0.38572756813238956
        assert rl.beta.ppf(0.95, 0.5, 0.5) == 0.9938441702975689
        assert rl.beta.ppf(0.5, 2.0, 3.0, 1.0, 2.0) == 1.771455136264779

    def test_isf(self):
        assert rl.beta.isf(0.05, 2, 3) == 0.7513953742698185
        assert rl.beta.isf(1e-12, 2, 3) == 0.9999370029553327
        assert rl.beta.isf(0.5, 2.0, 3.0, 1.0, 2.0) == 1.771455136264779

    def test_median(self):
        assert rl.beta.median(2.0, 3.0) == 0.38572756813238956
        assert rl.beta.median(0.5, 0.5) == 0.4999999999999998
        assert rl.beta.median(2.0, 3.0, 1.0, 2.0) == 1.771455136264779

    def test_mean(self):
        assert rl.beta.mean(2.0, 3.0) == 0.4
        assert rl.beta.mean(0.5, 0.5) == 0.5
        assert rl.beta.mean(2.0, 3.0, 1.0, 2.0) == 1.8

    def test_var(self):
        assert rl.beta.var(2.0, 3.0) == 0.04
        assert rl.beta.var(0.5, 0.5) == 0.125
        assert rl.beta.var(2.0, 3.0, 1.0, 2.0) == 0.16

    def test_std(self):
        assert rl.beta.std(2.0, 3.0) == 0.2
        assert rl.beta.std(0.5, 0.5) == 0.3535533905932738
        assert rl.beta.std(2.0, 3.0, 1.0, 2.0) == 0.4

    def test_interval(self):
        assert rl.beta.interval(0.95, 2.0, 3.0) == (0.067585986488543, 0.8058795503167566)
        assert rl.beta.interval(0.99, 0.5, 0.5, 2.0, 1.0) == (2.00006168375917, 2.99993831624083)
        assert rl.beta.interval(0.90, 2.0, 3.0, 0.0, 2.0) == (0.19522292577282865, 1.502790748539637)

#-----------------------------------------------------------------------------#
# ---- POLARS EXPRESSION CONTRACT
#-----------------------------------------------------------------------------#
class TestBetaPolarsContract:
    def test_01(self):
        lf = pl.LazyFrame({"x": [0.1, 0.5, 0.9], "a": [0.5, 2.0, 5.0], "b": [0.5, 3.0, 1.0]})
        out = lf.with_columns(
            pdf      = expr.stats.beta.pdf("x", "a", "b"),
            cdf      = expr.stats.beta.cdf("x", "a", "b"),
            sf       = expr.stats.beta.sf("x", "a", "b"),
            ppf      = expr.stats.beta.ppf(pl.lit(0.5), "a", "b"),
            isf      = expr.stats.beta.isf(pl.lit(0.5), "a", "b"),
            median   = expr.stats.beta.median("a", "b"),
            mean     = expr.stats.beta.mean("a", "b"),
            var      = expr.stats.beta.var("a", "b"),
            std      = expr.stats.beta.std("a", "b"),
            rvs      = expr.stats.beta.rvs("a", "b", random_state=1),
            interval = expr.stats.beta.interval(pl.lit(0.95), "a", "b"),
        ).collect()
        assert out.height == 3
        assert out["interval"].dtype == pl.Struct({"lower": pl.Float64, "upper": pl.Float64})
        for name in ["pdf", "cdf", "sf", "ppf", "isf", "median", "mean", "var", "std", "rvs"]:
            assert out[name].dtype == pl.Float64

#-----------------------------------------------------------------------------#
# ---- BETA.RVS(a, b, loc, scale, size, random_state)
#-----------------------------------------------------------------------------#
class TestBetaRVS:
    def test_01(self):
        params = [
            (2.0,   3.0,   0.0,   1.0,  3,      123),
            (5.0,   1.0,   0.0,   1.0,  100,    42),
            (2.0,   2.0,   5.0,   2.0,  5000,   123),
            (10.0,  0.5,  -2.0,   1.0,  5000,   123),
            (1000.0, 1000.0, 0.0, 1.0,  5000,   123),
            (20.0,  7.0,   0.0,   4.0,  2000,   123),
            (3.0,   3.0,  10.0,   0.0,  10,     123),
            (7.0,   0.25,  2.0,   0.0,  10,     123),
            (2.5,   0.75,  0.0,   1.0,  5000,   123),
            (0.5,   0.5,   1.0,   2.0,  5000,   123),
        ]
        for a, b, loc, scale, size, seed in params:
            out = np.array(rl.beta.rvs(a, b, loc, scale, size, seed))
            assert len(out) == size
            assert all(isinstance(x, float) for x in out)
            if scale == 0.0:
                assert np.array_equal(out, np.full(size, loc))
            else:
                assert np.all(out >= loc)
                assert np.all(out <= loc + scale)

    def test_02(self):
        rng    = np.random.RandomState(11)
        aa     = rng.uniform(0.5, 50.0, 10)
        bb     = rng.uniform(0.5, 50.0, 10)
        locs   = rng.uniform(-50.0, 50.0, 10)
        scales = rng.uniform(0.5,  20.0, 10)
        seeds  = rng.randint(0, 1_000_000, 10)
        n = 50000

        for a, b, loc, scale, seed in zip(aa, bb, locs, scales, seeds):
            out1 = rl.beta.rvs(a, b, loc, scale, 50, int(seed))
            out2 = rl.beta.rvs(a, b, loc, scale, 50, int(seed))
            assert np.array_equal(out1, out2)

        for a, b, loc, scale, seed in zip(aa, bb, locs, scales, seeds):
            samples = np.array(rl.beta.rvs(a, b, loc, scale, n, int(seed)))
            mean    = loc + scale * a / (a + b)
            var     = scale ** 2 * a * b / ((a + b) ** 2 * (a + b + 1))
            se_mean = np.sqrt(var / n)
            # The support is bounded, so the fourth central moment is safely bounded by
            # (range/2)^2 * var; that is loose enough to be a stable 6-sigma envelope.
            se_var  = np.sqrt(((scale / 2.0) ** 2 * var) / n)
            assert abs(samples.mean() - mean) < 6 * se_mean
            assert abs(samples.var() - var) < 6 * se_var

    def test_03(self):
        params = [
            (2.0,   3.0,   1e10,  1.0,   1000,   123),
            (2.0,   3.0,  -1e10,  1.0,   1000,   123),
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
        for a, b, loc, scale, size, seed in params:
            out = np.array(rl.beta.rvs(a, b, loc, scale, size, seed))
            assert len(out) == size
            assert np.all(np.isfinite(out))
            if scale == 0.0:
                assert np.array_equal(out, np.full(size, loc))
            else:
                assert np.all(out >= loc) and np.all(out <= loc + scale)

    def test_04(self):
        for a in [0.0, -1.0, -5.0, float('inf'), float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.beta.rvs(a, 3.0, 0, 1, 5)

    def test_05(self):
        for b in [0.0, -1.0, -5.0, float('inf'), float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.beta.rvs(2.0, b, 0, 1, 5)

    def test_06(self):
        for loc in [float('inf'), float('-inf'), float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.beta.rvs(2.0, 3.0, loc, 1, 5)

    def test_07(self):
        for scale in [-1.0, -0.5, float('inf'), float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.beta.rvs(2.0, 3.0, 0, scale, 5)

    def test_08(self):
        for size in [0, -1, -5, "abc"]:
            with pytest.raises(Exception):
                rl.beta.rvs(2.0, 3.0, 0, 1, size)

    def test_09(self):
        for random_state in ["abc", -1, 1.5]:
            with pytest.raises(Exception):
                rl.beta.rvs(2.0, 3.0, 0, 1, 5, random_state)

    def test_10(self):
        # The eager form takes scalars only, because `size` already fixes the length
        with pytest.raises(Exception):
            rl.beta.rvs(pl.Series([1.0, 2.0]), 3.0)
        with pytest.raises(Exception):
            rl.beta.rvs(2.0, pl.Series([1.0, 3.0]))
        with pytest.raises(Exception):
            rl.beta.rvs(2.0, 3.0, pl.Series([0.0, 5.0]))
        with pytest.raises(Exception):
            rl.beta.rvs(2.0, 3.0, 0.0, pl.Series([1.0, 2.0]))

        # The expression draws once per row, so the frame supplies the size
        out = (pl.LazyFrame({"a": [4.0] * 7})
            .select(d = expr.stats.beta.rvs("a", 2.0, random_state=123))
            .collect())
        assert out.height == 7
        assert out["d"].dtype == pl.Float64
        assert all(0.0 < v < 1.0 for v in out["d"].to_list())

        # Same seed, same values
        again = (pl.LazyFrame({"a": [4.0] * 7})
            .select(d = expr.stats.beta.rvs("a", 2.0, random_state=123))
            .collect())
        assert again["d"].to_list() == out["d"].to_list()

        # Documented divergence: the expression is keyed by row index and the eager
        # form walks a sequential stream, so the same seed gives different values
        assert (pl.LazyFrame({"a": [4.0] * 200})
            .select(d = expr.stats.beta.rvs("a", 2.0, random_state=123))
            .collect())["d"].to_list() != rl.beta.rvs(4.0, 2.0, 0.0, 1.0, 200, 123).to_list()

    def test_11(self):
        # Engine invariance - the reason the draw is keyed by row index
        lf = pl.LazyFrame({"a": [4.0] * 100_000})
        e = expr.stats.beta.rvs("a", 2.0, random_state=123)
        a = lf.select(d = e).collect(engine="in-memory")["d"].to_list()
        b = lf.select(d = e).collect(engine="streaming")["d"].to_list()
        assert a == b

        # A per-call stream would emit 16 identical 62 500-row morsels
        assert a[:62_500] != a[62_500:]

        # Slicing is stable
        assert lf.select(d = e).head(3).collect()["d"].to_list() == a[:3]

        # A row's draw travels with the row: reversing the frame permutes the
        # results, it does not redraw them
        frame = pl.DataFrame({"a": [4.0] * 50}).with_row_index("i")
        f = frame.with_columns(d = expr.stats.beta.rvs("a", 2.0, random_state=7, index="i"))
        g = frame.reverse().with_columns(d = expr.stats.beta.rvs("a", 2.0, random_state=7, index="i"))
        assert g.sort("i")["d"].to_list() == f["d"].to_list()

        # Shapes below 1 take the boosted branch of `ln_gamma_std`, which consumes a
        # variable number of words per draw - the row keying has to survive that too
        lf = pl.LazyFrame({"a": [0.5] * 100_000})
        e = expr.stats.beta.rvs("a", 0.5, random_state=321)
        assert lf.select(d = e).collect(engine="in-memory")["d"].to_list() == \
               lf.select(d = e).collect(engine="streaming")["d"].to_list()

    def test_12(self):
        # Per-row parameters, including `loc` and `scale`
        out = (pl.LazyFrame({"a": [4.0, 4.0], "b": [2.0, 2.0], "loc": [0.0, 100.0], "scale": [1.0, 2.0]})
            .select(d = expr.stats.beta.rvs("a", "b", "loc", "scale", random_state=99))
            .collect())["d"].to_list()
        assert 0.0 < out[0] < 1.0
        assert 100.0 < out[1] < 102.0

        # `scale == 0` is degenerate and `rvs_at` short-circuits it without touching the
        # generator, so every row is `loc` for any seed - and for no seed at all
        assert (pl.LazyFrame({"a": [4.0] * 32})
            .select(d = expr.stats.beta.rvs("a", 2.0, 7.0, 0.0, random_state=5))
            .collect())["d"].to_list() == [7.0] * 32
        assert (pl.LazyFrame({"a": [4.0] * 32})
            .select(d = expr.stats.beta.rvs("a", 2.0, 7.0, 0.0))
            .collect())["d"].to_list() == [7.0] * 32

        # Nulls and domain violations null the row, they do not abort the query
        out = (pl.LazyFrame({"a": [4.0, None, 0.0, -1.0, float("inf"), float("nan")]})
            .select(d = expr.stats.beta.rvs("a", 2.0, random_state=1))
            .collect())["d"].to_list()
        assert out[0] is not None
        assert out[1] is None                      # null in
        assert out[2] is None                      # a <= 0
        assert out[3] is None                      # a <= 0
        assert out[4] is None                      # a not finite
        assert out[5] is None                      # a not finite

        out = (pl.LazyFrame({"b": [2.0, None, 0.0, float("inf")]})
            .select(d = expr.stats.beta.rvs(4.0, "b", random_state=1))
            .collect())["d"].to_list()
        assert out[0] is not None
        assert out[1] is None and out[2] is None and out[3] is None

        out = (pl.LazyFrame({"scale": [1.0, -1.0, float("inf"), None]})
            .select(d = expr.stats.beta.rvs(4.0, 2.0, 0.0, "scale", random_state=1))
            .collect())["d"].to_list()
        assert out[0] is not None
        assert out[1] is None                      # scale < 0
        assert out[2] is None                      # scale not finite
        assert out[3] is None                      # null in

        assert (pl.LazyFrame({"loc": [0.0, float("inf")]})
            .select(d = expr.stats.beta.rvs(4.0, 2.0, "loc", random_state=1))
            .collect())["d"].to_list()[1] is None  # loc not finite

        # All-literal parameters still produce one draw per row, because the default
        # index supplies the length
        assert (pl.LazyFrame({"anything": [0] * 4})
            .select(d = expr.stats.beta.rvs(4.0, 2.0, random_state=1))
            .collect()).height == 4

        # Distributional sanity, mirroring test_02
        n_draws = 100_000
        vals = (pl.LazyFrame({"a": [4.0] * n_draws})
            .select(d = expr.stats.beta.rvs("a", 2.0, 0.0, 2.0, random_state=2024))
            .collect())["d"]
        mean    = 2.0 * 4.0 / 6.0
        var     = 2.0 ** 2 * 4.0 * 2.0 / (6.0 ** 2 * 7.0)
        se_mean = (var / n_draws) ** 0.5
        se_var  = (((2.0 / 2.0) ** 2 * var) / n_draws) ** 0.5
        assert abs(vals.mean() - mean) < 6 * se_mean
        assert abs(vals.var() - var) < 6 * se_var

    def test_13(self):
        # Documented caveat: `pl.int_range(pl.len())` restarts at 0 inside each group,
        # so a fixed seed repeats the same draws in every group
        frame = pl.DataFrame({"g": ["a"] * 50 + ["b"] * 50, "a": [4.0] * 100})
        d = frame.with_columns(
            d = expr.stats.beta.rvs("a", 2.0, random_state=5).over("g"))["d"].to_list()
        assert d[:50] == d[50:]

        d = (frame.group_by("g", maintain_order=True)
            .agg(expr.stats.beta.rvs("a", 2.0, random_state=5)))["a"].to_list()
        assert d[0] == d[1]

        # ... and it is not a property of the seed: an unseeded expression draws one
        # base seed per call, and the call is flat, so the groups still coincide
        d = frame.with_columns(
            d = expr.stats.beta.rvs("a", 2.0).over("g"))["d"].to_list()
        assert d[:50] == d[50:]

        # ... and a global row index is the documented fix
        d = (frame.with_row_index("i")
            .with_columns(d = expr.stats.beta.rvs("a", 2.0, random_state=5, index="i").over("g"))
            )["d"].to_list()
        assert d[:50] != d[50:]

        # Documented caveat: independent columns need distinct seeds
        out = pl.DataFrame({"a": [4.0] * 100}).with_columns(
            x = expr.stats.beta.rvs("a", 2.0, random_state=1),
            y = expr.stats.beta.rvs("a", 2.0, random_state=2),
        )
        assert out["x"].to_list() != out["y"].to_list()

    def test_14(self):
        # The expression must accept the same seeds the eager form does, which means
        # the whole u64 range has to survive the pickled kwargs boundary
        for random_state in [0, 2**53, 2**63 - 1, 2**63, 2**64 - 1]:
            out = (pl.LazyFrame({"a": [4.0] * 4})
                .select(d = expr.stats.beta.rvs("a", 2.0, random_state=random_state))
                .collect())
            assert out.height == 4
            assert all(0.0 < v < 1.0 for v in out["d"].to_list())

        # Seeds either side of the signed boundary stay distinct
        def draw(random_state):
            return (pl.LazyFrame({"a": [4.0] * 50})
                .select(d = expr.stats.beta.rvs("a", 2.0, random_state=random_state))
                .collect())["d"].to_list()
        assert draw(2**63 - 1) != draw(2**63)

        # Rejected the same way the eager form rejects them, and on the Python side
        for random_state in ["abc", -1, 1.5, 2**64]:
            with pytest.raises(Exception):
                expr.stats.beta.rvs("a", 2.0, random_state=random_state)

#-----------------------------------------------------------------------------#
# ---- BETA.PDF(x, a, b, loc, scale)
#-----------------------------------------------------------------------------#
class TestBetaPDF:
    def test_01(self):
        xs     = np.array([0.5,  0.25, 1.5,  0.1,  0.9,  0.5,  0.75, 0.02, 0.999, -0.5, 0.0,  1.0,  3.3,  0.5,   0.2])
        aa     = np.array([2.0,  0.5,  2.0,  1.0,  5.0,  1.0,  3.0,  0.25, 2.0,   2.0,  2.0,  0.5,  4.0,  100.0, 3.0])
        bb     = np.array([3.0,  0.5,  3.0,  1.0,  2.0,  3.0,  3.0,  7.7,  5.0,   3.0,  1.0,  0.5,  2.5,  100.0, 1.0])
        locs   = np.array([0.0,  0.0,  1.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  -1.0,  0.0,  0.0,  0.5,  0.0,   0.0])
        scales = np.array([1.0,  1.0,  2.0,  1.0,  1.0,  1.0,  1.0,  1.0,  1.0,   4.0,  1.0,  1.0,  7.0,  1.0,   1.0])
        outs = np.array([rl.beta.pdf(x, a, b, loc, scale) for (x, a, b, loc, scale) in zip(xs, aa, bb, locs, scales)])
        refs = sc.beta.pdf(xs, aa, bb, locs, scales)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))

    def test_02(self):
        rng    = np.random.RandomState(42)
        aa     = rng.uniform(0.01, 100.0, 1000)
        bb     = rng.uniform(0.01, 100.0, 1000)
        locs   = rng.uniform(-100.0, 100.0, 1000)
        scales = rng.uniform(0.01, 100.0, 1000)
        xs     = locs + scales * rng.uniform(0.0, 1.0, 1000)
        outs = np.array([rl.beta.pdf(x, a, b, loc, scale) for (x, a, b, loc, scale) in zip(xs, aa, bb, locs, scales)])
        refs = sc.beta.pdf(xs, aa, bb, loc=locs, scale=scales)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))

    def test_03(self):
        xs     = np.array([1e-300, 1e-300, 0.5,  0.5,    1 - 1e-15, 1e-15, 0.5,   0.5,    0.5,   0.5])
        aa     = np.array([1e-3,   2.0,    1e-3, 1e3,    2.0,       2.0,   1e4,   1e-4,   500.0, 1e-6])
        bb     = np.array([1e-3,   2.0,    1e-3, 1e3,    5.0,       5.0,   1e4,   1e-4,   500.0, 1e-6])
        locs   = np.array([0.0,    0.0,    0.0,  0.0,    0.0,       0.0,   0.0,   0.0,    0.0,   0.0])
        scales = np.array([1.0,    1.0,    1.0,  1.0,    1.0,       1.0,   1.0,   1.0,    1.0,   1.0])
        outs = np.array([rl.beta.pdf(x, a, b, loc, scale) for (x, a, b, loc, scale) in zip(xs, aa, bb, locs, scales)])
        refs = sc.beta.pdf(xs, aa, bb, loc=locs, scale=scales)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
        # Outside the support: f(x) = 0
        assert rl.beta.pdf(-1.0, 2.0, 3.0) == 0.0
        assert rl.beta.pdf(2.0, 2.0, 3.0) == 0.0
        assert rl.beta.pdf(0.5, 2.0, 3.0, 1.0, 1.0) == 0.0
        assert rl.beta.pdf(2.5, 2.0, 3.0, 1.0, 1.0) == 0.0
        # Lower boundary x = loc: +inf for a < 1, b/scale for a = 1, 0 for a > 1
        assert rl.beta.pdf(0.0, 0.5, 3.0) == float('inf')
        assert rl.beta.pdf(1.0, 0.5, 3.0, 1.0, 2.0) == float('inf')
        assert rl.beta.pdf(0.0, 1.0, 3.0) == pytest.approx(3.0, abs=abs_thresh, rel=rel_thresh)
        assert rl.beta.pdf(1.0, 1.0, 3.0, 1.0, 2.0) == pytest.approx(1.5, abs=abs_thresh, rel=rel_thresh)
        assert rl.beta.pdf(0.0, 2.0, 3.0) == 0.0
        # Upper boundary x = loc + scale: +inf for b < 1, a/scale for b = 1, 0 for b > 1
        assert rl.beta.pdf(1.0, 3.0, 0.5) == float('inf')
        assert rl.beta.pdf(3.0, 3.0, 0.5, 1.0, 2.0) == float('inf')
        assert rl.beta.pdf(1.0, 3.0, 1.0) == pytest.approx(3.0, abs=abs_thresh, rel=rel_thresh)
        assert rl.beta.pdf(3.0, 3.0, 1.0, 1.0, 2.0) == pytest.approx(1.5, abs=abs_thresh, rel=rel_thresh)
        assert rl.beta.pdf(1.0, 3.0, 2.0) == 0.0
        # a = b = 1 is the uniform density on the support
        assert rl.beta.pdf(0.3, 1.0, 1.0) == 1.0
        assert rl.beta.pdf(1.6, 1.0, 1.0, 1.0, 2.0) == 0.5
        # Symmetry: f(z | a, b) = f(1 - z | b, a)
        assert rl.beta.pdf(0.3, 2.0, 5.0) == pytest.approx(
            rl.beta.pdf(0.7, 5.0, 2.0), abs=abs_thresh, rel=rel_thresh)
        # Degenerate scale = +inf
        assert rl.beta.pdf(1.0, 2.0, 3.0, 0.0, float('inf')) == 0.0

    def test_04(self):
        for x in [float('inf'), float('-inf'), float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.beta.pdf(x, 2.0, 3.0, 0.0, 1.0)

    def test_05(self):
        for a in [0.0, -1.0, -5.0, float('inf'), float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.beta.pdf(0.5, a, 3.0, 0.0, 1.0)

    def test_06(self):
        for b in [0.0, -1.0, -5.0, float('inf'), float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.beta.pdf(0.5, 2.0, b, 0.0, 1.0)

    def test_07(self):
        for loc in [float('inf'), float('-inf'), float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.beta.pdf(0.5, 2.0, 3.0, loc, 1.0)

    def test_08(self):
        for scale in [0.0, -1.0, -0.5, float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.beta.pdf(0.5, 2.0, 3.0, 0.0, scale)

    def test_09(self):
        # Multiple Polars Series
        assert rl.beta.pdf(pl.Series([0.25, 0.75]), 2.0, 3.0).to_list() == [
            rl.beta.pdf(0.25, 2.0, 3.0), rl.beta.pdf(0.75, 2.0, 3.0)
        ]
        assert rl.beta.pdf(0.5, pl.Series([1.0, 5.0]), 3.0).to_list() == [
            rl.beta.pdf(0.5, 1.0, 3.0), rl.beta.pdf(0.5, 5.0, 3.0)
        ]
        assert rl.beta.pdf(0.5, 2.0, pl.Series([1.0, 5.0])).to_list() == [
            rl.beta.pdf(0.5, 2.0, 1.0), rl.beta.pdf(0.5, 2.0, 5.0)
        ]
        assert rl.beta.pdf(pl.Series([0.25, 0.75]), pl.Series([1.0, 5.0]), pl.Series([2.0, 3.0]),
                           pl.Series([0.0, 0.0]), pl.Series([1.0, 1.0])).to_list() == [
            rl.beta.pdf(0.25, 1.0, 2.0, 0.0, 1.0), rl.beta.pdf(0.75, 5.0, 3.0, 0.0, 1.0)
        ]

        # A length-1 Series broadcasts like a scalar
        assert rl.beta.pdf(pl.Series([0.25, 0.75]), pl.Series([2.0]), 3.0).to_list() == [
            rl.beta.pdf(0.25, 2.0, 3.0), rl.beta.pdf(0.75, 2.0, 3.0)
        ]

        # The result is Float64 and named after the first Series argument
        assert rl.beta.pdf(pl.Series("x", [0.25, 0.75]), 2.0, 3.0).name == "x"
        assert rl.beta.pdf(0.5, pl.Series("a", [1.0, 5.0]), 3.0).name == "a"
        assert rl.beta.pdf(0.5, 2.0, pl.Series("b", [1.0, 5.0])).name == "b"
        assert rl.beta.pdf(pl.Series([0.25, 0.75]), 2.0, 3.0).dtype == pl.Float64

        # An integer column is cast to Float64, it is not rejected
        assert rl.beta.pdf(0.5, pl.Series([1, 2]), 3.0).to_list() == [
            rl.beta.pdf(0.5, 1.0, 3.0), rl.beta.pdf(0.5, 2.0, 3.0)
        ]

        # A DataFrame column is just a Series
        frame = pl.DataFrame({"x": [0.25, 0.75], "a": [1.0, 5.0], "b": [2.0, 3.0]})
        assert rl.beta.pdf(frame["x"], frame["a"], frame["b"]).to_list() == [
            rl.beta.pdf(0.25, 1.0, 2.0), rl.beta.pdf(0.75, 5.0, 3.0)
        ]

        # Input Violations
        assert rl.beta.pdf(pl.Series([0.5, None]), 2.0, 3.0).to_list()[1] is None
        assert rl.beta.pdf(0.5, pl.Series([2.0, None]), 3.0).to_list()[1] is None
        assert rl.beta.pdf(0.5, 2.0, pl.Series([3.0, None])).to_list()[1] is None
        assert rl.beta.pdf(0.5, 2.0, 3.0, pl.Series([0.0, None])).to_list()[1] is None
        assert rl.beta.pdf(0.5, 2.0, 3.0, 0.0, pl.Series([1.0, None])).to_list()[1] is None
        assert all(x is None for x in rl.beta.pdf(pl.Series([None, None]), 2.0, 3.0).to_list())
        assert rl.beta.pdf(pl.Series([0.5, float("inf")]), 2.0, 3.0).to_list()[1] is None      # x not finite
        assert rl.beta.pdf(pl.Series([0.5, float("nan")]), 2.0, 3.0).to_list()[1] is None      # x not finite
        assert rl.beta.pdf(0.5, pl.Series([2.0, 0.0]), 3.0).to_list()[1] is None               # a <= 0
        assert rl.beta.pdf(0.5, pl.Series([2.0, -1.0]), 3.0).to_list()[1] is None              # a <= 0
        assert rl.beta.pdf(0.5, pl.Series([2.0, float("inf")]), 3.0).to_list()[1] is None      # a not finite
        assert rl.beta.pdf(0.5, 2.0, pl.Series([3.0, 0.0])).to_list()[1] is None               # b <= 0
        assert rl.beta.pdf(0.5, 2.0, pl.Series([3.0, float("inf")])).to_list()[1] is None      # b not finite
        assert rl.beta.pdf(0.5, 2.0, 3.0, pl.Series([0.0, float("inf")])).to_list()[1] is None # loc not finite
        assert rl.beta.pdf(0.5, 2.0, 3.0, 0.0, pl.Series([1.0, 0.0])).to_list()[1] is None     # scale <= 0
        assert rl.beta.pdf(0.5, 2.0, 3.0, 0.0, pl.Series([1.0, float("nan")])).to_list()[1] is None

        # `scale = +inf` is a value, not a violation: the density flattens onto 0
        assert rl.beta.pdf(0.5, 2.0, 3.0, 0.0, pl.Series([float("inf")])).to_list() == [0.0]

        # Outside the support is a value, not a violation
        assert rl.beta.pdf(pl.Series([-1.0, 0.5, 2.0]), 2.0, 3.0).to_list()[0] == 0.0
        assert rl.beta.pdf(pl.Series([-1.0, 0.5, 2.0]), 2.0, 3.0).to_list()[2] == 0.0

        # The scalar path stays strict where the Series path nulls
        with pytest.raises(Exception):
            rl.beta.pdf(0.5, 0.0, 3.0)

        # Length of inputs mismatch
        with pytest.raises(ValueError, match="lengths don't match"):
            rl.beta.pdf(pl.Series([0.1, 0.5, 0.9]), pl.Series([1.0, 5.0]), 3.0)

    def test_10(self):
        data = {"x": [0.25, 0.75], "a": [1.0, 5.0], "b": [2.0, 3.0], "loc": [0.0, -1.0], "scale": [1.0, 2.0]}
        want = [rl.beta.pdf(0.25, 1.0, 2.0, 0.0, 1.0), rl.beta.pdf(0.75, 5.0, 3.0, -1.0, 2.0)]

        # Polars DataFrame
        out = pl.DataFrame(data).with_columns(
            result = expr.stats.beta.pdf("x", "a", "b", "loc", "scale"))
        assert out.columns == ["x", "a", "b", "loc", "scale", "result"]
        assert out["result"].dtype == pl.Float64
        assert out["result"].to_list() == want

        # Polars LazyFrame
        assert (pl.LazyFrame(data)
            .select(result = expr.stats.beta.pdf(pl.col("x"), pl.col("a"), pl.col("b"), pl.col("loc"), pl.col("scale")))
            .collect())["result"].to_list() == want

        # Literals broadcast against columns
        assert (pl.LazyFrame({"x": [0.25, 0.75]})
            .select(result = expr.stats.beta.pdf("x", 2.0, 3.0))
            .collect())["result"].to_list() == [rl.beta.pdf(0.25, 2.0, 3.0), rl.beta.pdf(0.75, 2.0, 3.0)]

        # `loc` and `scale` default to 0 and 1 and are broadcastable per row
        assert (pl.LazyFrame({"x": [0.25, 1.25], "loc": [0.0, 1.0]})
            .select(result = expr.stats.beta.pdf("x", 2.0, 3.0, "loc"))
            .collect())["result"].to_list() == [rl.beta.pdf(0.25, 2.0, 3.0), rl.beta.pdf(1.25, 2.0, 3.0, 1.0)]

        # A bad row nulls that row rather than aborting the query
        assert (pl.LazyFrame({"x": [0.25, float("inf"), None]})
            .select(result = expr.stats.beta.pdf("x", 2.0, 3.0))
            .collect())["result"].to_list() == [rl.beta.pdf(0.25, 2.0, 3.0), None, None]
        assert (pl.LazyFrame({"a": [2.0, 0.0, -1.0, None]})
            .select(result = expr.stats.beta.pdf(0.5, "a", 3.0))
            .collect())["result"].to_list() == [rl.beta.pdf(0.5, 2.0, 3.0), None, None, None]
        assert (pl.LazyFrame({"b": [3.0, 0.0, None]})
            .select(result = expr.stats.beta.pdf(0.5, 2.0, "b"))
            .collect())["result"].to_list() == [rl.beta.pdf(0.5, 2.0, 3.0), None, None]
        assert (pl.LazyFrame({"scale": [1.0, 0.0, float("nan")]})
            .select(result = expr.stats.beta.pdf(0.5, 2.0, 3.0, 0.0, "scale"))
            .collect())["result"].to_list() == [rl.beta.pdf(0.5, 2.0, 3.0), None, None]

        # The streaming engine agrees with the in-memory one
        lf = pl.LazyFrame({"x": [i / 200 for i in range(200)]}) \
            .select(result = expr.stats.beta.pdf("x", 2.0, 3.0))
        assert lf.collect(engine="streaming")["result"].to_list() == \
               lf.collect(engine="in-memory")["result"].to_list()

#-----------------------------------------------------------------------------#
# ---- BETA.CDF(x, a, b, loc, scale)
#-----------------------------------------------------------------------------#
class TestBetaCDF:
    def test_01(self):
        xs     = np.array([0.5,  0.25, 1.5,  0.1,  0.9,  0.5,  0.75, 0.02, 0.999, -0.5, 0.0,  1.0,  3.3,  0.5,   0.2])
        aa     = np.array([2.0,  0.5,  2.0,  1.0,  5.0,  1.0,  3.0,  0.25, 2.0,   2.0,  2.0,  0.5,  4.0,  100.0, 3.0])
        bb     = np.array([3.0,  0.5,  3.0,  1.0,  2.0,  3.0,  3.0,  7.7,  5.0,   3.0,  1.0,  0.5,  2.5,  100.0, 1.0])
        locs   = np.array([0.0,  0.0,  1.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  -1.0,  0.0,  0.0,  0.5,  0.0,   0.0])
        scales = np.array([1.0,  1.0,  2.0,  1.0,  1.0,  1.0,  1.0,  1.0,  1.0,   4.0,  1.0,  1.0,  7.0,  1.0,   1.0])
        outs = np.array([rl.beta.cdf(x, a, b, loc, scale) for (x, a, b, loc, scale) in zip(xs, aa, bb, locs, scales)])
        refs = sc.beta.cdf(xs, aa, bb, loc=locs, scale=scales)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))

    def test_02(self):
        rng    = np.random.RandomState(101)
        aa     = rng.uniform(0.01, 100.0, 1000)
        bb     = rng.uniform(0.01, 100.0, 1000)
        locs   = rng.uniform(-100.0, 100.0, 1000)
        scales = rng.uniform(0.01, 100.0, 1000)
        xs     = locs + scales * rng.uniform(-0.1, 1.1, 1000)
        outs = np.array([rl.beta.cdf(x, a, b, loc, scale) for (x, a, b, loc, scale) in zip(xs, aa, bb, locs, scales)])
        refs = sc.beta.cdf(xs, aa, bb, loc=locs, scale=scales)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))

    def test_03(self):
        xs     = np.array([1e-300, 1e-10, 0.5,  0.5,  1 - 1e-12, 1e-12, 0.5,   0.5,   0.5,   0.5])
        aa     = np.array([2.0,    2.0,   1e-3, 1e3,  2.0,       2.0,   1e4,   1e-4,  500.0, 1e-6])
        bb     = np.array([3.0,    3.0,   1e-3, 1e3,  5.0,       5.0,   1e4,   1e-4,  500.0, 1e-6])
        locs   = np.array([0.0,    0.0,   0.0,  0.0,  0.0,       0.0,   0.0,   0.0,   0.0,   0.0])
        scales = np.array([1.0,    1.0,   1.0,  1.0,  1.0,       1.0,   1.0,   1.0,   1.0,   1.0])
        outs = np.array([rl.beta.cdf(x, a, b, loc, scale) for (x, a, b, loc, scale) in zip(xs, aa, bb, locs, scales)])
        refs = sc.beta.cdf(xs, aa, bb, loc=locs, scale=scales)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
        # Complement relationship with the survival function
        assert rl.beta.cdf(0.3, 2.0, 5.0) == pytest.approx(1.0 - rl.beta.sf(0.3, 2.0, 5.0), abs=abs_thresh, rel=rel_thresh)
        # At/below the lower support F(x) = 0, at/above the upper support F(x) = 1
        assert rl.beta.cdf(0.0, 2.0, 3.0) == 0.0
        assert rl.beta.cdf(-5.0, 2.0, 3.0) == 0.0
        assert rl.beta.cdf(1.0, 2.0, 3.0) == 1.0
        assert rl.beta.cdf(5.0, 2.0, 3.0) == 1.0
        assert rl.beta.cdf(1.0, 2.0, 3.0, 1.0, 2.0) == 0.0
        assert rl.beta.cdf(3.0, 2.0, 3.0, 1.0, 2.0) == 1.0
        # a = b = 1 is the uniform CDF on the support
        assert rl.beta.cdf(0.3, 1.0, 1.0) == pytest.approx(0.3, abs=abs_thresh, rel=rel_thresh)
        # Symmetry: F(z | a, b) = 1 - F(1 - z | b, a)
        assert rl.beta.cdf(0.3, 2.0, 5.0) == pytest.approx(
            1.0 - rl.beta.cdf(0.7, 5.0, 2.0), abs=abs_thresh, rel=rel_thresh)
        # Degenerate scale = +inf collapses to the lower support (z = 0)
        assert rl.beta.cdf(1.0, 2.0, 3.0, 0.0, float('inf')) == 0.0

    def test_04(self):
        for x in [float('inf'), float('-inf'), float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.beta.cdf(x, 2.0, 3.0, 0.0, 1.0)

    def test_05(self):
        for a in [0.0, -1.0, -5.0, float('inf'), float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.beta.cdf(0.5, a, 3.0, 0.0, 1.0)

    def test_06(self):
        for b in [0.0, -1.0, -5.0, float('inf'), float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.beta.cdf(0.5, 2.0, b, 0.0, 1.0)

    def test_07(self):
        for loc in [float('inf'), float('-inf'), float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.beta.cdf(0.5, 2.0, 3.0, loc, 1.0)

    def test_08(self):
        for scale in [0.0, -1.0, -0.5, float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.beta.cdf(0.5, 2.0, 3.0, 0.0, scale)

    def test_09(self):
        # Multiple Polars Series
        assert rl.beta.cdf(pl.Series([0.25, 0.75]), 2.0, 3.0).to_list() == [
            rl.beta.cdf(0.25, 2.0, 3.0), rl.beta.cdf(0.75, 2.0, 3.0)
        ]
        assert rl.beta.cdf(0.5, pl.Series([1.0, 5.0]), 3.0).to_list() == [
            rl.beta.cdf(0.5, 1.0, 3.0), rl.beta.cdf(0.5, 5.0, 3.0)
        ]
        assert rl.beta.cdf(0.5, 2.0, pl.Series([1.0, 5.0])).to_list() == [
            rl.beta.cdf(0.5, 2.0, 1.0), rl.beta.cdf(0.5, 2.0, 5.0)
        ]
        assert rl.beta.cdf(pl.Series([0.25, 0.75]), pl.Series([1.0, 5.0]), pl.Series([2.0, 3.0]),
                           pl.Series([0.0, 0.0]), pl.Series([1.0, 1.0])).to_list() == [
            rl.beta.cdf(0.25, 1.0, 2.0, 0.0, 1.0), rl.beta.cdf(0.75, 5.0, 3.0, 0.0, 1.0)
        ]

        # A length-1 Series broadcasts like a scalar
        assert rl.beta.cdf(pl.Series([0.25, 0.75]), pl.Series([2.0]), 3.0).to_list() == [
            rl.beta.cdf(0.25, 2.0, 3.0), rl.beta.cdf(0.75, 2.0, 3.0)
        ]

        # The result is Float64 and named after the first Series argument
        assert rl.beta.cdf(pl.Series("x", [0.25, 0.75]), 2.0, 3.0).name == "x"
        assert rl.beta.cdf(0.5, pl.Series("a", [1.0, 5.0]), 3.0).name == "a"
        assert rl.beta.cdf(pl.Series([0.25, 0.75]), 2.0, 3.0).dtype == pl.Float64

        # `cdf` and `sf` still sum to 1 across a Series
        s = pl.Series([0.1, 0.5, 0.9])
        assert (rl.beta.cdf(s, 2.0, 3.0) + rl.beta.sf(s, 2.0, 3.0)).to_list() == pytest.approx(
            [1.0, 1.0, 1.0], abs=abs_thresh, rel=rel_thresh)

        # Input Violations
        assert rl.beta.cdf(pl.Series([0.5, None]), 2.0, 3.0).to_list()[1] is None
        assert rl.beta.cdf(0.5, pl.Series([2.0, None]), 3.0).to_list()[1] is None
        assert rl.beta.cdf(0.5, 2.0, pl.Series([3.0, None])).to_list()[1] is None
        assert rl.beta.cdf(0.5, 2.0, 3.0, pl.Series([0.0, None])).to_list()[1] is None
        assert rl.beta.cdf(0.5, 2.0, 3.0, 0.0, pl.Series([1.0, None])).to_list()[1] is None
        assert all(x is None for x in rl.beta.cdf(pl.Series([None, None]), 2.0, 3.0).to_list())
        assert rl.beta.cdf(pl.Series([0.5, float("inf")]), 2.0, 3.0).to_list()[1] is None      # x not finite
        assert rl.beta.cdf(pl.Series([0.5, float("nan")]), 2.0, 3.0).to_list()[1] is None      # x not finite
        assert rl.beta.cdf(0.5, pl.Series([2.0, 0.0]), 3.0).to_list()[1] is None               # a <= 0
        assert rl.beta.cdf(0.5, pl.Series([2.0, float("inf")]), 3.0).to_list()[1] is None      # a not finite
        assert rl.beta.cdf(0.5, 2.0, pl.Series([3.0, -1.0])).to_list()[1] is None              # b <= 0
        assert rl.beta.cdf(0.5, 2.0, 3.0, pl.Series([0.0, float("inf")])).to_list()[1] is None # loc not finite
        assert rl.beta.cdf(0.5, 2.0, 3.0, 0.0, pl.Series([1.0, -1.0])).to_list()[1] is None    # scale <= 0
        assert rl.beta.cdf(0.5, 2.0, 3.0, 0.0, pl.Series([1.0, float("nan")])).to_list()[1] is None

        # `scale = +inf` is a value, not a violation: the whole mass moves right
        assert rl.beta.cdf(0.5, 2.0, 3.0, 0.0, pl.Series([float("inf")])).to_list() == [0.0]

        # Outside the support is a value, not a violation
        assert rl.beta.cdf(pl.Series([-1.0, 0.5, 2.0]), 2.0, 3.0).to_list()[0] == 0.0
        assert rl.beta.cdf(pl.Series([-1.0, 0.5, 2.0]), 2.0, 3.0).to_list()[2] == 1.0

        # The scalar path stays strict where the Series path nulls
        with pytest.raises(Exception):
            rl.beta.cdf(0.5, 0.0, 3.0)

        # Length of inputs mismatch
        with pytest.raises(ValueError, match="lengths don't match"):
            rl.beta.cdf(pl.Series([0.1, 0.5, 0.9]), pl.Series([1.0, 5.0]), 3.0)

    def test_10(self):
        data = {"x": [0.25, 0.75], "a": [1.0, 5.0], "b": [2.0, 3.0], "loc": [0.0, -1.0], "scale": [1.0, 2.0]}
        want = [rl.beta.cdf(0.25, 1.0, 2.0, 0.0, 1.0), rl.beta.cdf(0.75, 5.0, 3.0, -1.0, 2.0)]

        # Polars DataFrame
        out = pl.DataFrame(data).with_columns(
            result = expr.stats.beta.cdf("x", "a", "b", "loc", "scale"))
        assert out.columns == ["x", "a", "b", "loc", "scale", "result"]
        assert out["result"].dtype == pl.Float64
        assert out["result"].to_list() == want

        # Polars LazyFrame
        assert (pl.LazyFrame(data)
            .select(result = expr.stats.beta.cdf(pl.col("x"), pl.col("a"), pl.col("b"), pl.col("loc"), pl.col("scale")))
            .collect())["result"].to_list() == want

        # Literals broadcast against columns
        assert (pl.LazyFrame({"x": [0.25, 0.75]})
            .select(result = expr.stats.beta.cdf("x", 2.0, 3.0))
            .collect())["result"].to_list() == [rl.beta.cdf(0.25, 2.0, 3.0), rl.beta.cdf(0.75, 2.0, 3.0)]

        # `cdf` is non-decreasing along a column
        out = (pl.LazyFrame({"x": [i / 100 for i in range(101)]})
            .select(result = expr.stats.beta.cdf("x", 2.0, 3.0))
            .collect())["result"].to_list()
        assert all(b >= a for a, b in zip(out, out[1:]))

        # `cdf + sf == 1` inside a single query
        out = (pl.LazyFrame({"x": [0.1, 0.5, 0.9]})
            .select(total = expr.stats.beta.cdf("x", 2.0, 3.0) + expr.stats.beta.sf("x", 2.0, 3.0))
            .collect())["total"].to_list()
        assert out == pytest.approx([1.0, 1.0, 1.0], abs=abs_thresh, rel=rel_thresh)

        # A bad row nulls that row rather than aborting the query
        assert (pl.LazyFrame({"x": [0.25, float("inf"), None]})
            .select(result = expr.stats.beta.cdf("x", 2.0, 3.0))
            .collect())["result"].to_list() == [rl.beta.cdf(0.25, 2.0, 3.0), None, None]

        # The streaming engine agrees with the in-memory one
        lf = pl.LazyFrame({"x": [i / 200 for i in range(200)]}) \
            .select(result = expr.stats.beta.cdf("x", 2.0, 3.0))
        assert lf.collect(engine="streaming")["result"].to_list() == \
               lf.collect(engine="in-memory")["result"].to_list()

#-----------------------------------------------------------------------------#
# ---- BETA.SF(x, a, b, loc, scale)
#-----------------------------------------------------------------------------#
class TestBetaSF:
    def test_01(self):
        xs     = np.array([0.5,  0.25, 1.5,  0.1,  0.9,  0.5,  0.75, 0.02, 0.999, -0.5, 0.0,  1.0,  3.3,  0.5,   0.2])
        aa     = np.array([2.0,  0.5,  2.0,  1.0,  5.0,  1.0,  3.0,  0.25, 2.0,   2.0,  2.0,  0.5,  4.0,  100.0, 3.0])
        bb     = np.array([3.0,  0.5,  3.0,  1.0,  2.0,  3.0,  3.0,  7.7,  5.0,   3.0,  1.0,  0.5,  2.5,  100.0, 1.0])
        locs   = np.array([0.0,  0.0,  1.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  -1.0,  0.0,  0.0,  0.5,  0.0,   0.0])
        scales = np.array([1.0,  1.0,  2.0,  1.0,  1.0,  1.0,  1.0,  1.0,  1.0,   4.0,  1.0,  1.0,  7.0,  1.0,   1.0])
        outs = np.array([rl.beta.sf(x, a, b, loc, scale) for (x, a, b, loc, scale) in zip(xs, aa, bb, locs, scales)])
        refs = sc.beta.sf(xs, aa, bb, loc=locs, scale=scales)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))

    def test_02(self):
        rng    = np.random.RandomState(202)
        aa     = rng.uniform(0.01, 100.0, 1000)
        bb     = rng.uniform(0.01, 100.0, 1000)
        locs   = rng.uniform(-100.0, 100.0, 1000)
        scales = rng.uniform(0.01, 100.0, 1000)
        xs     = locs + scales * rng.uniform(-0.1, 1.1, 1000)
        outs = np.array([rl.beta.sf(x, a, b, loc, scale) for (x, a, b, loc, scale) in zip(xs, aa, bb, locs, scales)])
        refs = sc.beta.sf(xs, aa, bb, loc=locs, scale=scales)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))

    def test_03(self):
        xs     = np.array([1 - 1e-12, 1 - 1e-15, 0.9999, 0.5,  0.5,  1e-12, 0.5,   0.5,   0.5,   0.5])
        aa     = np.array([2.0,       2.0,       5.0,    1e-3, 1e3,  2.0,   1e4,   1e-4,  500.0, 1e-6])
        bb     = np.array([3.0,       3.0,       2.0,    1e-3, 1e3,  5.0,   1e4,   1e-4,  500.0, 1e-6])
        locs   = np.array([0.0,       0.0,       0.0,    0.0,  0.0,  0.0,   0.0,   0.0,   0.0,   0.0])
        scales = np.array([1.0,       1.0,       1.0,    1.0,  1.0,  1.0,   1.0,   1.0,   1.0,   1.0])
        outs = np.array([rl.beta.sf(x, a, b, loc, scale) for (x, a, b, loc, scale) in zip(xs, aa, bb, locs, scales)])
        refs = sc.beta.sf(xs, aa, bb, loc=locs, scale=scales)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
        # The deep upper tail is where `betaincc` earns its keep: `1 - cdf` would be 0
        assert rl.beta.sf(1 - 1e-12, 2.0, 3.0) > 0.0
        # At/below the lower support S(x) = 1, at/above the upper support S(x) = 0
        assert rl.beta.sf(0.0, 2.0, 3.0) == 1.0
        assert rl.beta.sf(-5.0, 2.0, 3.0) == 1.0
        assert rl.beta.sf(1.0, 2.0, 3.0) == 0.0
        assert rl.beta.sf(5.0, 2.0, 3.0) == 0.0
        assert rl.beta.sf(1.0, 2.0, 3.0, 1.0, 2.0) == 1.0
        assert rl.beta.sf(3.0, 2.0, 3.0, 1.0, 2.0) == 0.0
        # Symmetry: S(z | a, b) = F(1 - z | b, a)
        assert rl.beta.sf(0.3, 2.0, 5.0) == pytest.approx(
            rl.beta.cdf(0.7, 5.0, 2.0), abs=abs_thresh, rel=rel_thresh)
        # Degenerate scale = +inf collapses to the lower support (z = 0)
        assert rl.beta.sf(1.0, 2.0, 3.0, 0.0, float('inf')) == 1.0

    def test_04(self):
        for x in [float('inf'), float('-inf'), float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.beta.sf(x, 2.0, 3.0, 0.0, 1.0)

    def test_05(self):
        for a in [0.0, -1.0, -5.0, float('inf'), float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.beta.sf(0.5, a, 3.0, 0.0, 1.0)

    def test_06(self):
        for b in [0.0, -1.0, -5.0, float('inf'), float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.beta.sf(0.5, 2.0, b, 0.0, 1.0)

    def test_07(self):
        for loc in [float('inf'), float('-inf'), float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.beta.sf(0.5, 2.0, 3.0, loc, 1.0)

    def test_08(self):
        for scale in [0.0, -1.0, -0.5, float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.beta.sf(0.5, 2.0, 3.0, 0.0, scale)

    def test_09(self):
        # Multiple Polars Series
        assert rl.beta.sf(pl.Series([0.25, 0.75]), 2.0, 3.0).to_list() == [
            rl.beta.sf(0.25, 2.0, 3.0), rl.beta.sf(0.75, 2.0, 3.0)
        ]
        assert rl.beta.sf(0.5, pl.Series([1.0, 5.0]), 3.0).to_list() == [
            rl.beta.sf(0.5, 1.0, 3.0), rl.beta.sf(0.5, 5.0, 3.0)
        ]
        assert rl.beta.sf(0.5, 2.0, pl.Series([1.0, 5.0])).to_list() == [
            rl.beta.sf(0.5, 2.0, 1.0), rl.beta.sf(0.5, 2.0, 5.0)
        ]

        # A length-1 Series broadcasts like a scalar
        assert rl.beta.sf(pl.Series([0.25, 0.75]), pl.Series([2.0]), 3.0).to_list() == [
            rl.beta.sf(0.25, 2.0, 3.0), rl.beta.sf(0.75, 2.0, 3.0)
        ]

        # The result is Float64 and named after the first Series argument
        assert rl.beta.sf(pl.Series("x", [0.25, 0.75]), 2.0, 3.0).name == "x"
        assert rl.beta.sf(0.5, pl.Series("a", [1.0, 5.0]), 3.0).name == "a"
        assert rl.beta.sf(pl.Series([0.25, 0.75]), 2.0, 3.0).dtype == pl.Float64

        # Input Violations
        assert rl.beta.sf(pl.Series([0.5, None]), 2.0, 3.0).to_list()[1] is None
        assert rl.beta.sf(0.5, pl.Series([2.0, None]), 3.0).to_list()[1] is None
        assert rl.beta.sf(0.5, 2.0, pl.Series([3.0, None])).to_list()[1] is None
        assert rl.beta.sf(0.5, 2.0, 3.0, pl.Series([0.0, None])).to_list()[1] is None
        assert rl.beta.sf(0.5, 2.0, 3.0, 0.0, pl.Series([1.0, None])).to_list()[1] is None
        assert all(x is None for x in rl.beta.sf(pl.Series([None, None]), 2.0, 3.0).to_list())
        assert rl.beta.sf(pl.Series([0.5, float("inf")]), 2.0, 3.0).to_list()[1] is None      # x not finite
        assert rl.beta.sf(0.5, pl.Series([2.0, 0.0]), 3.0).to_list()[1] is None               # a <= 0
        assert rl.beta.sf(0.5, 2.0, pl.Series([3.0, 0.0])).to_list()[1] is None               # b <= 0
        assert rl.beta.sf(0.5, 2.0, 3.0, pl.Series([0.0, float("inf")])).to_list()[1] is None # loc not finite
        assert rl.beta.sf(0.5, 2.0, 3.0, 0.0, pl.Series([1.0, 0.0])).to_list()[1] is None     # scale <= 0

        # `scale = +inf` is a value, not a violation
        assert rl.beta.sf(0.5, 2.0, 3.0, 0.0, pl.Series([float("inf")])).to_list() == [1.0]

        # Outside the support is a value, not a violation
        assert rl.beta.sf(pl.Series([-1.0, 0.5, 2.0]), 2.0, 3.0).to_list()[0] == 1.0
        assert rl.beta.sf(pl.Series([-1.0, 0.5, 2.0]), 2.0, 3.0).to_list()[2] == 0.0

        # The scalar path stays strict where the Series path nulls
        with pytest.raises(Exception):
            rl.beta.sf(0.5, 0.0, 3.0)

        # Length of inputs mismatch
        with pytest.raises(ValueError, match="lengths don't match"):
            rl.beta.sf(pl.Series([0.1, 0.5, 0.9]), pl.Series([1.0, 5.0]), 3.0)

    def test_10(self):
        data = {"x": [0.25, 0.75], "a": [1.0, 5.0], "b": [2.0, 3.0], "loc": [0.0, -1.0], "scale": [1.0, 2.0]}
        want = [rl.beta.sf(0.25, 1.0, 2.0, 0.0, 1.0), rl.beta.sf(0.75, 5.0, 3.0, -1.0, 2.0)]

        # Polars DataFrame
        out = pl.DataFrame(data).with_columns(
            result = expr.stats.beta.sf("x", "a", "b", "loc", "scale"))
        assert out.columns == ["x", "a", "b", "loc", "scale", "result"]
        assert out["result"].dtype == pl.Float64
        assert out["result"].to_list() == want

        # Polars LazyFrame
        assert (pl.LazyFrame(data)
            .select(result = expr.stats.beta.sf(pl.col("x"), pl.col("a"), pl.col("b"), pl.col("loc"), pl.col("scale")))
            .collect())["result"].to_list() == want

        # `sf` is non-increasing along a column
        out = (pl.LazyFrame({"x": [i / 100 for i in range(101)]})
            .select(result = expr.stats.beta.sf("x", 2.0, 3.0))
            .collect())["result"].to_list()
        assert all(b <= a for a, b in zip(out, out[1:]))

        # A bad row nulls that row rather than aborting the query
        assert (pl.LazyFrame({"x": [0.25, float("inf"), None]})
            .select(result = expr.stats.beta.sf("x", 2.0, 3.0))
            .collect())["result"].to_list() == [rl.beta.sf(0.25, 2.0, 3.0), None, None]

        # The streaming engine agrees with the in-memory one
        lf = pl.LazyFrame({"x": [i / 200 for i in range(200)]}) \
            .select(result = expr.stats.beta.sf("x", 2.0, 3.0))
        assert lf.collect(engine="streaming")["result"].to_list() == \
               lf.collect(engine="in-memory")["result"].to_list()

#-----------------------------------------------------------------------------#
# ---- BETA.PPF(q, a, b, loc, scale)
#-----------------------------------------------------------------------------#
class TestBetaPPF:
    def test_01(self):
        qs     = np.array([0.5,  0.95, 0.05, 0.99, 0.5,  0.975, 0.5,  0.9,  0.1,  0.5,   0.5,   0.025, 0.5,  0.995, 0.5])
        aa     = np.array([2.0,  1.0,  3.0,  10.0, 2.0,  4.0,   2.5,  7.7,  0.5,  20.0,  100.0, 2.0,   5.0,  15.0,  0.05])
        bb     = np.array([3.0,  1.0,  2.0,  0.5,  3.0,  4.0,   0.75, 1.0,  0.5,  1.0,   100.0, 3.0,   5.0,  2.0,   0.05])
        locs   = np.array([0.0,  0.0,  0.0,  0.0,  1.0,  0.0,   0.0,  0.0,  0.0,  0.0,   0.0,   5.0,   0.5,  0.0,   1000.0])
        scales = np.array([1.0,  1.0,  1.0,  1.0,  2.0,  0.5,   1.0,  1.0,  3.0,  1.0,   1.0,   2.0,   1.7,  4.0,   100.0])
        outs = np.array([rl.beta.ppf(q, a, b, loc, scale) for (q, a, b, loc, scale) in zip(qs, aa, bb, locs, scales)])
        refs = sc.beta.ppf(qs, aa, bb, loc=locs, scale=scales)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))

    def test_02(self):
        rng    = np.random.RandomState(303)
        qs     = rng.uniform(0.00001, 0.99999, 1000)
        aa     = rng.uniform(0.01, 100.0, 1000)
        bb     = rng.uniform(0.01, 100.0, 1000)
        locs   = rng.uniform(-100.0, 100.0, 1000)
        scales = rng.uniform(0.01, 100.0, 1000)
        outs = np.array([rl.beta.ppf(q, a, b, loc, scale) for (q, a, b, loc, scale) in zip(qs, aa, bb, locs, scales)])
        refs = sc.beta.ppf(qs, aa, bb, loc=locs, scale=scales)
        assert np.all(outs == pytest.approx(refs, abs=default_abs_thresh, rel=default_rel_thresh))

    def test_03(self):
        qs     = np.array([1e-15, 1 - 1e-15, 1e-6, 0.99999, 0.5,   1e-6,  0.5,   0.5,    1e-4, 0.999999, 0.5,    0.5,    0.01,    1 - 1e-12])
        aa     = np.array([5.0,   5.0,       10.0, 10.0,    0.5,   1e-3,  0.05,  100.0,  2.5,  1000.0,   2000.0, 1e-4,   0.5,     3.0])
        bb     = np.array([2.0,   2.0,       3.0,  3.0,     0.5,   1e-3,  0.05,  100.0,  1.5,  1000.0,   2000.0, 1e-4,   0.5,     3.0])
        locs   = np.array([0.0,   0.0,       0.0,  0.0,     1e6,   1e6,  -1e6,   1000.0, 0.0,  0.0,      0.0,    0.0,    -1000.0, 0.0])
        scales = np.array([1.0,   1.0,       1.0,  1.0,     1e-6,  1e-6,  1e6,   100.0,  1.0,  1.0,      1.0,    1.0,    100.0,   1.0])
        outs = np.array([rl.beta.ppf(q, a, b, loc, scale) for (q, a, b, loc, scale) in zip(qs, aa, bb, locs, scales)])
        refs = sc.beta.ppf(qs, aa, bb, loc=locs, scale=scales)
        assert np.all(outs == pytest.approx(refs, abs=default_abs_thresh, rel=default_rel_thresh))
        # Round-trip against the CDF: F(F^{-1}(q)) = q
        for q, a, b in [(0.7, 4.0, 2.0), (0.05, 10.0, 3.0), (0.999, 2.0, 2.0), (0.3, 0.5, 0.5)]:
            assert rl.beta.cdf(rl.beta.ppf(q, a, b), a, b) == pytest.approx(q, abs=default_abs_thresh, rel=rel_thresh)
        # Complement relationship with the inverse survival function: F^{-1}(q) = S^{-1}(1 - q)
        assert rl.beta.ppf(0.9, 4.0, 2.0) == pytest.approx(rl.beta.isf(0.1, 4.0, 2.0), abs=default_abs_thresh, rel=rel_thresh)
        # a = 1 and b = 1 have exact closed forms in `betaincinv`
        assert rl.beta.ppf(0.25, 1.0, 1.0) == pytest.approx(0.25, abs=abs_thresh, rel=rel_thresh)
        assert rl.beta.ppf(0.5, 2.0, 1.0) == pytest.approx(0.5 ** 0.5, abs=abs_thresh, rel=rel_thresh)
        # Boundaries of the probability range: q = 0 is `loc`, q = 1 is `loc + scale`
        assert rl.beta.ppf(0.0, 2.0, 3.0) == 0.0
        assert rl.beta.ppf(0.0, 2.0, 3.0, 7.0, 1.0) == 7.0
        assert rl.beta.ppf(1.0, 2.0, 3.0) == 1.0
        assert rl.beta.ppf(1.0, 2.0, 3.0, 7.0, 2.0) == 9.0
        # Degenerate scale = +inf
        assert rl.beta.ppf(0.5, 2.0, 3.0, 0.0, float('inf')) == float('inf')
        assert rl.beta.ppf(0.0, 2.0, 3.0, 4.0, float('inf')) == 4.0

    def test_04(self):
        for q in [-0.1, -1.0, 1.1, 2.0, float('inf'), float('-inf'), float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.beta.ppf(q, 2.0, 3.0, 0.0, 1.0)

    def test_05(self):
        for a in [0.0, -1.0, -5.0, float('inf'), float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.beta.ppf(0.5, a, 3.0, 0.0, 1.0)

    def test_06(self):
        for b in [0.0, -1.0, -5.0, float('inf'), float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.beta.ppf(0.5, 2.0, b, 0.0, 1.0)

    def test_07(self):
        for loc in [float('inf'), float('-inf'), float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.beta.ppf(0.5, 2.0, 3.0, loc, 1.0)

    def test_08(self):
        for scale in [0.0, -1.0, -0.5, float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.beta.ppf(0.5, 2.0, 3.0, 0.0, scale)

    def test_09(self):
        # Multiple Polars Series
        assert rl.beta.ppf(pl.Series([0.1, 0.9]), 2.0, 3.0).to_list() == [
            rl.beta.ppf(0.1, 2.0, 3.0), rl.beta.ppf(0.9, 2.0, 3.0)
        ]
        assert rl.beta.ppf(0.5, pl.Series([1.0, 5.0]), 3.0).to_list() == [
            rl.beta.ppf(0.5, 1.0, 3.0), rl.beta.ppf(0.5, 5.0, 3.0)
        ]
        assert rl.beta.ppf(0.5, 2.0, pl.Series([1.0, 5.0])).to_list() == [
            rl.beta.ppf(0.5, 2.0, 1.0), rl.beta.ppf(0.5, 2.0, 5.0)
        ]
        assert rl.beta.ppf(pl.Series([0.1, 0.9]), pl.Series([1.0, 5.0]), pl.Series([2.0, 3.0]),
                           pl.Series([0.0, -1.0]), pl.Series([1.0, 2.0])).to_list() == [
            rl.beta.ppf(0.1, 1.0, 2.0, 0.0, 1.0), rl.beta.ppf(0.9, 5.0, 3.0, -1.0, 2.0)
        ]

        # A length-1 Series broadcasts like a scalar
        assert rl.beta.ppf(pl.Series([0.1, 0.9]), pl.Series([2.0]), 3.0).to_list() == [
            rl.beta.ppf(0.1, 2.0, 3.0), rl.beta.ppf(0.9, 2.0, 3.0)
        ]

        # The result is Float64 and named after the first Series argument
        assert rl.beta.ppf(pl.Series("q", [0.1, 0.9]), 2.0, 3.0).name == "q"
        assert rl.beta.ppf(0.5, pl.Series("a", [1.0, 5.0]), 3.0).name == "a"
        assert rl.beta.ppf(pl.Series([0.1, 0.9]), 2.0, 3.0).dtype == pl.Float64

        # `ppf` inverts `cdf` across a Series
        s = pl.Series([0.1, 0.5, 0.9])
        assert rl.beta.ppf(rl.beta.cdf(s, 4.0, 2.0), 4.0, 2.0).to_list() == pytest.approx(
            s.to_list(), abs=default_abs_thresh, rel=default_rel_thresh)

        # The boundaries of [0; 1] are values: q = 0 is `loc`, q = 1 is `loc + scale`
        assert rl.beta.ppf(pl.Series([0.0]), 5.0, 2.0, 3.0).to_list() == [3.0]
        assert rl.beta.ppf(pl.Series([1.0]), 5.0, 2.0, 3.0, 2.0).to_list() == [5.0]

        # Input Violations
        assert rl.beta.ppf(pl.Series([0.5, None]), 2.0, 3.0).to_list()[1] is None
        assert rl.beta.ppf(0.5, pl.Series([2.0, None]), 3.0).to_list()[1] is None
        assert rl.beta.ppf(0.5, 2.0, pl.Series([3.0, None])).to_list()[1] is None
        assert rl.beta.ppf(0.5, 2.0, 3.0, pl.Series([0.0, None])).to_list()[1] is None
        assert rl.beta.ppf(0.5, 2.0, 3.0, 0.0, pl.Series([1.0, None])).to_list()[1] is None
        assert all(x is None for x in rl.beta.ppf(pl.Series([None, None]), 2.0, 3.0).to_list())
        assert rl.beta.ppf(pl.Series([0.5, 1.1]), 2.0, 3.0).to_list()[1] is None               # q outside [0; 1]
        assert rl.beta.ppf(pl.Series([0.5, -0.1]), 2.0, 3.0).to_list()[1] is None              # q outside [0; 1]
        assert rl.beta.ppf(pl.Series([0.5, float("nan")]), 2.0, 3.0).to_list()[1] is None      # q not a number
        assert rl.beta.ppf(0.5, pl.Series([2.0, 0.0]), 3.0).to_list()[1] is None               # a <= 0
        assert rl.beta.ppf(0.5, pl.Series([2.0, float("inf")]), 3.0).to_list()[1] is None      # a not finite
        assert rl.beta.ppf(0.5, 2.0, pl.Series([3.0, 0.0])).to_list()[1] is None               # b <= 0
        assert rl.beta.ppf(0.5, 2.0, 3.0, pl.Series([0.0, float("inf")])).to_list()[1] is None # loc not finite
        assert rl.beta.ppf(0.5, 2.0, 3.0, 0.0, pl.Series([1.0, 0.0])).to_list()[1] is None     # scale <= 0

        # `scale = +inf` is a value, not a violation: every interior quantile is +inf
        assert np.isinf(rl.beta.ppf(0.5, 2.0, 3.0, 0.0, pl.Series([float("inf")])).to_list()[0])

        # The scalar path stays strict where the Series path nulls
        with pytest.raises(Exception):
            rl.beta.ppf(1.1, 2.0, 3.0)

        # Length of inputs mismatch
        with pytest.raises(ValueError, match="lengths don't match"):
            rl.beta.ppf(pl.Series([0.1, 0.5, 0.9]), pl.Series([1.0, 5.0]), 3.0)

    def test_10(self):
        data = {"q": [0.1, 0.9], "a": [1.0, 5.0], "b": [2.0, 3.0], "loc": [0.0, -1.0], "scale": [1.0, 2.0]}
        want = [rl.beta.ppf(0.1, 1.0, 2.0, 0.0, 1.0), rl.beta.ppf(0.9, 5.0, 3.0, -1.0, 2.0)]

        # Polars DataFrame
        out = pl.DataFrame(data).with_columns(
            result = expr.stats.beta.ppf("q", "a", "b", "loc", "scale"))
        assert out.columns == ["q", "a", "b", "loc", "scale", "result"]
        assert out["result"].dtype == pl.Float64
        assert out["result"].to_list() == want

        # Polars LazyFrame
        assert (pl.LazyFrame(data)
            .select(result = expr.stats.beta.ppf(pl.col("q"), pl.col("a"), pl.col("b"), pl.col("loc"), pl.col("scale")))
            .collect())["result"].to_list() == want

        # The support boundaries survive the plugin boundary as values, not nulls
        out = (pl.LazyFrame({"q": [0.5, 1.0, 0.0, 1.1, None]})
            .select(result = expr.stats.beta.ppf("q", 5.0, 2.0))
            .collect())["result"].to_list()
        assert out[0] == rl.beta.ppf(0.5, 5.0, 2.0)
        assert out[1] == 1.0
        assert out[2] == 0.0
        assert out[3] is None
        assert out[4] is None

        # `ppf` inverts `cdf` inside a single query
        out = (pl.LazyFrame({"x": [i / 40 for i in range(1, 40)]})
            .select(x = pl.col("x"), c = expr.stats.beta.cdf("x", 4.0, 2.0))
            .select(x = pl.col("x"), back = expr.stats.beta.ppf("c", 4.0, 2.0))
            .collect())
        assert out["back"].to_list() == pytest.approx(
            out["x"].to_list(), abs=default_abs_thresh, rel=default_rel_thresh)

        # `loc` shifts the quantile, row by row
        assert (pl.LazyFrame({"loc": [0.0, 10.0]})
            .select(result = expr.stats.beta.ppf(0.5, 4.0, 2.0, "loc"))
            .collect())["result"].to_list() == [rl.beta.ppf(0.5, 4.0, 2.0), rl.beta.ppf(0.5, 4.0, 2.0, 10.0)]

        # The streaming engine agrees with the in-memory one
        lf = pl.LazyFrame({"q": [i / 100 for i in range(1, 100)]}) \
            .select(result = expr.stats.beta.ppf("q", 4.0, 2.0))
        assert lf.collect(engine="streaming")["result"].to_list() == \
               lf.collect(engine="in-memory")["result"].to_list()

#-----------------------------------------------------------------------------#
# ---- BETA.ISF(q, a, b, loc, scale)
#-----------------------------------------------------------------------------#
class TestBetaISF:
    def test_01(self):
        qs     = np.array([0.5,  0.05, 0.95, 0.01, 0.5,  0.025, 0.5,  0.1,  0.9,  0.5,   0.5,   0.975, 0.5,  0.005, 0.5])
        aa     = np.array([2.0,  1.0,  3.0,  10.0, 2.0,  4.0,   2.5,  7.7,  0.5,  20.0,  100.0, 2.0,   5.0,  15.0,  0.05])
        bb     = np.array([3.0,  1.0,  2.0,  0.5,  3.0,  4.0,   0.75, 1.0,  0.5,  1.0,   100.0, 3.0,   5.0,  2.0,   0.05])
        locs   = np.array([0.0,  0.0,  0.0,  0.0,  1.0,  0.0,   0.0,  0.0,  0.0,  0.0,   0.0,   5.0,   0.5,  0.0,   1000.0])
        scales = np.array([1.0,  1.0,  1.0,  1.0,  2.0,  0.5,   1.0,  1.0,  3.0,  1.0,   1.0,   2.0,   1.7,  4.0,   100.0])
        outs = np.array([rl.beta.isf(q, a, b, loc, scale) for (q, a, b, loc, scale) in zip(qs, aa, bb, locs, scales)])
        refs = sc.beta.isf(qs, aa, bb, loc=locs, scale=scales)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))

    def test_02(self):
        rng    = np.random.RandomState(404)
        qs     = rng.uniform(0.00001, 0.99999, 1000)
        aa     = rng.uniform(0.01, 100.0, 1000)
        bb     = rng.uniform(0.01, 100.0, 1000)
        locs   = rng.uniform(-100.0, 100.0, 1000)
        scales = rng.uniform(0.01, 100.0, 1000)
        outs = np.array([rl.beta.isf(q, a, b, loc, scale) for (q, a, b, loc, scale) in zip(qs, aa, bb, locs, scales)])
        refs = sc.beta.isf(qs, aa, bb, loc=locs, scale=scales)
        assert np.all(outs == pytest.approx(refs, abs=default_abs_thresh, rel=default_rel_thresh))

    def test_03(self):
        qs     = np.array([1e-15, 1 - 1e-15, 1e-6, 0.99999, 0.5,   1e-6,  0.5,   0.5,    1e-4, 1e-12,  0.5,    0.5,    0.99,    1e-13])
        aa     = np.array([5.0,   5.0,       10.0, 10.0,    0.5,   1e-3,  0.05,  100.0,  2.5,  1000.0, 2000.0, 1e-4,   0.5,     3.0])
        bb     = np.array([2.0,   2.0,       3.0,  3.0,     0.5,   1e-3,  0.05,  100.0,  1.5,  1000.0, 2000.0, 1e-4,   0.5,     3.0])
        locs   = np.array([0.0,   0.0,       0.0,  0.0,     1e6,   1e6,  -1e6,   1000.0, 0.0,  0.0,    0.0,    0.0,    -1000.0, 0.0])
        scales = np.array([1.0,   1.0,       1.0,  1.0,     1e-6,  1e-6,  1e6,   100.0,  1.0,  1.0,    1.0,    1.0,    100.0,   1.0])
        outs = np.array([rl.beta.isf(q, a, b, loc, scale) for (q, a, b, loc, scale) in zip(qs, aa, bb, locs, scales)])
        refs = sc.beta.isf(qs, aa, bb, loc=locs, scale=scales)
        assert np.all(outs == pytest.approx(refs, abs=default_abs_thresh, rel=default_rel_thresh))
        # Round-trip against the SF: S(S^{-1}(q)) = q
        for q, a, b in [(0.3, 4.0, 2.0), (0.05, 10.0, 3.0), (0.001, 2.0, 2.0), (0.7, 0.5, 0.5)]:
            assert rl.beta.sf(rl.beta.isf(q, a, b), a, b) == pytest.approx(q, abs=default_abs_thresh, rel=rel_thresh)
        # Far upper tail: ISF keeps full precision where PPF(1 - q) would lose it
        assert rl.beta.isf(1e-12, 2.0, 3.0) == pytest.approx(sc.beta.isf(1e-12, 2.0, 3.0), abs=abs_thresh, rel=rel_thresh)
        assert rl.beta.isf(1e-12, 2.0, 3.0) < 1.0
        # Complement relationship with the percent-point function: S^{-1}(q) = F^{-1}(1 - q)
        assert rl.beta.isf(0.1, 4.0, 2.0) == pytest.approx(rl.beta.ppf(0.9, 4.0, 2.0), abs=default_abs_thresh, rel=rel_thresh)
        # Boundaries of the probability range: q = 1 is `loc`, q = 0 is `loc + scale`
        assert rl.beta.isf(1.0, 2.0, 3.0) == 0.0
        assert rl.beta.isf(1.0, 2.0, 3.0, 7.0, 1.0) == 7.0
        assert rl.beta.isf(0.0, 2.0, 3.0) == 1.0
        assert rl.beta.isf(0.0, 2.0, 3.0, 7.0, 2.0) == 9.0
        # Degenerate scale = +inf
        assert rl.beta.isf(0.5, 2.0, 3.0, 0.0, float('inf')) == float('inf')
        assert rl.beta.isf(1.0, 2.0, 3.0, 4.0, float('inf')) == 4.0

    def test_04(self):
        for q in [-0.1, -1.0, 1.1, 2.0, float('inf'), float('-inf'), float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.beta.isf(q, 2.0, 3.0, 0.0, 1.0)

    def test_05(self):
        for a in [0.0, -1.0, -5.0, float('inf'), float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.beta.isf(0.5, a, 3.0, 0.0, 1.0)

    def test_06(self):
        for b in [0.0, -1.0, -5.0, float('inf'), float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.beta.isf(0.5, 2.0, b, 0.0, 1.0)

    def test_07(self):
        for loc in [float('inf'), float('-inf'), float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.beta.isf(0.5, 2.0, 3.0, loc, 1.0)

    def test_08(self):
        for scale in [0.0, -1.0, -0.5, float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.beta.isf(0.5, 2.0, 3.0, 0.0, scale)

    def test_09(self):
        # Multiple Polars Series
        assert rl.beta.isf(pl.Series([0.1, 0.9]), 2.0, 3.0).to_list() == [
            rl.beta.isf(0.1, 2.0, 3.0), rl.beta.isf(0.9, 2.0, 3.0)
        ]
        assert rl.beta.isf(0.5, pl.Series([1.0, 5.0]), 3.0).to_list() == [
            rl.beta.isf(0.5, 1.0, 3.0), rl.beta.isf(0.5, 5.0, 3.0)
        ]
        assert rl.beta.isf(0.5, 2.0, pl.Series([1.0, 5.0])).to_list() == [
            rl.beta.isf(0.5, 2.0, 1.0), rl.beta.isf(0.5, 2.0, 5.0)
        ]

        # A length-1 Series broadcasts like a scalar
        assert rl.beta.isf(pl.Series([0.1, 0.9]), pl.Series([2.0]), 3.0).to_list() == [
            rl.beta.isf(0.1, 2.0, 3.0), rl.beta.isf(0.9, 2.0, 3.0)
        ]

        # The result is Float64 and named after the first Series argument
        assert rl.beta.isf(pl.Series("q", [0.1, 0.9]), 2.0, 3.0).name == "q"
        assert rl.beta.isf(0.5, pl.Series("a", [1.0, 5.0]), 3.0).name == "a"
        assert rl.beta.isf(pl.Series([0.1, 0.9]), 2.0, 3.0).dtype == pl.Float64

        # `isf` inverts `sf` across a Series, and mirrors `ppf(1 - q)`
        s = pl.Series([0.1, 0.5, 0.9])
        assert rl.beta.isf(rl.beta.sf(s, 4.0, 2.0), 4.0, 2.0).to_list() == pytest.approx(
            s.to_list(), abs=default_abs_thresh, rel=default_rel_thresh)
        assert rl.beta.isf(pl.Series([0.1, 0.9]), 4.0, 2.0).to_list() == pytest.approx(
            [rl.beta.ppf(0.9, 4.0, 2.0), rl.beta.ppf(0.1, 4.0, 2.0)],
            abs=default_abs_thresh, rel=default_rel_thresh)

        # The boundaries of [0; 1] are values: q = 1 is `loc`, q = 0 is `loc + scale`
        assert rl.beta.isf(pl.Series([1.0]), 5.0, 2.0, 3.0).to_list() == [3.0]
        assert rl.beta.isf(pl.Series([0.0]), 5.0, 2.0, 3.0, 2.0).to_list() == [5.0]

        # Input Violations
        assert rl.beta.isf(pl.Series([0.5, None]), 2.0, 3.0).to_list()[1] is None
        assert rl.beta.isf(0.5, pl.Series([2.0, None]), 3.0).to_list()[1] is None
        assert rl.beta.isf(0.5, 2.0, pl.Series([3.0, None])).to_list()[1] is None
        assert rl.beta.isf(0.5, 2.0, 3.0, pl.Series([0.0, None])).to_list()[1] is None
        assert rl.beta.isf(0.5, 2.0, 3.0, 0.0, pl.Series([1.0, None])).to_list()[1] is None
        assert all(x is None for x in rl.beta.isf(pl.Series([None, None]), 2.0, 3.0).to_list())
        assert rl.beta.isf(pl.Series([0.5, 1.1]), 2.0, 3.0).to_list()[1] is None               # q outside [0; 1]
        assert rl.beta.isf(pl.Series([0.5, -0.1]), 2.0, 3.0).to_list()[1] is None              # q outside [0; 1]
        assert rl.beta.isf(pl.Series([0.5, float("nan")]), 2.0, 3.0).to_list()[1] is None      # q not a number
        assert rl.beta.isf(0.5, pl.Series([2.0, 0.0]), 3.0).to_list()[1] is None               # a <= 0
        assert rl.beta.isf(0.5, 2.0, pl.Series([3.0, 0.0])).to_list()[1] is None               # b <= 0
        assert rl.beta.isf(0.5, 2.0, 3.0, pl.Series([0.0, float("inf")])).to_list()[1] is None # loc not finite
        assert rl.beta.isf(0.5, 2.0, 3.0, 0.0, pl.Series([1.0, 0.0])).to_list()[1] is None     # scale <= 0

        # `scale = +inf` is a value, not a violation: every interior quantile is +inf
        assert np.isinf(rl.beta.isf(0.5, 2.0, 3.0, 0.0, pl.Series([float("inf")])).to_list()[0])

        # The scalar path stays strict where the Series path nulls
        with pytest.raises(Exception):
            rl.beta.isf(1.1, 2.0, 3.0)

        # Length of inputs mismatch
        with pytest.raises(ValueError, match="lengths don't match"):
            rl.beta.isf(pl.Series([0.1, 0.5, 0.9]), pl.Series([1.0, 5.0]), 3.0)

    def test_10(self):
        data = {"q": [0.1, 0.9], "a": [1.0, 5.0], "b": [2.0, 3.0], "loc": [0.0, -1.0], "scale": [1.0, 2.0]}
        want = [rl.beta.isf(0.1, 1.0, 2.0, 0.0, 1.0), rl.beta.isf(0.9, 5.0, 3.0, -1.0, 2.0)]

        # Polars DataFrame
        out = pl.DataFrame(data).with_columns(
            result = expr.stats.beta.isf("q", "a", "b", "loc", "scale"))
        assert out.columns == ["q", "a", "b", "loc", "scale", "result"]
        assert out["result"].dtype == pl.Float64
        assert out["result"].to_list() == want

        # Polars LazyFrame
        assert (pl.LazyFrame(data)
            .select(result = expr.stats.beta.isf(pl.col("q"), pl.col("a"), pl.col("b"), pl.col("loc"), pl.col("scale")))
            .collect())["result"].to_list() == want

        # The support boundaries survive the plugin boundary as values, not nulls
        out = (pl.LazyFrame({"q": [0.5, 0.0, 1.0, -0.1, None]})
            .select(result = expr.stats.beta.isf("q", 5.0, 2.0))
            .collect())["result"].to_list()
        assert out[0] == rl.beta.isf(0.5, 5.0, 2.0)
        assert out[1] == 1.0
        assert out[2] == 0.0
        assert out[3] is None
        assert out[4] is None

        # `isf` inverts `sf` inside a single query, deep into the upper tail
        out = (pl.LazyFrame({"x": [i / 100 for i in range(1, 100)]})
            .select(x = pl.col("x"), s = expr.stats.beta.sf("x", 4.0, 2.0))
            .select(x = pl.col("x"), back = expr.stats.beta.isf("s", 4.0, 2.0))
            .collect())
        assert out["back"].to_list() == pytest.approx(
            out["x"].to_list(), abs=default_abs_thresh, rel=default_rel_thresh)

        # The streaming engine agrees with the in-memory one
        lf = pl.LazyFrame({"q": [i / 100 for i in range(1, 100)]}) \
            .select(result = expr.stats.beta.isf("q", 4.0, 2.0))
        assert lf.collect(engine="streaming")["result"].to_list() == \
               lf.collect(engine="in-memory")["result"].to_list()

#-----------------------------------------------------------------------------#
# ---- BETA.MEDIAN(a, b, loc, scale)
#-----------------------------------------------------------------------------#
class TestBetaMedian:
    def test_01(self):
        aa     = np.array([0.5,  1.0, 1.5,  2.0,  2.5,   5.0,    10.0, 30.0, 100.0])
        bb     = np.array([0.5,  1.0, 3.0,  2.0,  0.75,  1.0,     2.0, 30.0,   0.5])
        locs   = np.array([0.0,  1.0, 0.0,  5.0, -10.0, 1000.0,   0.0,  0.0,   3.7])
        scales = np.array([1.0,  1.0, 2.0,  0.5,   1.0,   10.0,  1e-6,  1e6,   2.1])
        outs = np.array([rl.beta.median(a, b, loc, scale) for (a, b, loc, scale) in zip(aa, bb, locs, scales)])
        refs = sc.beta.median(aa, bb, locs, scales)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))

    def test_02(self):
        rng    = np.random.RandomState(505)
        aa     = rng.uniform(0.01, 100.0, 1000)
        bb     = rng.uniform(0.01, 100.0, 1000)
        locs   = rng.uniform(-100.0, 100.0, 1000)
        scales = rng.uniform(0.01, 100.0, 1000)
        outs = np.array([rl.beta.median(a, b, loc, scale) for (a, b, loc, scale) in zip(aa, bb, locs, scales)])
        refs = sc.beta.median(aa, bb, locs, scales)
        assert np.all(outs == pytest.approx(refs, abs=default_abs_thresh, rel=default_rel_thresh))

    def test_03(self):
        aa     = np.array([5.0,   5.0,  0.5,  100.0, 2.0,     3.0,     1e3, 1e6, 1e-3, 1e-6])
        bb     = np.array([2.0,   2.0,  0.5,    1.0, 2.0,     3.0,     1e3, 1e6, 1e-3, 1e-6])
        locs   = np.array([1e10, -1e10, 0.0,    0.0, 1e-300, -1e-300,   10,  10,   10,   10])
        scales = np.array([1.0,   1.0,  1e-10, 1e10, 1.0,     1.0,       2,   2,    2,    2])
        outs = np.array([rl.beta.median(a, b, loc, scale) for (a, b, loc, scale) in zip(aa, bb, locs, scales)])
        refs = sc.beta.median(aa, bb, locs, scales)
        assert np.all(outs == pytest.approx(refs, abs=default_abs_thresh, rel=default_rel_thresh))
        # The median is the 0.5-quantile: median = ppf(0.5)
        assert rl.beta.median(4.0, 2.0, 1.0, 2.0) == pytest.approx(rl.beta.ppf(0.5, 4.0, 2.0, 1.0, 2.0), abs=abs_thresh, rel=rel_thresh)
        # Round-trip against the CDF: F(median) = 0.5
        for a, b in [(0.5, 0.5), (2.0, 2.0), (4.0, 1.0), (10.0, 3.0)]:
            assert rl.beta.cdf(rl.beta.median(a, b), a, b) == pytest.approx(0.5, abs=default_abs_thresh, rel=rel_thresh)
        # A symmetric beta has its median at the midpoint of the support
        assert rl.beta.median(3.0, 3.0) == pytest.approx(0.5, abs=abs_thresh, rel=rel_thresh)
        assert rl.beta.median(3.0, 3.0, 1.0, 4.0) == pytest.approx(3.0, abs=abs_thresh, rel=rel_thresh)
        # Degenerate scale = +inf pushes the quantile to +inf
        assert rl.beta.median(2.0, 3.0, 0.0, float('inf')) == float('inf')

    def test_04(self):
        for a in [0.0, -1.0, -5.0, float('inf'), float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.beta.median(a, 3.0, 0.0, 1.0)

    def test_05(self):
        for b in [0.0, -1.0, -5.0, float('inf'), float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.beta.median(2.0, b, 0.0, 1.0)

    def test_06(self):
        for loc in [float('inf'), float('-inf'), float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.beta.median(2.0, 3.0, loc, 1.0)

    def test_07(self):
        for scale in [0.0, -1.0, -0.5, float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.beta.median(2.0, 3.0, 0.0, scale)

    def test_08(self):
        # Multiple Polars Series
        assert rl.beta.median(pl.Series([1.0, 5.0]), 3.0).to_list() == [
            rl.beta.median(1.0, 3.0), rl.beta.median(5.0, 3.0)
        ]
        assert rl.beta.median(pl.Series([1.0, 5.0]), pl.Series([2.0, 3.0]),
                              pl.Series([0.0, -1.0]), pl.Series([1.0, 2.0])).to_list() == [
            rl.beta.median(1.0, 2.0, 0.0, 1.0), rl.beta.median(5.0, 3.0, -1.0, 2.0)
        ]

        # A length-1 Series broadcasts like a scalar
        assert rl.beta.median(pl.Series([1.0, 5.0]), pl.Series([3.0])).to_list() == [
            rl.beta.median(1.0, 3.0), rl.beta.median(5.0, 3.0)
        ]

        # The result is Float64 and named after the first Series argument
        assert rl.beta.median(pl.Series("a", [1.0, 5.0]), 3.0).name == "a"
        assert rl.beta.median(5.0, pl.Series("b", [1.0, 3.0])).name == "b"
        assert rl.beta.median(pl.Series([1.0, 5.0]), 3.0).dtype == pl.Float64

        # The median is `ppf(0.5)` row by row
        s = pl.Series([1.0, 5.0, 20.0])
        assert rl.beta.median(s, 3.0).to_list() == rl.beta.ppf(0.5, s, 3.0).to_list()

        # Input Violations
        assert rl.beta.median(pl.Series([2.0, None]), 3.0).to_list()[1] is None
        assert rl.beta.median(2.0, pl.Series([3.0, None])).to_list()[1] is None
        assert rl.beta.median(2.0, 3.0, pl.Series([0.0, None])).to_list()[1] is None
        assert rl.beta.median(2.0, 3.0, 0.0, pl.Series([1.0, None])).to_list()[1] is None
        assert rl.beta.median(pl.Series([2.0, 0.0]), 3.0).to_list()[1] is None               # a <= 0
        assert rl.beta.median(pl.Series([2.0, float("inf")]), 3.0).to_list()[1] is None      # a not finite
        assert rl.beta.median(2.0, pl.Series([3.0, -1.0])).to_list()[1] is None              # b <= 0
        assert rl.beta.median(2.0, 3.0, pl.Series([0.0, float("inf")])).to_list()[1] is None # loc not finite
        assert rl.beta.median(2.0, 3.0, 0.0, pl.Series([1.0, 0.0])).to_list()[1] is None     # scale <= 0

        # The scalar path stays strict where the Series path nulls
        with pytest.raises(Exception):
            rl.beta.median(0.0, 3.0)

        # Length of inputs mismatch
        with pytest.raises(ValueError, match="lengths don't match"):
            rl.beta.median(pl.Series([1.0, 2.0, 5.0]), pl.Series([1.0, 5.0]))

    def test_09(self):
        data = {"a": [1.0, 5.0], "b": [2.0, 3.0], "loc": [0.0, -1.0], "scale": [1.0, 2.0]}
        want = [rl.beta.median(1.0, 2.0, 0.0, 1.0), rl.beta.median(5.0, 3.0, -1.0, 2.0)]

        out = pl.DataFrame(data).with_columns(
            result = expr.stats.beta.median("a", "b", "loc", "scale"))
        assert out.columns == ["a", "b", "loc", "scale", "result"]
        assert out["result"].dtype == pl.Float64
        assert out["result"].to_list() == want

        assert (pl.LazyFrame(data)
            .select(result = expr.stats.beta.median(pl.col("a"), pl.col("b"), pl.col("loc"), pl.col("scale")))
            .collect())["result"].to_list() == want

        # A bad row nulls that row rather than aborting the query
        assert (pl.LazyFrame({"a": [2.0, 0.0, None]})
            .select(result = expr.stats.beta.median("a", 3.0))
            .collect())["result"].to_list() == [rl.beta.median(2.0, 3.0), None, None]

        # The streaming engine agrees with the in-memory one
        lf = pl.LazyFrame({"a": [i / 10 for i in range(1, 200)]}) \
            .select(result = expr.stats.beta.median("a", 3.0))
        assert lf.collect(engine="streaming")["result"].to_list() == \
               lf.collect(engine="in-memory")["result"].to_list()

#-----------------------------------------------------------------------------#
# ---- BETA.MEAN(a, b, loc, scale)
#-----------------------------------------------------------------------------#
class TestBetaMean:
    def test_01(self):
        aa     = np.array([0.5,  1.0, 1.5,  2.0,  2.5,   5.0,    10.0, 30.0, 100.0])
        bb     = np.array([0.5,  1.0, 3.0,  2.0,  0.75,  1.0,     2.0, 30.0,   0.5])
        locs   = np.array([0.0,  1.0, 0.0,  5.0, -10.0, 1000.0,   0.0,  0.0,   3.7])
        scales = np.array([1.0,  1.0, 2.0,  0.5,   1.0,   10.0,  1e-6,  1e6,   2.1])
        outs = np.array([rl.beta.mean(a, b, loc, scale) for (a, b, loc, scale) in zip(aa, bb, locs, scales)])
        refs = sc.beta.mean(aa, bb, locs, scales)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))

    def test_02(self):
        rng    = np.random.RandomState(606)
        aa     = rng.uniform(0.01, 1000.0, 1000)
        bb     = rng.uniform(0.01, 1000.0, 1000)
        locs   = rng.uniform(-1000.0, 1000.0, 1000)
        scales = rng.uniform(0.01, 1000.0, 1000)
        outs = np.array([rl.beta.mean(a, b, loc, scale) for (a, b, loc, scale) in zip(aa, bb, locs, scales)])
        refs = sc.beta.mean(aa, bb, locs, scales)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))

    def test_03(self):
        aa     = np.array([5.0,   5.0,  1e-6,  1e6,  1e-6, 1e6, 1e300, 1.0])
        bb     = np.array([2.0,   2.0,  1e6,   1e-6, 1e-6, 1e6, 1.0,   1e300])
        locs   = np.array([1e10, -1e10, 0.0,   0.0,  10.0, 10.0, 0.0,  0.0])
        scales = np.array([1.0,   1.0,  1e10,  1e-10, 2.0,  2.0, 1.0,  1.0])
        outs = np.array([rl.beta.mean(a, b, loc, scale) for (a, b, loc, scale) in zip(aa, bb, locs, scales)])
        # SciPy computes skew and kurtosis eagerly, and those overflow at these shapes
        # even though the moment under test does not
        with np.errstate(over="ignore", invalid="ignore"):
            refs = sc.beta.mean(aa, bb, locs, scales)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
        # A symmetric beta has its mean at the midpoint of the support
        assert rl.beta.mean(3.0, 3.0) == 0.5
        assert rl.beta.mean(3.0, 3.0, 1.0, 4.0) == 3.0
        # The mean always lies inside the support
        for a, b in [(0.5, 0.5), (1.0, 10.0), (10.0, 1.0)]:
            assert 0.0 < rl.beta.mean(a, b) < 1.0
        # Degenerate scale = +inf
        assert rl.beta.mean(2.0, 3.0, 0.0, float('inf')) == float('inf')

    def test_04(self):
        for a in [0.0, -1.0, -5.0, float('inf'), float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.beta.mean(a, 3.0, 0.0, 1.0)

    def test_05(self):
        for b in [0.0, -1.0, -5.0, float('inf'), float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.beta.mean(2.0, b, 0.0, 1.0)

    def test_06(self):
        for loc in [float('inf'), float('-inf'), float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.beta.mean(2.0, 3.0, loc, 1.0)

    def test_07(self):
        for scale in [0.0, -1.0, -0.5, float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.beta.mean(2.0, 3.0, 0.0, scale)

    def test_08(self):
        # Multiple Polars Series
        assert rl.beta.mean(pl.Series([1.0, 5.0]), 3.0).to_list() == [
            rl.beta.mean(1.0, 3.0), rl.beta.mean(5.0, 3.0)
        ]
        assert rl.beta.mean(pl.Series([1.0, 5.0]), pl.Series([2.0, 3.0]),
                            pl.Series([0.0, -1.0]), pl.Series([1.0, 2.0])).to_list() == [
            rl.beta.mean(1.0, 2.0, 0.0, 1.0), rl.beta.mean(5.0, 3.0, -1.0, 2.0)
        ]

        # A length-1 Series broadcasts like a scalar
        assert rl.beta.mean(pl.Series([1.0, 5.0]), pl.Series([3.0])).to_list() == [
            rl.beta.mean(1.0, 3.0), rl.beta.mean(5.0, 3.0)
        ]

        # The result is Float64 and named after the first Series argument
        assert rl.beta.mean(pl.Series("a", [1.0, 5.0]), 3.0).name == "a"
        assert rl.beta.mean(5.0, pl.Series("b", [1.0, 3.0])).name == "b"
        assert rl.beta.mean(pl.Series([1.0, 5.0]), 3.0).dtype == pl.Float64

        # Input Violations
        assert rl.beta.mean(pl.Series([2.0, None]), 3.0).to_list()[1] is None
        assert rl.beta.mean(2.0, pl.Series([3.0, None])).to_list()[1] is None
        assert rl.beta.mean(2.0, 3.0, pl.Series([0.0, None])).to_list()[1] is None
        assert rl.beta.mean(2.0, 3.0, 0.0, pl.Series([1.0, None])).to_list()[1] is None
        assert rl.beta.mean(pl.Series([2.0, 0.0]), 3.0).to_list()[1] is None               # a <= 0
        assert rl.beta.mean(pl.Series([2.0, float("inf")]), 3.0).to_list()[1] is None      # a not finite
        assert rl.beta.mean(2.0, pl.Series([3.0, 0.0])).to_list()[1] is None               # b <= 0
        assert rl.beta.mean(2.0, 3.0, pl.Series([0.0, float("inf")])).to_list()[1] is None # loc not finite
        assert rl.beta.mean(2.0, 3.0, 0.0, pl.Series([1.0, 0.0])).to_list()[1] is None     # scale <= 0

        # The scalar path stays strict where the Series path nulls
        with pytest.raises(Exception):
            rl.beta.mean(0.0, 3.0)

        # Length of inputs mismatch
        with pytest.raises(ValueError, match="lengths don't match"):
            rl.beta.mean(pl.Series([1.0, 2.0, 5.0]), pl.Series([1.0, 5.0]))

    def test_09(self):
        data = {"a": [1.0, 5.0], "b": [2.0, 3.0], "loc": [0.0, -1.0], "scale": [1.0, 2.0]}
        want = [rl.beta.mean(1.0, 2.0, 0.0, 1.0), rl.beta.mean(5.0, 3.0, -1.0, 2.0)]

        out = pl.DataFrame(data).with_columns(
            result = expr.stats.beta.mean("a", "b", "loc", "scale"))
        assert out.columns == ["a", "b", "loc", "scale", "result"]
        assert out["result"].dtype == pl.Float64
        assert out["result"].to_list() == want

        assert (pl.LazyFrame(data)
            .select(result = expr.stats.beta.mean(pl.col("a"), pl.col("b"), pl.col("loc"), pl.col("scale")))
            .collect())["result"].to_list() == want

        # A bad row nulls that row rather than aborting the query
        assert (pl.LazyFrame({"a": [2.0, 0.0, None]})
            .select(result = expr.stats.beta.mean("a", 3.0))
            .collect())["result"].to_list() == [rl.beta.mean(2.0, 3.0), None, None]

        # The streaming engine agrees with the in-memory one
        lf = pl.LazyFrame({"a": [i / 10 for i in range(1, 200)]}) \
            .select(result = expr.stats.beta.mean("a", 3.0))
        assert lf.collect(engine="streaming")["result"].to_list() == \
               lf.collect(engine="in-memory")["result"].to_list()

#-----------------------------------------------------------------------------#
# ---- BETA.VAR(a, b, loc, scale)
#-----------------------------------------------------------------------------#
class TestBetaVar:
    def test_01(self):
        aa     = np.array([0.5,  1.0, 1.5,  2.0,  2.5,   5.0,    10.0, 30.0, 100.0])
        bb     = np.array([0.5,  1.0, 3.0,  2.0,  0.75,  1.0,     2.0, 30.0,   0.5])
        locs   = np.array([0.0,  1.0, 0.0,  5.0, -10.0, 1000.0,   0.0,  0.0,   3.7])
        scales = np.array([1.0,  1.0, 2.0,  0.5,   1.0,   10.0,  1e-6,  1e6,   2.1])
        outs = np.array([rl.beta.var(a, b, loc, scale) for (a, b, loc, scale) in zip(aa, bb, locs, scales)])
        refs = sc.beta.var(aa, bb, locs, scales)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))

    def test_02(self):
        rng    = np.random.RandomState(707)
        aa     = rng.uniform(0.01, 1000.0, 1000)
        bb     = rng.uniform(0.01, 1000.0, 1000)
        locs   = rng.uniform(-1000.0, 1000.0, 1000)
        scales = rng.uniform(0.01, 1000.0, 1000)
        outs = np.array([rl.beta.var(a, b, loc, scale) for (a, b, loc, scale) in zip(aa, bb, locs, scales)])
        refs = sc.beta.var(aa, bb, locs, scales)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))

    def test_03(self):
        aa     = np.array([5.0,   5.0,  1e-6,  1e6,   1e-6, 1e6, 1e150, 1.0])
        bb     = np.array([2.0,   2.0,  1e6,   1e-6,  1e-6, 1e6, 1e150, 1.0])
        locs   = np.array([1e10, -1e10, 0.0,   0.0,   10.0, 10.0, 0.0,  0.0])
        scales = np.array([1.0,   1.0,  1e10,  1e-10,  2.0,  2.0, 1.0,  1.0])
        outs = np.array([rl.beta.var(a, b, loc, scale) for (a, b, loc, scale) in zip(aa, bb, locs, scales)])
        # SciPy computes skew and kurtosis eagerly, and those overflow at these shapes
        # even though the moment under test does not
        with np.errstate(over="ignore", invalid="ignore"):
            refs = sc.beta.var(aa, bb, locs, scales)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
        # The variance does not depend on `loc`
        assert rl.beta.var(2.0, 3.0, 0.0, 1.0) == rl.beta.var(2.0, 3.0, 1e10, 1.0)
        # a = b = 1 is the uniform variance, scale^2/12
        assert rl.beta.var(1.0, 1.0) == pytest.approx(1.0 / 12.0, abs=abs_thresh, rel=rel_thresh)
        assert rl.beta.var(1.0, 1.0, 0.0, 3.0) == pytest.approx(9.0 / 12.0, abs=abs_thresh, rel=rel_thresh)
        # The variance of a bounded variable never exceeds (scale/2)^2
        for a, b in [(0.01, 0.01), (0.5, 0.5), (1.0, 1.0), (100.0, 1.0)]:
            assert rl.beta.var(a, b) <= 0.25
        # `var` is the square of `std`
        assert rl.beta.var(2.0, 3.0, 1.0, 2.0) == pytest.approx(
            rl.beta.std(2.0, 3.0, 1.0, 2.0) ** 2, abs=abs_thresh, rel=rel_thresh)

    def test_04(self):
        for a in [0.0, -1.0, -5.0, float('inf'), float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.beta.var(a, 3.0, 0.0, 1.0)

    def test_05(self):
        for b in [0.0, -1.0, -5.0, float('inf'), float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.beta.var(2.0, b, 0.0, 1.0)

    def test_06(self):
        for scale in [0.0, -1.0, -0.5, float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.beta.var(2.0, 3.0, 0.0, scale)

    def test_07(self):
        # Multiple Polars Series
        assert rl.beta.var(pl.Series([1.0, 5.0]), 3.0).to_list() == [
            rl.beta.var(1.0, 3.0), rl.beta.var(5.0, 3.0)
        ]
        assert rl.beta.var(pl.Series([1.0, 5.0]), pl.Series([2.0, 3.0]),
                           pl.Series([0.0, -1.0]), pl.Series([1.0, 2.0])).to_list() == [
            rl.beta.var(1.0, 2.0, 0.0, 1.0), rl.beta.var(5.0, 3.0, -1.0, 2.0)
        ]

        # A length-1 Series broadcasts like a scalar
        assert rl.beta.var(pl.Series([1.0, 5.0]), pl.Series([3.0])).to_list() == [
            rl.beta.var(1.0, 3.0), rl.beta.var(5.0, 3.0)
        ]

        # The result is Float64 and named after the first Series argument
        assert rl.beta.var(pl.Series("a", [1.0, 5.0]), 3.0).name == "a"
        assert rl.beta.var(pl.Series([1.0, 5.0]), 3.0).dtype == pl.Float64

        # `loc` is accepted and ignored, exactly as in the scalar path
        assert rl.beta.var(2.0, 3.0, pl.Series([0.0, 1e10])).to_list() == [
            rl.beta.var(2.0, 3.0), rl.beta.var(2.0, 3.0)
        ]

        # Input Violations
        assert rl.beta.var(pl.Series([2.0, None]), 3.0).to_list()[1] is None
        assert rl.beta.var(2.0, pl.Series([3.0, None])).to_list()[1] is None
        assert rl.beta.var(2.0, 3.0, 0.0, pl.Series([1.0, None])).to_list()[1] is None
        assert rl.beta.var(pl.Series([2.0, 0.0]), 3.0).to_list()[1] is None               # a <= 0
        assert rl.beta.var(pl.Series([2.0, float("inf")]), 3.0).to_list()[1] is None      # a not finite
        assert rl.beta.var(2.0, pl.Series([3.0, 0.0])).to_list()[1] is None               # b <= 0
        assert rl.beta.var(2.0, 3.0, 0.0, pl.Series([1.0, 0.0])).to_list()[1] is None     # scale <= 0

        # The scalar path stays strict where the Series path nulls
        with pytest.raises(Exception):
            rl.beta.var(0.0, 3.0)

        # Length of inputs mismatch
        with pytest.raises(ValueError, match="lengths don't match"):
            rl.beta.var(pl.Series([1.0, 2.0, 5.0]), pl.Series([1.0, 5.0]))

    def test_08(self):
        data = {"a": [1.0, 5.0], "b": [2.0, 3.0], "loc": [0.0, -1.0], "scale": [1.0, 2.0]}
        want = [rl.beta.var(1.0, 2.0, 0.0, 1.0), rl.beta.var(5.0, 3.0, -1.0, 2.0)]

        out = pl.DataFrame(data).with_columns(
            result = expr.stats.beta.var("a", "b", "loc", "scale"))
        assert out.columns == ["a", "b", "loc", "scale", "result"]
        assert out["result"].dtype == pl.Float64
        assert out["result"].to_list() == want

        assert (pl.LazyFrame(data)
            .select(result = expr.stats.beta.var(pl.col("a"), pl.col("b"), pl.col("loc"), pl.col("scale")))
            .collect())["result"].to_list() == want

        # A bad row nulls that row rather than aborting the query
        assert (pl.LazyFrame({"a": [2.0, 0.0, None]})
            .select(result = expr.stats.beta.var("a", 3.0))
            .collect())["result"].to_list() == [rl.beta.var(2.0, 3.0), None, None]

        # The streaming engine agrees with the in-memory one
        lf = pl.LazyFrame({"a": [i / 10 for i in range(1, 200)]}) \
            .select(result = expr.stats.beta.var("a", 3.0))
        assert lf.collect(engine="streaming")["result"].to_list() == \
               lf.collect(engine="in-memory")["result"].to_list()

#-----------------------------------------------------------------------------#
# ---- BETA.STD(a, b, loc, scale)
#-----------------------------------------------------------------------------#
class TestBetaStd:
    def test_01(self):
        aa     = np.array([0.5,  1.0, 1.5,  2.0,  2.5,   5.0,    10.0, 30.0, 100.0])
        bb     = np.array([0.5,  1.0, 3.0,  2.0,  0.75,  1.0,     2.0, 30.0,   0.5])
        locs   = np.array([0.0,  1.0, 0.0,  5.0, -10.0, 1000.0,   0.0,  0.0,   3.7])
        scales = np.array([1.0,  1.0, 2.0,  0.5,   1.0,   10.0,  1e-6,  1e6,   2.1])
        outs = np.array([rl.beta.std(a, b, loc, scale) for (a, b, loc, scale) in zip(aa, bb, locs, scales)])
        refs = sc.beta.std(aa, bb, locs, scales)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))

    def test_02(self):
        rng    = np.random.RandomState(808)
        aa     = rng.uniform(0.01, 1000.0, 1000)
        bb     = rng.uniform(0.01, 1000.0, 1000)
        locs   = rng.uniform(-1000.0, 1000.0, 1000)
        scales = rng.uniform(0.01, 1000.0, 1000)
        outs = np.array([rl.beta.std(a, b, loc, scale) for (a, b, loc, scale) in zip(aa, bb, locs, scales)])
        refs = sc.beta.std(aa, bb, locs, scales)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))

    def test_03(self):
        aa     = np.array([5.0,   5.0,  1e-6,  1e6,   1e-6, 1e6, 1e150, 1.0])
        bb     = np.array([2.0,   2.0,  1e6,   1e-6,  1e-6, 1e6, 1e150, 1.0])
        locs   = np.array([1e10, -1e10, 0.0,   0.0,   10.0, 10.0, 0.0,  0.0])
        scales = np.array([1.0,   1.0,  1e10,  1e-10,  2.0,  2.0, 1.0,  1.0])
        outs = np.array([rl.beta.std(a, b, loc, scale) for (a, b, loc, scale) in zip(aa, bb, locs, scales)])
        # SciPy computes skew and kurtosis eagerly, and those overflow at these shapes
        # even though the moment under test does not
        with np.errstate(over="ignore", invalid="ignore"):
            refs = sc.beta.std(aa, bb, locs, scales)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
        # The standard deviation does not depend on `loc`
        assert rl.beta.std(2.0, 3.0, 0.0, 1.0) == rl.beta.std(2.0, 3.0, 1e10, 1.0)
        # a = b = 1 is the uniform standard deviation, scale/sqrt(12)
        assert rl.beta.std(1.0, 1.0) == pytest.approx(1.0 / math.sqrt(12.0), abs=abs_thresh, rel=rel_thresh)
        # `std` is the square root of `var`
        assert rl.beta.std(2.0, 3.0, 1.0, 2.0) == pytest.approx(
            math.sqrt(rl.beta.var(2.0, 3.0, 1.0, 2.0)), abs=abs_thresh, rel=rel_thresh)
        # `std` scales linearly with `scale`
        assert rl.beta.std(2.0, 3.0, 0.0, 6.0) == pytest.approx(
            6.0 * rl.beta.std(2.0, 3.0), abs=abs_thresh, rel=rel_thresh)

    def test_04(self):
        for a in [0.0, -1.0, -5.0, float('inf'), float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.beta.std(a, 3.0, 0.0, 1.0)

    def test_05(self):
        for b in [0.0, -1.0, -5.0, float('inf'), float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.beta.std(2.0, b, 0.0, 1.0)

    def test_06(self):
        for scale in [0.0, -1.0, -0.5, float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.beta.std(2.0, 3.0, 0.0, scale)

    def test_07(self):
        # Multiple Polars Series
        assert rl.beta.std(pl.Series([1.0, 5.0]), 3.0).to_list() == [
            rl.beta.std(1.0, 3.0), rl.beta.std(5.0, 3.0)
        ]
        assert rl.beta.std(pl.Series([1.0, 5.0]), pl.Series([2.0, 3.0]),
                           pl.Series([0.0, -1.0]), pl.Series([1.0, 2.0])).to_list() == [
            rl.beta.std(1.0, 2.0, 0.0, 1.0), rl.beta.std(5.0, 3.0, -1.0, 2.0)
        ]

        # A length-1 Series broadcasts like a scalar
        assert rl.beta.std(pl.Series([1.0, 5.0]), pl.Series([3.0])).to_list() == [
            rl.beta.std(1.0, 3.0), rl.beta.std(5.0, 3.0)
        ]

        # The result is Float64 and named after the first Series argument
        assert rl.beta.std(pl.Series("a", [1.0, 5.0]), 3.0).name == "a"
        assert rl.beta.std(pl.Series([1.0, 5.0]), 3.0).dtype == pl.Float64

        # `loc` is accepted and ignored, exactly as in the scalar path
        assert rl.beta.std(2.0, 3.0, pl.Series([0.0, 1e10])).to_list() == [
            rl.beta.std(2.0, 3.0), rl.beta.std(2.0, 3.0)
        ]

        # Input Violations
        assert rl.beta.std(pl.Series([2.0, None]), 3.0).to_list()[1] is None
        assert rl.beta.std(2.0, pl.Series([3.0, None])).to_list()[1] is None
        assert rl.beta.std(2.0, 3.0, 0.0, pl.Series([1.0, None])).to_list()[1] is None
        assert rl.beta.std(pl.Series([2.0, 0.0]), 3.0).to_list()[1] is None               # a <= 0
        assert rl.beta.std(pl.Series([2.0, float("inf")]), 3.0).to_list()[1] is None      # a not finite
        assert rl.beta.std(2.0, pl.Series([3.0, 0.0])).to_list()[1] is None               # b <= 0
        assert rl.beta.std(2.0, 3.0, 0.0, pl.Series([1.0, 0.0])).to_list()[1] is None     # scale <= 0

        # The scalar path stays strict where the Series path nulls
        with pytest.raises(Exception):
            rl.beta.std(0.0, 3.0)

        # Length of inputs mismatch
        with pytest.raises(ValueError, match="lengths don't match"):
            rl.beta.std(pl.Series([1.0, 2.0, 5.0]), pl.Series([1.0, 5.0]))

    def test_08(self):
        data = {"a": [1.0, 5.0], "b": [2.0, 3.0], "loc": [0.0, -1.0], "scale": [1.0, 2.0]}
        want = [rl.beta.std(1.0, 2.0, 0.0, 1.0), rl.beta.std(5.0, 3.0, -1.0, 2.0)]

        out = pl.DataFrame(data).with_columns(
            result = expr.stats.beta.std("a", "b", "loc", "scale"))
        assert out.columns == ["a", "b", "loc", "scale", "result"]
        assert out["result"].dtype == pl.Float64
        assert out["result"].to_list() == want

        assert (pl.LazyFrame(data)
            .select(result = expr.stats.beta.std(pl.col("a"), pl.col("b"), pl.col("loc"), pl.col("scale")))
            .collect())["result"].to_list() == want

        # A bad row nulls that row rather than aborting the query
        assert (pl.LazyFrame({"a": [2.0, 0.0, None]})
            .select(result = expr.stats.beta.std("a", 3.0))
            .collect())["result"].to_list() == [rl.beta.std(2.0, 3.0), None, None]

        # The streaming engine agrees with the in-memory one
        lf = pl.LazyFrame({"a": [i / 10 for i in range(1, 200)]}) \
            .select(result = expr.stats.beta.std("a", 3.0))
        assert lf.collect(engine="streaming")["result"].to_list() == \
               lf.collect(engine="in-memory")["result"].to_list()

#-----------------------------------------------------------------------------#
# ---- BETA.INTERVAL(confidence, a, b, loc, scale)
#-----------------------------------------------------------------------------#
class TestBetaInterval:
    def test_01(self):
        confs  = np.array([0.95, 0.90, 0.99, 0.50, 0.80, 0.95, 0.95, 0.75, 0.95, 0.99, 0.0])
        aa     = np.array([10.0,  5.0,  3.0, 20.0,  2.5,  1.0,  0.5, 30.0, 15.0,  4.0, 5.0])
        bb     = np.array([ 2.0,  5.0,  1.0,  0.5,  2.5,  1.0,  0.5,  3.0,  1.5,  4.0, 2.0])
        locs   = np.array([ 0.0,  5.0, -3.0,  0.0,  1.0,  0.0,  0.0, -5.0, 10.0, 50.0, 2.0])
        scales = np.array([ 1.0,  2.0,  1.0,  1.0,  0.5,  1.0,  1.0,  2.0,  3.0, 10.0, 3.0])
        outs = np.array([rl.beta.interval(c, a, b, loc, scale) for (c, a, b, loc, scale) in zip(confs, aa, bb, locs, scales)])
        refs = np.array([sc.beta.interval(c, a, b, loc, scale) for (c, a, b, loc, scale) in zip(confs, aa, bb, locs, scales)])
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
        # confidence = 1 spans the whole support: [loc, loc + scale]
        assert rl.beta.interval(1.0, 5.0, 2.0, 0.0, 1.0) == (0.0, 1.0)

    def test_02(self):
        rng    = np.random.RandomState(909)
        confs  = rng.uniform(0.00001, 0.99999, 1000)
        aa     = rng.uniform(0.01, 100.0, 1000)
        bb     = rng.uniform(0.01, 100.0, 1000)
        locs   = rng.uniform(-100.0, 100.0, 1000)
        scales = rng.uniform(0.01, 100.0, 1000)
        outs = np.array([rl.beta.interval(c, a, b, loc, scale) for (c, a, b, loc, scale) in zip(confs, aa, bb, locs, scales)])
        refs = np.array([sc.beta.interval(c, a, b, loc, scale) for (c, a, b, loc, scale) in zip(confs, aa, bb, locs, scales)])
        assert np.all(outs == pytest.approx(refs, abs=default_abs_thresh, rel=default_rel_thresh))

    def test_03(self):
        confs  = np.array([1e-10, 1 - 1e-10, 0.999999, 0.000001, 0.95,  0.95, 0.95, 0.5,  0.5,  0.5,  0.5])
        aa     = np.array([  5.0,       5.0,     10.0,     10.0,  5.0,   5.0,  5.0,  1e3,  1e6, 1e-3, 1e-6])
        bb     = np.array([  2.0,       2.0,      3.0,      3.0,  2.0,   2.0,  2.0,  1e3,  1e6, 1e-3, 1e-6])
        locs   = np.array([  0.0,       0.0,      0.0,      0.0,  1e6,  -1e6,  0.0,   10,   10,   10,   10])
        scales = np.array([  1.0,       1.0,      1.0,      1.0, 1e-6,   1e6,  1e6,    2,    2,    2,    2])
        outs = np.array([rl.beta.interval(c, a, b, loc, scale) for (c, a, b, loc, scale) in zip(confs, aa, bb, locs, scales)])
        qs   = (1.0 - confs) / 2.0
        refs = np.array([(sc.beta.ppf(q, a, b, loc, scale), sc.beta.isf(q, a, b, loc, scale))
                        for (q, a, b, loc, scale) in zip(qs, aa, bb, locs, scales)])
        assert np.all(outs == pytest.approx(refs, abs=default_abs_thresh, rel=default_rel_thresh))
        # Bounds are the symmetric-probability quantiles: [ppf((1-c)/2), isf((1-c)/2)]
        assert rl.beta.interval(0.90, 7.0, 2.0, 1.0, 2.0) == pytest.approx(
            (rl.beta.ppf(0.05, 7.0, 2.0, 1.0, 2.0), rl.beta.isf(0.05, 7.0, 2.0, 1.0, 2.0)),
            abs=abs_thresh, rel=rel_thresh,
        )
        # confidence = 0 collapses both bounds onto the median
        assert rl.beta.interval(0.0, 5.0, 2.0, 3.0, 2.0) == pytest.approx(
            (rl.beta.median(5.0, 2.0, 3.0, 2.0), rl.beta.median(5.0, 2.0, 3.0, 2.0)),
            abs=default_abs_thresh, rel=default_rel_thresh)
        # confidence = 1 spans the whole support: [loc, loc + scale]
        assert rl.beta.interval(1.0, 2.0, 3.0, 7.0, 2.0) == (7.0, 9.0)
        # Degenerate scale = +inf pushes both quantiles to +inf
        assert rl.beta.interval(0.95, 4.0, 2.0, 0.0, float('inf')) == (float('inf'), float('inf'))

    def test_04(self):
        for conf in [-0.1, -1.0, 1.1, 2.0, float('inf'), float('-inf'), float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.beta.interval(conf, 5.0, 2.0, 0.0, 1.0)

    def test_05(self):
        for a in [0.0, -1.0, -5.0, float('inf'), float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.beta.interval(0.95, a, 2.0, 0.0, 1.0)

    def test_06(self):
        for b in [0.0, -1.0, -5.0, float('inf'), float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.beta.interval(0.95, 5.0, b, 0.0, 1.0)

    def test_07(self):
        for loc in [float('inf'), float('-inf'), float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.beta.interval(0.95, 5.0, 2.0, loc, 1.0)

    def test_08(self):
        for scale in [0.0, -1.0, -0.5, float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.beta.interval(0.95, 5.0, 2.0, 0.0, scale)

    def test_09(self):
        # All-scalar still returns a plain tuple of two floats
        lo, hi = rl.beta.interval(0.95, 4.0, 2.0)
        assert isinstance(lo, float) and isinstance(hi, float)

        # A Series argument turns it into a tuple of two Series
        lower, upper = rl.beta.interval(0.95, pl.Series([5.0, 20.0]), 2.0)
        assert isinstance(lower, pl.Series) and isinstance(upper, pl.Series)
        assert lower.dtype == pl.Float64 and upper.dtype == pl.Float64
        assert (lower[0], upper[0]) == rl.beta.interval(0.95, 5.0, 2.0)
        assert (lower[1], upper[1]) == rl.beta.interval(0.95, 20.0, 2.0)

        # Both halves carry the broadcast name
        lower, upper = rl.beta.interval(0.95, pl.Series("a", [5.0, 20.0]), 2.0)
        assert lower.name == "a" and upper.name == "a"

        # A length-1 Series broadcasts like a scalar
        lower, upper = rl.beta.interval(pl.Series([0.90, 0.95]), pl.Series([5.0]), 2.0)
        assert (lower[1], upper[1]) == rl.beta.interval(0.95, 5.0, 2.0)

        # `loc` shifts both halves, `scale` stretches them
        lower, upper = rl.beta.interval(0.95, 5.0, 2.0, pl.Series([0.0, 100.0]))
        assert (lower[1], upper[1]) == rl.beta.interval(0.95, 5.0, 2.0, 100.0)
        lower, upper = rl.beta.interval(0.95, 5.0, 2.0, 0.0, pl.Series([1.0, 2.0]))
        assert (lower[1], upper[1]) == rl.beta.interval(0.95, 5.0, 2.0, 0.0, 2.0)

        # The bounds are the symmetric-probability quantiles, row by row
        confs = pl.Series([0.50, 0.90, 0.99])
        lower, upper = rl.beta.interval(confs, 7.0, 2.0, 1.0, 2.0)
        qs = (1.0 - confs) / 2.0
        assert lower.to_list() == rl.beta.ppf(qs, 7.0, 2.0, 1.0, 2.0).to_list()
        assert upper.to_list() == rl.beta.isf(qs, 7.0, 2.0, 1.0, 2.0).to_list()

        # confidence == 1.0 is the degenerate case: the whole support
        lower, upper = rl.beta.interval(pl.Series([0.95, 1.0]), 5.0, 2.0, 3.0, 2.0)
        assert lower.to_list()[1] == 3.0
        assert upper.to_list()[1] == 5.0

        # A null or a domain violation nulls both halves of that row
        for lower, upper in [
            rl.beta.interval(pl.Series([0.95, None]), 5.0, 2.0),
            rl.beta.interval(pl.Series([0.95, 1.5]), 5.0, 2.0),                # confidence outside [0; 1]
            rl.beta.interval(pl.Series([0.95, -0.5]), 5.0, 2.0),               # confidence outside [0; 1]
            rl.beta.interval(pl.Series([0.95, float("nan")]), 5.0, 2.0),       # confidence not a number
            rl.beta.interval(0.95, pl.Series([5.0, None]), 2.0),
            rl.beta.interval(0.95, pl.Series([5.0, 0.0]), 2.0),                # a <= 0
            rl.beta.interval(0.95, pl.Series([5.0, float("inf")]), 2.0),       # a not finite
            rl.beta.interval(0.95, 5.0, pl.Series([2.0, 0.0])),                # b <= 0
            rl.beta.interval(0.95, 5.0, 2.0, pl.Series([0.0, float("inf")])),  # loc not finite
            rl.beta.interval(0.95, 5.0, 2.0, 0.0, pl.Series([1.0, 0.0])),      # scale <= 0
        ]:
            assert lower.to_list()[1] is None and upper.to_list()[1] is None

        # The scalar path stays strict
        with pytest.raises(Exception):
            rl.beta.interval(1.5, 5.0, 2.0)

        # Length of inputs mismatch
        with pytest.raises(ValueError, match="lengths don't match"):
            rl.beta.interval(0.95, pl.Series([5.0, 20.0, 1.0]), pl.Series([1.0, 2.0]))

    def test_10(self):
        data = {"a": [5.0, 20.0], "b": [2.0, 3.0]}
        lo_want = [rl.beta.interval(0.95, 5.0, 2.0)[0], rl.beta.interval(0.95, 20.0, 3.0)[0]]
        hi_want = [rl.beta.interval(0.95, 5.0, 2.0)[1], rl.beta.interval(0.95, 20.0, 3.0)[1]]

        # The expression is one struct column with `lower` / `upper`
        out = (pl.LazyFrame(data)
            .select(ci = expr.stats.beta.interval(0.95, "a", "b"))
            .collect())
        assert out["ci"].dtype == pl.Struct({"lower": pl.Float64, "upper": pl.Float64})
        assert out["ci"].struct.field("lower").to_list() == lo_want
        assert out["ci"].struct.field("upper").to_list() == hi_want

        # `unnest` gives two plain columns on a DataFrame
        out = (pl.DataFrame(data)
            .with_columns(ci = expr.stats.beta.interval(0.95, "a", "b"))
            .unnest("ci"))
        assert out.columns == ["a", "b", "lower", "upper"]
        assert out["lower"].to_list() == lo_want and out["upper"].to_list() == hi_want

        # Either bound can be taken on its own
        assert (pl.LazyFrame(data)
            .select(lo = expr.stats.beta.interval(0.95, "a", "b").struct.field("lower"))
            .collect())["lo"].to_list() == lo_want

        # The two halves must reproduce `interval`'s quantiles - `ppf((1-c)/2)` on the
        # low side and `isf((1-c)/2)` on the high side - across the whole range, not
        # just the two rows above
        confs = [i / 20 for i in range(1, 20)]
        out = (pl.LazyFrame({"c": confs})
            .select(ci = expr.stats.beta.interval("c", 7.3, 2.1, 1.0, 2.0))
            .collect())
        assert out["ci"].struct.field("lower").to_list() == [rl.beta.interval(c, 7.3, 2.1, 1.0, 2.0)[0] for c in confs]
        assert out["ci"].struct.field("upper").to_list() == [rl.beta.interval(c, 7.3, 2.1, 1.0, 2.0)[1] for c in confs]

        # confidence == 1.0 spans the support; confidence == 0.0 collapses both halves
        # onto the median
        out = (pl.LazyFrame({"c": [1.0, 0.0]})
            .select(ci = expr.stats.beta.interval("c", 5.0, 2.0, 4.0, 2.0))
            .collect())
        assert out["ci"].struct.field("lower").to_list()[0] == 4.0
        assert out["ci"].struct.field("upper").to_list()[0] == 6.0
        assert out["ci"].struct.field("lower").to_list()[1] == rl.beta.median(5.0, 2.0, 4.0, 2.0)
        assert out["ci"].struct.field("upper").to_list()[1] == pytest.approx(
            rl.beta.median(5.0, 2.0, 4.0, 2.0), abs=default_abs_thresh, rel=default_rel_thresh
        )

        # Both halves of a bad row are null, and the query does not abort. The
        # `confidence` guard lives in the plugin, not in `ppf` / `isf`, because
        # (1 - confidence) / 2 stays inside [0; 1] for confidence down to -1.
        out = (pl.LazyFrame({"c": [0.95, 1.5, -0.5, float("nan"), None]})
            .select(ci = expr.stats.beta.interval("c", 5.0, 2.0))
            .collect())
        assert out["ci"].struct.field("lower").to_list() == [
            rl.beta.interval(0.95, 5.0, 2.0)[0], None, None, None, None
        ]
        assert out["ci"].struct.field("upper").to_list() == [
            rl.beta.interval(0.95, 5.0, 2.0)[1], None, None, None, None
        ]

        # ... and the same for a bad parameter
        out = (pl.LazyFrame({"a": [5.0, 0.0, None]})
            .select(ci = expr.stats.beta.interval(0.95, "a", 2.0))
            .collect())
        assert out["ci"].struct.field("lower").to_list() == [rl.beta.interval(0.95, 5.0, 2.0)[0], None, None]

        # The streaming engine agrees with the in-memory one
        lf = pl.LazyFrame({"c": [i / 100 for i in range(1, 100)]}) \
            .select(ci = expr.stats.beta.interval("c", 4.0, 2.0))
        assert lf.collect(engine="streaming")["ci"].struct.field("lower").to_list() == \
               lf.collect(engine="in-memory")["ci"].struct.field("lower").to_list()
