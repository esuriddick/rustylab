#-----------------------------------------------------------------------------#
# ---- INSTALLED MODULES
#-----------------------------------------------------------------------------#
import pytest
import polars as pl
from rustylab import expr, stats as rl
import math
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
class TestNormExamples:
    def test_rvs(self):
        assert rl.norm.rvs(0, 1, 5, 123).to_list() == [1.8626044811332674, 0.9571388467500473, 0.6405392791172208, 0.08978668681853083, -1.0720382755177271]
        assert rl.norm.rvs(-10, 1, random_state = 123).to_list() == [-8.137395518866732]
        assert rl.norm.rvs(0, 2, random_state = 123).to_list() == [3.7252089622665348]

    def test_pdf(self):
        assert rl.norm.pdf(0.0, 0.0, 1.0) == 0.3989422804014327
        assert rl.norm.pdf(1.0, 0.0, 1.0) == 0.24197072451914337
        assert rl.norm.pdf(0.0, 0.0, 0.5) == 0.7978845608028654
 
    def test_cdf(self):
        assert rl.norm.cdf(0) == 0.5
        assert rl.norm.cdf(1) == 0.841344746068543
        assert rl.norm.cdf(0, 0, 0.5) == 0.5
 
    def test_sf(self):
        assert rl.norm.sf(0) == 0.5
        assert rl.norm.sf(1) == 0.158655253931457
        assert rl.norm.sf(0, 0, 0.5) == 0.5
 
    def test_ppf(self):
        assert rl.norm.ppf(0.5) == 0.0
        assert rl.norm.ppf(0.8413447460685429) == 1.0
        assert rl.norm.ppf(0.5, 0, 0.5) == 0.0

    def test_isf(self):
        assert rl.norm.isf(0.975) == -1.9599639845400538
        assert rl.norm.isf(0.025) == 1.959963984540054
        assert rl.norm.isf(0.1, 5.0, 2.0) == 7.563103131089202
 
    def test_median(self):
        assert rl.norm.median(0.0, 1.0) == 0.0
        assert rl.norm.median(2.0, 0.5) == 2.0
        assert rl.norm.median(3.5, 1.2) == 3.5
 
    def test_mean(self):
        assert rl.norm.mean(0.0, 1.0) == 0.0
        assert rl.norm.mean(2.0, 0.5) == 2.0
        assert rl.norm.mean(3.5, 1.2) == 3.5
 
    def test_var(self):
        assert rl.norm.var(0.0, 1.0) == 1.0
        assert rl.norm.var(2.0, 0.5) == 0.25
        assert rl.norm.var(3.5, 1.2) == 1.44
 
    def test_std(self):
        assert rl.norm.std(0.0, 1.0) == 1.0
        assert rl.norm.std(2.0, 0.5) == 0.5
        assert rl.norm.std(3.5, 1.2) == 1.2
 
    def test_interval(self):
        assert rl.norm.interval(0.95, 0.0, 1.0) == (-1.9599639845400538, 1.9599639845400538)
        assert rl.norm.interval(0.99, 5.0, 2.0) == (-0.15165860709779988, 10.1516586070978)
        assert rl.norm.interval(0.27, 3.0, 0.5) == (2.827437234264764, 3.172562765735236)

#-----------------------------------------------------------------------------#
# ---- POLARS EXPRESSION CONTRACT
#-----------------------------------------------------------------------------#
class TestNormPolarsContract:
    def test_01(self):
        lf = pl.LazyFrame({"x": [-1.0, 0.0, 2.0], "scale": [1.0, 3.0, 5.0]})
        out = lf.with_columns(
            pdf      = expr.stats.norm.pdf("x", 0.0, "scale"),
            cdf      = expr.stats.norm.cdf("x", 0.0, "scale"),
            sf       = expr.stats.norm.sf("x", 0.0, "scale"),
            ppf      = expr.stats.norm.ppf(pl.lit(0.5), 0.0, "scale"),
            isf      = expr.stats.norm.isf(pl.lit(0.5), 0.0, "scale"),
            median   = expr.stats.norm.median(0.0, "scale"),
            mean     = expr.stats.norm.mean(0.0, "scale"),
            var      = expr.stats.norm.var(0.0, "scale"),
            std      = expr.stats.norm.std(0.0, "scale"),
            rvs      = expr.stats.norm.rvs(0.0, "scale", random_state=1),
            interval = expr.stats.norm.interval(pl.lit(0.95), 0.0, "scale"),
        ).collect()
        assert out.height == 3
        assert out["interval"].dtype == pl.Struct({"lower": pl.Float64, "upper": pl.Float64})
        for name in ["pdf", "cdf", "sf", "ppf", "isf", "median", "mean", "var", "std", "rvs"]:
            assert out[name].dtype == pl.Float64

#-----------------------------------------------------------------------------#
# ---- NORM.RVS(loc, scale, size, random_state)
#-----------------------------------------------------------------------------#
class TestNormRVS:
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
            out = rl.norm.rvs(loc, scale, size, seed).to_numpy()
            assert len(out) == size
            assert all(isinstance(x, float) for x in out)
            if scale == 0.0:
                assert np.array_equal(out, np.full(size, loc))
            else:
                assert np.all((out >= loc - 6 * scale) & (out <= loc + 6 * scale))
 
    def test_02(self):
        rng    = np.random.RandomState(11)
        locs   = rng.uniform(-50.0, 50.0, 10)
        scales = rng.uniform(0.5,  20.0, 10)
        seeds  = rng.randint(0, 1_000_000, 10)
        n = 50000
 
        for loc, scale, seed in zip(locs, scales, seeds):
            out1 = rl.norm.rvs(loc, scale, 50, int(seed))
            out2 = rl.norm.rvs(loc, scale, 50, int(seed))
            assert np.array_equal(out1, out2)
 
        for loc, scale, seed in zip(locs, scales, seeds):
            samples = np.array(rl.norm.rvs(loc, scale, n, int(seed)))
            se_mean = scale / np.sqrt(n)
            se_var  = (scale ** 2) * np.sqrt(2.0 / n)
            assert abs(samples.mean() - loc) < 6 * se_mean
            assert abs(samples.var() - scale ** 2) < 6 * se_var
 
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
            out = rl.norm.rvs(loc, scale, size, seed).to_numpy()
            assert len(out) == size
            assert np.all(np.isfinite(out))
            if scale == 0.0:
                assert np.array_equal(out, np.full(size, loc))
 
    def test_04(self):
        for loc in [float('inf'), float('-inf'), float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.norm.rvs(loc, 1, 5)
 
    def test_05(self):
        for scale in [-1.0, -0.5, float('inf'), float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.norm.rvs(0, scale, 5)
 
    def test_06(self):
        for size in [0, -1, -5, "abc"]:
            with pytest.raises(Exception):
                rl.norm.rvs(0, 1, size)
 
    def test_07(self):
        for random_state in ["abc", -1, 1.5]:
            with pytest.raises(Exception):
                rl.norm.rvs(0, 1, 5, random_state)

    def test_08(self):
        # The eager form takes scalars only, because `size` already fixes the length
        with pytest.raises(Exception):
            rl.norm.rvs(pl.Series([0.0, 1.0]))
        with pytest.raises(Exception):
            rl.norm.rvs(0.0, pl.Series([1.0, 2.0]))

        # The expression draws once per row, so the frame supplies the size
        out = (pl.LazyFrame({"loc": [0.0] * 7})
            .select(d = expr.stats.norm.rvs("loc", 1.0, random_state=123))
            .collect())
        assert out.height == 7
        assert out["d"].dtype == pl.Float64
        # The support is two-sided, so - unlike `expon` - a draw may be negative
        assert all(math.isfinite(v) and abs(v) < 6.0 for v in out["d"].to_list())

        # Same seed, same values
        again = (pl.LazyFrame({"loc": [0.0] * 7})
            .select(d = expr.stats.norm.rvs("loc", 1.0, random_state=123))
            .collect())
        assert again["d"].to_list() == out["d"].to_list()

        # Documented divergence: the expression is keyed by row index and the eager
        # form walks a sequential ziggurat stream, so the same seed gives different
        # values. Neither is wrong; reproducibility holds within a form, not across.
        assert (pl.LazyFrame({"loc": [0.0] * 200})
            .select(d = expr.stats.norm.rvs("loc", 1.0, random_state=123))
            .collect())["d"].to_list() != rl.norm.rvs(0.0, 1.0, 200, 123).to_list()

    def test_09(self):
        # Engine invariance - the reason the draw is keyed by row index
        lf = pl.LazyFrame({"loc": [0.0] * 100_000})
        e = expr.stats.norm.rvs("loc", 1.0, random_state=123)
        a = lf.select(d = e).collect(engine="in-memory")["d"].to_list()
        b = lf.select(d = e).collect(engine="streaming")["d"].to_list()
        assert a == b

        # A per-call stream restarted per morsel would repeat itself down the column
        assert a[:50_000] != a[50_000:]

        # Slicing is stable
        assert lf.select(d = e).head(3).collect()["d"].to_list() == a[:3]

        # 100 000 draws cross NORM_X_0 = 3.6360066255 on both sides (P ~= 1.4e-4 per
        # draw per side), so this run does exercise the ziggurat tail - the branch
        # that rejection-samples with a variable number of RNG words. The row keying
        # has to survive that.
        assert max(a) > 3.6360066255
        assert min(a) < -3.6360066255

        # A row's draw travels with the row: reversing the frame permutes the results,
        # it does not redraw them
        frame = pl.DataFrame({"loc": [0.0] * 50}).with_row_index("i")
        f = frame.with_columns(d = expr.stats.norm.rvs("loc", 1.0, random_state=7, index="i"))
        g = frame.reverse().with_columns(d = expr.stats.norm.rvs("loc", 1.0, random_state=7, index="i"))
        assert g.sort("i")["d"].to_list() == f["d"].to_list()

    def test_10(self):
        # Per-row parameters
        out = (pl.LazyFrame({"loc": [0.0, 100.0], "scale": [1.0, 2.0]})
            .select(d = expr.stats.norm.rvs("loc", "scale", random_state=99))
            .collect())["d"].to_list()
        assert abs(out[0] - 0.0) < 6 * 1.0
        assert abs(out[1] - 100.0) < 6 * 2.0

        # `scale == 0` is degenerate and `rvs_at` short-circuits it without touching the
        # generator, so every row is `loc` for any seed - and for no seed at all
        assert (pl.LazyFrame({"loc": [7.0] * 32})
            .select(d = expr.stats.norm.rvs("loc", 0.0, random_state=5))
            .collect())["d"].to_list() == [7.0] * 32
        assert (pl.LazyFrame({"loc": [7.0] * 32})
            .select(d = expr.stats.norm.rvs("loc", 0.0))
            .collect())["d"].to_list() == [7.0] * 32

        # Nulls and domain violations null the row, they do not abort the query
        out = (pl.LazyFrame({"loc": [0.0, None, float("inf"), float("-inf"), float("nan")]})
            .select(d = expr.stats.norm.rvs("loc", 1.0, random_state=1))
            .collect())["d"].to_list()
        assert out[0] is not None
        assert out[1] is None                      # null in
        assert out[2] is None                      # loc not finite
        assert out[3] is None                      # loc not finite
        assert out[4] is None                      # loc not finite

        out = (pl.LazyFrame({"scale": [1.0, 0.0, -1.0, float("inf"), float("nan"), None]})
            .select(d = expr.stats.norm.rvs(0.0, "scale", random_state=1))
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
            .select(d = expr.stats.norm.rvs(0.0, 1.0, random_state=1))
            .collect()).height == 4
        assert (pl.LazyFrame({"anything": [0] * 4})
            .select(d = expr.stats.norm.rvs(random_state=1))
            .collect()).height == 4

        # Distributional sanity, mirroring test_02
        n_draws = 100_000
        loc, scale = 5.0, 2.0
        vals = (pl.LazyFrame({"loc": [loc] * n_draws})
            .select(d = expr.stats.norm.rvs("loc", scale, random_state=2024))
            .collect())["d"]
        se_mean = scale / n_draws ** 0.5
        se_var  = (scale ** 2) * (2.0 / n_draws) ** 0.5
        assert abs(vals.mean() - loc) < 6 * se_mean
        assert abs(vals.var() - scale ** 2) < 6 * se_var

        # ... and the symmetry the exponential does not have: roughly half the draws
        # fall either side of `loc`
        below = sum(1 for v in vals.to_list() if v < loc)
        assert abs(below - n_draws / 2) < 6 * (n_draws * 0.25) ** 0.5

    def test_11(self):
        # Documented caveat: `pl.int_range(pl.len())` restarts at 0 inside each group,
        # so a fixed seed repeats the same draws in every group
        frame = pl.DataFrame({"g": ["a"] * 50 + ["b"] * 50, "loc": [0.0] * 100})
        d = frame.with_columns(
            d = expr.stats.norm.rvs("loc", 1.0, random_state=5).over("g"))["d"].to_list()
        assert d[:50] == d[50:]

        d = (frame.group_by("g", maintain_order=True)
            .agg(expr.stats.norm.rvs("loc", 1.0, random_state=5)))["loc"].to_list()
        assert d[0] == d[1]

        # ... and it is not a property of the seed: an unseeded expression draws one
        # base seed per call, and the call is flat, so the groups still coincide
        d = frame.with_columns(
            d = expr.stats.norm.rvs("loc", 1.0).over("g"))["d"].to_list()
        assert d[:50] == d[50:]

        # ... and a global row index is the documented fix
        d = (frame.with_row_index("i")
            .with_columns(d = expr.stats.norm.rvs("loc", 1.0, random_state=5, index="i").over("g"))
            )["d"].to_list()
        assert d[:50] != d[50:]

        # Documented caveat: independent columns need distinct seeds
        out = pl.DataFrame({"loc": [0.0] * 100}).with_columns(
            x = expr.stats.norm.rvs("loc", 1.0, random_state=1),
            y = expr.stats.norm.rvs("loc", 1.0, random_state=2),
        )
        assert out["x"].to_list() != out["y"].to_list()

    def test_12(self):
        # The expression must accept the same seeds the eager form does, which means
        # the whole u64 range has to survive the pickled kwargs boundary
        for random_state in [0, 2**53, 2**63 - 1, 2**63, 2**64 - 1]:
            out = (pl.LazyFrame({"loc": [0.0] * 4})
                .select(d = expr.stats.norm.rvs("loc", 1.0, random_state=random_state))
                .collect())
            assert out.height == 4
            assert all(math.isfinite(v) for v in out["d"].to_list())

        # Seeds either side of the signed boundary stay distinct
        def draw(random_state):
            return (pl.LazyFrame({"loc": [0.0] * 50})
                .select(d = expr.stats.norm.rvs("loc", 1.0, random_state=random_state))
                .collect())["d"].to_list()
        assert draw(2**63 - 1) != draw(2**63)

        # Rejected the same way the eager form rejects them, and on the Python side -
        # `_seed_to_i64` raises while the expression is being built, not at collect
        for random_state in ["abc", -1, 1.5, 2**64]:
            with pytest.raises(Exception):
                expr.stats.norm.rvs("loc", 1.0, random_state=random_state)

#-----------------------------------------------------------------------------#
# ---- NORM.PDF(x, loc, scale)
#-----------------------------------------------------------------------------#
class TestNormPDF:
    def test_01(self):
        xs     = np.array([0.0, 1.0, -1.0, 2.0, 3.0, 6.0, 5.0, 7.0, -3.0, 0.0,  0.0,  0.0, 100.0, -100.0, 1e4, 3.79e-99])
        locs   = np.array([0.0, 0.0,  0.0, 0.0, 0.0, 0.0, 5.0, 5.0, -5.0, 0.0,  0.0,  0.0,   0.0,    0.0, 1e4, 0.0])
        scales = np.array([1.0, 1.0,  1.0, 1.0, 1.0, 1.0, 1.0, 2.0,  2.0, 100.0, 0.01, 1e6,   1.0,    1.0, 1e3, 1e-100])
        outs = np.array([rl.norm.pdf(x, loc, scale) for (x, loc, scale) in zip(xs, locs, scales)])
        refs = sc.norm.pdf(xs, locs, scales)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
 
    def test_02(self):
        rng    = np.random.RandomState(42)
        xs     = rng.uniform(-1000.0, 1000.0, 1000)
        locs   = rng.uniform(-1000.0, 1000.0, 1000)
        scales = rng.uniform(0.00001, 1000.0, 1000)
        outs = np.array([rl.norm.pdf(x, loc, scale) for (x, loc, scale) in zip(xs, locs, scales)])
        refs = sc.norm.pdf(xs, locs, scales)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
 
    def test_03(self):
        xs     = np.array([0.0,  1e6, -1e6, 700.0, -700.0, 1e-300, -1e-300, 0.0,  0.0,  1e4,  -1e4])
        locs   = np.array([0.0,  1e6, -1e6,   0.0,    0.0,    0.0,     0.0, 1e6, -1e6,  0.0,   0.0])
        scales = np.array([1e-6, 1e3,  1e3,   1.0,    1.0,    1.0,     1.0, 1e6,  1e6, 1e-3,  1e-3])
        outs = np.array([rl.norm.pdf(x, loc, scale) for (x, loc, scale) in zip(xs, locs, scales)])
        refs = sc.norm.pdf(xs, locs, scales)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
        assert rl.norm.pdf(1e10, 0.0, 1.0) == 0.0
        assert rl.norm.pdf(-1e10, 0.0, 1.0) == 0.0
        assert rl.norm.pdf(0.0, 0.0, float('inf')) == 0.0
 
    def test_04(self):
        for x in [float('inf'), float('-inf'), float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.norm.pdf(x, 0.0, 1.0)
 
    def test_05(self):
        for loc in [float('inf'), float('-inf'), float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.norm.pdf(0.0, loc, 1.0)
 
    def test_06(self):
        for scale in [0.0, -1.0, -0.5, float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.norm.pdf(0.0, 0.0, scale)

    def test_07(self):
        # Multiple Polars Series
        assert rl.norm.pdf(pl.Series([-1.0, 1.0])).to_list() == [
            rl.norm.pdf(-1.0), rl.norm.pdf(1.0)
        ]
        assert rl.norm.pdf(2.0, pl.Series([0.0, 1.0])).to_list() == [
            rl.norm.pdf(2.0, 0.0), rl.norm.pdf(2.0, 1.0)
        ]
        assert rl.norm.pdf(pl.Series([0.0, 7.0]), pl.Series([0.0, 5.0]),
                           pl.Series([1.0, 2.0])).to_list() == [
            rl.norm.pdf(0.0, 0.0, 1.0), rl.norm.pdf(7.0, 5.0, 2.0)
        ]

        # A length-1 Series broadcasts like a scalar
        assert rl.norm.pdf(pl.Series([-1.0, 1.0]), pl.Series([0.0])).to_list() == [
            rl.norm.pdf(-1.0), rl.norm.pdf(1.0)
        ]

        # The result is Float64 and named after the first Series argument
        assert rl.norm.pdf(pl.Series("x", [-1.0, 1.0])).name == "x"
        assert rl.norm.pdf(2.0, pl.Series("loc", [0.0, 1.0])).name == "loc"
        assert rl.norm.pdf(2.0, 0.0, pl.Series("scale", [1.0, 2.0])).name == "scale"
        assert rl.norm.pdf(pl.Series([-1.0, 1.0])).dtype == pl.Float64

        # An integer column is cast to Float64, it is not rejected
        assert rl.norm.pdf(pl.Series([1, 2])).to_list() == [
            rl.norm.pdf(1.0), rl.norm.pdf(2.0)
        ]

        # A DataFrame column is just a Series
        frame = pl.DataFrame({"x": [0.0, 7.0], "loc": [0.0, 5.0], "scale": [1.0, 2.0]})
        assert rl.norm.pdf(frame["x"], frame["loc"], frame["scale"]).to_list() == [
            rl.norm.pdf(0.0, 0.0, 1.0), rl.norm.pdf(7.0, 5.0, 2.0)
        ]

        # The density is symmetric about `loc`, row by row
        assert rl.norm.pdf(pl.Series([-2.0, -1.0, 0.0, 1.0, 2.0])).to_list() == \
               rl.norm.pdf(pl.Series([2.0, 1.0, 0.0, -1.0, -2.0])).to_list()

        # Input Violations
        assert rl.norm.pdf(pl.Series([2.0, None])).to_list()[1] is None
        assert rl.norm.pdf(2.0, pl.Series([0.0, None])).to_list()[1] is None
        assert rl.norm.pdf(2.0, 0.0, pl.Series([1.0, None])).to_list()[1] is None
        assert all(x is None for x in rl.norm.pdf(pl.Series([None, None])).to_list())
        assert rl.norm.pdf(pl.Series([2.0, float("inf")])).to_list()[1] is None       # x not finite
        assert rl.norm.pdf(pl.Series([2.0, float("-inf")])).to_list()[1] is None      # x not finite
        assert rl.norm.pdf(pl.Series([2.0, float("nan")])).to_list()[1] is None       # x not finite
        assert rl.norm.pdf(2.0, pl.Series([0.0, float("inf")])).to_list()[1] is None  # loc not finite
        assert rl.norm.pdf(2.0, pl.Series([0.0, float("nan")])).to_list()[1] is None  # loc not finite
        assert rl.norm.pdf(2.0, 0.0, pl.Series([1.0, 0.0])).to_list()[1] is None      # scale <= 0
        assert rl.norm.pdf(2.0, 0.0, pl.Series([1.0, -1.0])).to_list()[1] is None     # scale <= 0
        assert rl.norm.pdf(2.0, 0.0, pl.Series([1.0, float("nan")])).to_list()[1] is None

        # `scale = +inf` is a value, not a violation: the density flattens onto 0
        assert rl.norm.pdf(0.0, 0.0, pl.Series([float("inf")])).to_list() == [0.0]

        # The far tails underflow to 0, which is a value and not a violation
        assert rl.norm.pdf(pl.Series([1e10, -1e10])).to_list() == [0.0, 0.0]

        # The scalar path stays strict where the Series path nulls
        with pytest.raises(Exception):
            rl.norm.pdf(2.0, 0.0, 0.0)

        # Length of inputs mismatch
        with pytest.raises(ValueError, match="lengths don't match"):
            rl.norm.pdf(pl.Series([-1.0, 0.0, 1.0]), pl.Series([0.0, 1.0]))

    def test_08(self):
        data = {"x": [0.0, 7.0], "loc": [0.0, 5.0], "scale": [1.0, 2.0]}
        want = [rl.norm.pdf(0.0, 0.0, 1.0), rl.norm.pdf(7.0, 5.0, 2.0)]

        # Polars DataFrame
        out = pl.DataFrame(data).with_columns(
            result = expr.stats.norm.pdf("x", "loc", "scale"))
        assert out.columns == ["x", "loc", "scale", "result"]
        assert out["result"].dtype == pl.Float64
        assert out["result"].to_list() == want

        # Polars LazyFrame
        assert (pl.LazyFrame(data)
            .select(result = expr.stats.norm.pdf(pl.col("x"), pl.col("loc"), pl.col("scale")))
            .collect())["result"].to_list() == want

        # Literals broadcast against columns
        assert (pl.LazyFrame({"x": [-1.0, 2.0]})
            .select(result = expr.stats.norm.pdf("x", 0.0, 3.0))
            .collect())["result"].to_list() == [
                rl.norm.pdf(-1.0, 0.0, 3.0), rl.norm.pdf(2.0, 0.0, 3.0)]

        # `loc` and `scale` default to 0 and 1 and are broadcastable per row
        assert (pl.LazyFrame({"x": [-1.0, 2.0], "loc": [0.0, 1.0]})
            .select(result = expr.stats.norm.pdf("x", "loc"))
            .collect())["result"].to_list() == [
                rl.norm.pdf(-1.0), rl.norm.pdf(2.0, 1.0)]

        # A bad row nulls that row rather than aborting the query
        assert (pl.LazyFrame({"x": [0.5, float("inf"), float("nan"), None]})
            .select(result = expr.stats.norm.pdf("x"))
            .collect())["result"].to_list() == [rl.norm.pdf(0.5), None, None, None]
        assert (pl.LazyFrame({"loc": [0.0, float("inf"), None]})
            .select(result = expr.stats.norm.pdf(2.0, "loc"))
            .collect())["result"].to_list() == [rl.norm.pdf(2.0), None, None]
        assert (pl.LazyFrame({"scale": [1.0, 0.0, -1.0, float("nan"), None]})
            .select(result = expr.stats.norm.pdf(2.0, 0.0, "scale"))
            .collect())["result"].to_list() == [rl.norm.pdf(2.0), None, None, None, None]

        # The streaming engine agrees with the in-memory one
        lf = pl.LazyFrame({"x": [i / 10 - 10.0 for i in range(200)]}) \
            .select(result = expr.stats.norm.pdf("x", 0.0, 2.0))
        assert lf.collect(engine="streaming")["result"].to_list() == \
               lf.collect(engine="in-memory")["result"].to_list()

#-----------------------------------------------------------------------------#
# ---- NORM.CDF(x, loc, scale)
#-----------------------------------------------------------------------------#
class TestNormCDF:
    def test_01(self):
        xs     = np.array([0,  1, -1,  0,  1,  2,  0,   0,  1, -1,  10, -10, 100,   1,   1, 1000, -1000,  5,    0,  -5,  38, -38])
        locs   = np.array([0,  0,  0,  1,  1,  0,  0,   0,  0,  0,   0,   0, 100,   0,   0, 1000, -1000, 10,  -10, -10,   0,   0])
        scales = np.array([1,  1,  1,  1,  1,  1,  2, 0.5,  2,  2,   1,   1,  10, 1e-6, 1e6,  100,   100,  2,    1,   2,   1,   1])
        outs = np.array([rl.norm.cdf(x, loc, scale) for (x, loc, scale) in zip(xs, locs, scales)])
        refs = sc.norm.cdf(xs, locs, scales)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
 
    def test_02(self):
        rng    = np.random.RandomState(101)
        xs     = rng.uniform(-1000.0, 1000.0, 1000)
        locs   = rng.uniform(-1000.0, 1000.0, 1000)
        scales = rng.uniform(0.00001, 1000.0, 1000)
        outs = np.array([rl.norm.cdf(x, loc, scale) for (x, loc, scale) in zip(xs, locs, scales)])
        refs = sc.norm.cdf(xs, locs, scales)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
 
    def test_03(self):
        xs     = np.array([38.0, -38.0,  1e4, -1e4, 0.0,  0.0, 700.0, -700.0, 1e-300, -1e-300])
        locs   = np.array([ 0.0,   0.0,  0.0,  0.0, 1e6, -1e6,   0.0,    0.0,    0.0,      0.0])
        scales = np.array([ 1.0,   1.0, 1e-3, 1e-3, 1e6,  1e6,   1.0,    1.0,    1.0,      1.0])
        outs = np.array([rl.norm.cdf(x, loc, scale) for (x, loc, scale) in zip(xs, locs, scales)])
        refs = sc.norm.cdf(xs, locs, scales)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
        assert rl.norm.cdf(1e10, 0.0, 1.0) == 1.0
        assert rl.norm.cdf(-1e10, 0.0, 1.0) == 0.0
        assert rl.norm.cdf(0.0, 0.0, float('inf')) == 0.5
 
    def test_04(self):
        for x in [float('inf'), float('-inf'), float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.norm.cdf(x, 0.0, 1.0)
 
    def test_05(self):
        for loc in [float('inf'), float('-inf'), float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.norm.cdf(0.0, loc, 1.0)
 
    def test_06(self):
        for scale in [0.0, -1.0, -0.5, float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.norm.cdf(0.0, 0.0, scale)

    def test_07(self):
        # Multiple Polars Series
        assert rl.norm.cdf(pl.Series([-1.0, 1.0])).to_list() == [
            rl.norm.cdf(-1.0), rl.norm.cdf(1.0)
        ]
        assert rl.norm.cdf(2.0, pl.Series([0.0, 1.0])).to_list() == [
            rl.norm.cdf(2.0, 0.0), rl.norm.cdf(2.0, 1.0)
        ]
        assert rl.norm.cdf(pl.Series([0.0, 7.0]), pl.Series([0.0, 5.0]),
                           pl.Series([1.0, 2.0])).to_list() == [
            rl.norm.cdf(0.0, 0.0, 1.0), rl.norm.cdf(7.0, 5.0, 2.0)
        ]

        # A length-1 Series broadcasts like a scalar
        assert rl.norm.cdf(pl.Series([-1.0, 1.0]), pl.Series([0.0])).to_list() == [
            rl.norm.cdf(-1.0), rl.norm.cdf(1.0)
        ]

        # The result is Float64 and named after the first Series argument
        assert rl.norm.cdf(pl.Series("x", [-1.0, 1.0])).name == "x"
        assert rl.norm.cdf(2.0, pl.Series("loc", [0.0, 1.0])).name == "loc"
        assert rl.norm.cdf(pl.Series([-1.0, 1.0])).dtype == pl.Float64

        # An integer column is cast to Float64, it is not rejected
        assert rl.norm.cdf(pl.Series([0, 1])).to_list() == [
            rl.norm.cdf(0.0), rl.norm.cdf(1.0)
        ]

        # `cdf` and `sf` are complements row by row, and `cdf(loc) == 0.5`
        xs = pl.Series([-3.0, -1.0, 0.0, 1.0, 3.0])
        assert [c + s for c, s in zip(rl.norm.cdf(xs).to_list(),
                                      rl.norm.sf(xs).to_list())] == \
               pytest.approx([1.0] * 5, abs=abs_thresh, rel=rel_thresh)
        assert rl.norm.cdf(pl.Series([0.0])).to_list() == [0.5]

        # Monotone non-decreasing down the column
        vals = rl.norm.cdf(xs).to_list()
        assert vals == sorted(vals)

        # Input Violations
        assert rl.norm.cdf(pl.Series([2.0, None])).to_list()[1] is None
        assert rl.norm.cdf(2.0, pl.Series([0.0, None])).to_list()[1] is None
        assert rl.norm.cdf(2.0, 0.0, pl.Series([1.0, None])).to_list()[1] is None
        assert all(x is None for x in rl.norm.cdf(pl.Series([None, None])).to_list())
        assert rl.norm.cdf(pl.Series([2.0, float("inf")])).to_list()[1] is None       # x not finite
        assert rl.norm.cdf(pl.Series([2.0, float("-inf")])).to_list()[1] is None      # x not finite
        assert rl.norm.cdf(pl.Series([2.0, float("nan")])).to_list()[1] is None       # x not finite
        assert rl.norm.cdf(2.0, pl.Series([0.0, float("inf")])).to_list()[1] is None  # loc not finite
        assert rl.norm.cdf(2.0, 0.0, pl.Series([1.0, 0.0])).to_list()[1] is None      # scale <= 0
        assert rl.norm.cdf(2.0, 0.0, pl.Series([1.0, -1.0])).to_list()[1] is None     # scale <= 0
        assert rl.norm.cdf(2.0, 0.0, pl.Series([1.0, float("nan")])).to_list()[1] is None

        # `scale = +inf` is a value, not a violation: every point sits at the median
        assert rl.norm.cdf(2.0, 0.0, pl.Series([float("inf")])).to_list() == [0.5]

        # The far tails saturate at 0 and 1, which are values and not violations
        assert rl.norm.cdf(pl.Series([-1e10, 1e10])).to_list() == [0.0, 1.0]

        # The scalar path stays strict where the Series path nulls
        with pytest.raises(Exception):
            rl.norm.cdf(2.0, 0.0, 0.0)

        # Length of inputs mismatch
        with pytest.raises(ValueError, match="lengths don't match"):
            rl.norm.cdf(pl.Series([-1.0, 0.0, 1.0]), pl.Series([0.0, 1.0]))

    def test_08(self):
        data = {"x": [0.0, 7.0], "loc": [0.0, 5.0], "scale": [1.0, 2.0]}
        want = [rl.norm.cdf(0.0, 0.0, 1.0), rl.norm.cdf(7.0, 5.0, 2.0)]

        out = pl.DataFrame(data).with_columns(
            result = expr.stats.norm.cdf("x", "loc", "scale"))
        assert out["result"].dtype == pl.Float64
        assert out["result"].to_list() == want

        assert (pl.LazyFrame(data)
            .select(result = expr.stats.norm.cdf(pl.col("x"), pl.col("loc"), pl.col("scale")))
            .collect())["result"].to_list() == want

        # `cdf` and `sf` are complements inside a single query
        out = (pl.LazyFrame({"x": [-3.0, -1.0, 0.0, 1.0, 3.0]})
            .select(c = expr.stats.norm.cdf("x", 1.0, 2.0),
                    s = expr.stats.norm.sf("x", 1.0, 2.0))
            .collect())
        assert [c + s for c, s in zip(out["c"].to_list(), out["s"].to_list())] == \
               pytest.approx([1.0] * 5, abs=abs_thresh, rel=rel_thresh)

        # A bad row nulls that row rather than aborting the query
        assert (pl.LazyFrame({"x": [0.5, float("inf"), float("nan"), None]})
            .select(result = expr.stats.norm.cdf("x"))
            .collect())["result"].to_list() == [rl.norm.cdf(0.5), None, None, None]
        assert (pl.LazyFrame({"scale": [1.0, 0.0, -1.0, None]})
            .select(result = expr.stats.norm.cdf(2.0, 0.0, "scale"))
            .collect())["result"].to_list() == [rl.norm.cdf(2.0), None, None, None]

        # The streaming engine agrees with the in-memory one
        lf = pl.LazyFrame({"x": [i / 10 - 10.0 for i in range(200)]}) \
            .select(result = expr.stats.norm.cdf("x", 0.0, 2.0))
        assert lf.collect(engine="streaming")["result"].to_list() == \
               lf.collect(engine="in-memory")["result"].to_list()

#-----------------------------------------------------------------------------#
# ---- NORM.SF(x, loc, scale)
#-----------------------------------------------------------------------------#
class TestNormSF:
    def test_01(self):
        xs     = np.array([0,  1, -1,  0,  1,  2,  0,   0,  1, -1,  10, -10, 100,   1,   1, 1000, -1000,  5,    0,  -5,  38, -38])
        locs   = np.array([0,  0,  0,  1,  1,  0,  0,   0,  0,  0,   0,   0, 100,   0,   0, 1000, -1000, 10,  -10, -10,   0,   0])
        scales = np.array([1,  1,  1,  1,  1,  1,  2, 0.5,  2,  2,   1,   1,  10, 1e-6, 1e6,  100,   100,  2,    1,   2,   1,   1])
        outs = np.array([rl.norm.sf(x, loc, scale) for (x, loc, scale) in zip(xs, locs, scales)])
        refs = sc.norm.sf(xs, locs, scales)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
 
    def test_02(self):
        rng    = np.random.RandomState(202)
        xs     = rng.uniform(-1000.0, 1000.0, 1000)
        locs   = rng.uniform(-1000.0, 1000.0, 1000)
        scales = rng.uniform(0.00001, 1000.0, 1000)
        outs = np.array([rl.norm.sf(x, loc, scale) for (x, loc, scale) in zip(xs, locs, scales)])
        refs = sc.norm.sf(xs, locs, scales)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
 
    def test_03(self):
        xs     = np.array([38.0, -38.0,  1e4, -1e4, 0.0,  0.0, 700.0, -700.0, 1e-300, -1e-300])
        locs   = np.array([ 0.0,   0.0,  0.0,  0.0, 1e6, -1e6,   0.0,    0.0,    0.0,      0.0])
        scales = np.array([ 1.0,   1.0, 1e-3, 1e-3, 1e6,  1e6,   1.0,    1.0,    1.0,      1.0])
        outs = np.array([rl.norm.sf(x, loc, scale) for (x, loc, scale) in zip(xs, locs, scales)])
        refs = sc.norm.sf(xs, locs, scales)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
        assert rl.norm.sf(1e10, 0.0, 1.0) == 0.0
        assert rl.norm.sf(-1e10, 0.0, 1.0) == 1.0
        assert rl.norm.sf(0.0, 0.0, float('inf')) == 0.5
 
    def test_04(self):
        for x in [float('inf'), float('-inf'), float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.norm.sf(x, 0.0, 1.0)
 
    def test_05(self):
        for loc in [float('inf'), float('-inf'), float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.norm.sf(0.0, loc, 1.0)
 
    def test_06(self):
        for scale in [0.0, -1.0, -0.5, float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.norm.sf(0.0, 0.0, scale)

    def test_07(self):
        # Multiple Polars Series
        assert rl.norm.sf(pl.Series([-1.0, 1.0])).to_list() == [
            rl.norm.sf(-1.0), rl.norm.sf(1.0)
        ]
        assert rl.norm.sf(2.0, pl.Series([0.0, 1.0])).to_list() == [
            rl.norm.sf(2.0, 0.0), rl.norm.sf(2.0, 1.0)
        ]
        assert rl.norm.sf(pl.Series([0.0, 7.0]), pl.Series([0.0, 5.0]),
                          pl.Series([1.0, 2.0])).to_list() == [
            rl.norm.sf(0.0, 0.0, 1.0), rl.norm.sf(7.0, 5.0, 2.0)
        ]

        # A length-1 Series broadcasts like a scalar
        assert rl.norm.sf(pl.Series([-1.0, 1.0]), pl.Series([0.0])).to_list() == [
            rl.norm.sf(-1.0), rl.norm.sf(1.0)
        ]

        # The result is Float64 and named after the first Series argument
        assert rl.norm.sf(pl.Series("x", [-1.0, 1.0])).name == "x"
        assert rl.norm.sf(2.0, pl.Series("loc", [0.0, 1.0])).name == "loc"
        assert rl.norm.sf(pl.Series([-1.0, 1.0])).dtype == pl.Float64

        # An integer column is cast to Float64, it is not rejected
        assert rl.norm.sf(pl.Series([0, 1])).to_list() == [
            rl.norm.sf(0.0), rl.norm.sf(1.0)
        ]

        # Symmetry: `sf(loc + d) == cdf(loc - d)`, row by row
        ds = pl.Series([0.5, 1.0, 2.0, 3.0])
        assert rl.norm.sf(ds).to_list() == pytest.approx(
            rl.norm.cdf(-ds).to_list(), abs=abs_thresh, rel=rel_thresh)
        assert rl.norm.sf(pl.Series([0.0])).to_list() == [0.5]

        # Monotone non-increasing down the column
        vals = rl.norm.sf(pl.Series([-3.0, -1.0, 0.0, 1.0, 3.0])).to_list()
        assert vals == sorted(vals, reverse=True)

        # Input Violations
        assert rl.norm.sf(pl.Series([2.0, None])).to_list()[1] is None
        assert rl.norm.sf(2.0, pl.Series([0.0, None])).to_list()[1] is None
        assert rl.norm.sf(2.0, 0.0, pl.Series([1.0, None])).to_list()[1] is None
        assert all(x is None for x in rl.norm.sf(pl.Series([None, None])).to_list())
        assert rl.norm.sf(pl.Series([2.0, float("inf")])).to_list()[1] is None       # x not finite
        assert rl.norm.sf(pl.Series([2.0, float("-inf")])).to_list()[1] is None      # x not finite
        assert rl.norm.sf(pl.Series([2.0, float("nan")])).to_list()[1] is None       # x not finite
        assert rl.norm.sf(2.0, pl.Series([0.0, float("inf")])).to_list()[1] is None  # loc not finite
        assert rl.norm.sf(2.0, 0.0, pl.Series([1.0, 0.0])).to_list()[1] is None      # scale <= 0
        assert rl.norm.sf(2.0, 0.0, pl.Series([1.0, -1.0])).to_list()[1] is None     # scale <= 0
        assert rl.norm.sf(2.0, 0.0, pl.Series([1.0, float("nan")])).to_list()[1] is None

        # `scale = +inf` is a value, not a violation: every point sits at the median
        assert rl.norm.sf(2.0, 0.0, pl.Series([float("inf")])).to_list() == [0.5]

        # The far tails saturate at 1 and 0, which are values and not violations
        assert rl.norm.sf(pl.Series([-1e10, 1e10])).to_list() == [1.0, 0.0]

        # The scalar path stays strict where the Series path nulls
        with pytest.raises(Exception):
            rl.norm.sf(2.0, 0.0, 0.0)

        # Length of inputs mismatch
        with pytest.raises(ValueError, match="lengths don't match"):
            rl.norm.sf(pl.Series([-1.0, 0.0, 1.0]), pl.Series([0.0, 1.0]))

    def test_08(self):
        data = {"x": [0.0, 7.0], "loc": [0.0, 5.0], "scale": [1.0, 2.0]}
        want = [rl.norm.sf(0.0, 0.0, 1.0), rl.norm.sf(7.0, 5.0, 2.0)]

        out = pl.DataFrame(data).with_columns(
            result = expr.stats.norm.sf("x", "loc", "scale"))
        assert out["result"].dtype == pl.Float64
        assert out["result"].to_list() == want

        assert (pl.LazyFrame(data)
            .select(result = expr.stats.norm.sf(pl.col("x"), pl.col("loc"), pl.col("scale")))
            .collect())["result"].to_list() == want

        # Symmetry holds inside a single query too
        out = (pl.LazyFrame({"d": [0.5, 1.0, 2.0, 3.0]})
            .select(s = expr.stats.norm.sf("d", 0.0, 2.0),
                    c = expr.stats.norm.cdf(-pl.col("d"), 0.0, 2.0))
            .collect())
        assert out["s"].to_list() == pytest.approx(
            out["c"].to_list(), abs=abs_thresh, rel=rel_thresh)

        # A bad row nulls that row rather than aborting the query
        assert (pl.LazyFrame({"x": [0.5, float("inf"), float("nan"), None]})
            .select(result = expr.stats.norm.sf("x"))
            .collect())["result"].to_list() == [rl.norm.sf(0.5), None, None, None]
        assert (pl.LazyFrame({"scale": [1.0, 0.0, -1.0, None]})
            .select(result = expr.stats.norm.sf(2.0, 0.0, "scale"))
            .collect())["result"].to_list() == [rl.norm.sf(2.0), None, None, None]

        # The streaming engine agrees with the in-memory one
        lf = pl.LazyFrame({"x": [i / 10 - 10.0 for i in range(200)]}) \
            .select(result = expr.stats.norm.sf("x", 0.0, 2.0))
        assert lf.collect(engine="streaming")["result"].to_list() == \
               lf.collect(engine="in-memory")["result"].to_list()

#-----------------------------------------------------------------------------#
# ---- NORM.PPF(q, loc, scale)
#-----------------------------------------------------------------------------#
class TestNormPPF:
    def test_01(self):
        qs     = np.array([0.5, 0.8413447460685429, 0.15865525393145707, 0.5, 0.8413447460685429,
                            0.9772498680518208, 0.5, 0.5, 0.8413447460685429, 0.15865525393145707,
                            0.9999, 0.0001, 0.5, 0.5, 0.5, 0.5, 0.5, 0.15865525393145707, 0.5, 0.15865525393145707])
        locs   = np.array([0,   0,   0,   1,   1,   0,   0,   0,   0,   0,   0,    0, 100,   0,   0, 1000, -1000, 10, -10, -10])
        scales = np.array([1,   1,   1,   1,   1,   1,   2, 0.5,   2,   2,   1,    1,  10, 1e-6, 1e6,  100,   100,  2,   1,   2])
        outs = np.array([rl.norm.ppf(q, loc, scale) for (q, loc, scale) in zip(qs, locs, scales)])
        refs = sc.norm.ppf(qs, locs, scales)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
 
    def test_02(self):
        rng    = np.random.RandomState(303)
        qs     = rng.uniform(0.00001, 0.99999, 1000)
        locs   = rng.uniform(-1000.0, 1000.0, 1000)
        scales = rng.uniform(0.00001, 1000.0, 1000)
        outs = np.array([rl.norm.ppf(q, loc, scale) for (q, loc, scale) in zip(qs, locs, scales)])
        refs = sc.norm.ppf(qs, locs, scales)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
 
    def test_03(self):
        qs     = np.array([0.0, 1.0, 1e-15, 1 - 1e-15, 1e-300, 1 - 1e-300, 0.99999, 0.00001,  0.5,  0.5,  0.5, 0.5, 5e-324, 1 - 1e-16])
        locs   = np.array([0.0, 0.0,   0.0,       0.0,    0.0,        0.0,     0.0,     0.0,  1e6, -1e6,  0.0, 0.0,    0.0,       0.0])
        scales = np.array([1.0, 1.0,   1.0,       1.0,    1.0,        1.0,     1.0,     1.0, 1e-6,  1e6,  1e6, 1e6,    1.0,       1.0])
        outs = np.array([rl.norm.ppf(q, loc, scale) for (q, loc, scale) in zip(qs, locs, scales)])
        refs = sc.norm.ppf(qs, locs, scales)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
        # Degenerate scale = +inf pushes each tail to its infinite bound, while the
        # median short-circuit still returns loc (SciPy yields nan here)
        assert rl.norm.ppf(0.3, 0.0, float('inf')) == float('-inf')
        assert rl.norm.ppf(0.7, 0.0, float('inf')) == float('inf')
        assert rl.norm.ppf(0.5, 4.0, float('inf')) == 4.0
 
    def test_04(self):
        for q in [-0.1, -1.0, 1.1, 2.0, float('inf'), float('-inf'), float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.norm.ppf(q, 0.0, 1.0)
 
    def test_05(self):
        for loc in [float('inf'), float('-inf'), float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.norm.ppf(0.5, loc, 1.0)
 
    def test_06(self):
        for scale in [0.0, -1.0, -0.5, float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.norm.ppf(0.5, 0.0, scale)

    def test_07(self):
        # Multiple Polars Series
        assert rl.norm.ppf(pl.Series([0.25, 0.75])).to_list() == [
            rl.norm.ppf(0.25), rl.norm.ppf(0.75)
        ]
        assert rl.norm.ppf(pl.Series([0.5, 0.95]), pl.Series([0.0, 5.0]),
                           pl.Series([1.0, 2.0])).to_list() == [
            rl.norm.ppf(0.5, 0.0, 1.0), rl.norm.ppf(0.95, 5.0, 2.0)
        ]

        # A length-1 Series broadcasts like a scalar
        assert rl.norm.ppf(pl.Series([0.25, 0.75]), pl.Series([2.0])).to_list() == [
            rl.norm.ppf(0.25, 2.0), rl.norm.ppf(0.75, 2.0)
        ]

        # The result is Float64 and named after the first Series argument
        assert rl.norm.ppf(pl.Series("q", [0.25, 0.75])).name == "q"
        assert rl.norm.ppf(0.5, pl.Series("loc", [0.0, 1.0])).name == "loc"
        assert rl.norm.ppf(pl.Series([0.25, 0.75])).dtype == pl.Float64

        # An integer column is cast to Float64, it is not rejected - and 0 / 1 are the
        # infinite bounds, not a violation
        assert rl.norm.ppf(pl.Series([0, 1])).to_list() == [
            rl.norm.ppf(0.0), rl.norm.ppf(1.0)
        ]

        # `ppf` inverts `cdf` row by row
        qs = pl.Series([0.05, 0.25, 0.5, 0.75, 0.95])
        assert rl.norm.cdf(rl.norm.ppf(qs, 1.0, 2.0), 1.0, 2.0).to_list() == \
               pytest.approx(qs.to_list(), abs=abs_thresh, rel=rel_thresh)

        # ... and is antisymmetric about the median: `ppf(0.5) == loc` exactly, and the
        # two tails are mirror images. This is where `norm` differs from `expon`, whose
        # support is one-sided.
        assert rl.norm.ppf(pl.Series([0.5]), 4.0, 3.0).to_list() == [4.0]
        assert rl.norm.ppf(pl.Series([0.1, 0.2, 0.3])).to_list() == pytest.approx(
            [-v for v in rl.norm.ppf(pl.Series([0.9, 0.8, 0.7])).to_list()],
            abs=abs_thresh, rel=rel_thresh)

        # Documented boundaries: q == 0 and q == 1 are the infinite bounds, and a
        # degenerate scale pushes each tail to its bound while the median still
        # short-circuits to `loc`
        assert rl.norm.ppf(pl.Series([0.0, 1.0]), 7.0).to_list() == [
            float("-inf"), float("inf")]
        assert rl.norm.ppf(pl.Series([0.3, 0.7]), 0.0, float("inf")).to_list() == [
            float("-inf"), float("inf")]
        assert rl.norm.ppf(0.5, 4.0, pl.Series([float("inf")])).to_list() == [4.0]

        # Input Violations
        assert rl.norm.ppf(pl.Series([0.5, None])).to_list()[1] is None
        assert rl.norm.ppf(0.5, pl.Series([0.0, None])).to_list()[1] is None
        assert rl.norm.ppf(0.5, 0.0, pl.Series([1.0, None])).to_list()[1] is None
        assert all(x is None for x in rl.norm.ppf(pl.Series([None, None])).to_list())
        assert rl.norm.ppf(pl.Series([0.5, -0.1])).to_list()[1] is None               # q outside [0; 1]
        assert rl.norm.ppf(pl.Series([0.5, 1.1])).to_list()[1] is None                # q outside [0; 1]
        assert rl.norm.ppf(pl.Series([0.5, float("nan")])).to_list()[1] is None       # q not finite
        assert rl.norm.ppf(pl.Series([0.5, float("inf")])).to_list()[1] is None       # q not finite
        assert rl.norm.ppf(0.5, pl.Series([0.0, float("inf")])).to_list()[1] is None  # loc not finite
        assert rl.norm.ppf(0.5, 0.0, pl.Series([1.0, 0.0])).to_list()[1] is None      # scale <= 0
        assert rl.norm.ppf(0.5, 0.0, pl.Series([1.0, -1.0])).to_list()[1] is None     # scale <= 0
        assert rl.norm.ppf(0.5, 0.0, pl.Series([1.0, float("nan")])).to_list()[1] is None

        # The scalar path stays strict where the Series path nulls
        with pytest.raises(Exception):
            rl.norm.ppf(1.5)

        # Length of inputs mismatch
        with pytest.raises(ValueError, match="lengths don't match"):
            rl.norm.ppf(pl.Series([0.25, 0.5, 0.75]), pl.Series([0.0, 1.0]))

    def test_08(self):
        data = {"q": [0.5, 0.95], "loc": [0.0, 5.0], "scale": [1.0, 2.0]}
        want = [rl.norm.ppf(0.5, 0.0, 1.0), rl.norm.ppf(0.95, 5.0, 2.0)]

        out = pl.DataFrame(data).with_columns(
            result = expr.stats.norm.ppf("q", "loc", "scale"))
        assert out["result"].dtype == pl.Float64
        assert out["result"].to_list() == want

        assert (pl.LazyFrame(data)
            .select(result = expr.stats.norm.ppf(pl.col("q"), pl.col("loc"), pl.col("scale")))
            .collect())["result"].to_list() == want

        # `ppf` and `cdf` are inverse inside a single query
        out = (pl.LazyFrame({"q": [0.05, 0.25, 0.5, 0.75, 0.95]})
            .select(back = expr.stats.norm.cdf(
                expr.stats.norm.ppf("q", 1.0, 2.0), 1.0, 2.0))
            .collect())
        assert out["back"].to_list() == pytest.approx(
            [0.05, 0.25, 0.5, 0.75, 0.95], abs=abs_thresh, rel=rel_thresh)

        # `ppf(q)` and `isf(1 - q)` agree
        out = (pl.LazyFrame({"q": [0.05, 0.25, 0.5, 0.75, 0.95]})
            .select(p = expr.stats.norm.ppf("q", 1.0, 2.0),
                    i = expr.stats.norm.isf(1.0 - pl.col("q"), 1.0, 2.0))
            .collect())
        assert out["p"].to_list() == pytest.approx(
            out["i"].to_list(), abs=abs_thresh, rel=rel_thresh)

        # The infinite bounds survive the Float64 output dtype
        assert (pl.LazyFrame({"q": [0.0, 1.0]})
            .select(result = expr.stats.norm.ppf("q", 7.0))
            .collect())["result"].to_list() == [float("-inf"), float("inf")]

        # A bad row nulls that row rather than aborting the query
        assert (pl.LazyFrame({"q": [0.5, -0.1, 1.1, float("nan"), None]})
            .select(result = expr.stats.norm.ppf("q"))
            .collect())["result"].to_list() == [rl.norm.ppf(0.5), None, None, None, None]
        assert (pl.LazyFrame({"scale": [1.0, 0.0, None]})
            .select(result = expr.stats.norm.ppf(0.5, 0.0, "scale"))
            .collect())["result"].to_list() == [rl.norm.ppf(0.5), None, None]

        # The streaming engine agrees with the in-memory one
        lf = pl.LazyFrame({"q": [(i + 1) / 201 for i in range(200)]}) \
            .select(result = expr.stats.norm.ppf("q", 0.0, 2.0))
        assert lf.collect(engine="streaming")["result"].to_list() == \
               lf.collect(engine="in-memory")["result"].to_list()

#-----------------------------------------------------------------------------#
# ---- NORM.ISF(q, loc, scale)
#-----------------------------------------------------------------------------#
class TestNormISF:
    def test_01(self):
        qs     = np.array([0.5, 0.15865525393145707, 0.8413447460685429, 0.5, 0.15865525393145707,
                            0.022750131948179195, 0.5, 0.5, 0.15865525393145707, 0.8413447460685429,
                            0.0001, 0.9999, 0.5, 0.5, 0.5, 0.5, 0.5, 0.8413447460685429, 0.5, 0.8413447460685429])
        locs   = np.array([0,   0,   0,   1,   1,   0,   0,   0,   0,   0,   0,    0, 100,   0,   0, 1000, -1000, 10, -10, -10])
        scales = np.array([1,   1,   1,   1,   1,   1,   2, 0.5,   2,   2,   1,    1,  10, 1e-6, 1e6,  100,   100,  2,   1,   2])
        outs = np.array([rl.norm.isf(q, loc, scale) for (q, loc, scale) in zip(qs, locs, scales)])
        refs = sc.norm.isf(qs, locs, scales)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
 
    def test_02(self):
        rng    = np.random.RandomState(909)
        qs     = rng.uniform(0.00001, 0.99999, 1000)
        locs   = rng.uniform(-1000.0, 1000.0, 1000)
        scales = rng.uniform(0.00001, 1000.0, 1000)
        outs = np.array([rl.norm.isf(q, loc, scale) for (q, loc, scale) in zip(qs, locs, scales)])
        refs = sc.norm.isf(qs, locs, scales)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
 
    def test_03(self):
        qs     = np.array([0.0, 1.0, 0.0, 1.0, 1e-15, 1 - 1e-15, 1e-300, 1 - 1e-300, 0.99999, 0.00001, 0.5,  0.5,  0.5, 5e-324])
        locs   = np.array([0.0, 0.0, 5.0, 5.0,   0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1e6, -1e6, 0.0, 0.0])
        scales = np.array([1.0, 1.0, 2.0, 2.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1e-6, 1e6, 1e6, 1.0])
        outs = np.array([rl.norm.isf(q, loc, scale) for (q, loc, scale) in zip(qs, locs, scales)])
        refs = sc.norm.isf(qs, locs, scales)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
        # Degenerate scale = +inf pushes each tail to its infinite bound, while the
        # median short-circuit still returns loc (SciPy yields nan here)
        assert rl.norm.isf(0.3, 0.0, float('inf')) == float('inf')
        assert rl.norm.isf(0.7, 0.0, float('inf')) == float('-inf')
        assert rl.norm.isf(0.5, 4.0, float('inf')) == 4.0
 
    def test_04(self):
        for q in [-0.1, -1.0, 1.1, 2.0, float('inf'), float('-inf'), float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.norm.isf(q, 0.0, 1.0)
 
    def test_05(self):
        for loc in [float('inf'), float('-inf'), float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.norm.isf(0.5, loc, 1.0)
 
    def test_06(self):
        for scale in [0.0, -1.0, -0.5, float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.norm.isf(0.5, 0.0, scale)

    def test_07(self):
        # Multiple Polars Series
        assert rl.norm.isf(pl.Series([0.25, 0.75])).to_list() == [
            rl.norm.isf(0.25), rl.norm.isf(0.75)
        ]
        assert rl.norm.isf(pl.Series([0.5, 0.05]), pl.Series([0.0, 5.0]),
                           pl.Series([1.0, 2.0])).to_list() == [
            rl.norm.isf(0.5, 0.0, 1.0), rl.norm.isf(0.05, 5.0, 2.0)
        ]

        # A length-1 Series broadcasts like a scalar
        assert rl.norm.isf(pl.Series([0.25, 0.75]), pl.Series([2.0])).to_list() == [
            rl.norm.isf(0.25, 2.0), rl.norm.isf(0.75, 2.0)
        ]

        # The result is Float64 and named after the first Series argument
        assert rl.norm.isf(pl.Series("q", [0.25, 0.75])).name == "q"
        assert rl.norm.isf(0.5, pl.Series("loc", [0.0, 1.0])).name == "loc"
        assert rl.norm.isf(pl.Series([0.25, 0.75])).dtype == pl.Float64

        # An integer column is cast to Float64, it is not rejected
        assert rl.norm.isf(pl.Series([0, 1])).to_list() == [
            rl.norm.isf(0.0), rl.norm.isf(1.0)
        ]

        # `isf` inverts `sf`, and equals `ppf(1 - q)`, row by row
        qs = pl.Series([0.05, 0.25, 0.5, 0.75, 0.95])
        assert rl.norm.sf(rl.norm.isf(qs, 1.0, 2.0), 1.0, 2.0).to_list() == \
               pytest.approx(qs.to_list(), abs=abs_thresh, rel=rel_thresh)
        assert rl.norm.isf(qs, 1.0, 2.0).to_list() == pytest.approx(
            rl.norm.ppf(1.0 - qs, 1.0, 2.0).to_list(), abs=abs_thresh, rel=rel_thresh)

        # `isf(0.5) == loc` exactly - the short-circuit that avoids the `-0.0` that
        # negating `ppf(0.5)` would produce
        assert rl.norm.isf(pl.Series([0.5]), 4.0, 3.0).to_list() == [4.0]
        assert rl.norm.isf(pl.Series([0.5]), 0.0, 3.0).to_list() == [0.0]

        # Documented boundaries, mirrored from `ppf`: q == 0 is +inf and q == 1 is -inf
        assert rl.norm.isf(pl.Series([0.0, 1.0]), 7.0).to_list() == [
            float("inf"), float("-inf")]
        assert rl.norm.isf(pl.Series([0.3, 0.7]), 0.0, float("inf")).to_list() == [
            float("inf"), float("-inf")]
        assert rl.norm.isf(0.5, 4.0, pl.Series([float("inf")])).to_list() == [4.0]

        # Input Violations
        assert rl.norm.isf(pl.Series([0.5, None])).to_list()[1] is None
        assert rl.norm.isf(0.5, pl.Series([0.0, None])).to_list()[1] is None
        assert rl.norm.isf(0.5, 0.0, pl.Series([1.0, None])).to_list()[1] is None
        assert all(x is None for x in rl.norm.isf(pl.Series([None, None])).to_list())
        assert rl.norm.isf(pl.Series([0.5, -0.1])).to_list()[1] is None               # q outside [0; 1]
        assert rl.norm.isf(pl.Series([0.5, 1.1])).to_list()[1] is None                # q outside [0; 1]
        assert rl.norm.isf(pl.Series([0.5, float("nan")])).to_list()[1] is None       # q not finite
        assert rl.norm.isf(pl.Series([0.5, float("inf")])).to_list()[1] is None       # q not finite
        assert rl.norm.isf(0.5, pl.Series([0.0, float("inf")])).to_list()[1] is None  # loc not finite
        assert rl.norm.isf(0.5, 0.0, pl.Series([1.0, 0.0])).to_list()[1] is None      # scale <= 0
        assert rl.norm.isf(0.5, 0.0, pl.Series([1.0, -1.0])).to_list()[1] is None     # scale <= 0
        assert rl.norm.isf(0.5, 0.0, pl.Series([1.0, float("nan")])).to_list()[1] is None

        # The scalar path stays strict where the Series path nulls
        with pytest.raises(Exception):
            rl.norm.isf(1.5)

        # Length of inputs mismatch
        with pytest.raises(ValueError, match="lengths don't match"):
            rl.norm.isf(pl.Series([0.25, 0.5, 0.75]), pl.Series([0.0, 1.0]))

    def test_08(self):
        data = {"q": [0.5, 0.05], "loc": [0.0, 5.0], "scale": [1.0, 2.0]}
        want = [rl.norm.isf(0.5, 0.0, 1.0), rl.norm.isf(0.05, 5.0, 2.0)]

        out = pl.DataFrame(data).with_columns(
            result = expr.stats.norm.isf("q", "loc", "scale"))
        assert out["result"].dtype == pl.Float64
        assert out["result"].to_list() == want

        assert (pl.LazyFrame(data)
            .select(result = expr.stats.norm.isf(pl.col("q"), pl.col("loc"), pl.col("scale")))
            .collect())["result"].to_list() == want

        # `isf` and `sf` are inverse inside a single query
        out = (pl.LazyFrame({"q": [0.05, 0.25, 0.5, 0.75, 0.95]})
            .select(back = expr.stats.norm.sf(
                expr.stats.norm.isf("q", 1.0, 2.0), 1.0, 2.0))
            .collect())
        assert out["back"].to_list() == pytest.approx(
            [0.05, 0.25, 0.5, 0.75, 0.95], abs=abs_thresh, rel=rel_thresh)

        # The infinite bounds survive the Float64 output dtype
        assert (pl.LazyFrame({"q": [0.0, 1.0]})
            .select(result = expr.stats.norm.isf("q", 7.0))
            .collect())["result"].to_list() == [float("inf"), float("-inf")]

        # A bad row nulls that row rather than aborting the query
        assert (pl.LazyFrame({"q": [0.5, -0.1, 1.1, float("nan"), None]})
            .select(result = expr.stats.norm.isf("q"))
            .collect())["result"].to_list() == [rl.norm.isf(0.5), None, None, None, None]
        assert (pl.LazyFrame({"scale": [1.0, 0.0, None]})
            .select(result = expr.stats.norm.isf(0.5, 0.0, "scale"))
            .collect())["result"].to_list() == [rl.norm.isf(0.5), None, None]

        # The streaming engine agrees with the in-memory one
        lf = pl.LazyFrame({"q": [(i + 1) / 201 for i in range(200)]}) \
            .select(result = expr.stats.norm.isf("q", 0.0, 2.0))
        assert lf.collect(engine="streaming")["result"].to_list() == \
               lf.collect(engine="in-memory")["result"].to_list()

#-----------------------------------------------------------------------------#
# ---- NORM.MEDIAN(loc, scale)
#-----------------------------------------------------------------------------#
class TestNormMedian:
    def test_01(self):
        locs   = np.array([0.0, 1.0, 0.0, 5.0, -10.0, 1000.0, 0.0, 0.0, 3.7])
        scales = np.array([1.0, 1.0, 2.0, 0.5,   1.0,   10.0, 1e-6, 1e6, 2.1])
        outs = np.array([rl.norm.median(loc, scale) for (loc, scale) in zip(locs, scales)])
        refs = sc.norm.median(locs, scales)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
 
    def test_02(self):
        rng    = np.random.RandomState(404)
        locs   = rng.uniform(-1000.0, 1000.0, 1000)
        scales = rng.uniform(0.00001, 1000.0, 1000)
        outs = np.array([rl.norm.median(loc, scale) for (loc, scale) in zip(locs, scales)])
        refs = sc.norm.median(locs, scales)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
 
    def test_03(self):
        locs   = np.array([1e10, -1e10,  0.0,   0.0, 1e-300, -1e-300])
        scales = np.array([ 1.0,   1.0, 1e-10, 1e10,    1.0,     1.0])
        outs = np.array([rl.norm.median(loc, scale) for (loc, scale) in zip(locs, scales)])
        refs = sc.norm.median(locs, scales)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
        assert rl.norm.median(0.0, float('inf')) == 0.0
 
    def test_04(self):
        for loc in [float('inf'), float('-inf'), float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.norm.median(loc, 1.0)
 
    def test_05(self):
        for scale in [0.0, -1.0, -0.5, float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.norm.median(0.0, scale)

    def test_06(self):
        # Multiple Polars Series
        assert rl.norm.median(pl.Series([0.0, 2.5])).to_list() == [
            rl.norm.median(0.0), rl.norm.median(2.5)
        ]
        assert rl.norm.median(pl.Series([0.0, 2.5]), pl.Series([1.0, 4.0])).to_list() == [
            rl.norm.median(0.0, 1.0), rl.norm.median(2.5, 4.0)
        ]

        # A length-1 Series broadcasts like a scalar
        assert rl.norm.median(pl.Series([0.0, 2.5]), pl.Series([3.0])).to_list() == [
            rl.norm.median(0.0, 3.0), rl.norm.median(2.5, 3.0)
        ]

        # The result is Float64 and named after the first Series argument
        assert rl.norm.median(pl.Series("loc", [0.0, 2.5])).name == "loc"
        assert rl.norm.median(0.0, pl.Series("scale", [1.0, 4.0])).name == "scale"
        assert rl.norm.median(pl.Series([0.0, 2.5])).dtype == pl.Float64

        # An integer column is cast to Float64, it is not rejected
        assert rl.norm.median(pl.Series([0, 2])).to_list() == [
            rl.norm.median(0.0), rl.norm.median(2.0)
        ]

        # The median is `ppf(0.5)` row by row, and equals the mean - the distribution
        # is symmetric, so `scale` never moves it
        assert rl.norm.median(pl.Series([0.0, 2.5]), 3.0).to_list() == pytest.approx(
            rl.norm.ppf(0.5, pl.Series([0.0, 2.5]), 3.0).to_list(),
            abs=abs_thresh, rel=rel_thresh)
        assert rl.norm.median(pl.Series([0.0, 2.5]), 3.0).to_list() == \
               rl.norm.mean(pl.Series([0.0, 2.5]), 3.0).to_list()

        # `scale = +inf` is a value, not a violation - and unlike `expon`, the median
        # stays at `loc` rather than running off to infinity
        assert rl.norm.median(4.0, pl.Series([float("inf")])).to_list() == [4.0]

        # Input Violations
        assert rl.norm.median(pl.Series([0.0, None])).to_list()[1] is None
        assert rl.norm.median(0.0, pl.Series([1.0, None])).to_list()[1] is None
        assert all(x is None for x in rl.norm.median(pl.Series([None, None])).to_list())
        assert rl.norm.median(pl.Series([0.0, float("inf")])).to_list()[1] is None    # loc not finite
        assert rl.norm.median(pl.Series([0.0, float("nan")])).to_list()[1] is None    # loc not finite
        assert rl.norm.median(0.0, pl.Series([1.0, 0.0])).to_list()[1] is None        # scale <= 0
        assert rl.norm.median(0.0, pl.Series([1.0, -1.0])).to_list()[1] is None       # scale <= 0
        assert rl.norm.median(0.0, pl.Series([1.0, float("nan")])).to_list()[1] is None

        # The scalar path stays strict where the Series path nulls
        with pytest.raises(Exception):
            rl.norm.median(0.0, 0.0)

        # Length of inputs mismatch
        with pytest.raises(ValueError, match="lengths don't match"):
            rl.norm.median(pl.Series([0.0, 1.0, 2.0]), pl.Series([1.0, 2.0]))

    def test_07(self):
        data = {"loc": [0.0, 2.5], "scale": [1.0, 4.0]}
        want = [rl.norm.median(0.0, 1.0), rl.norm.median(2.5, 4.0)]

        out = pl.DataFrame(data).with_columns(
            result = expr.stats.norm.median("loc", "scale"))
        assert out["result"].dtype == pl.Float64
        assert out["result"].to_list() == want

        assert (pl.LazyFrame(data)
            .select(result = expr.stats.norm.median(pl.col("loc"), pl.col("scale")))
            .collect())["result"].to_list() == want

        # The expression agrees with `ppf(0.5)` and with `mean` inside a single query
        out = (pl.LazyFrame({"scale": [1.0, 3.0, 10.0]})
            .select(m = expr.stats.norm.median(2.0, "scale"),
                    p = expr.stats.norm.ppf(0.5, 2.0, "scale"),
                    a = expr.stats.norm.mean(2.0, "scale"))
            .collect())
        assert out["m"].to_list() == pytest.approx(
            out["p"].to_list(), abs=abs_thresh, rel=rel_thresh)
        assert out["m"].to_list() == out["a"].to_list()

        # A bad row nulls that row rather than aborting the query
        assert (pl.LazyFrame({"loc": [0.0, float("inf"), None]})
            .select(result = expr.stats.norm.median("loc"))
            .collect())["result"].to_list() == [rl.norm.median(0.0), None, None]
        assert (pl.LazyFrame({"scale": [1.0, 0.0, -1.0, None]})
            .select(result = expr.stats.norm.median(0.0, "scale"))
            .collect())["result"].to_list() == [rl.norm.median(0.0), None, None, None]

        # The streaming engine agrees with the in-memory one
        lf = pl.LazyFrame({"scale": [i / 10 + 0.1 for i in range(200)]}) \
            .select(result = expr.stats.norm.median(0.0, "scale"))
        assert lf.collect(engine="streaming")["result"].to_list() == \
               lf.collect(engine="in-memory")["result"].to_list()

#-----------------------------------------------------------------------------#
# ---- NORM.MEAN(loc, scale)
#-----------------------------------------------------------------------------#
class TestNormMean:
    def test_01(self):
        locs   = np.array([0.0, 1.0, 0.0, 5.0, -10.0, 1000.0, 0.0, 0.0, 3.7])
        scales = np.array([1.0, 1.0, 2.0, 0.5,   1.0,   10.0, 1e-6, 1e6, 2.1])
        outs = np.array([rl.norm.mean(loc, scale) for (loc, scale) in zip(locs, scales)])
        refs = sc.norm.mean(locs, scales)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
 
    def test_02(self):
        rng    = np.random.RandomState(505)
        locs   = rng.uniform(-1000.0, 1000.0, 1000)
        scales = rng.uniform(0.00001, 1000.0, 1000)
        outs = np.array([rl.norm.mean(loc, scale) for (loc, scale) in zip(locs, scales)])
        refs = sc.norm.mean(locs, scales)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
 
    def test_03(self):
        locs   = np.array([1e10, -1e10,  0.0,   0.0, 1e-300, -1e-300])
        scales = np.array([ 1.0,   1.0, 1e-10, 1e10,    1.0,     1.0])
        outs = np.array([rl.norm.mean(loc, scale) for (loc, scale) in zip(locs, scales)])
        refs = sc.norm.mean(locs, scales)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
        assert rl.norm.mean(0.0, float('inf')) == 0.0
 
    def test_04(self):
        for loc in [float('inf'), float('-inf'), float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.norm.mean(loc, 1.0)
 
    def test_05(self):
        for scale in [0.0, -1.0, -0.5, float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.norm.mean(0.0, scale)

    def test_06(self):
        # Multiple Polars Series
        assert rl.norm.mean(pl.Series([0.0, 2.5])).to_list() == [
            rl.norm.mean(0.0), rl.norm.mean(2.5)
        ]
        assert rl.norm.mean(pl.Series([0.0, 2.5]), pl.Series([1.0, 4.0])).to_list() == [
            rl.norm.mean(0.0, 1.0), rl.norm.mean(2.5, 4.0)
        ]

        # A length-1 Series broadcasts like a scalar
        assert rl.norm.mean(pl.Series([0.0, 2.5]), pl.Series([3.0])).to_list() == [
            rl.norm.mean(0.0, 3.0), rl.norm.mean(2.5, 3.0)
        ]

        # The result is Float64 and named after the first Series argument
        assert rl.norm.mean(pl.Series("loc", [0.0, 2.5])).name == "loc"
        assert rl.norm.mean(0.0, pl.Series("scale", [1.0, 4.0])).name == "scale"
        assert rl.norm.mean(pl.Series([0.0, 2.5])).dtype == pl.Float64

        # An integer column is cast to Float64, it is not rejected
        assert rl.norm.mean(pl.Series([0, 2])).to_list() == [
            rl.norm.mean(0.0), rl.norm.mean(2.0)
        ]

        # The mean is `loc` row by row: it coincides with the median and, unlike
        # `expon`, does not depend on `scale` at all
        assert rl.norm.mean(pl.Series([0.0, 2.5]), 3.0).to_list() == [0.0, 2.5]
        assert rl.norm.mean(pl.Series([0.0, 2.5]), 3.0).to_list() == \
               rl.norm.median(pl.Series([0.0, 2.5]), 3.0).to_list()

        # `scale = +inf` is a value, not a violation
        assert rl.norm.mean(4.0, pl.Series([float("inf")])).to_list() == [4.0]

        # Input Violations
        assert rl.norm.mean(pl.Series([0.0, None])).to_list()[1] is None
        assert rl.norm.mean(0.0, pl.Series([1.0, None])).to_list()[1] is None
        assert all(x is None for x in rl.norm.mean(pl.Series([None, None])).to_list())
        assert rl.norm.mean(pl.Series([0.0, float("inf")])).to_list()[1] is None    # loc not finite
        assert rl.norm.mean(pl.Series([0.0, float("nan")])).to_list()[1] is None    # loc not finite
        assert rl.norm.mean(0.0, pl.Series([1.0, 0.0])).to_list()[1] is None        # scale <= 0
        assert rl.norm.mean(0.0, pl.Series([1.0, -1.0])).to_list()[1] is None       # scale <= 0
        assert rl.norm.mean(0.0, pl.Series([1.0, float("nan")])).to_list()[1] is None

        # The scalar path stays strict where the Series path nulls
        with pytest.raises(Exception):
            rl.norm.mean(0.0, 0.0)

        # Length of inputs mismatch
        with pytest.raises(ValueError, match="lengths don't match"):
            rl.norm.mean(pl.Series([0.0, 1.0, 2.0]), pl.Series([1.0, 2.0]))

    def test_07(self):
        data = {"loc": [0.0, 2.5], "scale": [1.0, 4.0]}
        want = [rl.norm.mean(0.0, 1.0), rl.norm.mean(2.5, 4.0)]

        out = pl.DataFrame(data).with_columns(
            result = expr.stats.norm.mean("loc", "scale"))
        assert out["result"].dtype == pl.Float64
        assert out["result"].to_list() == want

        assert (pl.LazyFrame(data)
            .select(result = expr.stats.norm.mean(pl.col("loc"), pl.col("scale")))
            .collect())["result"].to_list() == want

        # `mean` is invariant in `scale` inside a query, and equals `median`
        out = (pl.LazyFrame({"scale": [1.0, 3.0, 10.0]})
            .select(a = expr.stats.norm.mean(2.0, "scale"),
                    m = expr.stats.norm.median(2.0, "scale"))
            .collect())
        assert out["a"].to_list() == [2.0, 2.0, 2.0]
        assert out["a"].to_list() == out["m"].to_list()

        # A bad row nulls that row rather than aborting the query
        assert (pl.LazyFrame({"loc": [0.0, float("inf"), None]})
            .select(result = expr.stats.norm.mean("loc"))
            .collect())["result"].to_list() == [rl.norm.mean(0.0), None, None]
        assert (pl.LazyFrame({"scale": [1.0, 0.0, -1.0, None]})
            .select(result = expr.stats.norm.mean(0.0, "scale"))
            .collect())["result"].to_list() == [rl.norm.mean(0.0), None, None, None]

        # The streaming engine agrees with the in-memory one
        lf = pl.LazyFrame({"scale": [i / 10 + 0.1 for i in range(200)]}) \
            .select(result = expr.stats.norm.mean(0.0, "scale"))
        assert lf.collect(engine="streaming")["result"].to_list() == \
               lf.collect(engine="in-memory")["result"].to_list()

#-----------------------------------------------------------------------------#
# ---- NORM.VAR(loc, scale)
#-----------------------------------------------------------------------------#
class TestNormVar:
    def test_01(self):
        locs   = np.array([0.0, 1.0, 0.0, 5.0, -10.0, 1000.0, 0.0, 0.0, 3.7])
        scales = np.array([1.0, 1.0, 2.0, 0.5,   1.0,   10.0, 1e-6, 1e6, 2.1])
        outs = np.array([rl.norm.var(loc, scale) for (loc, scale) in zip(locs, scales)])
        refs = sc.norm.var(locs, scales)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
 
    def test_02(self):
        rng    = np.random.RandomState(606)
        locs   = rng.uniform(-1000.0, 1000.0, 1000)
        scales = rng.uniform(0.00001, 1000.0, 1000)
        outs = np.array([rl.norm.var(loc, scale) for (loc, scale) in zip(locs, scales)])
        refs = sc.norm.var(locs, scales)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
 
    def test_03(self):
        locs   = np.array([0.0,    0.0,   1e10, -1e10, float('nan'), float('inf')])
        scales = np.array([1e-150, 1e150,  1.0,   1.0,          1.0,          1.0])
        outs = np.array([rl.norm.var(loc, scale) for (loc, scale) in zip(locs, scales)])
        refs = np.array([scale ** 2 for scale in scales])
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
        assert rl.norm.var(0.0, float('inf')) == float('inf')
 
    def test_04(self):
        for scale in [0.0, -1.0, -0.5, float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.norm.var(0.0, scale)

    def test_05(self):
        # Multiple Polars Series
        assert rl.norm.var(0.0, pl.Series([1.0, 3.0])).to_list() == [
            rl.norm.var(0.0, 1.0), rl.norm.var(0.0, 3.0)
        ]
        assert rl.norm.var(pl.Series([0.0, 2.5]), pl.Series([1.0, 4.0])).to_list() == [
            rl.norm.var(0.0, 1.0), rl.norm.var(2.5, 4.0)
        ]

        # A length-1 Series broadcasts like a scalar
        assert rl.norm.var(pl.Series([0.0, 2.5]), pl.Series([3.0])).to_list() == [
            rl.norm.var(0.0, 3.0), rl.norm.var(2.5, 3.0)
        ]

        # The result is Float64 and named after the first Series argument
        assert rl.norm.var(pl.Series("loc", [0.0, 2.5])).name == "loc"
        assert rl.norm.var(0.0, pl.Series("scale", [1.0, 4.0])).name == "scale"
        assert rl.norm.var(0.0, pl.Series([1.0, 4.0])).dtype == pl.Float64

        # Closed form row by row: Var[X] = scale**2
        assert rl.norm.var(0.0, pl.Series([1.0, 3.0])).to_list() == pytest.approx(
            [1.0, 9.0], abs=abs_thresh, rel=rel_thresh)

        # `loc` is not part of the variance and is not validated either, so a non-finite
        # `loc` is a value on both paths - unlike `mean`, which rejects it
        assert rl.norm.var(pl.Series([0.0, float("inf")]), 3.0).to_list() == [
            rl.norm.var(0.0, 3.0), rl.norm.var(0.0, 3.0)
        ]
        assert rl.norm.var(pl.Series([0.0, float("nan")]), 3.0).to_list() == [
            rl.norm.var(0.0, 3.0), rl.norm.var(0.0, 3.0)
        ]

        # ... but a *null* `loc` still nulls the row: null-in/null-out is a broadcast
        # rule, applied before the function ever sees the value
        assert rl.norm.var(pl.Series([0.0, None]), 3.0).to_list()[1] is None

        # Input Violations
        assert rl.norm.var(0.0, pl.Series([1.0, None])).to_list()[1] is None
        assert all(x is None for x in rl.norm.var(0.0, pl.Series([None, None])).to_list())
        assert rl.norm.var(0.0, pl.Series([1.0, 0.0])).to_list()[1] is None      # scale <= 0
        assert rl.norm.var(0.0, pl.Series([1.0, -1.0])).to_list()[1] is None     # scale <= 0
        assert rl.norm.var(0.0, pl.Series([1.0, float("nan")])).to_list()[1] is None

        # `scale = +inf` is a value, not a violation
        assert math.isinf(rl.norm.var(0.0, pl.Series([float("inf")])).to_list()[0])

        # The scalar path stays strict where the Series path nulls
        with pytest.raises(Exception):
            rl.norm.var(0.0, 0.0)

        # Length of inputs mismatch
        with pytest.raises(ValueError, match="lengths don't match"):
            rl.norm.var(pl.Series([0.0, 1.0, 2.0]), pl.Series([1.0, 2.0]))

    def test_06(self):
        data = {"loc": [0.0, 2.5], "scale": [1.0, 4.0]}
        want = [rl.norm.var(0.0, 1.0), rl.norm.var(2.5, 4.0)]

        out = pl.DataFrame(data).with_columns(
            result = expr.stats.norm.var("loc", "scale"))
        assert out["result"].dtype == pl.Float64
        assert out["result"].to_list() == want

        assert (pl.LazyFrame(data)
            .select(result = expr.stats.norm.var(pl.col("loc"), pl.col("scale")))
            .collect())["result"].to_list() == want

        # `loc` is ignored by the plugin exactly as it is by the eager form
        assert (pl.LazyFrame({"loc": [0.0, 1000.0, float("inf")]})
            .select(result = expr.stats.norm.var("loc", 3.0))
            .collect())["result"].to_list() == [rl.norm.var(0.0, 3.0)] * 3

        # `std` is the square root of `var` inside a single query
        out = (pl.LazyFrame({"scale": [1.0, 3.0, 10.0]})
            .select(v = expr.stats.norm.var(0.0, "scale"),
                    s = expr.stats.norm.std(0.0, "scale"))
            .collect())
        assert out["v"].to_list() == pytest.approx(
            [s ** 2 for s in out["s"].to_list()], abs=abs_thresh, rel=rel_thresh)

        # A bad row nulls that row rather than aborting the query
        assert (pl.LazyFrame({"scale": [1.0, 0.0, -1.0, None]})
            .select(result = expr.stats.norm.var(0.0, "scale"))
            .collect())["result"].to_list() == [rl.norm.var(0.0, 1.0), None, None, None]

        # ... including a null `loc`, even though its value is never read
        assert (pl.LazyFrame({"loc": [0.0, None]})
            .select(result = expr.stats.norm.var("loc", 3.0))
            .collect())["result"].to_list() == [rl.norm.var(0.0, 3.0), None]

        # The streaming engine agrees with the in-memory one
        lf = pl.LazyFrame({"scale": [i / 10 + 0.1 for i in range(200)]}) \
            .select(result = expr.stats.norm.var(0.0, "scale"))
        assert lf.collect(engine="streaming")["result"].to_list() == \
               lf.collect(engine="in-memory")["result"].to_list()

#-----------------------------------------------------------------------------#
# ---- NORM.STD(loc, scale)
#-----------------------------------------------------------------------------#
class TestNormStd:
    def test_01(self):
        locs   = np.array([0.0, 1.0, 0.0, 5.0, -10.0, 1000.0, 0.0, 0.0, 3.7])
        scales = np.array([1.0, 1.0, 2.0, 0.5,   1.0,   10.0, 1e-6, 1e6, 2.1])
        outs = np.array([rl.norm.std(loc, scale) for (loc, scale) in zip(locs, scales)])
        refs = sc.norm.std(locs, scales)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
 
    def test_02(self):
        rng    = np.random.RandomState(707)
        locs   = rng.uniform(-1000.0, 1000.0, 1000)
        scales = rng.uniform(0.00001, 1000.0, 1000)
        outs = np.array([rl.norm.std(loc, scale) for (loc, scale) in zip(locs, scales)])
        refs = sc.norm.std(locs, scales)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
 
    def test_03(self):
        locs   = np.array([0.0,    0.0,   1e10, -1e10, float('nan'), float('inf')])
        scales = np.array([1e-300, 1e300,  1.0,   1.0,          1.0,          1.0])
        outs = np.array([rl.norm.std(loc, scale) for (loc, scale) in zip(locs, scales)])
        refs = scales
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
        assert rl.norm.std(0.0, float('inf')) == float('inf')
 
    def test_04(self):
        for scale in [0.0, -1.0, -0.5, float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.norm.std(0.0, scale)

    def test_05(self):
        # Multiple Polars Series
        assert rl.norm.std(0.0, pl.Series([1.0, 3.0])).to_list() == [
            rl.norm.std(0.0, 1.0), rl.norm.std(0.0, 3.0)
        ]
        assert rl.norm.std(pl.Series([0.0, 2.5]), pl.Series([1.0, 4.0])).to_list() == [
            rl.norm.std(0.0, 1.0), rl.norm.std(2.5, 4.0)
        ]

        # A length-1 Series broadcasts like a scalar
        assert rl.norm.std(pl.Series([0.0, 2.5]), pl.Series([3.0])).to_list() == [
            rl.norm.std(0.0, 3.0), rl.norm.std(2.5, 3.0)
        ]

        # The result is Float64 and named after the first Series argument
        assert rl.norm.std(pl.Series("loc", [0.0, 2.5])).name == "loc"
        assert rl.norm.std(0.0, pl.Series("scale", [1.0, 4.0])).name == "scale"
        assert rl.norm.std(0.0, pl.Series([1.0, 4.0])).dtype == pl.Float64

        # Closed form row by row: Std[X] = scale
        assert rl.norm.std(0.0, pl.Series([1.0, 3.0])).to_list() == pytest.approx(
            [1.0, 3.0], abs=abs_thresh, rel=rel_thresh)

        # `loc` is not part of the standard deviation and is not validated either, so a non-finite
        # `loc` is a value on both paths - unlike `mean`, which rejects it
        assert rl.norm.std(pl.Series([0.0, float("inf")]), 3.0).to_list() == [
            rl.norm.std(0.0, 3.0), rl.norm.std(0.0, 3.0)
        ]
        assert rl.norm.std(pl.Series([0.0, float("nan")]), 3.0).to_list() == [
            rl.norm.std(0.0, 3.0), rl.norm.std(0.0, 3.0)
        ]

        # ... but a *null* `loc` still nulls the row: null-in/null-out is a broadcast
        # rule, applied before the function ever sees the value
        assert rl.norm.std(pl.Series([0.0, None]), 3.0).to_list()[1] is None

        # Input Violations
        assert rl.norm.std(0.0, pl.Series([1.0, None])).to_list()[1] is None
        assert all(x is None for x in rl.norm.std(0.0, pl.Series([None, None])).to_list())
        assert rl.norm.std(0.0, pl.Series([1.0, 0.0])).to_list()[1] is None      # scale <= 0
        assert rl.norm.std(0.0, pl.Series([1.0, -1.0])).to_list()[1] is None     # scale <= 0
        assert rl.norm.std(0.0, pl.Series([1.0, float("nan")])).to_list()[1] is None

        # `scale = +inf` is a value, not a violation
        assert math.isinf(rl.norm.std(0.0, pl.Series([float("inf")])).to_list()[0])

        # The scalar path stays strict where the Series path nulls
        with pytest.raises(Exception):
            rl.norm.std(0.0, 0.0)

        # Length of inputs mismatch
        with pytest.raises(ValueError, match="lengths don't match"):
            rl.norm.std(pl.Series([0.0, 1.0, 2.0]), pl.Series([1.0, 2.0]))

    def test_06(self):
        data = {"loc": [0.0, 2.5], "scale": [1.0, 4.0]}
        want = [rl.norm.std(0.0, 1.0), rl.norm.std(2.5, 4.0)]

        out = pl.DataFrame(data).with_columns(
            result = expr.stats.norm.std("loc", "scale"))
        assert out["result"].dtype == pl.Float64
        assert out["result"].to_list() == want

        assert (pl.LazyFrame(data)
            .select(result = expr.stats.norm.std(pl.col("loc"), pl.col("scale")))
            .collect())["result"].to_list() == want

        # `loc` is ignored by the plugin exactly as it is by the eager form
        assert (pl.LazyFrame({"loc": [0.0, 1000.0, float("inf")]})
            .select(result = expr.stats.norm.std("loc", 3.0))
            .collect())["result"].to_list() == [rl.norm.std(0.0, 3.0)] * 3

        # `std` is the square root of `var` inside a single query
        out = (pl.LazyFrame({"scale": [1.0, 3.0, 10.0]})
            .select(s = expr.stats.norm.std(0.0, "scale"),
                    v = expr.stats.norm.var(0.0, "scale"))
            .collect())
        assert out["s"].to_list() == pytest.approx(
            [v ** 0.5 for v in out["v"].to_list()], abs=abs_thresh, rel=rel_thresh)

        # A bad row nulls that row rather than aborting the query
        assert (pl.LazyFrame({"scale": [1.0, 0.0, -1.0, None]})
            .select(result = expr.stats.norm.std(0.0, "scale"))
            .collect())["result"].to_list() == [rl.norm.std(0.0, 1.0), None, None, None]

        # ... including a null `loc`, even though its value is never read
        assert (pl.LazyFrame({"loc": [0.0, None]})
            .select(result = expr.stats.norm.std("loc", 3.0))
            .collect())["result"].to_list() == [rl.norm.std(0.0, 3.0), None]

        # The streaming engine agrees with the in-memory one
        lf = pl.LazyFrame({"scale": [i / 10 + 0.1 for i in range(200)]}) \
            .select(result = expr.stats.norm.std(0.0, "scale"))
        assert lf.collect(engine="streaming")["result"].to_list() == \
               lf.collect(engine="in-memory")["result"].to_list()

#-----------------------------------------------------------------------------#
# ---- NORM.INTERVAL(confidence, loc, scale)
#-----------------------------------------------------------------------------#
class TestNormInterval:
    def test_01(self):
        confs  = np.array([0.95, 0.90, 0.80, 0.99, 0.50, 0.95, 0.95, 0.80, 0.95, 0.95, 0.95, 0.95, 0.75, 0.99, 0.0])
        locs   = np.array([0.0,  0.0,  0.0,  0.0,  0.0,  5.0, -3.0, 100.0, 0.0,  0.0,  0.0, 10.0, -5.0, 50.0, 0.0])
        scales = np.array([1.0,  1.0,  1.0,  1.0,  1.0,  1.0,  1.0,   1.0, 2.5,  0.1, 100.0, 3.0,  2.0, 10.0, 1.0])
        outs = np.array([rl.norm.interval(conf, loc, scale) for (conf, loc, scale) in zip(confs, locs, scales)])
        refs = np.array([sc.norm.interval(conf, loc, scale) for (conf, loc, scale) in zip(confs, locs, scales)])
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
        assert rl.norm.interval(1.0, 0.0, 1.0) == sc.norm.interval(1.0, 0.0, 1.0)
 
    def test_02(self):
        rng    = np.random.RandomState(808)
        confs  = rng.uniform(0.00001, 0.99999, 1000)
        locs   = rng.uniform(-1000.0, 1000.0, 1000)
        scales = rng.uniform(0.00001, 1000.0, 1000)
        outs = np.array([rl.norm.interval(conf, loc, scale) for (conf, loc, scale) in zip(confs, locs, scales)])
        refs = np.array([sc.norm.interval(conf, loc, scale) for (conf, loc, scale) in zip(confs, locs, scales)])
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
 
    def test_03(self):
        confs  = np.array([1e-10, 1 - 1e-10, 0.999999, 0.000001, 0.95,  0.95, 0.95])
        locs   = np.array([  0.0,        0.0,      0.0,      0.0,  1e6, -1e6,  0.0])
        scales = np.array([  1.0,        1.0,      1.0,      1.0, 1e-6,  1e6,  1e6])
        outs = np.array([rl.norm.interval(conf, loc, scale) for (conf, loc, scale) in zip(confs, locs, scales)])
        refs = np.array([(sc.norm.ppf((1 - conf) / 2, loc, scale),
                  sc.norm.isf((1 - conf) / 2, loc, scale))
                 for (conf, loc, scale) in zip(confs, locs, scales)])
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
        assert rl.norm.interval(0.95, 0.0, float('inf')) == sc.norm.interval(0.95, 0.0, float('inf'))
 
    def test_04(self):
        for conf in [-0.1, -1.0, 1.1, 2.0, float('inf'), float('-inf'), float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.norm.interval(conf, 0.0, 1.0)
 
    def test_05(self):
        for loc in [float('inf'), float('-inf'), float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.norm.interval(0.95, loc, 1.0)
 
    def test_06(self):
        for scale in [0.0, -1.0, -0.5, float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.norm.interval(0.95, 0.0, scale)

    def test_07(self):
        # All-scalar still returns a plain tuple of two floats
        lo, hi = rl.norm.interval(0.95, 0.0, 1.0)
        assert isinstance(lo, float) and isinstance(hi, float)

        # A Series argument turns it into a tuple of two Series
        lower, upper = rl.norm.interval(0.95, pl.Series([0.0, 2.5]))
        assert isinstance(lower, pl.Series) and isinstance(upper, pl.Series)
        assert lower.dtype == pl.Float64 and upper.dtype == pl.Float64
        assert (lower[0], upper[0]) == rl.norm.interval(0.95, 0.0)
        assert (lower[1], upper[1]) == rl.norm.interval(0.95, 2.5)

        # Both halves carry the broadcast name
        lower, upper = rl.norm.interval(0.95, pl.Series("loc", [0.0, 2.5]))
        assert lower.name == "loc" and upper.name == "loc"

        # A length-1 Series broadcasts like a scalar
        lower, upper = rl.norm.interval(pl.Series([0.90, 0.95]), pl.Series([2.5]))
        assert (lower[1], upper[1]) == rl.norm.interval(0.95, 2.5)

        # `loc` shifts both halves, `scale` stretches them
        lower, upper = rl.norm.interval(0.95, pl.Series([0.0, 100.0]))
        assert (lower[1], upper[1]) == rl.norm.interval(0.95, 100.0)
        lower, upper = rl.norm.interval(0.95, 0.0, pl.Series([1.0, 4.0]))
        assert (lower[1], upper[1]) == rl.norm.interval(0.95, 0.0, 4.0)

        # The bounds are the symmetric-probability quantiles, row by row
        confs = pl.Series([0.50, 0.90, 0.99])
        lower, upper = rl.norm.interval(confs, 1.0, 2.0)
        qs = (1.0 - confs) / 2.0
        assert lower.to_list() == rl.norm.ppf(qs, 1.0, 2.0).to_list()
        assert upper.to_list() == rl.norm.isf(qs, 1.0, 2.0).to_list()

        # ... and, the normal being symmetric, they are equidistant from `loc`
        assert [(lo + hi) / 2.0 for lo, hi in zip(lower.to_list(), upper.to_list())] == \
               pytest.approx([1.0] * 3, abs=abs_thresh, rel=rel_thresh)

        # confidence == 1.0 is the degenerate case: the whole real line, which is why
        # both halves are Float64
        lower, upper = rl.norm.interval(pl.Series([0.95, 1.0]), 3.0)
        assert lower.to_list()[1] == float("-inf")
        assert upper.to_list()[1] == float("inf")

        # confidence == 0.0 collapses both halves onto the median, exactly - `ppf(0.5)`
        # and `isf(0.5)` both short-circuit to `loc`
        lower, upper = rl.norm.interval(pl.Series([0.0]), 3.0, 2.0)
        assert lower.to_list() == [rl.norm.median(3.0, 2.0)]
        assert upper.to_list() == [rl.norm.median(3.0, 2.0)]

        # `scale = +inf` is a value, not a violation: the interval is (-inf, +inf)
        lower, upper = rl.norm.interval(0.95, 0.0, pl.Series([float("inf")]))
        assert lower.to_list() == [float("-inf")] and upper.to_list() == [float("inf")]

        # A null or a domain violation nulls both halves of that row
        for lower, upper in [
            rl.norm.interval(pl.Series([0.95, None])),
            rl.norm.interval(pl.Series([0.95, 1.5])),                    # confidence outside [0; 1]
            rl.norm.interval(pl.Series([0.95, -0.5])),                   # confidence outside [0; 1]
            rl.norm.interval(pl.Series([0.95, float("nan")])),           # confidence not finite
            rl.norm.interval(pl.Series([0.95, float("inf")])),           # confidence not finite
            rl.norm.interval(0.95, pl.Series([0.0, None])),
            rl.norm.interval(0.95, pl.Series([0.0, float("inf")])),      # loc not finite
            rl.norm.interval(0.95, 0.0, pl.Series([1.0, None])),
            rl.norm.interval(0.95, 0.0, pl.Series([1.0, 0.0])),          # scale <= 0
            rl.norm.interval(0.95, 0.0, pl.Series([1.0, -1.0])),         # scale <= 0
            rl.norm.interval(0.95, 0.0, pl.Series([1.0, float("nan")])),
        ]:
            assert lower.to_list()[1] is None and upper.to_list()[1] is None

        # The scalar path stays strict
        with pytest.raises(Exception):
            rl.norm.interval(1.5)

        # Length of inputs mismatch
        with pytest.raises(ValueError, match="lengths don't match"):
            rl.norm.interval(0.95, pl.Series([0.0, 1.0, 2.0]), pl.Series([1.0, 2.0]))

    def test_08(self):
        data = {"loc": [0.0, 2.5]}
        lo_want = [rl.norm.interval(0.95, 0.0)[0], rl.norm.interval(0.95, 2.5)[0]]
        hi_want = [rl.norm.interval(0.95, 0.0)[1], rl.norm.interval(0.95, 2.5)[1]]

        # The expression is one struct column with `lower` / `upper`
        out = (pl.LazyFrame(data)
            .select(ci = expr.stats.norm.interval(0.95, "loc"))
            .collect())
        assert out["ci"].dtype == pl.Struct({"lower": pl.Float64, "upper": pl.Float64})
        assert out["ci"].struct.field("lower").to_list() == lo_want
        assert out["ci"].struct.field("upper").to_list() == hi_want

        # `unnest` gives two plain columns on a DataFrame
        out = (pl.DataFrame(data)
            .with_columns(ci = expr.stats.norm.interval(0.95, "loc"))
            .unnest("ci"))
        assert out.columns == ["loc", "lower", "upper"]
        assert out["lower"].to_list() == lo_want and out["upper"].to_list() == hi_want

        # Either bound can be taken on its own
        assert (pl.LazyFrame(data)
            .select(lo = expr.stats.norm.interval(0.95, "loc").struct.field("lower"))
            .collect())["lo"].to_list() == lo_want

        # The two halves must reproduce `interval`'s quantiles - `ppf((1-c)/2)` on the
        # low side and `isf((1-c)/2)` on the high side - across the whole range, not
        # just the two rows above
        confs = [i / 20 for i in range(1, 20)]
        out = (pl.LazyFrame({"c": confs})
            .select(ci = expr.stats.norm.interval("c", 1.0, 2.0))
            .collect())
        assert out["ci"].struct.field("lower").to_list() == \
               [rl.norm.interval(c, 1.0, 2.0)[0] for c in confs]
        assert out["ci"].struct.field("upper").to_list() == \
               [rl.norm.interval(c, 1.0, 2.0)[1] for c in confs]

        # confidence == 1.0 gives (-inf, +inf), the case a bounded output dtype would
        # break on; confidence == 0.0 collapses both halves onto the median
        out = (pl.LazyFrame({"c": [1.0, 0.0]})
            .select(ci = expr.stats.norm.interval("c", 4.0, 2.0))
            .collect())
        assert out["ci"].struct.field("lower").to_list()[0] == float("-inf")
        assert out["ci"].struct.field("upper").to_list()[0] == float("inf")
        assert out["ci"].struct.field("lower").to_list()[1] == rl.norm.median(4.0, 2.0)
        assert out["ci"].struct.field("upper").to_list()[1] == rl.norm.median(4.0, 2.0)

        # Both halves of a bad row are null, and the query does not abort. The
        # `confidence` guard lives in the plugin, not in `ppf` / `isf`, because
        # (1 - confidence) / 2 stays inside [0; 1] for confidence down to -1.
        out = (pl.LazyFrame({"c": [0.95, 1.5, -0.5, float("nan"), None]})
            .select(ci = expr.stats.norm.interval("c"))
            .collect())
        assert out["ci"].struct.field("lower").to_list() == [
            rl.norm.interval(0.95)[0], None, None, None, None
        ]
        assert out["ci"].struct.field("upper").to_list() == [
            rl.norm.interval(0.95)[1], None, None, None, None
        ]

        # ... and the same for a bad parameter
        out = (pl.LazyFrame({"scale": [1.0, 0.0, None]})
            .select(ci = expr.stats.norm.interval(0.95, 0.0, "scale"))
            .collect())
        assert out["ci"].struct.field("lower").to_list() == [
            rl.norm.interval(0.95)[0], None, None]
        assert out["ci"].struct.field("upper").to_list() == [
            rl.norm.interval(0.95)[1], None, None]

        # The streaming engine agrees with the in-memory one
        lf = pl.LazyFrame({"c": [i / 100 for i in range(1, 100)]}) \
            .select(ci = expr.stats.norm.interval("c", 0.0, 2.0))
        assert lf.collect(engine="streaming")["ci"].struct.field("lower").to_list() == \
               lf.collect(engine="in-memory")["ci"].struct.field("lower").to_list()
        assert lf.collect(engine="streaming")["ci"].struct.field("upper").to_list() == \
               lf.collect(engine="in-memory")["ci"].struct.field("upper").to_list()
