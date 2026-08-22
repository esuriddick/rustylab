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
class TestCauchyExamples:
    def test_rvs(self):
        assert rl.cauchy.rvs(0, 1, 5, 123).to_list() == [-0.3621221520373409, -0.16186968550871747, -0.8867091704093626, -9.804072258249866, 1.081370128676041]
        assert rl.cauchy.rvs(-10, 1, random_state = 123).to_list() == [-10.36212215203734]
        assert rl.cauchy.rvs(0, 2, random_state = 123).to_list() == [-0.7242443040746818]

    def test_pdf(self):
        assert rl.cauchy.pdf(0.0) == 0.3183098861837907
        assert rl.cauchy.pdf(1.0) == 0.15915494309189535
        assert rl.cauchy.pdf(0.0, 0.0, 0.5) == 0.6366197723675814

    def test_cdf(self):
        assert rl.cauchy.cdf(0) == 0.5
        assert rl.cauchy.cdf(1) == 0.75
        assert rl.cauchy.cdf(0, 0, 0.5) == 0.5

    def test_sf(self):
        assert rl.cauchy.sf(0) == 0.5
        assert rl.cauchy.sf(1) == 0.25
        assert rl.cauchy.sf(0, 0, 0.5) == 0.5

    def test_ppf(self):
        assert rl.cauchy.ppf(0.5) == 0.0
        assert rl.cauchy.ppf(0.75) == 1.0000000000000002
        assert rl.cauchy.ppf(0.5, 0, 0.5) == 0.0

    def test_isf(self):
        assert rl.cauchy.isf(0.75) == -1.0000000000000002
        assert rl.cauchy.isf(0.25) == 1.0000000000000002
        assert rl.cauchy.isf(0.1, 5.0, 2.0) == 11.155367074350508

    def test_median(self):
        assert rl.cauchy.median(0.0, 1.0) == 0.0
        assert rl.cauchy.median(2.0, 0.5) == 2.0
        assert rl.cauchy.median(3.5, 1.2) == 3.5

    def test_mean(self):
        assert math.isnan(rl.cauchy.mean(0.0, 1.0))
        assert math.isnan(rl.cauchy.mean(2.0, 0.5))
        assert math.isnan(rl.cauchy.mean(3.5, 1.2))

    def test_var(self):
        assert math.isnan(rl.cauchy.var(0.0, 1.0))
        assert math.isnan(rl.cauchy.var(2.0, 0.5))
        assert math.isnan(rl.cauchy.var(3.5, 1.2))

    def test_std(self):
        assert math.isnan(rl.cauchy.std(0.0, 1.0))
        assert math.isnan(rl.cauchy.std(2.0, 0.5))
        assert math.isnan(rl.cauchy.std(3.5, 1.2))

    def test_interval(self):
        assert rl.cauchy.interval(0.95, 0.0, 1.0) == (-12.706204736174694, 12.706204736174694)
        assert rl.cauchy.interval(0.99, 5.0, 2.0) == (-122.31348232574305, 132.31348232574305)
        assert rl.cauchy.interval(0.27, 3.0, 0.5) == (2.7742413434565085, 3.2257586565434915)

#-----------------------------------------------------------------------------#
# ---- POLARS EXPRESSION CONTRACT
#-----------------------------------------------------------------------------#
class TestCauchyPolarsContract:
    def test_01(self):
        lf = pl.LazyFrame({"x": [-1.0, 0.0, 2.0], "scale": [1.0, 3.0, 5.0]})
        out = lf.with_columns(
            pdf      = expr.stats.cauchy.pdf("x", 0.0, "scale"),
            cdf      = expr.stats.cauchy.cdf("x", 0.0, "scale"),
            sf       = expr.stats.cauchy.sf("x", 0.0, "scale"),
            ppf      = expr.stats.cauchy.ppf(pl.lit(0.5), 0.0, "scale"),
            isf      = expr.stats.cauchy.isf(pl.lit(0.5), 0.0, "scale"),
            median   = expr.stats.cauchy.median(0.0, "scale"),
            mean     = expr.stats.cauchy.mean(0.0, "scale"),
            var      = expr.stats.cauchy.var(0.0, "scale"),
            std      = expr.stats.cauchy.std(0.0, "scale"),
            rvs      = expr.stats.cauchy.rvs(0.0, "scale", random_state=1),
            interval = expr.stats.cauchy.interval(pl.lit(0.95), 0.0, "scale"),
        ).collect()
        assert out.height == 3
        assert out["interval"].dtype == pl.Struct({"lower": pl.Float64, "upper": pl.Float64})
        for name in ["pdf", "cdf", "sf", "ppf", "isf", "median", "mean", "var", "std", "rvs"]:
            assert out[name].dtype == pl.Float64

#-----------------------------------------------------------------------------#
# ---- CAUCHY.RVS(loc, scale, size, random_state)
#-----------------------------------------------------------------------------#
class TestCauchyRVS:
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
            out = rl.cauchy.rvs(loc, scale, size, seed).to_numpy()
            assert len(out) == size
            assert all(isinstance(x, float) for x in out)
            if scale == 0.0:
                assert np.array_equal(out, np.full(size, loc))
            else:
                # There is no `loc ± 6 * scale` band to test against: the Cauchy has no
                # mean and no variance, and a sample of any size will contain draws
                # arbitrarily far out. The sample *median* is the estimator that
                # converges, with standard error (pi/2) * scale / sqrt(n).
                assert np.all(np.isfinite(out))
                if size >= 100:
                    assert abs(np.median(out) - loc) < 6 * (np.pi / 2) * scale / np.sqrt(size)

    def test_02(self):
        rng    = np.random.RandomState(11)
        locs   = rng.uniform(-50.0, 50.0, 10)
        scales = rng.uniform(0.5,  20.0, 10)
        seeds  = rng.randint(0, 1_000_000, 10)
        n = 50000

        for loc, scale, seed in zip(locs, scales, seeds):
            out1 = rl.cauchy.rvs(loc, scale, 50, int(seed))
            out2 = rl.cauchy.rvs(loc, scale, 50, int(seed))
            assert np.array_equal(out1, out2)

        # The moments do not exist, so the quantiles carry the distributional check.
        # The sample median is asymptotically normal about `loc` with standard error
        # (pi/2) * scale / sqrt(n); the quartiles sit one scale either side of it, with
        # standard error sqrt(3)/2 * pi * scale / sqrt(n), bounded below by pi * scale /
        # sqrt(n) for the assertion.
        for loc, scale, seed in zip(locs, scales, seeds):
            samples = np.array(rl.cauchy.rvs(loc, scale, n, int(seed)))
            se_median = (np.pi / 2) * scale / np.sqrt(n)
            se_quart  = np.pi * scale / np.sqrt(n)
            q1, q3 = np.percentile(samples, [25.0, 75.0])
            assert abs(np.median(samples) - loc) < 6 * se_median
            assert abs(q1 - (loc - scale)) < 6 * se_quart
            assert abs(q3 - (loc + scale)) < 6 * se_quart

            # ... and the tail is genuinely heavy: P(|Z| > 100) = 2/(100*pi) = 6.4e-3,
            # so 50 000 draws put ~320 of them beyond a hundred scales. A normal
            # sampler of the same length never leaves six.
            assert np.max(np.abs((samples - loc) / scale)) > 100.0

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
            out = rl.cauchy.rvs(loc, scale, size, seed).to_numpy()
            assert len(out) == size
            assert np.all(np.isfinite(out))
            if scale == 0.0:
                assert np.array_equal(out, np.full(size, loc))

    def test_04(self):
        for loc in [float('inf'), float('-inf'), float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.cauchy.rvs(loc, 1, 5)

    def test_05(self):
        for scale in [-1.0, -0.5, float('inf'), float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.cauchy.rvs(0, scale, 5)

    def test_06(self):
        for size in [0, -1, -5, "abc"]:
            with pytest.raises(Exception):
                rl.cauchy.rvs(0, 1, size)

    def test_07(self):
        for random_state in ["abc", -1, 1.5]:
            with pytest.raises(Exception):
                rl.cauchy.rvs(0, 1, 5, random_state)

    def test_08(self):
        # The eager form takes scalars only, because `size` already fixes the length
        with pytest.raises(Exception):
            rl.cauchy.rvs(pl.Series([0.0, 1.0]))
        with pytest.raises(Exception):
            rl.cauchy.rvs(0.0, pl.Series([1.0, 2.0]))

        # The expression draws once per row, so the frame supplies the size
        out = (pl.LazyFrame({"loc": [0.0] * 7})
            .select(d = expr.stats.cauchy.rvs("loc", 1.0, random_state=123))
            .collect())
        assert out.height == 7
        assert out["d"].dtype == pl.Float64
        # The support is the whole real line and unbounded in both directions, so - unlike
        # `norm` - there is no magnitude to assert. The guarantee is that the inverse
        # transform never divides by zero, so every draw is finite.
        assert all(math.isfinite(v) for v in out["d"].to_list())
        assert len(set(out["d"].to_list())) == 7

        # Same seed, same values
        again = (pl.LazyFrame({"loc": [0.0] * 7})
            .select(d = expr.stats.cauchy.rvs("loc", 1.0, random_state=123))
            .collect())
        assert again["d"].to_list() == out["d"].to_list()

        # Documented divergence: the expression is keyed by row index and the eager
        # form walks a sequential stream, so the same seed gives different values.
        # Neither is wrong; reproducibility holds within a form, not across.
        assert (pl.LazyFrame({"loc": [0.0] * 200})
            .select(d = expr.stats.cauchy.rvs("loc", 1.0, random_state=123))
            .collect())["d"].to_list() != rl.cauchy.rvs(0.0, 1.0, 200, 123).to_list()

    def test_09(self):
        # Engine invariance - the reason the draw is keyed by row index
        lf = pl.LazyFrame({"loc": [0.0] * 100_000})
        e = expr.stats.cauchy.rvs("loc", 1.0, random_state=123)
        a = lf.select(d = e).collect(engine="in-memory")["d"].to_list()
        b = lf.select(d = e).collect(engine="streaming")["d"].to_list()
        assert a == b

        # A per-call stream restarted per morsel would repeat itself down the column
        assert a[:50_000] != a[50_000:]

        # Slicing is stable
        assert lf.select(d = e).head(3).collect()["d"].to_list() == a[:3]

        # P(|Z| > 1000) = 2/(1000*pi) ~= 6.4e-4, so 100 000 draws cross a thousand about
        # 64 times, ~32 on each side. That is the branch the row keying has to survive:
        # a draw that far out comes from a uniform within 3.2e-4 of an endpoint, where
        # the cotangent is doing all the work.
        assert max(a) > 1000.0
        assert min(a) < -1000.0

        # A row's draw travels with the row: reversing the frame permutes the results,
        # it does not redraw them
        frame = pl.DataFrame({"loc": [0.0] * 50}).with_row_index("i")
        f = frame.with_columns(d = expr.stats.cauchy.rvs("loc", 1.0, random_state=7, index="i"))
        g = frame.reverse().with_columns(d = expr.stats.cauchy.rvs("loc", 1.0, random_state=7, index="i"))
        assert g.sort("i")["d"].to_list() == f["d"].to_list()

    def test_10(self):
        # Per-row parameters. The draw is `loc + scale * T` with `T` keyed by the seed
        # and the row index alone, so changing `loc` and `scale` rescales the *same* T
        # rather than redrawing it - which is the only per-row check a distribution
        # without moments admits at n = 2.
        base = (pl.LazyFrame({"loc": [0.0, 0.0]})
            .select(d = expr.stats.cauchy.rvs("loc", 1.0, random_state=99))
            .collect())["d"].to_list()
        out = (pl.LazyFrame({"loc": [0.0, 100.0], "scale": [1.0, 2.0]})
            .select(d = expr.stats.cauchy.rvs("loc", "scale", random_state=99))
            .collect())["d"].to_list()
        assert out[0] == base[0]
        assert out[1] == pytest.approx(100.0 + 2.0 * base[1], abs=abs_thresh, rel=rel_thresh)

        # `scale == 0` is degenerate and `rvs_at` short-circuits it without touching the
        # generator, so every row is `loc` for any seed - and for no seed at all
        assert (pl.LazyFrame({"loc": [7.0] * 32})
            .select(d = expr.stats.cauchy.rvs("loc", 0.0, random_state=5))
            .collect())["d"].to_list() == [7.0] * 32
        assert (pl.LazyFrame({"loc": [7.0] * 32})
            .select(d = expr.stats.cauchy.rvs("loc", 0.0))
            .collect())["d"].to_list() == [7.0] * 32

        # Nulls and domain violations null the row, they do not abort the query
        out = (pl.LazyFrame({"loc": [0.0, None, float("inf"), float("-inf"), float("nan")]})
            .select(d = expr.stats.cauchy.rvs("loc", 1.0, random_state=1))
            .collect())["d"].to_list()
        assert out[0] is not None
        assert out[1] is None                      # null in
        assert out[2] is None                      # loc not finite
        assert out[3] is None                      # loc not finite
        assert out[4] is None                      # loc not finite

        out = (pl.LazyFrame({"scale": [1.0, 0.0, -1.0, float("inf"), float("nan"), None]})
            .select(d = expr.stats.cauchy.rvs(0.0, "scale", random_state=1))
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
            .select(d = expr.stats.cauchy.rvs(0.0, 1.0, random_state=1))
            .collect()).height == 4
        assert (pl.LazyFrame({"anything": [0] * 4})
            .select(d = expr.stats.cauchy.rvs(random_state=1))
            .collect()).height == 4

        # Distributional sanity, mirroring test_02 - on the quantiles, never the mean
        n_draws = 100_000
        loc, scale = 5.0, 2.0
        vals = (pl.LazyFrame({"loc": [loc] * n_draws})
            .select(d = expr.stats.cauchy.rvs("loc", scale, random_state=2024))
            .collect())["d"]
        se_median = (np.pi / 2) * scale / n_draws ** 0.5
        se_quart  = np.pi * scale / n_draws ** 0.5
        arr = vals.to_numpy()
        q1, q3 = np.percentile(arr, [25.0, 75.0])
        assert abs(np.median(arr) - loc) < 6 * se_median
        assert abs(q1 - (loc - scale)) < 6 * se_quart
        assert abs(q3 - (loc + scale)) < 6 * se_quart

        # ... and the symmetry: roughly half the draws fall either side of `loc`
        below = sum(1 for v in vals.to_list() if v < loc)
        assert abs(below - n_draws / 2) < 6 * (n_draws * 0.25) ** 0.5

    def test_11(self):
        # Documented caveat: `pl.int_range(pl.len())` restarts at 0 inside each group,
        # so a fixed seed repeats the same draws in every group
        frame = pl.DataFrame({"g": ["a"] * 50 + ["b"] * 50, "loc": [0.0] * 100})
        d = frame.with_columns(
            d = expr.stats.cauchy.rvs("loc", 1.0, random_state=5).over("g"))["d"].to_list()
        assert d[:50] == d[50:]

        d = (frame.group_by("g", maintain_order=True)
            .agg(expr.stats.cauchy.rvs("loc", 1.0, random_state=5)))["loc"].to_list()
        assert d[0] == d[1]

        # ... and it is not a property of the seed: an unseeded expression draws one
        # base seed per call, and the call is flat, so the groups still coincide
        d = frame.with_columns(
            d = expr.stats.cauchy.rvs("loc", 1.0).over("g"))["d"].to_list()
        assert d[:50] == d[50:]

        # ... and a global row index is the documented fix
        d = (frame.with_row_index("i")
            .with_columns(d = expr.stats.cauchy.rvs("loc", 1.0, random_state=5, index="i").over("g"))
            )["d"].to_list()
        assert d[:50] != d[50:]

        # Documented caveat: independent columns need distinct seeds
        out = pl.DataFrame({"loc": [0.0] * 100}).with_columns(
            x = expr.stats.cauchy.rvs("loc", 1.0, random_state=1),
            y = expr.stats.cauchy.rvs("loc", 1.0, random_state=2),
        )
        assert out["x"].to_list() != out["y"].to_list()

    def test_12(self):
        # The expression must accept the same seeds the eager form does, which means
        # the whole u64 range has to survive the pickled kwargs boundary
        for random_state in [0, 2**53, 2**63 - 1, 2**63, 2**64 - 1]:
            out = (pl.LazyFrame({"loc": [0.0] * 4})
                .select(d = expr.stats.cauchy.rvs("loc", 1.0, random_state=random_state))
                .collect())
            assert out.height == 4
            assert all(math.isfinite(v) for v in out["d"].to_list())

        # Seeds either side of the signed boundary stay distinct
        def draw(random_state):
            return (pl.LazyFrame({"loc": [0.0] * 50})
                .select(d = expr.stats.cauchy.rvs("loc", 1.0, random_state=random_state))
                .collect())["d"].to_list()
        assert draw(2**63 - 1) != draw(2**63)

        # Rejected the same way the eager form rejects them, and on the Python side -
        # `_seed_to_i64` raises while the expression is being built, not at collect
        for random_state in ["abc", -1, 1.5, 2**64]:
            with pytest.raises(Exception):
                expr.stats.cauchy.rvs("loc", 1.0, random_state=random_state)

#-----------------------------------------------------------------------------#
# ---- CAUCHY.PDF(x, loc, scale)
#-----------------------------------------------------------------------------#
class TestCauchyPDF:
    def test_01(self):
        xs     = np.array([0.0, 1.0, -1.0, 2.0, 3.0, 6.0, 5.0, 7.0, -3.0, 0.0,  0.0,  0.0, 100.0, -100.0, 1e4, 3.79e-99])
        locs   = np.array([0.0, 0.0,  0.0, 0.0, 0.0, 0.0, 5.0, 5.0, -5.0, 0.0,  0.0,  0.0,   0.0,    0.0, 1e4, 0.0])
        scales = np.array([1.0, 1.0,  1.0, 1.0, 1.0, 1.0, 1.0, 2.0,  2.0, 100.0, 0.01, 1e6,   1.0,    1.0, 1e3, 1e-100])
        outs = np.array([rl.cauchy.pdf(x, loc, scale) for (x, loc, scale) in zip(xs, locs, scales)])
        refs = sc.cauchy.pdf(xs, locs, scales)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))

    def test_02(self):
        rng    = np.random.RandomState(42)
        xs     = rng.uniform(-1000.0, 1000.0, 1000)
        locs   = rng.uniform(-1000.0, 1000.0, 1000)
        scales = rng.uniform(0.00001, 1000.0, 1000)
        outs = np.array([rl.cauchy.pdf(x, loc, scale) for (x, loc, scale) in zip(xs, locs, scales)])
        refs = sc.cauchy.pdf(xs, locs, scales)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))

    def test_03(self):
        xs     = np.array([0.0,  1e6, -1e6, 700.0, -700.0, 1e-300, -1e-300, 0.0,  0.0,  1e4,  -1e4, -1e10, 1e10,          0.0])
        locs   = np.array([0.0,  1e6, -1e6,   0.0,    0.0,    0.0,     0.0, 1e6, -1e6,  0.0,   0.0,   0.0,  0.0,          0.0])
        scales = np.array([1e-6, 1e3,  1e3,   1.0,    1.0,    1.0,     1.0, 1e6,  1e6, 1e-3,  1e-3,   1.0,  1.0, float('inf')])
        outs = np.array([rl.cauchy.pdf(x, loc, scale) for (x, loc, scale) in zip(xs, locs, scales)])
        refs = sc.cauchy.pdf(xs, locs, scales)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))

    def test_04(self):
        for x in [float('inf'), float('-inf'), float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.cauchy.pdf(x, 0.0, 1.0)

    def test_05(self):
        for loc in [float('inf'), float('-inf'), float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.cauchy.pdf(0.0, loc, 1.0)

    def test_06(self):
        for scale in [0.0, -1.0, -0.5, float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.cauchy.pdf(0.0, 0.0, scale)

    def test_07(self):
        # Multiple Polars Series
        assert rl.cauchy.pdf(pl.Series([-1.0, 1.0])).to_list() == [
            rl.cauchy.pdf(-1.0), rl.cauchy.pdf(1.0)
        ]
        assert rl.cauchy.pdf(2.0, pl.Series([0.0, 1.0])).to_list() == [
            rl.cauchy.pdf(2.0, 0.0), rl.cauchy.pdf(2.0, 1.0)
        ]
        assert rl.cauchy.pdf(pl.Series([0.0, 7.0]), pl.Series([0.0, 5.0]),
                             pl.Series([1.0, 2.0])).to_list() == [
            rl.cauchy.pdf(0.0, 0.0, 1.0), rl.cauchy.pdf(7.0, 5.0, 2.0)
        ]

        # A length-1 Series broadcasts like a scalar
        assert rl.cauchy.pdf(pl.Series([-1.0, 1.0]), pl.Series([0.0])).to_list() == [
            rl.cauchy.pdf(-1.0), rl.cauchy.pdf(1.0)
        ]

        # The result is Float64 and named after the first Series argument
        assert rl.cauchy.pdf(pl.Series("x", [-1.0, 1.0])).name == "x"
        assert rl.cauchy.pdf(2.0, pl.Series("loc", [0.0, 1.0])).name == "loc"
        assert rl.cauchy.pdf(2.0, 0.0, pl.Series("scale", [1.0, 2.0])).name == "scale"
        assert rl.cauchy.pdf(pl.Series([-1.0, 1.0])).dtype == pl.Float64

        # An integer column is cast to Float64, it is not rejected
        assert rl.cauchy.pdf(pl.Series([1, 2])).to_list() == [
            rl.cauchy.pdf(1.0), rl.cauchy.pdf(2.0)
        ]

        # A DataFrame column is just a Series
        frame = pl.DataFrame({"x": [0.0, 7.0], "loc": [0.0, 5.0], "scale": [1.0, 2.0]})
        assert rl.cauchy.pdf(frame["x"], frame["loc"], frame["scale"]).to_list() == [
            rl.cauchy.pdf(0.0, 0.0, 1.0), rl.cauchy.pdf(7.0, 5.0, 2.0)
        ]

        # The density is symmetric about `loc`, row by row
        assert rl.cauchy.pdf(pl.Series([-2.0, -1.0, 0.0, 1.0, 2.0])).to_list() == \
               rl.cauchy.pdf(pl.Series([2.0, 1.0, 0.0, -1.0, -2.0])).to_list()

        # ... and the peak is 1/(pi * scale), half of it one scale out
        assert rl.cauchy.pdf(pl.Series([0.0])).to_list() == pytest.approx(
            [1.0 / math.pi], abs=abs_thresh, rel=rel_thresh)
        assert rl.cauchy.pdf(pl.Series([1.0])).to_list() == pytest.approx(
            [0.5 / math.pi], abs=abs_thresh, rel=rel_thresh)

        # Input Violations
        assert rl.cauchy.pdf(pl.Series([2.0, None])).to_list()[1] is None
        assert rl.cauchy.pdf(2.0, pl.Series([0.0, None])).to_list()[1] is None
        assert rl.cauchy.pdf(2.0, 0.0, pl.Series([1.0, None])).to_list()[1] is None
        assert all(x is None for x in rl.cauchy.pdf(pl.Series([None, None])).to_list())
        assert rl.cauchy.pdf(pl.Series([2.0, float("inf")])).to_list()[1] is None       # x not finite
        assert rl.cauchy.pdf(pl.Series([2.0, float("-inf")])).to_list()[1] is None      # x not finite
        assert rl.cauchy.pdf(pl.Series([2.0, float("nan")])).to_list()[1] is None       # x not finite
        assert rl.cauchy.pdf(2.0, pl.Series([0.0, float("inf")])).to_list()[1] is None  # loc not finite
        assert rl.cauchy.pdf(2.0, pl.Series([0.0, float("nan")])).to_list()[1] is None  # loc not finite
        assert rl.cauchy.pdf(2.0, 0.0, pl.Series([1.0, 0.0])).to_list()[1] is None      # scale <= 0
        assert rl.cauchy.pdf(2.0, 0.0, pl.Series([1.0, -1.0])).to_list()[1] is None     # scale <= 0
        assert rl.cauchy.pdf(2.0, 0.0, pl.Series([1.0, float("nan")])).to_list()[1] is None

        # `scale = +inf` is a value, not a violation: the density flattens onto 0
        assert rl.cauchy.pdf(0.0, 0.0, pl.Series([float("inf")])).to_list() == [0.0]

        # Unlike a normal's, the far tails stay strictly positive - they decay
        # polynomially, so they never underflow at this distance
        vals = rl.cauchy.pdf(pl.Series([1e10, -1e10])).to_list()
        assert vals[0] > 0.0 and vals[0] == vals[1]

        # The scalar path stays strict where the Series path nulls
        with pytest.raises(Exception):
            rl.cauchy.pdf(2.0, 0.0, 0.0)

        # Length of inputs mismatch
        with pytest.raises(ValueError, match="lengths don't match"):
            rl.cauchy.pdf(pl.Series([-1.0, 0.0, 1.0]), pl.Series([0.0, 1.0]))

    def test_08(self):
        data = {"x": [0.0, 7.0], "loc": [0.0, 5.0], "scale": [1.0, 2.0]}
        want = [rl.cauchy.pdf(0.0, 0.0, 1.0), rl.cauchy.pdf(7.0, 5.0, 2.0)]

        # Polars DataFrame
        out = pl.DataFrame(data).with_columns(
            result = expr.stats.cauchy.pdf("x", "loc", "scale"))
        assert out.columns == ["x", "loc", "scale", "result"]
        assert out["result"].dtype == pl.Float64
        assert out["result"].to_list() == want

        # Polars LazyFrame
        assert (pl.LazyFrame(data)
            .select(result = expr.stats.cauchy.pdf(pl.col("x"), pl.col("loc"), pl.col("scale")))
            .collect())["result"].to_list() == want

        # Literals broadcast against columns
        assert (pl.LazyFrame({"x": [-1.0, 2.0]})
            .select(result = expr.stats.cauchy.pdf("x", 0.0, 3.0))
            .collect())["result"].to_list() == [
                rl.cauchy.pdf(-1.0, 0.0, 3.0), rl.cauchy.pdf(2.0, 0.0, 3.0)]

        # `loc` and `scale` default to 0 and 1 and are broadcastable per row
        assert (pl.LazyFrame({"x": [-1.0, 2.0], "loc": [0.0, 1.0]})
            .select(result = expr.stats.cauchy.pdf("x", "loc"))
            .collect())["result"].to_list() == [
                rl.cauchy.pdf(-1.0), rl.cauchy.pdf(2.0, 1.0)]

        # A bad row nulls that row rather than aborting the query
        assert (pl.LazyFrame({"x": [0.5, float("inf"), float("nan"), None]})
            .select(result = expr.stats.cauchy.pdf("x"))
            .collect())["result"].to_list() == [rl.cauchy.pdf(0.5), None, None, None]
        assert (pl.LazyFrame({"loc": [0.0, float("inf"), None]})
            .select(result = expr.stats.cauchy.pdf(2.0, "loc"))
            .collect())["result"].to_list() == [rl.cauchy.pdf(2.0), None, None]
        assert (pl.LazyFrame({"scale": [1.0, 0.0, -1.0, float("nan"), None]})
            .select(result = expr.stats.cauchy.pdf(2.0, 0.0, "scale"))
            .collect())["result"].to_list() == [rl.cauchy.pdf(2.0), None, None, None, None]

        # The streaming engine agrees with the in-memory one
        lf = pl.LazyFrame({"x": [i / 10 - 10.0 for i in range(200)]}) \
            .select(result = expr.stats.cauchy.pdf("x", 0.0, 2.0))
        assert lf.collect(engine="streaming")["result"].to_list() == \
               lf.collect(engine="in-memory")["result"].to_list()

#-----------------------------------------------------------------------------#
# ---- CAUCHY.CDF(x, loc, scale)
#-----------------------------------------------------------------------------#
class TestCauchyCDF:
    def test_01(self):
        xs     = np.array([0,  1, -1,  0,  1,  2,  0,   0,  1, -1,  10, -10, 100,   1,   1, 1000, -1000,  5,    0,  -5,  38, -38])
        locs   = np.array([0,  0,  0,  1,  1,  0,  0,   0,  0,  0,   0,   0, 100,   0,   0, 1000, -1000, 10,  -10, -10,   0,   0])
        scales = np.array([1,  1,  1,  1,  1,  1,  2, 0.5,  2,  2,   1,   1,  10, 1e-6, 1e6,  100,   100,  2,    1,   2,   1,   1])
        outs = np.array([rl.cauchy.cdf(x, loc, scale) for (x, loc, scale) in zip(xs, locs, scales)])
        refs = sc.cauchy.cdf(xs, locs, scales)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))

    def test_02(self):
        rng    = np.random.RandomState(101)
        xs     = rng.uniform(-1000.0, 1000.0, 1000)
        locs   = rng.uniform(-1000.0, 1000.0, 1000)
        scales = rng.uniform(0.00001, 1000.0, 1000)
        outs = np.array([rl.cauchy.cdf(x, loc, scale) for (x, loc, scale) in zip(xs, locs, scales)])
        refs = sc.cauchy.cdf(xs, locs, scales)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))

    def test_03(self):
        xs     = np.array([1e10, -1e10,  1e4, -1e4, 0.0,  0.0, 700.0, -700.0, 1e-300, -1e-300, 1e300, -1e300,          0.0])
        locs   = np.array([ 0.0,   0.0,  0.0,  0.0, 1e6, -1e6,   0.0,    0.0,    0.0,     0.0,   0.0,    0.0,          0.0])
        scales = np.array([ 1.0,   1.0, 1e-3, 1e-3, 1e6,  1e6,   1.0,    1.0,    1.0,     1.0,   1.0,    1.0, float('inf')])
        outs = np.array([rl.cauchy.cdf(x, loc, scale) for (x, loc, scale) in zip(xs, locs, scales)])
        refs = sc.cauchy.cdf(xs, locs, scales)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))

    def test_04(self):
        for x in [float('inf'), float('-inf'), float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.cauchy.cdf(x, 0.0, 1.0)

    def test_05(self):
        for loc in [float('inf'), float('-inf'), float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.cauchy.cdf(0.0, loc, 1.0)

    def test_06(self):
        for scale in [0.0, -1.0, -0.5, float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.cauchy.cdf(0.0, 0.0, scale)

    def test_07(self):
        # Multiple Polars Series
        assert rl.cauchy.cdf(pl.Series([-1.0, 1.0])).to_list() == [
            rl.cauchy.cdf(-1.0), rl.cauchy.cdf(1.0)
        ]
        assert rl.cauchy.cdf(2.0, pl.Series([0.0, 1.0])).to_list() == [
            rl.cauchy.cdf(2.0, 0.0), rl.cauchy.cdf(2.0, 1.0)
        ]
        assert rl.cauchy.cdf(pl.Series([0.0, 7.0]), pl.Series([0.0, 5.0]),
                             pl.Series([1.0, 2.0])).to_list() == [
            rl.cauchy.cdf(0.0, 0.0, 1.0), rl.cauchy.cdf(7.0, 5.0, 2.0)
        ]

        # A length-1 Series broadcasts like a scalar
        assert rl.cauchy.cdf(pl.Series([-1.0, 1.0]), pl.Series([0.0])).to_list() == [
            rl.cauchy.cdf(-1.0), rl.cauchy.cdf(1.0)
        ]

        # The result is Float64 and named after the first Series argument
        assert rl.cauchy.cdf(pl.Series("x", [-1.0, 1.0])).name == "x"
        assert rl.cauchy.cdf(2.0, pl.Series("loc", [0.0, 1.0])).name == "loc"
        assert rl.cauchy.cdf(pl.Series([-1.0, 1.0])).dtype == pl.Float64

        # An integer column is cast to Float64, it is not rejected
        assert rl.cauchy.cdf(pl.Series([0, 1])).to_list() == [
            rl.cauchy.cdf(0.0), rl.cauchy.cdf(1.0)
        ]

        # `cdf` and `sf` are complements row by row, and the quartiles sit exactly one
        # scale either side of `loc`
        xs = pl.Series([-3.0, -1.0, 0.0, 1.0, 3.0])
        assert [c + s for c, s in zip(rl.cauchy.cdf(xs).to_list(),
                                      rl.cauchy.sf(xs).to_list())] == \
               pytest.approx([1.0] * 5, abs=abs_thresh, rel=rel_thresh)
        assert rl.cauchy.cdf(pl.Series([0.0])).to_list() == [0.5]
        assert rl.cauchy.cdf(pl.Series([-1.0, 1.0])).to_list() == [0.25, 0.75]

        # Monotone non-decreasing down the column
        vals = rl.cauchy.cdf(xs).to_list()
        assert vals == sorted(vals)

        # Input Violations
        assert rl.cauchy.cdf(pl.Series([2.0, None])).to_list()[1] is None
        assert rl.cauchy.cdf(2.0, pl.Series([0.0, None])).to_list()[1] is None
        assert rl.cauchy.cdf(2.0, 0.0, pl.Series([1.0, None])).to_list()[1] is None
        assert all(x is None for x in rl.cauchy.cdf(pl.Series([None, None])).to_list())
        assert rl.cauchy.cdf(pl.Series([2.0, float("inf")])).to_list()[1] is None       # x not finite
        assert rl.cauchy.cdf(pl.Series([2.0, float("-inf")])).to_list()[1] is None      # x not finite
        assert rl.cauchy.cdf(pl.Series([2.0, float("nan")])).to_list()[1] is None       # x not finite
        assert rl.cauchy.cdf(2.0, pl.Series([0.0, float("inf")])).to_list()[1] is None  # loc not finite
        assert rl.cauchy.cdf(2.0, 0.0, pl.Series([1.0, 0.0])).to_list()[1] is None      # scale <= 0
        assert rl.cauchy.cdf(2.0, 0.0, pl.Series([1.0, -1.0])).to_list()[1] is None     # scale <= 0
        assert rl.cauchy.cdf(2.0, 0.0, pl.Series([1.0, float("nan")])).to_list()[1] is None

        # `scale = +inf` is a value, not a violation: every point sits at the median
        assert rl.cauchy.cdf(2.0, 0.0, pl.Series([float("inf")])).to_list() == [0.5]

        # The far tails do *not* saturate - this is where the Cauchy parts company
        # with the normal, whose CDF is 0.0 and 1.0 by 1e10
        far = rl.cauchy.cdf(pl.Series([-1e10, 1e10])).to_list()
        assert far[0] > 0.0 and far[1] < 1.0

        # The scalar path stays strict where the Series path nulls
        with pytest.raises(Exception):
            rl.cauchy.cdf(2.0, 0.0, 0.0)

        # Length of inputs mismatch
        with pytest.raises(ValueError, match="lengths don't match"):
            rl.cauchy.cdf(pl.Series([-1.0, 0.0, 1.0]), pl.Series([0.0, 1.0]))

    def test_08(self):
        data = {"x": [0.0, 7.0], "loc": [0.0, 5.0], "scale": [1.0, 2.0]}
        want = [rl.cauchy.cdf(0.0, 0.0, 1.0), rl.cauchy.cdf(7.0, 5.0, 2.0)]

        out = pl.DataFrame(data).with_columns(
            result = expr.stats.cauchy.cdf("x", "loc", "scale"))
        assert out["result"].dtype == pl.Float64
        assert out["result"].to_list() == want

        assert (pl.LazyFrame(data)
            .select(result = expr.stats.cauchy.cdf(pl.col("x"), pl.col("loc"), pl.col("scale")))
            .collect())["result"].to_list() == want

        # `cdf` and `sf` are complements inside a single query
        out = (pl.LazyFrame({"x": [-3.0, -1.0, 0.0, 1.0, 3.0]})
            .select(c = expr.stats.cauchy.cdf("x", 1.0, 2.0),
                    s = expr.stats.cauchy.sf("x", 1.0, 2.0))
            .collect())
        assert [c + s for c, s in zip(out["c"].to_list(), out["s"].to_list())] == \
               pytest.approx([1.0] * 5, abs=abs_thresh, rel=rel_thresh)

        # A bad row nulls that row rather than aborting the query
        assert (pl.LazyFrame({"x": [0.5, float("inf"), float("nan"), None]})
            .select(result = expr.stats.cauchy.cdf("x"))
            .collect())["result"].to_list() == [rl.cauchy.cdf(0.5), None, None, None]
        assert (pl.LazyFrame({"scale": [1.0, 0.0, -1.0, None]})
            .select(result = expr.stats.cauchy.cdf(2.0, 0.0, "scale"))
            .collect())["result"].to_list() == [rl.cauchy.cdf(2.0), None, None, None]

        # The streaming engine agrees with the in-memory one
        lf = pl.LazyFrame({"x": [i / 10 - 10.0 for i in range(200)]}) \
            .select(result = expr.stats.cauchy.cdf("x", 0.0, 2.0))
        assert lf.collect(engine="streaming")["result"].to_list() == \
               lf.collect(engine="in-memory")["result"].to_list()

#-----------------------------------------------------------------------------#
# ---- CAUCHY.SF(x, loc, scale)
#-----------------------------------------------------------------------------#
class TestCauchySF:
    def test_01(self):
        xs     = np.array([0,  1, -1,  0,  1,  2,  0,   0,  1, -1,  10, -10, 100,   1,   1, 1000, -1000,  5,    0,  -5,  38, -38])
        locs   = np.array([0,  0,  0,  1,  1,  0,  0,   0,  0,  0,   0,   0, 100,   0,   0, 1000, -1000, 10,  -10, -10,   0,   0])
        scales = np.array([1,  1,  1,  1,  1,  1,  2, 0.5,  2,  2,   1,   1,  10, 1e-6, 1e6,  100,   100,  2,    1,   2,   1,   1])
        outs = np.array([rl.cauchy.sf(x, loc, scale) for (x, loc, scale) in zip(xs, locs, scales)])
        refs = sc.cauchy.sf(xs, locs, scales)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))

    def test_02(self):
        rng    = np.random.RandomState(202)
        xs     = rng.uniform(-1000.0, 1000.0, 1000)
        locs   = rng.uniform(-1000.0, 1000.0, 1000)
        scales = rng.uniform(0.00001, 1000.0, 1000)
        outs = np.array([rl.cauchy.sf(x, loc, scale) for (x, loc, scale) in zip(xs, locs, scales)])
        refs = sc.cauchy.sf(xs, locs, scales)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))

    def test_03(self):
        xs     = np.array([1e10, -1e10,  1e4, -1e4, 0.0,  0.0, 700.0, -700.0, 1e-300, -1e-300, 1e300, -1e300,          0.0])
        locs   = np.array([ 0.0,   0.0,  0.0,  0.0, 1e6, -1e6,   0.0,    0.0,    0.0,     0.0,   0.0,    0.0,          0.0])
        scales = np.array([ 1.0,   1.0, 1e-3, 1e-3, 1e6,  1e6,   1.0,    1.0,    1.0,     1.0,   1.0,    1.0, float('inf')])
        outs = np.array([rl.cauchy.sf(x, loc, scale) for (x, loc, scale) in zip(xs, locs, scales)])
        refs = sc.cauchy.sf(xs, locs, scales)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))

    def test_04(self):
        for x in [float('inf'), float('-inf'), float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.cauchy.sf(x, 0.0, 1.0)

    def test_05(self):
        for loc in [float('inf'), float('-inf'), float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.cauchy.sf(0.0, loc, 1.0)

    def test_06(self):
        for scale in [0.0, -1.0, -0.5, float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.cauchy.sf(0.0, 0.0, scale)

    def test_07(self):
        # Multiple Polars Series
        assert rl.cauchy.sf(pl.Series([-1.0, 1.0])).to_list() == [
            rl.cauchy.sf(-1.0), rl.cauchy.sf(1.0)
        ]
        assert rl.cauchy.sf(2.0, pl.Series([0.0, 1.0])).to_list() == [
            rl.cauchy.sf(2.0, 0.0), rl.cauchy.sf(2.0, 1.0)
        ]
        assert rl.cauchy.sf(pl.Series([0.0, 7.0]), pl.Series([0.0, 5.0]),
                            pl.Series([1.0, 2.0])).to_list() == [
            rl.cauchy.sf(0.0, 0.0, 1.0), rl.cauchy.sf(7.0, 5.0, 2.0)
        ]

        # A length-1 Series broadcasts like a scalar
        assert rl.cauchy.sf(pl.Series([-1.0, 1.0]), pl.Series([0.0])).to_list() == [
            rl.cauchy.sf(-1.0), rl.cauchy.sf(1.0)
        ]

        # The result is Float64 and named after the first Series argument
        assert rl.cauchy.sf(pl.Series("x", [-1.0, 1.0])).name == "x"
        assert rl.cauchy.sf(2.0, pl.Series("loc", [0.0, 1.0])).name == "loc"
        assert rl.cauchy.sf(pl.Series([-1.0, 1.0])).dtype == pl.Float64

        # An integer column is cast to Float64, it is not rejected
        assert rl.cauchy.sf(pl.Series([0, 1])).to_list() == [
            rl.cauchy.sf(0.0), rl.cauchy.sf(1.0)
        ]

        # Symmetry: `sf(loc + d) == cdf(loc - d)`, row by row
        ds = pl.Series([0.5, 1.0, 2.0, 3.0])
        assert rl.cauchy.sf(ds).to_list() == pytest.approx(
            rl.cauchy.cdf(-ds).to_list(), abs=abs_thresh, rel=rel_thresh)
        assert rl.cauchy.sf(pl.Series([0.0])).to_list() == [0.5]
        assert rl.cauchy.sf(pl.Series([-1.0, 1.0])).to_list() == [0.75, 0.25]

        # Monotone non-increasing down the column
        vals = rl.cauchy.sf(pl.Series([-3.0, -1.0, 0.0, 1.0, 3.0])).to_list()
        assert vals == sorted(vals, reverse=True)

        # Input Violations
        assert rl.cauchy.sf(pl.Series([2.0, None])).to_list()[1] is None
        assert rl.cauchy.sf(2.0, pl.Series([0.0, None])).to_list()[1] is None
        assert rl.cauchy.sf(2.0, 0.0, pl.Series([1.0, None])).to_list()[1] is None
        assert all(x is None for x in rl.cauchy.sf(pl.Series([None, None])).to_list())
        assert rl.cauchy.sf(pl.Series([2.0, float("inf")])).to_list()[1] is None       # x not finite
        assert rl.cauchy.sf(pl.Series([2.0, float("-inf")])).to_list()[1] is None      # x not finite
        assert rl.cauchy.sf(pl.Series([2.0, float("nan")])).to_list()[1] is None       # x not finite
        assert rl.cauchy.sf(2.0, pl.Series([0.0, float("inf")])).to_list()[1] is None  # loc not finite
        assert rl.cauchy.sf(2.0, 0.0, pl.Series([1.0, 0.0])).to_list()[1] is None      # scale <= 0
        assert rl.cauchy.sf(2.0, 0.0, pl.Series([1.0, -1.0])).to_list()[1] is None     # scale <= 0
        assert rl.cauchy.sf(2.0, 0.0, pl.Series([1.0, float("nan")])).to_list()[1] is None

        # `scale = +inf` is a value, not a violation: every point sits at the median
        assert rl.cauchy.sf(2.0, 0.0, pl.Series([float("inf")])).to_list() == [0.5]

        # The far tails do not saturate
        far = rl.cauchy.sf(pl.Series([-1e10, 1e10])).to_list()
        assert far[0] < 1.0 and far[1] > 0.0

        # The scalar path stays strict where the Series path nulls
        with pytest.raises(Exception):
            rl.cauchy.sf(2.0, 0.0, 0.0)

        # Length of inputs mismatch
        with pytest.raises(ValueError, match="lengths don't match"):
            rl.cauchy.sf(pl.Series([-1.0, 0.0, 1.0]), pl.Series([0.0, 1.0]))

    def test_08(self):
        data = {"x": [0.0, 7.0], "loc": [0.0, 5.0], "scale": [1.0, 2.0]}
        want = [rl.cauchy.sf(0.0, 0.0, 1.0), rl.cauchy.sf(7.0, 5.0, 2.0)]

        out = pl.DataFrame(data).with_columns(
            result = expr.stats.cauchy.sf("x", "loc", "scale"))
        assert out["result"].dtype == pl.Float64
        assert out["result"].to_list() == want

        assert (pl.LazyFrame(data)
            .select(result = expr.stats.cauchy.sf(pl.col("x"), pl.col("loc"), pl.col("scale")))
            .collect())["result"].to_list() == want

        # Symmetry holds inside a single query too
        out = (pl.LazyFrame({"d": [0.5, 1.0, 2.0, 3.0]})
            .select(s = expr.stats.cauchy.sf("d", 0.0, 2.0),
                    c = expr.stats.cauchy.cdf(-pl.col("d"), 0.0, 2.0))
            .collect())
        assert out["s"].to_list() == pytest.approx(
            out["c"].to_list(), abs=abs_thresh, rel=rel_thresh)

        # A bad row nulls that row rather than aborting the query
        assert (pl.LazyFrame({"x": [0.5, float("inf"), float("nan"), None]})
            .select(result = expr.stats.cauchy.sf("x"))
            .collect())["result"].to_list() == [rl.cauchy.sf(0.5), None, None, None]
        assert (pl.LazyFrame({"scale": [1.0, 0.0, -1.0, None]})
            .select(result = expr.stats.cauchy.sf(2.0, 0.0, "scale"))
            .collect())["result"].to_list() == [rl.cauchy.sf(2.0), None, None, None]

        # The streaming engine agrees with the in-memory one
        lf = pl.LazyFrame({"x": [i / 10 - 10.0 for i in range(200)]}) \
            .select(result = expr.stats.cauchy.sf("x", 0.0, 2.0))
        assert lf.collect(engine="streaming")["result"].to_list() == \
               lf.collect(engine="in-memory")["result"].to_list()

#-----------------------------------------------------------------------------#
# ---- CAUCHY.PPF(q, loc, scale)
#-----------------------------------------------------------------------------#
class TestCauchyPPF:
    def test_01(self):
        qs     = np.array([0.5, 0.75, 0.25, 0.5, 0.75, 0.9, 0.5, 0.5, 0.75, 0.25,
                           0.9999, 0.0001, 0.5, 0.5, 0.5, 0.5, 0.5, 0.25, 0.5, 0.25])
        locs   = np.array([0,   0,    0,    1,   1,    0,   0,   0,   0,    0,     0,    0, 100,   0,   0, 1000, -1000, 10, -10, -10])
        scales = np.array([1,   1,    1,    1,   1,    1,   2, 0.5,   2,    2,     1,    1,  10, 1e-6, 1e6,  100,   100,  2,   1,   2])
        outs = np.array([rl.cauchy.ppf(q, loc, scale) for (q, loc, scale) in zip(qs, locs, scales)])
        refs = sc.cauchy.ppf(qs, locs, scales)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))

    def test_02(self):
        rng    = np.random.RandomState(303)
        qs     = rng.uniform(0.00001, 0.99999, 1000)
        locs   = rng.uniform(-1000.0, 1000.0, 1000)
        scales = rng.uniform(0.00001, 1000.0, 1000)
        outs = np.array([rl.cauchy.ppf(q, loc, scale) for (q, loc, scale) in zip(qs, locs, scales)])
        refs = sc.cauchy.ppf(qs, locs, scales)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))

    def test_03(self):
        qs     = np.array([0.0, 1.0, 1e-15, 1 - 1e-15, 1e-300, 1 - 1e-300, 0.99999, 0.00001,  0.5,  0.5,  0.5, 0.5, 5e-324, 1 - 1e-16,          0.3,          0.7])
        locs   = np.array([0.0, 0.0,   0.0,       0.0,    0.0,        0.0,     0.0,     0.0,  1e6, -1e6,  0.0, 0.0,    0.0,       0.0,          0.0,          0.0])
        scales = np.array([1.0, 1.0,   1.0,       1.0,    1.0,        1.0,     1.0,     1.0, 1e-6,  1e6,  1e6, 1e6,    1.0,       1.0, float('inf'), float('inf')])
        outs = np.array([rl.cauchy.ppf(q, loc, scale) for (q, loc, scale) in zip(qs, locs, scales)])
        refs = sc.cauchy.ppf(qs, locs, scales)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
        # Degenerate scale = +inf pushes each tail to its infinite bound, while the
        # median short-circuit still returns loc (SciPy yields nan here)
        assert rl.cauchy.ppf(0.5, 4.0, float('inf')) == 4.0

    def test_04(self):
        for q in [-0.1, -1.0, 1.1, 2.0, float('inf'), float('-inf'), float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.cauchy.ppf(q, 0.0, 1.0)

    def test_05(self):
        for loc in [float('inf'), float('-inf'), float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.cauchy.ppf(0.5, loc, 1.0)

    def test_06(self):
        for scale in [0.0, -1.0, -0.5, float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.cauchy.ppf(0.5, 0.0, scale)

    def test_07(self):
        # Multiple Polars Series
        assert rl.cauchy.ppf(pl.Series([0.25, 0.75])).to_list() == [
            rl.cauchy.ppf(0.25), rl.cauchy.ppf(0.75)
        ]
        assert rl.cauchy.ppf(pl.Series([0.5, 0.95]), pl.Series([0.0, 5.0]),
                             pl.Series([1.0, 2.0])).to_list() == [
            rl.cauchy.ppf(0.5, 0.0, 1.0), rl.cauchy.ppf(0.95, 5.0, 2.0)
        ]

        # A length-1 Series broadcasts like a scalar
        assert rl.cauchy.ppf(pl.Series([0.25, 0.75]), pl.Series([2.0])).to_list() == [
            rl.cauchy.ppf(0.25, 2.0), rl.cauchy.ppf(0.75, 2.0)
        ]

        # The result is Float64 and named after the first Series argument
        assert rl.cauchy.ppf(pl.Series("q", [0.25, 0.75])).name == "q"
        assert rl.cauchy.ppf(0.5, pl.Series("loc", [0.0, 1.0])).name == "loc"
        assert rl.cauchy.ppf(pl.Series([0.25, 0.75])).dtype == pl.Float64

        # An integer column is cast to Float64, it is not rejected - and 0 / 1 are the
        # infinite bounds, not a violation
        assert rl.cauchy.ppf(pl.Series([0, 1])).to_list() == [
            rl.cauchy.ppf(0.0), rl.cauchy.ppf(1.0)
        ]

        # `ppf` inverts `cdf` row by row
        qs = pl.Series([0.05, 0.25, 0.5, 0.75, 0.95])
        assert rl.cauchy.cdf(rl.cauchy.ppf(qs, 1.0, 2.0), 1.0, 2.0).to_list() == \
               pytest.approx(qs.to_list(), abs=abs_thresh, rel=rel_thresh)

        # ... and is antisymmetric about the median: `ppf(0.5) == loc` exactly, and the
        # two tails are mirror images
        assert rl.cauchy.ppf(pl.Series([0.5]), 4.0, 3.0).to_list() == [4.0]
        assert rl.cauchy.ppf(pl.Series([0.1, 0.2, 0.3])).to_list() == pytest.approx(
            [-v for v in rl.cauchy.ppf(pl.Series([0.9, 0.8, 0.7])).to_list()],
            abs=abs_thresh, rel=rel_thresh)

        # The quartiles are exactly one scale either side of `loc` - the defining
        # property of the scale parameter
        assert rl.cauchy.ppf(pl.Series([0.25, 0.75]), 0.0, 3.0).to_list() == pytest.approx(
            [-3.0, 3.0], abs=abs_thresh, rel=rel_thresh)

        # Documented boundaries: q == 0 and q == 1 are the infinite bounds, and a
        # degenerate scale pushes each tail to its bound while the median still
        # short-circuits to `loc`
        assert rl.cauchy.ppf(pl.Series([0.0, 1.0]), 7.0).to_list() == [
            float("-inf"), float("inf")]
        assert rl.cauchy.ppf(pl.Series([0.3, 0.7]), 0.0, float("inf")).to_list() == [
            float("-inf"), float("inf")]
        assert rl.cauchy.ppf(0.5, 4.0, pl.Series([float("inf")])).to_list() == [4.0]

        # Input Violations
        assert rl.cauchy.ppf(pl.Series([0.5, None])).to_list()[1] is None
        assert rl.cauchy.ppf(0.5, pl.Series([0.0, None])).to_list()[1] is None
        assert rl.cauchy.ppf(0.5, 0.0, pl.Series([1.0, None])).to_list()[1] is None
        assert all(x is None for x in rl.cauchy.ppf(pl.Series([None, None])).to_list())
        assert rl.cauchy.ppf(pl.Series([0.5, -0.1])).to_list()[1] is None               # q outside [0; 1]
        assert rl.cauchy.ppf(pl.Series([0.5, 1.1])).to_list()[1] is None                # q outside [0; 1]
        assert rl.cauchy.ppf(pl.Series([0.5, float("nan")])).to_list()[1] is None       # q not finite
        assert rl.cauchy.ppf(pl.Series([0.5, float("inf")])).to_list()[1] is None       # q not finite
        assert rl.cauchy.ppf(0.5, pl.Series([0.0, float("inf")])).to_list()[1] is None  # loc not finite
        assert rl.cauchy.ppf(0.5, 0.0, pl.Series([1.0, 0.0])).to_list()[1] is None      # scale <= 0
        assert rl.cauchy.ppf(0.5, 0.0, pl.Series([1.0, -1.0])).to_list()[1] is None     # scale <= 0
        assert rl.cauchy.ppf(0.5, 0.0, pl.Series([1.0, float("nan")])).to_list()[1] is None

        # The scalar path stays strict where the Series path nulls
        with pytest.raises(Exception):
            rl.cauchy.ppf(1.5)

        # Length of inputs mismatch
        with pytest.raises(ValueError, match="lengths don't match"):
            rl.cauchy.ppf(pl.Series([0.25, 0.5, 0.75]), pl.Series([0.0, 1.0]))

    def test_08(self):
        data = {"q": [0.5, 0.95], "loc": [0.0, 5.0], "scale": [1.0, 2.0]}
        want = [rl.cauchy.ppf(0.5, 0.0, 1.0), rl.cauchy.ppf(0.95, 5.0, 2.0)]

        out = pl.DataFrame(data).with_columns(
            result = expr.stats.cauchy.ppf("q", "loc", "scale"))
        assert out["result"].dtype == pl.Float64
        assert out["result"].to_list() == want

        assert (pl.LazyFrame(data)
            .select(result = expr.stats.cauchy.ppf(pl.col("q"), pl.col("loc"), pl.col("scale")))
            .collect())["result"].to_list() == want

        # `ppf` and `cdf` are inverse inside a single query
        out = (pl.LazyFrame({"q": [0.05, 0.25, 0.5, 0.75, 0.95]})
            .select(back = expr.stats.cauchy.cdf(
                expr.stats.cauchy.ppf("q", 1.0, 2.0), 1.0, 2.0))
            .collect())
        assert out["back"].to_list() == pytest.approx(
            [0.05, 0.25, 0.5, 0.75, 0.95], abs=abs_thresh, rel=rel_thresh)

        # `ppf(q)` and `isf(1 - q)` agree
        out = (pl.LazyFrame({"q": [0.05, 0.25, 0.5, 0.75, 0.95]})
            .select(p = expr.stats.cauchy.ppf("q", 1.0, 2.0),
                    i = expr.stats.cauchy.isf(1.0 - pl.col("q"), 1.0, 2.0))
            .collect())
        assert out["p"].to_list() == pytest.approx(
            out["i"].to_list(), abs=abs_thresh, rel=rel_thresh)

        # The infinite bounds survive the Float64 output dtype
        assert (pl.LazyFrame({"q": [0.0, 1.0]})
            .select(result = expr.stats.cauchy.ppf("q", 7.0))
            .collect())["result"].to_list() == [float("-inf"), float("inf")]

        # A bad row nulls that row rather than aborting the query
        assert (pl.LazyFrame({"q": [0.5, -0.1, 1.1, float("nan"), None]})
            .select(result = expr.stats.cauchy.ppf("q"))
            .collect())["result"].to_list() == [rl.cauchy.ppf(0.5), None, None, None, None]
        assert (pl.LazyFrame({"scale": [1.0, 0.0, None]})
            .select(result = expr.stats.cauchy.ppf(0.5, 0.0, "scale"))
            .collect())["result"].to_list() == [rl.cauchy.ppf(0.5), None, None]

        # The streaming engine agrees with the in-memory one
        lf = pl.LazyFrame({"q": [(i + 1) / 201 for i in range(200)]}) \
            .select(result = expr.stats.cauchy.ppf("q", 0.0, 2.0))
        assert lf.collect(engine="streaming")["result"].to_list() == \
               lf.collect(engine="in-memory")["result"].to_list()

#-----------------------------------------------------------------------------#
# ---- CAUCHY.ISF(q, loc, scale)
#-----------------------------------------------------------------------------#
class TestCauchyISF:
    def test_01(self):
        qs     = np.array([0.5, 0.25, 0.75, 0.5, 0.25, 0.1, 0.5, 0.5, 0.25, 0.75,
                           0.0001, 0.9999, 0.5, 0.5, 0.5, 0.5, 0.5, 0.75, 0.5, 0.75])
        locs   = np.array([0,   0,    0,    1,   1,    0,   0,   0,   0,    0,     0,     0, 100,   0,   0, 1000, -1000, 10, -10, -10])
        scales = np.array([1,   1,    1,    1,   1,    1,   2, 0.5,   2,    2,     1,     1,  10, 1e-6, 1e6,  100,   100,  2,   1,   2])
        outs = np.array([rl.cauchy.isf(q, loc, scale) for (q, loc, scale) in zip(qs, locs, scales)])
        refs = sc.cauchy.isf(qs, locs, scales)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))

    def test_02(self):
        rng    = np.random.RandomState(909)
        qs     = rng.uniform(0.00001, 0.99999, 1000)
        locs   = rng.uniform(-1000.0, 1000.0, 1000)
        scales = rng.uniform(0.00001, 1000.0, 1000)
        outs = np.array([rl.cauchy.isf(q, loc, scale) for (q, loc, scale) in zip(qs, locs, scales)])
        refs = sc.cauchy.isf(qs, locs, scales)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))

    def test_03(self):
        qs     = np.array([0.0, 1.0, 1e-15, 1 - 1e-15, 1e-300, 1 - 1e-300, 0.99999, 0.00001,  0.5,  0.5,  0.5, 0.5, 5e-324, 1 - 1e-16,          0.3,          0.7])
        locs   = np.array([0.0, 0.0,   0.0,       0.0,    0.0,        0.0,     0.0,     0.0,  1e6, -1e6,  0.0, 0.0,    0.0,       0.0,          0.0,          0.0])
        scales = np.array([1.0, 1.0,   1.0,       1.0,    1.0,        1.0,     1.0,     1.0, 1e-6,  1e6,  1e6, 1e6,    1.0,       1.0, float('inf'), float('inf')])
        outs = np.array([rl.cauchy.isf(q, loc, scale) for (q, loc, scale) in zip(qs, locs, scales)])
        refs = sc.cauchy.isf(qs, locs, scales)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
        # Degenerate scale = +inf pushes each tail to its infinite bound, while the
        # median short-circuit still returns loc (SciPy yields nan here)
        assert rl.cauchy.isf(0.5, 4.0, float('inf')) == 4.0

    def test_04(self):
        for q in [-0.1, -1.0, 1.1, 2.0, float('inf'), float('-inf'), float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.cauchy.isf(q, 0.0, 1.0)

    def test_05(self):
        for loc in [float('inf'), float('-inf'), float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.cauchy.isf(0.5, loc, 1.0)

    def test_06(self):
        for scale in [0.0, -1.0, -0.5, float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.cauchy.isf(0.5, 0.0, scale)

    def test_07(self):
        # Multiple Polars Series
        assert rl.cauchy.isf(pl.Series([0.25, 0.75])).to_list() == [
            rl.cauchy.isf(0.25), rl.cauchy.isf(0.75)
        ]
        assert rl.cauchy.isf(pl.Series([0.5, 0.05]), pl.Series([0.0, 5.0]),
                             pl.Series([1.0, 2.0])).to_list() == [
            rl.cauchy.isf(0.5, 0.0, 1.0), rl.cauchy.isf(0.05, 5.0, 2.0)
        ]

        # A length-1 Series broadcasts like a scalar
        assert rl.cauchy.isf(pl.Series([0.25, 0.75]), pl.Series([2.0])).to_list() == [
            rl.cauchy.isf(0.25, 2.0), rl.cauchy.isf(0.75, 2.0)
        ]

        # The result is Float64 and named after the first Series argument
        assert rl.cauchy.isf(pl.Series("q", [0.25, 0.75])).name == "q"
        assert rl.cauchy.isf(0.5, pl.Series("loc", [0.0, 1.0])).name == "loc"
        assert rl.cauchy.isf(pl.Series([0.25, 0.75])).dtype == pl.Float64

        # An integer column is cast to Float64, it is not rejected
        assert rl.cauchy.isf(pl.Series([0, 1])).to_list() == [
            rl.cauchy.isf(0.0), rl.cauchy.isf(1.0)
        ]

        # `isf` inverts `sf`, and equals `ppf(1 - q)`, row by row
        qs = pl.Series([0.05, 0.25, 0.5, 0.75, 0.95])
        assert rl.cauchy.sf(rl.cauchy.isf(qs, 1.0, 2.0), 1.0, 2.0).to_list() == \
               pytest.approx(qs.to_list(), abs=abs_thresh, rel=rel_thresh)
        assert rl.cauchy.isf(qs, 1.0, 2.0).to_list() == pytest.approx(
            rl.cauchy.ppf(1.0 - qs, 1.0, 2.0).to_list(), abs=abs_thresh, rel=rel_thresh)

        # `isf(0.5) == loc` exactly - the short-circuit that avoids the `-0.0` that
        # negating `ppf(0.5)` would produce
        assert rl.cauchy.isf(pl.Series([0.5]), 4.0, 3.0).to_list() == [4.0]
        assert rl.cauchy.isf(pl.Series([0.5]), 0.0, 3.0).to_list() == [0.0]

        # Documented boundaries, mirrored from `ppf`: q == 0 is +inf and q == 1 is -inf
        assert rl.cauchy.isf(pl.Series([0.0, 1.0]), 7.0).to_list() == [
            float("inf"), float("-inf")]
        assert rl.cauchy.isf(pl.Series([0.3, 0.7]), 0.0, float("inf")).to_list() == [
            float("inf"), float("-inf")]
        assert rl.cauchy.isf(0.5, 4.0, pl.Series([float("inf")])).to_list() == [4.0]

        # Input Violations
        assert rl.cauchy.isf(pl.Series([0.5, None])).to_list()[1] is None
        assert rl.cauchy.isf(0.5, pl.Series([0.0, None])).to_list()[1] is None
        assert rl.cauchy.isf(0.5, 0.0, pl.Series([1.0, None])).to_list()[1] is None
        assert all(x is None for x in rl.cauchy.isf(pl.Series([None, None])).to_list())
        assert rl.cauchy.isf(pl.Series([0.5, -0.1])).to_list()[1] is None               # q outside [0; 1]
        assert rl.cauchy.isf(pl.Series([0.5, 1.1])).to_list()[1] is None                # q outside [0; 1]
        assert rl.cauchy.isf(pl.Series([0.5, float("nan")])).to_list()[1] is None       # q not finite
        assert rl.cauchy.isf(pl.Series([0.5, float("inf")])).to_list()[1] is None       # q not finite
        assert rl.cauchy.isf(0.5, pl.Series([0.0, float("inf")])).to_list()[1] is None  # loc not finite
        assert rl.cauchy.isf(0.5, 0.0, pl.Series([1.0, 0.0])).to_list()[1] is None      # scale <= 0
        assert rl.cauchy.isf(0.5, 0.0, pl.Series([1.0, -1.0])).to_list()[1] is None     # scale <= 0
        assert rl.cauchy.isf(0.5, 0.0, pl.Series([1.0, float("nan")])).to_list()[1] is None

        # The scalar path stays strict where the Series path nulls
        with pytest.raises(Exception):
            rl.cauchy.isf(1.5)

        # Length of inputs mismatch
        with pytest.raises(ValueError, match="lengths don't match"):
            rl.cauchy.isf(pl.Series([0.25, 0.5, 0.75]), pl.Series([0.0, 1.0]))

    def test_08(self):
        data = {"q": [0.5, 0.05], "loc": [0.0, 5.0], "scale": [1.0, 2.0]}
        want = [rl.cauchy.isf(0.5, 0.0, 1.0), rl.cauchy.isf(0.05, 5.0, 2.0)]

        out = pl.DataFrame(data).with_columns(
            result = expr.stats.cauchy.isf("q", "loc", "scale"))
        assert out["result"].dtype == pl.Float64
        assert out["result"].to_list() == want

        assert (pl.LazyFrame(data)
            .select(result = expr.stats.cauchy.isf(pl.col("q"), pl.col("loc"), pl.col("scale")))
            .collect())["result"].to_list() == want

        # `isf` and `sf` are inverse inside a single query
        out = (pl.LazyFrame({"q": [0.05, 0.25, 0.5, 0.75, 0.95]})
            .select(back = expr.stats.cauchy.sf(
                expr.stats.cauchy.isf("q", 1.0, 2.0), 1.0, 2.0))
            .collect())
        assert out["back"].to_list() == pytest.approx(
            [0.05, 0.25, 0.5, 0.75, 0.95], abs=abs_thresh, rel=rel_thresh)

        # The infinite bounds survive the Float64 output dtype
        assert (pl.LazyFrame({"q": [0.0, 1.0]})
            .select(result = expr.stats.cauchy.isf("q", 7.0))
            .collect())["result"].to_list() == [float("inf"), float("-inf")]

        # A bad row nulls that row rather than aborting the query
        assert (pl.LazyFrame({"q": [0.5, -0.1, 1.1, float("nan"), None]})
            .select(result = expr.stats.cauchy.isf("q"))
            .collect())["result"].to_list() == [rl.cauchy.isf(0.5), None, None, None, None]
        assert (pl.LazyFrame({"scale": [1.0, 0.0, None]})
            .select(result = expr.stats.cauchy.isf(0.5, 0.0, "scale"))
            .collect())["result"].to_list() == [rl.cauchy.isf(0.5), None, None]

        # The streaming engine agrees with the in-memory one
        lf = pl.LazyFrame({"q": [(i + 1) / 201 for i in range(200)]}) \
            .select(result = expr.stats.cauchy.isf("q", 0.0, 2.0))
        assert lf.collect(engine="streaming")["result"].to_list() == \
               lf.collect(engine="in-memory")["result"].to_list()

#-----------------------------------------------------------------------------#
# ---- CAUCHY.MEDIAN(loc, scale)
#-----------------------------------------------------------------------------#
class TestCauchyMedian:
    def test_01(self):
        locs   = np.array([0.0, 1.0, 0.0, 5.0, -10.0, 1000.0, 0.0, 0.0, 3.7])
        scales = np.array([1.0, 1.0, 2.0, 0.5,   1.0,   10.0, 1e-6, 1e6, 2.1])
        outs = np.array([rl.cauchy.median(loc, scale) for (loc, scale) in zip(locs, scales)])
        refs = sc.cauchy.median(locs, scales)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))

    def test_02(self):
        rng    = np.random.RandomState(404)
        locs   = rng.uniform(-1000.0, 1000.0, 1000)
        scales = rng.uniform(0.00001, 1000.0, 1000)
        outs = np.array([rl.cauchy.median(loc, scale) for (loc, scale) in zip(locs, scales)])
        refs = sc.cauchy.median(locs, scales)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))

    def test_03(self):
        locs   = np.array([1e10, -1e10,  0.0,   0.0, 1e-300, -1e-300])
        scales = np.array([ 1.0,   1.0, 1e-10, 1e10,    1.0,     1.0])
        outs = np.array([rl.cauchy.median(loc, scale) for (loc, scale) in zip(locs, scales)])
        refs = sc.cauchy.median(locs, scales)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
        # A degenerate scale leaves the median where it is (SciPy yields nan here)
        assert rl.cauchy.median(0.0, float('inf')) == 0.0

    def test_04(self):
        for loc in [float('inf'), float('-inf'), float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.cauchy.median(loc, 1.0)

    def test_05(self):
        for scale in [0.0, -1.0, -0.5, float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.cauchy.median(0.0, scale)

    def test_06(self):
        # Multiple Polars Series
        assert rl.cauchy.median(pl.Series([0.0, 2.5])).to_list() == [
            rl.cauchy.median(0.0), rl.cauchy.median(2.5)
        ]
        assert rl.cauchy.median(pl.Series([0.0, 2.5]), pl.Series([1.0, 4.0])).to_list() == [
            rl.cauchy.median(0.0, 1.0), rl.cauchy.median(2.5, 4.0)
        ]

        # A length-1 Series broadcasts like a scalar
        assert rl.cauchy.median(pl.Series([0.0, 2.5]), pl.Series([3.0])).to_list() == [
            rl.cauchy.median(0.0, 3.0), rl.cauchy.median(2.5, 3.0)
        ]

        # The result is Float64 and named after the first Series argument
        assert rl.cauchy.median(pl.Series("loc", [0.0, 2.5])).name == "loc"
        assert rl.cauchy.median(0.0, pl.Series("scale", [1.0, 4.0])).name == "scale"
        assert rl.cauchy.median(pl.Series([0.0, 2.5])).dtype == pl.Float64

        # An integer column is cast to Float64, it is not rejected
        assert rl.cauchy.median(pl.Series([0, 2])).to_list() == [
            rl.cauchy.median(0.0), rl.cauchy.median(2.0)
        ]

        # The median is `ppf(0.5)` row by row, and `scale` never moves it. Unlike
        # `norm`, it does *not* coincide with the mean - there is no mean to coincide
        # with, so this is the only centre the distribution has
        assert rl.cauchy.median(pl.Series([0.0, 2.5]), 3.0).to_list() == pytest.approx(
            rl.cauchy.ppf(0.5, pl.Series([0.0, 2.5]), 3.0).to_list(),
            abs=abs_thresh, rel=rel_thresh)
        assert all(math.isnan(v) for v in rl.cauchy.mean(pl.Series([0.0, 2.5]), 3.0).to_list())

        # `scale = +inf` is a value, not a violation - the median stays at `loc`
        assert rl.cauchy.median(4.0, pl.Series([float("inf")])).to_list() == [4.0]

        # Input Violations
        assert rl.cauchy.median(pl.Series([0.0, None])).to_list()[1] is None
        assert rl.cauchy.median(0.0, pl.Series([1.0, None])).to_list()[1] is None
        assert all(x is None for x in rl.cauchy.median(pl.Series([None, None])).to_list())
        assert rl.cauchy.median(pl.Series([0.0, float("inf")])).to_list()[1] is None    # loc not finite
        assert rl.cauchy.median(pl.Series([0.0, float("nan")])).to_list()[1] is None    # loc not finite
        assert rl.cauchy.median(0.0, pl.Series([1.0, 0.0])).to_list()[1] is None        # scale <= 0
        assert rl.cauchy.median(0.0, pl.Series([1.0, -1.0])).to_list()[1] is None       # scale <= 0
        assert rl.cauchy.median(0.0, pl.Series([1.0, float("nan")])).to_list()[1] is None

        # The scalar path stays strict where the Series path nulls
        with pytest.raises(Exception):
            rl.cauchy.median(0.0, 0.0)

        # Length of inputs mismatch
        with pytest.raises(ValueError, match="lengths don't match"):
            rl.cauchy.median(pl.Series([0.0, 1.0, 2.0]), pl.Series([1.0, 2.0]))

    def test_07(self):
        data = {"loc": [0.0, 2.5], "scale": [1.0, 4.0]}
        want = [rl.cauchy.median(0.0, 1.0), rl.cauchy.median(2.5, 4.0)]

        out = pl.DataFrame(data).with_columns(
            result = expr.stats.cauchy.median("loc", "scale"))
        assert out["result"].dtype == pl.Float64
        assert out["result"].to_list() == want

        assert (pl.LazyFrame(data)
            .select(result = expr.stats.cauchy.median(pl.col("loc"), pl.col("scale")))
            .collect())["result"].to_list() == want

        # The expression agrees with `ppf(0.5)` inside a single query
        out = (pl.LazyFrame({"scale": [1.0, 3.0, 10.0]})
            .select(m = expr.stats.cauchy.median(2.0, "scale"),
                    p = expr.stats.cauchy.ppf(0.5, 2.0, "scale"))
            .collect())
        assert out["m"].to_list() == pytest.approx(
            out["p"].to_list(), abs=abs_thresh, rel=rel_thresh)

        # A bad row nulls that row rather than aborting the query
        assert (pl.LazyFrame({"loc": [0.0, float("inf"), None]})
            .select(result = expr.stats.cauchy.median("loc"))
            .collect())["result"].to_list() == [rl.cauchy.median(0.0), None, None]
        assert (pl.LazyFrame({"scale": [1.0, 0.0, -1.0, None]})
            .select(result = expr.stats.cauchy.median(0.0, "scale"))
            .collect())["result"].to_list() == [rl.cauchy.median(0.0), None, None, None]

        # The streaming engine agrees with the in-memory one
        lf = pl.LazyFrame({"scale": [i / 10 + 0.1 for i in range(200)]}) \
            .select(result = expr.stats.cauchy.median(0.0, "scale"))
        assert lf.collect(engine="streaming")["result"].to_list() == \
               lf.collect(engine="in-memory")["result"].to_list()

#-----------------------------------------------------------------------------#
# ---- CAUCHY.MEAN(loc, scale)
#-----------------------------------------------------------------------------#
class TestCauchyMean:
    def test_01(self):
        locs   = np.array([0.0, 1.0, 0.0, 5.0, -10.0, 1000.0, 0.0, 0.0, 3.7])
        scales = np.array([1.0, 1.0, 2.0, 0.5,   1.0,   10.0, 1e-6, 1e6, 2.1])
        outs = np.array([rl.cauchy.mean(loc, scale) for (loc, scale) in zip(locs, scales)])
        refs = sc.cauchy.mean(locs, scales)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh, nan_ok=True))
        # The first moment diverges at both ends and no principal value is assigned,
        # so the answer is NaN for every parameter - never `loc`, and never infinite
        assert np.all(np.isnan(outs))

    def test_02(self):
        rng    = np.random.RandomState(505)
        locs   = rng.uniform(-1000.0, 1000.0, 1000)
        scales = rng.uniform(0.00001, 1000.0, 1000)
        outs = np.array([rl.cauchy.mean(loc, scale) for (loc, scale) in zip(locs, scales)])
        assert np.all(np.isnan(outs))

    def test_03(self):
        assert math.isnan(rl.cauchy.mean(1e10, 1.0))
        assert math.isnan(rl.cauchy.mean(-1e10, 1.0))
        assert math.isnan(rl.cauchy.mean(0.0, 1e-300))
        assert math.isnan(rl.cauchy.mean(0.0, float('inf')))

    def test_04(self):
        for loc in [float('inf'), float('-inf'), float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.cauchy.mean(loc, 1.0)

    def test_05(self):
        for scale in [0.0, -1.0, -0.5, float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.cauchy.mean(0.0, scale)

    def test_06(self):
        # Multiple Polars Series - NaN is a value, so the column is Float64 and full
        assert all(math.isnan(v) for v in rl.cauchy.mean(pl.Series([0.0, 2.5])).to_list())
        assert all(math.isnan(v) for v in
                   rl.cauchy.mean(pl.Series([0.0, 2.5]), pl.Series([1.0, 4.0])).to_list())

        # A length-1 Series broadcasts like a scalar
        assert len(rl.cauchy.mean(pl.Series([0.0, 2.5]), pl.Series([3.0]))) == 2

        # The result is Float64 and named after the first Series argument
        assert rl.cauchy.mean(pl.Series("loc", [0.0, 2.5])).name == "loc"
        assert rl.cauchy.mean(0.0, pl.Series("scale", [1.0, 4.0])).name == "scale"
        assert rl.cauchy.mean(pl.Series([0.0, 2.5])).dtype == pl.Float64

        # NaN is a *value*, not a null: the row is populated, and `is_nan` says so
        assert rl.cauchy.mean(pl.Series([0.0, 2.5])).is_nan().to_list() == [True, True]
        assert rl.cauchy.mean(pl.Series([0.0, 2.5])).null_count() == 0

        # Input Violations - a null or a bad parameter still nulls the row
        assert rl.cauchy.mean(pl.Series([0.0, None])).to_list()[1] is None
        assert rl.cauchy.mean(0.0, pl.Series([1.0, None])).to_list()[1] is None
        assert rl.cauchy.mean(pl.Series([0.0, float("inf")])).to_list()[1] is None    # loc not finite
        assert rl.cauchy.mean(pl.Series([0.0, float("nan")])).to_list()[1] is None    # loc not finite
        assert rl.cauchy.mean(0.0, pl.Series([1.0, 0.0])).to_list()[1] is None        # scale <= 0
        assert rl.cauchy.mean(0.0, pl.Series([1.0, -1.0])).to_list()[1] is None       # scale <= 0

        # The scalar path stays strict where the Series path nulls
        with pytest.raises(Exception):
            rl.cauchy.mean(0.0, 0.0)

        # Length of inputs mismatch
        with pytest.raises(ValueError, match="lengths don't match"):
            rl.cauchy.mean(pl.Series([0.0, 1.0, 2.0]), pl.Series([1.0, 2.0]))

    def test_07(self):
        out = pl.DataFrame({"loc": [0.0, 2.5], "scale": [1.0, 4.0]}).with_columns(
            result = expr.stats.cauchy.mean("loc", "scale"))
        assert out["result"].dtype == pl.Float64
        assert out["result"].is_nan().to_list() == [True, True]

        # A bad row nulls that row rather than aborting the query, and a NaN row is
        # not a null row - the two are distinguishable in the output
        out = (pl.LazyFrame({"loc": [0.0, float("inf"), None]})
            .select(result = expr.stats.cauchy.mean("loc"))
            .collect())["result"]
        assert out.to_list()[1] is None and out.to_list()[2] is None
        assert math.isnan(out.to_list()[0])

        # The streaming engine agrees with the in-memory one
        lf = pl.LazyFrame({"scale": [i / 10 + 0.1 for i in range(200)]}) \
            .select(result = expr.stats.cauchy.mean(0.0, "scale"))
        assert lf.collect(engine="streaming")["result"].is_nan().to_list() == \
               lf.collect(engine="in-memory")["result"].is_nan().to_list()

#-----------------------------------------------------------------------------#
# ---- CAUCHY.VAR(loc, scale)
#-----------------------------------------------------------------------------#
class TestCauchyVar:
    def test_01(self):
        locs   = np.array([0.0, 1.0, 0.0, 5.0, -10.0, 1000.0, 0.0, 0.0, 3.7])
        scales = np.array([1.0, 1.0, 2.0, 0.5,   1.0,   10.0, 1e-6, 1e6, 2.1])
        outs = np.array([rl.cauchy.var(loc, scale) for (loc, scale) in zip(locs, scales)])
        refs = sc.cauchy.var(locs, scales)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh, nan_ok=True))
        # Undefined, not infinite: there is no mean to take a second moment about
        assert np.all(np.isnan(outs))
        assert not np.any(np.isinf(outs))

    def test_02(self):
        rng    = np.random.RandomState(606)
        locs   = rng.uniform(-1000.0, 1000.0, 1000)
        scales = rng.uniform(0.00001, 1000.0, 1000)
        outs = np.array([rl.cauchy.var(loc, scale) for (loc, scale) in zip(locs, scales)])
        assert np.all(np.isnan(outs))

    def test_03(self):
        assert math.isnan(rl.cauchy.var(0.0, 1e-150))
        assert math.isnan(rl.cauchy.var(0.0, 1e150))
        assert math.isnan(rl.cauchy.var(0.0, float('inf')))
        # `loc` is not part of the variance and is not validated either
        assert math.isnan(rl.cauchy.var(float('nan'), 1.0))
        assert math.isnan(rl.cauchy.var(float('inf'), 1.0))

    def test_04(self):
        for scale in [0.0, -1.0, -0.5, float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.cauchy.var(0.0, scale)

    def test_05(self):
        # Multiple Polars Series
        assert all(math.isnan(v) for v in rl.cauchy.var(0.0, pl.Series([1.0, 3.0])).to_list())
        assert all(math.isnan(v) for v in
                   rl.cauchy.var(pl.Series([0.0, 2.5]), pl.Series([1.0, 4.0])).to_list())

        # A length-1 Series broadcasts like a scalar
        assert len(rl.cauchy.var(pl.Series([0.0, 2.5]), pl.Series([3.0]))) == 2

        # The result is Float64 and named after the first Series argument
        assert rl.cauchy.var(pl.Series("loc", [0.0, 2.5])).name == "loc"
        assert rl.cauchy.var(0.0, pl.Series("scale", [1.0, 4.0])).name == "scale"
        assert rl.cauchy.var(0.0, pl.Series([1.0, 4.0])).dtype == pl.Float64

        # NaN is a value, not a null
        assert rl.cauchy.var(0.0, pl.Series([1.0, 4.0])).null_count() == 0
        assert rl.cauchy.var(0.0, pl.Series([1.0, 4.0])).is_nan().to_list() == [True, True]

        # `loc` is not part of the variance and is not validated either, so a non-finite
        # `loc` is a value on both paths - unlike `mean`, which rejects it
        assert all(math.isnan(v) for v in
                   rl.cauchy.var(pl.Series([0.0, float("inf")]), 3.0).to_list())

        # ... but a *null* `loc` still nulls the row: null-in/null-out is a broadcast
        # rule, applied before the function ever sees the value
        assert rl.cauchy.var(pl.Series([0.0, None]), 3.0).to_list()[1] is None

        # Input Violations
        assert rl.cauchy.var(0.0, pl.Series([1.0, None])).to_list()[1] is None
        assert rl.cauchy.var(0.0, pl.Series([1.0, 0.0])).to_list()[1] is None      # scale <= 0
        assert rl.cauchy.var(0.0, pl.Series([1.0, -1.0])).to_list()[1] is None     # scale <= 0
        assert rl.cauchy.var(0.0, pl.Series([1.0, float("nan")])).to_list()[1] is None

        # The scalar path stays strict where the Series path nulls
        with pytest.raises(Exception):
            rl.cauchy.var(0.0, 0.0)

        # Length of inputs mismatch
        with pytest.raises(ValueError, match="lengths don't match"):
            rl.cauchy.var(pl.Series([0.0, 1.0, 2.0]), pl.Series([1.0, 2.0]))

    def test_06(self):
        out = pl.DataFrame({"loc": [0.0, 2.5], "scale": [1.0, 4.0]}).with_columns(
            result = expr.stats.cauchy.var("loc", "scale"))
        assert out["result"].dtype == pl.Float64
        assert out["result"].is_nan().to_list() == [True, True]

        # `loc` is ignored by the plugin exactly as it is by the eager form
        assert (pl.LazyFrame({"loc": [0.0, 1000.0, float("inf")]})
            .select(result = expr.stats.cauchy.var("loc", 3.0))
            .collect())["result"].is_nan().to_list() == [True, True, True]

        # A bad row nulls that row rather than aborting the query
        assert (pl.LazyFrame({"scale": [1.0, 0.0, -1.0, None]})
            .select(result = expr.stats.cauchy.var(0.0, "scale"))
            .collect())["result"].to_list()[1:] == [None, None, None]

        # ... including a null `loc`, even though its value is never read
        assert (pl.LazyFrame({"loc": [0.0, None]})
            .select(result = expr.stats.cauchy.var("loc", 3.0))
            .collect())["result"].to_list()[1] is None

        # The streaming engine agrees with the in-memory one
        lf = pl.LazyFrame({"scale": [i / 10 + 0.1 for i in range(200)]}) \
            .select(result = expr.stats.cauchy.var(0.0, "scale"))
        assert lf.collect(engine="streaming")["result"].is_nan().to_list() == \
               lf.collect(engine="in-memory")["result"].is_nan().to_list()

#-----------------------------------------------------------------------------#
# ---- CAUCHY.STD(loc, scale)
#-----------------------------------------------------------------------------#
class TestCauchyStd:
    def test_01(self):
        locs   = np.array([0.0, 1.0, 0.0, 5.0, -10.0, 1000.0, 0.0, 0.0, 3.7])
        scales = np.array([1.0, 1.0, 2.0, 0.5,   1.0,   10.0, 1e-6, 1e6, 2.1])
        outs = np.array([rl.cauchy.std(loc, scale) for (loc, scale) in zip(locs, scales)])
        refs = sc.cauchy.std(locs, scales)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh, nan_ok=True))
        assert np.all(np.isnan(outs))
        # In particular it is *not* `scale`: the scale parameter is a half-width at
        # half-maximum, not a standard deviation
        assert not np.any(outs == scales)

    def test_02(self):
        rng    = np.random.RandomState(707)
        locs   = rng.uniform(-1000.0, 1000.0, 1000)
        scales = rng.uniform(0.00001, 1000.0, 1000)
        outs = np.array([rl.cauchy.std(loc, scale) for (loc, scale) in zip(locs, scales)])
        assert np.all(np.isnan(outs))

    def test_03(self):
        assert math.isnan(rl.cauchy.std(0.0, 1e-300))
        assert math.isnan(rl.cauchy.std(0.0, 1e300))
        assert math.isnan(rl.cauchy.std(0.0, float('inf')))
        assert math.isnan(rl.cauchy.std(float('nan'), 1.0))
        assert math.isnan(rl.cauchy.std(float('inf'), 1.0))

    def test_04(self):
        for scale in [0.0, -1.0, -0.5, float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.cauchy.std(0.0, scale)

    def test_05(self):
        # Multiple Polars Series
        assert all(math.isnan(v) for v in rl.cauchy.std(0.0, pl.Series([1.0, 3.0])).to_list())
        assert all(math.isnan(v) for v in
                   rl.cauchy.std(pl.Series([0.0, 2.5]), pl.Series([1.0, 4.0])).to_list())

        # A length-1 Series broadcasts like a scalar
        assert len(rl.cauchy.std(pl.Series([0.0, 2.5]), pl.Series([3.0]))) == 2

        # The result is Float64 and named after the first Series argument
        assert rl.cauchy.std(pl.Series("loc", [0.0, 2.5])).name == "loc"
        assert rl.cauchy.std(0.0, pl.Series("scale", [1.0, 4.0])).name == "scale"
        assert rl.cauchy.std(0.0, pl.Series([1.0, 4.0])).dtype == pl.Float64

        # NaN is a value, not a null
        assert rl.cauchy.std(0.0, pl.Series([1.0, 4.0])).null_count() == 0
        assert rl.cauchy.std(0.0, pl.Series([1.0, 4.0])).is_nan().to_list() == [True, True]

        # `loc` is not part of the standard deviation and is not validated either
        assert all(math.isnan(v) for v in
                   rl.cauchy.std(pl.Series([0.0, float("inf")]), 3.0).to_list())
        assert rl.cauchy.std(pl.Series([0.0, None]), 3.0).to_list()[1] is None

        # Input Violations
        assert rl.cauchy.std(0.0, pl.Series([1.0, None])).to_list()[1] is None
        assert rl.cauchy.std(0.0, pl.Series([1.0, 0.0])).to_list()[1] is None      # scale <= 0
        assert rl.cauchy.std(0.0, pl.Series([1.0, -1.0])).to_list()[1] is None     # scale <= 0
        assert rl.cauchy.std(0.0, pl.Series([1.0, float("nan")])).to_list()[1] is None

        # The scalar path stays strict where the Series path nulls
        with pytest.raises(Exception):
            rl.cauchy.std(0.0, 0.0)

        # Length of inputs mismatch
        with pytest.raises(ValueError, match="lengths don't match"):
            rl.cauchy.std(pl.Series([0.0, 1.0, 2.0]), pl.Series([1.0, 2.0]))

    def test_06(self):
        out = pl.DataFrame({"loc": [0.0, 2.5], "scale": [1.0, 4.0]}).with_columns(
            result = expr.stats.cauchy.std("loc", "scale"))
        assert out["result"].dtype == pl.Float64
        assert out["result"].is_nan().to_list() == [True, True]

        # `loc` is ignored by the plugin exactly as it is by the eager form
        assert (pl.LazyFrame({"loc": [0.0, 1000.0, float("inf")]})
            .select(result = expr.stats.cauchy.std("loc", 3.0))
            .collect())["result"].is_nan().to_list() == [True, True, True]

        # A bad row nulls that row rather than aborting the query
        assert (pl.LazyFrame({"scale": [1.0, 0.0, -1.0, None]})
            .select(result = expr.stats.cauchy.std(0.0, "scale"))
            .collect())["result"].to_list()[1:] == [None, None, None]

        assert (pl.LazyFrame({"loc": [0.0, None]})
            .select(result = expr.stats.cauchy.std("loc", 3.0))
            .collect())["result"].to_list()[1] is None

        # The streaming engine agrees with the in-memory one
        lf = pl.LazyFrame({"scale": [i / 10 + 0.1 for i in range(200)]}) \
            .select(result = expr.stats.cauchy.std(0.0, "scale"))
        assert lf.collect(engine="streaming")["result"].is_nan().to_list() == \
               lf.collect(engine="in-memory")["result"].is_nan().to_list()

#-----------------------------------------------------------------------------#
# ---- CAUCHY.INTERVAL(confidence, loc, scale)
#-----------------------------------------------------------------------------#
class TestCauchyInterval:
    def test_01(self):
        confs  = np.array([0.95, 0.90, 0.80, 0.99, 0.50, 0.95, 0.95, 0.80, 0.95, 0.95, 0.95, 0.95, 0.75, 0.99, 0.0, 1.0])
        locs   = np.array([ 0.0,  0.0,  0.0,  0.0,  0.0,  5.0, -3.0, 100.0, 0.0,  0.0,  0.0, 10.0, -5.0, 50.0, 0.0, 0.0])
        scales = np.array([ 1.0,  1.0,  1.0,  1.0,  1.0,  1.0,  1.0,   1.0, 2.5,  0.1, 100.0, 3.0,  2.0, 10.0, 1.0, 1.0])
        outs = np.array([rl.cauchy.interval(conf, loc, scale) for (conf, loc, scale) in zip(confs, locs, scales)])
        refs = np.array([sc.cauchy.interval(conf, loc, scale) for (conf, loc, scale) in zip(confs, locs, scales)])
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))

    def test_02(self):
        rng    = np.random.RandomState(808)
        confs  = rng.uniform(0.00001, 0.99999, 1000)
        locs   = rng.uniform(-1000.0, 1000.0, 1000)
        scales = rng.uniform(0.00001, 1000.0, 1000)
        outs = np.array([rl.cauchy.interval(conf, loc, scale) for (conf, loc, scale) in zip(confs, locs, scales)])
        refs = np.array([sc.cauchy.interval(conf, loc, scale) for (conf, loc, scale) in zip(confs, locs, scales)])
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))

    def test_03(self):
        confs  = np.array([1e-10, 1 - 1e-10, 0.999999, 0.000001, 0.95,  0.95, 0.95])
        locs   = np.array([  0.0,        0.0,      0.0,      0.0,  1e6, -1e6,  0.0])
        scales = np.array([  1.0,        1.0,      1.0,      1.0, 1e-6,  1e6,  1e6])
        outs = np.array([rl.cauchy.interval(conf, loc, scale) for (conf, loc, scale) in zip(confs, locs, scales)])
        refs = np.array([(sc.cauchy.ppf((1 - conf) / 2, loc, scale),
                  sc.cauchy.isf((1 - conf) / 2, loc, scale))
                 for (conf, loc, scale) in zip(confs, locs, scales)])
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
        # A degenerate scale opens the interval onto the whole line
        lo, hi = rl.cauchy.interval(0.95, 0.0, float('inf'))
        assert lo == float('-inf') and hi == float('inf')

    def test_04(self):
        for conf in [-0.1, -1.0, 1.1, 2.0, float('inf'), float('-inf'), float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.cauchy.interval(conf, 0.0, 1.0)

    def test_05(self):
        for loc in [float('inf'), float('-inf'), float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.cauchy.interval(0.95, loc, 1.0)

    def test_06(self):
        for scale in [0.0, -1.0, -0.5, float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.cauchy.interval(0.95, 0.0, scale)

    def test_07(self):
        # All-scalar still returns a plain tuple of two floats
        lo, hi = rl.cauchy.interval(0.95, 0.0, 1.0)
        assert isinstance(lo, float) and isinstance(hi, float)

        # A Series argument turns it into a tuple of two Series
        lower, upper = rl.cauchy.interval(0.95, pl.Series([0.0, 2.5]))
        assert isinstance(lower, pl.Series) and isinstance(upper, pl.Series)
        assert lower.dtype == pl.Float64 and upper.dtype == pl.Float64
        assert (lower[0], upper[0]) == rl.cauchy.interval(0.95, 0.0)
        assert (lower[1], upper[1]) == rl.cauchy.interval(0.95, 2.5)

        # Both halves carry the broadcast name
        lower, upper = rl.cauchy.interval(0.95, pl.Series("loc", [0.0, 2.5]))
        assert lower.name == "loc" and upper.name == "loc"

        # A length-1 Series broadcasts like a scalar
        lower, upper = rl.cauchy.interval(pl.Series([0.90, 0.95]), pl.Series([2.5]))
        assert (lower[1], upper[1]) == rl.cauchy.interval(0.95, 2.5)

        # `loc` shifts both halves, `scale` stretches them
        lower, upper = rl.cauchy.interval(0.95, pl.Series([0.0, 100.0]))
        assert (lower[1], upper[1]) == rl.cauchy.interval(0.95, 100.0)
        lower, upper = rl.cauchy.interval(0.95, 0.0, pl.Series([1.0, 4.0]))
        assert (lower[1], upper[1]) == rl.cauchy.interval(0.95, 0.0, 4.0)

        # The bounds are the symmetric-probability quantiles, row by row
        confs = pl.Series([0.50, 0.90, 0.99])
        lower, upper = rl.cauchy.interval(confs, 1.0, 2.0)
        qs = (1.0 - confs) / 2.0
        assert lower.to_list() == rl.cauchy.ppf(qs, 1.0, 2.0).to_list()
        assert upper.to_list() == rl.cauchy.isf(qs, 1.0, 2.0).to_list()

        # ... and, the Cauchy being symmetric, they are equidistant from `loc`
        assert [(lo + hi) / 2.0 for lo, hi in zip(lower.to_list(), upper.to_list())] == \
               pytest.approx([1.0] * 3, abs=abs_thresh, rel=rel_thresh)

        # confidence == 0.5 is exactly the interquartile range, one scale either side
        lower, upper = rl.cauchy.interval(pl.Series([0.5]), 0.0, 3.0)
        assert lower.to_list() == pytest.approx([-3.0], abs=abs_thresh, rel=rel_thresh)
        assert upper.to_list() == pytest.approx([3.0], abs=abs_thresh, rel=rel_thresh)

        # confidence == 1.0 is the degenerate case: the whole real line, which is why
        # both halves are Float64
        lower, upper = rl.cauchy.interval(pl.Series([0.95, 1.0]), 3.0)
        assert lower.to_list()[1] == float("-inf")
        assert upper.to_list()[1] == float("inf")

        # confidence == 0.0 collapses both halves onto the median, exactly - `ppf(0.5)`
        # and `isf(0.5)` both short-circuit to `loc`
        lower, upper = rl.cauchy.interval(pl.Series([0.0]), 3.0, 2.0)
        assert lower.to_list() == [rl.cauchy.median(3.0, 2.0)]
        assert upper.to_list() == [rl.cauchy.median(3.0, 2.0)]

        # `scale = +inf` is a value, not a violation: the interval is (-inf, +inf)
        lower, upper = rl.cauchy.interval(0.95, 0.0, pl.Series([float("inf")]))
        assert lower.to_list() == [float("-inf")] and upper.to_list() == [float("inf")]

        # A null or a domain violation nulls both halves of that row
        for lower, upper in [
            rl.cauchy.interval(pl.Series([0.95, None])),
            rl.cauchy.interval(pl.Series([0.95, 1.5])),                    # confidence outside [0; 1]
            rl.cauchy.interval(pl.Series([0.95, -0.5])),                   # confidence outside [0; 1]
            rl.cauchy.interval(pl.Series([0.95, float("nan")])),           # confidence not finite
            rl.cauchy.interval(pl.Series([0.95, float("inf")])),           # confidence not finite
            rl.cauchy.interval(0.95, pl.Series([0.0, None])),
            rl.cauchy.interval(0.95, pl.Series([0.0, float("inf")])),      # loc not finite
            rl.cauchy.interval(0.95, 0.0, pl.Series([1.0, None])),
            rl.cauchy.interval(0.95, 0.0, pl.Series([1.0, 0.0])),          # scale <= 0
            rl.cauchy.interval(0.95, 0.0, pl.Series([1.0, -1.0])),         # scale <= 0
            rl.cauchy.interval(0.95, 0.0, pl.Series([1.0, float("nan")])),
        ]:
            assert lower.to_list()[1] is None and upper.to_list()[1] is None

        # The scalar path stays strict
        with pytest.raises(Exception):
            rl.cauchy.interval(1.5)

        # Length of inputs mismatch
        with pytest.raises(ValueError, match="lengths don't match"):
            rl.cauchy.interval(0.95, pl.Series([0.0, 1.0, 2.0]), pl.Series([1.0, 2.0]))

    def test_08(self):
        data = {"loc": [0.0, 2.5]}
        lo_want = [rl.cauchy.interval(0.95, 0.0)[0], rl.cauchy.interval(0.95, 2.5)[0]]
        hi_want = [rl.cauchy.interval(0.95, 0.0)[1], rl.cauchy.interval(0.95, 2.5)[1]]

        # The expression is one struct column with `lower` / `upper`
        out = (pl.LazyFrame(data)
            .select(ci = expr.stats.cauchy.interval(0.95, "loc"))
            .collect())
        assert out["ci"].dtype == pl.Struct({"lower": pl.Float64, "upper": pl.Float64})
        assert out["ci"].struct.field("lower").to_list() == lo_want
        assert out["ci"].struct.field("upper").to_list() == hi_want

        # `unnest` gives two plain columns on a DataFrame
        out = (pl.DataFrame(data)
            .with_columns(ci = expr.stats.cauchy.interval(0.95, "loc"))
            .unnest("ci"))
        assert out.columns == ["loc", "lower", "upper"]
        assert out["lower"].to_list() == lo_want and out["upper"].to_list() == hi_want

        # Either bound can be taken on its own
        assert (pl.LazyFrame(data)
            .select(lo = expr.stats.cauchy.interval(0.95, "loc").struct.field("lower"))
            .collect())["lo"].to_list() == lo_want

        # The two halves must reproduce `interval`'s quantiles - `ppf((1-c)/2)` on the
        # low side and `isf((1-c)/2)` on the high side - across the whole range, not
        # just the two rows above
        confs = [i / 20 for i in range(1, 20)]
        out = (pl.LazyFrame({"c": confs})
            .select(ci = expr.stats.cauchy.interval("c", 1.0, 2.0))
            .collect())
        assert out["ci"].struct.field("lower").to_list() == \
               [rl.cauchy.interval(c, 1.0, 2.0)[0] for c in confs]
        assert out["ci"].struct.field("upper").to_list() == \
               [rl.cauchy.interval(c, 1.0, 2.0)[1] for c in confs]

        # confidence == 1.0 gives (-inf, +inf), the case a bounded output dtype would
        # break on; confidence == 0.0 collapses both halves onto the median
        out = (pl.LazyFrame({"c": [1.0, 0.0]})
            .select(ci = expr.stats.cauchy.interval("c", 4.0, 2.0))
            .collect())
        assert out["ci"].struct.field("lower").to_list()[0] == float("-inf")
        assert out["ci"].struct.field("upper").to_list()[0] == float("inf")
        assert out["ci"].struct.field("lower").to_list()[1] == rl.cauchy.median(4.0, 2.0)
        assert out["ci"].struct.field("upper").to_list()[1] == rl.cauchy.median(4.0, 2.0)

        # Both halves of a bad row are null, and the query does not abort. The
        # `confidence` guard lives in the plugin, not in `ppf` / `isf`, because
        # (1 - confidence) / 2 stays inside [0; 1] for confidence down to -1.
        out = (pl.LazyFrame({"c": [0.95, 1.5, -0.5, float("nan"), None]})
            .select(ci = expr.stats.cauchy.interval("c"))
            .collect())
        assert out["ci"].struct.field("lower").to_list() == [
            rl.cauchy.interval(0.95)[0], None, None, None, None
        ]
        assert out["ci"].struct.field("upper").to_list() == [
            rl.cauchy.interval(0.95)[1], None, None, None, None
        ]

        # ... and the same for a bad parameter
        out = (pl.LazyFrame({"scale": [1.0, 0.0, None]})
            .select(ci = expr.stats.cauchy.interval(0.95, 0.0, "scale"))
            .collect())
        assert out["ci"].struct.field("lower").to_list() == [
            rl.cauchy.interval(0.95)[0], None, None]
        assert out["ci"].struct.field("upper").to_list() == [
            rl.cauchy.interval(0.95)[1], None, None]

        # The streaming engine agrees with the in-memory one
        lf = pl.LazyFrame({"c": [i / 100 for i in range(1, 100)]}) \
            .select(ci = expr.stats.cauchy.interval("c", 0.0, 2.0))
        assert lf.collect(engine="streaming")["ci"].struct.field("lower").to_list() == \
               lf.collect(engine="in-memory")["ci"].struct.field("lower").to_list()
        assert lf.collect(engine="streaming")["ci"].struct.field("upper").to_list() == \
               lf.collect(engine="in-memory")["ci"].struct.field("upper").to_list()
